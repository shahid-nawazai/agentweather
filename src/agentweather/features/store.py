from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hopsworks
import pandas as pd

WEATHER_FEATURES_TRAINING_VERSION = 3
WEATHER_FEATURES_LIVE_VERSION = 4


@dataclass
class HopsworksConfig:
    host: str
    project: str
    api_key: str

    @classmethod
    def from_env(cls) -> "HopsworksConfig":
        host = os.getenv("HOPSWORKS_HOST", "").strip()
        project = os.getenv("HOPSWORKS_PROJECT", "agentweather").strip()
        api_key = os.getenv("HOPSWORKS_API_KEY", "").strip()
        if not host or not api_key:
            raise ValueError("HOPSWORKS_HOST and HOPSWORKS_API_KEY must be set in .env")
        return cls(host=host, project=project, api_key=api_key)


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "event_time" in out.columns:
        out["event_time"] = pd.to_datetime(out["event_time"], utc=True).dt.as_unit("us")
    return out


class FeatureStoreClient:
    def __init__(self, config: HopsworksConfig) -> None:
        self.config = config
        self._project = None
        self._fs = None

    def connect(self):
        if self._fs is None:
            self._project = hopsworks.login(
                host=self.config.host,
                project=self.config.project,
                api_key_value=self.config.api_key,
            )
            self._fs = self._project.get_feature_store()
        return self._fs

    def _insert_with_fallback(
        self,
        fg,
        df: pd.DataFrame,
        name: str,
        version: int,
        wait_for_job: bool = False,
    ) -> None:
        prepared = _prepare_df(df)
        try:
            fg.insert(prepared, write_options={"wait_for_job": wait_for_job})
            return
        except Exception as exc:
            msg = str(exc)
            if "RPC listener disconnected" not in msg and "HdfsObjectStore" not in msg:
                raise

            pending_dir = Path("data")
            pending_dir.mkdir(parents=True, exist_ok=True)
            staged_path = pending_dir / f"pending_hopsworks_{name}_v{version}.parquet"
            prepared.to_parquet(staged_path, index=False)
            print(
                f"Warning: Hopsworks external Delta/HDFS write disconnected for {name} v{version} "
                f"(feature group metadata exists). Staged {len(prepared)} rows to {staged_path}."
            )

    def upsert_raw_observations(self, df: pd.DataFrame, version: int = 1) -> None:
        fs = self.connect()
        fg = fs.get_or_create_feature_group(
            name="raw_observations",
            version=version,
            primary_key=["city", "source", "event_time"],
            event_time="event_time",
            time_travel_format="DELTA",
            description="Raw hourly weather and air-quality observations from Open-Meteo, OpenWeather, and AQICN.",
        )
        self._insert_with_fallback(fg, df, name="raw_observations", version=version)

    def upsert_weather_features(
        self,
        df: pd.DataFrame,
        version: int = WEATHER_FEATURES_LIVE_VERSION,
    ) -> None:
        fs = self.connect()
        fg = fs.get_or_create_feature_group(
            name="weather_features",
            version=version,
            primary_key=["city", "event_time"],
            event_time="event_time",
            time_travel_format="DELTA",
            description="Engineered hourly weather and air-quality features with wind sin/cos, lags, rates, and rolling averages.",
        )
        self._insert_with_fallback(
            fg,
            df,
            name="weather_features",
            version=version,
            wait_for_job=(version == WEATHER_FEATURES_TRAINING_VERSION),
        )

    def read_weather_features(
        self,
        version: int = WEATHER_FEATURES_TRAINING_VERSION,
    ) -> pd.DataFrame:
        return self.read_feature_group("weather_features", version)

    def read_feature_group(self, name: str, version: int = 1) -> pd.DataFrame:
        fs = self.connect()
        fg = fs.get_feature_group(name=name, version=version)
        return fg.read() if fg is not None else pd.DataFrame()

    def _upsert_log(
        self,
        name: str,
        df: pd.DataFrame,
        primary_key: list[str],
        description: str,
    ) -> None:
        if df.empty:
            return
        fs = self.connect()
        fg = fs.get_or_create_feature_group(
            name=name,
            version=1,
            primary_key=primary_key,
            event_time="event_time",
            time_travel_format="DELTA",
            description=description,
        )
        self._insert_with_fallback(fg, df, name=name, version=1)

    def upsert_forecast_ledger(self, df: pd.DataFrame) -> None:
        self._upsert_log(
            "forecast_ledger",
            df,
            ["event_time", "metric"],
            "One row per model forecast metric and forecast event.",
        )

    def upsert_agent_call_log(self, df: pd.DataFrame) -> None:
        self._upsert_log(
            "agent_call_log",
            df,
            ["event_time", "call_id"],
            "Prompt, response, latency, and outcome for each LLM call.",
        )

    def upsert_agent_decision_log(self, df: pd.DataFrame) -> None:
        self._upsert_log(
            "agent_decision_log",
            df,
            ["event_time", "decision_id"],
            "Actions and outcomes recorded for every agent decision.",
        )

    def upsert_drift_log(self, df: pd.DataFrame) -> None:
        self._upsert_log(
            "drift_log",
            df,
            ["event_time", "drift_id"],
            "Data and model drift scores, thresholds, and actions.",
        )

    def upsert_weather_reports(self, df: pd.DataFrame) -> None:
        self._upsert_log(
            "weather_report_log",
            df,
            ["event_time", "target_time"],
            "Generated news-style weather reports and their forecast target times.",
        )

    def upsert_alert_log(self, df: pd.DataFrame) -> None:
        self._upsert_log(
            "alert_log",
            df,
            ["event_time", "alert_id"],
            "Hazard alerts generated from forecast thresholds.",
        )

    def upsert_alert_quality_feedback(self, df: pd.DataFrame) -> None:
        self._upsert_log(
            "alert_quality_feedback",
            df,
            ["event_time", "feedback_id"],
            "Human review of alert usefulness and false-positive outcomes.",
        )

    def register_model(
        self,
        name: str,
        model_path: str | Path,
        metrics: dict[str, Any],
        description: str,
        tags: dict[str, str] | None = None,
    ) -> Any:
        project = self._project
        if project is None:
            self.connect()
            project = self._project
        if project is None:
            raise RuntimeError("Hopsworks project is not connected.")

        model_registry = project.get_model_registry()
        with tempfile.TemporaryDirectory(prefix="agentweather-model-") as directory:
            model_dir = Path(directory)
            shutil.copy2(model_path, model_dir / "model.joblib")
            model_tags = [
                {"name": tag_name, "value": tag_value}
                for tag_name, tag_value in (tags or {}).items()
            ]
            model = model_registry.python.create_model(
                name=name,
                metrics=metrics,
                description=description,
                tags=model_tags,
            )
            model.save(str(model_dir))
            return model

    def download_latest_model(self, name: str, destination: str | Path) -> Path:
        project = self._project
        if project is None:
            self.connect()
            project = self._project
        if project is None:
            raise RuntimeError("Hopsworks project is not connected.")

        model_registry = project.get_model_registry()
        versions = model_registry.get_models(name)
        if not versions:
            raise FileNotFoundError(f"No registered model found for {name}.")
        model = max(versions, key=lambda version: version.version)
        downloaded_dir = Path(model.download())
        downloaded_path = downloaded_dir / "model.joblib"
        if not downloaded_path.is_file():
            raise FileNotFoundError(f"Registered model artifact is missing: {downloaded_path}")

        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded_path, target)
        return target
