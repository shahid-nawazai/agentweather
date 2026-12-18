from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from agentweather.models.train import RAIN_TARGET_COL, TARGET_REGRESSION_COLS, _predict_rain_proba

NON_NEGATIVE_TARGETS = {"rain_mm_t24", "uv_index_t24"}


class ForecastBundle:
    def __init__(self, artifacts_dir: str | Path = "artifacts") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.models_dir = self.artifacts_dir / "models"
        cols_path = self.artifacts_dir / "feature_columns.json"
        self.feature_cols: list[str] = (
            json.loads(cols_path.read_text(encoding="utf-8")) if cols_path.exists() else []
        )

        self.regressors: dict[str, dict[str, Any]] = {}
        for target in TARGET_REGRESSION_COLS:
            path = self.models_dir / f"{target}.joblib"
            if path.exists():
                self.regressors[target] = joblib.load(path)

        rain_path = self.models_dir / f"{RAIN_TARGET_COL}.joblib"
        self.rain_model = joblib.load(rain_path) if rain_path.exists() else None
        if not self.feature_cols:
            bundles = [*self.regressors.values()]
            if self.rain_model is not None:
                bundles.append(self.rain_model)
            self.feature_cols = next(
                (bundle["feature_cols"] for bundle in bundles if bundle.get("feature_cols")),
                [],
            )
        if not self.feature_cols and not self.regressors and self.rain_model is None:
            raise FileNotFoundError(
                f"No models or feature columns manifest found in {self.artifacts_dir}"
            )

    def _align_features(self, df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        aligned = pd.DataFrame(index=df.index)
        for col in columns or self.feature_cols:
            if col in df.columns:
                aligned[col] = pd.to_numeric(df[col], errors="coerce")
            else:
                aligned[col] = np.nan
        return aligned

    def predict_latest(self, features_df: pd.DataFrame) -> dict[str, Any]:
        if features_df.empty:
            raise ValueError("Cannot run inference on an empty feature DataFrame.")

        ordered = features_df.sort_values("event_time").reset_index(drop=True)
        latest_row = ordered.iloc[[-1]].copy()

        event_time = pd.to_datetime(latest_row["event_time"].iloc[0], utc=True)
        target_time = event_time + pd.Timedelta(hours=24)

        predictions: dict[str, float] = {}
        wind_direction_components: dict[str, float] = {}
        for target, bundle in self.regressors.items():
            cols = bundle.get("feature_cols") or self.feature_cols
            model = bundle["pipeline"]
            if hasattr(model, "predict_window"):
                history = self._align_features(ordered.tail(model.sequence_length), cols)
                X_sub = history
                val = float(model.predict_window(X_sub)[0])
            else:
                X_sub = self._align_features(latest_row, cols)
                val = float(model.predict(X_sub)[0])
            if target in NON_NEGATIVE_TARGETS:
                val = max(0.0, val)
            if target in {"wind_dir_sin_t24", "wind_dir_cos_t24"}:
                wind_direction_components[target] = val
            else:
                predictions[target] = val

        if {"wind_dir_sin_t24", "wind_dir_cos_t24"} <= wind_direction_components.keys():
            direction = math.degrees(math.atan2(
                wind_direction_components["wind_dir_sin_t24"],
                wind_direction_components["wind_dir_cos_t24"],
            )) % 360.0
            predictions["wind_direction_deg_t24"] = direction

        rain_prob: float | None = None
        if self.rain_model is not None:
            cols = self.rain_model.get("feature_cols") or self.feature_cols
            X_sub = self._align_features(latest_row, cols)
            probs = _predict_rain_proba(
                self.rain_model["pipeline"],
                self.rain_model.get("calibrator"),
                bool(self.rain_model.get("use_calibrator", False)),
                X_sub,
            )
            rain_prob = float(np.clip(probs[0], 0.0, 1.0))

        return {
            "city": str(latest_row["city"].iloc[0]) if "city" in latest_row.columns else "Islamabad",
            "event_time_utc": event_time.isoformat(),
            "target_time_utc": target_time.isoformat(),
            "rain_threshold_mm": 0.1,
            "rain_24h_probability": rain_prob,
            "predictions": predictions,
        }
