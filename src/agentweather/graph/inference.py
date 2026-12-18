from __future__ import annotations

import json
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
        if not cols_path.exists():
            raise FileNotFoundError(f"Missing feature columns manifest: {cols_path}")
        self.feature_cols: list[str] = json.loads(cols_path.read_text(encoding="utf-8"))

        self.regressors: dict[str, dict[str, Any]] = {}
        for target in TARGET_REGRESSION_COLS:
            path = self.models_dir / f"{target}.joblib"
            if path.exists():
                self.regressors[target] = joblib.load(path)

        rain_path = self.models_dir / f"{RAIN_TARGET_COL}.joblib"
        self.rain_model = joblib.load(rain_path) if rain_path.exists() else None

    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        aligned = pd.DataFrame(index=df.index)
        for col in self.feature_cols:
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
        X_latest = self._align_features(latest_row)

        event_time = pd.to_datetime(latest_row["event_time"].iloc[0], utc=True)
        target_time = event_time + pd.Timedelta(hours=24)

        predictions: dict[str, float] = {}
        for target, bundle in self.regressors.items():
            cols = bundle.get("feature_cols", self.feature_cols)
            X_sub = X_latest.reindex(columns=cols)
            val = float(bundle["pipeline"].predict(X_sub)[0])
            if target in NON_NEGATIVE_TARGETS:
                val = max(0.0, val)
            predictions[target] = val

        rain_prob: float | None = None
        if self.rain_model is not None:
            cols = self.rain_model.get("feature_cols", self.feature_cols)
            X_sub = X_latest.reindex(columns=cols)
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
