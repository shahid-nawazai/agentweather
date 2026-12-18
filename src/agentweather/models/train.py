from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, root_mean_squared_error, roc_auc_score
from sklearn.pipeline import Pipeline

TARGET_REGRESSION_COLS = [
    "temperature_c_t24",
    "humidity_pct_t24",
    "wind_speed_ms_t24",
    "rain_mm_t24",
    "pm2_5_t24",
    "uv_index_t24",
]
RAIN_TARGET_COL = "rain_24h_binary"
EXCLUDE_COLS = {
    "city",
    "source",
    "event_time",
    "target_time",
    RAIN_TARGET_COL,
    *TARGET_REGRESSION_COLS,
}


@dataclass
class SplitResult:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    gap_hours: int


def chronological_gap_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    gap_hours: int = 24,
) -> SplitResult:
    ordered = df.sort_values("event_time").reset_index(drop=True).copy()
    ordered["event_time"] = pd.to_datetime(ordered["event_time"], utc=True)

    n = len(ordered)
    train_end_idx = int(n * train_frac)
    val_start_idx = min(n - 1, int(n * (train_frac + val_frac)))

    train_cutoff = ordered.loc[train_end_idx - 1, "event_time"]
    val_start_time = train_cutoff + pd.Timedelta(hours=gap_hours)

    val_slice = ordered[ordered["event_time"] >= val_start_time]
    if val_slice.empty:
        raise ValueError("Not enough rows after train embargo gap to build validation split.")

    val_end_idx = min(len(ordered) - 1, max(val_slice.index.min() + 1, val_start_idx))
    val_cutoff = ordered.loc[val_end_idx, "event_time"]
    test_start_time = val_cutoff + pd.Timedelta(hours=gap_hours)

    train_df = ordered[ordered["event_time"] <= train_cutoff].copy()
    val_df = ordered[(ordered["event_time"] >= val_start_time) & (ordered["event_time"] <= val_cutoff)].copy()
    test_df = ordered[ordered["event_time"] >= test_start_time].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Chronological gap split produced an empty partition.")

    return SplitResult(train=train_df, val=val_df, test=test_df, gap_hours=gap_hours)


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric_cols if c not in EXCLUDE_COLS and not c.endswith("_t24")]


def _fit_calibrated_rain_model(X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray):
    base_clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
    )
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", base_clf),
    ])
    pipe.fit(X_train, y_train)

    val_probs_raw = pipe.predict_proba(X_val)[:, 1]
    eps = 1e-6
    clipped = np.clip(val_probs_raw, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    calibrator = LogisticRegression(C=1.0)
    if len(np.unique(y_val)) > 1:
        calibrator.fit(logits, y_val)
        use_calibrator = True
    else:
        use_calibrator = False

    return pipe, calibrator, use_calibrator


def _predict_rain_proba(pipe, calibrator, use_calibrator: bool, X: pd.DataFrame) -> np.ndarray:
    raw = pipe.predict_proba(X)[:, 1]
    if not use_calibrator:
        return raw
    eps = 1e-6
    clipped = np.clip(raw, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1]


def train_and_evaluate(
    df: pd.DataFrame,
    artifacts_dir: str | Path = "artifacts",
    gap_hours: int = 24,
) -> dict[str, Any]:
    out_dir = Path(artifacts_dir)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    splits = chronological_gap_split(df, gap_hours=gap_hours)
    feature_cols = select_feature_columns(df)
    if not feature_cols:
        raise ValueError("No numeric feature columns found for training.")

    X_train, X_val, X_test = (
        splits.train[feature_cols],
        splits.val[feature_cols],
        splits.test[feature_cols],
    )

    metrics: dict[str, Any] = {
        "gap_hours": gap_hours,
        "feature_count": len(feature_cols),
        "splits": {
            "train_rows": len(splits.train),
            "val_rows": len(splits.val),
            "test_rows": len(splits.test),
            "train_end": str(splits.train["event_time"].max()),
            "val_start": str(splits.val["event_time"].min()),
            "val_end": str(splits.val["event_time"].max()),
            "test_start": str(splits.test["event_time"].min()),
        },
        "regression": {},
        "rain_classifier": {},
    }

    for target in TARGET_REGRESSION_COLS:
        if target not in df.columns:
            continue
        train_mask = splits.train[target].notna()
        val_mask = splits.val[target].notna()
        test_mask = splits.test[target].notna()

        reg = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(
                max_iter=250,
                learning_rate=0.05,
                max_depth=7,
                random_state=42,
            )),
        ])
        reg.fit(X_train.loc[train_mask], splits.train.loc[train_mask, target].to_numpy(dtype=float))

        val_pred = reg.predict(X_val.loc[val_mask])
        test_pred = reg.predict(X_test.loc[test_mask])

        model_path = models_dir / f"{target}.joblib"
        joblib.dump({"pipeline": reg, "feature_cols": feature_cols}, model_path)

        metrics["regression"][target] = {
            "val_mae": float(mean_absolute_error(splits.val.loc[val_mask, target], val_pred)),
            "val_rmse": float(root_mean_squared_error(splits.val.loc[val_mask, target], val_pred)),
            "test_mae": float(mean_absolute_error(splits.test.loc[test_mask, target], test_pred)),
            "test_rmse": float(root_mean_squared_error(splits.test.loc[test_mask, target], test_pred)),
            "artifact": str(model_path),
        }

    if RAIN_TARGET_COL in df.columns:
        y_train = splits.train[RAIN_TARGET_COL].astype(int).to_numpy()
        y_val = splits.val[RAIN_TARGET_COL].astype(int).to_numpy()
        y_test = splits.test[RAIN_TARGET_COL].astype(int).to_numpy()

        pipe, calibrator, use_cal = _fit_calibrated_rain_model(X_train, y_train, X_val, y_val)
        test_probs = _predict_rain_proba(pipe, calibrator, use_cal, X_test)

        rain_path = models_dir / "rain_24h_binary.joblib"
        joblib.dump(
            {
                "pipeline": pipe,
                "calibrator": calibrator,
                "use_calibrator": use_cal,
                "feature_cols": feature_cols,
                "rain_threshold_mm": 0.1,
            },
            rain_path,
        )

        rain_metrics: dict[str, Any] = {
            "test_brier": float(brier_score_loss(y_test, test_probs)),
            "test_positive_rate": float(np.mean(y_test)),
            "calibrated": use_cal,
            "artifact": str(rain_path),
        }
        if len(np.unique(y_test)) > 1:
            rain_metrics["test_roc_auc"] = float(roc_auc_score(y_test, test_probs))
            rain_metrics["test_log_loss"] = float(log_loss(y_test, np.clip(test_probs, 1e-6, 1 - 1e-6)))
        metrics["rain_classifier"] = rain_metrics

    (out_dir / "feature_columns.json").write_text(json.dumps(feature_cols, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
