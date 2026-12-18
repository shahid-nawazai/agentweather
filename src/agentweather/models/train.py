from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET_REGRESSION_COLS = [
    "aqi_t24",
    "temperature_c_t24",
    "humidity_pct_t24",
    "wind_speed_ms_t24",
    "rain_mm_t24",
    "pm2_5_t24",
    "uv_index_t24",
    "wind_dir_sin_t24",
    "wind_dir_cos_t24",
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


def _rain_classifier_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
        )),
    ])


def _fit_calibrated_rain_model(X_train: pd.DataFrame, y_train: np.ndarray):
    split_at = max(1, int(len(X_train) * 0.8))
    calibration_X = X_train.iloc[split_at:]
    calibration_y = y_train[split_at:]
    calibrator = LogisticRegression(C=1.0)
    use_calibrator = False

    calibration_pipe = _rain_classifier_pipeline()
    if (
        not calibration_X.empty
        and len(np.unique(y_train[:split_at])) > 1
        and len(np.unique(calibration_y)) > 1
    ):
        calibration_pipe.fit(X_train.iloc[:split_at], y_train[:split_at])
        val_probs_raw = calibration_pipe.predict_proba(calibration_X)[:, 1]
        eps = 1e-6
        clipped = np.clip(val_probs_raw, eps, 1.0 - eps)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        calibrator.fit(logits, calibration_y)
        use_calibrator = True

    pipe = _rain_classifier_pipeline()
    pipe.fit(X_train, y_train)
    return pipe, calibrator, use_calibrator


def _predict_rain_proba(pipe, calibrator, use_calibrator: bool, X: pd.DataFrame) -> np.ndarray:
    raw = pipe.predict_proba(X)[:, 1]
    if not use_calibrator:
        return raw
    eps = 1e-6
    clipped = np.clip(raw, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1]


def _regression_candidates(target: str) -> dict[str, Callable[[], Any]]:
    from agentweather.models.architectures import LSTMRegressor, SARIMAXRegressor

    source_col = target.removesuffix("_t24")
    return {
        "hist_gradient_boosting": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(
                max_iter=250,
                learning_rate=0.05,
                max_depth=7,
                random_state=42,
            )),
        ]),
        "random_forest": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=120,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=42,
            )),
        ]),
        "ridge": lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "sarimax": lambda: SARIMAXRegressor(source_col),
        "lstm": LSTMRegressor,
    }


def _predict_candidate(model: Any, X: pd.DataFrame, history: pd.DataFrame) -> np.ndarray:
    contextual_predict = getattr(model, "predict_with_context", None)
    if contextual_predict is not None:
        return contextual_predict(history, X)
    return model.predict(X)


def _regression_scores(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def train_and_evaluate(
    df: pd.DataFrame,
    artifacts_dir: str | Path = "artifacts",
    gap_hours: int = 24,
    candidate_families: tuple[str, ...] | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    out_dir = Path(artifacts_dir)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    previous_metrics_path = out_dir / "metrics.json"
    previous_metrics = (
        json.loads(previous_metrics_path.read_text(encoding="utf-8"))
        if previous_metrics_path.exists()
        else {}
    )

    splits = chronological_gap_split(df, gap_hours=gap_hours)
    feature_cols = select_feature_columns(df)
    if not feature_cols:
        raise ValueError("No numeric feature columns found for training.")
    if candidate_families is not None:
        available_families = set(_regression_candidates(TARGET_REGRESSION_COLS[0]))
        unknown_families = set(candidate_families) - available_families
        if unknown_families:
            raise ValueError(f"Unknown candidate model families: {sorted(unknown_families)}")
        if not candidate_families:
            raise ValueError("At least one candidate model family must be selected.")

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

    for target_index, target in enumerate(TARGET_REGRESSION_COLS, start=1):
        if target not in df.columns:
            continue
        train_mask = splits.train[target].notna()
        val_mask = splits.val[target].notna()
        test_mask = splits.test[target].notna()
        if not train_mask.any() or not val_mask.any() or not test_mask.any():
            continue

        model_path = models_dir / f"{target}.joblib"
        y_train = splits.train.loc[train_mask, target].to_numpy(dtype=float)
        y_val = splits.val.loc[val_mask, target].to_numpy(dtype=float)
        y_test = splits.test.loc[test_mask, target].to_numpy(dtype=float)
        candidates: dict[str, dict[str, Any]] = {}
        target_candidates = _regression_candidates(target)
        if candidate_families is not None:
            target_candidates = {
                family: factory
                for family, factory in target_candidates.items()
                if family in candidate_families
            }
        if progress:
            print(f"Training target {target} ({target_index}/{len(TARGET_REGRESSION_COLS)}).")
        for family, factory in target_candidates.items():
            if progress:
                print(f"  Evaluating {family}.")
            candidate = factory()
            candidate.fit(X_train.loc[train_mask], y_train)
            val_features = X_val.loc[val_mask]
            val_history = X_train
            val_pred = _predict_candidate(candidate, val_features, val_history)

            train_val_mask = pd.concat([train_mask, val_mask])
            train_val_features = pd.concat([X_train, X_val]).loc[train_val_mask]
            train_val_targets = pd.concat([
                splits.train.loc[:, target],
                splits.val.loc[:, target],
            ]).loc[train_val_mask].to_numpy(dtype=float)
            test_model = factory()
            test_model.fit(train_val_features, train_val_targets)
            test_features = X_test.loc[test_mask]
            test_history = pd.concat([X_train, X_val])
            test_pred = _predict_candidate(test_model, test_features, test_history)
            candidates[family] = {
                "pipeline": test_model,
                "validation_model": candidate,
                "val": _regression_scores(splits.val.loc[val_mask, target], val_pred),
                "test": _regression_scores(splits.test.loc[test_mask, target], test_pred),
            }

        best_family = min(candidates, key=lambda name: candidates[name]["val"]["rmse"])
        best = candidates[best_family]
        explanation_sample = X_val.loc[val_mask].head(500)
        explanation = permutation_importance(
            best["validation_model"],
            explanation_sample,
            splits.val.loc[val_mask, target].head(500),
            scoring="neg_root_mean_squared_error",
            n_repeats=3,
            random_state=42,
        )
        feature_importance = sorted(
            [
                {"feature": feature, "importance": float(importance)}
                for feature, importance in zip(feature_cols, explanation.importances_mean)
            ],
            key=lambda row: row["importance"],
            reverse=True,
        )[:10]
        source_col = target.removesuffix("_t24")
        val_baseline = _regression_scores(
            splits.val.loc[val_mask, target],
            splits.val.loc[val_mask, source_col].to_numpy(dtype=float),
        ) if source_col in splits.val.columns else None
        test_baseline = _regression_scores(
            splits.test.loc[test_mask, target],
            splits.test.loc[test_mask, source_col].to_numpy(dtype=float),
        ) if source_col in splits.test.columns else None

        prior_target_metrics = previous_metrics.get("regression", {}).get(target, {})
        prior_champion_rmse = prior_target_metrics.get(
            "champion_val_rmse", prior_target_metrics.get("val_rmse")
        )
        if prior_champion_rmse is None and model_path.exists():
            saved_model = joblib.load(model_path)
            prior_champion_rmse = saved_model.get("validation_rmse")
        promoted = (
            not model_path.exists()
            or prior_champion_rmse is None
            or best["val"]["rmse"] < float(prior_champion_rmse)
        )
        champion_family = best_family if promoted else prior_target_metrics.get("champion_family", "existing")
        champion_rmse = best["val"]["rmse"] if promoted else float(prior_champion_rmse)
        if promoted:
            joblib.dump(
                {
                    "pipeline": best["pipeline"],
                    "feature_cols": feature_cols,
                    "model_family": best_family,
                    "validation_rmse": best["val"]["rmse"],
                },
                model_path,
            )

        metrics["regression"][target] = {
            "model_family": best_family,
            "val_mae": best["val"]["mae"],
            "val_rmse": best["val"]["rmse"],
            "val_r2": best["val"]["r2"],
            "test_mae": best["test"]["mae"],
            "test_rmse": best["test"]["rmse"],
            "test_r2": best["test"]["r2"],
            "naive_val": val_baseline,
            "naive_test": test_baseline,
            "champion_family": champion_family,
            "champion_val_rmse": champion_rmse,
            "promoted": promoted,
            "feature_importance": feature_importance,
            "candidate_validation": {
                family: scores["val"] for family, scores in candidates.items()
            },
            "candidate_test": {
                family: scores["test"] for family, scores in candidates.items()
            },
            "artifact": str(model_path),
        }

    if RAIN_TARGET_COL in df.columns:
        if progress:
            print("Training the rain-probability classifier.")
        y_train = splits.train[RAIN_TARGET_COL].astype(int).to_numpy()
        y_val = splits.val[RAIN_TARGET_COL].astype(int).to_numpy()
        y_test = splits.test[RAIN_TARGET_COL].astype(int).to_numpy()

        pipe, calibrator, use_cal = _fit_calibrated_rain_model(X_train, y_train)
        val_probs = _predict_rain_proba(pipe, calibrator, use_cal, X_val)
        test_probs = _predict_rain_proba(pipe, calibrator, use_cal, X_test)

        rain_path = models_dir / "rain_24h_binary.joblib"
        val_scores = _regression_scores(
            pd.Series(y_val),
            val_probs,
        )
        test_scores = _regression_scores(
            pd.Series(y_test),
            test_probs,
        )
        val_brier = float(brier_score_loss(y_val, val_probs))
        prior_rain_metrics = previous_metrics.get("rain_classifier", {})
        prior_brier = prior_rain_metrics.get("champion_val_brier")
        if prior_brier is None and rain_path.exists():
            prior_model = joblib.load(rain_path)
            prior_brier = prior_model.get("validation_brier")
        promoted = (
            not rain_path.exists()
            or prior_brier is None
            or val_brier < float(prior_brier)
        )
        champion_brier = val_brier if promoted else float(prior_brier)
        if promoted:
            joblib.dump(
                {
                    "pipeline": pipe,
                    "calibrator": calibrator,
                    "use_calibrator": use_cal,
                    "feature_cols": feature_cols,
                    "rain_threshold_mm": 0.1,
                    "validation_brier": val_brier,
                },
                rain_path,
            )

        source_rain = X_val.loc[:, "rain_mm"].to_numpy(dtype=float)
        val_naive = _regression_scores(
            pd.Series(y_val),
            (source_rain >= 0.1).astype(float),
        )
        test_naive = _regression_scores(
            pd.Series(y_test),
            (X_test.loc[:, "rain_mm"].to_numpy(dtype=float) >= 0.1).astype(float),
        )
        rain_metrics: dict[str, Any] = {
            "val_brier": val_brier,
            "val_mae": val_scores["mae"],
            "val_rmse": val_scores["rmse"],
            "val_r2": val_scores["r2"],
            "test_brier": float(brier_score_loss(y_test, test_probs)),
            "test_mae": test_scores["mae"],
            "test_rmse": test_scores["rmse"],
            "test_r2": test_scores["r2"],
            "naive_val": val_naive,
            "naive_test": test_naive,
            "champion_val_brier": champion_brier,
            "promoted": promoted,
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
