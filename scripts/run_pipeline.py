from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from agentweather.config import EXTRA_COLS, LAT, LON, PRIMARY_COLS, ROOT, SETTINGS
from agentweather.data.backfill import run_backfill
from agentweather.features import (
    FeatureStoreClient,
    HopsworksConfig,
    WEATHER_FEATURES_LIVE_VERSION,
    WEATHER_FEATURES_TRAINING_VERSION,
    build_features,
)
from agentweather.graph import run_forecast_graph
from agentweather.models import TARGET_REGRESSION_COLS, train_and_evaluate

RAW_OPENWEATHER = {
    "ow_temp_c": "ow_temp_c",
    "ow_humidity_pct": "ow_humidity_pct",
    "ow_pressure_hpa": "ow_pressure_hpa",
    "ow_wind_speed_ms": "ow_wind_speed_ms",
    "ow_wind_dir_deg": "ow_wind_dir_deg",
    "ow_cloud_pct": "ow_cloud_pct",
    "ow_precip_mm": "ow_precip_mm",
    "ow_pm2_5": "ow_pm2_5",
    "ow_pm10": "ow_pm10",
    "ow_aqi_us": "ow_aqi_us",
    "ow_aqi_index": "ow_aqi_index",
}


def _city_settings() -> tuple[str, str]:
    city_setting = SETTINGS.get("city")
    if isinstance(city_setting, dict):
        city = str(city_setting.get("name", "Islamabad"))
        timezone_name = str(city_setting.get("timezone", SETTINGS.get("timezone", "Asia/Karachi")))
        return city, timezone_name
    return "Islamabad", str(SETTINGS.get("timezone", "Asia/Karachi"))


def _raw_observations(table: pd.DataFrame, city: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for event_time, row in table.iterrows():
        primary = {
            column: row[column]
            for column in PRIMARY_COLS + EXTRA_COLS
            if column in row.index and pd.notna(row[column])
        }
        if primary:
            rows.append({
                "city": city,
                "source": "open_meteo",
                "event_time": event_time,
                **primary,
            })

        openweather = {
            column: row[column]
            for column in RAW_OPENWEATHER
            if column in row.index and pd.notna(row[column])
        }
        if openweather:
            rows.append({
                "city": city,
                "source": "openweather",
                "event_time": event_time,
                **openweather,
            })

        aqicn = {
            column: row[column]
            for column in ("aqicn_aqi", "aqicn_pm25")
            if column in row.index and pd.notna(row[column])
        }
        if aqicn:
            rows.append({
                "city": city,
                "source": "aqicn",
                "event_time": event_time,
                **aqicn,
                "aqicn_status": row.get("aqicn_status", "unknown"),
            })
    return pd.DataFrame(rows)


def _connect_feature_store(offline: bool) -> FeatureStoreClient | None:
    if offline:
        return None
    return FeatureStoreClient(HopsworksConfig.from_env())


def _download_models(client: FeatureStoreClient) -> bool:
    model_dir = ROOT / "artifacts" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    available = False
    for target in [*TARGET_REGRESSION_COLS, "rain_24h_binary"]:
        path = model_dir / f"{target}.joblib"
        if path.exists():
            available = True
        try:
            client.download_latest_model(f"agentweather_{target}", path)
            available = True
        except FileNotFoundError as error:
            print(f"Model unavailable ({target}): {error}")
    return available


def _restore_activity_logs(client: FeatureStoreClient) -> None:
    log_files = {
        "forecast_ledger": "forecast_ledger.jsonl",
        "alert_log": "alerts.jsonl",
        "alert_quality_feedback": "alert_quality_feedback.jsonl",
        "weather_report_log": "weather_reports.jsonl",
        "drift_log": "drift_log.jsonl",
        "agent_call_log": "agent_call_log.jsonl",
        "agent_decision_log": "agent_decision_log.jsonl",
    }
    log_dir = ROOT / "data" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for group_name, filename in log_files.items():
        records = client.read_feature_group(group_name)
        if records.empty:
            continue
        path = log_dir / filename
        path.write_text(
            records.to_json(orient="records", lines=True, date_format="iso"),
            encoding="utf-8",
        )


def _train(
    client: FeatureStoreClient | None,
    start_date: str,
    end_date: str | None,
    offline: bool,
    fast_drift: bool = False,
) -> dict[str, Any]:
    candidate_families = None
    if fast_drift:
        start_date = (datetime.now(timezone.utc) - timedelta(days=180)).date().isoformat()
        candidate_families = ("hist_gradient_boosting", "ridge")
        print(
            "Fast drift retraining: using the latest 180 days and "
            "HistGradientBoosting/Ridge candidates."
        )

    city, timezone_name = _city_settings()
    print(f"Fetching historical training data from {start_date}.")
    features, dataset = run_backfill(
        city=city,
        lat=LAT,
        lon=LON,
        timezone_name=timezone_name,
        start_date=start_date,
        end_date=end_date,
    )
    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    features.to_parquet(data_dir / "backfill_features.parquet", index=False)
    dataset.to_parquet(data_dir / "backfill_targets.parquet", index=False)

    training_data = dataset
    if client is not None:
        client.upsert_weather_features(dataset, version=WEATHER_FEATURES_TRAINING_VERSION)
        if not fast_drift:
            training_data = client.read_weather_features(version=WEATHER_FEATURES_TRAINING_VERSION)

    print(f"Training on {len(training_data):,} supervised rows.")
    metrics = train_and_evaluate(
        training_data,
        artifacts_dir=ROOT / "artifacts",
        candidate_families=candidate_families,
        progress=fast_drift,
    )
    if client is not None and not offline:
        for target, result in metrics["regression"].items():
            if result["promoted"]:
                client.register_model(
                    name=f"agentweather_{target}",
                    model_path=result["artifact"],
                    metrics={
                        "validation_rmse": result["champion_val_rmse"],
                        "validation_mae": result["val_mae"],
                        "validation_r2": result["val_r2"],
                        "test_rmse": result["test_rmse"],
                        "test_mae": result["test_mae"],
                        "test_r2": result["test_r2"],
                    },
                    description=(
                        f"24-hour-ahead {target}, selected by chronological validation RMSE. "
                        f"Model family: {result['champion_family']}."
                    ),
                )
        rain = metrics.get("rain_classifier", {})
        if rain.get("promoted"):
            client.register_model(
                name="agentweather_rain_24h_binary",
                model_path=rain["artifact"],
                metrics={
                    "validation_brier": rain["champion_val_brier"],
                    "validation_rmse": rain["val_rmse"],
                    "test_brier": rain["test_brier"],
                    "test_rmse": rain["test_rmse"],
                },
                description=(
                    "24-hour rain probability model, selected by validation Brier score. "
                    "Model family: hist_gradient_boosting."
                ),
            )
    return metrics


def run_hourly(client: FeatureStoreClient | None, offline: bool, enable_llm: bool | None) -> None:
    from agentweather.pipeline import build_live_frame

    city, timezone_name = _city_settings()
    table, imputation_report, notes = build_live_frame(hours_back=48)
    for note in notes:
        print(f"WARNING: {note}")
    print("Imputation summary:")
    print(imputation_report[imputation_report["hours"] > 0].to_string(index=False))

    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(data_dir / "live_sample.csv")
    raw = _raw_observations(table, city)
    raw.to_parquet(data_dir / "raw_observations.parquet", index=False)
    fused = table.reset_index().rename(columns={"time": "event_time"})
    fused["city"] = city
    features = build_features(fused, timezone=timezone_name, default_city=city)
    features.to_parquet(data_dir / "weather_features.parquet", index=False)

    if client is not None:
        client.upsert_raw_observations(raw, version=1)
        client.upsert_weather_features(features, version=WEATHER_FEATURES_LIVE_VERSION)
        _restore_activity_logs(client)
        if not _download_models(client):
            print("Forecast skipped; train and register models before the next hourly run.")
            return
        training_features = client.read_weather_features(version=WEATHER_FEATURES_TRAINING_VERSION)
        training_features.to_parquet(data_dir / "backfill_features.parquet", index=False)

    state = run_forecast_graph(
        features_path=data_dir / "weather_features.parquet",
        reference_features_path=data_dir / "backfill_features.parquet",
        artifacts_dir=ROOT / "artifacts",
        enable_llm=enable_llm,
    )
    payload = {
        "engine": state.get("engine"),
        "summary": state.get("summary"),
        "forecast": state.get("forecast"),
        "alerts": state.get("alerts", []),
        "weather_report": state.get("weather_report"),
        "drift_events": state.get("drift_events", []),
        "training_requested": state.get("training_requested", False),
    }
    out_path = ROOT / "artifacts" / "latest_forecast.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))

    if state.get("training_requested"):
        print("Drift threshold crossed; starting fast additional training.")
        _train(client, "2022-08-01", None, offline, fast_drift=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AgentWeather ingestion, forecast, or training.")
    parser.add_argument("--mode", choices=("hourly", "daily"), required=True)
    parser.add_argument("--start-date", default="2022-08-01")
    parser.add_argument("--end-date")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Train on the latest 180 days using Ridge and HistGradientBoosting.",
    )
    parser.add_argument("--offline", action="store_true", help="Skip Hopsworks reads/writes and registry.")
    parser.add_argument("--enable-llm", action="store_true", default=None)
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    client = _connect_feature_store(args.offline)
    if args.mode == "hourly":
        run_hourly(client, args.offline, args.enable_llm)
    else:
        metrics = _train(
            client,
            args.start_date,
            args.end_date,
            args.offline,
            fast_drift=args.fast,
        )
        print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
