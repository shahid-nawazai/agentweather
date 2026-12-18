from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from agentweather.data.backfill import run_backfill
from agentweather.features import (
    FeatureStoreClient,
    HopsworksConfig,
    WEATHER_FEATURES_TRAINING_VERSION,
)


def load_settings() -> dict[str, Any]:
    path = Path("config/settings.yaml")
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


def resolve_city_config(settings: dict[str, Any]) -> tuple[str, float, float, str]:
    city_cfg = settings.get("city")
    if isinstance(city_cfg, dict):
        name = str(city_cfg.get("name", "Islamabad"))
        lat = float(city_cfg.get("latitude", 33.69))
        lon = float(city_cfg.get("longitude", 73.05))
        tz = str(city_cfg.get("timezone", "Asia/Karachi"))
        return name, lat, lon, tz
    return "Islamabad", 33.69, 73.05, "Asia/Karachi"


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill Open-Meteo history and build 24h targets.")
    parser.add_argument("--start-date", default="2022-08-01", help="YYYY-MM-DD archive start date.")
    parser.add_argument("--end-date", default=None, help="Optional YYYY-MM-DD archive end date.")
    parser.add_argument("--dry-run", action="store_true", help="Save local parquet without Hopsworks insert.")
    args = parser.parse_args()

    load_dotenv()
    settings = load_settings()
    city, lat, lon, tz = resolve_city_config(settings)

    feats, dataset = run_backfill(
        city=city,
        lat=lat,
        lon=lon,
        timezone_name=tz,
        start_date=args.start_date,
        end_date=args.end_date,
    )

    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    features_path = out_dir / "backfill_features.parquet"
    targets_path = out_dir / "backfill_targets.parquet"
    feats.to_parquet(features_path, index=False)
    dataset.to_parquet(targets_path, index=False)

    print(f"Built {len(feats)} feature rows -> {features_path}")
    print(f"Built {len(dataset)} supervised t+24 rows -> {targets_path}")

    if args.dry_run:
        print("Dry run enabled; skipping Hopsworks upsert.")
        return 0

    client = FeatureStoreClient(HopsworksConfig.from_env())
    client.upsert_weather_features(dataset, version=WEATHER_FEATURES_TRAINING_VERSION)
    print(
        f"Upserted {len(dataset)} rows to weather_features "
        f"v{WEATHER_FEATURES_TRAINING_VERSION} (with t+24 targets)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
