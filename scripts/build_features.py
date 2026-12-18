from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from dotenv import load_dotenv

from agentweather.features import (
    FeatureStoreClient,
    HopsworksConfig,
    WEATHER_FEATURES_LIVE_VERSION,
    build_features,
)


def load_settings() -> dict[str, Any]:
    settings_path = Path("config/settings.yaml")
    if not settings_path.exists():
        return {}
    with settings_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


def resolve_timezone(settings: dict[str, Any]) -> str:
    city_cfg = settings.get("city")
    if isinstance(city_cfg, dict):
        tz = city_cfg.get("timezone")
        if isinstance(tz, str) and tz.strip():
            return tz.strip()

    tz_top = settings.get("timezone")
    if isinstance(tz_top, str) and tz_top.strip():
        return tz_top.strip()

    project_cfg = settings.get("project")
    if isinstance(project_cfg, dict):
        tz_proj = project_cfg.get("timezone")
        if isinstance(tz_proj, str) and tz_proj.strip():
            return tz_proj.strip()

    print(
        "Warning: could not find city.timezone in config/settings.yaml; defaulting to Asia/Karachi.",
        file=sys.stderr,
    )
    return "Asia/Karachi"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build features and upsert to Hopsworks.")
    parser.add_argument(
        "--input",
        default="data/fused_hourly.parquet",
        help="Path to fused hourly parquet or csv from Stage 2.",
    )
    parser.add_argument(
        "--raw-input",
        default="data/raw_observations.parquet",
        help="Optional path to raw observations parquet or csv.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute features and write local preview without Hopsworks insert.",
    )
    args = parser.parse_args()

    load_dotenv()
    settings = load_settings()
    tz = resolve_timezone(settings)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Missing input file: {input_path}", file=sys.stderr)
        return 1

    fused_df = (
        pd.read_parquet(input_path)
        if input_path.suffix == ".parquet"
        else pd.read_csv(input_path)
    )
    features_df = build_features(fused_df, timezone=tz)

    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_path = out_dir / "weather_features.parquet"
    features_df.to_parquet(preview_path, index=False)
    print(f"Built {len(features_df)} feature rows x {len(features_df.columns)} cols -> {preview_path}")

    if args.dry_run:
        print("Dry run enabled; skipping Hopsworks upsert.")
        return 0

    client = FeatureStoreClient(HopsworksConfig.from_env())
    raw_path = Path(args.raw_input)
    if raw_path.exists():
        raw_df = (
            pd.read_parquet(raw_path)
            if raw_path.suffix == ".parquet"
            else pd.read_csv(raw_path)
        )
        raw_df["event_time"] = pd.to_datetime(raw_df["event_time"], utc=True)
        client.upsert_raw_observations(raw_df, version=1)
        print(f"Upserted {len(raw_df)} rows to raw_observations v1")

    client.upsert_weather_features(features_df, version=WEATHER_FEATURES_LIVE_VERSION)
    print(f"Upserted {len(features_df)} rows to weather_features v{WEATHER_FEATURES_LIVE_VERSION}")
    return 0


if __name__ == "__main__":
    sys.exit(main())