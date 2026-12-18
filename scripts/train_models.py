from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from agentweather.models import train_and_evaluate


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Stage 5 weather and calibrated rain models.")
    parser.add_argument("--input", default="data/backfill_targets.parquet", help="Supervised dataset path.")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Output directory for models/metrics.")
    parser.add_argument("--gap-hours", type=int, default=24, help="Embargo gap between splits in hours.")
    parser.add_argument(
        "--from-feature-store",
        action="store_true",
        help="Read supervised rows from the Hopsworks training weather_features group.",
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="Register promoted models in the Hopsworks Model Registry.",
    )
    args = parser.parse_args()

    load_dotenv()
    client = None
    if args.from_feature_store or args.register:
        from agentweather.features import FeatureStoreClient, HopsworksConfig

        client = FeatureStoreClient(HopsworksConfig.from_env())
    if args.from_feature_store:
        df = client.read_weather_features()
    else:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"Missing dataset: {input_path}", file=sys.stderr)
            return 1
        df = pd.read_parquet(input_path)

    metrics = train_and_evaluate(df, artifacts_dir=args.artifacts_dir, gap_hours=args.gap_hours)
    if args.register:
        if client is None:
            raise RuntimeError("Hopsworks client was not initialized for model registration.")
        for target, result in metrics["regression"].items():
            if not result["promoted"]:
                continue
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
                    f"24-hour-ahead {target} model selected by chronological validation RMSE. "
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
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
