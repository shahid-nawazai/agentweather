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
    args = parser.parse_args()

    load_dotenv()
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Missing dataset: {input_path}", file=sys.stderr)
        return 1

    df = pd.read_parquet(input_path)
    metrics = train_and_evaluate(df, artifacts_dir=args.artifacts_dir, gap_hours=args.gap_hours)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
