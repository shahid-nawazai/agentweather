from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from agentweather.features import FeatureStoreClient, HopsworksConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Retry staged Hopsworks pending parquet uploads.")
    parser.add_argument("--data-dir", default="data", help="Directory holding pending_hopsworks_*.parquet files.")
    args = parser.parse_args()

    load_dotenv()
    data_dir = Path(args.data_dir)
    staged = sorted(data_dir.glob("pending_hopsworks_*.parquet"))
    if not staged:
        print("No staged Hopsworks parquet files found.")
        return 0

    client = FeatureStoreClient(HopsworksConfig.from_env())
    for path in staged:
        df = pd.read_parquet(path)
        name = path.stem.removeprefix("pending_hopsworks_")
        if "_v" in name:
            fg_name, ver_str = name.rsplit("_v", 1)
            version = int(ver_str)
        else:
            fg_name, version = name, 1

        print(f"Flushing {len(df)} rows from {path} -> {fg_name} v{version}")
        if fg_name == "raw_observations":
            client.upsert_raw_observations(df, version=version)
        else:
            client.upsert_weather_features(df, version=version)

    return 0


if __name__ == "__main__":
    sys.exit(main())
