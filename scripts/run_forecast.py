from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from agentweather.graph import run_forecast_graph


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 6 t+24 forecast graph.")
    parser.add_argument("--features", default="data/backfill_features.parquet", help="Feature parquet path.")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Artifacts directory.")
    parser.add_argument("--out", default="artifacts/latest_forecast.json", help="Output JSON path.")
    parser.add_argument(
        "--enable-llm",
        action="store_true",
        default=None,
        help="Enable Groq calls for alert wording and the weather report.",
    )
    parser.add_argument(
        "--force-report",
        action="store_true",
        help="Generate today's weather report even if one has already been saved.",
    )
    args = parser.parse_args()

    load_dotenv()
    state = run_forecast_graph(
        features_path=args.features,
        artifacts_dir=args.artifacts_dir,
        enable_llm=args.enable_llm,
        force_report=args.force_report,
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
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
