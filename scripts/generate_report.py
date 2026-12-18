from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from agentweather.agents import read_jsonl
from agentweather.config import ROOT


def _read_metrics() -> dict[str, Any]:
    path = ROOT / "artifacts" / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _model_table(metrics: dict[str, Any]) -> str:
    rows = [
        "| Target | Champion | Validation RMSE | MAE | R2 | Naive RMSE | Test RMSE |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for target, result in metrics.get("regression", {}).items():
        naive = result.get("naive_val") or {}
        rows.append(
            "| {target} | {family} | {val_rmse} | {mae} | {r2} | {naive} | {test} |".format(
                target=target,
                family=result.get("champion_family", result.get("model_family", "not recorded")),
                val_rmse=result.get("champion_val_rmse", result.get("val_rmse", "n/a")),
                mae=result.get("val_mae", "n/a"),
                r2=result.get("val_r2", "n/a"),
                naive=naive.get("rmse", "n/a"),
                test=result.get("test_rmse", "n/a"),
            )
        )
    return "\n".join(rows) if len(rows) > 2 else "No training metrics are present yet."


def build_report() -> str:
    metrics = _read_metrics()
    alerts = read_jsonl("alerts.jsonl")
    alert_feedback = read_jsonl("alert_quality_feedback.jsonl")
    drift = read_jsonl("drift_log.jsonl")
    calls = read_jsonl("agent_call_log.jsonl")
    decisions = read_jsonl("agent_decision_log.jsonl")
    raw_path = ROOT / "data" / "raw_observations.parquet"
    sources = "no local raw-observation sample is available"
    if raw_path.is_file():
        import pandas as pd

        raw = pd.read_parquet(raw_path)
        if "source" in raw.columns:
            sources = ", ".join(
                f"{source}: {count}"
                for source, count in sorted(Counter(raw["source"].dropna()).items())
            )

    failed_calls = [call for call in calls if call.get("status") == "failed"]
    latencies = [
        float(call["latency_ms"])
        for call in calls
        if call.get("latency_ms") is not None
    ]
    drift_counts = Counter(event.get("drift_type", "unknown") for event in drift)
    requested_training = sum(event.get("action") == "request_training" for event in drift)
    alert_counts = Counter(alert.get("severity", "unknown") for alert in alerts)
    feedback_counts = Counter(item.get("judgement", "unknown") for item in alert_feedback)
    mean_latency = f"{mean(latencies):.1f} ms" if latencies else "not measured"
    candidate_families = sorted({
        family
        for result in metrics.get("regression", {}).values()
        for family in result.get("candidate_validation", {})
    })
    missing_targets = sorted(
        {"aqi_t24", "wind_dir_sin_t24", "wind_dir_cos_t24"}
        - set(metrics.get("regression", {}))
    )
    artifact_note = (
        "Saved metrics do not yet cover the current AQI and wind-direction targets "
        f"({', '.join(missing_targets)} missing). Run the daily pipeline to backfill, "
        "retrain, and replace these legacy artifacts."
        if missing_targets
        else "Saved metrics include AQI and both wind-direction components."
    )

    return f"""# AgentWeather System Report

Generated from the current local artifacts and activity logs. Regenerate after a daily training run and after collecting agent activity:

```powershell
python scripts\\generate_report.py
```

## Data sources and feature preparation

Open-Meteo provides historical and live weather and air-quality data. OpenWeather supplies optional current conditions and fallback values; AQICN readings are kept separately when a recent station is available. The latest local raw sample contains: {sources}.

Fusion uses Open-Meteo as primary and only fills the newest-hour gaps from OpenWeather. AQICN remains a separate feature source. Imputation flags each filled cell, rejects out-of-range values, linearly interpolates gaps up to three hours, uses the prior day's same hour for gaps up to 24 hours, assumes short precipitation gaps are dry, and leaves longer gaps missing.

Time features include local cyclical hour/day values; engineered metrics include lags, hourly differences, rolling means, and sine/cosine wind-direction features. Historical targets are joined by timestamp at t+24; the newest 24 hours are excluded from supervised targets.

## Model choices and evaluation

Configured candidates are Ridge, Random Forest, HistGradientBoosting, SARIMAX, and LSTM. Families present in saved candidate evaluations: {", ".join(candidate_families) if candidate_families else "none recorded"}. The target split is chronological with a 24-hour embargo. The persistence baseline uses the latest observed value as the forecast for the following day.

**Artifact status:** {artifact_note}

Measured results available in the saved metrics:

{_model_table(metrics)}

Metrics are read from the local `artifacts/metrics.json`; a blank table means training has not yet been run. Model explanations use permutation importance on validation data. Targets with no valid train/validation/test samples are skipped rather than fabricated.

## Agent, alert, and drift performance

- Agent decisions logged: {len(decisions)}.
- Rule-triggered alerts logged: {len(alerts)}. Severity counts: {dict(alert_counts) if alert_counts else "none"}.
- Alert feedback records: {len(alert_feedback)} ({dict(feedback_counts) if feedback_counts else "none"}). Human feedback is directional and should not be treated as independent ground truth or safety validation.
- Drift events: {len(drift)} ({dict(drift_counts) if drift_counts else "none"}). Drift-triggered training requests: {requested_training}.
- LLM calls: {len(calls)}; failures: {len(failed_calls)}; mean logged latency: {mean_latency}.
- Missing Groq credentials or disabled LLM calls use deterministic alert/report text. Failed calls are retained with status and error details.

## Issues and limitations

- AQICN coverage is location-dependent; no fresh station near Islamabad means the model relies on other sources for that run.
- OpenWeather is live-only in this implementation; backfill history comes from Open-Meteo.
- A public dashboard URL is not generated by this report. Configure Streamlit Community Cloud and Hopsworks secrets, then add the deployed URL to the project submission.
- Drift thresholds are operational triggers and require review/tuning against longer-running production logs.
"""


def main() -> int:
    report = build_report()
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / "AgentWeather_Report.md"
    path.write_text(report, encoding="utf-8")
    print(f"Report written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
