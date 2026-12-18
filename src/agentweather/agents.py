from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from agentweather.config import ROOT

LOG_DIR = ROOT / "data" / "logs"
PSI_THRESHOLD = 0.2
MODEL_DRIFT_MULTIPLIER = 1.5


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(filename: str, records: list[dict[str, Any]]) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / filename
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, default=str) + "\n")
    return path


def read_jsonl(filename: str) -> list[dict[str, Any]]:
    path = LOG_DIR / filename
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def forecast_ledger_records(forecast: dict[str, Any]) -> list[dict[str, Any]]:
    event_time = forecast["event_time_utc"]
    target_time = forecast["target_time_utc"]
    values = dict(forecast.get("predictions", {}))
    probability = forecast.get("rain_24h_probability")
    if probability is not None:
        values["rain_24h_probability"] = probability
    return [
        {
            "event_time": event_time,
            "target_time": target_time,
            "city": forecast.get("city", "Islamabad"),
            "metric": metric,
            "forecast": float(value),
        }
        for metric, value in values.items()
    ]


def _severity(metric: str, value: float, rain_probability: float | None) -> tuple[str, list[str]] | None:
    if metric == "aqi_t24":
        if value >= 201:
            return "very_unhealthy", ["general_public", "sensitive_groups", "outdoor_workers"]
        if value >= 151:
            return "unhealthy", ["general_public", "sensitive_groups", "outdoor_workers"]
        if value >= 101:
            return "sensitive_groups", ["sensitive_groups", "outdoor_workers"]
    elif metric == "temperature_c_t24":
        if value >= 40:
            return "extreme_heat", ["general_public", "sensitive_groups", "outdoor_workers"]
        if value <= -10:
            return "extreme_cold", ["general_public", "sensitive_groups", "outdoor_workers"]
    elif metric == "rain_mm_t24":
        if value >= 50 or (rain_probability is not None and rain_probability >= 0.7):
            return "heavy_rain", ["general_public", "sensitive_groups", "outdoor_workers"]
    elif metric == "humidity_pct_t24":
        if value >= 90 or value <= 15:
            return "humidity_extreme", ["general_public", "sensitive_groups", "outdoor_workers"]
    elif metric == "uv_index_t24":
        if value >= 11:
            return "extreme_uv", ["general_public", "sensitive_groups", "outdoor_workers"]
        if value >= 8:
            return "very_high_uv", ["general_public", "sensitive_groups", "outdoor_workers"]
    elif metric == "wind_speed_ms_t24":
        if value >= 20:
            return "severe_wind", ["general_public", "sensitive_groups", "outdoor_workers"]
        if value >= 15:
            return "high_wind", ["general_public", "outdoor_workers"]
    return None


def build_alerts(forecast: dict[str, Any]) -> list[dict[str, Any]]:
    predictions = forecast.get("predictions", {})
    rain_probability = forecast.get("rain_24h_probability")
    alerts = []
    for metric, value in predictions.items():
        result = _severity(metric, float(value), rain_probability)
        if result is None:
            continue
        severity, audiences = result
        alerts.append({
            "alert_id": str(uuid4()),
            "event_time": _utc_now(),
            "target_time": forecast.get("target_time_utc"),
            "city": forecast.get("city", "Islamabad"),
            "metric": metric,
            "value": float(value),
            "severity": severity,
            "audiences": audiences,
            "message": (
                f"{severity.replace('_', ' ').title()} forecast for "
                f"{forecast.get('city', 'Islamabad')}: {metric} is {float(value):.1f}."
            ),
        })
    return alerts


def _groq_call(agent: str, prompt: str, fallback: str) -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    call_id = str(uuid4())
    started = time.perf_counter()
    record: dict[str, Any] = {
        "call_id": call_id,
        "event_time": _utc_now(),
        "agent": agent,
        "model": model_name,
        "prompt": prompt,
    }

    if not api_key:
        record.update(response=fallback, latency_ms=0.0, status="skipped_no_api_key")
        append_jsonl("agent_call_log.jsonl", [record])
        return fallback

    try:
        from groq import Groq

        response = Groq(api_key=api_key, timeout=30, max_retries=1).chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=500,
            reasoning_effort="low",
        )
        content = response.choices[0].message.content
        if not content or not content.strip():
            raise ValueError("LLM returned an empty response.")
        record.update(
            response=content,
            latency_ms=(time.perf_counter() - started) * 1000,
            status="success",
        )
        append_jsonl("agent_call_log.jsonl", [record])
        return content.strip()
    except Exception as error:
        record.update(
            response="",
            error=f"{type(error).__name__}: {error}",
            latency_ms=(time.perf_counter() - started) * 1000,
            status="failed",
        )
        append_jsonl("agent_call_log.jsonl", [record])
        return fallback


def alert_agent(
    forecast: dict[str, Any],
    use_llm: bool = False,
    previous_alerts: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    alerts = build_alerts(forecast)
    if not alerts:
        return alerts
    previous_alerts = previous_alerts or {}
    for alert in alerts:
        key = (alert["metric"], alert["severity"])
        if key in previous_alerts:
            alert["alert_id"] = previous_alerts[key]["alert_id"]
            continue
        if not use_llm:
            continue
        prompt = (
            "Rewrite this rule-triggered weather alert as a concise, factual public safety message. "
            "Do not change its value, severity, or recommended audience.\n"
            + json.dumps(alert, ensure_ascii=True)
        )
        alert["message"] = _groq_call("alert", prompt, alert["message"])
    return alerts


def weather_report_agent(
    forecast: dict[str, Any],
    alerts: list[dict[str, Any]],
    use_llm: bool = False,
) -> str:
    predictions = forecast.get("predictions", {})
    fallback = (
        f"{forecast.get('city', 'Islamabad')} 24-hour outlook: "
        f"temperature {predictions.get('temperature_c_t24', float('nan')):.1f} C, "
        f"AQI {predictions.get('aqi_t24', float('nan')):.0f}, "
        f"wind {predictions.get('wind_speed_ms_t24', float('nan')):.1f} m/s. "
        + (
            f"{len(alerts)} public safety alert(s) are active."
            if alerts
            else "No configured hazard thresholds were crossed."
        )
    )
    prompt = (
        "Write one short, factual news-style weather report for the public. "
        "Do not invent data, and mention active alerts.\n"
        f"Forecast: {json.dumps(forecast, ensure_ascii=True)}\n"
        f"Alerts: {json.dumps(alerts, ensure_ascii=True)}"
    )
    if not use_llm:
        return fallback
    return _groq_call("weather_report", prompt, fallback)


def population_stability_index(reference: pd.Series, current: pd.Series) -> float | None:
    reference = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    current = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if len(reference) < 20 or len(current) < 5:
        return None
    quantiles = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
    if len(quantiles) < 3:
        low = float(np.min(reference))
        high = float(np.max(reference))
        if low == high:
            edges = np.array([
                -np.inf,
                np.nextafter(low, -np.inf),
                np.nextafter(high, np.inf),
                np.inf,
            ])
        else:
            edges = np.array([-np.inf, (low + high) / 2.0, np.inf])
    else:
        edges = np.concatenate(([-np.inf], quantiles[1:-1], [np.inf]))
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_dist = np.clip(ref_counts / len(reference), 1e-6, None)
    cur_dist = np.clip(cur_counts / len(current), 1e-6, None)
    return float(np.sum((cur_dist - ref_dist) * np.log(cur_dist / ref_dist)))


def data_drift_agent(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    threshold: float = PSI_THRESHOLD,
) -> list[dict[str, Any]]:
    events = []
    shared = reference.select_dtypes(include=[np.number]).columns.intersection(
        current.select_dtypes(include=[np.number]).columns
    )
    for metric in shared:
        score = population_stability_index(reference[metric], current[metric])
        if score is None or score < threshold:
            continue
        events.append({
            "drift_id": str(uuid4()),
            "event_time": _utc_now(),
            "metric": metric,
            "drift_type": "data",
            "score": score,
            "threshold": threshold,
            "action": "request_training",
        })
    return events


def model_drift_event(
    metric: str,
    recent_errors: list[float],
    validation_rmse: float,
    multiplier: float = MODEL_DRIFT_MULTIPLIER,
) -> dict[str, Any] | None:
    if not recent_errors or validation_rmse <= 0:
        return None
    recent_rmse = float(np.sqrt(np.mean(np.square(recent_errors))))
    threshold = validation_rmse * multiplier
    if recent_rmse <= threshold:
        return None
    return {
        "drift_id": str(uuid4()),
        "event_time": _utc_now(),
        "metric": metric,
        "drift_type": "model",
        "score": recent_rmse,
        "threshold": threshold,
        "action": "request_training",
    }
