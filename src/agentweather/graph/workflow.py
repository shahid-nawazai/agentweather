from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, TypedDict
from uuid import uuid4

import pandas as pd

from agentweather.agents import (
    alert_agent,
    append_jsonl,
    data_drift_agent,
    forecast_ledger_records,
    model_drift_event,
    read_jsonl,
    weather_report_agent,
)
from agentweather.graph.inference import ForecastBundle
from agentweather.models.train import select_feature_columns

try:
    from langgraph.graph import END, StateGraph
    HAS_LANGGRAPH = True
except ImportError:
    END = "__end__"
    StateGraph = None
    HAS_LANGGRAPH = False


class WeatherGraphState(TypedDict, total=False):
    features_path: str
    reference_features_path: str
    artifacts_dir: str
    enable_llm: bool
    force_report: bool
    agent_call_start: int
    features_df: pd.DataFrame
    forecast: dict[str, Any]
    alerts: list[dict[str, Any]]
    new_alerts: list[dict[str, Any]]
    weather_report: str
    report_record: dict[str, Any]
    drift_events: list[dict[str, Any]]
    training_requested: bool
    agent_decisions: list[dict[str, Any]]
    summary: str
    engine: str


def _decision(agent: str, action: str, details: Any) -> dict[str, Any]:
    decision = {
        "decision_id": str(uuid4()),
        "event_time": pd.Timestamp.now(tz="UTC").isoformat(),
        "agent": agent,
        "action": action,
        "details": json.dumps(details, default=str),
    }
    append_jsonl("agent_decision_log.jsonl", [decision])
    return decision


def _load_features_node(state: WeatherGraphState) -> WeatherGraphState:
    path = Path(state.get("features_path", "data/backfill_features.parquet"))
    if not path.exists():
        fallback = Path("data/weather_features.parquet")
        path = fallback if fallback.exists() else path
    if not path.exists():
        raise FileNotFoundError(f"No feature parquet found at {path}")
    df = pd.read_parquet(path)
    if df.empty:
        raise ValueError(f"Feature parquet contains no rows: {path}")
    return {"features_df": df}


def _predict_node(state: WeatherGraphState) -> WeatherGraphState:
    artifacts_dir = state.get("artifacts_dir", "artifacts")
    bundle = ForecastBundle(artifacts_dir=artifacts_dir)
    forecast = bundle.predict_latest(state["features_df"])
    ledger = forecast_ledger_records(forecast)
    append_jsonl("forecast_ledger.jsonl", ledger)
    decision = _decision("forecast", "forecast_created", forecast)
    decisions = [*state.get("agent_decisions", []), decision]
    return {"forecast": forecast, "agent_decisions": decisions}


def _alert_node(state: WeatherGraphState) -> WeatherGraphState:
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1)
    previous_alerts: dict[tuple[str, str], dict[str, Any]] = {}
    for previous in read_jsonl("alerts.jsonl"):
        event_time = pd.to_datetime(previous["event_time"], utc=True)
        if event_time >= cutoff:
            previous_alerts[(previous["metric"], previous["severity"])] = previous
    alerts = alert_agent(
        state["forecast"],
        use_llm=state.get("enable_llm", False),
        previous_alerts=previous_alerts,
    )
    new_alerts = [
        alert for alert in alerts
        if (alert["metric"], alert["severity"]) not in previous_alerts
    ]
    for alert in new_alerts:
        append_jsonl("alerts.jsonl", [alert])
    decision = _decision(
        "alert",
        "alerts_created" if alerts else "no_thresholds_crossed",
        {"active_alerts": alerts, "new_alerts": new_alerts},
    )
    return {
        "alerts": alerts,
        "new_alerts": new_alerts,
        "agent_decisions": [*state.get("agent_decisions", []), decision],
    }


def _report_node(state: WeatherGraphState) -> WeatherGraphState:
    today = pd.Timestamp.now(tz="UTC").date()
    previous_reports = sorted(
        read_jsonl("weather_reports.jsonl"),
        key=lambda record: str(record.get("event_time", "")),
    )
    report_today = any(
        pd.to_datetime(record["event_time"], utc=True).date() == today
        for record in previous_reports
    )
    should_refresh = (
        state.get("force_report", False)
        or not report_today
        or bool(state.get("new_alerts"))
    )
    if not should_refresh:
        latest = previous_reports[-1]
        return {
            "weather_report": latest["report"],
            "report_record": {},
            "agent_decisions": state.get("agent_decisions", []),
        }

    report = weather_report_agent(
        state["forecast"],
        state.get("alerts", []),
        use_llm=state.get("enable_llm", False),
    )
    report_record = {
        "event_time": pd.Timestamp.now(tz="UTC").isoformat(),
        "city": state["forecast"].get("city", "Islamabad"),
        "target_time": state["forecast"].get("target_time_utc"),
        "report": report,
        "alert_count": len(state.get("alerts", [])),
    }
    append_jsonl("weather_reports.jsonl", [report_record])
    decision = _decision("weather_report", "report_created", report_record)
    return {
        "weather_report": report,
        "report_record": report_record,
        "agent_decisions": [*state.get("agent_decisions", []), decision],
    }


def _actual_value(row: pd.Series, metric: str) -> float | None:
    actual_column = {
        "wind_direction_deg_t24": "wind_dir_deg",
        "rain_24h_probability": "rain_mm",
    }.get(metric, metric.removesuffix("_t24"))
    if actual_column not in row.index or pd.isna(row[actual_column]):
        return None
    value = float(row[actual_column])
    if metric == "rain_24h_probability":
        return float(value >= 0.1)
    return value


def _recent_model_errors(
    features: pd.DataFrame,
    ledger: list[dict[str, Any]],
) -> dict[str, list[float]]:
    observed = features.copy()
    observed["event_time"] = pd.to_datetime(observed["event_time"], utc=True)
    observed = observed.drop_duplicates("event_time", keep="last").set_index("event_time")
    latest = observed.index.max()
    cutoff = latest - pd.Timedelta(days=7)
    errors: dict[str, list[float]] = {}
    for record in ledger:
        target_time = pd.to_datetime(record["target_time"], utc=True)
        if target_time < cutoff or target_time > latest or target_time not in observed.index:
            continue
        metric = record["metric"]
        actual = _actual_value(observed.loc[target_time], metric)
        if actual is None:
            continue
        predicted = float(record["forecast"])
        error = abs((predicted - actual + 180.0) % 360.0 - 180.0) if metric == "wind_direction_deg_t24" else predicted - actual
        errors.setdefault(metric, []).append(float(error))
    return errors


def _drift_node(state: WeatherGraphState) -> WeatherGraphState:
    features = state["features_df"].copy()
    feature_columns = select_feature_columns(features)
    current = features.tail(24)
    reference_path = Path(state.get("reference_features_path", "data/backfill_features.parquet"))
    drift_events: list[dict[str, Any]] = []
    if reference_path.exists():
        reference = pd.read_parquet(reference_path)
        common = [column for column in feature_columns if column in reference.columns]
        if common:
            drift_events.extend(data_drift_agent(reference[common], current[common]))
    else:
        drift_events.append({
            "drift_id": str(uuid4()),
            "event_time": pd.Timestamp.now(tz="UTC").isoformat(),
            "metric": "all",
            "drift_type": "data",
            "score": None,
            "threshold": 0.2,
            "action": "skipped_missing_reference",
        })

    metrics_path = Path(state.get("artifacts_dir", "artifacts")) / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        validation = metrics.get("regression", {})
        for metric, errors in _recent_model_errors(features, read_jsonl("forecast_ledger.jsonl")).items():
            if metric == "wind_direction_deg_t24":
                sin_metrics = validation.get("wind_dir_sin_t24", {})
                cos_metrics = validation.get("wind_dir_cos_t24", {})
                sin_rmse = sin_metrics.get("champion_val_rmse", sin_metrics.get("val_rmse"))
                cos_rmse = cos_metrics.get("champion_val_rmse", cos_metrics.get("val_rmse"))
                validation_rmse = (
                    float((sin_rmse**2 + cos_rmse**2) ** 0.5 * 180.0 / 3.141592653589793)
                    if sin_rmse is not None and cos_rmse is not None
                    else None
                )
            elif metric == "rain_24h_probability":
                validation_rmse = metrics.get("rain_classifier", {}).get("val_rmse")
            else:
                target_metrics = validation.get(metric, {})
                validation_rmse = target_metrics.get(
                    "champion_val_rmse",
                    target_metrics.get("val_rmse"),
                )
            if validation_rmse is not None:
                event = model_drift_event(
                    metric,
                    errors,
                    float(validation_rmse),
                )
                if event is not None:
                    drift_events.append(event)

    for event in drift_events:
        append_jsonl("drift_log.jsonl", [event])
    training_requested = any(event["action"] == "request_training" for event in drift_events)
    decision = _decision(
        "drift",
        "training_requested" if training_requested else "drift_checked",
        drift_events,
    )
    return {
        "drift_events": drift_events,
        "training_requested": training_requested,
        "agent_decisions": [*state.get("agent_decisions", []), decision],
    }


def _persist_feature_store_logs(state: WeatherGraphState) -> WeatherGraphState:
    if os.getenv("HOPSWORKS_LOGS_ENABLED", "").lower() != "true":
        return {}

    from agentweather.features import FeatureStoreClient, HopsworksConfig

    client = FeatureStoreClient(HopsworksConfig.from_env())
    client.upsert_forecast_ledger(pd.DataFrame(forecast_ledger_records(state["forecast"])))
    alerts = state.get("new_alerts", [])
    if alerts:
        alerts_df = pd.DataFrame(alerts)
        alerts_df["audiences"] = alerts_df["audiences"].map(json.dumps)
        client.upsert_alert_log(alerts_df)
    calls = read_jsonl("agent_call_log.jsonl")[state.get("agent_call_start", 0):]
    if calls:
        client.upsert_agent_call_log(pd.DataFrame(calls))
    drift = state.get("drift_events", [])
    if drift:
        client.upsert_drift_log(pd.DataFrame(drift))

    report_record = state.get("report_record")
    if report_record:
        client.upsert_weather_reports(pd.DataFrame([report_record]))

    decisions = state.get("agent_decisions", [])
    if decisions:
        decisions_df = pd.DataFrame(decisions)
        client.upsert_agent_decision_log(decisions_df)
    return {}


def _format_summary_node(state: WeatherGraphState) -> WeatherGraphState:
    fc = state["forecast"]
    preds = fc.get("predictions", {})
    rain_p = fc.get("rain_24h_probability")
    rain_str = f"{rain_p:.1%}" if isinstance(rain_p, (int, float)) else "n/a"
    direction = preds.get("wind_direction_deg_t24")
    wind_str = f"{preds.get('wind_speed_ms_t24', float('nan')):.1f} m/s"
    if isinstance(direction, (int, float)):
        wind_str += f" at {direction:.0f} degrees"
    summary = (
        f"{fc.get('city', 'Islamabad')} t+24h ({fc.get('target_time_utc')}): "
        f"AQI={preds.get('aqi_t24', float('nan')):.0f}, "
        f"temp={preds.get('temperature_c_t24', float('nan')):.1f} C, "
        f"humidity={preds.get('humidity_pct_t24', float('nan')):.0f}%, "
        f"wind={wind_str}, "
        f"rain={preds.get('rain_mm_t24', float('nan')):.2f} mm (P>=0.1mm: {rain_str}), "
        f"PM2.5={preds.get('pm2_5_t24', float('nan')):.1f}, "
        f"UV={preds.get('uv_index_t24', float('nan')):.1f}"
    )
    return {"summary": summary}


def run_forecast_graph(
    features_path: str | Path = "data/backfill_features.parquet",
    artifacts_dir: str | Path = "artifacts",
    reference_features_path: str | Path = "data/backfill_features.parquet",
    enable_llm: bool | None = None,
    force_report: bool = False,
) -> dict[str, Any]:
    initial_state: WeatherGraphState = {
        "features_path": str(features_path),
        "reference_features_path": str(reference_features_path),
        "artifacts_dir": str(artifacts_dir),
        "enable_llm": (
            os.getenv("AGENTWEATHER_ENABLE_LLM", "").lower() == "true"
            if enable_llm is None
            else enable_llm
        ),
        "force_report": force_report,
        "agent_call_start": len(read_jsonl("agent_call_log.jsonl")),
        "agent_decisions": [],
    }

    if HAS_LANGGRAPH and StateGraph is not None:
        builder = StateGraph(WeatherGraphState)
        builder.add_node("load_features", _load_features_node)
        builder.add_node("forecast", _predict_node)
        builder.add_node("alerts", _alert_node)
        builder.add_node("weather_report", _report_node)
        builder.add_node("drift", _drift_node)
        builder.add_node("format_summary", _format_summary_node)
        builder.add_node("persist_logs", _persist_feature_store_logs)
        builder.set_entry_point("load_features")
        builder.add_edge("load_features", "forecast")
        builder.add_edge("forecast", "alerts")
        builder.add_edge("alerts", "weather_report")
        builder.add_edge("weather_report", "drift")
        builder.add_edge("drift", "format_summary")
        builder.add_edge("format_summary", "persist_logs")
        builder.add_edge("persist_logs", END)
        result = builder.compile().invoke(initial_state)
        result["engine"] = "langgraph"
        return result

    state = {**initial_state, **_load_features_node(initial_state)}
    for node in (
        _predict_node,
        _alert_node,
        _report_node,
        _drift_node,
        _format_summary_node,
        _persist_feature_store_logs,
    ):
        state.update(node(state))
    state["engine"] = "sequential_fallback"
    return state
