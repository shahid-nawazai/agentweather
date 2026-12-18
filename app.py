from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="AgentWeather", layout="wide")


def _inject_streamlit_secrets() -> None:
    try:
        secrets = st.secrets
        for key in ("HOPSWORKS_HOST", "HOPSWORKS_PROJECT", "HOPSWORKS_API_KEY"):
            if key in secrets:
                os.environ[key] = str(secrets[key])
    except FileNotFoundError:
        return


def _local_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _local_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@st.cache_resource
def _feature_store_client():
    from agentweather.features import FeatureStoreClient, HopsworksConfig

    return FeatureStoreClient(HopsworksConfig.from_env())


@st.cache_data(ttl=300)
def _remote_group(name: str, version: int = 1) -> pd.DataFrame:
    return _feature_store_client().read_feature_group(name, version)


def _forecast_from_ledger(frame: pd.DataFrame) -> dict[str, Any] | None:
    if frame.empty:
        return None
    latest = frame.sort_values("event_time").iloc[-1]
    same_run = frame[frame["event_time"] == latest["event_time"]]
    predictions: dict[str, float] = {}
    rain_probability = None
    for row in same_run.to_dict("records"):
        metric = row["metric"]
        if metric == "rain_24h_probability":
            rain_probability = float(row["forecast"])
        else:
            predictions[metric] = float(row["forecast"])
    return {
        "city": latest.get("city", "Islamabad"),
        "event_time_utc": str(latest["event_time"]),
        "target_time_utc": str(latest["target_time"]),
        "rain_threshold_mm": 0.1,
        "rain_24h_probability": rain_probability,
        "predictions": predictions,
    }


def _metric_value(predictions: dict[str, Any], key: str, suffix: str = "") -> str:
    value = predictions.get(key)
    if value is None:
        return "—"
    return f"{float(value):.1f}{suffix}"


_inject_streamlit_secrets()
st.title("AgentWeather")
st.caption("Islamabad 24-hour weather and air-quality forecast")

local_forecast = _local_json(ROOT / "artifacts" / "latest_forecast.json")
local_features = ROOT / "data" / "weather_features.parquet"
forecast = local_forecast.get("forecast") if local_forecast else None
remote_errors: list[str] = []
remote_enabled = bool(os.getenv("HOPSWORKS_HOST") and os.getenv("HOPSWORKS_API_KEY"))
remote_groups: dict[str, pd.DataFrame] = {}

if remote_enabled:
    from agentweather.features import WEATHER_FEATURES_LIVE_VERSION

    for group_name in (
        "forecast_ledger",
        "alert_log",
        "weather_report_log",
        "drift_log",
        "agent_call_log",
        "agent_decision_log",
        "weather_features",
    ):
        try:
            remote_groups[group_name] = _remote_group(
                group_name,
                WEATHER_FEATURES_LIVE_VERSION if group_name == "weather_features" else 1,
            )
        except Exception as error:
            remote_errors.append(f"{group_name}: {type(error).__name__}: {error}")
    if forecast is None and "forecast_ledger" in remote_groups:
        forecast = _forecast_from_ledger(remote_groups["forecast_ledger"])

if remote_errors:
    with st.expander("Feature Store connection/read errors", expanded=False):
        for error in remote_errors:
            st.error(error)

if forecast is None:
    st.warning("No forecast is available yet. Run `python scripts\\run_pipeline.py --mode hourly`.")
    st.stop()

predictions = forecast.get("predictions", {})
columns = st.columns(4)
columns[0].metric("AQI", _metric_value(predictions, "aqi_t24"))
columns[1].metric("Temperature", _metric_value(predictions, "temperature_c_t24", " C"))
columns[2].metric("Precipitation", _metric_value(predictions, "rain_mm_t24", " mm"))
rain_probability = forecast.get("rain_24h_probability")
columns[3].metric(
    "Rain probability",
    f"{float(rain_probability):.1%}" if rain_probability is not None else "—",
)

columns = st.columns(4)
columns[0].metric("Humidity", _metric_value(predictions, "humidity_pct_t24", "%"))
columns[1].metric("UV index", _metric_value(predictions, "uv_index_t24"))
columns[2].metric("Wind speed", _metric_value(predictions, "wind_speed_ms_t24", " m/s"))
columns[3].metric("Wind direction", _metric_value(predictions, "wind_direction_deg_t24", " deg"))
st.caption(f"Forecast target time (UTC): {forecast.get('target_time_utc', 'unknown')}")

local_logs = ROOT / "data" / "logs"
alerts = (
    local_forecast.get("alerts", [])
    if local_forecast and "alerts" in local_forecast
    else _local_jsonl(local_logs / "alerts.jsonl")
)
reports = _local_jsonl(local_logs / "weather_reports.jsonl")
drift = _local_jsonl(local_logs / "drift_log.jsonl")
calls = _local_jsonl(local_logs / "agent_call_log.jsonl")
decisions = _local_jsonl(local_logs / "agent_decision_log.jsonl")
alert_feedback = _local_jsonl(local_logs / "alert_quality_feedback.jsonl")
features = pd.read_parquet(local_features) if local_features.is_file() else pd.DataFrame()
metrics = _local_json(ROOT / "artifacts" / "metrics.json") or {}

if not alerts and local_forecast is None and "alert_log" in remote_groups:
    alerts = remote_groups["alert_log"].to_dict("records")
if not reports and "weather_report_log" in remote_groups:
    reports = remote_groups["weather_report_log"].to_dict("records")
if not drift and "drift_log" in remote_groups:
    drift = remote_groups["drift_log"].to_dict("records")
if not calls and "agent_call_log" in remote_groups:
    calls = remote_groups["agent_call_log"].to_dict("records")
if not decisions and "agent_decision_log" in remote_groups:
    decisions = remote_groups["agent_decision_log"].to_dict("records")
if not alert_feedback and "alert_quality_feedback" in remote_groups:
    alert_feedback = remote_groups["alert_quality_feedback"].to_dict("records")
if features.empty and "weather_features" in remote_groups:
    features = remote_groups["weather_features"]

forecast_tab, activity_tab, analytics_tab, monitoring_tab = st.tabs(
    ["Forecast & alerts", "Agent activity", "EDA & explanations", "Drift & model metrics"]
)

with forecast_tab:
    st.subheader("Weather report")
    if reports:
        latest_report = max(reports, key=lambda report: str(report.get("event_time", "")))
        st.write(latest_report.get("report", "No report text recorded."))
    else:
        st.write(local_forecast.get("weather_report") if local_forecast else forecast.get("summary", ""))
    st.subheader("Active alerts")
    if alerts:
        st.dataframe(pd.DataFrame(alerts).tail(20), width="stretch", hide_index=True)
        alert_by_id = {alert["alert_id"]: alert for alert in alerts}
        with st.form("alert_quality_review"):
            selected_alert = st.selectbox(
                "Review an alert",
                list(alert_by_id),
                format_func=lambda alert_id: alert_by_id[alert_id]["message"],
            )
            judgement = st.radio(
                "How was this alert?",
                ["useful", "false_positive", "unclear"],
                horizontal=True,
            )
            note = st.text_area("Optional review note")
            submitted = st.form_submit_button("Save alert review")
        if submitted:
            feedback = {
                "feedback_id": str(uuid4()),
                "event_time": pd.Timestamp.now(tz="UTC").isoformat(),
                "alert_id": selected_alert,
                "metric": alert_by_id[selected_alert]["metric"],
                "judgement": judgement,
                "note": note,
            }
            from agentweather.agents import append_jsonl

            append_jsonl("alert_quality_feedback.jsonl", [feedback])
            if remote_enabled:
                try:
                    _feature_store_client().upsert_alert_quality_feedback(
                        pd.DataFrame([feedback])
                    )
                except Exception as error:
                    st.error(f"Could not persist alert review to Hopsworks: {error}")
                else:
                    st.success("Alert feedback saved.")
            else:
                st.success("Alert feedback saved locally.")
    else:
        st.success("No configured hazard thresholds were crossed in the latest run.")
    if alert_feedback:
        st.caption(f"Reviewed alert feedback records: {len(alert_feedback)}")

with activity_tab:
    st.subheader("Agent decisions")
    if decisions:
        st.dataframe(pd.DataFrame(decisions).tail(30), width="stretch", hide_index=True)
    else:
        st.info("No agent decisions have been logged yet.")
    st.subheader("LLM calls")
    if calls:
        call_frame = pd.DataFrame(calls).sort_values("event_time", ascending=False)
        st.dataframe(call_frame.head(30), width="stretch", hide_index=True)
        failures = call_frame[call_frame["status"] == "failed"]
        st.subheader(f"Failed calls ({len(failures)})")
        if failures.empty:
            st.success("No failed LLM calls recorded.")
        else:
            st.dataframe(failures, width="stretch", hide_index=True)
    else:
        st.info("No LLM calls have been logged. The deterministic fallback report remains available.")

with analytics_tab:
    st.subheader("Exploratory data analysis")
    if features.empty:
        st.info("No engineered feature history is available locally or in the Feature Store.")
    else:
        numeric_columns = features.select_dtypes(include="number").columns.tolist()
        if numeric_columns:
            selected = st.selectbox("Metric", numeric_columns)
            chart_data = features.copy()
            if "event_time" in chart_data.columns:
                chart_data["event_time"] = pd.to_datetime(chart_data["event_time"], utc=True)
                st.plotly_chart(
                    px.line(chart_data, x="event_time", y=selected, title=f"{selected} over time"),
                    width="stretch",
                )
            st.plotly_chart(
                px.histogram(chart_data, x=selected, title=f"{selected} distribution"),
                width="stretch",
            )
            st.write("Correlation matrix")
            st.dataframe(features[numeric_columns].corr(numeric_only=True), width="stretch")
        else:
            st.info("The available feature history has no numeric columns.")

    st.subheader("Permutation-importance explanations")
    regression_metrics = metrics.get("regression", {})
    if regression_metrics:
        target = st.selectbox("Forecast model", list(regression_metrics))
        importance = regression_metrics[target].get("feature_importance", [])
        if importance:
            importance_frame = pd.DataFrame(importance).sort_values("importance")
            st.plotly_chart(
                px.bar(importance_frame, x="importance", y="feature", orientation="h"),
                width="stretch",
            )
        else:
            st.info("Train models to generate permutation-importance explanations.")

with monitoring_tab:
    st.subheader("Drift events")
    if drift:
        st.dataframe(pd.DataFrame(drift).tail(50), width="stretch", hide_index=True)
    else:
        st.success("No drift events recorded.")
    st.subheader("Validation and test metrics")
    if regression_metrics:
        rows = []
        for target, result in regression_metrics.items():
            rows.append({
                "metric": target,
                "champion": result.get("champion_family", result.get("model_family")),
                "validation RMSE": result.get("champion_val_rmse", result.get("val_rmse")),
                "validation MAE": result.get("val_mae"),
                "validation R²": result.get("val_r2"),
                "naive validation RMSE": (result.get("naive_val") or {}).get("rmse"),
                "test RMSE": result.get("test_rmse"),
                "test MAE": result.get("test_mae"),
                "test R²": result.get("test_r2"),
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("No training metrics are available.")
