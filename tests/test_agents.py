import numpy as np
import pandas as pd

from agentweather import agents


def test_alert_agent_uses_thresholds_for_each_forecast_metric():
    forecast = {
        "city": "Islamabad",
        "target_time_utc": "2026-12-19T00:00:00+00:00",
        "predictions": {
            "aqi_t24": 160,
            "temperature_c_t24": 41,
            "rain_mm_t24": 55,
            "humidity_pct_t24": 92,
            "uv_index_t24": 12,
            "wind_speed_ms_t24": 21,
            "wind_direction_deg_t24": 270,
        },
        "rain_24h_probability": 0.8,
    }

    alerts = agents.alert_agent(forecast)

    assert {alert["metric"] for alert in alerts} == {
        "aqi_t24",
        "temperature_c_t24",
        "rain_mm_t24",
        "humidity_pct_t24",
        "uv_index_t24",
        "wind_speed_ms_t24",
    }
    assert "sensitive_groups" in next(
        alert["audiences"] for alert in alerts if alert["metric"] == "aqi_t24"
    )


def test_reused_alert_message_reflects_current_forecast_value():
    forecast = {
        "city": "Islamabad",
        "target_time_utc": "2026-12-19T11:00:00+00:00",
        "predictions": {"aqi_t24": 147.0},
    }
    previous_alert = {
        "alert_id": "existing-alert",
        "message": "Sensitive Groups forecast for Islamabad: aqi_t24 is 118.9.",
    }

    alerts = agents.alert_agent(
        forecast,
        previous_alerts={("aqi_t24", "sensitive_groups"): previous_alert},
    )

    assert alerts[0]["alert_id"] == "existing-alert"
    assert alerts[0]["value"] == 147.0
    assert "147.0" in alerts[0]["message"]


def test_drift_detection_reports_data_and_model_drift():
    rng = np.random.default_rng(42)
    reference = pd.DataFrame({"temperature_c": rng.normal(15, 1, 200)})
    current = pd.DataFrame({"temperature_c": rng.normal(30, 1, 48)})

    events = agents.data_drift_agent(reference, current)

    assert events
    assert events[0]["drift_type"] == "data"
    assert events[0]["action"] == "request_training"
    assert agents.model_drift_event("temperature_c_t24", [10.0, 12.0], 1.0)
    assert agents.model_drift_event("temperature_c_t24", [0.5, 0.7], 1.0) is None
    assert agents.population_stability_index(
        pd.Series(np.zeros(50)),
        pd.Series(np.full(10, 10.0)),
    ) > agents.PSI_THRESHOLD


def test_llm_fallback_is_recorded_without_a_key(tmp_path, monkeypatch):
    monkeypatch.setattr(agents, "LOG_DIR", tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    response = agents._groq_call("test_agent", "test prompt", "safe fallback")

    assert response == "safe fallback"
    record = agents.read_jsonl("agent_call_log.jsonl")[0]
    assert record["status"] == "skipped_no_api_key"
    assert record["prompt"] == "test prompt"
    assert record["response"] == "safe fallback"
