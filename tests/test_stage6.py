import json
import numpy as np
import pandas as pd
import joblib

from agentweather.graph import ForecastBundle, run_forecast_graph
from agentweather.models.train import train_and_evaluate


class ConstantPredictor:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def test_wind_direction_prediction_wraps_across_north(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    feature_cols = ["wind_dir_sin", "wind_dir_cos"]
    (tmp_path / "feature_columns.json").write_text(json.dumps(feature_cols), encoding="utf-8")
    for target, component in (
        ("wind_dir_sin_t24", -0.1),
        ("wind_dir_cos_t24", 1.0),
    ):
        joblib.dump(
            {"pipeline": ConstantPredictor(component), "feature_cols": feature_cols},
            models_dir / f"{target}.joblib",
        )

    forecast = ForecastBundle(tmp_path).predict_latest(pd.DataFrame({
        "city": ["Islamabad"],
        "event_time": [pd.Timestamp("2026-01-01T00:00:00Z")],
        "wind_dir_sin": [0.0],
        "wind_dir_cos": [1.0],
    }))

    assert 350.0 < forecast["predictions"]["wind_direction_deg_t24"] < 360.0


def test_forecast_graph_end_to_end(tmp_path):
    times = pd.date_range("2025-01-01T00:00:00Z", periods=400, freq="h", tz="UTC")
    rng = np.random.default_rng(7)
    temp = 22.0 + 4.0 * np.sin(np.arange(400) * 2 * np.pi / 24.0)
    rain = np.zeros(400)

    df = pd.DataFrame(
        {
            "city": ["Islamabad"] * 400,
            "event_time": times,
            "aqi": rng.uniform(20, 200, 400),
            "temperature_c": temp,
            "humidity_pct": rng.uniform(35, 75, 400),
            "wind_speed_ms": rng.uniform(1.0, 4.0, 400),
            "rain_mm": rain,
            "pm2_5": rng.uniform(20, 90, 400),
            "uv_index": rng.uniform(0, 7, 400),
            "wind_dir_sin": np.sin(np.linspace(0, 4 * np.pi, 400)),
            "wind_dir_cos": np.cos(np.linspace(0, 4 * np.pi, 400)),
            "aqi_t24": rng.uniform(20, 200, 400),
            "temperature_c_t24": np.roll(temp, -24),
            "humidity_pct_t24": rng.uniform(35, 75, 400),
            "wind_speed_ms_t24": rng.uniform(1.0, 4.0, 400),
            "rain_mm_t24": rain,
            "pm2_5_t24": rng.uniform(20, 90, 400),
            "uv_index_t24": rng.uniform(0, 7, 400),
            "wind_dir_sin_t24": np.sin(np.linspace(0, 4 * np.pi, 400)),
            "wind_dir_cos_t24": np.cos(np.linspace(0, 4 * np.pi, 400)),
            "rain_24h_binary": np.zeros(400, dtype=int),
        }
    )

    artifacts_dir = tmp_path / "artifacts"
    train_and_evaluate(df, artifacts_dir=artifacts_dir, gap_hours=24)

    feat_path = tmp_path / "features.parquet"
    df.drop(columns=[c for c in df.columns if c.endswith("_t24") or c == "rain_24h_binary"]).to_parquet(feat_path, index=False)

    result = run_forecast_graph(
        features_path=feat_path,
        artifacts_dir=artifacts_dir,
        force_report=True,
    )
    assert "forecast" in result
    assert "temperature_c_t24" in result["forecast"]["predictions"]
    assert "aqi_t24" in result["forecast"]["predictions"]
    assert 0.0 <= result["forecast"]["predictions"]["wind_direction_deg_t24"] < 360.0
    assert result["forecast"]["rain_24h_probability"] is not None
    assert isinstance(result["alerts"], list)
    assert result["weather_report"]
    assert {decision["agent"] for decision in result["agent_decisions"]} >= {
        "forecast",
        "alert",
        "weather_report",
        "drift",
    }
    assert json.loads(json.dumps(result["forecast"]))
