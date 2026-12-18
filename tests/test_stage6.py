import json
import numpy as np
import pandas as pd

from agentweather.graph import run_forecast_graph
from agentweather.models.train import train_and_evaluate


def test_forecast_graph_end_to_end(tmp_path):
    times = pd.date_range("2025-01-01T00:00:00Z", periods=400, freq="h", tz="UTC")
    rng = np.random.default_rng(7)
    temp = 22.0 + 4.0 * np.sin(np.arange(400) * 2 * np.pi / 24.0)
    rain = np.zeros(400)

    df = pd.DataFrame(
        {
            "city": ["Islamabad"] * 400,
            "event_time": times,
            "temperature_c": temp,
            "humidity_pct": rng.uniform(35, 75, 400),
            "wind_speed_ms": rng.uniform(1.0, 4.0, 400),
            "rain_mm": rain,
            "pm2_5": rng.uniform(20, 90, 400),
            "uv_index": rng.uniform(0, 7, 400),
            "temperature_c_t24": np.roll(temp, -24),
            "humidity_pct_t24": rng.uniform(35, 75, 400),
            "wind_speed_ms_t24": rng.uniform(1.0, 4.0, 400),
            "rain_mm_t24": rain,
            "pm2_5_t24": rng.uniform(20, 90, 400),
            "uv_index_t24": rng.uniform(0, 7, 400),
            "rain_24h_binary": np.zeros(400, dtype=int),
        }
    )

    artifacts_dir = tmp_path / "artifacts"
    train_and_evaluate(df, artifacts_dir=artifacts_dir, gap_hours=24)

    feat_path = tmp_path / "features.parquet"
    df.drop(columns=[c for c in df.columns if c.endswith("_t24") or c == "rain_24h_binary"]).to_parquet(feat_path, index=False)

    result = run_forecast_graph(features_path=feat_path, artifacts_dir=artifacts_dir)
    assert "forecast" in result
    assert "temperature_c_t24" in result["forecast"]["predictions"]
    assert result["forecast"]["rain_24h_probability"] is not None
    assert json.loads(json.dumps(result["forecast"]))
