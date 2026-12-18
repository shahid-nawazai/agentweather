import numpy as np
import pandas as pd

from agentweather.features.engineering import build_features


def test_build_features_wind_trig_and_lags():
    times = pd.date_range("2026-12-17T00:00:00Z", periods=30, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "city": ["Islamabad"] * 30,
            "event_time": times,
            "temperature_c": np.linspace(15.0, 29.5, 30),
            "humidity_pct": [55.0] * 30,
            "wind_speed_ms": [3.2] * 30,
            "wind_dir_deg": [90.0] * 30,
            "rain_mm": [0.0] * 30,
            "pm2_5": [42.0] * 30,
            "uv_index": [2.0] * 30,
        }
    )

    out = build_features(df, timezone="Asia/Karachi")
    assert len(out) == 30
    assert np.isclose(out.loc[0, "wind_dir_sin"], 1.0, atol=1e-6)
    assert np.isclose(out.loc[0, "wind_dir_cos"], 0.0, atol=1e-6)
    assert pd.isna(out.loc[0, "temperature_c_lag_24h"])
    assert np.isclose(out.loc[24, "temperature_c_lag_24h"], out.loc[0, "temperature_c"])
    assert "local_hour_sin" in out.columns
    assert "temperature_c_roll_mean_24h" in out.columns
