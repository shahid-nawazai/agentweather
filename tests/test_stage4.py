import pandas as pd

from agentweather.data.backfill import build_24h_targets


def test_build_24h_targets_timestamp_join_and_rain_threshold():
    times = pd.date_range("2026-01-01T00:00:00Z", periods=50, freq="h", tz="UTC")
    # Drop hour 24 to verify timestamp alignment instead of positional shift
    times = times.delete(24)

    df = pd.DataFrame(
        {
            "city": ["Islamabad"] * len(times),
            "event_time": times,
            "temperature_c": [float(i) for i in range(len(times))],
            "humidity_pct": [50.0] * len(times),
            "wind_speed_ms": [2.0] * len(times),
            "rain_mm": [0.2 if i == 25 else 0.0 for i in range(len(times))],
            "pm2_5": [30.0] * len(times),
            "uv_index": [1.0] * len(times),
        }
    )

    out = build_24h_targets(df, rain_threshold_mm=0.1, forecast_holdback_hours=24)

    # t0's target hour (hour 24) was dropped, so dropna excludes it
    assert (out["event_time"] == pd.Timestamp("2026-01-01T00:00:00Z")).sum() == 0

    # After delete(24), index 24 is 2026-01-02T01:00:00Z (temp=24.0, rain=0.0)
    row_t1 = out[out["event_time"] == pd.Timestamp("2026-01-01T01:00:00Z")].iloc[0]
    assert row_t1["temperature_c_t24"] == 24.0
    assert row_t1["rain_24h_binary"] == 0

    # Index 25 is 2026-01-02T02:00:00Z (temp=25.0, rain=0.2 -> binary 1)
    row_t2 = out[out["event_time"] == pd.Timestamp("2026-01-01T02:00:00Z")].iloc[0]
    assert row_t2["temperature_c_t24"] == 25.0
    assert row_t2["rain_24h_binary"] == 1
