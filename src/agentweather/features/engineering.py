from __future__ import annotations

import numpy as np
import pandas as pd


METRIC_COLUMNS = [
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "rain_mm",
    "pm2_5",
    "uv_index",
]


def build_features(df: pd.DataFrame, timezone: str = "Asia/Karachi") -> pd.DataFrame:
    if df.empty:
        return df.copy()

    out = df.copy()
    out["event_time"] = pd.to_datetime(out["event_time"], utc=True)
    out = out.sort_values(["city", "event_time"]).drop_duplicates(
        subset=["city", "event_time"], keep="last"
    )

    local_time = out["event_time"].dt.tz_convert(timezone)
    hour_local = local_time.dt.hour + local_time.dt.minute / 60.0
    dow_local = local_time.dt.dayofweek

    out["local_hour_sin"] = np.sin(2.0 * np.pi * hour_local / 24.0)
    out["local_hour_cos"] = np.cos(2.0 * np.pi * hour_local / 24.0)
    out["local_dow_sin"] = np.sin(2.0 * np.pi * dow_local / 7.0)
    out["local_dow_cos"] = np.cos(2.0 * np.pi * dow_local / 7.0)

    if "wind_dir_deg" in out.columns:
        wind_rad = np.deg2rad(out["wind_dir_deg"].astype(float))
        out["wind_dir_sin"] = np.sin(wind_rad)
        out["wind_dir_cos"] = np.cos(wind_rad)
    else:
        out["wind_dir_sin"] = np.nan
        out["wind_dir_cos"] = np.nan

    for col in METRIC_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
        series = out[col].astype(float)
        imputed_col = f"{col}_imputed"
        if imputed_col not in out.columns:
            out[imputed_col] = series.isna().astype(int)

        out[f"{col}_lag_1h"] = series.shift(1)
        out[f"{col}_lag_24h"] = series.shift(24)
        out[f"{col}_diff_1h"] = series - out[f"{col}_lag_1h"]
        out[f"{col}_diff_24h"] = series - out[f"{col}_lag_24h"]
        out[f"{col}_roll_mean_6h"] = series.rolling(6, min_periods=1).mean()
        out[f"{col}_roll_mean_24h"] = series.rolling(24, min_periods=1).mean()

    return out.reset_index(drop=True)
