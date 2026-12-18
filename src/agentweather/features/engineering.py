from __future__ import annotations

import numpy as np
import pandas as pd


METRIC_COLUMNS = [
    "aqi",
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "rain_mm",
    "pm2_5",
    "uv_index",
]

TIMESTAMP_ALIASES = (
    "event_time",
    "timestamp",
    "time",
    "datetime",
    "observed_at",
    "fetched_at",
    "date",
)

CITY_ALIASES = ("city", "city_name", "location")


def _normalize_schema(df: pd.DataFrame, default_city: str = "Islamabad") -> pd.DataFrame:
    out = df.copy()
    if "rain_mm" not in out.columns and "precip_mm" in out.columns:
        out["rain_mm"] = out["precip_mm"]

    if "event_time" not in out.columns:
        for col in TIMESTAMP_ALIASES:
            if col in out.columns:
                out["event_time"] = out[col]
                break
        else:
            raise KeyError(
                f"Missing timestamp column; expected one of {TIMESTAMP_ALIASES}, got {list(out.columns)}"
            )

    if "city" not in out.columns:
        for col in CITY_ALIASES:
            if col in out.columns:
                out["city"] = out[col]
                break
        else:
            out["city"] = default_city

    return out


def build_features(
    df: pd.DataFrame,
    timezone: str = "Asia/Karachi",
    default_city: str = "Islamabad",
) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    out = _normalize_schema(df, default_city=default_city)
    out["event_time"] = pd.to_datetime(out["event_time"], utc=True, errors="coerce")
    out = out.dropna(subset=["event_time"])

    sort_cols = ["city", "source", "event_time"] if "source" in out.columns else ["city", "event_time"]
    out = out.sort_values(sort_cols).drop_duplicates(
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
        wind_rad = np.deg2rad(pd.to_numeric(out["wind_dir_deg"], errors="coerce"))
        out["wind_dir_sin"] = np.sin(wind_rad)
        out["wind_dir_cos"] = np.cos(wind_rad)
    else:
        out["wind_dir_sin"] = np.nan
        out["wind_dir_cos"] = np.nan

    for col in METRIC_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
        series = pd.to_numeric(out[col], errors="coerce")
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