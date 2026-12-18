"""Source fusion: one record per UTC hour.

Rules:
1. Open-Meteo is the primary source for every metric.
2. If Open-Meteo has a gap in the latest hour, OpenWeather fills it (source priority).
   The columns filled this way are listed in 'fallback_cols'.
3. OpenWeather and AQICN readings are always also kept as separate columns (ow_*, aqicn_*).
"""
import numpy as np
import pandas as pd

OW_COLS = ["ow_temp_c", "ow_humidity_pct", "ow_pressure_hpa", "ow_wind_speed_ms",
           "ow_wind_dir_deg", "ow_cloud_pct", "ow_precip_mm", "ow_pm2_5", "ow_pm10",
           "ow_aqi_us", "ow_aqi_index"]
AQICN_COLS = ["aqicn_aqi", "aqicn_pm25"]
FALLBACK = {
    "temperature_c": "ow_temp_c",
    "humidity_pct": "ow_humidity_pct",
    "precip_mm": "ow_precip_mm",
    "wind_speed_ms": "ow_wind_speed_ms",
    "wind_dir_deg": "ow_wind_dir_deg",
    "aqi": "ow_aqi_us",
}


def _present(value):
    return value is not None and not pd.isna(value)


def fuse(primary, openweather=None, aqicn=None):
    frame = primary.copy()
    extra_hours = [r["time"] for r in (openweather, aqicn) if r]
    if extra_hours:
        frame = frame.reindex(frame.index.union(pd.DatetimeIndex(extra_hours).unique()))
    frame.index.name = "time"
    for col in OW_COLS + AQICN_COLS:
        frame[col] = np.nan
    frame["aqicn_status"] = "not_collected"
    frame["fallback_cols"] = ""

    if openweather:
        hour = openweather["time"]
        for col in OW_COLS:
            if _present(openweather.get(col)):
                frame.loc[hour, col] = openweather[col]
        used = []
        for primary_col, ow_col in FALLBACK.items():
            if pd.isna(frame.loc[hour, primary_col]) and _present(openweather.get(ow_col)):
                frame.loc[hour, primary_col] = openweather[ow_col]
                used.append(primary_col)
        frame.loc[hour, "fallback_cols"] = ";".join(used)

    if aqicn:
        hour = aqicn["time"]
        frame.loc[hour, "aqicn_status"] = aqicn["aqicn_status"]
        for col in AQICN_COLS:
            if _present(aqicn.get(col)):
                frame.loc[hour, col] = aqicn[col]
    return frame