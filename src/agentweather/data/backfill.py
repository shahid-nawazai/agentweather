from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests

from agentweather.config import SETTINGS
from agentweather.data.impute import impute
from agentweather.features.engineering import METRIC_COLUMNS, build_features

ARCHIVE_WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
ARCHIVE_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def _fetch_open_meteo_weather(
    lat: float, lon: float, start_date: str, end_date: str
) -> pd.DataFrame:
    params: dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,rain",
        "timezone": "UTC",
    }
    resp = requests.get(ARCHIVE_WEATHER_URL, params=params, timeout=60)
    resp.raise_for_status()
    hourly = resp.json().get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        return pd.DataFrame()

    wind_kmh = pd.to_numeric(pd.Series(hourly.get("wind_speed_10m", [])), errors="coerce")
    return pd.DataFrame(
        {
            "event_time": pd.to_datetime(times, utc=True),
            "temperature_c": pd.to_numeric(pd.Series(hourly.get("temperature_2m", [])), errors="coerce"),
            "humidity_pct": pd.to_numeric(pd.Series(hourly.get("relative_humidity_2m", [])), errors="coerce"),
            "wind_speed_ms": wind_kmh / 3.6,
            "wind_dir_deg": pd.to_numeric(pd.Series(hourly.get("wind_direction_10m", [])), errors="coerce"),
            "rain_mm": pd.to_numeric(pd.Series(hourly.get("rain", [])), errors="coerce"),
        }
    )


def _fetch_open_meteo_aq(
    lat: float, lon: float, start_date: str, end_date: str
) -> pd.DataFrame:
    params: dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "us_aqi,pm2_5,uv_index",
        "timezone": "UTC",
    }
    resp = requests.get(ARCHIVE_AQ_URL, params=params, timeout=60)
    resp.raise_for_status()
    hourly = resp.json().get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        return pd.DataFrame()

    return pd.DataFrame(
        {
            "event_time": pd.to_datetime(times, utc=True),
            "aqi": pd.to_numeric(pd.Series(hourly.get("us_aqi", [])), errors="coerce"),
            "pm2_5": pd.to_numeric(pd.Series(hourly.get("pm2_5", [])), errors="coerce"),
            "uv_index": pd.to_numeric(pd.Series(hourly.get("uv_index", [])), errors="coerce"),
        }
    )


def fetch_open_meteo_history(
    city: str,
    lat: float,
    lon: float,
    start_date: str = "2022-08-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    if end_date is None:
        end_date = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")

    weather_df = _fetch_open_meteo_weather(lat, lon, start_date, end_date)
    aq_df = _fetch_open_meteo_aq(lat, lon, start_date, end_date)

    if weather_df.empty:
        return pd.DataFrame()

    merged = (
        pd.merge(weather_df, aq_df, on="event_time", how="outer")
        if not aq_df.empty
        else weather_df.copy()
    )
    merged["city"] = city
    merged["source"] = "open_meteo_archive"
    merged = merged.sort_values("event_time").drop_duplicates(subset=["city", "event_time"], keep="last")
    return merged.reset_index(drop=True)


def build_24h_targets(
    features_df: pd.DataFrame,
    rain_threshold_mm: float = 0.1,
    forecast_holdback_hours: int = 24,
) -> pd.DataFrame:
    if features_df.empty:
        return features_df.copy()

    df = features_df.copy()
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    df = df.sort_values(["city", "event_time"]).drop_duplicates(subset=["city", "event_time"], keep="last")
    if "wind_dir_deg" in df.columns:
        direction_radians = np.deg2rad(pd.to_numeric(df["wind_dir_deg"], errors="coerce"))
        df["wind_dir_sin"] = np.sin(direction_radians)
        df["wind_dir_cos"] = np.cos(direction_radians)

    max_time = df["event_time"].max()
    cutoff_time = max_time - pd.Timedelta(hours=forecast_holdback_hours)

    lookup = df[["city", "event_time"] + [c for c in METRIC_COLUMNS if c in df.columns]].copy()
    direction_columns = [c for c in ("wind_dir_sin", "wind_dir_cos") if c in df.columns]
    if direction_columns:
        lookup = lookup.merge(
            df[["city", "event_time", *direction_columns]],
            on=["city", "event_time"],
            how="left",
        )
    lookup["target_time"] = lookup["event_time"]
    lookup = lookup.drop(columns=["event_time"])

    rename_map = {col: f"{col}_t24" for col in METRIC_COLUMNS if col in lookup.columns}
    rename_map.update({col: f"{col}_t24" for col in direction_columns})
    lookup = lookup.rename(columns=rename_map)

    df["target_time"] = df["event_time"] + pd.Timedelta(hours=24)
    joined = pd.merge(df, lookup, on=["city", "target_time"], how="left")

    joined = joined[joined["event_time"] <= cutoff_time].copy()
    joined = joined.dropna(subset=["temperature_c_t24"])

    if "rain_mm_t24" in joined.columns:
        joined["rain_24h_binary"] = np.where(
            joined["rain_mm_t24"].notna(),
            (joined["rain_mm_t24"] >= rain_threshold_mm).astype(int),
            np.nan,
        )
    else:
        joined["rain_24h_binary"] = np.nan

    return joined.reset_index(drop=True)


def run_backfill(
    city: str,
    lat: float,
    lon: float,
    timezone_name: str,
    start_date: str = "2022-08-01",
    end_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_hist = fetch_open_meteo_history(
        city=city,
        lat=lat,
        lon=lon,
        start_date=start_date,
        end_date=end_date,
    )
    if not raw_hist.empty:
        raw_hist["precip_mm"] = raw_hist["rain_mm"]
        impute_settings = SETTINGS.get("impute", {})
        raw_hist = raw_hist.set_index("event_time")
        raw_hist, _ = impute(
            raw_hist,
            max_interpolate=int(impute_settings.get("max_interpolate_hours", 3)),
            max_seasonal=int(impute_settings.get("max_seasonal_hours", 24)),
        )
        raw_hist["city"] = raw_hist["city"].ffill().bfill().fillna(city)
        raw_hist["source"] = raw_hist["source"].ffill().bfill().fillna("open_meteo_archive")
        raw_hist["rain_mm"] = raw_hist["precip_mm"]
        raw_hist = raw_hist.reset_index().rename(columns={"time": "event_time"})
    feats = build_features(raw_hist, timezone=timezone_name, default_city=city)
    dataset = build_24h_targets(feats, rain_threshold_mm=0.1, forecast_holdback_hours=24)
    return feats, dataset
