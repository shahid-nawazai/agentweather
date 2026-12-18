"""OpenWeather: live-only second source (free plan has no history)."""
import math

import pandas as pd

from agentweather.config import LAT, LON, secret
from agentweather.data.http import get_json

BASE = "https://api.openweathermap.org/data/2.5"

# US EPA breakpoints (2024): (concentration low, high, index low, high)
_PM25 = [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
         (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]
_PM10 = [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150),
         (255, 354, 151, 200), (355, 424, 201, 300), (425, 604, 301, 500)]


def _sub_index(value, table):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    for low, high, index_low, index_high in table:
        if value <= high:
            return index_low + (index_high - index_low) * (max(value, low) - low) / (high - low)
    return 500.0


def us_aqi(pm2_5, pm10):
    """Approximate US AQI from PM2.5 and PM10 (the larger sub-index). None if both missing."""
    parts = [p for p in (_sub_index(pm2_5, _PM25), _sub_index(pm10, _PM10)) if p is not None]
    return round(max(parts)) if parts else None


def parse_current(weather, air):
    """Combine the current-weather and air-pollution replies into one record."""
    observed = pd.Timestamp(weather["dt"], unit="s", tz="UTC")
    main = weather.get("main", {})
    wind = weather.get("wind", {})
    rain = weather.get("rain", {})
    item = air["list"][0]
    comp = item["components"]
    return {
        "time": observed.floor("h"),
        "observed_at": observed,
        "ow_temp_c": main.get("temp"),
        "ow_humidity_pct": main.get("humidity"),
        "ow_pressure_hpa": main.get("pressure"),
        "ow_wind_speed_ms": wind.get("speed"),
        "ow_wind_dir_deg": wind.get("deg"),
        "ow_cloud_pct": weather.get("clouds", {}).get("all"),
        "ow_precip_mm": rain.get("1h", 0.0),  # no rain field means no rain reported
        "ow_pm2_5": comp.get("pm2_5"),
        "ow_pm10": comp.get("pm10"),
        "ow_aqi_index": item["main"]["aqi"],  # OpenWeather's own 1-5 scale
        "ow_aqi_us": us_aqi(comp.get("pm2_5"), comp.get("pm10")),
    }


def fetch_current(lat=LAT, lon=LON):
    key = secret("OPENWEATHER_API_KEY")
    params = {"lat": lat, "lon": lon, "appid": key}
    weather = get_json(f"{BASE}/weather", {**params, "units": "metric"}, secrets=(key,))
    air = get_json(f"{BASE}/air_pollution", params, secrets=(key,))
    return parse_current(weather, air)