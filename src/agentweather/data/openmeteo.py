"""Open-Meteo: main source (free, no key). Hourly values in UTC."""
from math import ceil

import pandas as pd

from agentweather.config import LAT, LON
from agentweather.data.http import get_json

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARS = {
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "humidity_pct",
    "precipitation": "precip_mm",
    "wind_speed_10m": "wind_speed_ms",
    "wind_direction_10m": "wind_dir_deg",
    "pressure_msl": "pressure_hpa",
    "cloud_cover": "cloud_cover_pct",
}
AIR_VARS = {
    "us_aqi": "aqi",
    "uv_index": "uv_index",
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "ozone": "ozone",
    "nitrogen_dioxide": "no2",
}


def parse_hourly(payload, mapping):
    """Turn an Open-Meteo JSON reply into a DataFrame indexed by UTC hour."""
    hourly = payload["hourly"]
    index = pd.to_datetime(hourly["time"], utc=True)
    columns = {}
    for api_name, name in mapping.items():
        values = hourly.get(api_name, [None] * len(index))
        columns[name] = pd.Series(values, index=index, dtype="float64")
    frame = pd.DataFrame(columns)
    frame.index.name = "time"
    return frame


def fetch_recent(hours_back=48, lat=LAT, lon=LON):
    """Hourly weather and air quality for the last `hours_back` hours up to now (UTC)."""
    past_days = max(1, ceil(hours_back / 24))
    place = {"latitude": lat, "longitude": lon, "past_days": past_days, "forecast_days": 1}
    weather = get_json(WEATHER_URL, {**place, "hourly": ",".join(WEATHER_VARS),
                                     "wind_speed_unit": "ms"})
    air = get_json(AIR_URL, {**place, "hourly": ",".join(AIR_VARS)})
    frame = parse_hourly(weather, WEATHER_VARS).join(parse_hourly(air, AIR_VARS), how="outer")
    now = pd.Timestamp.now(tz="UTC").floor("h")
    return frame[frame.index <= now]