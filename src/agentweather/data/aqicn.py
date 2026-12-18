"""AQICN client. Every outcome is reported as a status, so a missing station never crashes a run."""
import math

import pandas as pd

from agentweather.data.http import FetchError, get_json
from agentweather.geo import haversine_km

FEED = "https://api.waqi.info/feed/{station}/"


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def check_station(station, token, max_age_hours, max_distance_km, lat, lon, now=None):
    """Return a dict with 'status': ok, stale, too_far, no_time, no_aqi or no_data."""
    now = now or pd.Timestamp.now(tz="UTC")
    body = get_json(FEED.format(station=station), {"token": token}, secrets=(token,))
    data = body.get("data")
    if body.get("status") != "ok" or not isinstance(data, dict):
        return {"station": station, "status": "no_data"}
    iso = (data.get("time") or {}).get("iso")
    if not iso:
        return {"station": station, "status": "no_time"}
    seen = pd.Timestamp(iso)
    if seen.tzinfo is None:
        seen = seen.tz_localize("UTC")
    age = (now - seen).total_seconds() / 3600
    city = data.get("city") or {}
    result = {"station": station, "name": city.get("name"), "age_hours": age}
    geo = city.get("geo")
    if geo and len(geo) == 2:
        distance = haversine_km(lat, lon, float(geo[0]), float(geo[1]))
        result["distance_km"] = distance
        if distance > max_distance_km:
            result["status"] = "too_far"
            return result
    if age > max_age_hours:
        result["status"] = "stale"
        return result
    aqi = _number(data.get("aqi"))
    if math.isnan(aqi):
        result["status"] = "no_aqi"
        return result
    pm25 = _number(((data.get("iaqi") or {}).get("pm25") or {}).get("v"))
    result.update(status="ok", aqicn_aqi=aqi, aqicn_pm25=pm25)
    return result


def fetch_best(stations, token, max_age_hours, max_distance_km, lat, lon, now=None):
    """Try each station; return the first fresh one, or status 'no_fresh_station'."""
    now = now or pd.Timestamp.now(tz="UTC")
    details = []
    for station in stations:
        try:
            result = check_station(station, token, max_age_hours, max_distance_km,
                                   lat, lon, now)
        except FetchError:
            result = {"station": station, "status": "error"}
        details.append(f"{station}:{result['status']}")
        if result["status"] == "ok":
            return {"time": now.floor("h"), "aqicn_status": "ok",
                    "aqicn_aqi": result["aqicn_aqi"], "aqicn_pm25": result["aqicn_pm25"],
                    "aqicn_detail": ";".join(details)}
    return {"time": now.floor("h"), "aqicn_status": "no_fresh_station",
            "aqicn_detail": ";".join(details)}