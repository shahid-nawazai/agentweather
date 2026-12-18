"""Stage 1: check every API key. Never prints a key."""
import os
import sys
from datetime import datetime, timezone
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
CFG = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))
LAT, LON = CFG["latitude"], CFG["longitude"]
SECRETS = ["OPENWEATHER_API_KEY", "AQICN_TOKEN", "GROQ_API_KEY", "HOPSWORKS_API_KEY"]


def env(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is empty in .env")
    return value


def redact(text):
    """Remove keys from error messages (request URLs contain them)."""
    for name in SECRETS:
        value = os.getenv(name, "").strip()
        if value:
            text = text.replace(value, "***")
    return text


def get_json(url, **params):
    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    return response.json()


def km_from_city(lat, lon):
    a = (sin(radians(lat - LAT) / 2) ** 2
         + cos(radians(LAT)) * cos(radians(lat)) * sin(radians(lon - LON) / 2) ** 2)
    return 2 * 6371 * asin(sqrt(a))


def check_openweather():
    base = "https://api.openweathermap.org/data/2.5"
    key = env("OPENWEATHER_API_KEY")
    weather = get_json(f"{base}/weather", lat=LAT, lon=LON, appid=key, units="metric")
    air = get_json(f"{base}/air_pollution", lat=LAT, lon=LON, appid=key)
    return (f"temp {weather['main']['temp']} C, "
            f"PM2.5 {air['list'][0]['components']['pm2_5']}")


def check_aqicn():
    box = f"{LAT - 0.4},{LON - 0.4},{LAT + 0.4},{LON + 0.4}"
    body = get_json("https://api.waqi.info/map/bounds/",
                    latlng=box, token=env("AQICN_TOKEN"))
    if body.get("status") != "ok":
        raise RuntimeError(str(body.get("data")))
    stations = sorted(body["data"], key=lambda s: km_from_city(s["lat"], s["lon"]))
    if not stations:
        raise RuntimeError("token accepted, but no stations near the city")
    lines = [f"{len(stations)} stations found, nearest first:"]
    for s in stations[:8]:
        try:
            seen = datetime.fromisoformat(s["station"]["time"])
            age = f"{(datetime.now(timezone.utc) - seen).total_seconds() / 3600:.1f} h old"
        except (KeyError, ValueError, TypeError):
            age = "age unknown"
        lines.append(f"      uid {s['uid']} | {km_from_city(s['lat'], s['lon']):.1f} km | "
                     f"AQI {s['aqi']} | {age} | {s['station']['name']}")
    return "\n".join(lines)


def check_openmeteo():
    body = get_json("https://air-quality-api.open-meteo.com/v1/air-quality",
                    latitude=LAT, longitude=LON, current="us_aqi,uv_index")
    now = body["current"]
    return f"US AQI {now['us_aqi']}, UV {now['uv_index']}"


def check_groq():
    from groq import Groq

    client = Groq(api_key=env("GROQ_API_KEY"), timeout=30, max_retries=2)
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    reply = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with the word ready."}],
        max_completion_tokens=300,
        reasoning_effort="low",
    )
    return f"{model} replied: {reply.choices[0].message.content!r}"


def check_hopsworks():
    import hopsworks

    project = hopsworks.login(
        host=env("HOPSWORKS_HOST"),
        project=env("HOPSWORKS_PROJECT"),
        api_key_value=env("HOPSWORKS_API_KEY"),
        engine="python",
    )
    project.get_feature_store()
    project.get_model_registry()
    return f"project '{project.name}', client {hopsworks.__version__}"


def main():
    checks = [
        ("Open-Meteo", check_openmeteo),
        ("OpenWeather", check_openweather),
        ("AQICN", check_aqicn),
        ("Groq", check_groq),
        ("Hopsworks", check_hopsworks),
    ]
    failed = 0
    for name, check in checks:
        try:
            print(f"[OK]   {name}: {check()}")
        except Exception as error:  # report every failure, then carry on
            failed += 1
            print(f"[FAIL] {name}: {type(error).__name__}: {redact(str(error))}")
    print(f"\n{len(checks) - failed} of {len(checks)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()