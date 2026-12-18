"""Find AQICN stations near the city. Never prints the token."""
import os
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
CFG = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))
LAT, LON = CFG["latitude"], CFG["longitude"]
TOKEN = os.getenv("AQICN_TOKEN", "").strip()


def km(lat, lon):
    a = (sin(radians(lat - LAT) / 2) ** 2
         + cos(radians(LAT)) * cos(radians(lat)) * sin(radians(lon - LON) / 2) ** 2)
    return 2 * 6371 * asin(sqrt(a))


def get(url, **params):
    try:
        response = requests.get(url, params=params, timeout=20)
        response.raise_for_status()
        return response.json()
    except Exception as error:
        print("   request failed:", str(error).replace(TOKEN, "***"))
        return {}


def main():
    if not TOKEN:
        raise SystemExit("AQICN_TOKEN is empty in .env")

    print("1) Nearest station to the city centre")
    body = get(f"https://api.waqi.info/feed/geo:{LAT};{LON}/", token=TOKEN)
    data = body.get("data")
    if body.get("status") == "ok" and isinstance(data, dict):
        city = data.get("city", {})
        lat, lon = city.get("geo", [LAT, LON])
        print(f"   {city.get('name')} | {km(lat, lon):.1f} km away | "
              f"AQI {data.get('aqi')} | time {data.get('time', {}).get('iso')}")
    else:
        print("   no result:", str(body)[:200].replace(TOKEN, "***"))

    for keyword in ("islamabad", "rawalpindi"):
        print(f"\n2) Search: {keyword}")
        body = get("https://api.waqi.info/search/", token=TOKEN, keyword=keyword)
        rows = body.get("data") if isinstance(body.get("data"), list) else []
        rows.sort(key=lambda r: km(*r["station"]["geo"]) if r.get("station", {}).get("geo") else 9e9)
        print(f"   {len(rows)} stations found")
        for r in rows[:8]:
            st = r.get("station", {})
            geo = st.get("geo")
            dist = f"{km(*geo):.1f} km" if geo else "? km"
            print(f"   uid {r.get('uid')} | {dist} | AQI {r.get('aqi')} | "
                  f"{r.get('time', {}).get('stime')} | {st.get('name')}")


if __name__ == "__main__":
    main()
