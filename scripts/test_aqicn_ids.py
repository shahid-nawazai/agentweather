"""Check whether specific AQICN stations report fresh data. Never prints the token."""
import os
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
TOKEN = os.getenv("AQICN_TOKEN", "").strip()

for station in ("@541963", "@541420", "@11739", "pakistan/islamabad-street-3"):
    try:
        body = requests.get(f"https://api.waqi.info/feed/{station}/",
                            params={"token": TOKEN}, timeout=20).json()
        data = body.get("data")
        if body.get("status") != "ok" or not isinstance(data, dict):
            print(f"{station}: no data ({str(data)[:80]})")
            continue
        seen = datetime.fromisoformat(data["time"]["iso"])
        age = (datetime.now(timezone.utc) - seen).total_seconds() / 3600
        print(f"{station}: {data['city']['name']} | AQI {data.get('aqi')} | "
              f"last update {age:.1f} h ago")
    except Exception as error:
        print(f"{station}: failed ({str(error).replace(TOKEN, '***')[:80]})")
