"""Project settings and secrets."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
SETTINGS = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))
LAT = SETTINGS["latitude"]
LON = SETTINGS["longitude"]

# The six forecast metrics (wind is two columns: speed and direction).
PRIMARY_COLS = ["aqi", "temperature_c", "precip_mm", "humidity_pct",
                "uv_index", "wind_speed_ms", "wind_dir_deg"]
# Extra raw columns kept for features and explanations.
EXTRA_COLS = ["pm2_5", "pm10", "ozone", "no2", "pressure_hpa", "cloud_cover_pct"]


def secret(name):
    """Read a secret from the environment (.env locally, GitHub secrets in CI)."""
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is empty in .env")
    return value