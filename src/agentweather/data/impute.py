"""Missing-value strategy (documented, applied in this order).

0. Values outside physical limits are treated as missing.
1. Gap of up to 3 hours       -> linear interpolation in time.
2. Gap of 4 to 24 hours       -> value from the same hour the day before.
3. Gap longer than 24 hours   -> left missing. Invented data is worse than no data.
Special cases:
 - wind direction is interpolated as sine and cosine, so 350 and 10 degrees meet at 0.
 - rain gaps of up to 24 hours are assumed dry (0 mm).
 - UV is never negative.
Every filled value is flagged in a <column>_imputed column.
"""
import numpy as np
import pandas as pd

from agentweather.config import EXTRA_COLS, PRIMARY_COLS

MANAGED = PRIMARY_COLS + EXTRA_COLS
BOUNDS = {
    "temperature_c": (-50, 60), "humidity_pct": (0, 100), "precip_mm": (0, 500),
    "wind_speed_ms": (0, 80), "wind_dir_deg": (0, 360), "uv_index": (0, 20),
    "aqi": (0, 500), "pm2_5": (0, 2000), "pm10": (0, 3000), "ozone": (0, 1500),
    "no2": (0, 1500), "pressure_hpa": (850, 1090), "cloud_cover_pct": (0, 100),
}


def _gap_length(isna):
    """For every missing value, the length of the run of missing hours it belongs to."""
    block = (~isna).cumsum()
    length = isna.astype(int).groupby(block).transform("sum")
    return length.where(isna, 0)


def _fill_continuous(series, max_interpolate, max_seasonal):
    isna = series.isna()
    gap = _gap_length(isna)
    filled = series.copy()
    method = pd.Series("", index=series.index, dtype=object)

    interpolated = series.interpolate(method="time", limit_area="inside")
    use = isna & (gap <= max_interpolate) & interpolated.notna()
    filled[use] = interpolated[use]
    method[use] = "interpolate"

    yesterday = filled.shift(24)
    use = filled.isna() & (gap <= max_seasonal) & yesterday.notna()
    filled[use] = yesterday[use]
    method[use] = "seasonal"
    return filled, method


def _fill_direction(degrees, max_interpolate, max_seasonal):
    radians = np.deg2rad(degrees)
    sin_f, sin_m = _fill_continuous(np.sin(radians), max_interpolate, max_seasonal)
    cos_f, cos_m = _fill_continuous(np.cos(radians), max_interpolate, max_seasonal)
    method = sin_m.where(sin_m != "", cos_m)
    result = np.rad2deg(np.arctan2(sin_f, cos_f)) % 360
    return result.where(degrees.isna(), degrees), method


def _fill_rain(series, max_seasonal):
    isna = series.isna()
    use = isna & (_gap_length(isna) <= max_seasonal)
    filled = series.copy()
    filled[use] = 0.0
    method = pd.Series("", index=series.index, dtype=object)
    method[use] = "dry_assumed"
    return filled, method


def impute(frame, max_interpolate=3, max_seasonal=24):
    """Return (frame with gaps handled and *_imputed flags, report of what was done)."""
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    full = pd.date_range(frame.index.min(), frame.index.max(), freq="h", tz="UTC")
    out = frame.reindex(full)
    out.index.name = "time"
    rows = []
    for col in [c for c in MANAGED if c in out.columns]:
        series = out[col].astype("float64")
        low, high = BOUNDS[col]
        bad = (series < low) | (series > high)
        series = series.mask(bad)
        if col == "wind_dir_deg":
            filled, method = _fill_direction(series, max_interpolate, max_seasonal)
        elif col == "precip_mm":
            filled, method = _fill_rain(series, max_seasonal)
        else:
            filled, method = _fill_continuous(series, max_interpolate, max_seasonal)
        if col == "uv_index":
            filled = filled.clip(lower=0)
        out[col] = filled
        out[f"{col}_imputed"] = method != ""
        if int(bad.sum()):
            rows.append({"column": col, "method": "out_of_range", "hours": int(bad.sum())})
        for name, count in method[method != ""].value_counts().items():
            rows.append({"column": col, "method": name, "hours": int(count)})
        rows.append({"column": col, "method": "unfilled", "hours": int(filled.isna().sum())})
    report = pd.DataFrame(rows, columns=["column", "method", "hours"])
    return out, report