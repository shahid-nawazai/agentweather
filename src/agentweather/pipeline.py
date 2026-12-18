"""Stage 2 pipeline: fetch -> fuse -> impute -> one clean hourly table."""
from agentweather.config import LAT, LON, PRIMARY_COLS, SETTINGS, secret
from agentweather.data import aqicn, openmeteo, openweather
from agentweather.data.fusion import fuse
from agentweather.data.impute import MANAGED, impute


def finalize(frame):
    frame = frame.copy()
    frame["aqicn_status"] = frame["aqicn_status"].fillna("not_collected")
    frame["fallback_cols"] = frame["fallback_cols"].fillna("")
    flags = [f"{c}_imputed" for c in MANAGED if f"{c}_imputed" in frame.columns]
    frame["n_imputed"] = frame[flags].sum(axis=1).astype(int)
    frame["row_complete"] = frame[PRIMARY_COLS].notna().all(axis=1)
    return frame


def build_live_frame(hours_back=48):
    """Return (table, imputation report, notes about sources that failed)."""
    notes = []
    primary = openmeteo.fetch_recent(hours_back)  # required: let errors stop the run

    try:
        ow = openweather.fetch_current()
    except Exception as error:
        ow = None
        notes.append(f"OpenWeather unavailable: {error}")

    try:
        cfg = SETTINGS["aqicn"]
        aq = aqicn.fetch_best(cfg["stations"], secret("AQICN_TOKEN"), cfg["max_age_hours"],
                              cfg["max_distance_km"], LAT, LON)
    except Exception as error:
        aq = None
        notes.append(f"AQICN unavailable: {error}")

    fused = fuse(primary, ow, aq)
    cfg = SETTINGS["impute"]
    table, report = impute(fused, cfg["max_interpolate_hours"], cfg["max_seasonal_hours"])
    return finalize(table), report, notes