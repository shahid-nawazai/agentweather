import pandas as pd

from scripts.run_pipeline import _raw_observations


def test_raw_observations_preserve_each_available_source():
    time = pd.Timestamp("2026-12-18T12:00:00Z")
    table = pd.DataFrame(
        [{
            "temperature_c": 10.0,
            "aqi": 100.0,
            "ow_temp_c": 11.0,
            "ow_aqi_us": 120.0,
            "aqicn_aqi": 95.0,
            "aqicn_status": "ok",
        }],
        index=pd.DatetimeIndex([time], name="time"),
    )

    raw = _raw_observations(table, "Islamabad")

    assert set(raw["source"]) == {"open_meteo", "openweather", "aqicn"}
    assert raw.loc[raw["source"] == "open_meteo", "temperature_c"].iloc[0] == 10.0
    assert raw.loc[raw["source"] == "openweather", "ow_temp_c"].iloc[0] == 11.0
    assert raw.loc[raw["source"] == "aqicn", "aqicn_aqi"].iloc[0] == 95.0
