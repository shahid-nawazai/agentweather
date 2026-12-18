import numpy as np
import pandas as pd
import pytest
import requests

from agentweather.data import aqicn, http, openmeteo, openweather
from agentweather.data.fusion import fuse
from agentweather.data.impute import impute
from agentweather.pipeline import build_live_frame, finalize


def hourly(n, start="2026-12-10 00:00"):
    return pd.date_range(start, periods=n, freq="h", tz="UTC")


def daily_pattern(n):
    return pd.Series(20 + 5 * np.sin(np.arange(n) * 2 * np.pi / 24), index=hourly(n))


# ---------- Open-Meteo parsing ----------
def test_parse_hourly_handles_nulls_and_missing_variables():
    payload = {"hourly": {"time": ["2026-12-18T08:00", "2026-12-18T09:00"],
                          "temperature_2m": [9.5, None]}}
    frame = openmeteo.parse_hourly(payload, openmeteo.WEATHER_VARS)
    assert str(frame.index.tz) == "UTC"
    assert frame["temperature_c"].iloc[0] == 9.5
    assert np.isnan(frame["temperature_c"].iloc[1])
    assert frame["humidity_pct"].isna().all()  # variable absent from reply -> NaN


# ---------- OpenWeather ----------
def test_us_aqi_from_pm25():
    assert openweather.us_aqi(133.47, None) == 209
    assert openweather.us_aqi(8.0, None) == 44
    assert openweather.us_aqi(None, None) is None
    assert openweather.us_aqi(10.0, 200.0) == 123  # PM10 sub-index is larger


def test_parse_current_aligns_to_hour():
    stamp = int(pd.Timestamp("2026-12-18 09:34:21", tz="UTC").timestamp())
    weather = {"dt": stamp, "main": {"temp": 9.9, "humidity": 70, "pressure": 1015},
               "wind": {"speed": 2.1, "deg": 300}, "clouds": {"all": 20}}
    air = {"list": [{"main": {"aqi": 5}, "components": {"pm2_5": 133.47, "pm10": 160.0}}]}
    record = openweather.parse_current(weather, air)
    assert record["time"] == pd.Timestamp("2026-12-18 09:00", tz="UTC")
    assert record["ow_precip_mm"] == 0.0
    assert record["ow_aqi_us"] == 209


# ---------- AQICN ----------
def fake_feed(payload):
    return lambda url, params=None, secrets=(), timeout=20: payload


NOW = pd.Timestamp("2026-12-18 09:00", tz="UTC")


def test_aqicn_statuses(monkeypatch):
    def run(payload):
        monkeypatch.setattr(aqicn, "get_json", fake_feed(payload))
        return aqicn.check_station("@1", "t", 3, 40, 33.69, 73.05, NOW)["status"]

    assert run({"status": "error", "data": "Unknown station"}) == "no_data"
    assert run({"status": "ok", "data": {"aqi": 80}}) == "no_time"
    old = {"status": "ok", "data": {"aqi": 154, "time": {"iso": "2026-02-16T17:00:00+05:00"},
                                    "city": {"name": "x", "geo": [33.7, 73.1]}}}
    assert run(old) == "stale"
    far = {"status": "ok", "data": {"aqi": 160, "time": {"iso": "2026-12-18T13:00:00+05:00"},
                                    "city": {"name": "Amritsar", "geo": [31.6, 74.9]}}}
    assert run(far) == "too_far"
    good = {"status": "ok", "data": {"aqi": 120, "time": {"iso": "2026-12-18T13:00:00+05:00"},
                                     "city": {"name": "ok", "geo": [33.7, 73.1]},
                                     "iaqi": {"pm25": {"v": 44}}}}
    assert run(good) == "ok"


def test_aqicn_fetch_best_reports_no_fresh_station(monkeypatch):
    monkeypatch.setattr(aqicn, "get_json", fake_feed({"status": "ok", "data": {"aqi": 80}}))
    result = aqicn.fetch_best(["@1", "@2"], "t", 3, 40, 33.69, 73.05, NOW)
    assert result["aqicn_status"] == "no_fresh_station"
    assert result["aqicn_detail"] == "@1:no_time;@2:no_time"


def test_aqicn_request_error_is_a_status_not_a_crash(monkeypatch):
    def boom(*args, **kwargs):
        raise http.FetchError("down")
    monkeypatch.setattr(aqicn, "get_json", boom)
    result = aqicn.fetch_best(["@1"], "t", 3, 40, 33.69, 73.05, NOW)
    assert result["aqicn_detail"] == "@1:error"


# ---------- HTTP safety ----------
def test_error_messages_never_contain_the_key(monkeypatch):
    class Session:
        def get(self, url, params=None, timeout=None):
            raise requests.ConnectionError(f"failed for {url}?appid=SECRETKEY123")
    monkeypatch.setattr(http, "_session", lambda: Session())
    with pytest.raises(http.FetchError) as caught:
        http.get_json("https://example.com", {"appid": "SECRETKEY123"}, secrets=("SECRETKEY123",))
    assert "SECRETKEY123" not in str(caught.value)


# ---------- Fusion ----------
def primary_frame(n=4):
    index = hourly(n, "2026-12-18 06:00")
    return pd.DataFrame({"aqi": 139.0, "temperature_c": 9.0, "precip_mm": 0.0,
                         "humidity_pct": 60.0, "uv_index": 0.8, "wind_speed_ms": 2.0,
                         "wind_dir_deg": 100.0}, index=index)


def test_fuse_fills_gaps_by_priority_and_keeps_both_sources():
    primary = primary_frame()
    primary.loc["2026-12-18 09:00", "aqi"] = np.nan
    ow = {"time": pd.Timestamp("2026-12-18 09:00", tz="UTC"), "ow_temp_c": 9.9,
          "ow_aqi_us": 209, "ow_humidity_pct": 70.0}
    aq = {"time": pd.Timestamp("2026-12-18 09:00", tz="UTC"), "aqicn_status": "no_fresh_station"}
    fused = fuse(primary, ow, aq)
    last = fused.loc["2026-12-18 09:00"]
    assert last["aqi"] == 209                      # gap filled from OpenWeather
    assert last["temperature_c"] == 9.0            # Open-Meteo kept where present
    assert last["ow_temp_c"] == 9.9                # and OpenWeather still kept separately
    assert last["fallback_cols"] == "aqi"
    assert last["aqicn_status"] == "no_fresh_station"
    assert fused["aqicn_status"].iloc[0] == "not_collected"


def test_fuse_without_extra_sources():
    fused = fuse(primary_frame())
    assert len(fused) == 4 and (fused["fallback_cols"] == "").all()


# ---------- Imputation ----------
def test_short_gap_is_interpolated_and_flagged():
    s = pd.DataFrame({"temperature_c": [10.0, 11.0, np.nan, np.nan, 14.0, 15.0]}, index=hourly(6))
    out, report = impute(s)
    assert out["temperature_c"].tolist() == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    assert out["temperature_c_imputed"].tolist() == [False, False, True, True, False, False]
    assert (report[(report.method == "interpolate")]["hours"] == 2).all()


def test_medium_gap_uses_same_hour_yesterday():
    s = daily_pattern(96).to_frame("temperature_c")
    truth = s["temperature_c"].copy()
    s.iloc[60:66] = np.nan
    out, _ = impute(s)
    assert out["temperature_c_imputed"].iloc[60:66].all()
    np.testing.assert_allclose(out["temperature_c"].iloc[60:66], truth.iloc[36:42])


def test_long_gap_is_left_missing():
    s = daily_pattern(120).to_frame("temperature_c")
    s.iloc[40:70] = np.nan
    out, report = impute(s)
    assert out["temperature_c"].iloc[40:70].isna().all()
    assert not out["temperature_c_imputed"].iloc[40:70].any()
    assert report[(report.method == "unfilled")]["hours"].iloc[0] == 30


def test_trailing_gap_filled_from_yesterday():
    s = daily_pattern(72).to_frame("temperature_c")
    truth = s["temperature_c"].copy()
    s.iloc[-2:] = np.nan
    out, _ = impute(s)
    np.testing.assert_allclose(out["temperature_c"].iloc[-2:], truth.iloc[-26:-24])


def test_missing_hour_rows_are_created():
    s = pd.DataFrame({"temperature_c": [10.0, 12.0]}, index=hourly(3)[[0, 2]])
    out, _ = impute(s)
    assert len(out) == 3 and out["temperature_c"].iloc[1] == 11.0


def test_wind_direction_wraps_around_north():
    s = pd.DataFrame({"wind_dir_deg": [350.0, np.nan, 10.0]}, index=hourly(3))
    out, _ = impute(s)
    value = out["wind_dir_deg"].iloc[1]
    assert min(value, 360 - value) < 1.0  # about 0 degrees, not 180


def test_rain_gap_assumed_dry_and_uv_not_negative():
    s = pd.DataFrame({"precip_mm": [1.0, np.nan, np.nan, np.nan, np.nan, 0.5],
                      "uv_index": [0.0, 0.0, np.nan, 0.0, 0.0, 0.0]}, index=hourly(6))
    out, _ = impute(s)
    assert out["precip_mm"].iloc[1:5].eq(0.0).all()
    assert out["precip_mm_imputed"].iloc[1:5].all()
    assert (out["uv_index"] >= 0).all()


def test_out_of_range_values_become_missing_then_filled():
    s = pd.DataFrame({"humidity_pct": [50.0, 150.0, 60.0]}, index=hourly(3))
    out, report = impute(s)
    assert out["humidity_pct"].iloc[1] == 55.0
    assert "out_of_range" in report["method"].values


# ---------- Whole pipeline (fetchers replaced by fakes) ----------
def test_pipeline_glue(monkeypatch):
    primary = primary_frame(30)
    primary = primary.drop(primary.index[10:12])  # two missing hours
    ow = {"time": primary.index[-1], "ow_temp_c": 9.9, "ow_aqi_us": 209}
    aq = {"time": primary.index[-1], "aqicn_status": "no_fresh_station",
          "aqicn_detail": "@1:stale"}
    monkeypatch.setattr("agentweather.pipeline.openmeteo.fetch_recent", lambda hours_back: primary)
    monkeypatch.setattr("agentweather.pipeline.openweather.fetch_current", lambda: ow)
    monkeypatch.setattr("agentweather.pipeline.aqicn.fetch_best", lambda *a, **k: aq)
    monkeypatch.setattr("agentweather.pipeline.secret", lambda name: "x")
    table, report, notes = build_live_frame(48)
    assert len(table) == 30 and table["row_complete"].all()
    assert table["n_imputed"].sum() > 0
    assert table["aqicn_status"].iloc[-1] == "no_fresh_station"
    assert notes == []


def test_pipeline_survives_a_failing_source(monkeypatch):
    primary = primary_frame(10)
    def fail():
        raise http.FetchError("OpenWeather down")
    monkeypatch.setattr("agentweather.pipeline.openmeteo.fetch_recent", lambda hours_back: primary)
    monkeypatch.setattr("agentweather.pipeline.openweather.fetch_current", fail)
    monkeypatch.setattr("agentweather.pipeline.secret", lambda name: "x")
    monkeypatch.setattr("agentweather.pipeline.aqicn.fetch_best",
                        lambda *a, **k: {"time": primary.index[-1], "aqicn_status": "no_fresh_station"})
    table, report, notes = build_live_frame(48)
    assert len(table) == 10 and any("OpenWeather unavailable" in n for n in notes)