"""Stage 2: fetch the last 48 hours, fuse the sources, impute gaps, and show the result."""
import pandas as pd

from agentweather.config import PRIMARY_COLS, ROOT
from agentweather.pipeline import build_live_frame

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

table, report, notes = build_live_frame(hours_back=48)

print("=== Last 6 hours (UTC) ===")
print(table[PRIMARY_COLS].tail(6).round(1))

print("\n=== Coverage ===")
print(f"hours: {len(table)} | from {table.index[0]} to {table.index[-1]}")
print(f"complete rows: {int(table['row_complete'].sum())} of {len(table)}")
print(f"imputed values: {int(table['n_imputed'].sum())}")
print(f"AQICN status: {table['aqicn_status'].iloc[-1]}")

print("\n=== Open-Meteo vs OpenWeather (same hour) ===")
ow_rows = table[table["ow_temp_c"].notna()]
if ow_rows.empty:
    print("no OpenWeather reading in this run")
else:
    row = ow_rows.iloc[-1]
    print(f"hour {ow_rows.index[-1]}")
    for name, ours, theirs in [("temperature_c", "temperature_c", "ow_temp_c"),
                               ("humidity_pct", "humidity_pct", "ow_humidity_pct"),
                               ("wind_speed_ms", "wind_speed_ms", "ow_wind_speed_ms"),
                               ("aqi (US scale)", "aqi", "ow_aqi_us"),
                               ("pm2_5", "pm2_5", "ow_pm2_5")]:
        print(f"{name:16} open-meteo {row[ours]:8.1f} | openweather {row[theirs]:8.1f}")
    print(f"fallback columns used: {row['fallback_cols'] or 'none'}")

print("\n=== Imputation report ===")
print(report[report["hours"] > 0].to_string(index=False) if (report["hours"] > 0).any()
      else "nothing to fill")

for note in notes:
    print("NOTE:", note)

out = ROOT / "data"
out.mkdir(exist_ok=True)
table.to_csv(out / "live_sample.csv")
print(f"\nsaved {out / 'live_sample.csv'}")