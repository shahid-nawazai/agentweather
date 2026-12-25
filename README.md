# AgentWeather

24-hour weather and air-quality forecasting for Islamabad. The project includes hourly ingestion, historical backfill and training, a LangGraph forecast/alert/report/drift workflow, Hopsworks storage, and a Streamlit dashboard.

## Local setup (Windows)

From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dashboard,models,test]"
Copy-Item .env.example .env
```

Add your API keys to `.env`. Open-Meteo works without a key; OpenWeather, AQICN, Groq, and Hopsworks are optional for local use. Never commit `.env`.

## Run locally

For the first run, fetch historical data and build local training artifacts (internet access to Open-Meteo is required; `--offline` only disables Hopsworks):

```powershell
python scripts\run_pipeline.py --mode daily --offline
```

Add `--fast` to train on the latest 180 days using Ridge and HistGradientBoosting instead of evaluating every model family.

Then fetch current observations, forecast, and run the agents:

```powershell
python scripts\run_pipeline.py --mode hourly --offline
```

The hourly command writes `artifacts\latest_forecast.json` and local JSONL activity logs under `data\logs`. Add `--enable-llm` to allow Groq calls; without it, deterministic alert/report text is used. Alternatively, run the forecast against existing feature/model files with:

```powershell
python scripts\run_forecast.py
```

Run the dashboard locally:

```powershell
streamlit run app.py
```

## Hopsworks and scheduled jobs

To persist features, forecasts, alerts, reports, decisions, and drift events to Hopsworks, set `HOPSWORKS_HOST`, `HOPSWORKS_PROJECT`, and `HOPSWORKS_API_KEY` in `.env`, then run the pipeline without `--offline`. Set `HOPSWORKS_LOGS_ENABLED=true` to enable log uploads. The daily job registers a promoted model only when its validation score improves on the current champion.

GitHub Actions runs ingestion and forecasting hourly and backfill/training daily. Configure these repository secrets:

- `HOPSWORKS_HOST`
- `HOPSWORKS_PROJECT`
- `HOPSWORKS_API_KEY`
- `OPENWEATHER_API_KEY`
- `AQICN_TOKEN`
- `GROQ_API_KEY` (optional; deterministic fallbacks are used when absent)

Run the daily workflow once before the hourly workflow if the Feature Store and Model Registry are empty.
Manual daily workflow runs default to the faster 180-day bootstrap; disable the `fast` input for full-history model comparison.

## Dashboard deployment

Deploy `app.py` from this repository using Streamlit Community Cloud. Configure `requirements-dashboard.txt` as the dependency file and set the three Hopsworks values above as Streamlit app secrets so the dashboard can read forecast and activity feature groups.https://agentweather-nqeuizpv4ocmghbdffoc69.streamlit.app/.

Generate the current system report after running ingestion/training:

```powershell
python scripts\generate_report.py
```

## Tests

```powershell
python -m pytest -q
```

## Current data/model behavior

- Open-Meteo supplies historical and hourly weather/air-quality data. OpenWeather can provide current-hour fallbacks; AQICN is retained as a separate feed when a fresh nearby station is available.
- Imputation rejects out-of-range values, interpolates gaps up to three hours, uses the same hour on the prior day for gaps up to 24 hours, assumes short rain gaps are dry, and leaves longer gaps missing. Imputed values are flagged.
- Forecast outputs include AQI, temperature, humidity, wind speed and direction, precipitation amount and probability, UV, plus PM2.5. Wind direction is modeled as sine/cosine components and converted back to degrees.
- Training compares Ridge, Random Forest, HistGradientBoosting, SARIMAX, and LSTM candidates using chronological splits with a 24-hour embargo. It records RMSE, MAE, R², and a 24-hour persistence baseline. Permutation importance is used for model explanations.
- Scheduled daily training uses the full configured history and all five candidates. Drift-triggered training is a faster recovery run using the latest 180 days and HistGradientBoosting/Ridge, with per-target progress output.
- Hazard alerts use fixed thresholds. The report and alert wording can call Groq when enabled; deterministic text is the fallback. Drift uses PSI for numeric features and recent forecast errors against validation RMSE.

# AgentWeather System Report

Generated from the current local artifacts and activity logs. Regenerate after a daily training run and after collecting agent activity:

```powershell
python scripts\generate_report.py
```

## Data sources and feature preparation

Open-Meteo provides historical and live weather and air-quality data. OpenWeather supplies optional current conditions and fallback values; AQICN readings are kept separately when a recent station is available. The latest local raw sample contains: open_meteo: 60, openweather: 1.

Fusion uses Open-Meteo as primary and only fills the newest-hour gaps from OpenWeather. AQICN remains a separate feature source. Imputation flags each filled cell, rejects out-of-range values, linearly interpolates gaps up to three hours, uses the prior day's same hour for gaps up to 24 hours, assumes short precipitation gaps are dry, and leaves longer gaps missing.

Time features include local cyclical hour/day values; engineered metrics include lags, hourly differences, rolling means, and sine/cosine wind-direction features. Historical targets are joined by timestamp at t+24; the newest 24 hours are excluded from supervised targets.

## Model choices and evaluation

Configured candidates are Ridge, Random Forest, HistGradientBoosting, SARIMAX, and LSTM. Families present in saved candidate evaluations: hist_gradient_boosting, ridge. The target split is chronological with a 24-hour embargo. The persistence baseline uses the latest observed value as the forecast for the following day.

**Artifact status:** Saved metrics include AQI and both wind-direction components.

Measured results available in the saved metrics:

| Target | Champion | Validation RMSE | MAE | R2 | Naive RMSE | Test RMSE |
|---|---|---:|---:|---:|---:|---:|
| aqi_t24 | existing | 13.734134781766953 | 16.07637992014628 | -0.4108550056223561 | 20.031245689135783 | 22.252571106277642 |
| temperature_c_t24 | ridge | 1.1174862718278114 | 0.8659333508386389 | 0.9115686511640733 | 1.0769508582685663 | 1.4403100183924913 |
| humidity_pct_t24 | ridge | 8.234117347852093 | 6.494970821252567 | 0.6219655543361232 | 9.478695013765721 | 10.295757350079766 |
| wind_speed_ms_t24 | hist_gradient_boosting | 0.8576045557087097 | 0.6378826344993531 | -0.043524392193655226 | 1.0924369695375422 | 1.0251382142494907 |
| rain_mm_t24 | existing | 0.5704788956813303 | 0.20470922517742932 | -0.03630305594982497 | 0.9136337822688553 | 0.43620964239549775 |
| pm2_5_t24 | existing | 12.187556068764744 | 10.13726099452442 | 0.5100528280149388 | 14.300293995583749 | 21.833014387085182 |
| uv_index_t24 | ridge | 0.3353473996316991 | 0.23015405082509113 | 0.9375168700680002 | 0.2442012374517999 | 0.44704157935396455 |
| wind_dir_sin_t24 | hist_gradient_boosting | 0.5894900321486409 | 0.4938031108315738 | -0.005711966948556801 | 0.7572840670828455 | 0.6547538311385954 |
| wind_dir_cos_t24 | hist_gradient_boosting | 0.3952077449046657 | 0.2924472739347412 | 0.4140646876028746 | 0.5123392662348526 | 0.38338389681036006 |

Metrics are read from the local `artifacts/metrics.json`; a blank table means training has not yet been run. Model explanations use permutation importance on validation data. Targets with no valid train/validation/test samples are skipped rather than fabricated.

## Agent, alert, and drift performance

- Agent decisions logged: 34.
- Rule-triggered alerts logged: 1. Severity counts: {'sensitive_groups': 1}.
- Alert feedback records: 0 (none). Human feedback is directional and should not be treated as independent ground truth or safety validation.
- Drift events: 247 ({'data': 247}). Drift-triggered training requests: 247.
- LLM calls: 0; failures: 0; mean logged latency: not measured.
- Missing Groq credentials or disabled LLM calls use deterministic alert/report text. Failed calls are retained with status and error details.

## Issues and limitations

- AQICN coverage is location-dependent; no fresh station near Islamabad means the model relies on other sources for that run.
- OpenWeather is live-only in this implementation; backfill history comes from Open-Meteo.
- A public dashboard URL is not generated by this report. Configure Streamlit Community Cloud and Hopsworks secrets, then add the deployed URL to the project submission.
- Drift thresholds are operational triggers and require review/tuning against longer-running production logs.
