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

Deploy `app.py` from this repository using Streamlit Community Cloud. Configure `requirements-dashboard.txt` as the dependency file and set the three Hopsworks values above as Streamlit app secrets so the dashboard can read forecast and activity feature groups. Add the resulting public app URL here after deployment.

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
