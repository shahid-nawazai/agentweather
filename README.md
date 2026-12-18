# AgentWeather

24-hour weather and air quality forecasting for Islamabad (in development).

## Setup (Windows)

    py -3.12 -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    copy .env.example .env
    python scripts\check_keys.py