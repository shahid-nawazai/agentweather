from __future__ import annotations

import os
from dataclasses import dataclass

import hopsworks
import pandas as pd


@dataclass
class HopsworksConfig:
    host: str
    project: str
    api_key: str

    @classmethod
    def from_env(cls) -> "HopsworksConfig":
        host = os.getenv("HOPSWORKS_HOST", "").strip()
        project = os.getenv("HOPSWORKS_PROJECT", "agentweather").strip()
        api_key = os.getenv("HOPSWORKS_API_KEY", "").strip()
        if not host or not api_key:
            raise ValueError("HOPSWORKS_HOST and HOPSWORKS_API_KEY must be set in .env")
        return cls(host=host, project=project, api_key=api_key)


class FeatureStoreClient:
    def __init__(self, config: HopsworksConfig) -> None:
        self.config = config
        self._project = None
        self._fs = None

    def connect(self):
        if self._fs is None:
            self._project = hopsworks.login(
                host=self.config.host,
                project=self.config.project,
                api_key_value=self.config.api_key,
            )
            self._fs = self._project.get_feature_store()
        return self._fs

    def upsert_raw_observations(self, df: pd.DataFrame, version: int = 1) -> None:
        fs = self.connect()
        fg = fs.get_or_create_feature_group(
            name="raw_observations",
            version=version,
            primary_key=["city", "source", "event_time"],
            event_time="event_time",
            description="Raw hourly weather and air-quality observations from Open-Meteo, OpenWeather, and AQICN.",
        )
        fg.insert(df, write_options={"wait_for_job": False})

    def upsert_weather_features(self, df: pd.DataFrame, version: int = 1) -> None:
        fs = self.connect()
        fg = fs.get_or_create_feature_group(
            name="weather_features",
            version=version,
            primary_key=["city", "event_time"],
            event_time="event_time",
            description="Engineered hourly weather and air-quality features with wind sin/cos, lags, rates, and rolling averages.",
        )
        fg.insert(df, write_options={"wait_for_job": False})
