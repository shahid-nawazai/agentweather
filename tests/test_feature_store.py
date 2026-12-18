import pandas as pd

from agentweather.features.store import (
    FeatureStoreClient,
    HopsworksConfig,
    WEATHER_FEATURES_TRAINING_VERSION,
)


class RecordingFeatureGroup:
    def insert(self, frame, write_options):
        self.write_options = write_options


class RecordingFeatureStore:
    def __init__(self):
        self.feature_group = RecordingFeatureGroup()
        self.version = None

    def get_or_create_feature_group(self, **kwargs):
        self.version = kwargs["version"]
        return self.feature_group


def test_training_feature_upsert_waits_for_hopsworks_job():
    client = FeatureStoreClient(HopsworksConfig(host="host", project="project", api_key="key"))
    feature_store = RecordingFeatureStore()
    client._fs = feature_store

    client.upsert_weather_features(
        pd.DataFrame({"city": ["Islamabad"]}),
        version=WEATHER_FEATURES_TRAINING_VERSION,
    )

    assert feature_store.version == WEATHER_FEATURES_TRAINING_VERSION
    assert feature_store.feature_group.write_options == {"wait_for_job": True}
