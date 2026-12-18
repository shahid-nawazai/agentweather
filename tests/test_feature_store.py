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


class RecordingModel:
    def save(self, path):
        self.saved_path = path


class RecordingPythonRegistry:
    def create_model(self, **kwargs):
        self.options = kwargs
        return RecordingModel()


class RecordingModelRegistry:
    def __init__(self):
        self.python = RecordingPythonRegistry()


class RecordingProject:
    def __init__(self):
        self.model_registry = RecordingModelRegistry()

    def get_model_registry(self):
        return self.model_registry


def test_model_registration_formats_tags_for_hopsworks(tmp_path):
    client = FeatureStoreClient(HopsworksConfig(host="host", project="project", api_key="key"))
    project = RecordingProject()
    client._project = project
    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"model")

    client.register_model(
        name="agentweather_aqi",
        model_path=model_path,
        metrics={},
        description="AQI forecast",
        tags={"target": "aqi_t24", "family": "ridge"},
    )

    assert project.model_registry.python.options["tags"] == [
        {"name": "target", "value": "aqi_t24"},
        {"name": "family", "value": "ridge"},
    ]
