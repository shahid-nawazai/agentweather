import numpy as np
import pandas as pd
import joblib

from agentweather.models.architectures import LSTMRegressor
from agentweather.models.train import chronological_gap_split, train_and_evaluate


def test_chronological_gap_split_and_training(tmp_path):
    times = pd.date_range("2025-01-01T00:00:00Z", periods=400, freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    temp = 20.0 + 5.0 * np.sin(np.arange(400) * 2 * np.pi / 24.0) + rng.normal(0, 0.5, 400)
    rain = np.where(np.arange(400) % 37 == 0, 0.4, 0.0)

    df = pd.DataFrame(
        {
            "city": ["Islamabad"] * 400,
            "event_time": times,
            "temperature_c": temp,
            "humidity_pct": rng.uniform(30, 80, 400),
            "wind_speed_ms": rng.uniform(0.5, 5.0, 400),
            "rain_mm": rain,
            "pm2_5": rng.uniform(10, 120, 400),
            "uv_index": rng.uniform(0, 8, 400),
            "temperature_c_t24": np.roll(temp, -24),
            "humidity_pct_t24": rng.uniform(30, 80, 400),
            "wind_speed_ms_t24": rng.uniform(0.5, 5.0, 400),
            "rain_mm_t24": np.roll(rain, -24),
            "pm2_5_t24": rng.uniform(10, 120, 400),
            "uv_index_t24": rng.uniform(0, 8, 400),
            "rain_24h_binary": (np.roll(rain, -24) >= 0.1).astype(int),
        }
    )

    splits = chronological_gap_split(df, gap_hours=24)
    assert (splits.val["event_time"].min() - splits.train["event_time"].max()) >= pd.Timedelta(hours=24)
    assert (splits.test["event_time"].min() - splits.val["event_time"].max()) >= pd.Timedelta(hours=24)

    metrics = train_and_evaluate(df, artifacts_dir=tmp_path, gap_hours=24)
    assert "temperature_c_t24" in metrics["regression"]
    temperature_metrics = metrics["regression"]["temperature_c_t24"]
    assert {"val_mae", "val_rmse", "val_r2", "naive_val", "feature_importance"} <= temperature_metrics.keys()
    assert {
        "hist_gradient_boosting",
        "random_forest",
        "ridge",
        "sarimax",
        "lstm",
    } <= temperature_metrics["candidate_validation"].keys()
    assert "test_brier" in metrics["rain_classifier"]
    assert {"val_rmse", "val_mae", "val_r2", "naive_val"} <= metrics["rain_classifier"].keys()


def test_lstm_model_round_trips_and_predicts_with_history(tmp_path):
    features = pd.DataFrame({
        "temperature_c": np.linspace(0.0, 10.0, 40),
        "humidity_pct": np.linspace(20.0, 80.0, 40),
    })
    target = np.linspace(1.0, 5.0, 40)
    model = LSTMRegressor(sequence_length=6, hidden_size=4, epochs=1).fit(features, target)
    path = tmp_path / "lstm.joblib"
    joblib.dump(model, path)

    restored = joblib.load(path)
    prediction = restored.predict_window(features.tail(6))

    assert prediction.shape == (1,)
    assert np.isfinite(prediction[0])


def test_fast_candidate_selection_and_progress_output(tmp_path, capsys):
    times = pd.date_range("2025-01-01T00:00:00Z", periods=400, freq="h", tz="UTC")
    temperature = 18.0 + 5.0 * np.sin(np.arange(400) * 2 * np.pi / 24.0)
    df = pd.DataFrame({
        "event_time": times,
        "temperature_c": temperature,
        "temperature_c_t24": np.roll(temperature, -24),
    })

    metrics = train_and_evaluate(
        df,
        artifacts_dir=tmp_path,
        candidate_families=("hist_gradient_boosting", "ridge"),
        progress=True,
    )

    assert set(metrics["regression"]["temperature_c_t24"]["candidate_validation"]) == {
        "hist_gradient_boosting",
        "ridge",
    }
    assert "Training target temperature_c_t24" in capsys.readouterr().out
