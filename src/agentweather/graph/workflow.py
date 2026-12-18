from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

import pandas as pd

from agentweather.graph.inference import ForecastBundle

try:
    from langgraph.graph import END, StateGraph
    HAS_LANGGRAPH = True
except ImportError:
    END = "__end__"
    StateGraph = None
    HAS_LANGGRAPH = False


class WeatherGraphState(TypedDict, total=False):
    features_path: str
    artifacts_dir: str
    features_df: pd.DataFrame
    forecast: dict[str, Any]
    summary: str
    engine: str


def _load_features_node(state: WeatherGraphState) -> WeatherGraphState:
    path = Path(state.get("features_path", "data/backfill_features.parquet"))
    if not path.exists():
        fallback = Path("data/weather_features.parquet")
        path = fallback if fallback.exists() else path
    if not path.exists():
        raise FileNotFoundError(f"No feature parquet found at {path}")
    df = pd.read_parquet(path)
    return {"features_df": df}


def _predict_node(state: WeatherGraphState) -> WeatherGraphState:
    artifacts_dir = state.get("artifacts_dir", "artifacts")
    bundle = ForecastBundle(artifacts_dir=artifacts_dir)
    forecast = bundle.predict_latest(state["features_df"])
    return {"forecast": forecast}


def _format_summary_node(state: WeatherGraphState) -> WeatherGraphState:
    fc = state["forecast"]
    preds = fc.get("predictions", {})
    rain_p = fc.get("rain_24h_probability")
    rain_str = f"{rain_p:.1%}" if isinstance(rain_p, (int, float)) else "n/a"
    summary = (
        f"{fc.get('city', 'Islamabad')} t+24h ({fc.get('target_time_utc')}): "
        f"temp={preds.get('temperature_c_t24', float('nan')):.1f} C, "
        f"humidity={preds.get('humidity_pct_t24', float('nan')):.0f}%, "
        f"wind={preds.get('wind_speed_ms_t24', float('nan')):.1f} m/s, "
        f"rain={preds.get('rain_mm_t24', float('nan')):.2f} mm (P>=0.1mm: {rain_str}), "
        f"PM2.5={preds.get('pm2_5_t24', float('nan')):.1f}, "
        f"UV={preds.get('uv_index_t24', float('nan')):.1f}"
    )
    return {"summary": summary}


def run_forecast_graph(
    features_path: str | Path = "data/backfill_features.parquet",
    artifacts_dir: str | Path = "artifacts",
) -> dict[str, Any]:
    initial_state: WeatherGraphState = {
        "features_path": str(features_path),
        "artifacts_dir": str(artifacts_dir),
    }

    if HAS_LANGGRAPH and StateGraph is not None:
        builder = StateGraph(WeatherGraphState)
        builder.add_node("load_features", _load_features_node)
        builder.add_node("predict_t24", _predict_node)
        builder.add_node("format_summary", _format_summary_node)
        builder.set_entry_point("load_features")
        builder.add_edge("load_features", "predict_t24")
        builder.add_edge("predict_t24", "format_summary")
        builder.add_edge("format_summary", END)
        app = builder.compile()
        result = app.invoke(initial_state)
        result["engine"] = "langgraph"
        return result

    state = {**initial_state, **_load_features_node(initial_state)}
    state = {**state, **_predict_node(state)}
    state = {**state, **_format_summary_node(state)}
    state["engine"] = "sequential_fallback"
    return state
