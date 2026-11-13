"""Explicit application model sources; paths are relative to the project root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORRECTED_EXPERIMENT = ROOT / 'reports/results/experiments/full-training-frozen-v2-20261106-run02'
CORRECTED_MODEL = CORRECTED_EXPERIMENT / 'flight_plus_weather_lightgbm.joblib'
CORRECTED_MANIFEST = CORRECTED_EXPERIMENT / 'experiment_manifest.json'
DEFAULT_SOURCE = 'Corrected LightGBM BTS/NOAA model'
HISTORICAL_SOURCE = 'Historical XGBoost (explicit legacy selection)'
DEMO_SOURCE = 'Legacy synthetic demo (explicit selection)'
MODEL_SOURCES = {
    DEFAULT_SOURCE: CORRECTED_MODEL,
    HISTORICAL_SOURCE: ROOT / 'models/real_flight_weather.joblib',
    DEMO_SOURCE: ROOT / 'models/proposed_model.joblib',
}
