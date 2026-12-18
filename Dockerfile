FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
# Provide the OpenMP runtime used by native ML libraries on the slim base image.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./requirements.txt
RUN python -m pip install -r requirements.txt

COPY app ./app
COPY data/real/processed/weather.csv ./data/real/processed/
COPY data/real/raw/bts/*.zip ./data/real/raw/bts/
COPY data/real/q2_2024/processed/weather.csv ./data/real/q2_2024/processed/
COPY data/real/q2_2024/raw/bts/*.zip ./data/real/q2_2024/raw/bts/
COPY reports/results/external-q2-2024-frozen-v2-final/external_metrics.csv ./reports/results/external-q2-2024-frozen-v2-final/

COPY src ./src
COPY models ./models
COPY reports/results/real ./reports/results/real
COPY reports/results/experiments/full-training-frozen-v2-20261106-run02/flight_plus_weather_lightgbm.joblib ./reports/results/experiments/full-training-frozen-v2-20261106-run02/flight_plus_weather_lightgbm.joblib
COPY reports/results/experiments/full-training-frozen-v2-20261106-run02/experiment_manifest.json ./reports/results/experiments/full-training-frozen-v2-20261106-run02/experiment_manifest.json
COPY reports/results/experiments/full-training-frozen-v2-20261106-run02/flight_only_lightgbm.joblib reports/results/experiments/full-training-frozen-v2-20261106-run02/flight_only_lightgbm_test_predictions.csv reports/results/experiments/full-training-frozen-v2-20261106-run02/flight_plus_weather_lightgbm_test_predictions.csv reports/results/experiments/full-training-frozen-v2-20261106-run02/model_comparison.csv reports/results/experiments/full-training-frozen-v2-20261106-run02/frozen_selection.json reports/results/experiments/full-training-frozen-v2-20261106-run02/SHA256SUMS.txt ./reports/results/experiments/full-training-frozen-v2-20261106-run02/
# Fail the build if native imports, the selected artifact or comparison evidence fail.
RUN python -c "from src.prediction.model_sources import CORRECTED_MODEL, CORRECTED_MANIFEST; from src.prediction.predict import FlightDelayPredictor; from src.evaluation.comparison import load_comparison; p = FlightDelayPredictor(str(CORRECTED_MODEL), CORRECTED_MANIFEST); r = load_comparison(); print(p.model_name, p.threshold, len(r['metrics']))"

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"

CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
