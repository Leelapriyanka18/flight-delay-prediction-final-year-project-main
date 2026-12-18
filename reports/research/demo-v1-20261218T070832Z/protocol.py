"""Run from project root with python -m scripts.demo_experiment. Never promotes models."""
from datetime import datetime, UTC
from itertools import product
from pathlib import Path
import hashlib
import json
import shutil
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.prediction.model_sources import CORRECTED_EXPERIMENT as BASE
from src.real_data.train import FLIGHT_NUM, WEATHER_NUM, FLIGHT_CAT, _prepare, _pipeline, _metrics, _threshold
from src.real_data.protocol_v2 import with_availability, temporal_folds, ensure_boundary


def data():
    manifest = json.loads((BASE / "experiment_manifest.json").read_text())
    path = Path(manifest["dataset_path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["dataset_sha256"]:
        raise ValueError("Dataset hash changed")
    df = pd.read_csv(path)
    df = with_availability(_prepare(df[df.flight_date <= "2024-03-15"]))
    train = df[df.flight_date <= "2024-03-01"]
    validation = df[df.flight_date >= "2024-03-04"]
    calibration = validation[validation.flight_date <= "2024-03-06"]
    tune = validation[validation.flight_date.between("2024-03-09", "2024-03-10")]
    review = validation[validation.flight_date >= "2024-03-13"]
    for a,b in [(train,calibration),(calibration,tune),(tune,review)]:
        ensure_boundary(a,b)
    return train, calibration, tune, review


def build(leaves, rate, reduced):
    numeric = FLIGHT_NUM + WEATHER_NUM
    if reduced:
        numeric = [c for c in numeric if c not in ("season", "is_peak_hour", "is_weekend")]
    model = LGBMClassifier(n_estimators=180, num_leaves=leaves, learning_rate=rate,
                           class_weight="balanced", n_jobs=2, random_state=42, verbosity=-1)
    return _pipeline(numeric, FLIGHT_CAT, model).set_params(smote="passthrough")


def logit(p):
    p = np.clip(p, 1e-7, 1-1e-7)
    return np.log(p/(1-p)).reshape(-1,1)


def main():
    out = Path("reports/research") / datetime.now(UTC).strftime("demo-v1-%Y%m%dT%H%M%SZ")
    out.mkdir(exist_ok=False)
    shutil.copyfile(__file__, out / "protocol.py")
    train, cal, tune, review = data()
    print(out, [len(x) for x in (train, cal, tune, review)], flush=True)
    inputs = FLIGHT_NUM + WEATHER_NUM + FLIGHT_CAT
    folds = temporal_folds(train)
    records = []
    for params in product((15,31,63),(.035,.075),(False,True)):
        scores = []
        for fit, val in folds:
            a,b = train.iloc[fit], train.iloc[val]
            pipe = build(*params).fit(a[inputs], a.is_delayed)
            scores.append(average_precision_score(b.is_delayed, pipe.predict_proba(b[inputs])[:,1]))
        records.append(dict(params=params, first=scores[0], second=scores[1], mean=np.mean(scores)))
        print(records[-1], flush=True)
    pd.DataFrame(records).to_csv(out/"search.csv", index=False)
    best = max(records,key=lambda r:r["mean"])["params"]
    pipe = build(*best).fit(train[inputs], train.is_delayed)
    names = pipe[:-1].get_feature_names_out()
    gains = pipe[-1].booster_.feature_importance(importance_type="gain")
    pd.DataFrame(dict(feature=names,gain=gains)).sort_values("gain",ascending=False).to_csv(out/"gain.csv",index=False)
    ref = pd.read_csv(BASE/"flight_plus_weather_lightgbm_validation_predictions.csv").set_index("flight_id")
    results = []
    for name in ["frozen_smote","weighted"]:
        def score(frame):
            if name == "weighted":
                return pipe.predict_proba(frame[inputs])[:,1]
            matched = ref.loc[frame.flight_id]
            if not np.array_equal(matched.is_delayed,frame.is_delayed):
                raise ValueError("Misaligned reference")
            return matched.delay_probability.to_numpy()
        calibrator = LogisticRegression().fit(logit(score(cal)),cal.is_delayed)
        for calibrated in (False, True):
            def predict(frame):
                p = score(frame)
                return calibrator.predict_proba(logit(p))[:,1] if calibrated else p
            threshold = _threshold(tune.is_delayed, predict(tune))
            p = predict(review)
            results.append(dict(candidate=name, sigmoid=calibrated, threshold=threshold, rows=len(p),
                                **_metrics(review.is_delayed,p,threshold)))
            if name == "weighted" and calibrated:
                joblib.dump(dict(pipeline=pipe,calibrator=calibrator,threshold=threshold,params=best),out/"research_only.joblib")
    pd.DataFrame(results).to_csv(out/"exploratory_validation.csv",index=False)
    print("Exploratory validation only. Frozen reference previously selected on this period.")


if __name__ == "__main__":
    main()
