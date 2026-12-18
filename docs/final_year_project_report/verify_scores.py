"""Run from any directory in the preserved checkout. No models are deserialized."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix)

root = Path(__file__).resolve().parents[2]
march = root / 'reports/results/experiments/full-training-frozen-v2-20261106-run02'
q2 = root / 'reports/results/external-q2-2024-frozen-v2-final'
source = root / 'data/real/processed/flights_with_weather.csv'
manifest = json.loads((march / 'experiment_manifest.json').read_text())
if hashlib.sha256(source.read_bytes()).hexdigest() != manifest['dataset_sha256']:
    raise ValueError('Q1 data differs from experiment input')

for directory, metrics, suffix in [(march, 'model_comparison.csv', 'test'),
                                    (q2, 'external_metrics.csv', 'external')]:
    reference = None
    for row in pd.read_csv(directory / metrics).itertuples():
        if row.model == 'Majority-Class Baseline':
            continue
        stem = row.system
        if directory == march:
            stem += '_' + row.model.lower().replace(' ', '_')
        frame = pd.read_csv(directory / f'{stem}_{suffix}_predictions.csv',
                            float_precision='round_trip')
        labels = frame.set_index('flight_id').is_delayed.sort_index()
        if reference is None:
            reference = labels
        pd.testing.assert_series_equal(reference, labels)
        y, h, s = frame.is_delayed, frame.prediction, frame.delay_probability
        vals = [accuracy_score(y,h), precision_score(y,h), recall_score(y,h),
                f1_score(y,h), roc_auc_score(y,s), average_precision_score(y,s),
                brier_score_loss(y,s)]
        np.testing.assert_allclose(vals, [row.accuracy,row.precision,row.recall,
                                         row.f1,row.roc_auc,row.pr_auc,row.brier_score])
        print(suffix, stem, len(y), 'F1', round(vals[3], 6),
              'TN FP FN TP', *confusion_matrix(y,h).ravel())

