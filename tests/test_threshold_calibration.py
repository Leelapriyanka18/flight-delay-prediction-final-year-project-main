"""Independent metric checks and validation-only analysis sequencing."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import calibration_curve
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score,
                             brier_score_loss)

from src.evaluation.threshold_calibration import (
    metrics, threshold_table, choose_f1, operating_thresholds, reliability,
    calibration_partition, fit_calibrators, run,
)
from src.prediction.model_sources import CORRECTED_EXPERIMENT


@pytest.mark.parametrize('threshold', [0, .2, .23, .5, 1])
def test_metrics_agree_with_independent_sklearn_functions(threshold):
    y = np.array([0, 0, 1, 0, 1, 1, 0])
    p = np.array([0, .23, .23, .9, .8, 1, .1])
    result = metrics(y, p, threshold)
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    assert [result[k] for k in ['true_negatives', 'false_positives', 'false_negatives', 'true_positives']] == [tn, fp, fn, tp]
    assert result['precision'] == pytest.approx(precision_score(y, pred, zero_division=0))
    assert result['recall'] == pytest.approx(recall_score(y, pred, zero_division=0))
    assert result['f1'] == pytest.approx(f1_score(y, pred, zero_division=0))
    assert result['specificity'] == pytest.approx(tn / (tn + fp))
    assert result['false_positive_rate'] == pytest.approx(fp / (tn + fp))


def test_threshold_equality_and_tie_policy():
    assert metrics([1], [.23], .23)['true_positives'] == 1
    assert metrics([0, 0], [.1, .2], 1)['precision'] == 0
    tied = pd.DataFrame({'threshold': [.3, .4, .6, .7], 'f1': [1., 1., 1., 1.]})
    assert choose_f1(tied) == .6


@pytest.mark.parametrize('y,p,t', [([], [], .5), ([2], [.5], .5), ([1], [np.nan], .5),
    ([1], [1.1], .5), ([1], [.1], -1), ([0, 1], [.2], .5)])
def test_invalid_metric_inputs(y, p, t):
    with pytest.raises(ValueError):
        metrics(y, p, t)


def test_reliability_matches_sklearn_and_includes_endpoints():
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1])
    p = np.array([0, .23, .23, 1, .87, .01, .1, .2, .9])
    summary, table = reliability(y, p)
    assert summary['brier_score'] == pytest.approx(brier_score_loss(y, p))
    actual, mean = calibration_curve(y, p, n_bins=10, strategy='uniform')
    filled = table[table['count'] > 0]
    np.testing.assert_allclose(filled.mean_probability, mean)
    np.testing.assert_allclose(filled.observed_delay_rate, actual)
    assert table['count'].sum() == len(y)
    assert table.iloc[-1]['count'] == 1


@pytest.mark.parametrize('system,threshold', [('flight_only', .20), ('flight_plus_weather', .23)])
def test_saved_validation_optimum_is_reproduced(system, threshold):
    saved = pd.read_csv(CORRECTED_EXPERIMENT / f'{system}_lightgbm_validation_predictions.csv')
    _, grid, chosen = operating_thresholds(saved, threshold)
    assert chosen['saved_validation_f1'] == pytest.approx(threshold)
    selected = grid[np.isclose(grid.threshold, chosen['validation_f1_with_fpr_at_most_0_10'])].iloc[0]
    assert selected.false_positive_rate <= .10
    with pytest.raises(ValueError, match='does not reproduce'):
        operating_thresholds(saved, .99)


def test_real_calibration_partition_is_disjoint_and_purged():
    saved = pd.read_csv(CORRECTED_EXPERIMENT / 'flight_plus_weather_lightgbm_validation_predictions.csv')
    membership = pd.read_csv(CORRECTED_EXPERIMENT / 'partition_membership.csv')
    fit, check = calibration_partition(saved, membership)
    assert not set(fit.flight_id) & set(check.flight_id)
    assert len(fit.flight_date.unique()) == len(check.flight_date.unique()) == 5
    assert pd.to_datetime(fit.assumed_label_available_utc).max() < pd.to_datetime(check.prediction_timestamp_utc).min()
    assert fit.role.eq('validation').all() and check.role.eq('validation').all()
    calibrators = fit_calibrators(fit)
    for transform in calibrators.values():
        p = transform(check.delay_probability)
        assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))


def test_analysis_persists_choices_before_test_access_and_preserves_sources(tmp_path, monkeypatch):
    import src.evaluation.threshold_calibration as module
    out = tmp_path / 'research'
    original_read = pd.read_csv
    original_fit = module.fit_calibrators
    fit_ids, test_ids = set(), set()
    snapshots = {p: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
                 for p in CORRECTED_EXPERIMENT.iterdir() if p.is_file()}
    def read(path, *args, **kwargs):
        if str(path).endswith('_test_predictions.csv'):
            plan = json.loads((out / 'frozen_analysis_plan.json').read_text())
            assert plan['test_used_for_optimization'] is False
            assert len(plan['systems']) == 2
            frame = original_read(path, *args, **kwargs)
            test_ids.update(frame.flight_id)
            return frame
        return original_read(path, *args, **kwargs)
    def fit(frame):
        fit_ids.update(frame.flight_id)
        assert not test_ids
        return original_fit(frame)
    monkeypatch.setattr(module.pd, 'read_csv', read)
    monkeypatch.setattr(module, 'fit_calibrators', fit)
    config = run(out_dir=out)
    assert fit_ids and test_ids and not fit_ids & test_ids
    assert config['input_artifacts_unchanged'] is True
    assert config['production_changed'] is False
    points = original_read(out / 'operating_points.csv')
    weather = points[(points.system == 'flight_plus_weather') & (points.split == 'test') & (points.policy == 'saved_validation_f1')].iloc[0]
    assert [weather[k] for k in ['true_negatives', 'false_positives', 'false_negatives', 'true_positives']] == [26880, 13313, 4446, 6829]
    assert len(list(out.glob('*.png'))) == 4
    assert (out / 'REPORT.md').exists()
    for path, expected in snapshots.items():
        assert (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns) == expected
    with pytest.raises(FileExistsError):
        run(out_dir=out)
    with pytest.raises(ValueError, match='outside'):
        run(out_dir=CORRECTED_EXPERIMENT / 'research')
