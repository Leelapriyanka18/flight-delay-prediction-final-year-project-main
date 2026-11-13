"""Read-only corrected experiment presentation and failure regression coverage."""
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import precision_recall_curve, roc_curve

from src.evaluation.comparison import load_comparison, comparison_figures, ResultsError, METRICS
from src.prediction.model_sources import CORRECTED_EXPERIMENT


@pytest.fixture(scope='module')
def results():
    return load_comparison()


def test_selected_metrics_match_saved_evidence(results):
    saved = pd.read_csv(CORRECTED_EXPERIMENT / 'model_comparison.csv')
    assert results['manifest']['experiment_id'] == 'full-training-frozen-v2-20261106T130244181300Z'
    for _, row in results['metrics'].iterrows():
        expected = saved[(saved.system == row.system) & saved.selected.eq(True)].iloc[0]
        assert row.model == expected.model == 'LightGBM'
        assert row.split == 'test'
        for metric in METRICS + ['threshold', 'validation_f1', 'validation_brier_score']:
            assert row[metric] == pytest.approx(expected[metric], abs=1e-12)


@pytest.mark.parametrize('system', ['flight_only', 'flight_plus_weather'])
def test_confusions_and_curves_use_selected_test_records(results, system):
    saved = pd.read_csv(CORRECTED_EXPERIMENT / f'{system}_lightgbm_test_predictions.csv')
    data = results['plots'][system]
    assert data['confusion_matrix'].sum() == len(saved) == results['manifest']['test']['rows']
    row = results['metrics'].set_index('system').loc[system]
    assert data['confusion_matrix'].ravel().tolist() == [row.true_negatives, row.false_positives, row.false_negatives, row.true_positives]
    fpr, tpr, _ = roc_curve(saved.is_delayed, saved.delay_probability)
    precision, recall, _ = precision_recall_curve(saved.is_delayed, saved.delay_probability)
    np.testing.assert_array_equal(data['roc'][0], fpr)
    np.testing.assert_array_equal(data['roc'][1], tpr)
    np.testing.assert_array_equal(data['pr'][0], recall)
    np.testing.assert_array_equal(data['pr'][1], precision)


def test_figures_use_verified_arrays_and_thresholds(results):
    matrix, roc, pr = comparison_figures(results)
    assert len(matrix.axes) == 2
    for i, (system, values) in enumerate(results['plots'].items()):
        threshold = results['metrics'].set_index('system').loc[system, 'threshold']
        assert f'{threshold:.2f}' in matrix.axes[i].get_title()
        np.testing.assert_array_equal(roc.axes[0].lines[i].get_ydata(), values['roc'][1])
        np.testing.assert_array_equal(pr.axes[0].lines[i].get_ydata(), values['pr'][1])


@pytest.fixture
def copied(tmp_path):
    names = ['SHA256SUMS.txt', 'experiment_manifest.json', 'frozen_selection.json', 'model_comparison.csv']
    for system in ['flight_only', 'flight_plus_weather']:
        names += [f'{system}_lightgbm.joblib', f'{system}_lightgbm_test_predictions.csv']
    for name in names:
        shutil.copyfile(CORRECTED_EXPERIMENT / name, tmp_path / name)
    return tmp_path


def rehash(directory, name):
    path = directory / 'SHA256SUMS.txt'
    lines = path.read_text().splitlines()
    digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
    path.write_text('\n'.join(f'{digest}  {name}' if line.endswith('  ' + name) else line for line in lines) + '\n')


@pytest.mark.parametrize('name', ['experiment_manifest.json', 'model_comparison.csv',
    'flight_only_lightgbm.joblib', 'flight_plus_weather_lightgbm_test_predictions.csv'])
def test_missing_evidence_never_uses_other_experiments(copied, name):
    (copied / name).unlink()
    with pytest.raises(ResultsError, match='unavailable or invalid'):
        load_comparison(copied)


def test_corrupt_prediction_hash_rejected(copied):
    with (copied / 'flight_only_lightgbm_test_predictions.csv').open('a') as stream:
        stream.write('corrupt')
    with pytest.raises(ResultsError, match='integrity mismatch'):
        load_comparison(copied)


def test_wrong_split_rejected_even_with_updated_file_hash(copied):
    name = 'flight_only_lightgbm_test_predictions.csv'
    shutil.copyfile(CORRECTED_EXPERIMENT / 'flight_only_lightgbm_validation_predictions.csv', copied / name)
    rehash(copied, name)
    with pytest.raises(ResultsError, match='cohort'):
        load_comparison(copied)


def test_inconsistent_metric_rejected_even_with_updated_file_hash(copied):
    name = 'model_comparison.csv'
    frame = pd.read_csv(copied / name)
    frame.loc[(frame.model == 'LightGBM') & (frame.system == 'flight_only'), 'f1'] = .99
    frame.to_csv(copied / name, index=False)
    rehash(copied, name)
    with pytest.raises(ResultsError, match='metric mismatch'):
        load_comparison(copied)


def test_comparison_loading_and_plotting_do_not_write_evidence(results):
    def inventory():
        return {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
                for p in CORRECTED_EXPERIMENT.iterdir() if p.is_file()}
    before = inventory()
    comparison_figures(load_comparison())
    assert inventory() == before


def results_page():
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app/app.py', default_timeout=45).run()
    page = next(option for option in app.radio[0].options if 'Existing vs Proposed Results' in option)
    return app.radio[0].set_value(page).run()


def test_ui_displays_corrected_test_and_validation_separately(results):
    app = results_page()
    assert not app.exception and not app.error
    captions = '\n'.join(str(x.value) for x in app.caption)
    assert results['manifest']['experiment_id'] in captions
    assert '51,468' in captions
    tables = [x.value for x in app.dataframe]
    main = next(frame for frame in tables if 'split' in frame.columns)
    pd.testing.assert_frame_equal(main.reset_index(drop=True),
        results['metrics'][['model', 'system', 'split'] + METRICS + ['threshold']].reset_index(drop=True))
    assert len(app.get('image')) == 3
    assert any('validation_f1' in frame.columns for frame in tables)
    assert not any('XGBoost' in str(frame.to_dict()) for frame in tables)


def test_ui_missing_results_fails_clearly_without_fallback(monkeypatch):
    import src.evaluation.comparison as module
    def missing():
        raise ResultsError('missing saved predictions')
    monkeypatch.setattr(module, 'load_comparison', missing)
    app = results_page()
    assert not app.exception
    assert any('missing saved predictions' in str(x.value) for x in app.error)
    assert not app.dataframe
    assert not app.get('image')
