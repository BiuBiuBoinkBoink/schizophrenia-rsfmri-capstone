import numpy as np
import csv
import hashlib
import json

import joblib
import pytest
from sklearn.svm import LinearSVC

import scripts.evaluate_v4_external as evaluator
from scripts.evaluate_v4_external import binary_label, fast_binary_metrics, paired_bootstrap
from scripts.train_v3_site_cv import metrics


def test_binary_label_mapping_is_fixed():
    assert binary_label('Schz') == 1
    assert binary_label('healthy controls') == 0
    assert binary_label('ADHD') is None


def test_paired_bootstrap_uses_same_subject_resamples():
    y = np.array([0, 0, 1, 1])
    pooled = np.array([-2.0, -1.0, 1.0, 2.0])
    cobre = np.array([1.0, 2.0, -2.0, -1.0])
    result = paired_bootstrap(y, pooled, cobre, repeats=50, seed=42)
    assert result['pooled']['balanced_accuracy'] == [1.0, 1.0]
    assert result['balanced_accuracy_difference'] == [1.0, 1.0]


def test_fast_bootstrap_metrics_match_report_metrics_with_ties():
    y = np.array([0, 0, 1, 1])
    score = np.array([-0.2, 0.1, 0.1, 0.4])
    expected = metrics(y, score)
    actual = fast_binary_metrics(y, score)
    for key in actual:
        assert np.isclose(actual[key], expected[key])


def test_locked_external_evaluation_runs_once_with_fixed_models(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluator, 'FC_COUNT', 1)
    monkeypatch.setattr(evaluator, 'ZALFF_COUNT', 1)
    hash_file = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    ids = [f'sub-{number:03d}' for number in range(260)]
    plan_path = tmp_path / 'plan.json'
    plan_path.write_text(json.dumps({'subjects': [{'subject_id': x} for x in ids]}),
                         encoding='ascii')
    dev = tmp_path / 'development.csv'
    dev.write_text('fc_1_2,zalff_1\n', encoding='ascii')
    feature = tmp_path / 'external.csv'
    fields = ['subject_id', 'role', 'scanner', 'fc_1_2', 'zalff_1']
    with feature.open('w', newline='', encoding='ascii') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, subject in enumerate(ids[:90]):
            value = 1.0 if index < 30 else -1.0
            writer.writerow({'subject_id': subject, 'role': 'external_test',
                             'scanner': f'S{index % 2}',
                             'fc_1_2': value, 'zalff_1': value})
    qc = tmp_path / 'external.qc.json'
    qc.write_text(json.dumps({'role': 'external_test', 'planned': 260,
                              'retained': 90,
                              'plan_sha256': hash_file(plan_path),
                              'combined_sha256': hash_file(feature)}), encoding='ascii')
    labels = tmp_path / 'participants.tsv'
    with labels.open('w', newline='', encoding='ascii') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(('participant_id', 'diagnosis'))
        for index, subject in enumerate(ids):
            writer.writerow((subject, 'schizophrenia' if index < 30 else
                             'control' if index < 90 else 'ADHD'))
    model = LinearSVC().fit(np.array([[-1.0, -1.0], [1.0, 1.0]]), [0, 1])
    models = {}
    for name in ('pooled', 'cobre_only'):
        path = tmp_path / f'{name}.joblib'
        joblib.dump(model, path)
        models[name] = {'path': str(path), 'sha256': hash_file(path)}
    freeze_path = tmp_path / 'freeze.json'
    freeze_path.write_text(json.dumps({
        'status': 'frozen', 'selected_candidate': 'fc_zalff',
        'score_threshold': 0.0, 'external_image_ids': 260,
        'external_plan_path': str(plan_path),
        'external_plan_sha256': hash_file(plan_path),
        'development_features_path': str(dev), 'models': models,
        'evaluation_code_sha256': hash_file(evaluator.Path(evaluator.__file__)),
        'artifacts': [{'path': str(path), 'sha256': hash_file(path)}
                      for path in (plan_path, dev, *[evaluator.Path(x['path'])
                                                   for x in models.values()])],
    }), encoding='ascii')
    output = tmp_path / 'test_metrics.json'
    result = evaluator.evaluate(freeze_path, feature, qc, labels, output)
    assert result['fixed_qc_gate_pass'] is True
    assert result['binary_retained'] == 90
    assert result['model_results']['pooled']['balanced_accuracy'] == 1.0
    assert result['observed_90pct_target_met'] is True
    assert output.exists() and (tmp_path / 'test_predictions.csv').exists()
    with pytest.raises(FileExistsError):
        evaluator.evaluate(freeze_path, feature, qc, labels, output)
