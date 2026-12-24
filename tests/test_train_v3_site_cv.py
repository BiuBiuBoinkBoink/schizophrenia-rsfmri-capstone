"""Development-only model-selection guards for the V3 study."""

from __future__ import annotations

import csv
import hashlib
import json

import numpy as np
import pytest

from scripts.train_v3_site_cv import (
    choose_candidate,
    holdout_site_indices,
    load_development,
    regional_zalff_columns,
    smoking_diagnostic,
    tuned_svm,
)


def test_regional_zalff_columns_exclude_metadata():
    columns = ['zalff_sha256', 'zalff_nonzero_brain_fraction',
               'zalff_2001', 'zalff_9170']
    assert regional_zalff_columns(columns) == ['zalff_2001', 'zalff_9170']


def test_loader_stops_before_fitting_when_fixed_qc_gate_fails(tmp_path):
    features = tmp_path / 'development.csv'
    features.write_text('subject_id,diagnosis,cohort,fc_1\n', encoding='ascii')
    qc = tmp_path / 'development.qc.json'
    qc.write_text(json.dumps({'minimum_20_per_site_class_pass': False}), encoding='ascii')
    with pytest.raises(ValueError, match='minimum 20'):
        load_development(features, qc)


def test_site_holdout_never_fits_a_subject_from_the_held_out_site():
    sites = np.array(['cobre', 'cobre', 'ds001461', 'ds001461'])
    fit, test = holdout_site_indices(sites, 'ds001461')
    assert fit.tolist() == [0, 1]
    assert test.tolist() == [2, 3]
    assert not set(fit) & set(test)


def test_tuned_svm_keeps_feature_selection_inside_inner_cv():
    model = tuned_svm(feature_count=4, inner_folds=3, seed=42)
    assert model.estimator.steps[0][0] == 'variance'
    assert model.estimator.steps[1][0] == 'scale'
    assert model.estimator.steps[2][0] == 'select'
    assert model.estimator.steps[3][0] == 'svm'
    assert model.refit is True
    assert model.cv.n_splits == 3


def test_candidate_selection_applies_site_mean_tolerance_and_simplicity():
    scores = {
        'fc': {'mean_balanced_accuracy': 0.64, 'mean_roc_auc': 0.70},
        'fc_zalff': {'mean_balanced_accuracy': 0.655, 'mean_roc_auc': 0.70},
    }
    assert choose_candidate(scores) == 'fc'
    scores['fc_zalff']['mean_roc_auc'] = 0.73
    assert choose_candidate(scores) == 'fc_zalff'
    scores['fc_zalff']['mean_balanced_accuracy'] = 0.67
    scores['fc_zalff']['mean_roc_auc'] = 0.60
    assert choose_candidate(scores) == 'fc_zalff'


def test_loader_rejects_duplicate_participant_and_wrong_feature_count(tmp_path):
    features = tmp_path / 'development.csv'
    with features.open('w', newline='', encoding='ascii') as stream:
        writer = csv.DictWriter(stream, fieldnames=['subject_id', 'stage_id', 'cohort', 'diagnosis', 'fc_1'])
        writer.writeheader()
        writer.writerow({'subject_id': '1', 'stage_id': 'cobre_1', 'cohort': 'cobre', 'diagnosis': 'schizophrenia', 'fc_1': '0.1'})
        writer.writerow({'subject_id': '1', 'stage_id': 'cobre_1', 'cohort': 'cobre', 'diagnosis': 'healthy_control', 'fc_1': '0.2'})
    qc = tmp_path / 'development.qc.json'
    qc.write_text(json.dumps({
        'minimum_20_per_site_class_pass': True,
        'combined_sha256': hashlib.sha256(features.read_bytes()).hexdigest(),
        'retained': 2,
    }), encoding='ascii')
    with pytest.raises(ValueError, match='6670'):
        load_development(features, qc)


def test_smoking_diagnostic_reports_confounded_strata_without_crashing():
    statuses = ['nonsmoking'] * 6 + ['smoking'] * 6
    data = {
        'rows': [{'smoking_status': status} for status in statuses],
        'y': np.asarray([0] * 6 + [1] * 6),
    }
    heldout = {'ds001461': {
        'indices': np.arange(12),
        'scores': np.asarray([-1.0] * 6 + [1.0] * 6),
    }}
    report = smoking_diagnostic(data, heldout)
    assert report['within_smoking_strata']['smoking']['status'] == 'not_estimable'
    assert report['within_smoking_strata']['nonsmoking']['status'] == 'not_estimable'
    assert report['smoking_only_5fold_cv']['balanced_accuracy'] == 1.0
