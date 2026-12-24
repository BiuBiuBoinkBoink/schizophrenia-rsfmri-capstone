"""Select features using a supplied development-only feature table.

The site-held-out comparison is a stress test with two development sites.
This script does not read UCLA data or any external evaluation labels.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


FC_COUNT = 6670
ZALFF_COUNT = 116
SITES = ('cobre', 'ds001461')
LABELS = {'healthy_control': 0, 'schizophrenia': 1}
MOTION_COLUMNS = (
    'mean_fd_power_mm', 'fd_over_0_5_fraction',
    'max_translation_mm', 'max_rotation_degrees',
)


def regional_zalff_columns(columns: list[str]) -> list[str]:
    return [name for name in columns
            if name.startswith('zalff_') and name[len('zalff_'):].isdigit()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_development(features_path: Path, qc_path: Path) -> dict:
    qc = json.loads(qc_path.read_text(encoding='ascii'))
    if not qc.get('minimum_20_per_site_class_pass', False):
        raise ValueError('Fixed QC minimum 20 per site and class did not pass')
    if qc.get('combined_sha256') != sha256(features_path):
        raise ValueError('Development feature hash differs from QC record')
    with features_path.open(newline='', encoding='ascii') as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    fc_names = [name for name in columns if name.startswith('fc_')]
    zalff_names = regional_zalff_columns(columns)
    if len(fc_names) != FC_COUNT or len(zalff_names) != ZALFF_COUNT:
        raise ValueError('Expected 6670 FC edges and 116 zALFF regions')
    ids = [row['stage_id'] for row in rows]
    if len(ids) != len(set(ids)) or len(rows) != qc.get('retained'):
        raise ValueError('Duplicate or missing development participant')
    if any(row['cohort'] not in SITES or row['diagnosis'] not in LABELS
           for row in rows):
        raise ValueError('Development cohort or diagnosis is invalid')
    counts = collections.Counter((row['cohort'], row['diagnosis']) for row in rows)
    if any(counts[(site, label)] < 20 for site in SITES for label in LABELS):
        raise ValueError('Actual rows fail minimum 20 per site and class')
    if qc.get('counts') != {
        site: {label: counts[(site, label)] for label in LABELS} for site in SITES
    }:
        raise ValueError('Development class counts differ from QC record')
    fc = np.asarray([[float(row[name]) for name in fc_names] for row in rows])
    zalff = np.asarray([[float(row[name]) for name in zalff_names] for row in rows])
    motion = np.asarray([[float(row[name]) for name in MOTION_COLUMNS]
                         for row in rows])
    if not all(np.isfinite(matrix).all() for matrix in (fc, zalff, motion)):
        raise ValueError('Nonfinite development feature or motion value')
    return {
        'rows': rows, 'fc': fc, 'fc_zalff': np.hstack((fc, zalff)),
        'motion': motion,
        'y': np.asarray([LABELS[row['diagnosis']] for row in rows], dtype=int),
        'sites': np.asarray([row['cohort'] for row in rows]),
        'ids': ids, 'feature_names': {'fc': fc_names, 'fc_zalff': fc_names + zalff_names},
        'feature_sha256': sha256(features_path), 'qc_sha256': sha256(qc_path),
    }


def holdout_site_indices(sites: np.ndarray, site: str) -> tuple[np.ndarray, np.ndarray]:
    if site not in SITES:
        raise ValueError('Unknown held-out development site')
    fit = np.flatnonzero(sites != site)
    test = np.flatnonzero(sites == site)
    if not len(fit) or not len(test):
        raise ValueError('Both sites need development participants')
    return fit, test


def tuned_svm(feature_count: int, inner_folds: int, seed: int) -> GridSearchCV:
    if feature_count < 2:
        raise ValueError('Need at least two features')
    choices = [k for k in (10, 25, 50, 100, 250) if k <= feature_count]
    choices.append('all')
    estimator = Pipeline([
        ('variance', VarianceThreshold()),
        ('scale', StandardScaler()),
        ('select', SelectKBest(score_func=f_classif)),
        ('svm', LinearSVC(class_weight='balanced', dual=False,
                          max_iter=20000, random_state=42)),
    ])
    return GridSearchCV(
        estimator,
        {'select__k': choices, 'svm__C': [0.01, 0.1, 1.0, 10.0]},
        scoring='balanced_accuracy',
        cv=StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed),
        n_jobs=1, refit=True, error_score='raise',
    )


def metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    predicted = (scores >= 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        'n': int(len(y)), 'cases': int(np.sum(y)),
        'controls': int(len(y) - np.sum(y)),
        'accuracy': float(accuracy_score(y, predicted)),
        'balanced_accuracy': float(balanced_accuracy_score(y, predicted)),
        'f1': float(f1_score(y, predicted, zero_division=0)),
        'roc_auc': float(roc_auc_score(y, scores)),
        'sensitivity': float(tp / (tp + fn)),
        'specificity': float(tn / (tn + fp)),
        'true_positive': int(tp), 'true_negative': int(tn),
        'false_positive': int(fp), 'false_negative': int(fn),
    }


def site_holdout(data: dict, candidate: str) -> tuple[dict, dict]:
    x, y, sites = data[candidate], data['y'], data['sites']
    folds = {}
    predictions = {}
    for index, site in enumerate(SITES):
        fit, test = holdout_site_indices(sites, site)
        model = tuned_svm(x.shape[1], inner_folds=3, seed=4200 + index)
        model.fit(x[fit], y[fit])
        scores = model.decision_function(x[test])
        folds[site] = {
            'training_site': str(sites[fit][0]),
            'training_n': int(len(fit)),
            'held_out_n': int(len(test)),
            'selected_parameters': model.best_params_,
            'metrics': metrics(y[test], scores),
        }
        predictions[site] = {'indices': test, 'scores': scores}
    summary = {
        'folds': folds,
        'mean_balanced_accuracy': float(np.mean([
            folds[s]['metrics']['balanced_accuracy'] for s in SITES])),
        'mean_roc_auc': float(np.mean([
            folds[s]['metrics']['roc_auc'] for s in SITES])),
    }
    return summary, predictions


def choose_candidate(results: dict) -> str:
    best_balanced = max(results[name]['mean_balanced_accuracy'] for name in ('fc', 'fc_zalff'))
    tied = [name for name in ('fc', 'fc_zalff')
            if best_balanced - results[name]['mean_balanced_accuracy'] <= 0.02 + 1e-12]
    if len(tied) == 1:
        return tied[0]
    best_auc = max(results[name]['mean_roc_auc'] for name in tied)
    tied = [name for name in tied
            if abs(results[name]['mean_roc_auc'] - best_auc) <= 1e-12]
    return 'fc' if 'fc' in tied else 'fc_zalff'


def nested_participant_cv(data: dict, candidate: str) -> dict:
    x, y, sites = data[candidate], data['y'], data['sites']
    strata = np.asarray([f'{site}_{target}' for site, target in zip(sites, y)])
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_scores = np.full(len(y), np.nan)
    folds = []
    for number, (fit, test) in enumerate(outer.split(x, strata), start=1):
        model = tuned_svm(x.shape[1], inner_folds=3, seed=4200 + number)
        model.fit(x[fit], y[fit])
        scores = model.decision_function(x[test])
        all_scores[test] = scores
        folds.append({'fold': number, 'metrics': metrics(y[test], scores),
                      'selected_parameters': model.best_params_})
    if not np.isfinite(all_scores).all():
        raise AssertionError('Missing participant-level outer score')
    return {'design': '5-fold site-and-class stratified outer CV, inner 3-fold tuning',
            'metrics': metrics(y, all_scores), 'folds': folds}


def motion_baseline(data: dict) -> dict:
    x, y, sites = data['motion'], data['y'], data['sites']
    folds = {}
    for site in SITES:
        fit, test = holdout_site_indices(sites, site)
        model = Pipeline([
            ('scale', StandardScaler()),
            ('logistic', LogisticRegression(class_weight='balanced', max_iter=1000)),
        ])
        model.fit(x[fit], y[fit])
        folds[site] = metrics(y[test], model.decision_function(x[test]))
    return {'features': list(MOTION_COLUMNS), 'folds': folds}


def smoking_diagnostic(data: dict, heldout: dict) -> dict:
    indices = heldout['ds001461']['indices']
    statuses = [data['rows'][int(i)]['smoking_status'] for i in indices]
    if any(status not in ('smoking', 'nonsmoking') for status in statuses):
        raise ValueError('Missing ds001461 smoking status')
    y = data['y'][indices]
    score = heldout['ds001461']['scores']
    within = {}
    for status in ('smoking', 'nonsmoking'):
        take = np.asarray([i for i, value in enumerate(statuses) if value == status])
        if len(np.unique(y[take])) != 2:
            within[status] = {
                'status': 'not_estimable', 'n': int(len(take)),
                'cases': int(np.sum(y[take])),
                'controls': int(len(take) - np.sum(y[take])),
            }
        else:
            within[status] = metrics(y[take], score[take])
    smoking = np.asarray([1 if status == 'smoking' else 0 for status in statuses])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    baseline_scores = np.full(len(y), np.nan)
    for fit, test in cv.split(smoking.reshape(-1, 1), y):
        model = LogisticRegression(class_weight='balanced', max_iter=1000)
        model.fit(smoking[fit].reshape(-1, 1), y[fit])
        baseline_scores[test] = model.decision_function(smoking[test].reshape(-1, 1))
    return {'within_smoking_strata': within,
            'smoking_only_5fold_cv': metrics(y, baseline_scores),
            'counts': {status: int(statuses.count(status))
                       for status in ('smoking', 'nonsmoking')}}


def train_and_compare(features_path: Path, qc_path: Path, output: Path,
                      model_dir: Path) -> dict:
    data = load_development(features_path, qc_path)
    comparisons = {}
    heldout = {}
    for candidate in ('fc', 'fc_zalff'):
        comparisons[candidate], heldout[candidate] = site_holdout(data, candidate)
        comparisons[candidate]['nested_participant_cv'] = nested_participant_cv(data, candidate)
    selected = choose_candidate(comparisons)
    folds = comparisons[selected]['folds']
    gate = (comparisons[selected]['mean_balanced_accuracy'] >= 0.60
            and all(folds[site]['metrics']['balanced_accuracy'] >= 0.55
                    for site in SITES))
    report = {
        'data_scope': 'development_only',
        'feature_sha256': data['feature_sha256'],
        'qc_sha256': data['qc_sha256'],
        'selected_candidate': selected,
        'selection_rule': 'mean site-held-out balanced accuracy; 0.02 tie by AUC, then FC',
        'site_holdout_gate_pass': bool(gate),
        'candidates': comparisons,
        'motion_only': motion_baseline(data),
        'smoking_diagnostic': smoking_diagnostic(data, heldout[selected]),
        'model_artifacts': {},
    }
    if gate:
        model_dir.mkdir(parents=True, exist_ok=True)
        x, y, sites = data[selected], data['y'], data['sites']
        for name, fit in (
            ('cobre_only', np.flatnonzero(sites == 'cobre')),
            ('pooled', np.arange(len(sites))),
        ):
            model = tuned_svm(x.shape[1], inner_folds=5, seed=42)
            model.fit(x[fit], y[fit])
            path = model_dir / f'v3_{selected}_{name}.joblib'
            joblib.dump(model.best_estimator_, path)
            report['model_artifacts'][name] = {
                'path': str(path), 'sha256': sha256(path),
                'training_n': int(len(fit)),
                'selected_parameters': model.best_params_,
                'score_threshold': 0.0,
            }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n',
                      encoding='ascii')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path,
                        default=Path('artifacts/v3_features/development.csv'))
    parser.add_argument('--qc', type=Path,
                        default=Path('artifacts/v3_features/development.qc.json'))
    parser.add_argument('--output', type=Path,
                        default=Path('artifacts/v3_models/site_cv_report.json'))
    parser.add_argument('--model-dir', type=Path,
                        default=Path('artifacts/v3_models'))
    args = parser.parse_args()
    report = train_and_compare(args.features, args.qc, args.output, args.model_dir)
    print(json.dumps({key: report[key] for key in
                      ('selected_candidate', 'site_holdout_gate_pass', 'model_artifacts')},
                     sort_keys=True))


if __name__ == '__main__':
    main()
