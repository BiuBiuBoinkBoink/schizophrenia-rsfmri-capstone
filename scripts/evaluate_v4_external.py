"""Run the one-time frozen V4 evaluation after label-blind UCLA QC."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import rankdata

if __package__:
    from scripts.train_v3_site_cv import (
        FC_COUNT, ZALFF_COUNT, metrics, regional_zalff_columns,
    )
else:
    from train_v3_site_cv import (
        FC_COUNT, ZALFF_COUNT, metrics, regional_zalff_columns,
    )


LABELS = {
    'schizophrenia': 1, 'schz': 1,
    'healthy_control': 0, 'healthy controls': 0, 'control': 0,
}
LABEL_FIELDS = frozenset(('diagnosis', 'target', 'label', 'class', 'is_case'))
INTERVAL_METRICS = (
    'accuracy', 'balanced_accuracy', 'sensitivity', 'specificity',
    'f1', 'roc_auc',
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def binary_label(value: str) -> int | None:
    return LABELS.get((value or '').strip().lower())


def fast_binary_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Compute bootstrap metrics without repeated sklearn validation overhead."""
    positive = y == 1
    negative = ~positive
    predicted = scores >= 0
    tp = int(np.count_nonzero(positive & predicted))
    tn = int(np.count_nonzero(negative & ~predicted))
    fp = int(np.count_nonzero(negative & predicted))
    fn = int(np.count_nonzero(positive & ~predicted))
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    ranks = rankdata(scores, method='average')
    auc = (float(np.sum(ranks[positive])) - (tp + fn) * (tp + fn + 1) / 2)
    auc /= (tp + fn) * (tn + fp)
    return {
        'accuracy': (tp + tn) / len(y),
        'balanced_accuracy': (sensitivity + specificity) / 2,
        'sensitivity': sensitivity, 'specificity': specificity,
        'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        'roc_auc': auc,
    }


def paired_bootstrap(y: np.ndarray, pooled: np.ndarray, cobre: np.ndarray,
                     *, repeats: int = 2000, seed: int = 42) -> dict:
    if repeats < 1 or len(y) != len(pooled) or len(y) != len(cobre):
        raise ValueError('Invalid paired bootstrap input')
    zero, one = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    if not len(zero) or not len(one) or len(zero) + len(one) != len(y):
        raise ValueError('Paired bootstrap requires two binary classes')
    rng = np.random.default_rng(seed)
    values = {'pooled': {key: [] for key in INTERVAL_METRICS},
              'cobre_only': {key: [] for key in INTERVAL_METRICS},
              'balanced_accuracy_difference': []}
    for _ in range(repeats):
        take = np.concatenate((rng.choice(zero, len(zero), replace=True),
                               rng.choice(one, len(one), replace=True)))
        current = {'pooled': fast_binary_metrics(y[take], pooled[take]),
                   'cobre_only': fast_binary_metrics(y[take], cobre[take])}
        for name in ('pooled', 'cobre_only'):
            for key in INTERVAL_METRICS:
                values[name][key].append(current[name][key])
        values['balanced_accuracy_difference'].append(
            current['pooled']['balanced_accuracy'] -
            current['cobre_only']['balanced_accuracy'])
    return {
        name: ({key: [float(np.quantile(items, 0.025)),
                       float(np.quantile(items, 0.975))]
                for key, items in metric_values.items()}
               if isinstance(metric_values, dict) else
               [float(np.quantile(metric_values, 0.025)),
                float(np.quantile(metric_values, 0.975))])
        for name, metric_values in values.items()
    }


def verified_freeze(path: Path) -> dict:
    freeze = json.loads(path.read_text(encoding='ascii'))
    if (freeze.get('status') != 'frozen' or
            freeze.get('selected_candidate') != 'fc_zalff' or
            freeze.get('score_threshold') != 0.0 or
            freeze.get('external_image_ids') != 260):
        raise ValueError('V4 external evaluation is not frozen as specified')
    for item in freeze['artifacts']:
        file = Path(item['path'])
        if sha256(file) != item['sha256']:
            raise ValueError(f'Frozen artifact changed: {file}')
    if freeze['evaluation_code_sha256'] != sha256(Path(__file__)):
        raise ValueError('Frozen evaluation code changed')
    return freeze


def load_external_features(features: Path, qc_path: Path,
                           freeze: dict) -> tuple[list[dict], list[str]]:
    qc = json.loads(qc_path.read_text(encoding='ascii'))
    if (qc.get('role') != 'external_test' or qc.get('planned') != 260 or
            qc.get('plan_sha256') != freeze['external_plan_sha256'] or
            qc.get('combined_sha256') != sha256(features)):
        raise ValueError('External feature/QC provenance differs from freeze')
    with features.open(newline='', encoding='ascii') as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    if len(rows) != qc['retained'] or len({row['subject_id'] for row in rows}) != len(rows):
        raise ValueError('External retained participant count differs')
    if LABEL_FIELDS.intersection(columns):
        raise ValueError('External feature table contains a label column')
    if any(row['role'] != 'external_test' for row in rows):
        raise ValueError('External feature table contains a label')
    dev_file = Path(freeze['development_features_path'])
    with dev_file.open(newline='', encoding='ascii') as stream:
        development_columns = next(csv.reader(stream))
    fc = [name for name in columns if name.startswith('fc_')]
    zalff = regional_zalff_columns(columns)
    if (len(fc) != FC_COUNT or len(zalff) != ZALFF_COUNT or
            fc != [name for name in development_columns if name.startswith('fc_')] or
            zalff != regional_zalff_columns(development_columns)):
        raise ValueError('External feature columns differ from frozen development')
    return rows, fc + zalff


def read_external_labels(path: Path, expected_ids: set[str]) -> dict[str, int | None]:
    labels = {}
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if not {'participant_id', 'diagnosis'}.issubset(reader.fieldnames or []):
            raise ValueError('External participants TSV lacks diagnosis fields')
        for row in reader:
            subject = row['participant_id']
            if subject not in expected_ids:
                continue
            if subject in labels:
                raise ValueError('External participant label is duplicated')
            labels[subject] = binary_label(row['diagnosis'])
    if set(labels) != expected_ids:
        raise ValueError('External participants TSV differs from fixed ID manifest')
    return labels


def evaluate(freeze_path: Path, features_path: Path, qc_path: Path,
             participants_path: Path, output: Path) -> dict:
    predictions_path = output.with_name('test_predictions.csv')
    if output.exists() or predictions_path.exists():
        raise FileExistsError('One-time external result already exists')
    freeze = verified_freeze(freeze_path)
    rows, names = load_external_features(features_path, qc_path, freeze)
    plan = json.loads(Path(freeze['external_plan_path']).read_text(encoding='ascii'))
    expected_ids = {row['subject_id'] for row in plan['subjects']}
    if len(expected_ids) != 260:
        raise ValueError('Frozen external plan does not have 260 unique IDs')
    if any(row['subject_id'] not in expected_ids for row in rows):
        raise ValueError('External feature subject not in frozen plan')
    # The diagnosis TSV is first read after freeze, code, plan, and features validate.
    labels = read_external_labels(participants_path, expected_ids)
    binary_ids = {subject for subject, label in labels.items() if label is not None}
    selected = [row for row in rows if row['subject_id'] in binary_ids]
    y = np.asarray([labels[row['subject_id']] for row in selected], dtype=int)
    counts = {'cases': int(np.sum(y)), 'controls': int(len(y) - np.sum(y))}
    result = {
        'freeze_sha256': sha256(freeze_path),
        'external_features_sha256': sha256(features_path),
        'external_qc_sha256': sha256(qc_path),
        'participants_tsv_sha256': sha256(participants_path),
        'image_eligible': 260, 'binary_before_qc': len(binary_ids),
        'binary_retained': len(selected), 'binary_counts': counts,
        'nonbinary_or_missing_diagnosis': 260 - len(binary_ids),
        'retained_nonbinary': len(rows) - len(selected),
        'qc_excluded_binary': len(binary_ids) - len(selected),
        'fixed_qc_gate_pass': counts['cases'] >= 30 and counts['controls'] >= 60,
        'score_threshold': 0.0, 'model_results': {},
        'v1_direct_comparison': 'not_run_unverified_adapter',
    }
    if not result['fixed_qc_gate_pass']:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n',
                          encoding='ascii')
        return result
    x = np.asarray([[float(row[name]) for name in names] for row in selected])
    if not np.isfinite(x).all():
        raise ValueError('External feature matrix contains nonfinite values')
    scores = {}
    for name in ('pooled', 'cobre_only'):
        model = joblib.load(freeze['models'][name]['path'])
        scores[name] = model.decision_function(x)
        result['model_results'][name] = metrics(y, scores[name])
    result['bootstrap_95pct'] = paired_bootstrap(y, scores['pooled'],
                                                 scores['cobre_only'])
    result['paired_balanced_accuracy_difference'] = (
        result['model_results']['pooled']['balanced_accuracy'] -
        result['model_results']['cobre_only']['balanced_accuracy'])
    interval = result['bootstrap_95pct']['balanced_accuracy_difference']
    result['pooled_improvement_supported'] = interval[0] > 0
    pooled = result['model_results']['pooled']
    result['observed_90pct_target_met'] = (
        pooled['accuracy'] >= 0.90 and pooled['balanced_accuracy'] >= 0.90)
    result['scanner_diagnostics'] = {}
    scanners = np.asarray([row['scanner'] for row in selected])
    for scanner in sorted(set(scanners)):
        take = np.flatnonzero(scanners == scanner)
        result['scanner_diagnostics'][scanner] = (
            metrics(y[take], scores['pooled'][take]) if len(set(y[take])) == 2
            else {'status': 'not_estimable', 'n': int(len(take))})
    output.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open('w', newline='', encoding='ascii') as stream:
        writer = csv.writer(stream)
        writer.writerow(('subject_id', 'scanner', 'target', 'pooled_score',
                         'pooled_prediction', 'cobre_only_score',
                         'cobre_only_prediction'))
        for index, row in enumerate(selected):
            writer.writerow((row['subject_id'], row['scanner'], int(y[index]),
                             float(scores['pooled'][index]),
                             int(scores['pooled'][index] >= 0),
                             float(scores['cobre_only'][index]),
                             int(scores['cobre_only'][index] >= 0)))
    result['predictions_sha256'] = sha256(predictions_path)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n',
                      encoding='ascii')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path,
                        default=Path('artifacts/v4_models/external_freeze.json'))
    parser.add_argument('--features', type=Path,
                        default=Path('artifacts/v4_external_features/external.csv'))
    parser.add_argument('--qc', type=Path,
                        default=Path('artifacts/v4_external_features/external.qc.json'))
    parser.add_argument('--participants', type=Path,
                        default=Path('E:/MRI data/raw/ds000030/participants.tsv'))
    parser.add_argument('--output', type=Path,
                        default=Path('artifacts/v4_external_results/test_metrics.json'))
    args = parser.parse_args()
    result = evaluate(args.freeze, args.features, args.qc,
                      args.participants, args.output)
    print(json.dumps({key: result.get(key) for key in
                      ('binary_retained', 'binary_counts', 'fixed_qc_gate_pass',
                       'observed_90pct_target_met')}, sort_keys=True))


if __name__ == '__main__':
    main()
