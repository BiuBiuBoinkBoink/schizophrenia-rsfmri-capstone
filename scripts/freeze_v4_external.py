"""Freeze V4 development models and the one-time UCLA evaluation code."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE_PATHS = (
    'scripts/prepare_v4_external.py',
    'scripts/stage_v3_bids.py',
    'scripts/run_v4_external_batch.py',
    'scripts/run_v3_dpabi_batches.py',
    'scripts/run_v3b_dpabi_batch.py',
    'scripts/extract_v3_features.py',
    'scripts/evaluate_v2_connectivity.py',
    'scripts/evaluate_v2_aal_svm.py',
    'scripts/combine_v4_external.py',
    'scripts/train_v3_site_cv.py',
    'scripts/evaluate_v4_external.py',
    'scripts/freeze_v4_external.py',
    'src/capstone/data.py',
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def freeze(report_path: Path, features_path: Path, qc_path: Path,
           plan_path: Path, inventory_path: Path, ids_path: Path,
           output: Path) -> dict:
    if output.exists():
        raise FileExistsError('V4 external freeze already exists')
    report = json.loads(report_path.read_text(encoding='ascii'))
    qc = json.loads(qc_path.read_text(encoding='ascii'))
    plan = json.loads(plan_path.read_text(encoding='ascii'))
    if (report['data_scope'] != 'development_only' or
            report['selected_candidate'] != 'fc_zalff' or
            not report['site_holdout_gate_pass'] or
            not qc['minimum_20_per_site_class_pass'] or
            qc['combined_sha256'] != sha256(features_path) or
            report['feature_sha256'] != sha256(features_path) or
            report['qc_sha256'] != sha256(qc_path)):
        raise ValueError('Development result is not locked or did not pass gate')
    if (plan['protocol'] != 'v4_external_epi_150_stage_10_discard_140_analysis_tr2'
            or plan['subject_count'] != 260 or len(plan['subjects']) != 260 or
            plan['inventory_sha256'] != sha256(inventory_path) or
            plan['external_ids_sha256'] != sha256(ids_path)):
        raise ValueError('Image-only external plan differs')
    if any('diagnosis' in row or row['role'] != 'external_test'
           for row in plan['subjects']):
        raise ValueError('External plan contains a label or wrong role')
    models = {}
    for name in ('cobre_only', 'pooled'):
        item = report['model_artifacts'][name]
        path = Path(item['path'])
        if item['sha256'] != sha256(path) or item['score_threshold'] != 0.0:
            raise ValueError(f'Frozen model changed: {name}')
        models[name] = {'path': str(path), 'sha256': item['sha256'],
                        'training_n': item['training_n']}
    files = [report_path, features_path, qc_path, plan_path,
             inventory_path, ids_path,
             ROOT / 'configs/dpabi/dparsf_base.mat',
             ROOT / 'artifacts/v3b_preprocessing_pilot/dpabi_config.mat',
             ROOT / 'artifacts/atlas/aal_spm12/AAL.nii']
    files += [Path(item['path']) for item in models.values()]
    files += [ROOT / name for name in CODE_PATHS]
    artifacts = [{'path': str(path), 'sha256': sha256(path)} for path in files]
    result = {
        'status': 'frozen', 'protocol': 'v4_external_test_once',
        'selected_candidate': 'fc_zalff', 'score_threshold': 0.0,
        'selection_scope': 'development_only',
        'external_image_ids': 260,
        'external_plan_path': str(plan_path),
        'external_plan_sha256': sha256(plan_path),
        'development_features_path': str(features_path),
        'models': models,
        'evaluation_code_sha256': sha256(ROOT / 'scripts/evaluate_v4_external.py'),
        'fixed_qc_minimum_binary': {'schizophrenia': 30, 'healthy_control': 60},
        'primary_endpoint': 'pooled_external_balanced_accuracy',
        'secondary_endpoint': 'paired_pooled_minus_cobre_only_balanced_accuracy',
        'bootstrap': {'repeats': 2000, 'seed': 42, 'stratified_by_label': True},
        'v1_adapter_verified': False,
        'artifacts': artifacts,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True,
                                 ensure_ascii=True) + '\n', encoding='ascii')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path,
                        default=Path('artifacts/v4_models/site_cv_report.json'))
    parser.add_argument('--features', type=Path,
                        default=Path('artifacts/v4_features/development.csv'))
    parser.add_argument('--qc', type=Path,
                        default=Path('artifacts/v4_features/development.qc.json'))
    parser.add_argument('--external-plan', type=Path,
                        default=Path('artifacts/v4_external_batches/development_manifest.json'))
    parser.add_argument('--inventory', type=Path,
                        default=Path('metadata/v4_cohort_inventory.json'))
    parser.add_argument('--external-ids', type=Path,
                        default=Path('metadata/v4_external_test_ids.csv'))
    parser.add_argument('--output', type=Path,
                        default=Path('artifacts/v4_models/external_freeze.json'))
    args = parser.parse_args()
    result = freeze(args.report, args.features, args.qc, args.external_plan,
                    args.inventory, args.external_ids, args.output)
    print(json.dumps({'status': result['status'],
                      'external_image_ids': result['external_image_ids'],
                      'selected_candidate': result['selected_candidate'],
                      'artifacts': len(result['artifacts'])}))


if __name__ == '__main__':
    main()
