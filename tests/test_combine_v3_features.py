import csv
import json
from pathlib import Path

import pytest

from scripts.combine_v3_features import combine_features


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    plan = tmp_path / 'plan.json'
    features = tmp_path / 'features'
    features.mkdir()
    subjects = []
    batches = []
    for index, (site, label) in enumerate((('cobre', 'schizophrenia'),
                                           ('ds001461', 'healthy_control')), 1):
        name = f'batch_{index:04d}'
        stage_id = f'{site}_sub-{index}'
        subjects.append({'stage_id': stage_id})
        batches.append({'batch_id': name, 'subject_count': 1, 'stage_ids': [stage_id]})
        with (features / f'{name}.csv').open('w', newline='', encoding='ascii') as stream:
            writer = csv.DictWriter(stream, fieldnames=['stage_id', 'cohort', 'diagnosis', 'fc_1_2'])
            writer.writeheader()
            writer.writerow({'stage_id': stage_id, 'cohort': site,
                             'diagnosis': label, 'fc_1_2': 0.1})
        (features / f'{name}.qc.json').write_text(json.dumps({
            'eligible_count': 1, 'excluded_count': 0,
            'records': [{'stage_id': stage_id, 'reasons': []}],
        }), encoding='ascii')
    plan.write_text(json.dumps({'subjects': subjects, 'subject_count': 2,
                                'batches': batches}), encoding='ascii')
    return plan, features


def test_combines_complete_batches_and_reports_class_gate(tmp_path: Path) -> None:
    plan, features = _fixture(tmp_path)
    output = tmp_path / 'development.csv'
    result = combine_features(plan, features, output)
    assert result['retained'] == 2
    assert result['excluded'] == 0
    assert result['minimum_20_per_site_class_pass'] is False
    assert result['counts']['cobre']['schizophrenia'] == 1
    assert output.is_file()


def test_refuses_missing_batch_before_writing_output(tmp_path: Path) -> None:
    plan, features = _fixture(tmp_path)
    (features / 'batch_0002.csv').unlink()
    output = tmp_path / 'development.csv'
    with pytest.raises(FileNotFoundError):
        combine_features(plan, features, output)
    assert not output.exists()


def test_refuses_qc_feature_mismatch(tmp_path: Path) -> None:
    plan, features = _fixture(tmp_path)
    qc = features / 'batch_0001.qc.json'
    document = json.loads(qc.read_text(encoding='ascii'))
    document['records'][0]['reasons'] = ['high_fd_over_20_percent']
    qc.write_text(json.dumps(document), encoding='ascii')
    with pytest.raises(ValueError, match='eligibility'):
        combine_features(plan, features, tmp_path / 'development.csv')


def test_combines_batches_from_plan_qc_paths(tmp_path: Path) -> None:
    plan, features = _fixture(tmp_path)
    document = json.loads(plan.read_text(encoding='ascii'))
    for index, batch in enumerate(document['batches'], 1):
        source = features / f'batch_{index:04d}'
        target = tmp_path / f'group_{index}' / source.name
        target.parent.mkdir()
        source.with_suffix('.csv').rename(target.with_suffix('.csv'))
        source.with_suffix('.qc.json').rename(target.with_suffix('.qc.json'))
        batch['qc_path'] = str(target.with_suffix('.qc.json'))
        del batch['subject_count']
    plan.write_text(json.dumps(document), encoding='ascii')
    result = combine_features(plan, features, tmp_path / 'development.csv')
    assert result['retained'] == 2
    assert len(result['batch_hashes']) == 2
