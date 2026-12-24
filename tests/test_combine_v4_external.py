import csv
import json

import pytest

from scripts.combine_v4_external import combine_external


def _files(tmp_path):
    root = tmp_path / 'features'
    root.mkdir()
    batch = {'batch_id': 'batch_0001', 'stage_ids': ['ds000030_sub-1']}
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'subject_count': 1, 'batches': [batch],
                                'subjects': [{'stage_id': 'ds000030_sub-1',
                                              'source_sha256': 'a' * 64,
                                              'staged_sha256': 'b' * 64}]}), encoding='ascii')
    feature = root / 'batch_0001.csv'
    with feature.open('w', newline='', encoding='ascii') as stream:
        writer = csv.DictWriter(stream, fieldnames=['stage_id', 'role',
                                                     'source_sha256', 'staged_sha256',
                                                     'fc_1_2'])
        writer.writeheader()
        writer.writerow({'stage_id': 'ds000030_sub-1', 'role': 'external_test',
                         'source_sha256': 'a' * 64,
                         'staged_sha256': 'b' * 64, 'fc_1_2': 0.1})
    (root / 'batch_0001.qc.json').write_text(json.dumps({
        'role': 'external_test', 'eligible_count': 1, 'excluded_count': 0,
        'records': [{'stage_id': 'ds000030_sub-1', 'reasons': []}],
    }), encoding='ascii')
    return plan, root, feature


def test_combines_external_without_labels(tmp_path):
    plan, root, _ = _files(tmp_path)
    result = combine_external(plan, root, tmp_path / 'external.csv')
    assert result['retained'] == 1
    assert result['excluded'] == 0


def test_refuses_label_in_external_features(tmp_path):
    plan, root, feature = _files(tmp_path)
    content = feature.read_text(encoding='ascii').replace('role,source_sha256',
                                                          'role,diagnosis,source_sha256').replace(
        'external_test,' + 'a' * 64, 'external_test,schizophrenia,' + 'a' * 64)
    feature.write_text(content, encoding='ascii')
    with pytest.raises(ValueError, match='label'):
        combine_external(plan, root, tmp_path / 'external.csv')
