import pytest

from scripts.prepare_v4_external import select_external


def _inventory():
    return {'subjects': [
        {'cohort': 'ds000030', 'role': 'external_test', 'subject_id': 'sub-2',
         'eligibility': 'eligible', 'frames': 152, 'tr_seconds': 2.0,
         'scanner': 'S1', 'source_paths': {'bold': ['scan.nii.gz'], 't1': ['t1.nii.gz']},
         'source_sha256': {'bold': 'a' * 64}},
    ]}


def test_select_external_is_image_only_and_uses_fixed_ids():
    selected = select_external(_inventory(), ['sub-2'])
    assert len(selected) == 1
    assert selected[0]['role'] == 'external_test'
    assert selected[0]['scanner'] == 'S1'
    assert 'diagnosis' not in selected[0]


def test_select_external_rejects_id_change_or_label():
    with pytest.raises(ValueError, match='IDs'):
        select_external(_inventory(), ['sub-3'])
    data = _inventory()
    data['subjects'][0]['diagnosis'] = 'schizophrenia'
    with pytest.raises(ValueError, match='label'):
        select_external(data, ['sub-2'])
