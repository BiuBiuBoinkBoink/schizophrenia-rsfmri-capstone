import json
from pathlib import Path

import numpy as np
import pytest

from scripts.extract_v3_features import (
    _development_labels,
    _manifest_subjects,
    _motion_qc,
    _smoking_statuses,
    extract_features,
    regional_means_for_fortran,
)
from scripts.evaluate_v2_connectivity import region_indices_for_fortran


def test_regional_means_follow_nifti_fortran_voxel_order() -> None:
    atlas = np.zeros((2, 3, 2), dtype=int)
    atlas[1, 0, 0] = 10
    atlas[0, 2, 1] = 10
    atlas[0, 0, 1] = 20
    mask = atlas > 0
    volume = np.zeros(atlas.shape, dtype=float)
    volume[1, 0, 0] = 4.0
    volume[0, 2, 1] = 10.0
    volume[0, 0, 1] = -2.0
    indices = region_indices_for_fortran(atlas, mask, [10, 20])
    assert np.allclose(regional_means_for_fortran(volume, indices), [7.0, -2.0])


def test_external_manifest_rejects_any_per_subject_label(tmp_path: Path) -> None:
    row = {
        'cohort': 'ds000030', 'subject_id': 'sub-1',
        'role': 'external_test', 'tr_seconds': 2.0,
        'source_sha256': 'a' * 64, 'diagnosis': 'schizophrenia',
    }
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'subjects': [row]}), encoding='ascii')
    with pytest.raises(ValueError, match='label'):
        _manifest_subjects(manifest)
    row.pop('diagnosis')
    row['target'] = 1
    manifest.write_text(json.dumps({'subjects': [row]}), encoding='ascii')
    with pytest.raises(ValueError, match='label'):
        _manifest_subjects(manifest)


def test_motion_qc_rejects_high_fd_and_rank_exhaustion(tmp_path: Path) -> None:
    subject = 'cobre_A00000001'
    motion_dir = tmp_path / 'RealignParameter' / subject
    motion_dir.mkdir(parents=True)
    cov_dir = tmp_path / 'FunImgRWDCovs'
    cov_dir.mkdir()
    fd = np.zeros(140)
    fd[:29] = 0.6
    np.savetxt(motion_dir / f'FD_Power_{subject}.txt', fd)
    np.savetxt(motion_dir / f'rp_{subject}_rest.txt', np.zeros((140, 6)))
    np.savetxt(cov_dir / f'Covariables{subject}.txt', np.eye(140, 95))
    values, reasons = _motion_qc(tmp_path, subject)
    assert values['residual_nuisance_df'] == 45
    assert values['fd_over_0_5_fraction'] == pytest.approx(29 / 140)
    assert reasons == ['high_fd_over_20_percent', 'nuisance_df_below_50']


def test_development_labels_are_separate_and_required(tmp_path: Path) -> None:
    inventory = tmp_path / 'inventory.json'
    inventory.write_text(json.dumps({'subjects': [
        {'cohort': 'cobre', 'subject_id': 'A00000001', 'role': 'development',
         'eligibility': 'eligible', 'diagnosis': 'schizophrenia'},
        {'cohort': 'ds000030', 'subject_id': 'sub-1', 'role': 'external_test',
         'eligibility': 'eligible', 'diagnosis': 'must_not_read'},
    ]}), encoding='ascii')
    labels = _development_labels(inventory)
    assert list(labels) == [('cobre', 'A00000001')]
    manifest = tmp_path / 'batch.json'
    manifest.write_text(json.dumps({'subjects': [
        {'cohort': 'cobre', 'subject_id': 'A00000001', 'role': 'development',
         'tr_seconds': 2.0, 'source_sha256': 'a' * 64},
    ]}), encoding='ascii')
    with pytest.raises(ValueError, match='separate label inventory'):
        extract_features(manifest, tmp_path, tmp_path / 'features.csv')
    assert not (tmp_path / 'features.csv').exists()


def test_smoking_tsv_join_is_unique_and_diagnosis_is_checked(tmp_path: Path) -> None:
    tsv = tmp_path / 'participants.tsv'
    tsv.write_text('participant_id\tdiagnosis\tsmoking_status\n'
                   'sub-101\tschizophrenia\tsmoking\n', encoding='ascii')
    statuses = _smoking_statuses(tsv)
    assert statuses['sub-101']['smoking_status'] == 'smoking'
    tsv.write_text(tsv.read_text(encoding='ascii') +
                   'sub-101\tschizophrenia\tnonsmoking\n', encoding='ascii')
    with pytest.raises(ValueError, match='Duplicate'):
        _smoking_statuses(tsv)
