import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat
import scripts.stage_v3_bids as staging

from scripts.stage_v3_bids import (
    build_pilot_config,
    select_pilot_subjects,
    stage_pilot,
    stage_subject,
)


def make_nifti(path: Path, *, frames: int = 150, tr: float = 2.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray(348)
    struct.pack_into('<i', header, 0, 348)
    struct.pack_into('<8h', header, 40, 4, 2, 2, 1, frames, 1, 1, 1)
    struct.pack_into('<h', header, 70, 4)
    struct.pack_into('<h', header, 72, 16)
    struct.pack_into('<8f', header, 76, 1, 3, 3, 3, tr, 1, 1, 1)
    struct.pack_into('<f', header, 108, 352)
    header[123] = 8
    header[344:348] = b'n+1\x00'
    payload = b''.join(struct.pack('<4h', *([frame] * 4)) for frame in range(frames))
    with gzip.open(path, 'wb') as stream:
        stream.write(header + b'\x00' * 4 + payload)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entry(root: Path, cohort: str, index: int, *, eligible=True, diagnosis=None) -> dict:
    subject_id = f'sub-{index:03d}'
    source = root / cohort / subject_id / f'{subject_id}_task-rest_bold.nii.gz'
    make_nifti(source)
    row = {
        'cohort': cohort,
        'role': 'external_test' if cohort == 'ds000030' else 'development',
        'subject_id': subject_id,
        'eligibility': 'eligible' if eligible else 'ineligible',
        'frames': 150,
        'tr_seconds': 2.0,
        'source_paths': {'bold': [str(source)]},
        'source_sha256': {'bold': digest(source)},
    }
    if diagnosis is not None:
        row['diagnosis'] = diagnosis
    return row


def test_pilot_selection_uses_three_per_cohort_without_labels(tmp_path: Path) -> None:
    rows = [entry(tmp_path, cohort, i, diagnosis='hidden')
            for cohort in ('cobre', 'ds001461', 'ds000030') for i in range(5)]
    rows.append(entry(tmp_path, 'ds000030', 999, eligible=False, diagnosis='hidden'))
    selected = select_pilot_subjects({'subjects': rows}, per_cohort=3)
    assert len(selected) == 9
    assert selected == select_pilot_subjects({'subjects': list(reversed(rows))}, per_cohort=3)
    assert {cohort: sum(row['cohort'] == cohort for row in selected)
            for cohort in ('cobre', 'ds001461', 'ds000030')} == {
                'cobre': 3, 'ds001461': 3, 'ds000030': 3}
    assert all('diagnosis' not in row for row in selected)
    assert all(row['subject_id'] != 'sub-999' for row in selected)


def test_stage_subject_crops_source_to_144_frames_and_records_hashes(tmp_path: Path) -> None:
    source = tmp_path / 'source' / 'sub-001_task-rest_bold.nii.gz'
    make_nifti(source, frames=150)
    original_hash = digest(source)
    staged = stage_subject(source, tmp_path / 'derived', 'cobre_sub-001', expected_sha256=original_hash)
    blob = staged.read_bytes()
    assert struct.unpack_from('<h', blob, 48)[0] == 144
    assert len(blob) == 352 + 144 * 4 * 2
    assert struct.unpack_from('<4h', blob, 352) == (0, 0, 0, 0)
    assert struct.unpack_from('<4h', blob, 352 + 143 * 8) == (143, 143, 143, 143)
    assert digest(source) == original_hash
    record = json.loads(staged.with_suffix('.json').read_text(encoding='ascii'))
    assert record['source_sha256'] == original_hash
    assert record['staged_sha256'] == digest(staged)
    assert record['source_frames'] == 150
    assert record['staged_frames'] == 144


def test_v3b_stage_uses_150_frames_and_records_ten_frame_discard(tmp_path: Path) -> None:
    chosen = [entry(tmp_path, 'ds000030', 1)]
    source = Path(chosen[0]['source_paths']['bold'][0])
    make_nifti(source, frames=152)
    chosen[0]['source_sha256']['bold'] = digest(source)
    chosen[0]['frames'] = 152
    manifest = tmp_path / 'v3b' / 'pilot_manifest.json'
    result = stage_pilot(chosen, tmp_path / 'v3b', manifest,
                         staged_frames=150, discard_frames=10)
    staged = Path(result['subjects'][0]['staged_bold'])
    assert struct.unpack_from('<h', staged.read_bytes(), 48)[0] == 150
    assert result['protocol'] == {
        'source_frames_used': 150,
        'dpabi_frames_to_discard': 10,
        'expected_analysis_frames': 140,
    }
    assert 'diagnosis' not in manifest.read_text(encoding='ascii')


def test_v3b_config_keeps_140_analysis_frames(tmp_path: Path) -> None:
    output = tmp_path / 'v3b.mat'
    build_pilot_config(Path('configs/dpabi/dparsf_base.mat'), output,
                       ['cobre_sub-001'], auto_mask=False,
                       staged_frames=150, discard_frames=10)
    cfg = loadmat(output, simplify_cells=True)['Cfg']
    assert cfg['TimePoints'] == 150
    assert cfg['RemoveFirstTimePoints'] == 10
    assert cfg['IsSliceTiming'] == 0
    assert cfg['IsAutoMask'] == 0


def test_stage_subject_rejects_duplicate_destination_and_source_change(tmp_path: Path) -> None:
    source = tmp_path / 'source' / 'sub-001_task-rest_bold.nii.gz'
    make_nifti(source)
    with pytest.raises(ValueError, match='source hash'):
        stage_subject(source, tmp_path / 'derived', 'cobre_sub-001', expected_sha256='0' * 64)
    staged = stage_subject(source, tmp_path / 'derived', 'cobre_sub-001')
    with pytest.raises(FileExistsError):
        stage_subject(source, tmp_path / 'derived', 'cobre_sub-001')
    assert staged.is_file()


def test_stage_subject_removes_unmanifested_file_if_final_hash_fails(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / 'source' / 'sub-001_task-rest_bold.nii.gz'
    make_nifti(source)
    real_sha256 = staging._sha256

    def fail_on_staged(path: Path) -> str:
        if path.suffix == '.nii':
            raise OSError('staged hash unavailable')
        return real_sha256(path)

    monkeypatch.setattr(staging, '_sha256', fail_on_staged)
    with pytest.raises(OSError, match='staged hash unavailable'):
        stage_subject(source, tmp_path / 'derived', 'cobre_sub-001')
    assert not list((tmp_path / 'derived').rglob('*.nii'))
    assert not list((tmp_path / 'derived').rglob('*.json'))


@pytest.mark.parametrize('frames,tr', [(143, 2.0), (150, 3.0)])
def test_stage_subject_rejects_short_or_wrong_tr(tmp_path: Path, frames: int, tr: float) -> None:
    source = tmp_path / 'source' / 'sub-001_task-rest_bold.nii.gz'
    make_nifti(source, frames=frames, tr=tr)
    with pytest.raises(ValueError):
        stage_subject(source, tmp_path / 'derived', 'cobre_sub-001')
    assert not (tmp_path / 'derived' / 'FunImg').exists()


def test_stage_pilot_manifest_contains_no_external_diagnosis(tmp_path: Path) -> None:
    selected = [entry(tmp_path, 'ds000030', 1, diagnosis='must_not_copy')]
    manifest = tmp_path / 'derived' / 'pilot_manifest.json'
    stage_pilot(selected, tmp_path / 'derived', manifest)
    text = manifest.read_text(encoding='ascii')
    assert 'diagnosis' not in text
    assert 'must_not_copy' not in text
    record = json.loads(text)['subjects'][0]
    assert record['source_sha256'] == selected[0]['source_sha256']['bold']
    assert len(record['staged_sha256']) == 64


def test_stage_pilot_cleans_created_files_after_partial_failure(tmp_path: Path) -> None:
    first = entry(tmp_path, 'cobre', 1)
    second = entry(tmp_path, 'ds001461', 2)
    make_nifti(Path(second['source_paths']['bold'][0]), frames=143)
    second['source_sha256']['bold'] = digest(Path(second['source_paths']['bold'][0]))
    manifest = tmp_path / 'derived' / 'pilot_manifest.json'
    with pytest.raises(ValueError, match='144'):
        stage_pilot([first, second], tmp_path / 'derived', manifest)
    assert not manifest.exists()
    assert not list((tmp_path / 'derived').rglob('*.nii'))
    assert not list((tmp_path / 'derived').rglob('*.json'))


def test_stage_pilot_refuses_existing_t1_folder(tmp_path: Path) -> None:
    chosen = [entry(tmp_path, 'cobre', 1)]
    output = tmp_path / 'derived'
    (output / 'T1Img').mkdir(parents=True)
    with pytest.raises(ValueError, match='T1Img'):
        stage_pilot(chosen, output, output / 'pilot_manifest.json')
    assert not (output / 'FunImg').exists()


def test_config_draft_uses_epi_template_and_post_normalization_tissue_nuisance(tmp_path: Path) -> None:
    base = Path('configs/dpabi/dparsf_base.mat')
    output = tmp_path / 'pilot.mat'
    build_pilot_config(base, output, ['cobre_sub-001', 'ds001461_sub-001'])
    cfg = loadmat(output, simplify_cells=True)['Cfg']
    assert cfg['IsNormalize'] == 1
    assert cfg['IsNeedT1CoregisterToFun'] == 0
    assert cfg['IsNeedConvertT1DCM2IMG'] == 0
    assert cfg['IsNeedReorientT1ImgInteractively'] == 0
    assert cfg['IsNeedReorientFunImgInteractively'] == 0
    assert cfg['IsSegment'] == 0
    assert cfg['IsDARTEL'] == 0
    assert cfg['IsCalReHo'] == 0
    assert cfg['IsCalVMHC'] == 0
    assert cfg['IsCalDegreeCentrality'] == 0
    assert cfg['IsExtractROISignals'] == 0
    assert cfg['IsNormalizeToSymmetricGroupT1Mean'] == 0
    assert cfg['IsSmoothBeforeVMHC'] == 0
    assert cfg['IsSliceTiming'] == 0
    assert cfg['IsRemoveFirstTimePoints'] == 1
    assert cfg['RemoveFirstTimePoints'] == 4
    assert cfg['TimePoints'] == 144
    assert cfg['TR'] == 2.0
    assert cfg['Covremove']['Timing'] == 'AfterNormalize'
    assert cfg['Covremove']['WM']['IsRemove'] == 1
    assert cfg['Covremove']['CSF']['IsRemove'] == 1
    assert cfg['Covremove']['WM']['Mask'] == 'SPM'
    assert cfg['Covremove']['CSF']['Mask'] == 'SPM'
    assert cfg['Covremove']['WholeBrain']['IsRemove'] == 0
    assert cfg['Covremove']['WholeBrain']['IsBothWithWithoutGSR'] == 0
    assert cfg['IsWarpMasksIntoIndividualSpace'] == 0
    assert np.array_equal(cfg['Normalize']['VoxSize'], [3, 3, 3])
    assert cfg['WorkingDir'] == '/data'


def test_config_can_skip_automask_without_disabling_epi_normalization(tmp_path: Path) -> None:
    output = tmp_path / 'no_automask.mat'
    build_pilot_config(
        Path('configs/dpabi/dparsf_base.mat'),
        output,
        ['ds001461_sub-215'],
        auto_mask=False,
    )
    cfg = loadmat(output, simplify_cells=True)['Cfg']
    assert cfg['IsAutoMask'] == 0
    assert cfg['IsBet'] == 1
    assert cfg['IsNormalize'] == 1
    assert cfg['Covremove']['WM']['Mask'] == 'SPM'
    assert cfg['Covremove']['CSF']['Mask'] == 'SPM'


def test_config_writes_polynomial_trend_as_double_for_matlab(tmp_path: Path) -> None:
    output = tmp_path / 'pilot.mat'
    build_pilot_config(Path('configs/dpabi/dparsf_base.mat'), output, ['cobre_sub-001'])
    raw_cfg = loadmat(output)['Cfg'][0, 0]
    polynomial_trend = raw_cfg['Covremove'][0, 0]['PolynomialTrend']
    assert polynomial_trend.dtype == np.dtype('float64')
    assert float(polynomial_trend[0, 0]) == 1.0
