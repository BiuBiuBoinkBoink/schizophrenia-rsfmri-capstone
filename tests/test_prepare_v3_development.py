import gzip
import hashlib
import json
import struct
from pathlib import Path

import pytest
from scipy.io import loadmat

from scripts.prepare_v3_development import (
    plan_development_batches,
    prepare_development,
    select_development_subjects,
)


def _source(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray(348)
    struct.pack_into('<i', header, 0, 348)
    struct.pack_into('<8h', header, 40, 4, 2, 2, 1, 150, 1, 1, 1)
    struct.pack_into('<h', header, 70, 4)
    struct.pack_into('<h', header, 72, 16)
    struct.pack_into('<8f', header, 76, 1, 3, 3, 3, 2, 1, 1, 1)
    struct.pack_into('<f', header, 108, 352)
    header[123] = 8
    header[344:348] = b'n+1\x00'
    with gzip.open(path, 'wb') as stream:
        stream.write(header + b'\x00' * 4 + bytes(150 * 4 * 2))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _entry(root: Path, cohort: str, index: int, *, eligible=True, role=None) -> dict:
    subject_id = f'sub-{index:03d}'
    path = root / 'raw' / cohort / f'{subject_id}_bold.nii.gz'
    sha = _source(path)
    return {
        'cohort': cohort,
        'role': role or ('external_test' if cohort == 'ds000030' else 'development'),
        'subject_id': subject_id,
        'eligibility': 'eligible' if eligible else 'ineligible',
        'frames': 150,
        'tr_seconds': 2.0,
        'source_paths': {'bold': [str(path)]},
        'source_sha256': {'bold': sha},
        'diagnosis': 'must_not_copy',
    }


def test_selection_is_sorted_development_only_and_label_free(tmp_path: Path) -> None:
    rows = [_entry(tmp_path, 'ds001461', 2), _entry(tmp_path, 'cobre', 1),
            _entry(tmp_path, 'ds000030', 3),
            _entry(tmp_path, 'cobre', 4, eligible=False)]
    selected = select_development_subjects({'subjects': rows})
    assert [(r['cohort'], r['subject_id']) for r in selected] == [
        ('cobre', 'sub-001'), ('ds001461', 'sub-002')]
    assert all('diagnosis' not in r for r in selected)
    assert all('target' not in r for r in selected)
    assert len(plan_development_batches({'subjects': rows}, batch_size=1)) == 2


def test_selection_rejects_duplicates_and_misassigned_roles(tmp_path: Path) -> None:
    row = _entry(tmp_path, 'cobre', 1)
    with pytest.raises(ValueError, match='duplicate'):
        select_development_subjects({'subjects': [row, row]})
    wrong = dict(row, role='external_test')
    with pytest.raises(ValueError, match='role'):
        select_development_subjects({'subjects': [wrong]})
    with pytest.raises(ValueError, match='batch_size'):
        plan_development_batches({'subjects': [row]}, batch_size=10)


def test_prepare_stages_small_batches_and_pins_config(tmp_path: Path) -> None:
    rows = [_entry(tmp_path, 'cobre', 1), _entry(tmp_path, 'cobre', 2),
            _entry(tmp_path, 'ds001461', 3)]
    rows.append(_entry(tmp_path, 'ds000030', 4))
    inventory = tmp_path / 'inventory.json'
    inventory.write_text(json.dumps({'subjects': rows}), encoding='ascii')
    output = tmp_path / 'batches'
    result = prepare_development(
        inventory,
        Path('configs/dpabi/dparsf_base.mat'),
        output,
        batch_size=2,
        stage=True,
    )
    assert result['subject_count'] == 3
    assert len(result['batches']) == 2
    assert not (output / 'batch_0001' / 'T1Img').exists()
    assert len(list(output.rglob('*.nii'))) == 3
    assert 'must_not_copy' not in (output / 'development_manifest.json').read_text(encoding='ascii')
    for batch in result['batches']:
        root = output / batch['batch_id']
        cfg = loadmat(root / 'dpabi_config.mat', simplify_cells=True)['Cfg']
        assert cfg['IsAutoMask'] == 0
        assert cfg['Covremove']['WholeBrain']['IsBothWithWithoutGSR'] == 0
        assert cfg['Covremove']['WholeBrain']['IsRemove'] == 0
        assert cfg['Covremove']['Timing'] == 'AfterNormalize'
        assert cfg['WorkingDir'] == '/data'
        assert len(json.loads((root / 'development_batch_manifest.json').read_text())['subjects']) <= 2
    raw = loadmat(output / 'batch_0001' / 'dpabi_config.mat')['Cfg'][0, 0]
    assert raw['Covremove'][0, 0]['PolynomialTrend'].dtype.name == 'float64'
    with pytest.raises(FileExistsError):
        prepare_development(inventory, Path('configs/dpabi/dparsf_base.mat'), output, stage=True)


def test_dry_run_does_not_write_and_source_hash_change_fails(tmp_path: Path) -> None:
    row = _entry(tmp_path, 'cobre', 1)
    inventory = tmp_path / 'inventory.json'
    inventory.write_text(json.dumps({'subjects': [row]}), encoding='ascii')
    output = tmp_path / 'batches'
    result = prepare_development(inventory, Path('configs/dpabi/dparsf_base.mat'), output)
    assert result['subject_count'] == 1
    assert not output.exists()
    Path(row['source_paths']['bold'][0]).write_bytes(b'changed')
    with pytest.raises(ValueError, match='source hash'):
        prepare_development(inventory, Path('configs/dpabi/dparsf_base.mat'), output, stage=True)
    assert not (output / 'development_manifest.json').exists()


def test_v3b_development_stages_150_and_discards_ten(tmp_path: Path) -> None:
    rows = [_entry(tmp_path, 'cobre', 1), _entry(tmp_path, 'ds001461', 2)]
    inventory = tmp_path / 'inventory.json'
    inventory.write_text(json.dumps({'subjects': rows}), encoding='ascii')
    output = tmp_path / 'v3b_batches'
    result = prepare_development(
        inventory, Path('configs/dpabi/dparsf_base.mat'), output,
        staged_frames=150, discard_frames=10, stage=True,
    )
    assert result['protocol'] == 'v3b_epi_150_stage_10_discard_140_analysis_tr2'
    for batch in result['batches']:
        root = output / batch['batch_id']
        cfg = loadmat(root / 'dpabi_config.mat', simplify_cells=True)['Cfg']
        assert cfg['TimePoints'] == 150
        assert cfg['RemoveFirstTimePoints'] == 10
        manifest = json.loads((root / 'development_batch_manifest.json').read_text())
        assert manifest['protocol']['expected_analysis_frames'] == 140
        assert all(row['staged_frames'] == 150 for row in manifest['subjects'])
