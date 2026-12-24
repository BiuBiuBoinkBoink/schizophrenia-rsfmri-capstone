"""Select and stage a nine-scan V3 EPI-template preprocessing pilot.

The input inventory is image-only for UCLA. A dry run only prints selected IDs;
--stage writes derived NIfTI files and a source/staged hash manifest.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import struct
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


COHORTS = ('cobre', 'ds001461', 'ds000030')
STAGED_FRAMES = 144


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _safe_id(value: str) -> str:
    if not re.fullmatch(r'[A-Za-z0-9_-]+', value):
        raise ValueError(f'Unsafe subject ID: {value!r}')
    return value


def select_pilot_subjects(inventory: dict, per_cohort: int = 3) -> list[dict]:
    """Select eligible subjects by a fixed cohort/ID hash, without diagnosis."""
    if per_cohort < 1:
        raise ValueError('per_cohort must be positive')
    selected = []
    for cohort in COHORTS:
        rows = [row for row in inventory['subjects']
                if row['cohort'] == cohort and row['eligibility'] == 'eligible']
        ids = [row['subject_id'] for row in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f'Duplicate eligible IDs in {cohort}')
        if len(rows) < per_cohort:
            raise ValueError(f'Too few eligible subjects in {cohort}')
        ordered = sorted(rows, key=lambda row: (
            hashlib.sha256(f"{cohort}:{row['subject_id']}".encode('ascii')).hexdigest(),
            row['subject_id'],
        ))
        for row in ordered[:per_cohort]:
            bold_paths = row['source_paths']['bold']
            if len(bold_paths) != 1 or not row['source_sha256']['bold']:
                raise ValueError(f'Expected one hashed BOLD in {cohort}:{row["subject_id"]}')
            _safe_id(row['subject_id'])
            selected.append({
                'cohort': cohort,
                'role': row['role'],
                'subject_id': row['subject_id'],
                'stage_id': _safe_id(f"{cohort}_{row['subject_id']}"),
                'source_bold': bold_paths[0],
                'source_sha256': row['source_sha256']['bold'],
                'source_frames': row['frames'],
                'tr_seconds': row['tr_seconds'],
            })
    return selected


def _nifti_header(header: bytes, minimum_frames: int = STAGED_FRAMES) -> tuple[str, int, int, int, float]:
    if len(header) != 348:
        raise ValueError('Truncated NIfTI-1 header')
    if struct.unpack_from('<i', header)[0] == 348:
        endian = '<'
    elif struct.unpack_from('>i', header)[0] == 348:
        endian = '>'
    else:
        raise ValueError('Only NIfTI-1 is supported')
    if header[344:348] != b'n+1\x00':
        raise ValueError('Expected a single-file NIfTI image')
    dims = struct.unpack_from(endian + '8h', header, 40)
    bitpix = struct.unpack_from(endian + 'h', header, 72)[0]
    offset = struct.unpack_from(endian + 'f', header, 108)[0]
    pixdim = struct.unpack_from(endian + '8f', header, 76)
    unit_seconds = {8: 1.0, 16: 0.001, 24: 0.000001}.get(header[123] & 0x38)
    if dims[0] != 4 or any(size < 1 for size in dims[1:5]):
        raise ValueError('Expected a four-dimensional BOLD image')
    if dims[4] < minimum_frames:
        raise ValueError(f'Fewer than {minimum_frames} source frames')
    if bitpix <= 0 or bitpix % 8:
        raise ValueError('Unsupported NIfTI bit depth')
    if not math.isfinite(offset) or offset < 352 or not offset.is_integer():
        raise ValueError('Invalid NIfTI data offset')
    if unit_seconds is None or not math.isclose(pixdim[4] * unit_seconds, 2.0, abs_tol=0.0001):
        raise ValueError('Expected a 2-second TR')
    frame_bytes = math.prod(dims[1:4]) * bitpix // 8
    return endian, int(dims[4]), int(offset), frame_bytes, pixdim[4] * unit_seconds


def _copy_exact(source, destination, count: int) -> None:
    remaining = count
    while remaining:
        block = source.read(min(1024 * 1024, remaining))
        if not block:
            raise ValueError('Truncated NIfTI image data')
        destination.write(block)
        remaining -= len(block)


def stage_subject(
    source_bold: Path,
    output_dir: Path,
    subject_id: str,
    *,
    expected_sha256: str | None = None,
    staged_frames: int = STAGED_FRAMES,
) -> Path:
    """Write the requested initial volumes as an uncompressed derived NIfTI."""
    source_bold = Path(source_bold)
    output_dir = Path(output_dir)
    _safe_id(subject_id)
    if staged_frames < 1:
        raise ValueError('staged_frames must be positive')
    if output_dir.resolve().drive.upper() == 'E:':
        raise ValueError('Derived output must not be written on E:')
    if not source_bold.is_file() or not source_bold.name.endswith('.nii.gz'):
        raise ValueError('Expected an existing .nii.gz BOLD source')
    destination = output_dir / 'FunImg' / subject_id / f'{subject_id}_rest.nii'
    sidecar = destination.with_suffix('.json')
    if destination.exists() or sidecar.exists():
        raise FileExistsError(f'Staged subject already exists: {subject_id}')
    source_hash = _sha256(source_bold)
    if expected_sha256 is not None and source_hash != expected_sha256:
        raise ValueError(f'source hash changed for {subject_id}')
    with gzip.open(source_bold, 'rb') as source:
        header = source.read(348)
        endian, source_frames, data_offset, frame_bytes, tr = _nifti_header(header, staged_frames)
        patched = bytearray(header)
        struct.pack_into(endian + 'h', patched, 48, staged_frames)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + '.part')
        try:
            with partial.open('xb') as staged:
                staged.write(patched)
                _copy_exact(source, staged, data_offset - 348)
                _copy_exact(source, staged, frame_bytes * staged_frames)
            partial.replace(destination)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
    try:
        record = {
            'source_bold': str(source_bold),
            'source_frames': source_frames,
            'source_sha256': source_hash,
            'staged_bold': str(destination),
            'staged_frames': staged_frames,
            'staged_sha256': _sha256(destination),
            'tr_seconds': tr,
        }
        sidecar.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=True) + '\n', encoding='ascii')
    except BaseException:
        sidecar.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        try:
            destination.parent.rmdir()
        except OSError:
            pass
        raise
    return destination


def stage_pilot(selected: list[dict], output_dir: Path, manifest: Path,
                *, staged_frames: int = STAGED_FRAMES,
                discard_frames: int = 4) -> dict:
    """Stage only an explicitly supplied pilot selection and write its hash log."""
    output_dir = Path(output_dir)
    manifest = Path(manifest)
    if manifest.exists():
        raise FileExistsError(f'Pilot manifest already exists: {manifest}')
    if (output_dir / 'T1Img').exists():
        raise ValueError('Pilot output must not contain a T1Img folder')
    if not selected:
        raise ValueError('Pilot selection is empty')
    if staged_frames - discard_frames != 140 or discard_frames < 0:
        raise ValueError('Expected exactly 140 analysis frames')
    stage_ids = [row.get('stage_id') or f"{row['cohort']}_{row['subject_id']}" for row in selected]
    if len(stage_ids) != len(set(stage_ids)):
        raise ValueError('Pilot selection has duplicate stage IDs')
    if len(selected) > 3 * len(COHORTS):
        raise ValueError('Refusing to stage more than nine pilot subjects')
    records = []
    produced = []
    try:
        for row, stage_id in zip(selected, stage_ids):
            source = row.get('source_bold') or row['source_paths']['bold'][0]
            expected = row.get('source_sha256')
            if isinstance(expected, dict):
                expected = expected['bold']
            staged = stage_subject(Path(source), output_dir, stage_id,
                                   expected_sha256=expected,
                                   staged_frames=staged_frames)
            produced.append(staged)
            sidecar = json.loads(staged.with_suffix('.json').read_text(encoding='ascii'))
            records.append({
                'cohort': row['cohort'],
                'role': row['role'],
                'subject_id': row['subject_id'],
                'stage_id': stage_id,
                **sidecar,
            })
        result = {'protocol': {'source_frames_used': staged_frames,
                               'dpabi_frames_to_discard': discard_frames,
                               'expected_analysis_frames': 140},
                  'subjects': records}
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=True) + '\n', encoding='ascii')
        return result
    except BaseException:
        manifest.unlink(missing_ok=True)
        for staged in reversed(produced):
            staged.with_suffix('.json').unlink(missing_ok=True)
            staged.unlink(missing_ok=True)
            try:
                staged.parent.rmdir()
            except OSError:
                pass
        raise


def build_pilot_config(base: Path, output: Path, subjects: list[str], *,
                       auto_mask: bool = True,
                       staged_frames: int = STAGED_FRAMES,
                       discard_frames: int = 4) -> dict:
    """Build an EPI-template DPABI config draft; runtime validation is pending."""
    if not subjects or len(subjects) > 9 or len(subjects) != len(set(subjects)):
        raise ValueError('Expected one to nine unique pilot IDs')
    if staged_frames - discard_frames != 140 or discard_frames < 0:
        raise ValueError('Expected exactly 140 analysis frames')
    for subject in subjects:
        _safe_id(subject)
    cfg = loadmat(base, simplify_cells=True)['Cfg']
    cells = np.empty((len(subjects),), dtype=object)
    for index, subject in enumerate(subjects):
        cells[index] = subject
    cfg.update({
        'WorkingDir': '/data',
        'DataProcessDir': '/data',
        'SubjectID': cells,
        'StartingDirName': 'FunImg',
        'TimePoints': staged_frames,
        'TR': 2.0,
        'IsNeedConvertFunDCM2IMG': 0,
        'IsNeedConvertT1DCM2IMG': 0,
        'IsNeedReorientCropT1Img': 0,
        'IsNeedReorientT1ImgInteractively': 0,
        'IsNeedReorientInteractivelyAfterCoreg': 0,
        'IsNeedReorientFunImgInteractively': 0,
        'IsApplyDownloadedReorientMats': 0,
        'IsRemoveFirstTimePoints': 1,
        'RemoveFirstTimePoints': discard_frames,
        'IsSliceTiming': 0,
        'IsRealign': 1,
        'IsNeedT1CoregisterToFun': 0,
        'IsSegment': 0,
        'IsDARTEL': 0,
        'IsCovremove': 1,
        'IsFilter': 0,
        'IsNormalize': 1,
        'IsSmooth': 1,
        'IsDetrend': 1,
        'IsCalALFF': 1,
        'IsCalFC': 0,
        'IsCalReHo': 0,
        'IsCalVMHC': 0,
        'IsCalDegreeCentrality': 0,
        'IsExtractROISignals': 0,
        'IsExtractAALTC': 0,
        'IsSmoothBeforeVMHC': 0,
        'IsNormalizeToSymmetricGroupT1Mean': 0,
        'IsBet': 1,
        'IsAutoMask': int(auto_mask),
        'IsBIDStoDPARSF': 0,
        'IsWarpMasksIntoIndividualSpace': 0,
        'ParallelWorkersNumber': 0,
    })
    cfg['Covremove'].update({
        'Timing': 'AfterNormalize',
        'PolynomialTrend': np.float64(1.0),
        'HeadMotion': 4,
        'IsHeadMotionScrubbingRegressors': 1,
        'IsAddMeanBack': 0,
    })
    cfg['Covremove']['HeadMotionScrubbingRegressors'].update({
        'FDThreshold': 0.5, 'PreviousPoints': 0,
        'LaterPoints': 0, 'FDType': 'FD_Power',
    })
    # Keep intended WM/CSF nuisance terms; verify masks in the actual pilot.
    cfg['Covremove']['WM'].update({'IsRemove': 1, 'Mask': 'SPM'})
    cfg['Covremove']['CSF'].update({'IsRemove': 1, 'Mask': 'SPM'})
    cfg['Covremove']['WholeBrain'].update({'IsRemove': 0, 'IsBothWithWithoutGSR': 0})
    cfg['Normalize'].update({
        'Timing': 'OnFunctionalData',
        'BoundingBox': np.array([[-90, -126, -72], [90, 90, 108]], dtype=np.float64),
        'VoxSize': np.array([3, 3, 3], dtype=np.float64),
    })
    cfg['Smooth'].update({'Timing': 'OnResults', 'FWHM': np.array([6, 6, 6], dtype=np.float64)})
    cfg['CalALFF'].update({'AHighPass_LowCutoff': 0.01, 'ALowPass_HighCutoff': 0.08})
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    savemat(output, {'Cfg': cfg}, do_compression=True, long_field_names=True)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, default=Path('metadata/v3_cohort_inventory.json'))
    parser.add_argument('--base-config', type=Path, default=Path('configs/dpabi/dparsf_base.mat'))
    parser.add_argument('--config', type=Path, default=Path('configs/dpabi/v3_epi_template.mat'))
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts/v3_preprocessing_pilot'))
    parser.add_argument('--skip-auto-mask', action='store_true', help='Skip DPABI automatic brain mask generation')
    parser.add_argument('--staged-frames', type=int, default=STAGED_FRAMES)
    parser.add_argument('--discard-frames', type=int, default=4)
    parser.add_argument('--stage', action='store_true', help='Write nine derived scans and manifest')
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text(encoding='ascii'))
    selected = select_pilot_subjects(inventory)
    print(json.dumps([{'cohort': row['cohort'], 'subject_id': row['subject_id'],
                       'stage_id': row['stage_id']} for row in selected], sort_keys=True))
    if args.stage:
        stage_pilot(selected, args.output_dir, args.output_dir / 'pilot_manifest.json',
                    staged_frames=args.staged_frames, discard_frames=args.discard_frames)
        build_pilot_config(args.base_config, args.config, [row['stage_id'] for row in selected],
                           auto_mask=not args.skip_auto_mask,
                           staged_frames=args.staged_frames, discard_frames=args.discard_frames)
        print(f'UNAPPROVED CONFIG DRAFT: {args.config}. Validate masks and template in DPABI container before running.')


if __name__ == '__main__':
    main()
