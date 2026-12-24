"""Check the completed V3 DPABI pilot without reading diagnosis labels.

Run inside the DPABI container with the pilot workspace mounted at /data.
"""

import json
from pathlib import Path

import nibabel as nib
import numpy as np


ROOT = Path('/data')
EXPECTED_AFFINE = np.array([
    [-3.0, 0.0, 0.0, 90.0],
    [0.0, 3.0, 0.0, -126.0],
    [0.0, 0.0, 3.0, -72.0],
    [0.0, 0.0, 0.0, 1.0],
])


def checked_image(path: Path, shape: tuple[int, ...]) -> nib.Nifti1Image:
    if not path.is_file():
        raise RuntimeError(f'Missing image: {path}')
    image = nib.load(str(path))
    if image.shape != shape or not np.allclose(image.affine, EXPECTED_AFFINE, atol=1e-4):
        raise RuntimeError(f'Wrong geometry: {path} shape={image.shape} affine={image.affine}')
    return image


def main() -> None:
    manifest = json.loads((ROOT / 'pilot_manifest.json').read_text(encoding='ascii'))
    subjects = manifest['subjects']
    if len(subjects) != 9 or len({row['stage_id'] for row in subjects}) != 9:
        raise RuntimeError('Expected nine unique pilot subjects')
    if any('diagnosis' in row or 'target' in row for row in subjects):
        raise RuntimeError('Pilot manifest unexpectedly contains labels')

    masks = {}
    for name, file_name in (
        ('brain', 'AllResampled_BrainMask_05_91x109x91.nii'),
        ('white_matter', 'AllResampled_WhiteMask_09_91x109x91.nii'),
        ('csf', 'AllResampled_CsfMask_07_91x109x91.nii'),
    ):
        image = checked_image(ROOT / 'Masks' / file_name, (61, 73, 61))
        data = np.asarray(image.dataobj)
        if not np.isfinite(data).all():
            raise RuntimeError(f'Nonfinite mask: {name}')
        masks[name] = data > 0
        if masks[name].sum() < 100:
            raise RuntimeError(f'Nearly empty mask: {name}')
    if not (masks['white_matter'] & masks['brain']).any():
        raise RuntimeError('White matter mask misses brain mask')
    if not (masks['csf'] & masks['brain']).any():
        raise RuntimeError('CSF mask misses brain mask')

    records = []
    for row in subjects:
        subject = row['stage_id']
        volume = checked_image(
            ROOT / 'FunImgRWDC' / subject / 'CovRegressed_4DVolume.nii',
            (61, 73, 61, 140),
        )
        data = np.asarray(volume.dataobj)
        if not np.isfinite(data).all():
            raise RuntimeError(f'Nonfinite 4D image: {subject}')
        brain_std = np.std(data[masks['brain']], axis=1)
        changing_fraction = float(np.mean(brain_std > 1e-6))
        if changing_fraction < 0.5:
            raise RuntimeError(f'Low temporal signal coverage: {subject} {changing_fraction}')
        del data

        map_image = checked_image(
            ROOT / 'Results' / 'ALFF_FunImgRWDC' / f'zALFFMap_{subject}.nii',
            (61, 73, 61),
        )
        zmap = np.asarray(map_image.dataobj)
        if not np.isfinite(zmap).all():
            raise RuntimeError(f'Nonfinite zALFF: {subject}')
        zmap_fraction = float(np.mean(np.abs(zmap[masks['brain']]) > 1e-6))
        if zmap_fraction < 0.5:
            raise RuntimeError(f'Sparse zALFF map: {subject} {zmap_fraction}')

        cov_root = ROOT / 'FunImgRWDCovs'
        roi = np.atleast_2d(np.loadtxt(cov_root / f'ROISignals_{subject}.txt'))
        cov = np.atleast_2d(np.loadtxt(cov_root / f'Covariables{subject}.txt'))
        if roi.shape != (140, 2) or cov.shape[0] != 140 or cov.shape[1] < 27:
            raise RuntimeError(f'Wrong nuisance shape: {subject} roi={roi.shape} cov={cov.shape}')
        if not np.isfinite(roi).all() or not np.isfinite(cov).all():
            raise RuntimeError(f'Nonfinite nuisance signal: {subject}')
        if np.any(np.std(roi, axis=0) <= 1e-6):
            raise RuntimeError(f'Flat WM or CSF nuisance signal: {subject}')
        residual_degrees_of_freedom = int(140 - np.linalg.matrix_rank(cov))

        motion_root = ROOT / 'RealignParameter' / subject
        fd = np.loadtxt(motion_root / f'FD_Power_{subject}.txt')
        rp = np.loadtxt(motion_root / f'rp_{subject}_rest.txt')
        if fd.shape != (140,) or rp.shape != (140, 6):
            raise RuntimeError(f'Wrong motion shape: {subject}')
        if not np.isfinite(fd).all() or not np.isfinite(rp).all():
            raise RuntimeError(f'Nonfinite motion: {subject}')
        max_translation_mm = float(np.max(np.abs(rp[:, :3])))
        max_rotation_degrees = float(np.max(np.abs(np.rad2deg(rp[:, 3:]))))
        high_fd_fraction = float(np.mean(fd > 0.5))
        quality_pass = (
            max_translation_mm <= 3
            and max_rotation_degrees <= 3
            and high_fd_fraction <= 0.2
            and residual_degrees_of_freedom >= 50
        )
        records.append({
            'subject_id': subject,
            'cohort': row['cohort'],
            'brain_temporal_signal_fraction': changing_fraction,
            'zALFF_nonzero_brain_fraction': zmap_fraction,
            'nuisance_columns': int(cov.shape[1]),
            'residual_degrees_of_freedom': residual_degrees_of_freedom,
            'max_fd_power_mm': float(np.max(fd)),
            'fd_over_0_5_count': int(np.sum(fd > 0.5)),
            'fd_over_0_5_fraction': high_fd_fraction,
            'max_translation_mm': max_translation_mm,
            'max_rotation_degrees': max_rotation_degrees,
            'motion_3mm_3deg_pass': max_translation_mm <= 3 and max_rotation_degrees <= 3,
            'quality_pass': quality_pass,
        })

    result = {
        'status': 'numeric_qc_complete',
        'subjects': len(records),
        'all_motion_3mm_3deg_pass': all(r['motion_3mm_3deg_pass'] for r in records),
        'quality_pass_count': sum(r['quality_pass'] for r in records),
        'mask_voxels': {name: int(mask.sum()) for name, mask in masks.items()},
        'records': records,
    }
    output = ROOT / 'pilot_numeric_qc.json'
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='ascii')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
