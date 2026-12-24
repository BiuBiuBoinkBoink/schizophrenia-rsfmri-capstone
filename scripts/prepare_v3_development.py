"""Prepare label-free V3 development scans in isolated DPABI batches.

Dry-run by default. --stage writes cropped copies and one config per batch.
The raw cohort inventory is read but never changed. UCLA scans are excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from scripts.stage_v3_bids import build_pilot_config, stage_pilot
else:
    from stage_v3_bids import build_pilot_config, stage_pilot


DEVELOPMENT_COHORTS = ('cobre', 'ds001461')
MAX_BATCH_SIZE = 9


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def select_development_subjects(inventory: dict, staged_frames: int = 144) -> list[dict]:
    """Select eligible development images without carrying diagnoses forward."""
    selected = []
    seen = set()
    for row in inventory['subjects']:
        cohort = row['cohort']
        if cohort not in DEVELOPMENT_COHORTS:
            if cohort == 'ds000030' and row['role'] != 'external_test':
                raise ValueError('UCLA role changed unexpectedly')
            continue
        if row['role'] != 'development':
            raise ValueError(f'Wrong development role: {cohort}:{row["subject_id"]}')
        if row['eligibility'] != 'eligible':
            continue
        subject_id = row['subject_id']
        stage_id = f'{cohort}_{subject_id}'
        if stage_id in seen:
            raise ValueError(f'duplicate development scan: {stage_id}')
        seen.add(stage_id)
        bold = row['source_paths']['bold']
        sha = row['source_sha256']['bold']
        if len(bold) != 1 or not isinstance(sha, str) or len(sha) != 64:
            raise ValueError(f'Missing unique hashed BOLD: {stage_id}')
        if row['frames'] < staged_frames or not math.isclose(row['tr_seconds'], 2.0, abs_tol=0.0001):
            raise ValueError(f'Invalid common scan protocol: {stage_id}')
        selected.append({
            'cohort': cohort,
            'role': 'development',
            'subject_id': subject_id,
            'stage_id': stage_id,
            'source_bold': bold[0],
            'source_sha256': sha,
            'source_frames': row['frames'],
            'tr_seconds': row['tr_seconds'],
        })
    if not selected:
        raise ValueError('No eligible development scans')
    return sorted(selected, key=lambda row: (DEVELOPMENT_COHORTS.index(row['cohort']), row['subject_id']))


def plan_development_batches(inventory: dict, batch_size: int = MAX_BATCH_SIZE,
                             staged_frames: int = 144) -> list[list[dict]]:
    if batch_size < 1 or batch_size > MAX_BATCH_SIZE:
        raise ValueError(f'batch_size must be 1 through {MAX_BATCH_SIZE}')
    subjects = select_development_subjects(inventory, staged_frames=staged_frames)
    return [subjects[start:start + batch_size]
            for start in range(0, len(subjects), batch_size)]


def prepare_development(
    inventory_path: Path,
    base_config: Path,
    output_root: Path,
    *,
    batch_size: int = MAX_BATCH_SIZE,
    staged_frames: int = 144,
    discard_frames: int = 4,
    stage: bool = False,
) -> dict:
    """Create an immutable batch layout; never overwrite an existing output root."""
    inventory_path = Path(inventory_path)
    base_config = Path(base_config)
    output_root = Path(output_root)
    inventory = json.loads(inventory_path.read_text(encoding='ascii'))
    if (staged_frames, discard_frames) not in ((144, 4), (150, 10)):
        raise ValueError('Only locked V3 and V3b frame protocols are supported')
    planned = plan_development_batches(inventory, batch_size, staged_frames=staged_frames)
    batches = []
    for index, group in enumerate(planned, 1):
        batches.append({
            'batch_id': f'batch_{index:04d}',
            'subject_count': len(group),
            'stage_ids': [row['stage_id'] for row in group],
        })
    result = {
        'protocol': (f'{"v3b" if staged_frames == 150 else "v3"}_epi_'
                     f'{staged_frames}_stage_{discard_frames}_discard_140_analysis_tr2'),
        'cohorts': list(DEVELOPMENT_COHORTS),
        'subject_count': sum(batch['subject_count'] for batch in batches),
        'batch_size': batch_size,
        'batches': batches,
    }
    if not stage:
        return result
    if output_root.exists():
        raise FileExistsError(f'Development output root already exists: {output_root}')
    if output_root.resolve().drive.upper() == 'E:':
        raise ValueError('Derived output must not be written on E:')
    if not base_config.is_file():
        raise FileNotFoundError(base_config)
    output_root.mkdir(parents=True)
    records = []
    for batch, group in zip(batches, planned):
        batch_root = output_root / batch['batch_id']
        batch_manifest = batch_root / 'development_batch_manifest.json'
        batch_config = batch_root / 'dpabi_config.mat'
        staged = stage_pilot(group, batch_root, batch_manifest,
                             staged_frames=staged_frames,
                             discard_frames=discard_frames)
        build_pilot_config(
            base_config,
            batch_config,
            [row['stage_id'] for row in group],
            auto_mask=False,
            staged_frames=staged_frames,
            discard_frames=discard_frames,
        )
        batch['manifest_sha256'] = _sha256(batch_manifest)
        batch['config_sha256'] = _sha256(batch_config)
        for row in staged['subjects']:
            records.append({**row, 'batch_id': batch['batch_id']})
    result.update({
        'inventory_sha256': _sha256(inventory_path),
        'base_config_sha256': _sha256(base_config),
        'subjects': records,
    })
    manifest = output_root / 'development_manifest.json'
    partial = manifest.with_suffix('.json.part')
    partial.write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=True) + '\n',
        encoding='ascii',
    )
    partial.replace(manifest)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, default=Path('metadata/v3_cohort_inventory.json'))
    parser.add_argument('--base-config', type=Path, default=Path('configs/dpabi/dparsf_base.mat'))
    parser.add_argument('--output-root', type=Path, default=Path('artifacts/v3_development_batches'))
    parser.add_argument('--batch-size', type=int, default=MAX_BATCH_SIZE)
    parser.add_argument('--staged-frames', type=int, default=144)
    parser.add_argument('--discard-frames', type=int, default=4)
    parser.add_argument('--stage', action='store_true', help='Write staged images and DPABI batch configs')
    args = parser.parse_args()
    result = prepare_development(
        args.inventory, args.base_config, args.output_root,
        batch_size=args.batch_size, staged_frames=args.staged_frames,
        discard_frames=args.discard_frames, stage=args.stage,
    )
    print(json.dumps({key: value for key, value in result.items() if key != 'subjects'},
                     indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
