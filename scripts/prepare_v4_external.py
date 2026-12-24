"""Stage the frozen image-only UCLA cohort in checked 150/10 DPABI batches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from scripts.stage_v3_bids import build_pilot_config, stage_pilot
else:
    from stage_v3_bids import build_pilot_config, stage_pilot


LABEL_FIELDS = frozenset(('diagnosis', 'target', 'label', 'class', 'is_case'))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_ids(path: Path) -> list[str]:
    with path.open(newline='', encoding='ascii') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['subject_id']:
            raise ValueError('Expected image-only subject_id manifest')
        ids = [row['subject_id'] for row in reader]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('External ID manifest is empty or duplicated')
    return ids


def select_external(inventory: dict, fixed_ids: list[str]) -> list[dict]:
    rows = [row for row in inventory['subjects']
            if row['cohort'] == 'ds000030' and row['eligibility'] == 'eligible']
    ids = [row['subject_id'] for row in rows]
    if (len(ids) != len(set(ids)) or len(fixed_ids) != len(set(fixed_ids))
            or set(ids) != set(fixed_ids)):
        raise ValueError('External eligible IDs differ from fixed IDs')
    selected = []
    for row in sorted(rows, key=lambda item: item['subject_id']):
        if any(key in row for key in LABEL_FIELDS):
            raise ValueError('External inventory contains a label')
        if row['role'] != 'external_test':
            raise ValueError('External role changed')
        bold = row['source_paths']['bold']
        t1 = row['source_paths']['t1']
        source_hash = row['source_sha256']['bold']
        if (len(bold) != 1 or len(t1) != 1 or len(source_hash) != 64
                or row['frames'] < 150
                or not math.isclose(row['tr_seconds'], 2.0, abs_tol=0.0001)):
            raise ValueError('External image protocol differs')
        selected.append({
            'cohort': 'ds000030', 'role': 'external_test',
            'subject_id': row['subject_id'],
            'stage_id': f"ds000030_{row['subject_id']}",
            'scanner': row['scanner'],
            'source_bold': bold[0], 'source_sha256': source_hash,
            'source_frames': row['frames'], 'tr_seconds': row['tr_seconds'],
        })
    return selected


def prepare(inventory_path: Path, ids_path: Path, base_config: Path,
            output_root: Path, *, stage: bool = False) -> dict:
    inventory = json.loads(inventory_path.read_text(encoding='ascii'))
    selected = select_external(inventory, read_ids(ids_path))
    if len(selected) != 260:
        raise ValueError(f'Expected 260 image-only external IDs, got {len(selected)}')
    development_hashes = {
        row['source_sha256']['bold'] for row in inventory['subjects']
        if row['role'] == 'development' and row['eligibility'] == 'eligible'
    }
    if any(row['source_sha256'] in development_hashes for row in selected):
        raise ValueError('External source BOLD overlaps development')
    groups = [selected[start:start + 9] for start in range(0, len(selected), 9)]
    plan = {
        'protocol': 'v4_external_epi_150_stage_10_discard_140_analysis_tr2',
        'inventory_sha256': sha256(inventory_path),
        'external_ids_sha256': sha256(ids_path),
        'base_config_sha256': sha256(base_config),
        'subject_count': len(selected), 'batch_size': 9,
        'batches': [{'batch_id': f'batch_{index:04d}',
                     'subject_count': len(group),
                     'stage_ids': [row['stage_id'] for row in group]}
                    for index, group in enumerate(groups, 1)],
    }
    if not stage:
        return plan
    if output_root.exists():
        raise FileExistsError(output_root)
    if output_root.resolve().drive.upper() == 'E:':
        raise ValueError('Derived output must not be written on E:')
    output_root.mkdir(parents=True)
    records = []
    for batch, group in zip(plan['batches'], groups):
        directory = output_root / batch['batch_id']
        manifest = directory / 'development_batch_manifest.json'
        config = directory / 'dpabi_config.mat'
        staged = stage_pilot(group, directory, manifest,
                             staged_frames=150, discard_frames=10)
        scanner = {row['stage_id']: row['scanner'] for row in group}
        for row in staged['subjects']:
            row['scanner'] = scanner[row['stage_id']]
        manifest.write_text(json.dumps(staged, indent=2, sort_keys=True,
                                       ensure_ascii=True) + '\n', encoding='ascii')
        build_pilot_config(base_config, config, batch['stage_ids'],
                           auto_mask=False, staged_frames=150,
                           discard_frames=10)
        batch['manifest_sha256'] = sha256(manifest)
        batch['config_sha256'] = sha256(config)
        records.extend({**row, 'batch_id': batch['batch_id']}
                       for row in staged['subjects'])
    plan['subjects'] = records
    (output_root / 'development_manifest.json').write_text(
        json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=True) + '\n',
        encoding='ascii')
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path,
                        default=Path('metadata/v4_cohort_inventory.json'))
    parser.add_argument('--external-ids', type=Path,
                        default=Path('metadata/v4_external_test_ids.csv'))
    parser.add_argument('--base-config', type=Path,
                        default=Path('configs/dpabi/dparsf_base.mat'))
    parser.add_argument('--output-root', type=Path,
                        default=Path('artifacts/v4_external_batches'))
    parser.add_argument('--stage', action='store_true')
    args = parser.parse_args()
    result = prepare(args.inventory, args.external_ids, args.base_config,
                     args.output_root, stage=args.stage)
    print(json.dumps({'subjects': result['subject_count'],
                      'batches': len(result['batches']), 'staged': args.stage}))


if __name__ == '__main__':
    main()
