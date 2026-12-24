"""Apply the fixed site/class sample gate to complete or partial V3 QC logs."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path


SITES = ('cobre', 'ds001461')
LABELS = ('schizophrenia', 'healthy_control')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_feasibility(inventory_path: Path, plan_path: Path,
                      qc_paths: list[Path], minimum: int = 20) -> dict:
    inventory = json.loads(inventory_path.read_text(encoding='ascii'))
    plan = json.loads(plan_path.read_text(encoding='ascii'))
    mapping = {}
    for subject in inventory['subjects']:
        if subject['role'] != 'development' or subject['eligibility'] != 'eligible':
            continue
        stage_id = f"{subject['cohort']}_{subject['subject_id']}"
        if stage_id in mapping:
            raise ValueError('Duplicate development subject in inventory')
        if subject['cohort'] not in SITES or subject['diagnosis'] not in LABELS:
            raise ValueError('Unexpected development cohort or diagnosis')
        mapping[stage_id] = subject
    planned_ids = [subject['stage_id'] for subject in plan['subjects']]
    if set(planned_ids) != set(mapping) or len(planned_ids) != len(mapping):
        raise ValueError('Development inventory differs from planned subject IDs')
    if len(qc_paths) > len(plan['batches']):
        raise ValueError('More QC files than planned batches')
    processed = set()
    excluded = set()
    hashes = []
    for index, path in enumerate(qc_paths):
        path = Path(path)
        batch = plan['batches'][index]
        qc = json.loads(path.read_text(encoding='ascii'))
        records = qc['records']
        ids = [record['stage_id'] for record in records]
        if set(ids) != set(batch['stage_ids']) or len(ids) != len(batch['stage_ids']):
            raise ValueError(f'QC subjects differ from planned {batch["batch_id"]}')
        if processed.intersection(ids):
            raise ValueError('A development participant appears in multiple QC batches')
        processed.update(ids)
        bad = {record['stage_id'] for record in records if record['reasons']}
        excluded.update(bad)
        if (len(bad) != qc['excluded_count'] or
                len(records) - len(bad) != qc['eligible_count']):
            raise ValueError('QC record counts differ from reason lists')
        hashes.append({'batch_id': batch['batch_id'], 'qc_sha256': sha256(path)})
    totals = collections.Counter((value['cohort'], value['diagnosis'])
                                 for value in mapping.values())
    processed_counts = collections.Counter(
        (mapping[stage_id]['cohort'], mapping[stage_id]['diagnosis'])
        for stage_id in processed)
    excluded_counts = collections.Counter(
        (mapping[stage_id]['cohort'], mapping[stage_id]['diagnosis'])
        for stage_id in excluded)
    counts = {}
    blocking = []
    for site in SITES:
        counts[site] = {}
        for label in LABELS:
            key = site, label
            total = totals[key]
            bad = excluded_counts[key]
            done = processed_counts[key]
            cell = {
                'total': total, 'processed': done, 'retained_so_far': done - bad,
                'excluded': bad, 'unprocessed': total - done,
                'maximum_final': total - bad,
            }
            counts[site][label] = cell
            if cell['maximum_final'] < minimum:
                blocking.append({'cohort': site, 'diagnosis': label,
                                 'maximum_final': cell['maximum_final']})
    complete = len(processed) == len(mapping)
    status = ('provably_infeasible_partial_run' if blocking and not complete else
              'infeasible_complete_run' if blocking else
              'gate_pass' if complete else 'provisionally_possible')
    return {
        'status': status, 'minimum_per_site_class': minimum,
        'planned_subjects': len(mapping), 'processed_subjects': len(processed),
        'counts': counts, 'blocking_cells': blocking,
        'inventory_sha256': sha256(inventory_path),
        'plan_sha256': sha256(plan_path), 'batch_qc_hashes': hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path,
                        default=Path('metadata/v3_cohort_inventory.json'))
    parser.add_argument('--plan', type=Path,
                        default=Path('artifacts/v3_development_batches/development_manifest.json'))
    parser.add_argument('--qc-dir', type=Path, default=Path('artifacts/v3_features'))
    parser.add_argument('--through-batch', type=int, required=True)
    parser.add_argument('--output', type=Path,
                        default=Path('artifacts/v3_features/feasibility_gate.json'))
    args = parser.parse_args()
    paths = [args.qc_dir / f'batch_{index:04d}.qc.json'
             for index in range(1, args.through_batch + 1)]
    result = check_feasibility(args.inventory, args.plan, paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n',
                           encoding='ascii')
    print(json.dumps({'status': result['status'],
                      'processed_subjects': result['processed_subjects'],
                      'blocking_cells': result['blocking_cells']}, sort_keys=True))


if __name__ == '__main__':
    main()
