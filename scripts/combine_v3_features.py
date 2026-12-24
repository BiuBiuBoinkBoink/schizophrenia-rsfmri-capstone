"""Combine checked V3 development feature batches and apply site/class gate."""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def combine_features(plan_path: Path, feature_dir: Path, output: Path) -> dict:
    plan = json.loads(Path(plan_path).read_text(encoding='ascii'))
    planned = {row['stage_id'] for row in plan['subjects']}
    if len(planned) != plan['subject_count']:
        raise ValueError('Duplicate or missing stage IDs in development plan')
    all_rows: list[dict[str, str]] = []
    all_audits: list[dict] = []
    fieldnames: list[str] | None = None
    hashes = []
    for batch in plan['batches']:
        name = batch['batch_id']
        if 'qc_path' in batch:
            qc_path = Path(batch['qc_path'])
            if not str(qc_path).endswith('.qc.json'):
                raise ValueError(f'Invalid QC path in {name}')
            path = Path(str(qc_path)[:-len('.qc.json')] + '.csv')
        else:
            path = Path(feature_dir) / f'{name}.csv'
            qc_path = path.with_suffix('.qc.json')
        if not path.is_file() or not qc_path.is_file():
            raise FileNotFoundError(f'Missing features or QC for {name}')
        with path.open(newline='', encoding='ascii') as stream:
            reader = csv.DictReader(stream)
            fields = list(reader.fieldnames or [])
            rows = list(reader)
        if fieldnames is None:
            fieldnames = fields
        elif fields != fieldnames:
            raise ValueError(f'Feature columns differ in {name}')
        qc = json.loads(qc_path.read_text(encoding='ascii'))
        audits = qc['records']
        if (len(audits) != batch.get('subject_count', len(batch['stage_ids'])) or
                len(rows) != qc['eligible_count'] or
                qc['excluded_count'] != len(audits) - len(rows)):
            raise ValueError(f'Batch count mismatch in {name}')
        if {a['stage_id'] for a in audits} != set(batch['stage_ids']):
            raise ValueError(f'Batch audit IDs differ in {name}')
        if {r['stage_id'] for r in rows} != {a['stage_id'] for a in audits if not a['reasons']}:
            raise ValueError(f'Batch feature/QC eligibility differs in {name}')
        all_rows.extend(rows)
        all_audits.extend(audits)
        hashes.append({'batch_id': name, 'features_sha256': sha256(path),
                       'qc_sha256': sha256(qc_path)})
    if {a['stage_id'] for a in all_audits} != planned or len(all_audits) != len(planned):
        raise ValueError('Combined audit does not cover all planned subjects uniquely')
    if len({r['stage_id'] for r in all_rows}) != len(all_rows):
        raise ValueError('Duplicate retained feature subject')
    if any(r['diagnosis'] not in ('schizophrenia', 'healthy_control') for r in all_rows):
        raise ValueError('Retained development row has no valid diagnosis')
    counts = collections.Counter((r['cohort'], r['diagnosis']) for r in all_rows)
    gate = all(counts[(site, label)] >= 20
               for site in ('cobre', 'ds001461')
               for label in ('schizophrenia', 'healthy_control'))
    result = {
        'planned': len(planned), 'retained': len(all_rows),
        'excluded': len(planned) - len(all_rows),
        'counts': {site: {label: counts[(site, label)]
                          for label in ('schizophrenia', 'healthy_control')}
                   for site in ('cobre', 'ds001461')},
        'minimum_20_per_site_class_pass': gate,
        'batch_hashes': hashes,
        'plan_sha256': sha256(Path(plan_path)),
        'exclusions': [a for a in all_audits if a['reasons']],
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='ascii') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    result['combined_sha256'] = sha256(output)
    output.with_suffix('.qc.json').write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=True) + '\n',
        encoding='ascii')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path,
                        default=Path('artifacts/v3_development_batches/development_manifest.json'))
    parser.add_argument('--feature-dir', type=Path, default=Path('artifacts/v3_features'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/v3_features/development.csv'))
    args = parser.parse_args()
    result = combine_features(args.plan, args.feature_dir, args.output)
    print(json.dumps({key: result[key] for key in
                      ('planned', 'retained', 'excluded', 'counts',
                       'minimum_20_per_site_class_pass')}, sort_keys=True))


if __name__ == '__main__':
    main()
