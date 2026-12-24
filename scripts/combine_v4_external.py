"""Combine all label-blind UCLA batch features and fixed-QC audits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

LABEL_FIELDS = frozenset(('diagnosis', 'target', 'label', 'class', 'is_case'))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def combine_external(plan_path: Path, feature_dir: Path, output: Path) -> dict:
    plan = json.loads(plan_path.read_text(encoding='ascii'))
    subjects = {row['stage_id']: row for row in plan['subjects']}
    if len(subjects) != plan['subject_count']:
        raise ValueError('External plan has duplicate or missing subjects')
    all_rows = []
    all_audits = []
    fields = None
    hashes = []
    for batch in plan['batches']:
        name = batch['batch_id']
        feature = feature_dir / f'{name}.csv'
        qc_path = feature_dir / f'{name}.qc.json'
        if not feature.is_file() or not qc_path.is_file():
            raise FileNotFoundError(f'Missing external feature or QC: {name}')
        with feature.open(newline='', encoding='ascii') as stream:
            reader = csv.DictReader(stream)
            columns = list(reader.fieldnames or [])
            rows = list(reader)
        if LABEL_FIELDS.intersection(columns):
            raise ValueError(f'External feature header contains a label: {name}')
        if fields is None:
            fields = columns
        elif columns != fields:
            raise ValueError(f'External feature columns differ in {name}')
        qc = json.loads(qc_path.read_text(encoding='ascii'))
        audits = qc['records']
        if qc['role'] != 'external_test':
            raise ValueError('External QC role differs')
        if (len(audits) != len(batch['stage_ids']) or
                len(rows) != qc['eligible_count'] or
                len(audits) - len(rows) != qc['excluded_count']):
            raise ValueError(f'External batch count differs in {name}')
        if ([audit['stage_id'] for audit in audits] != batch['stage_ids'] or
                {row['stage_id'] for row in rows} !=
                {audit['stage_id'] for audit in audits if not audit['reasons']}):
            raise ValueError(f'External batch ID or eligibility differs in {name}')
        for row in rows:
            expected = subjects[row['stage_id']]
            if row['role'] != 'external_test':
                raise ValueError('External feature row contains a label or wrong role')
            if (row['source_sha256'] != expected['source_sha256'] or
                    row['staged_sha256'] != expected['staged_sha256']):
                raise ValueError('External source or staged hash differs')
        all_rows.extend(rows)
        all_audits.extend(audits)
        hashes.append({'batch_id': name, 'features_sha256': sha256(feature),
                       'qc_sha256': sha256(qc_path)})
    if (len(all_audits) != len(subjects) or
            {audit['stage_id'] for audit in all_audits} != set(subjects)):
        raise ValueError('External QC does not cover all planned IDs')
    if len({row['stage_id'] for row in all_rows}) != len(all_rows):
        raise ValueError('External features duplicate a subject')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='', encoding='ascii') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    result = {
        'planned': len(subjects), 'retained': len(all_rows),
        'excluded': len(subjects) - len(all_rows),
        'batch_hashes': hashes, 'plan_sha256': sha256(plan_path),
        'combined_sha256': sha256(output),
        'exclusions': [audit for audit in all_audits if audit['reasons']],
        'role': 'external_test',
    }
    output.with_suffix('.qc.json').write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=True) + '\n',
        encoding='ascii')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path,
                        default=Path('artifacts/v4_external_batches/development_manifest.json'))
    parser.add_argument('--feature-dir', type=Path,
                        default=Path('artifacts/v4_external_features'))
    parser.add_argument('--output', type=Path,
                        default=Path('artifacts/v4_external_features/external.csv'))
    args = parser.parse_args()
    result = combine_external(args.plan, args.feature_dir, args.output)
    print(json.dumps({key: result[key] for key in ('planned', 'retained', 'excluded')}))


if __name__ == '__main__':
    main()
