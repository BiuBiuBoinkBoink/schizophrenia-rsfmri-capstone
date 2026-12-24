"""Process prepared V3 development batches sequentially and extract features.

This uses only COBRE and ds001461. UCLA labels and data are not read here.
Stop on the first preprocessing, geometry, feature, or QC inconsistency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
BATCHES = ROOT / 'artifacts' / 'v3_development_batches'
FEATURES = ROOT / 'artifacts' / 'v3_features'
INVENTORY = ROOT / 'metadata' / 'v3_cohort_inventory.json'
SMOKING = Path('E:/MRI data/raw/ds001461/participants.tsv')


def run_range(start: int, end: int) -> None:
    plan = json.loads((BATCHES / 'development_manifest.json').read_text(encoding='ascii'))
    if not (1 <= start <= end <= len(plan['batches'])):
        raise ValueError(f'Expected a batch range within 1..{len(plan["batches"])}')
    if not SMOKING.is_file():
        raise FileNotFoundError(f'Missing development smoking TSV: {SMOKING}')
    FEATURES.mkdir(parents=True, exist_ok=True)
    for index in range(start, end + 1):
        name = plan['batches'][index - 1]['batch_id']
        root = BATCHES / name
        output = FEATURES / f'{name}.csv'
        qc = output.with_suffix('.qc.json')
        print(f'BEGIN {name}', flush=True)
        subprocess.run([sys.executable, str(ROOT / 'scripts' / 'run_v3_dpabi_batches.py'),
                        str(index)], cwd=ROOT, check=True)
        if output.exists() or qc.exists():
            if output.is_file() and qc.is_file():
                print(f'FEATURES_ALREADY_EXIST {name}', flush=True)
                continue
            raise RuntimeError(f'Partial feature output exists for {name}')
        subprocess.run([
            sys.executable, str(ROOT / 'scripts' / 'extract_v3_features.py'),
            '--manifest', str(root / 'development_batch_manifest.json'),
            '--processed-root', str(root), '--output', str(output),
            '--development-inventory', str(INVENTORY),
            '--smoking-tsv', str(SMOKING),
        ], cwd=ROOT, check=True)
        print(f'FEATURES_COMPLETE {name}', flush=True)
    if end == len(plan['batches']):
        subprocess.run([sys.executable, str(ROOT / 'scripts' / 'combine_v3_features.py')],
                       cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--end', type=int, required=True)
    args = parser.parse_args()
    run_range(args.start, args.end)


if __name__ == '__main__':
    main()
