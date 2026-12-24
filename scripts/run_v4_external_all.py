"""Run remaining frozen, label-blind UCLA batches and combine their features."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

if __package__:
    from scripts.evaluate_v4_external import verified_freeze
else:
    from evaluate_v4_external import verified_freeze


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'artifacts/v4_external_batches/development_manifest.json'
FEATURES = ROOT / 'artifacts/v4_external_features'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=2)
    parser.add_argument('--stop', type=int, default=29)
    args = parser.parse_args()
    freeze = verified_freeze(ROOT / 'artifacts/v4_models/external_freeze.json')
    plan = json.loads(PLAN.read_text(encoding='ascii'))
    if (len(plan['batches']) != 29 or freeze['external_image_ids'] != 260 or
            not (1 <= args.start <= args.stop <= 29)):
        raise ValueError('Frozen UCLA batch range differs')
    for index in range(args.start, args.stop + 1):
        name = f'batch_{index:04d}'
        directory = ROOT / 'artifacts/v4_external_batches' / name
        feature = FEATURES / f'{name}.csv'
        qc = FEATURES / f'{name}.qc.json'
        if feature.exists() or qc.exists():
            if not feature.is_file() or not qc.is_file():
                raise RuntimeError(f'Partial external feature output: {name}')
            print(f'ALREADY_EXTRACTED {name}', flush=True)
            continue
        subprocess.run([sys.executable, str(ROOT / 'scripts/run_v4_external_batch.py'),
                        str(index)], cwd=ROOT, check=True)
        subprocess.run([
            sys.executable, str(ROOT / 'scripts/extract_v3_features.py'),
            '--manifest', str(directory / 'development_batch_manifest.json'),
            '--processed-root', str(directory), '--output', str(feature),
            '--role', 'external_test',
        ], cwd=ROOT, check=True)
        print(f'EXTRACTED {name}', flush=True)
    if args.stop == 29:
        subprocess.run([sys.executable, str(ROOT / 'scripts/combine_v4_external.py')],
                       cwd=ROOT, check=True)
        print('EXTERNAL_FEATURES_COMBINED', flush=True)


if __name__ == '__main__':
    main()
