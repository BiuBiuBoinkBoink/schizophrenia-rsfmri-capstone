"""Run one label-blind V4 UCLA batch with the checked V3b DPABI GUI config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from scripts import run_v3_dpabi_batches as runner
    from scripts.run_v3b_dpabi_batch import (
        PILOT, assert_v3b_config_filename, assert_v3b_loaded_config,
    )
else:
    import run_v3_dpabi_batches as runner
    from run_v3b_dpabi_batch import (
        PILOT, assert_v3b_config_filename, assert_v3b_loaded_config,
    )


ROOT = Path(__file__).resolve().parents[1]
BATCHES = ROOT / 'artifacts' / 'v4_external_batches'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch_index', type=int)
    args = parser.parse_args()
    pilot = json.loads((PILOT / 'technical_completion.json').read_text(encoding='ascii'))
    if (pilot['status'] != 'technical_complete' or
            pilot['config_sha256'] != runner.sha256(PILOT / 'dpabi_config.mat')):
        raise ValueError('Checked 150/10 pilot config changed')
    plan = json.loads((BATCHES / 'development_manifest.json').read_text(encoding='ascii'))
    if plan['protocol'] != 'v4_external_epi_150_stage_10_discard_140_analysis_tr2':
        raise ValueError('External image protocol differs')
    if (plan['inventory_sha256'] != runner.sha256(ROOT / 'metadata/v4_cohort_inventory.json')
            or plan['external_ids_sha256'] != runner.sha256(ROOT / 'metadata/v4_external_test_ids.csv')):
        raise ValueError('Frozen image-only external inventory changed')
    if any('diagnosis' in row or row['role'] != 'external_test'
           for row in plan['subjects']):
        raise ValueError('External staging contains a diagnosis or wrong role')
    runner.BATCHES = BATCHES
    runner.assert_config_filename = assert_v3b_config_filename
    runner.assert_loaded_config = assert_v3b_loaded_config
    runner.run_batch(args.batch_index, container_prefix='dpabi-v4-external',
                     port_base=6100)


if __name__ == '__main__':
    main()
