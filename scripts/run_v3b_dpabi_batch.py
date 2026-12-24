"""Run one isolated V3b 150/10 development batch using the checked GUI path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageChops

if __package__:
    from scripts import run_v3_dpabi_batches as runner
else:
    import run_v3_dpabi_batches as runner


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / 'artifacts' / 'v3b_preprocessing_pilot'
BATCHES = ROOT / 'artifacts' / 'v3b_development_batches'


def assert_v3b_config_filename(image: Image.Image) -> None:
    reference = Image.open(PILOT / 'gui_filename_entered.png').convert('RGB')
    box = (490, 575, 880, 598)
    difference = ImageChops.difference(image.crop(box), reference.crop(box)).getbbox()
    if difference and (difference[0] < 105 or difference[2] > 155):
        raise RuntimeError('MAT filename field differs from the checked /data path')


def assert_v3b_loaded_config(image: Image.Image) -> None:
    """Compare fixed GUI fields with the visually checked V3b pilot screen."""
    reference = Image.open(PILOT / 'gui_config_loaded.png').convert('RGB')
    for box in ((510, 275, 833, 296),   # /data working directory
                (800, 315, 850, 339),   # 150 source timepoints
                (800, 345, 850, 369),   # TR 2 seconds
                (491, 414, 531, 438)):  # discard 10 initial timepoints
        if ImageChops.difference(image.crop(box), reference.crop(box)).getbbox():
            raise RuntimeError('DPARSF did not load the checked 150-frame, 10-discard V3b config')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch_index', type=int)
    args = parser.parse_args()
    pilot = json.loads((PILOT / 'technical_completion.json').read_text(encoding='ascii'))
    if (pilot['status'] != 'technical_complete' or
            pilot['config_sha256'] != runner.sha256(PILOT / 'dpabi_config.mat')):
        raise ValueError('Checked V3b pilot config or completion record changed')
    plan = json.loads((BATCHES / 'development_manifest.json').read_text(encoding='ascii'))
    if plan['protocol'] != 'v3b_epi_150_stage_10_discard_140_analysis_tr2':
        raise ValueError('V3b development protocol differs')
    runner.BATCHES = BATCHES
    runner.assert_config_filename = assert_v3b_config_filename
    runner.assert_loaded_config = assert_v3b_loaded_config
    runner.run_batch(args.batch_index, container_prefix='dpabi-v3b-dev', port_base=5950)


if __name__ == '__main__':
    main()
