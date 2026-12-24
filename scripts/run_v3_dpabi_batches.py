"""Run prepared V3 DPABI development batches through the checked GUI route.

One Docker container is used per batch and stopped after verified completion.
This script never reads development or external diagnosis labels. It refuses
partial outputs and a changed batch config. Run one batch at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from PIL import Image, ImageChops

if __package__:
    from scripts.vnc_rfb_client import KEYSYMS, RfbClient
else:
    from vnc_rfb_client import KEYSYMS, RfbClient


ROOT = Path(__file__).resolve().parents[1]
BATCHES = ROOT / 'artifacts' / 'v3_development_batches'
STARTUP_TIMEOUT = 360
PROCESS_TIMEOUT = 1800


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def docker(*args: str) -> str:
    result = subprocess.run(['docker', *args], check=True, text=True,
                            capture_output=True)
    return result.stdout.strip()


def expected_batch(index: int) -> tuple[Path, dict]:
    plan = json.loads((BATCHES / 'development_manifest.json').read_text(encoding='ascii'))
    if index < 1 or index > len(plan['batches']):
        raise ValueError(f'Batch index must be 1 through {len(plan["batches"])}')
    batch = plan['batches'][index - 1]
    directory = BATCHES / batch['batch_id']
    if sha256(directory / 'dpabi_config.mat') != batch['config_sha256']:
        raise ValueError(f'Batch config hash changed: {batch["batch_id"]}')
    if sha256(directory / 'development_batch_manifest.json') != batch['manifest_sha256']:
        raise ValueError(f'Batch manifest hash changed: {batch["batch_id"]}')
    staged = json.loads((directory / 'development_batch_manifest.json').read_text(encoding='ascii'))
    if [r['stage_id'] for r in staged['subjects']] != batch['stage_ids']:
        raise ValueError(f'Staged subject IDs differ: {batch["batch_id"]}')
    if not all(Path(r['staged_bold']).is_file() for r in staged['subjects']):
        raise ValueError(f'Missing staged scan: {batch["batch_id"]}')
    return directory, batch


def outputs_complete(directory: Path, batch: dict) -> bool:
    log = directory / 'dpabi_gui.log'
    if not log.is_file() or 'Congratulations, the running of DPARSFA is done' not in log.read_text(errors='replace'):
        return False
    for subject in batch['stage_ids']:
        if not (directory / 'FunImgRWDC' / subject / 'CovRegressed_4DVolume.nii').is_file():
            return False
        if not (directory / 'Results' / 'ALFF_FunImgRWDC' / f'zALFFMap_{subject}.nii').is_file():
            return False
    return True


def wait_for_screen(port: int, predicate, timeout: int) -> RfbClient:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            client = RfbClient('127.0.0.1', port, timeout=10)
            image = client.screenshot()
            if (sum(image.getpixel((385, 345))) > 500
                    and sum(image.getpixel((700, 260))) < 100):
                # DPABI shows update and citation notices before its main menu.
                y = 367 if sum(image.getpixel((375, 330))) > 500 else 390
                client.click(639, y)
                client.close()
                time.sleep(3)
                continue
            if predicate(image):
                return client
            client.close()
        except (ConnectionError, OSError, RuntimeError):
            pass
        time.sleep(3)
    raise TimeoutError('DPABI screen did not reach the expected state')


def assert_loaded_config(image: Image.Image) -> None:
    """Fail closed unless fixed TR and frame fields match the checked GUI."""
    reference = Image.open(BATCHES / 'batch_0001' / 'gui_config_loaded_2.png').convert('RGB')
    for box in ((510, 275, 833, 296), (800, 315, 850, 339), (800, 345, 850, 369)):
        if ImageChops.difference(image.crop(box), reference.crop(box)).getbbox():
            raise RuntimeError('DPARSF did not load the checked 144-frame, TR=2 config')


def assert_config_filename(image: Image.Image) -> None:
    reference = Image.open(BATCHES / 'batch_0001' / 'gui_config_loaded.png').convert('RGB')
    box = (490, 575, 880, 598)
    difference = ImageChops.difference(image.crop(box), reference.crop(box)).getbbox()
    # The mouse pointer and text caret can differ over the middle of the field.
    if difference and (difference[0] < 105 or difference[2] > 155):
        raise RuntimeError('MAT filename field differs from the checked /data path')


def run_batch(index: int, *, container_prefix: str = 'dpabi-v3-dev',
              port_base: int = 5934) -> None:
    directory, batch = expected_batch(index)
    if outputs_complete(directory, batch):
        print(f'ALREADY_COMPLETE {batch["batch_id"]}', flush=True)
        return
    if (directory / 'dpabi_gui.log').exists() or (directory / 'FunImgR').exists():
        raise RuntimeError(f'Partial batch exists; inspect it before rerunning: {directory}')
    port = port_base + index
    existing = set(docker('ps', '-a', '--format', '{{.Names}}').splitlines())
    base_name = f'{container_prefix}-{batch["batch_id"]}'
    container = base_name
    attempt = 2
    while container in existing:
        container = f'{base_name}-attempt{attempt}'
        attempt += 1
    docker('run', '-d', '--name', container,
           '-p', f'127.0.0.1:{port}:{port}',
           '-v', f'{directory.resolve()}:/data',
           'cgyan/dpabi:latest', 'bash', '-lc',
           f'Xvfb :101 -screen 0 1280x1024x24 -ac -nolisten tcp > /data/xvfb.log 2>&1 & '
           f'sleep 2; x11vnc -display :101 -forever -shared -nopw -rfbport {port}')
    try:
        docker('exec', '-d', '-e', 'DISPLAY=:101', container, 'bash', '-lc',
               'cd /opt/DPABI/DPABI_StandAlone && '
               './run_DPABI_StandAlone.sh /opt/mcr/R2024b > /data/dpabi_gui.log 2>&1')
        client = wait_for_screen(port, lambda im: sum(im.getpixel((700, 260))) > 500,
                                 STARTUP_TIMEOUT)
        try:
            client.click(690, 262)
            time.sleep(20)
            client.click(690, 256)
            time.sleep(20)
            if sum(client.screenshot().getpixel((300, 216))) < 500:
                raise RuntimeError('DPARSF advanced panel did not open')
            client.click(540, 863)
            time.sleep(6)
            client.click(600, 587)
            time.sleep(1)
            client.hotkey([KEYSYMS['ctrl'], ord('a')])
            client.type_text('/data/dpabi_config.mat', delay=0.12)
            time.sleep(2)
            entered = client.screenshot()
            entered.save(directory / 'gui_filename_entered.png')
            assert_config_filename(entered)
            client.click(761, 653)
            time.sleep(6)
            loaded = client.screenshot()
            loaded.save(directory / 'gui_config_loaded.png')
            assert_loaded_config(loaded)
            client.click(808, 863)
            time.sleep(2)
            client.screenshot().save(directory / 'gui_run_initial.png')
        finally:
            client.close()
        print(f'STARTED {batch["batch_id"]}', flush=True)
        deadline = time.monotonic() + PROCESS_TIMEOUT
        while time.monotonic() < deadline:
            if outputs_complete(directory, batch):
                record = {
                    'batch_id': batch['batch_id'], 'stage_ids': batch['stage_ids'],
                    'config_sha256': batch['config_sha256'],
                    'manifest_sha256': batch['manifest_sha256'],
                    'dpabi_log_sha256': sha256(directory / 'dpabi_gui.log'),
                    'container_name': container,
                    'status': 'technical_complete',
                }
                (directory / 'technical_completion.json').write_text(
                    json.dumps(record, indent=2, sort_keys=True) + '\n', encoding='ascii')
                print(f'COMPLETE {batch["batch_id"]}', flush=True)
                return
            log = directory / 'dpabi_gui.log'
            if log.is_file():
                tail = log.read_text(errors='replace')[-2000:]
                if 'Error using ' in tail or 'Error in ' in tail:
                    raise RuntimeError(f'DPABI reported an error in {log}')
            time.sleep(10)
        raise TimeoutError(f'DPABI did not complete within {PROCESS_TIMEOUT}s: {batch["batch_id"]}')
    finally:
        docker('stop', container)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch_index', type=int)
    args = parser.parse_args()
    run_batch(args.batch_index)


if __name__ == '__main__':
    main()
