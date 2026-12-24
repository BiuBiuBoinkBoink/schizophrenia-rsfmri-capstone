import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from scripts.run_xai_smoke_test import run_smoke_test


def write_nifti(path: Path, volume: np.ndarray) -> None:
    data = np.asarray(volume, dtype="<f4")
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, *data.shape, 1, 1, 1, 1)
    struct.pack_into("<h", header, 70, 16)
    struct.pack_into("<h", header, 72, 32)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<f", header, 112, 1.0)
    header[344:348] = b"n+1\x00"
    with path.open("wb") as stream:
        stream.write(header)
        stream.write(data.tobytes(order="F"))


def test_run_smoke_test_writes_labelled_metrics_and_figures(tmp_path: Path) -> None:
    grid = np.indices((12, 13, 14), dtype=np.float32)
    volume = grid[0] + grid[1] * 0.5 + grid[2] * 0.25
    volume[:2] = 0
    nifti_path = tmp_path / "zALFFMap_TEST.nii"
    write_nifti(nifti_path, volume)
    output_dir = tmp_path / "results"

    metrics = run_smoke_test(
        real_zalff=nifti_path,
        subject="TEST",
        output_dir=output_dir,
        seed=42,
    )

    assert metrics["purpose"] == "engineering_smoke_test_only"
    assert metrics["clinical_interpretation_valid"] is False
    assert metrics["real_subject"] == "TEST"
    assert metrics["real_original_shape"] == [12, 13, 14]
    assert metrics["real_tensor_shape"] == [1, 1, 32, 32, 32]
    assert (output_dir / "xai_smoke_metrics.json").is_file()
    assert (output_dir / "synthetic_gradcam.png").is_file()
    assert (output_dir / "TEST_engineering_gradcam.png").is_file()
    saved = json.loads((output_dir / "xai_smoke_metrics.json").read_text())
    assert saved == metrics


def test_script_can_be_launched_directly_from_project_root() -> None:
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/run_xai_smoke_test.py", "--help"],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--real-zalff" in result.stdout
