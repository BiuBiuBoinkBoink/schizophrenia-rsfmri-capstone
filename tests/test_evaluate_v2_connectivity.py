"""Checks for scan orientation and independent connectivity features."""

import importlib
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest


def implementation():
    try:
        return importlib.import_module("scripts.evaluate_v2_connectivity")
    except ModuleNotFoundError:
        pytest.fail("Connectivity implementation is missing")


def write_nifti(path: Path, volume: np.ndarray, affine: np.ndarray) -> None:
    data = np.asarray(volume, dtype="<f4")
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    dims = [data.ndim, *data.shape] + [1] * (7 - data.ndim)
    struct.pack_into("<8h", header, 40, *dims)
    struct.pack_into("<h", header, 70, 16)
    struct.pack_into("<h", header, 72, 32)
    struct.pack_into("<8f", header, 76, 1.0, 3.0, 3.0, 3.0, 2.0, 0.0, 0.0, 0.0)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<f", header, 112, 1.0)
    struct.pack_into("<h", header, 254, 1)
    for offset, row in zip((280, 296, 312), affine[:3], strict=True):
        struct.pack_into("<4f", header, offset, *row)
    header[344:348] = b"n+1\0"
    with path.open("wb") as stream:
        stream.write(header)
        stream.write(data.tobytes(order="F"))


def test_load_nifti_4d_preserves_space_and_time_axes(tmp_path: Path) -> None:
    module = implementation()
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    volume = np.arange(32, dtype=np.float32).reshape(2, 2, 2, 4)
    path = tmp_path / "scan.nii"
    write_nifti(path, volume, affine)

    loaded, actual_affine = module.load_nifti_4d(
        path, "A00000001", expected_timepoints=4, expected_affine=affine
    )

    np.testing.assert_array_equal(loaded, volume)
    np.testing.assert_array_equal(actual_affine, affine)
    assert loaded[1, 0, 1, 2] == volume[1, 0, 1, 2]


def test_region_timecourses_average_each_region_at_each_time() -> None:
    module = implementation()
    volume = np.zeros((2, 2, 1, 4), dtype=np.float32)
    volume[0, 0, 0, :] = [1, 2, 3, 4]
    volume[1, 0, 0, :] = [3, 4, 5, 6]
    volume[0, 1, 0, :] = [4, 3, 2, 1]
    first = np.ravel_multi_index((0, 0, 0), (2, 2, 1), order="F")
    second = np.ravel_multi_index((1, 0, 0), (2, 2, 1), order="F")
    third = np.ravel_multi_index((0, 1, 0), (2, 2, 1), order="F")

    series = module.region_timecourses(
        volume, [np.array([first, second]), np.array([third])]
    )

    np.testing.assert_allclose(series[:, 0], [2, 3, 4, 5])
    np.testing.assert_allclose(series[:, 1], [4, 3, 2, 1])


def test_atlas_indices_follow_nifti_fortran_spatial_order() -> None:
    module = implementation()
    regions = np.zeros((2, 2, 1), dtype=int)
    regions[1, 0, 0] = 1
    regions[0, 1, 0] = 2
    volume = np.zeros((2, 2, 1, 4), dtype=float)
    volume[1, 0, 0, :] = [1, 2, 3, 4]
    volume[0, 1, 0, :] = [8, 7, 6, 5]

    indices = module.region_indices_for_fortran(regions, np.ones_like(regions, dtype=bool), [1, 2])
    series = module.region_timecourses(volume, indices)

    np.testing.assert_allclose(series[:, 0], [1, 2, 3, 4])
    np.testing.assert_allclose(series[:, 1], [8, 7, 6, 5])


def test_connectivity_vector_keeps_signed_relation() -> None:
    module = implementation()
    series = np.array(
        [[0, 0, 3], [1, 1, 2], [2, 2, 1], [3, 3, 0]], dtype=float
    )

    values = module.connectivity_vector(series, filter_band=None)

    assert values.shape == (3,)
    assert values[0] > 0
    assert values[1] < 0
    assert values[2] < 0


def test_censoring_high_motion_frames_changes_correlation() -> None:
    module = implementation()
    first = np.linspace(-1, 1, 40)
    second = first.copy()
    second[30:] = -100 * first[30:]
    series = np.column_stack([first, second])
    keep = np.array([True] * 30 + [False] * 10)

    original = module.connectivity_vector(series, filter_band=None)
    censored = module.connectivity_vector(series, filter_band=None, keep_frames=keep)

    assert original[0] < 0
    assert censored[0] > 0
    with pytest.raises(ValueError, match="clean frames"):
        module.connectivity_vector(series, filter_band=None, keep_frames=np.array([True] * 29 + [False] * 11))


def test_motion_features_summarise_framewise_displacement() -> None:
    module = implementation()
    features = module.motion_features(np.array([0.0, 0.2, 0.6, 0.8]))
    np.testing.assert_allclose(features, [0.4, 0.5])


def test_direct_command_line_entrypoint_can_import_sibling_module() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_v2_connectivity.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
