from pathlib import Path
import struct

import numpy as np
import pytest
import torch

from xai.nifti import load_nifti_3d, prepare_volume, save_nifti_like


def write_nifti(path: Path, volume: np.ndarray) -> None:
    data = np.asarray(volume, dtype="<f4")
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    dimensions = [data.ndim, *data.shape]
    dimensions.extend([1] * (8 - len(dimensions)))
    struct.pack_into("<8h", header, 40, *dimensions)
    struct.pack_into("<h", header, 70, 16)
    struct.pack_into("<h", header, 72, 32)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<f", header, 112, 1.0)
    struct.pack_into("<h", header, 254, 1)
    struct.pack_into("<4f", header, 280, 3.0, 0.0, 0.0, -90.0)
    struct.pack_into("<4f", header, 296, 0.0, 3.0, 0.0, -126.0)
    struct.pack_into("<4f", header, 312, 0.0, 0.0, 3.0, -72.0)
    header[344:348] = b"n+1\x00"
    with path.open("wb") as stream:
        stream.write(header)
        stream.write(data.tobytes(order="F"))


def test_load_nifti_3d_preserves_shape_and_voxels(tmp_path: Path) -> None:
    expected = np.arange(24, dtype=np.float32).reshape((2, 3, 4))
    path = tmp_path / "volume.nii"
    write_nifti(path, expected)

    actual = load_nifti_3d(path)

    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


def test_load_nifti_3d_rejects_nonfinite_values(tmp_path: Path) -> None:
    volume = np.ones((2, 2, 2), dtype=np.float32)
    volume[0, 0, 0] = np.nan
    path = tmp_path / "nonfinite.nii"
    write_nifti(path, volume)

    with pytest.raises(ValueError, match="finite"):
        load_nifti_3d(path)


def test_load_nifti_3d_rejects_compressed_and_four_dimensional_inputs(
    tmp_path: Path,
) -> None:
    compressed_path = tmp_path / "volume.nii.gz"
    compressed_path.write_bytes(b"not used")
    with pytest.raises(ValueError, match="uncompressed"):
        load_nifti_3d(compressed_path)

    four_dimensional_path = tmp_path / "volume_4d.nii"
    write_nifti(four_dimensional_path, np.ones((2, 2, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="three-dimensional"):
        load_nifti_3d(four_dimensional_path)


def test_prepare_volume_standardises_nonzero_voxels_and_resizes() -> None:
    volume = np.zeros((4, 5, 6), dtype=np.float32)
    volume[1:3, 1:4, 2:5] = np.arange(18, dtype=np.float32).reshape(2, 3, 3) + 1

    tensor = prepare_volume(volume, output_size=(8, 8, 8))

    assert tensor.shape == (1, 1, 8, 8, 8)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()
    source_nonzero = volume[volume != 0]
    expected = (source_nonzero - source_nonzero.mean()) / source_nonzero.std()
    assert abs(float(expected.mean())) < 1e-6
    assert abs(float(expected.std()) - 1.0) < 1e-6


def test_prepare_volume_keeps_explicit_depth_height_width_axis_order() -> None:
    volume = np.arange(1, 25, dtype=np.float32).reshape((2, 3, 4))
    tensor = prepare_volume(volume, output_size=(4, 3, 2))
    expected = (volume - volume.mean()) / volume.std()
    expected = np.transpose(expected, (2, 1, 0))

    np.testing.assert_allclose(tensor[0, 0].numpy(), expected, atol=1e-6)


def test_prepare_volume_rejects_constant_nonzero_data() -> None:
    with pytest.raises(ValueError, match="variation"):
        prepare_volume(np.ones((4, 4, 4), dtype=np.float32))


def test_save_nifti_like_preserves_geometry_and_writes_cam_values(tmp_path: Path) -> None:
    reference = tmp_path / "reference.nii"
    write_nifti(reference, np.arange(24, dtype=np.float32).reshape((2, 3, 4)))
    output = tmp_path / "cam.nii"
    cam = np.linspace(0.0, 1.0, 24, dtype=np.float32).reshape((2, 3, 4))

    save_nifti_like(reference, cam, output)

    np.testing.assert_allclose(load_nifti_3d(output), cam, atol=1e-7)
    reference_header = reference.read_bytes()[:348]
    output_header = output.read_bytes()[:348]
    assert output_header[76:108] == reference_header[76:108]
    assert output_header[254:328] == reference_header[254:328]
