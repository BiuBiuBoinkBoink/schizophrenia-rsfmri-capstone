from pathlib import Path
import struct
import sys

import numpy as np
import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.data import augment_zalff, load_zalff, prepare_zalff


def write_nifti(
    path: Path,
    volume: np.ndarray,
    affine: np.ndarray,
    voxel_sizes: tuple[float, float, float] = (3.0, 3.0, 3.0),
) -> None:
    data = np.asarray(volume, dtype="<f4")
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    dimensions = [data.ndim, *data.shape]
    dimensions.extend([1] * (8 - len(dimensions)))
    struct.pack_into("<8h", header, 40, *dimensions)
    struct.pack_into("<h", header, 70, 16)
    struct.pack_into("<h", header, 72, 32)
    struct.pack_into("<8f", header, 76, 1.0, *voxel_sizes, 1.0, 1.0, 1.0, 1.0)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<f", header, 112, 1.0)
    struct.pack_into("<h", header, 254, 1)
    struct.pack_into("<4f", header, 280, *affine[0])
    struct.pack_into("<4f", header, 296, *affine[1])
    struct.pack_into("<4f", header, 312, *affine[2])
    header[344:348] = b"n+1\x00"
    with path.open("wb") as stream:
        stream.write(header)
        stream.write(data.tobytes(order="F"))


AFFINE = np.array(
    [
        [3.0, 0.0, 0.0, -90.0],
        [0.0, 3.0, 0.0, -126.0],
        [0.0, 0.0, 3.0, -72.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)


def test_load_zalff_validates_expected_geometry(tmp_path: Path) -> None:
    volume = np.arange(60, dtype=np.float32).reshape((3, 4, 5))
    path = tmp_path / "zALFFMap_A00000001.nii"
    write_nifti(path, volume, AFFINE)

    loaded = load_zalff(path, "A00000001", expected_affine=AFFINE)

    np.testing.assert_array_equal(loaded.volume, volume)
    np.testing.assert_allclose(loaded.affine, AFFINE)
    assert loaded.voxel_sizes == pytest.approx((3.0, 3.0, 3.0))


def test_load_zalff_rejects_wrong_affine_with_subject_id(tmp_path: Path) -> None:
    path = tmp_path / "wrong_affine.nii"
    wrong = AFFINE.copy()
    wrong[0, 3] += 3.0
    write_nifti(path, np.ones((3, 4, 5), dtype=np.float32), wrong)

    with pytest.raises(ValueError, match="A00000001.*affine"):
        load_zalff(path, "A00000001", expected_affine=AFFINE)


def test_load_zalff_rejects_wrong_voxel_size_with_subject_id(tmp_path: Path) -> None:
    path = tmp_path / "wrong_voxel.nii"
    write_nifti(
        path,
        np.ones((3, 4, 5), dtype=np.float32),
        AFFINE,
        voxel_sizes=(2.0, 2.0, 2.0),
    )

    with pytest.raises(ValueError, match="A00000001.*voxel"):
        load_zalff(path, "A00000001", expected_affine=AFFINE)


def test_load_zalff_rejects_nonfinite_values_with_subject_id(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.nii"
    volume = np.ones((3, 4, 5), dtype=np.float32)
    volume[1, 1, 1] = np.nan
    write_nifti(path, volume, AFFINE)

    with pytest.raises(ValueError, match="A00000001.*finite"):
        load_zalff(path, "A00000001", expected_affine=AFFINE)


def test_prepare_zalff_center_pads_without_interpolation() -> None:
    volume = np.zeros((3, 5, 3), dtype=np.float32)
    volume[1, 2, 1] = 1.0
    volume[1, 2, 2] = 3.0

    tensor = prepare_zalff(volume, target_shape=(4, 8, 6))

    assert tensor.shape == (1, 4, 8, 6)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()
    assert torch.count_nonzero(tensor) == 2
    nonzero_values = torch.sort(tensor[tensor != 0]).values
    assert torch.allclose(nonzero_values, torch.tensor([-1.0, 1.0]))


def test_prepare_zalff_center_crops_deterministically() -> None:
    volume = np.arange(7 * 9 * 7, dtype=np.float32).reshape((7, 9, 7)) + 1.0

    tensor = prepare_zalff(volume, target_shape=(4, 6, 4), standardise=False)

    expected_xyz = volume[1:5, 1:7, 1:5]
    expected_dhw = np.transpose(expected_xyz, (2, 1, 0))
    np.testing.assert_array_equal(tensor[0].numpy(), expected_dhw)


def test_augmentation_never_changes_validation_or_test_volumes() -> None:
    tensor = torch.arange(1 * 8 * 8 * 8, dtype=torch.float32).reshape(1, 8, 8, 8)

    validation = augment_zalff(
        tensor,
        training=False,
        rng=np.random.default_rng(42),
        affine_probability=1.0,
        intensity_probability=1.0,
    )

    assert validation is not tensor
    torch.testing.assert_close(validation, tensor)


def test_training_intensity_augmentation_changes_only_nonzero_brain_voxels() -> None:
    tensor = torch.zeros((1, 5, 5, 5), dtype=torch.float32)
    tensor[0, 1:4, 1:4, 1:4] = 2.0

    augmented = augment_zalff(
        tensor,
        training=True,
        rng=np.random.default_rng(42),
        affine_probability=0.0,
        intensity_probability=1.0,
        intensity_scale_range=(1.05, 1.05),
    )

    assert torch.count_nonzero(augmented) == 27
    torch.testing.assert_close(augmented[augmented != 0], torch.full((27,), 2.1))
    assert torch.count_nonzero(augmented[tensor == 0]) == 0


def test_training_affine_augmentation_is_seeded_and_preserves_shape() -> None:
    tensor = torch.zeros((1, 17, 17, 17), dtype=torch.float32)
    tensor[0, 6:11, 6:11, 6:11] = 1.0

    first = augment_zalff(
        tensor,
        training=True,
        rng=np.random.default_rng(123),
        affine_probability=1.0,
        intensity_probability=0.0,
    )
    repeated = augment_zalff(
        tensor,
        training=True,
        rng=np.random.default_rng(123),
        affine_probability=1.0,
        intensity_probability=0.0,
    )

    assert first.shape == tensor.shape
    assert torch.isfinite(first).all()
    assert not torch.equal(first, tensor)
    torch.testing.assert_close(first, repeated)


@pytest.mark.parametrize(
    "keyword,value",
    [
        ("affine_probability", 1.1),
        ("intensity_probability", -0.1),
        ("max_rotation_degrees", -1.0),
        ("max_translation_voxels", -1.0),
    ],
)
def test_augmentation_rejects_invalid_limits(keyword: str, value: float) -> None:
    tensor = torch.zeros((1, 5, 5, 5), dtype=torch.float32)

    with pytest.raises(ValueError):
        augment_zalff(
            tensor,
            training=True,
            rng=np.random.default_rng(42),
            **{keyword: value},
        )
