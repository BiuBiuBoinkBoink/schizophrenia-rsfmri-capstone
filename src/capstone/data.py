"""Validated zALFF loading and deterministic model-input preparation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct

import numpy as np
import torch
import torch.nn.functional as torch_functional


NIFTI_DTYPES = {
    2: "u1",
    4: "i2",
    8: "i4",
    16: "f4",
    64: "f8",
    256: "i1",
    512: "u2",
    768: "u4",
}


@dataclass(frozen=True)
class ZalffVolume:
    volume: np.ndarray
    affine: np.ndarray
    voxel_sizes: tuple[float, float, float]


def _nifti_endian(header: bytes, subject_id: str) -> str:
    if len(header) != 348:
        raise ValueError(f"{subject_id} NIfTI header is incomplete")
    if struct.unpack("<i", header[:4])[0] == 348:
        return "<"
    if struct.unpack(">i", header[:4])[0] == 348:
        return ">"
    raise ValueError(f"{subject_id} NIfTI header size is invalid")


def load_zalff(
    path: Path,
    subject_id: str,
    expected_affine: np.ndarray | None = None,
    expected_voxel_sizes: tuple[float, float, float] = (3.0, 3.0, 3.0),
    tolerance: float = 1e-4,
) -> ZalffVolume:
    path = Path(path)
    if path.suffix.casefold() != ".nii":
        raise ValueError(f"{subject_id} zALFF input must be an uncompressed .nii file")
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as stream:
        header = stream.read(348)
    endian = _nifti_endian(header, subject_id)

    dimensions = struct.unpack(endian + "8h", header[40:56])
    if dimensions[0] != 3:
        raise ValueError(f"{subject_id} zALFF input must be three-dimensional")
    shape = tuple(int(value) for value in dimensions[1:4])
    if any(value <= 0 for value in shape):
        raise ValueError(f"{subject_id} NIfTI dimensions must be positive")

    pixel_dimensions = struct.unpack(endian + "8f", header[76:108])
    voxel_sizes = tuple(abs(float(value)) for value in pixel_dimensions[1:4])
    if not np.allclose(voxel_sizes, expected_voxel_sizes, atol=tolerance, rtol=0.0):
        raise ValueError(
            f"{subject_id} voxel sizes {voxel_sizes} do not match "
            f"{expected_voxel_sizes}"
        )

    sform_code = struct.unpack(endian + "h", header[254:256])[0]
    if sform_code <= 0:
        raise ValueError(f"{subject_id} NIfTI input has no usable sform affine")
    affine = np.eye(4, dtype=float)
    affine[0] = struct.unpack(endian + "4f", header[280:296])
    affine[1] = struct.unpack(endian + "4f", header[296:312])
    affine[2] = struct.unpack(endian + "4f", header[312:328])
    if expected_affine is not None:
        expected_affine_array = np.asarray(expected_affine, dtype=float)
        if expected_affine_array.shape != (4, 4):
            raise ValueError("Expected affine must have shape 4 x 4")
        if not np.allclose(affine, expected_affine_array, atol=tolerance, rtol=0.0):
            raise ValueError(f"{subject_id} affine does not match the locked reference")

    datatype = struct.unpack(endian + "h", header[70:72])[0]
    if datatype not in NIFTI_DTYPES:
        raise ValueError(f"{subject_id} unsupported NIfTI datatype code {datatype}")
    offset = int(struct.unpack(endian + "f", header[108:112])[0])
    slope = float(struct.unpack(endian + "f", header[112:116])[0])
    intercept = float(struct.unpack(endian + "f", header[116:120])[0])
    if slope == 0.0:
        slope = 1.0
    count = int(np.prod(shape))
    flat = np.memmap(
        path,
        dtype=endian + NIFTI_DTYPES[datatype],
        mode="r",
        offset=offset,
        shape=(count,),
    )
    volume = np.array(flat, dtype=np.float32, copy=True).reshape(shape, order="F")
    volume = volume * slope + intercept
    if not np.isfinite(volume).all():
        raise ValueError(f"{subject_id} zALFF volume must contain only finite values")
    return ZalffVolume(volume=volume, affine=affine, voxel_sizes=voxel_sizes)


def _center_crop_or_pad(array: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    slices: list[slice] = []
    for current, target in zip(array.shape, target_shape, strict=True):
        start = max((current - target) // 2, 0)
        slices.append(slice(start, start + min(current, target)))
    cropped = array[tuple(slices)]

    padding: list[tuple[int, int]] = []
    for current, target in zip(cropped.shape, target_shape, strict=True):
        total = target - current
        before = total // 2
        padding.append((before, total - before))
    return np.pad(cropped, padding, mode="constant", constant_values=0)


def prepare_zalff(
    volume: np.ndarray,
    target_shape: tuple[int, int, int] = (64, 80, 64),
    standardise: bool = True,
) -> torch.Tensor:
    array = np.asarray(volume, dtype=np.float32)
    if array.ndim != 3:
        raise ValueError("zALFF input must be three-dimensional")
    if not np.isfinite(array).all():
        raise ValueError("zALFF input must contain only finite values")
    if len(target_shape) != 3 or any(value <= 0 for value in target_shape):
        raise ValueError("Target shape must contain three positive values")

    prepared = array.copy()
    if standardise:
        mask = prepared != 0
        values = prepared[mask]
        if values.size == 0 or float(values.std()) <= 1e-8:
            raise ValueError("In-brain non-zero voxels must contain variation")
        prepared.fill(0.0)
        prepared[mask] = (values - values.mean()) / values.std()

    depth_height_width = np.transpose(prepared, (2, 1, 0))
    shaped = _center_crop_or_pad(depth_height_width, target_shape)
    return torch.from_numpy(np.ascontiguousarray(shaped)).unsqueeze(0)


def augment_zalff(
    tensor: torch.Tensor,
    *,
    training: bool,
    rng: np.random.Generator,
    affine_probability: float = 0.5,
    intensity_probability: float = 0.5,
    max_rotation_degrees: float = 5.0,
    max_translation_voxels: float = 3.0,
    isotropic_scale_range: tuple[float, float] = (0.95, 1.05),
    intensity_scale_range: tuple[float, float] = (0.95, 1.05),
) -> torch.Tensor:
    if tensor.ndim != 4 or tensor.shape[0] != 1:
        raise ValueError("Prepared zALFF tensor must have shape (1, D, H, W)")
    if not torch.isfinite(tensor).all():
        raise ValueError("Prepared zALFF tensor must contain only finite values")
    if not 0.0 <= affine_probability <= 1.0:
        raise ValueError("Affine probability must be between zero and one")
    if not 0.0 <= intensity_probability <= 1.0:
        raise ValueError("Intensity probability must be between zero and one")
    if max_rotation_degrees < 0.0:
        raise ValueError("Maximum rotation must be non-negative")
    if max_translation_voxels < 0.0:
        raise ValueError("Maximum translation must be non-negative")
    for name, limits in (
        ("Isotropic scale", isotropic_scale_range),
        ("Intensity scale", intensity_scale_range),
    ):
        if len(limits) != 2 or limits[0] <= 0.0 or limits[0] > limits[1]:
            raise ValueError(f"{name} range must contain ordered positive limits")

    augmented = tensor.clone()
    if not training:
        return augmented

    if float(rng.random()) < affine_probability:
        angles = np.deg2rad(
            rng.uniform(-max_rotation_degrees, max_rotation_degrees, size=3)
        )
        translation_dhw = rng.uniform(
            -max_translation_voxels,
            max_translation_voxels,
            size=3,
        )
        scale = float(rng.uniform(*isotropic_scale_range))
        cos_x, cos_y, cos_z = (math.cos(float(value)) for value in angles)
        sin_x, sin_y, sin_z = (math.sin(float(value)) for value in angles)
        rotation_x = np.array(
            [[1.0, 0.0, 0.0], [0.0, cos_x, -sin_x], [0.0, sin_x, cos_x]]
        )
        rotation_y = np.array(
            [[cos_y, 0.0, sin_y], [0.0, 1.0, 0.0], [-sin_y, 0.0, cos_y]]
        )
        rotation_z = np.array(
            [[cos_z, -sin_z, 0.0], [sin_z, cos_z, 0.0], [0.0, 0.0, 1.0]]
        )
        rotation = rotation_z @ rotation_y @ rotation_x
        theta = torch.zeros((3, 4), dtype=augmented.dtype, device=augmented.device)
        theta[:, :3] = torch.as_tensor(
            rotation / scale,
            dtype=augmented.dtype,
            device=augmented.device,
        )
        depth, height, width = augmented.shape[1:]
        translation_xyz = (
            2.0 * translation_dhw[2] / max(width - 1, 1),
            2.0 * translation_dhw[1] / max(height - 1, 1),
            2.0 * translation_dhw[0] / max(depth - 1, 1),
        )
        theta[:, 3] = torch.as_tensor(
            translation_xyz,
            dtype=augmented.dtype,
            device=augmented.device,
        )
        batched = augmented.unsqueeze(0)
        grid = torch_functional.affine_grid(
            theta.unsqueeze(0),
            size=batched.shape,
            align_corners=True,
        )
        augmented = torch_functional.grid_sample(
            batched,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(0)

    if float(rng.random()) < intensity_probability:
        intensity_scale = float(rng.uniform(*intensity_scale_range))
        mask = augmented != 0
        augmented[mask] = augmented[mask] * intensity_scale

    return augmented
