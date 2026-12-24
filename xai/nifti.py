from pathlib import Path
import struct

import numpy as np
import torch
import torch.nn.functional as functional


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


def load_nifti_3d(path: Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() != ".nii":
        raise ValueError("Only uncompressed .nii files are supported")
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("rb") as stream:
        header = stream.read(348)
    if len(header) != 348:
        raise ValueError("NIfTI header is incomplete")

    if struct.unpack("<i", header[:4])[0] == 348:
        endian = "<"
    elif struct.unpack(">i", header[:4])[0] == 348:
        endian = ">"
    else:
        raise ValueError("NIfTI header size is invalid")

    dimensions = struct.unpack(endian + "8h", header[40:56])
    if dimensions[0] != 3:
        raise ValueError("Expected a three-dimensional NIfTI volume")
    shape = tuple(int(value) for value in dimensions[1:4])
    if any(value <= 0 for value in shape):
        raise ValueError("NIfTI dimensions must be positive")

    datatype = struct.unpack(endian + "h", header[70:72])[0]
    if datatype not in NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype code: {datatype}")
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
        raise ValueError("NIfTI volume must contain only finite values")
    return volume


def save_nifti_like(reference_path: Path, volume: np.ndarray, output_path: Path) -> Path:
    """Write a float32 NIfTI while preserving reference spatial geometry."""

    reference_path = Path(reference_path)
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    array = np.asarray(volume, dtype=np.float32)
    if array.ndim != 3 or not np.isfinite(array).all():
        raise ValueError("Output NIfTI volume must be finite and three-dimensional")
    with reference_path.open("rb") as stream:
        header = stream.read(348)
    if len(header) != 348:
        raise ValueError("Reference NIfTI header is incomplete")
    if struct.unpack("<i", header[:4])[0] == 348:
        endian = "<"
    elif struct.unpack(">i", header[:4])[0] == 348:
        endian = ">"
    else:
        raise ValueError("Reference NIfTI header size is invalid")
    dimensions = struct.unpack(endian + "8h", header[40:56])
    reference_shape = tuple(int(value) for value in dimensions[1:4])
    if array.shape != reference_shape:
        raise ValueError(
            f"Output shape {array.shape} does not match reference {reference_shape}"
        )
    offset = int(struct.unpack(endian + "f", header[108:112])[0])
    if offset < 352:
        offset = 352
    with reference_path.open("rb") as stream:
        prefix = bytearray(stream.read(offset))
    if len(prefix) < offset:
        prefix.extend(b"\x00" * (offset - len(prefix)))
    struct.pack_into(endian + "h", prefix, 70, 16)
    struct.pack_into(endian + "h", prefix, 72, 32)
    struct.pack_into(endian + "f", prefix, 108, float(offset))
    struct.pack_into(endian + "f", prefix, 112, 1.0)
    struct.pack_into(endian + "f", prefix, 116, 0.0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as stream:
        stream.write(prefix)
        stream.write(np.asarray(array, dtype=endian + "f4").tobytes(order="F"))
    return output_path


def prepare_volume(
    volume: np.ndarray,
    output_size: tuple[int, int, int] = (32, 32, 32),
) -> torch.Tensor:
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim != 3:
        raise ValueError("Expected a three-dimensional volume")
    if not np.isfinite(volume).all():
        raise ValueError("Volume must contain only finite values")
    if len(output_size) != 3 or any(value <= 0 for value in output_size):
        raise ValueError("Output size must contain three positive values")

    mask = volume != 0
    values = volume[mask]
    if values.size == 0 or float(values.std()) <= 1e-8:
        raise ValueError("Non-zero voxels must contain variation")

    standardised = np.zeros_like(volume, dtype=np.float32)
    standardised[mask] = (values - values.mean()) / values.std()
    depth_first = np.transpose(standardised, (2, 1, 0)).copy()
    tensor = torch.from_numpy(depth_first).unsqueeze(0).unsqueeze(0)
    return functional.interpolate(
        tensor,
        size=output_size,
        mode="trilinear",
        align_corners=False,
    )
