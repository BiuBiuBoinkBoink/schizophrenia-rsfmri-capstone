from pathlib import Path
import struct
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.validate_alff import validate_rows


AFFINE = np.array(
    [
        [3.0, 0.0, 0.0, -90.0],
        [0.0, 3.0, 0.0, -126.0],
        [0.0, 0.0, 3.0, -72.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)


def write_nifti(path: Path, volume: np.ndarray, affine: np.ndarray) -> None:
    data = np.asarray(volume, dtype="<f4")
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, *data.shape, 1, 1, 1, 1)
    struct.pack_into("<h", header, 70, 16)
    struct.pack_into("<h", header, 72, 32)
    struct.pack_into("<8f", header, 76, 1.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0)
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


def test_validate_rows_reports_pass_and_geometry_failure(tmp_path: Path) -> None:
    volume = np.zeros((5, 7, 5), dtype=np.float32)
    volume[1:4, 2:5, 1:4] = np.arange(27, dtype=np.float32).reshape(3, 3, 3) + 1
    reference = tmp_path / "reference.nii"
    valid = tmp_path / "valid.nii"
    invalid = tmp_path / "invalid.nii"
    write_nifti(reference, volume, AFFINE)
    write_nifti(valid, volume, AFFINE)
    shifted = AFFINE.copy()
    shifted[1, 3] += 3.0
    write_nifti(invalid, volume, shifted)

    audit = validate_rows(
        [
            {
                "subject_id": "A00000001",
                "diagnosis": "healthy_control",
                "zalff_path": str(valid),
            },
            {
                "subject_id": "A00000002",
                "diagnosis": "schizophrenia",
                "zalff_path": str(invalid),
            },
        ],
        reference,
        "REFERENCE",
    )

    assert audit[0]["status"] == "pass"
    assert audit[0]["nifti_shape_xyz"] == "5x7x5"
    assert audit[0]["tensor_shape_cdhw"] == "1x64x80x64"
    assert audit[1]["status"] == "fail"
    assert "A00000002 affine" in audit[1]["reason"]
