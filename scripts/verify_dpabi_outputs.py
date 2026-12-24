from pathlib import Path
import struct
import sys

import numpy as np


DTYPES = {
    2: "u1",
    4: "i2",
    8: "i4",
    16: "f4",
    64: "f8",
    256: "i1",
    512: "u2",
    768: "u4",
}


def inspect_nifti(path: Path) -> tuple[tuple[int, ...], int, int, float, float, float]:
    with path.open("rb") as stream:
        header = stream.read(348)

    endian = "<" if struct.unpack("<i", header[:4])[0] == 348 else ">"
    dimensions = struct.unpack(endian + "8h", header[40:56])
    shape = tuple(dimensions[1 : dimensions[0] + 1])
    datatype = struct.unpack(endian + "h", header[70:72])[0]
    offset = int(struct.unpack(endian + "f", header[108:112])[0])
    count = int(np.prod(shape))

    data = np.memmap(
        path,
        dtype=endian + DTYPES[datatype],
        mode="r",
        offset=offset,
        shape=(count,),
    )
    finite = np.isfinite(data)
    finite_data = data[finite]
    return (
        shape,
        int(finite.sum()),
        int(np.count_nonzero(finite_data)),
        float(finite_data.min()),
        float(finite_data.max()),
        float(finite_data.mean()),
    )


def main(root: Path, subject: str = "A99990004") -> None:
    required = [
        root / "FunImgARCW" / subject / "wCovRegressed_4DVolume.nii",
        root / "FunImgARCWD" / subject / "Detrend_4DVolume.nii",
        root / "Results" / "ALFF_FunImgARCWD" / f"ALFFMap_{subject}.nii",
        root / "Results" / "ALFF_FunImgARCWD" / f"mALFFMap_{subject}.nii",
        root / "Results" / "ALFF_FunImgARCWD" / f"zALFFMap_{subject}.nii",
        root / "Results" / "fALFF_FunImgARCWD" / f"fALFFMap_{subject}.nii",
        root / "Results" / "fALFF_FunImgARCWD" / f"mfALFFMap_{subject}.nii",
        root / "Results" / "fALFF_FunImgARCWD" / f"zfALFFMap_{subject}.nii",
        root / "ResultsS" / "ALFF_FunImgARCWD" / f"sALFFMap_{subject}.nii",
        root / "ResultsS" / "ALFF_FunImgARCWD" / f"smALFFMap_{subject}.nii",
        root / "ResultsS" / "ALFF_FunImgARCWD" / f"szALFFMap_{subject}.nii",
        root / "ResultsS" / "fALFF_FunImgARCWD" / f"sfALFFMap_{subject}.nii",
        root / "ResultsS" / "fALFF_FunImgARCWD" / f"smfALFFMap_{subject}.nii",
        root / "ResultsS" / "fALFF_FunImgARCWD" / f"szfALFFMap_{subject}.nii",
    ]

    missing = [path for path in required if not path.is_file()]
    if missing:
        raise SystemExit("Missing outputs:\n" + "\n".join(map(str, missing)))

    for path in required:
        shape, finite, nonzero, minimum, maximum, mean = inspect_nifti(path)
        expected = int(np.prod(shape))
        if finite != expected or nonzero == 0:
            raise SystemExit(f"Invalid NIfTI values: {path}")
        print(
            f"{path.relative_to(root)} shape={shape} finite={finite}/{expected} "
            f"nonzero={nonzero} min={minimum:.6g} max={maximum:.6g} mean={mean:.6g}"
        )


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(
            "Usage: verify_dpabi_outputs.py DPABI_WORK_ROOT [SUBJECT]"
        )
    selected_subject = sys.argv[2] if len(sys.argv) == 3 else "A99990004"
    main(Path(sys.argv[1]), subject=selected_subject)
