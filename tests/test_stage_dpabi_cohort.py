import csv
import gzip
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.stage_dpabi_cohort import build_staging_records, stage_records


def write_gzip(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as stream:
        stream.write(payload)


def audit_row(
    subject_id: str,
    modality: str,
    output_nii: Path,
    status: str = "pass",
    protocol_flag: str = "",
    secondary_outputs: str = "",
) -> dict[str, str]:
    return {
        "subject_id": subject_id,
        "diagnosis": "healthy_control",
        "modality": modality,
        "session": "ses-01",
        "conversion_state": "existing",
        "output_nii": str(output_nii),
        "secondary_outputs": secondary_outputs,
        "shape": "64x64x33x150" if modality == "rest" else "256x256x192",
        "voxel_sizes": "3.75x3.75x4.55x2" if modality == "rest" else "1x1x1",
        "volumes": "150" if modality == "rest" else "",
        "tr_seconds": "2" if modality == "rest" else "",
        "protocol_flag": protocol_flag,
        "status": status,
    }


def test_stage_records_uses_only_canonical_passed_subject_pairs(tmp_path: Path) -> None:
    source = tmp_path / "source"
    clean_rest = source / "clean_rest.nii.gz"
    clean_t1 = source / "clean_t1.nii.gz"
    held_rest = source / "held_rest.nii.gz"
    held_t1 = source / "held_t1.nii.gz"
    secondary = source / "held_t1_Eq_1.nii.gz"
    write_gzip(clean_rest, b"canonical-rest")
    write_gzip(clean_t1, b"canonical-t1")
    write_gzip(held_rest, b"held-rest")
    write_gzip(held_t1, b"held-t1")
    write_gzip(secondary, b"secondary-t1")
    rows = [
        audit_row("A00000001", "rest", clean_rest),
        audit_row("A00000001", "t1", clean_t1),
        audit_row("A00000002", "rest", held_rest),
        audit_row(
            "A00000002",
            "t1",
            held_t1,
            status="review",
            protocol_flag="unexpected_t1_shape;secondary_conversion_output",
            secondary_outputs=secondary.name,
        ),
    ]

    records = build_staging_records(rows)
    results = stage_records(records, tmp_path / "dpabi")

    assert [record["subject_id"] for record in records] == ["A00000001", "A00000002"]
    assert records[0]["staging_status"] == "ready"
    assert records[1]["staging_status"] == "hold"
    assert "t1:unexpected_t1_shape" in records[1]["hold_reason"]
    assert (tmp_path / "dpabi/FunImg/A00000001/A00000001_rest.nii").read_bytes() == b"canonical-rest"
    assert (tmp_path / "dpabi/T1Img/A00000001/A00000001_T1w.nii").read_bytes() == b"canonical-t1"
    assert not (tmp_path / "dpabi/FunImg/A00000002").exists()
    assert not list((tmp_path / "dpabi").rglob("*Eq_1*"))
    assert results == [
        {
            "subject_id": "A00000001",
            "rest_state": "staged",
            "t1_state": "staged",
        }
    ]


def test_stage_records_writes_ordered_dpabi_metadata(tmp_path: Path) -> None:
    source = tmp_path / "source"
    rest = source / "rest.nii.gz"
    t1 = source / "t1.nii.gz"
    write_gzip(rest, b"rest")
    write_gzip(t1, b"t1")
    records = build_staging_records(
        [
            audit_row("A00000001", "rest", rest),
            audit_row("A00000001", "t1", t1),
        ]
    )

    stage_records(records, tmp_path / "dpabi")

    assert (tmp_path / "dpabi/subjects_motion_qc.txt").read_text(encoding="ascii") == "A00000001\n"
    assert (tmp_path / "dpabi/TRInfo.tsv").read_text(encoding="ascii") == (
        "Subject ID\tTR\tSlice Number\tTime Points\tVoxel Size\n"
        "A00000001\t2\t33\t150\t3.75 3.75 4.55\n"
    )
    assert (tmp_path / "dpabi/SliceOrderInfo.tsv").read_text(encoding="ascii") == (
        "Subject ID\tSlice Order\nA00000001\tIA\n"
    )
