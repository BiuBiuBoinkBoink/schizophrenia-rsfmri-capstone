import csv
import gzip
import json
import struct
from pathlib import Path

from scripts.audit_v3_cohorts import audit_cohorts, write_outputs


def nifti(path: Path, frames: int = 150, tr: float = 2.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray(348)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 4, 8, 8, 8, frames, 0, 0, 0)
    struct.pack_into("<8f", header, 76, 1, 3, 3, 3, tr, 0, 0, 0)
    header[123] = 10
    with gzip.open(path, "wb") as stream:
        stream.write(header)


def subject(root: Path, name: str, *, frames=150, tr=2.0, rest=True, t1=False):
    folder = root / name
    if rest:
        bold = folder / "func" / f"{name}_task-rest_bold.nii.gz"
        nifti(bold, frames, tr)
        bold.with_name(bold.name[:-7] + ".json").write_text(
            json.dumps({"RepetitionTime": tr, "DeviceSerialNumber": "123"}),
            encoding="ascii",
        )
    if t1:
        nifti(folder / "anat" / f"{name}_T1w.nii.gz", frames=1)


def setup(tmp_path: Path, ucla_rows=None):
    ucla_rows = ucla_rows or [("sub-301", "CONTROL")]
    cobre = tmp_path / "cobre.csv"
    cobre.write_text("subject_id,diagnosis,split\nA001,healthy_control,train\n", encoding="ascii")
    subject(tmp_path / "cobre_raw", "sub-A001", t1=True)
    development = tmp_path / "ds001461"
    development.mkdir()
    (development / "participants.tsv").write_text(
        "participant_id\tdiagnosis\nsub-101\tschizophrenia\n", encoding="ascii"
    )
    subject(development, "sub-101")
    external = tmp_path / "ds000030"
    external.mkdir()
    (external / "participants.tsv").write_text(
        "participant_id\tdiagnosis\tScannerSerialNumber\n"
        + "".join(f"{name}\t{diagnosis}\t123\n" for name, diagnosis in ucla_rows),
        encoding="ascii",
    )
    for name, _ in ucla_rows:
        subject(external, name, t1=True)
    return cobre, development, external


def audit(tmp_path: Path, ucla_rows=None):
    paths = setup(tmp_path, ucla_rows)
    return audit_cohorts(*paths, cobre_raw=tmp_path / "cobre_raw")


def ucla_entry(result):
    return next(row for row in result["subjects"] if row["cohort"] == "ds000030")


def test_missing_rest_scan_has_explicit_reason(tmp_path):
    paths = setup(tmp_path)
    (paths[2] / "sub-301" / "func" / "sub-301_task-rest_bold.nii.gz").unlink()
    row = ucla_entry(audit_cohorts(*paths, cobre_raw=tmp_path / "cobre_raw"))
    assert row["eligibility"] == "ineligible"
    assert "missing_rest_scan" in row["reasons"]


def test_duplicate_participant_row_has_one_ineligible_result(tmp_path):
    paths = setup(tmp_path)
    with (paths[1] / "participants.tsv").open("a", encoding="ascii") as stream:
        stream.write("sub-101\tschizophrenia\n")
    result = audit_cohorts(*paths, cobre_raw=tmp_path / "cobre_raw")
    rows = [row for row in result["subjects"] if row["cohort"] == "ds001461"]
    assert len(rows) == 1
    assert rows[0]["eligibility"] == "ineligible"
    assert "duplicate_participant_id" in rows[0]["reasons"]


def test_multiple_rest_scans_have_explicit_reason(tmp_path):
    paths = setup(tmp_path)
    nifti(paths[2] / "sub-301" / "ses-2" / "func" / "sub-301_ses-2_task-rest_bold.nii.gz")
    row = ucla_entry(audit_cohorts(*paths, cobre_raw=tmp_path / "cobre_raw"))
    assert row["eligibility"] == "ineligible"
    assert "multiple_rest_scans" in row["reasons"]
    assert len(row["source_sha256"]["bold_candidates"]) == 2


def test_wrong_tr_and_short_scan_are_rejected(tmp_path):
    paths = setup(tmp_path)
    bold = paths[2] / "sub-301" / "func" / "sub-301_task-rest_bold.nii.gz"
    nifti(bold, frames=128, tr=3.0)
    bold.with_name("sub-301_task-rest_bold.json").write_text('{"RepetitionTime": 3}', encoding="ascii")
    row = ucla_entry(audit_cohorts(*paths, cobre_raw=tmp_path / "cobre_raw"))
    assert row["frames"] == 128
    assert row["tr_seconds"] == 3.0
    assert "wrong_tr" in row["reasons"]
    assert "too_few_frames" in row["reasons"]


def test_missing_t1_rejects_external_but_not_ds001461(tmp_path):
    paths = setup(tmp_path)
    (paths[2] / "sub-301" / "anat" / "sub-301_T1w.nii.gz").unlink()
    result = audit_cohorts(*paths, cobre_raw=tmp_path / "cobre_raw")
    assert "missing_t1" in ucla_entry(result)["reasons"]
    development = next(row for row in result["subjects"] if row["cohort"] == "ds001461")
    assert development["eligibility"] == "eligible"
    assert development["t1_available"] is False


def test_external_participants_are_audited_without_reading_diagnosis(tmp_path):
    result = audit(tmp_path, [("sub-301", "ADHD")])
    row = ucla_entry(result)
    assert row["eligibility"] == "eligible"
    assert "diagnosis" not in row
    assert "ds000030_participants" not in result["source_manifest_sha256"]


def test_output_omits_external_labels_and_hashes_source_files(tmp_path):
    result = audit(tmp_path)
    inventory = tmp_path / "inventory.json"
    ids = tmp_path / "ids.csv"
    write_outputs(result, inventory, ids)
    content = inventory.read_text(encoding="ascii")
    external = ucla_entry(json.loads(content))
    assert "diagnosis" not in external
    assert len(external["source_sha256"]["bold"]) == 64
    assert external["source_sha256"]["bold"] != external["source_sha256"]["t1"]
    with ids.open(newline="", encoding="ascii") as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [{"subject_id": "sub-301"}]
    assert "diagnosis" not in ids.read_text(encoding="ascii")


def test_expanded_cobre_inventory_includes_retired_holdouts_without_ucla_labels(tmp_path):
    paths = setup(tmp_path)
    with paths[0].open("a", encoding="ascii") as stream:
        stream.write("A002,schizophrenia,validation\n")
        stream.write("A003,schizophrenia,test\n")
    subject(tmp_path / "cobre_raw", "sub-A002", t1=True)
    subject(tmp_path / "cobre_raw", "sub-A003", t1=True)
    result = audit_cohorts(*paths, cobre_raw=tmp_path / "cobre_raw",
                           cobre_splits=("train", "validation", "test"))
    cobre = {row["subject_id"]: row for row in result["subjects"]
             if row["cohort"] == "cobre"}
    assert set(cobre) == {"A001", "A002", "A003"}
    assert {name: row["source_split"] for name, row in cobre.items()} == {
        "A001": "train", "A002": "validation", "A003": "test"}
    assert all(row["role"] == "development" for row in cobre.values())
    assert "diagnosis" not in ucla_entry(result)
