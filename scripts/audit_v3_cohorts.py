"""Audit raw V3 cohorts without decoding images or exposing UCLA labels."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import struct
from collections import Counter
from pathlib import Path


BINARY_DIAGNOSES = {
    "schizophrenia": "schizophrenia",
    "schz": "schizophrenia",
    "healthy_control": "healthy_control",
    "healthy controls": "healthy_control",
    "control": "healthy_control",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tsv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def nifti_shape_tr(path: Path) -> tuple[int, float]:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rb") as stream:
        header = stream.read(348)
    if len(header) != 348:
        raise ValueError("short_nifti_header")
    if struct.unpack_from("<i", header)[0] == 348:
        endian = "<"
    elif struct.unpack_from(">i", header)[0] == 348:
        endian = ">"
    else:
        raise ValueError("invalid_nifti_header")
    dims = struct.unpack_from(endian + "8h", header, 40)
    pixdims = struct.unpack_from(endian + "8f", header, 76)
    if dims[0] < 4 or dims[4] < 1:
        raise ValueError("not_4d_bold")
    units = header[123] & 0x38
    multiplier = {8: 1.0, 16: 0.001, 24: 0.000001}.get(units)
    if multiplier is None:
        raise ValueError("unknown_time_units")
    return int(dims[4]), float(pixdims[4] * multiplier)


def _subject(
    cohort: str,
    role: str,
    subject_id: str,
    diagnosis: str,
    subject_dir: Path,
    duplicate: bool,
    scanner_hint: str | None = None,
) -> dict:
    bolds = sorted(subject_dir.rglob("*_task-rest_bold.nii.gz"))
    t1s = sorted(subject_dir.rglob("*_T1w.nii.gz"))
    bold_hashes = [sha256(path) for path in bolds]
    t1_hashes = [sha256(path) for path in t1s]
    reasons = []
    if duplicate:
        reasons.append("duplicate_participant_id")
    normalized = BINARY_DIAGNOSES.get((diagnosis or "").strip().lower())
    if role != "external_test" and normalized is None:
        reasons.append("nonbinary_diagnosis")
    if len(bolds) == 0:
        reasons.append("missing_rest_scan")
    elif len(bolds) > 1:
        reasons.append("multiple_rest_scans")
    if role == "external_test" and not t1s:
        reasons.append("missing_t1")

    row = {
        "cohort": cohort,
        "role": role,
        "subject_id": subject_id,
        "source_paths": {
            "bold": [str(path) for path in bolds],
            "t1": [str(path) for path in t1s],
        },
        "source_sha256": {
            "bold": bold_hashes[0] if len(bolds) == 1 else None,
            "t1": t1_hashes[0] if t1s else None,
            "bold_sidecar": None,
            "bold_candidates": bold_hashes,
            "t1_candidates": t1_hashes,
        },
        "tr_seconds": None,
        "frames": None,
        "t1_available": bool(t1s),
        "scanner": scanner_hint,
        "eligibility": "ineligible",
        "reasons": reasons,
    }
    if role != "external_test" and normalized is not None:
        row["diagnosis"] = normalized

    if len(bolds) == 1:
        bold = bolds[0]
        sidecar = bold.with_name(bold.name[:-7] + ".json")
        if sidecar.is_file():
            row["source_paths"]["bold_sidecar"] = str(sidecar)
            row["source_sha256"]["bold_sidecar"] = sha256(sidecar)
            try:
                metadata = json.loads(sidecar.read_text(encoding="utf-8"))
                row["scanner"] = (
                    metadata.get("DeviceSerialNumber")
                    or metadata.get("ManufacturersModelName")
                    or scanner_hint
                )
            except (OSError, ValueError):
                metadata = {}
                reasons.append("invalid_bold_sidecar")
        else:
            metadata = {}
            reasons.append("missing_bold_sidecar")
        try:
            frames, tr = nifti_shape_tr(bold)
            row["frames"] = frames
            row["tr_seconds"] = tr
            if frames < 144:
                reasons.append("too_few_frames")
            if not math.isclose(tr, 2.0, abs_tol=0.0001):
                reasons.append("wrong_tr")
            sidecar_tr = metadata.get("RepetitionTime")
            if sidecar_tr is None:
                reasons.append("missing_sidecar_tr")
            elif not math.isclose(float(sidecar_tr), tr, abs_tol=0.0001):
                reasons.append("tr_mismatch")
        except (OSError, ValueError, TypeError, EOFError):
            reasons.append("invalid_bold_header_or_tr")
    row["eligibility"] = "eligible" if not reasons else "ineligible"
    return row


def audit_cohorts(
    cobre_manifest: Path,
    ds001461: Path,
    ds000030: Path,
    *,
    cobre_raw: Path = Path("E:/MRI data/raw/cobre_schizconnect/cohort/nifti"),
    cobre_splits: tuple[str, ...] = ("train",),
) -> dict:
    """Return one eligibility record per candidate participant."""
    if not cobre_splits or not set(cobre_splits) <= {"train", "validation", "test"}:
        raise ValueError("Unexpected COBRE split selection")
    manifest_rows = [row for row in csv_rows(cobre_manifest)
                     if row.get("split") in cobre_splits]
    development_rows = tsv_rows(ds001461 / "participants.tsv")
    external_rows = [
        {"participant_id": path.name}
        for path in sorted(ds000030.glob("sub-*")) if path.is_dir()
    ]
    sources = [
        ("cobre", "development", manifest_rows, "subject_id", cobre_raw),
        ("ds001461", "development", development_rows, "participant_id", ds001461),
        ("ds000030", "external_test", external_rows, "participant_id", ds000030),
    ]
    subjects = []
    for cohort, role, rows, id_key, root in sources:
        counts = Counter(row.get(id_key, "") for row in rows)
        for subject_id in sorted(counts):
            matching = next(row for row in rows if row.get(id_key, "") == subject_id)
            directory = root / ("sub-" + subject_id if cohort == "cobre" else subject_id)
            audited = _subject(
                    cohort,
                    role,
                    subject_id,
                    matching.get("diagnosis", ""),
                    directory,
                    counts[subject_id] > 1,
                    matching.get("ScannerSerialNumber"),
                )
            if cohort == "cobre":
                audited["source_split"] = matching["split"]
            subjects.append(audited)
    subjects.sort(key=lambda row: (row["cohort"], row["subject_id"]))
    summary = {}
    for cohort in ("cobre", "ds001461", "ds000030"):
        cohort_rows = [row for row in subjects if row["cohort"] == cohort]
        summary[cohort] = {
            "candidates": len(cohort_rows),
            "eligible": sum(row["eligibility"] == "eligible" for row in cohort_rows),
            "ineligible_reasons": dict(sorted(Counter(
                reason for row in cohort_rows for reason in row["reasons"]
            ).items())),
        }
    return {
        "protocol": {"tr_seconds": 2, "minimum_raw_frames": 144,
                     "discard_first_frames": 4, "analysis_frames": 140,
                     "external_t1_required": True,
                     "cobre_splits": list(cobre_splits)},
        "source_manifest_sha256": {
            "cobre_split": sha256(cobre_manifest),
            "ds001461_participants": sha256(ds001461 / "participants.tsv"),
        },
        "subjects": subjects,
        "summary": summary,
    }


def write_outputs(result: dict, inventory: Path, external_ids: Path) -> None:
    inventory.parent.mkdir(parents=True, exist_ok=True)
    external_ids.parent.mkdir(parents=True, exist_ok=True)
    inventory.write_text(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="ascii")
    with external_ids.open("w", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream)
        writer.writerow(["subject_id"])
        for row in result["subjects"]:
            if row["role"] == "external_test" and row["eligibility"] == "eligible":
                writer.writerow([row["subject_id"]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cobre-manifest", type=Path, default=Path("metadata/split_seed42.csv"))
    parser.add_argument("--cobre-raw", type=Path, default=Path("E:/MRI data/raw/cobre_schizconnect/cohort/nifti"))
    parser.add_argument("--ds001461", type=Path, default=Path("E:/MRI data/raw/ds001461"))
    parser.add_argument("--ds000030", type=Path, default=Path("E:/MRI data/raw/ds000030"))
    parser.add_argument("--inventory", type=Path, default=Path("metadata/v3_cohort_inventory.json"))
    parser.add_argument("--external-ids", type=Path, default=Path("metadata/v3_external_test_ids.csv"))
    parser.add_argument("--include-all-cobre-splits", action="store_true",
                        help="Retire the old COBRE validation/test sets into development")
    args = parser.parse_args()
    splits = ("train", "validation", "test") if args.include_all_cobre_splits else ("train",)
    result = audit_cohorts(args.cobre_manifest, args.ds001461, args.ds000030,
                           cobre_raw=args.cobre_raw, cobre_splits=splits)
    write_outputs(result, args.inventory, args.external_ids)
    print(json.dumps(result["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
