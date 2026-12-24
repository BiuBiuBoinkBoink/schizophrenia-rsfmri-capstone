"""Extract label-blind V3 AAL features from harmonised DPABI outputs.

The development CSV may include manifest diagnoses. External rows never include
diagnoses; an external manifest containing labels is rejected before extraction.
No model fitting or feature selection occurs here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from capstone.data import load_zalff  # noqa: E402
from scripts.evaluate_v2_aal_svm import resample_labels  # noqa: E402
from scripts.evaluate_v2_connectivity import (  # noqa: E402
    connectivity_vector,
    load_nifti_4d,
    region_indices_for_fortran,
    region_timecourses,
)

GRID = (61, 73, 61)
FRAMES = 140
AFFINE = np.array(
    [[-3, 0, 0, 90], [0, 3, 0, -126], [0, 0, 3, -72], [0, 0, 0, 1]],
    dtype=float,
)
EXPECTED_REGIONS = 116
LABEL_FIELDS = frozenset(("diagnosis", "target", "label", "class", "is_case"))
BASE_FIELDS = (
    "subject_id", "stage_id", "cohort", "site", "scanner", "role", "diagnosis", "smoking_status",
    "source_sha256", "staged_sha256", "scan_sha256", "zalff_sha256",
    "mean_fd_power_mm", "max_fd_power_mm", "fd_over_0_5_fraction",
    "max_translation_mm", "max_rotation_degrees", "residual_nuisance_df",
    "brain_temporal_signal_fraction", "zalff_nonzero_brain_fraction",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_subjects(manifest: Path) -> list[dict]:
    document = json.loads(manifest.read_text(encoding="ascii"))
    subjects = document["subjects"]
    if not isinstance(subjects, list) or not subjects:
        raise ValueError("Manifest has no subjects")
    seen = set()
    for row in subjects:
        key = (row["cohort"], row["subject_id"])
        if key in seen:
            raise ValueError(f"Duplicate subject: {key}")
        seen.add(key)
        if row.get("role") == "external_test" and any(k in row for k in LABEL_FIELDS):
            raise ValueError(f"External manifest contains a label: {key}")
        if row.get("role") not in ("development", "external_test"):
            raise ValueError(f"Unknown role for {key}")
        if abs(float(row["tr_seconds"]) - 2.0) > 1e-5:
            raise ValueError(f"Incorrect TR for {key}")
        source_hash = row.get("source_sha256")
        if isinstance(source_hash, dict):
            source_hash = source_hash.get("bold")
        if not isinstance(source_hash, str) or len(source_hash) != 64:
            raise ValueError(f"Missing source BOLD SHA256 for {key}")
    return subjects


def _development_labels(inventory_path: Path) -> dict[tuple[str, str], dict]:
    """Join known development labels only after image preprocessing is fixed."""
    inventory = json.loads(inventory_path.read_text(encoding="ascii"))
    labels = {}
    for row in inventory["subjects"]:
        if row["role"] != "development" or row["eligibility"] != "eligible":
            continue
        key = (row["cohort"], row["subject_id"])
        if key in labels:
            raise ValueError(f"Duplicate development label: {key}")
        if row.get("diagnosis") not in ("schizophrenia", "healthy_control"):
            raise ValueError(f"Invalid development diagnosis: {key}")
        labels[key] = row
    return labels


def _smoking_statuses(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    result = {}
    for row in rows:
        subject = row["participant_id"]
        if subject in result:
            raise ValueError(f"Duplicate smoking participant: {subject}")
        if row["smoking_status"] not in ("smoking", "nonsmoking"):
            raise ValueError(f"Unknown smoking status: {subject}")
        result[subject] = row
    return result


def _stage_id(row: dict) -> str:
    return row.get("stage_id") or f"{row['cohort']}_{row['subject_id']}"


def regional_means_for_fortran(volume: np.ndarray, indices: list[np.ndarray]) -> np.ndarray:
    """Take regional means using the same Fortran voxel indices as the 4D scan."""
    if volume.ndim != 3 or not indices:
        raise ValueError("Expected a 3D volume and nonempty atlas regions")
    flat = volume.ravel(order="F")
    means = np.asarray([flat[index].mean() for index in indices], dtype=float)
    if not np.isfinite(means).all():
        raise ValueError("Nonfinite regional means")
    return means


def _motion_qc(root: Path, subject: str) -> tuple[dict[str, float | int], list[str]]:
    motion_root = root / "RealignParameter" / subject
    fd = np.asarray(np.loadtxt(motion_root / f"FD_Power_{subject}.txt"), dtype=float)
    rp = np.asarray(np.loadtxt(motion_root / f"rp_{subject}_rest.txt"), dtype=float)
    cov = np.asarray(np.loadtxt(root / "FunImgRWDCovs" / f"Covariables{subject}.txt"), dtype=float)
    if fd.shape != (FRAMES,) or rp.shape != (FRAMES, 6):
        raise ValueError("Motion files must have 140 frames and six realignment columns")
    if cov.ndim != 2 or cov.shape[0] != FRAMES:
        raise ValueError("Nuisance matrix must have 140 rows")
    if not (np.isfinite(fd).all() and np.isfinite(rp).all() and np.isfinite(cov).all()):
        raise ValueError("Motion or nuisance matrix contains nonfinite values")
    if np.any(fd < 0):
        raise ValueError("Framewise displacement is negative")
    values = {
        "mean_fd_power_mm": float(fd.mean()),
        "max_fd_power_mm": float(fd.max()),
        "fd_over_0_5_fraction": float(np.mean(fd > 0.5)),
        "max_translation_mm": float(np.max(np.abs(rp[:, :3]))),
        "max_rotation_degrees": float(np.max(np.abs(np.rad2deg(rp[:, 3:])))),
        "residual_nuisance_df": int(FRAMES - np.linalg.matrix_rank(cov)),
    }
    reasons = []
    if values["max_translation_mm"] > 3.0:
        reasons.append("translation_over_3mm")
    if values["max_rotation_degrees"] > 3.0:
        reasons.append("rotation_over_3deg")
    if values["fd_over_0_5_fraction"] > 0.2:
        reasons.append("high_fd_over_20_percent")
    if values["residual_nuisance_df"] < 50:
        reasons.append("nuisance_df_below_50")
    return values, reasons


def _aal_reference(atlas_path: Path, mask_path: Path) -> tuple[list[int], list[np.ndarray], np.ndarray]:
    mask_image = load_zalff(mask_path, "brain_mask", expected_affine=AFFINE)
    if mask_image.volume.shape != GRID:
        raise ValueError("Brain mask is not on the locked 61x73x61 grid")
    brain_mask = mask_image.volume > 0
    if int(brain_mask.sum()) < 10000:
        raise ValueError("Brain mask coverage is too small")
    atlas = load_zalff(atlas_path, "AAL_atlas", expected_voxel_sizes=(2, 2, 2))
    regions = resample_labels(atlas.volume, atlas.affine, GRID, AFFINE)
    region_ids = sorted(int(x) for x in np.unique(regions[brain_mask]) if x > 0)
    indices = region_indices_for_fortran(regions, brain_mask, region_ids)
    if len(region_ids) != EXPECTED_REGIONS or min(map(len, indices)) < 10:
        raise ValueError("AAL atlas or brain-mask coverage failed: expected 116 regions with >=10 voxels")
    return region_ids, indices, brain_mask


def _one_subject(
    row: dict, root: Path, region_ids: list[int], indices: list[np.ndarray], brain_mask: np.ndarray
) -> tuple[dict | None, dict]:
    subject = _stage_id(row)
    audit = {"subject_id": row["subject_id"], "stage_id": subject, "cohort": row["cohort"]}
    if row.get("eligibility", "eligible") != "eligible":
        return None, {**audit, "reasons": ["inventory_ineligible"]}
    try:
        motion, reasons = _motion_qc(root, subject)
        audit.update(motion)
        if reasons:
            return None, {**audit, "reasons": reasons}
        scan_path = root / "FunImgRWDC" / subject / "CovRegressed_4DVolume.nii"
        zalff_path = root / "Results" / "ALFF_FunImgRWDC" / f"zALFFMap_{subject}.nii"
        scan, _ = load_nifti_4d(
            scan_path, subject, expected_timepoints=FRAMES,
            expected_affine=AFFINE, expected_spatial_shape=GRID,
        )
        zalff = load_zalff(zalff_path, subject, expected_affine=AFFINE)
        if zalff.volume.shape != GRID:
            raise ValueError("zALFF shape differs from locked grid")
        if not np.isfinite(scan).all():
            raise ValueError("Nonfinite regressed scan")
        flat_scan = np.reshape(scan, (int(np.prod(GRID)), FRAMES), order="F")
        brain_indices = np.flatnonzero(brain_mask.ravel(order="F"))
        changing = float(np.mean(flat_scan[brain_indices, :].std(axis=1) > 1e-6))
        nonzero = float(np.mean(np.abs(zalff.volume[brain_mask]) > 1e-6))
        audit["brain_temporal_signal_fraction"] = changing
        audit["zalff_nonzero_brain_fraction"] = nonzero
        if changing < 0.5 or nonzero < 0.5:
            raise ValueError("Low brain temporal signal or zALFF coverage")
        series = region_timecourses(scan, indices)
        fc = connectivity_vector(series, tr=2.0, filter_band=(0.01, 0.08))
        regional_z = regional_means_for_fortran(zalff.volume, indices)
        if len(fc) != 6670 or len(regional_z) != EXPECTED_REGIONS or not np.isfinite(regional_z).all():
            raise ValueError("Invalid AAL feature dimensions or values")
        source_hash = row["source_sha256"]
        if isinstance(source_hash, dict):
            source_hash = source_hash["bold"]
        result = {
            "subject_id": row["subject_id"], "stage_id": subject, "cohort": row["cohort"],
            "site": row["cohort"], "scanner": row.get("scanner", ""), "role": row["role"],
            "diagnosis": row.get("diagnosis", "") if row["role"] == "development" else "",
            "smoking_status": row.get("smoking_status", "") if row["role"] == "development" else "",
            "source_sha256": source_hash, "staged_sha256": row.get("staged_sha256", ""),
            "scan_sha256": sha256(scan_path), "zalff_sha256": sha256(zalff_path),
            **motion, "brain_temporal_signal_fraction": changing,
            "zalff_nonzero_brain_fraction": nonzero,
        }
        edge = 0
        for left, region_left in enumerate(region_ids):
            for region_right in region_ids[left + 1:]:
                result[f"fc_{region_left}_{region_right}"] = float(fc[edge])
                edge += 1
        for index, region in enumerate(region_ids):
            result[f"zalff_{region}"] = float(regional_z[index])
        return result, {**audit, "reasons": []}
    except (FileNotFoundError, OSError, ValueError) as error:
        return None, {**audit, "reasons": [f"processing_error: {error}"]}


def extract_features(
    manifest: Path, processed_root: Path, output: Path, *,
    atlas: Path | None = None, brain_mask: Path | None = None,
    role: str = "development", development_inventory: Path | None = None,
    smoking_tsv: Path | None = None,
) -> None:
    """Write eligible subjects and a sibling JSON QC log without using test labels."""
    if role not in ("development", "external_test"):
        raise ValueError("Role must be development or external_test")
    manifest, processed_root, output = Path(manifest), Path(processed_root), Path(output)
    subjects = _manifest_subjects(manifest)
    if role == "development":
        if development_inventory is None:
            raise ValueError("Development extraction requires a separate label inventory")
        if any(row['role'] == 'development' and row['cohort'] == 'ds001461'
               for row in subjects) and smoking_tsv is None:
            raise ValueError("ds001461 development extraction requires smoking TSV")
        labels = _development_labels(Path(development_inventory))
        smoking = _smoking_statuses(Path(smoking_tsv)) if smoking_tsv else {}
        for row in subjects:
            if row["role"] != "development":
                continue
            key = (row["cohort"], row["subject_id"])
            if key not in labels:
                raise ValueError(f"Missing development label: {key}")
            row["diagnosis"] = labels[key]["diagnosis"]
            row["scanner"] = labels[key].get("scanner", "")
            if row["cohort"] == "ds001461" and smoking_tsv:
                status = smoking.get(row["subject_id"])
                if status is None:
                    raise ValueError(f"Missing smoking status: {key}")
                expected = "healthy_control" if status["diagnosis"] == "healthy controls" else status["diagnosis"]
                if expected != row["diagnosis"]:
                    raise ValueError(f"Smoking TSV diagnosis mismatch: {key}")
                row["smoking_status"] = status["smoking_status"]
            else:
                row["smoking_status"] = ""
    atlas = Path(atlas or ROOT / "artifacts/atlas/aal_spm12/AAL.nii")
    brain_mask = Path(brain_mask or processed_root / "Masks/AllResampled_BrainMask_05_91x109x91.nii")
    region_ids, indices, mask = _aal_reference(atlas, brain_mask)
    selected = [row for row in subjects if row["role"] == role]
    if not selected:
        raise ValueError(f"Manifest contains no {role} participants")
    rows, audits = [], []
    for row in selected:
        extracted, audit = _one_subject(row, processed_root, region_ids, indices, mask)
        audits.append(audit)
        if extracted is not None:
            rows.append(extracted)
    fields = [field for field in BASE_FIELDS if role != "external_test" or field != "diagnosis"]
    fields += [f"fc_{left}_{right}" for i, left in enumerate(region_ids) for right in region_ids[i + 1:]]
    fields += [f"zalff_{region}" for region in region_ids]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    qc_path = output.with_suffix(".qc.json")
    qc = {
        "role": role, "manifest_sha256": sha256(manifest), "atlas_sha256": sha256(atlas),
        "brain_mask_sha256": sha256(brain_mask), "processed_root": str(processed_root),
        "filter_hz": [0.01, 0.08], "tr_seconds": 2.0,
        "analysis_frames": FRAMES, "aal_regions": len(region_ids), "fc_edges": 6670,
        "eligible_count": len(rows), "excluded_count": len(audits) - len(rows), "records": audits,
    }
    if role == "development":
        qc["development_inventory_sha256"] = sha256(Path(development_inventory))
        if smoking_tsv:
            qc["smoking_tsv_sha256"] = sha256(Path(smoking_tsv))
    qc_path.write_text(json.dumps(qc, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(json.dumps({"output": str(output), "qc_log": str(qc_path),
                      "eligible": len(rows), "excluded": len(audits) - len(rows)}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atlas", type=Path)
    parser.add_argument("--brain-mask", type=Path)
    parser.add_argument("--role", choices=("development", "external_test"), default="development")
    parser.add_argument("--development-inventory", type=Path)
    parser.add_argument("--smoking-tsv", type=Path)
    args = parser.parse_args()
    extract_features(args.manifest, args.processed_root, args.output,
                     atlas=args.atlas, brain_mask=args.brain_mask, role=args.role,
                     development_inventory=args.development_inventory,
                     smoking_tsv=args.smoking_tsv)


if __name__ == "__main__":
    main()
