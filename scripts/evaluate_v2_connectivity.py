"""Development-only AAL functional connectivity and motion baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import spearmanr
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from capstone.data import NIFTI_DTYPES, _nifti_endian, load_zalff  # noqa: E402
from scripts.evaluate_v2_aal_svm import (  # noqa: E402
    read_csv,
    resample_labels,
    score_metrics,
    sha256,
)


def load_nifti_4d(
    path: Path,
    subject_id: str,
    *,
    expected_timepoints: int = 140,
    expected_affine: np.ndarray | None = None,
    expected_spatial_shape: tuple[int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Memory-map a validated uncompressed 4D NIfTI in spatial/time order."""
    path = Path(path)
    if path.suffix.casefold() != ".nii" or not path.is_file():
        raise ValueError(f"{subject_id} 4D NIfTI file is absent or not .nii: {path}")
    with path.open("rb") as stream:
        header = stream.read(348)
    endian = _nifti_endian(header, subject_id)
    dimensions = struct.unpack(endian + "8h", header[40:56])
    if dimensions[0] != 4:
        raise ValueError(f"{subject_id} scan is not four-dimensional")
    shape = tuple(int(value) for value in dimensions[1:5])
    if any(value <= 0 for value in shape):
        raise ValueError(f"{subject_id} scan has invalid dimensions")
    if shape[3] != expected_timepoints:
        raise ValueError(f"{subject_id} scan has {shape[3]} timepoints")
    if expected_spatial_shape is not None and shape[:3] != expected_spatial_shape:
        raise ValueError(f"{subject_id} scan spatial shape differs from reference")
    pixel_dimensions = struct.unpack(endian + "8f", header[76:108])
    if not np.allclose(pixel_dimensions[1:5], (3, 3, 3, 2), atol=1e-4, rtol=0):
        raise ValueError(f"{subject_id} scan voxel sizes or TR differ from expected")
    if struct.unpack(endian + "h", header[254:256])[0] <= 0:
        raise ValueError(f"{subject_id} scan lacks an sform affine")
    affine = np.eye(4, dtype=float)
    for index, offset in enumerate((280, 296, 312)):
        affine[index] = struct.unpack(endian + "4f", header[offset : offset + 16])
    if expected_affine is not None and not np.allclose(
        affine, expected_affine, atol=1e-4, rtol=0
    ):
        raise ValueError(f"{subject_id} scan affine differs from reference")
    datatype = struct.unpack(endian + "h", header[70:72])[0]
    if datatype not in NIFTI_DTYPES:
        raise ValueError(f"{subject_id} unsupported NIfTI datatype {datatype}")
    slope, intercept = struct.unpack(endian + "2f", header[112:120])
    if slope not in (0.0, 1.0) or intercept != 0.0:
        raise ValueError(f"{subject_id} unexpected NIfTI data scaling")
    offset = int(struct.unpack(endian + "f", header[108:112])[0])
    expected_bytes = offset + int(np.prod(shape)) * np.dtype(endian + NIFTI_DTYPES[datatype]).itemsize
    if path.stat().st_size < expected_bytes:
        raise ValueError(f"{subject_id} scan file is truncated")
    data = np.memmap(
        path,
        dtype=endian + NIFTI_DTYPES[datatype],
        mode="r",
        offset=offset,
        shape=shape,
        order="F",
    )
    return data, affine


def region_timecourses(
    volume4d: np.ndarray, region_indices: list[np.ndarray]
) -> np.ndarray:
    if volume4d.ndim != 4 or not region_indices:
        raise ValueError("Expected a 4D scan and nonempty atlas regions")
    flat = np.reshape(
        volume4d, (int(np.prod(volume4d.shape[:3])), volume4d.shape[3]), order="F"
    )
    series = np.column_stack([flat[indices, :].mean(axis=0) for indices in region_indices])
    if not np.isfinite(series).all():
        raise ValueError("Nonfinite AAL region time series")
    return series


def region_indices_for_fortran(
    regions: np.ndarray, brain_mask: np.ndarray, region_ids: list[int]
) -> list[np.ndarray]:
    """Match atlas voxels to the Fortran spatial order used by NIfTI data."""
    if regions.shape != brain_mask.shape:
        raise ValueError("Atlas and brain mask shapes differ")
    return [
        np.flatnonzero(((regions == region) & brain_mask).ravel(order="F")).astype(np.intp)
        for region in region_ids
    ]


def connectivity_vector(
    timecourses: np.ndarray,
    *,
    tr: float = 2.0,
    filter_band: tuple[float, float] | None = (0.01, 0.08),
    keep_frames: np.ndarray | None = None,
) -> np.ndarray:
    if timecourses.ndim != 2 or timecourses.shape[0] < 4:
        raise ValueError("Expected time x region data with at least four frames")
    if not np.isfinite(timecourses).all():
        raise ValueError("Nonfinite regional time series")
    series = np.asarray(timecourses, dtype=np.float64)
    if filter_band is not None:
        low, high = filter_band
        if not 0 < low < high < 0.5 / tr:
            raise ValueError("Invalid temporal filter limits")
        filter_coefficients = butter(2, [low, high], btype="bandpass", fs=1 / tr, output="sos")
        series = sosfiltfilt(filter_coefficients, series, axis=0)
    if keep_frames is not None:
        keep = np.asarray(keep_frames, dtype=bool)
        if keep.shape != (len(series),) or int(keep.sum()) < 30:
            raise ValueError("Expected at least 30 clean frames and a matching frame mask")
        series = series[keep]
    if np.any(series.std(axis=0) <= 1e-8):
        raise ValueError("A region has a constant time series")
    correlations = np.corrcoef(series, rowvar=False)
    upper = np.triu_indices(series.shape[1], k=1)
    values = np.arctanh(np.clip(correlations[upper], -0.999999, 0.999999))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite functional connectivity")
    return values


def motion_features(framewise_displacement: np.ndarray) -> np.ndarray:
    values = np.asarray(framewise_displacement, dtype=float).reshape(-1)
    if len(values) < 4 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid framewise displacement series")
    return np.array([float(values.mean()), float(np.mean(values > 0.5))])


def connectivity_model(seed: int, folds: int) -> GridSearchCV:
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("select", SelectKBest(score_func=f_classif)),
            ("svm", LinearSVC(class_weight="balanced", dual=False, max_iter=10000)),
        ]
    )
    return GridSearchCV(
        pipeline,
        {"select__k": [50, 200, 500], "svm__C": [0.01, 0.1, 1.0]},
        scoring="balanced_accuracy",
        cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed),
        n_jobs=1,
        refit=True,
    )


def motion_model() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000)),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "metadata" / "split_seed42_tuning.csv")
    parser.add_argument(
        "--zalff", type=Path,
        default=ROOT / "artifacts" / "hpc_transfer_2026-11-02" / "data" / "zalff",
    )
    parser.add_argument(
        "--zalff-hashes", type=Path,
        default=ROOT / "metadata" / "cohort_3mm_zalff_sha256.csv",
    )
    parser.add_argument(
        "--dpabi", type=Path,
        default=Path(r"E:\MRI data\raw\cobre_schizconnect\cohort\dpabi_motion_qc"),
    )
    parser.add_argument(
        "--atlas", type=Path,
        default=ROOT / "artifacts" / "atlas" / "aal_spm12" / "AAL.nii",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "runs" / "v2" / "aal_connectivity_baseline.json",
    )
    args = parser.parse_args()
    rows = read_csv(args.split)
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    if len(rows) != 83 or len(training) != 68 or len(validation) != 15:
        raise ValueError("Expected the locked development split of 68 train and 15 validation")
    if len({row["subject_id"] for row in rows}) != 83:
        raise ValueError("Duplicate development subject ID")
    ordered = training + validation
    expected_hashes = {row["subject_id"]: row["sha256"] for row in read_csv(args.zalff_hashes)}
    reference = load_zalff(args.zalff / f"{ordered[0]['subject_id']}.nii", ordered[0]["subject_id"])
    brain_mask = reference.volume != 0
    atlas = load_zalff(args.atlas, "AAL_SPM12", expected_voxel_sizes=(2.0, 2.0, 2.0))
    regions = resample_labels(
        atlas.volume, atlas.affine, reference.volume.shape, reference.affine
    )
    region_ids = sorted(int(value) for value in np.unique(regions[brain_mask]) if value)
    if len(region_ids) != 116:
        raise ValueError("Expected 116 named AAL regions inside the common brain mask")
    indices = region_indices_for_fortran(regions, brain_mask, region_ids)
    if min(len(index) for index in indices) < 10:
        raise ValueError("Atlas has a region with fewer than 10 brain voxels")
    features = []
    motion = []
    scan_hashes = {}
    for item, row in enumerate(ordered, start=1):
        subject = row["subject_id"]
        zalff_path = args.zalff / f"{subject}.nii"
        if sha256(zalff_path) != expected_hashes[subject]:
            raise ValueError(f"{subject} zALFF reference hash mismatch")
        scan_path = args.dpabi / "FunImgARCWD" / subject / "Detrend_4DVolume.nii"
        scan, _ = load_nifti_4d(
            scan_path,
            subject,
            expected_affine=reference.affine,
            expected_spatial_shape=reference.volume.shape,
        )
        series = region_timecourses(scan, indices)
        features.append(connectivity_vector(series))
        del scan
        fd_path = args.dpabi / "RealignParameter" / subject / f"FD_Power_{subject}.txt"
        fd = np.loadtxt(fd_path)
        if fd.shape != (140,):
            raise ValueError(f"{subject} framewise displacement length is not 140")
        motion.append(motion_features(fd))
        scan_hashes[subject] = sha256(scan_path)
        if item % 10 == 0 or item == len(ordered):
            print(f"EXTRACTED {item}/{len(ordered)}", flush=True)
    features = np.asarray(features)
    motion = np.asarray(motion)
    if features.shape != (83, 6670) or motion.shape != (83, 2):
        raise ValueError("Unexpected development feature shape")
    labels = {"healthy_control": 0, "schizophrenia": 1}
    targets = np.asarray([labels[row["diagnosis"]] for row in ordered])
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    oof_fc = np.full((3, 68), np.nan)
    oof_motion = np.full((3, 68), np.nan)
    chosen = []
    for fold, (fit, holdout) in enumerate(outer.split(features[:68], targets[:68])):
        selected = connectivity_model(seed=1000 + fold, folds=3)
        selected.fit(features[fit], targets[fit])
        movement = motion_model()
        movement.fit(motion[fit], targets[fit])
        repeat = fold // 5
        oof_fc[repeat, holdout] = selected.decision_function(features[holdout])
        oof_motion[repeat, holdout] = movement.decision_function(motion[holdout])
        chosen.append({"repeat": repeat + 1, "fold": fold % 5 + 1, **selected.best_params_})
    if not np.isfinite(oof_fc).all() or not np.isfinite(oof_motion).all():
        raise AssertionError("Missing outer-fold predictions")
    final_fc = connectivity_model(seed=42, folds=5)
    final_fc.fit(features[:68], targets[:68])
    final_motion = motion_model()
    final_motion.fit(motion[:68], targets[:68])

    def summarise_oof(scores: np.ndarray) -> dict[str, object]:
        repeats = [score_metrics(targets[:68], value) for value in scores]
        return {
            "repeat_metrics": repeats,
            "mean_balanced_accuracy": float(np.mean([r["balanced_accuracy"] for r in repeats])),
            "mean_roc_auc": float(np.mean([r["roc_auc"] for r in repeats])),
            "mean_score_fd_spearman": float(np.mean([
                spearmanr(value, motion[:68, 0]).statistic for value in scores
            ])),
        }

    fc_validation_scores = final_fc.decision_function(features[68:])
    motion_validation_scores = final_motion.decision_function(motion[68:])
    result = {
        "analysis_scope": "development_only_exploratory",
        "test_subjects_used": 0,
        "train_subjects": 68,
        "validation_subjects": 15,
        "atlas": "AAL_SPM12_MNIColin27",
        "atlas_sha256": sha256(args.atlas),
        "region_count": 116,
        "connection_count": 6670,
        "timepoints": 140,
        "tr_seconds": 2.0,
        "filter_hz": [0.01, 0.08],
        "connectivity": "Pearson_correlation_then_Fisher_z_upper_triangle",
        "motion_features": ["mean_Power_FD", "fraction_Power_FD_above_0.5mm"],
        "scan_sha256": scan_hashes,
        "outer_cv": {
            "design": "3 repeats x 5 stratified folds on 68 train people; inner 3-fold tuning for FC",
            "connectivity": summarise_oof(oof_fc),
            "motion_only": summarise_oof(oof_motion),
            "selected_parameters": chosen,
        },
        "validation": {
            "note": "Exploratory, as these 15 people informed prior V2 work",
            "connectivity": score_metrics(targets[68:], fc_validation_scores),
            "motion_only": score_metrics(targets[68:], motion_validation_scores),
            "selected_parameters": final_fc.best_params_,
            "scores": [
                {
                    "subject_id": row["subject_id"],
                    "target": int(target),
                    "connectivity_score": float(fc_score),
                    "motion_score": float(motion_score),
                    "mean_fd": float(fd),
                }
                for row, target, fc_score, motion_score, fd in zip(
                    validation, targets[68:], fc_validation_scores,
                    motion_validation_scores, motion[68:, 0], strict=True
                )
            ],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print("CV", json.dumps({
        "connectivity": result["outer_cv"]["connectivity"],
        "motion_only": result["outer_cv"]["motion_only"],
    }, sort_keys=True))
    print("VALIDATION", json.dumps({
        "connectivity": result["validation"]["connectivity"],
        "motion_only": result["validation"]["motion_only"],
    }, sort_keys=True))
    print("OUTPUT", args.output)


if __name__ == "__main__":
    main()
