"""Training-only nested-CV test of AAL connectivity plus regional zALFF."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from capstone.data import load_zalff  # noqa: E402
from scripts.evaluate_v2_aal_svm import (  # noqa: E402
    normalised_region_means,
    read_csv,
    resample_labels,
    score_metrics,
    sha256,
)
from scripts.evaluate_v2_connectivity import (  # noqa: E402
    connectivity_vector,
    load_nifti_4d,
    region_indices_for_fortran,
    region_timecourses,
)


def fusion_model(
    seed: int,
    folds: int,
    *,
    fc_count: int = 6670,
    zalff_count: int = 116,
    fc_k: int = 50,
    zalff_k: int = 25,
) -> GridSearchCV:
    """Fit each modality's scaling and feature selection inside the CV fold."""
    if min(fc_count, zalff_count, fc_k, zalff_k) <= 0 or fc_k > fc_count or zalff_k > zalff_count:
        raise ValueError("Invalid feature counts for fusion")
    modalities = ColumnTransformer(
        [
            (
                "connectivity",
                Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=fc_k))]),
                slice(0, fc_count),
            ),
            (
                "zalff",
                Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=zalff_k))]),
                slice(fc_count, fc_count + zalff_count),
            ),
        ]
    )
    pipeline = Pipeline(
        [
            ("modalities", modalities),
            ("svm", LinearSVC(class_weight="balanced", dual=False, max_iter=10000, random_state=42)),
        ]
    )
    return GridSearchCV(
        pipeline,
        {"svm__C": [0.01, 0.1, 1.0]},
        scoring="balanced_accuracy",
        cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed),
        n_jobs=1,
        refit=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "metadata" / "split_seed42_tuning.csv")
    parser.add_argument("--zalff", type=Path, default=ROOT / "artifacts" / "hpc_transfer_2026-11-02" / "data" / "zalff")
    parser.add_argument("--zalff-hashes", type=Path, default=ROOT / "metadata" / "cohort_3mm_zalff_sha256.csv")
    parser.add_argument("--dpabi", type=Path, default=Path(r"E:\MRI data\raw\cobre_schizconnect\cohort\dpabi_motion_qc"))
    parser.add_argument("--atlas", type=Path, default=ROOT / "artifacts" / "atlas" / "aal_spm12" / "AAL.nii")
    parser.add_argument("--censor-fd-above", type=float, choices=[0.5], default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "v2" / "aal_fc_zalff_fusion_train_cv.json")
    args = parser.parse_args()
    rows = read_csv(args.split)
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    if len(rows) != 83 or len(training) != 68 or len(validation) != 15:
        raise ValueError("Expected the fixed 68/15 development split")
    if len({row["subject_id"] for row in rows}) != 83:
        raise ValueError("Duplicate development subject ID")
    expected_hashes = {row["subject_id"]: row["sha256"] for row in read_csv(args.zalff_hashes)}
    reference = load_zalff(args.zalff / f"{training[0]['subject_id']}.nii", training[0]["subject_id"])
    brain_mask = reference.volume != 0
    atlas = load_zalff(args.atlas, "AAL_SPM12", expected_voxel_sizes=(2.0, 2.0, 2.0))
    regions = resample_labels(atlas.volume, atlas.affine, reference.volume.shape, reference.affine)
    region_ids = sorted(int(value) for value in np.unique(regions[brain_mask]) if value)
    if len(region_ids) != 116:
        raise ValueError("Expected 116 AAL regions")
    fc_indices = region_indices_for_fortran(regions, brain_mask, region_ids)
    zalff_indices = [np.flatnonzero((regions == region) & brain_mask) for region in region_ids]
    if min(len(index) for index in fc_indices) < 10:
        raise ValueError("Atlas has a region with fewer than 10 brain voxels")
    features = []
    scan_hashes = {}
    clean_frames = {}
    for number, row in enumerate(training, start=1):
        subject = row["subject_id"]
        zalff_path = args.zalff / f"{subject}.nii"
        if sha256(zalff_path) != expected_hashes[subject]:
            raise ValueError(f"{subject} zALFF reference hash mismatch")
        zalff = load_zalff(zalff_path, subject, expected_affine=reference.affine).volume
        regional_zalff = normalised_region_means(zalff, brain_mask, zalff_indices)
        scan_path = args.dpabi / "FunImgARCWD" / subject / "Detrend_4DVolume.nii"
        scan, _ = load_nifti_4d(
            scan_path,
            subject,
            expected_affine=reference.affine,
            expected_spatial_shape=reference.volume.shape,
        )
        regional_series = region_timecourses(scan, fc_indices)
        keep = None
        if args.censor_fd_above is not None:
            fd_path = args.dpabi / "RealignParameter" / subject / f"FD_Power_{subject}.txt"
            fd = np.loadtxt(fd_path)
            if fd.shape != (140,):
                raise ValueError(f"{subject} framewise displacement length is not 140")
            keep = fd <= args.censor_fd_above
            clean_frames[subject] = int(keep.sum())
        regional_fc = connectivity_vector(regional_series, keep_frames=keep)
        features.append(np.concatenate([regional_fc, regional_zalff]))
        del scan
        scan_hashes[subject] = sha256(scan_path)
        if number % 10 == 0 or number == len(training):
            print(f"EXTRACTED {number}/{len(training)}", flush=True)
    features = np.asarray(features)
    if features.shape != (68, 6786) or not np.isfinite(features).all():
        raise ValueError("Invalid fusion feature matrix")
    targets = np.asarray([int(row["diagnosis"] == "schizophrenia") for row in training])
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    out_of_fold = np.full((3, 68), np.nan)
    selected = []
    for fold, (fit, holdout) in enumerate(outer.split(features, targets)):
        model = fusion_model(seed=1000 + fold, folds=3)
        model.fit(features[fit], targets[fit])
        out_of_fold[fold // 5, holdout] = model.decision_function(features[holdout])
        selected.append({"repeat": fold // 5 + 1, "fold": fold % 5 + 1, "C": model.best_params_["svm__C"]})
    if not np.isfinite(out_of_fold).all():
        raise AssertionError("Missing outer-fold fusion score")
    repeats = [score_metrics(targets, scores) for scores in out_of_fold]
    output = {
        "analysis_scope": "training_only_exploratory",
        "test_subjects_used": 0,
        "validation_subjects_used": 0,
        "train_subjects": 68,
        "atlas_sha256": sha256(args.atlas),
        "scan_sha256": scan_hashes,
        "motion_censor_threshold_mm": args.censor_fd_above,
        "clean_frames": clean_frames,
        "method": "50 AAL connectivity edges plus 25 AAL zALFF means selected inside each CV fit; balanced linear SVM",
        "outer_cv": {
            "design": "3 repeats x 5 stratified folds; inner 3-fold tuning of C",
            "repeat_metrics": repeats,
            "mean_balanced_accuracy": float(np.mean([x["balanced_accuracy"] for x in repeats])),
            "mean_roc_auc": float(np.mean([x["roc_auc"] for x in repeats])),
            "selected_parameters": selected,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print("CV", json.dumps({k: output["outer_cv"][k] for k in ("mean_balanced_accuracy", "mean_roc_auc", "repeat_metrics")}, sort_keys=True))
    print("OUTPUT", args.output)


if __name__ == "__main__":
    main()
