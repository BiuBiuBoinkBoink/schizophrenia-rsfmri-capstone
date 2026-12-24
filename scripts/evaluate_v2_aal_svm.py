"""Evaluate AAL-region zALFF and fALFF means with nested-CV linear SVMs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as element_tree

import numpy as np
from scipy.ndimage import affine_transform
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capstone.data import load_zalff  # noqa: E402


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resample_labels(
    atlas: np.ndarray,
    atlas_affine: np.ndarray,
    target_shape: tuple[int, int, int],
    target_affine: np.ndarray,
) -> np.ndarray:
    """Map a pre-aligned atlas onto the zALFF grid with nearest neighbours."""
    output_to_input = np.linalg.inv(atlas_affine) @ target_affine
    mapped = affine_transform(
        atlas,
        matrix=output_to_input[:3, :3],
        offset=output_to_input[:3, 3],
        output_shape=target_shape,
        order=0,
        mode="constant",
        cval=0,
        prefilter=False,
    )
    if not np.allclose(mapped, np.rint(mapped)):
        raise ValueError("Atlas resampling did not preserve integer region IDs")
    return mapped.astype(np.int32)


def normalised_region_means(
    volume: np.ndarray,
    brain_mask: np.ndarray,
    region_indices: list[np.ndarray],
) -> np.ndarray:
    if not np.array_equal(volume != 0, brain_mask):
        raise ValueError("Subject foreground differs from the shared brain mask")
    foreground = volume[brain_mask]
    spread = float(foreground.std())
    if spread <= 1e-8:
        raise ValueError("Subject foreground has no variation")
    normalised = np.zeros_like(volume, dtype=np.float32)
    normalised[brain_mask] = (foreground - foreground.mean()) / spread
    flat = normalised.ravel()
    return np.asarray([float(flat[index].mean()) for index in region_indices])


def score_metrics(targets: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    predictions = (scores >= 0.0).astype(int)
    tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=[0, 1]).ravel()
    return {
        "n": int(len(targets)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(targets, scores)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "true_positive": int(tp),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
    }


def tuned_svm(seed: int, inner_folds: int) -> GridSearchCV:
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("select", SelectKBest(score_func=f_classif)),
            (
                "svm",
                LinearSVC(
                    class_weight="balanced",
                    dual=False,
                    max_iter=10000,
                    random_state=42,
                ),
            ),
        ]
    )
    return GridSearchCV(
        pipeline,
        {"select__k": [10, 25, 50, "all"], "svm__C": [0.01, 0.1, 1.0, 10.0]},
        scoring="balanced_accuracy",
        cv=StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed),
        n_jobs=1,
        refit=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", type=Path, default=ROOT / "metadata" / "split_seed42_tuning.csv"
    )
    parser.add_argument(
        "--hashes", type=Path, default=ROOT / "metadata" / "cohort_3mm_zalff_sha256.csv"
    )
    parser.add_argument(
        "--volumes", type=Path, default=ROOT / "artifacts" / "hpc_transfer_2026-11-02" / "data" / "zalff"
    )
    parser.add_argument(
        "--falff-volumes",
        type=Path,
        default=Path(
            r"E:\MRI data\raw\cobre_schizconnect\cohort\dpabi_motion_qc\ResultsS\fALFF_FunImgARCWD"
        ),
    )
    parser.add_argument("--modality", choices=("zalff", "falff", "both"), default="zalff")
    parser.add_argument(
        "--atlas", type=Path, default=ROOT / "artifacts" / "atlas" / "aal_spm12" / "AAL.nii"
    )
    parser.add_argument(
        "--atlas-xml", type=Path, default=ROOT / "artifacts" / "atlas" / "aal_spm12" / "AAL.xml"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs" / "v2" / "aal_svm_baseline.json"
    )
    args = parser.parse_args()
    rows = read_csv(args.split)
    train_rows = [row for row in rows if row["split"] == "train"]
    validation_rows = [row for row in rows if row["split"] == "validation"]
    if len(rows) != 83 or len(train_rows) != 68 or len(validation_rows) != 15:
        raise ValueError("Expected the blinded-test 68/15 development manifest")
    if len({row["subject_id"] for row in rows}) != 83:
        raise ValueError("Duplicate development subject ID")
    expected_hashes = {row["subject_id"]: row["sha256"] for row in read_csv(args.hashes)}
    ordered_rows = train_rows + validation_rows
    first_path = args.volumes / f"{ordered_rows[0]['subject_id']}.nii"
    reference = load_zalff(first_path, ordered_rows[0]["subject_id"])
    brain_mask = reference.volume != 0
    atlas = load_zalff(args.atlas, "AAL_SPM12", expected_voxel_sizes=(2.0, 2.0, 2.0))
    region_map = resample_labels(
        atlas.volume, atlas.affine, reference.volume.shape, reference.affine
    )
    labels = {
        int(node.findtext("index")): node.findtext("name")
        for node in element_tree.parse(args.atlas_xml).getroot().iter("label")
    }
    region_ids = sorted(int(value) for value in np.unique(region_map[brain_mask]) if value)
    if len(region_ids) != 116 or any(region not in labels for region in region_ids):
        raise ValueError("Expected all 116 named AAL SPM12 regions")
    region_indices = [
        np.flatnonzero((region_map == region) & brain_mask)
        for region in region_ids
    ]
    if min(len(indices) for indices in region_indices) < 10:
        raise ValueError("An AAL region has insufficient voxel overlap")
    if np.any((region_map > 0) & ~brain_mask):
        raise ValueError("Atlas extends outside the shared zALFF foreground")

    features = []
    falff_hashes = {}
    for row in ordered_rows:
        subject = row["subject_id"]
        path = args.volumes / f"{subject}.nii"
        if sha256(path) != expected_hashes[subject]:
            raise ValueError(f"{subject} file hash differs from the locked manifest")
        volume = load_zalff(path, subject, expected_affine=reference.affine).volume
        modality_features = []
        if args.modality in ("zalff", "both"):
            modality_features.append(normalised_region_means(volume, brain_mask, region_indices))
        if args.modality in ("falff", "both"):
            falff_path = args.falff_volumes / f"szfALFFMap_{subject}.nii"
            falff = load_zalff(falff_path, subject, expected_affine=reference.affine).volume
            modality_features.append(normalised_region_means(falff, brain_mask, region_indices))
            falff_hashes[subject] = sha256(falff_path)
        features.append(np.concatenate(modality_features))
    features = np.stack(features)
    feature_count = 232 if args.modality == "both" else 116
    if features.shape != (83, feature_count) or not np.isfinite(features).all():
        raise ValueError("Invalid AAL feature matrix")
    diagnosis_labels = {"healthy_control": 0, "schizophrenia": 1}
    train_targets = np.asarray([diagnosis_labels[row["diagnosis"]] for row in train_rows])
    validation_targets = np.asarray([diagnosis_labels[row["diagnosis"]] for row in validation_rows])
    train_features = features[:68]
    validation_features = features[68:]

    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    out_of_fold = np.full((3, 68), np.nan)
    fold_results = []
    for fold_number, (fit_indices, holdout_indices) in enumerate(
        outer.split(train_features, train_targets)
    ):
        model = tuned_svm(seed=1000 + fold_number, inner_folds=3)
        model.fit(train_features[fit_indices], train_targets[fit_indices])
        scores = model.decision_function(train_features[holdout_indices])
        out_of_fold[fold_number // 5, holdout_indices] = scores
        fold_results.append(
            {
                "repeat": fold_number // 5 + 1,
                "fold": fold_number % 5 + 1,
                "selected_k": model.best_params_["select__k"],
                "selected_C": model.best_params_["svm__C"],
                "metrics": score_metrics(train_targets[holdout_indices], scores),
            }
        )
    if not np.isfinite(out_of_fold).all():
        raise AssertionError("Missing outer-fold scores")
    repeated_metrics = [score_metrics(train_targets, scores) for scores in out_of_fold]
    final_model = tuned_svm(seed=42, inner_folds=5)
    final_model.fit(train_features, train_targets)
    validation_scores = final_model.decision_function(validation_features)
    selected_indices = final_model.best_estimator_.named_steps["select"].get_support(indices=True)

    output = {
        "analysis_scope": "development_only_exploratory",
        "test_subjects_used": 0,
        "modality": args.modality,
        "falff_file_hashes": falff_hashes,
        "atlas": "AAL_SPM12_MNIColin27",
        "atlas_sha256": sha256(args.atlas),
        "atlas_xml_sha256": sha256(args.atlas_xml),
        "atlas_regions": 116,
        "atlas_coverage_of_common_zalff_mask": float(np.mean(region_map[brain_mask] > 0)),
        "minimum_region_voxels_in_mask": min(len(indices) for indices in region_indices),
        "features": "per_subject_standardised_nonzero_map_mean_by_AAL_region",
        "model": "standard_scaler_then_fold_internal_ANOVA_selection_then_balanced_linear_SVM",
        "decision_threshold": 0.0,
        "outer_cv": {
            "design": "3 repeats of 5-fold stratified CV on 68 train participants; inner 3-fold tuning",
            "repeat_metrics": repeated_metrics,
            "mean_balanced_accuracy": float(np.mean([r["balanced_accuracy"] for r in repeated_metrics])),
            "mean_roc_auc": float(np.mean([r["roc_auc"] for r in repeated_metrics])),
            "folds": fold_results,
        },
        "validation": {
            "note": "Exploratory; the 15 validation participants informed earlier CNN work",
            "selected_C": final_model.best_params_["svm__C"],
            "selected_k": final_model.best_params_["select__k"],
            "selected_region_ids": [region_ids[int(index) % 116] for index in selected_indices],
            "selected_region_names": [labels[region_ids[int(index) % 116]] for index in selected_indices],
            "selected_feature_modalities": [
                "falff" if args.modality == "both" and int(index) >= 116 else
                "falff" if args.modality == "falff" else "zalff"
                for index in selected_indices
            ],
            "metrics": score_metrics(validation_targets, validation_scores),
            "scores": [
                {"subject_id": row["subject_id"], "target": int(target), "score": float(score)}
                for row, target, score in zip(
                    validation_rows, validation_targets, validation_scores, strict=True
                )
            ],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print("CV", json.dumps({k: output["outer_cv"][k] for k in ("mean_balanced_accuracy", "mean_roc_auc", "repeat_metrics")}, sort_keys=True))
    print("VALIDATION", json.dumps({k: output["validation"][k] for k in ("selected_C", "selected_k", "metrics")}, sort_keys=True))
    print("ATLAS", json.dumps({k: output[k] for k in ("atlas_regions", "atlas_coverage_of_common_zalff_mask", "minimum_region_voxels_in_mask")}, sort_keys=True))
    print("OUTPUT", args.output)


if __name__ == "__main__":
    main()
