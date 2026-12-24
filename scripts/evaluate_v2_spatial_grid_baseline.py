"""Audit zALFF inputs and evaluate a development-only spatial-grid baseline.

This is an exploratory baseline, not an anatomical-atlas analysis. It never
extracts features from or scores the locked test participants.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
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


def spatial_grid_features(volume: np.ndarray, divisions: int = 4) -> np.ndarray:
    """Mean zALFF in pre-specified equal-width spatial cells.

    Zero background is excluded from each cell. Empty cells receive zero.
    Feature locations are fixed before inspecting diagnosis labels.
    """
    if volume.ndim != 3 or divisions < 1:
        raise ValueError("Expected a three-dimensional volume and positive divisions")
    foreground = volume != 0
    values = volume[foreground]
    if values.size == 0 or float(values.std()) <= 1e-8:
        raise ValueError("Volume has no varying foreground")
    scaled = np.zeros_like(volume, dtype=np.float32)
    scaled[foreground] = (values - values.mean()) / values.std()
    boundaries = [np.linspace(0, n, divisions + 1, dtype=int) for n in volume.shape]
    features = []
    for i in range(divisions):
        for j in range(divisions):
            for k in range(divisions):
                cell = scaled[
                    boundaries[0][i] : boundaries[0][i + 1],
                    boundaries[1][j] : boundaries[1][j + 1],
                    boundaries[2][k] : boundaries[2][k + 1],
                ]
                present = foreground[
                    boundaries[0][i] : boundaries[0][i + 1],
                    boundaries[1][j] : boundaries[1][j + 1],
                    boundaries[2][k] : boundaries[2][k + 1],
                ]
                features.append(float(cell[present].mean()) if present.any() else 0.0)
    return np.asarray(features, dtype=np.float64)


def metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int]:
    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=[0, 1]).ravel()
    return {
        "n": int(len(targets)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "true_positive": int(tp),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
    }


def tuned_model(seed: int, folds: int = 3) -> GridSearchCV:
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=5000, class_weight="balanced", solver="liblinear"
                ),
            ),
        ]
    )
    return GridSearchCV(
        pipeline,
        {"classifier__C": [0.01, 0.1, 1.0, 10.0]},
        scoring="balanced_accuracy",
        cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed),
        n_jobs=1,
        refit=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", type=Path, default=ROOT / "metadata" / "split_seed42.csv"
    )
    parser.add_argument(
        "--hashes", type=Path, default=ROOT / "metadata" / "cohort_3mm_zalff_sha256.csv"
    )
    parser.add_argument(
        "--volumes", type=Path, default=ROOT / "artifacts" / "hpc_transfer_2026-11-02" / "data" / "zalff"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs" / "v2" / "spatial_grid_baseline.json"
    )
    args = parser.parse_args()

    rows = read_csv(args.split)
    expected = {r["subject_id"]: r for r in read_csv(args.hashes)}
    if len(rows) != 98 or len({r["subject_id"] for r in rows}) != 98:
        raise ValueError("Expected the locked 98 unique participants")
    if {r["subject_id"] for r in rows} != set(expected):
        raise ValueError("Split and hash manifest subject IDs differ")
    split_counts = {name: sum(r["split"] == name for r in rows) for name in ("train", "validation", "test")}
    if split_counts != {"train": 68, "validation": 15, "test": 15}:
        raise ValueError(f"Unexpected locked split: {split_counts}")

    features: dict[str, np.ndarray] = {}
    audit = []
    reference_affine = None
    for row in rows:
        subject = row["subject_id"]
        path = args.volumes / f"{subject}.nii"
        if sha256(path) != expected[subject]["sha256"]:
            raise ValueError(f"{subject} file hash differs from the locked manifest")
        loaded = load_zalff(path, subject, expected_affine=reference_affine)
        if reference_affine is None:
            reference_affine = loaded.affine
        volume = loaded.volume
        if volume.shape != (61, 73, 61):
            raise ValueError(f"{subject} unexpected shape {volume.shape}")
        nonzero = volume[volume != 0]
        audit.append(
            {
                "subject_id": subject,
                "split": row["split"],
                "nonzero_voxels": int(nonzero.size),
                "foreground_mean": float(nonzero.mean()),
                "foreground_std": float(nonzero.std()),
            }
        )
        if row["split"] != "test":
            features[subject] = spatial_grid_features(volume)

    development = [r for r in rows if r["split"] != "test"]
    train = [r for r in development if r["split"] == "train"]
    validation = [r for r in development if r["split"] == "validation"]
    labels = {"healthy_control": 0, "schizophrenia": 1}
    x_train = np.stack([features[r["subject_id"]] for r in train])
    y_train = np.asarray([labels[r["diagnosis"]] for r in train])
    x_validation = np.stack([features[r["subject_id"]] for r in validation])
    y_validation = np.asarray([labels[r["diagnosis"]] for r in validation])

    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    fold_results = []
    repeat_probabilities = np.full((3, len(train)), np.nan)
    for fold_number, (train_idx, holdout_idx) in enumerate(outer.split(x_train, y_train)):
        repeat = fold_number // 5
        fit = tuned_model(seed=1000 + fold_number)
        fit.fit(x_train[train_idx], y_train[train_idx])
        probabilities = fit.predict_proba(x_train[holdout_idx])[:, 1]
        repeat_probabilities[repeat, holdout_idx] = probabilities
        fold_results.append(
            {
                "repeat": repeat + 1,
                "fold": fold_number % 5 + 1,
                "selected_C": float(fit.best_params_["classifier__C"]),
                "holdout_subject_ids": [train[i]["subject_id"] for i in holdout_idx],
                "metrics": metrics(y_train[holdout_idx], probabilities),
            }
        )
    if not np.isfinite(repeat_probabilities).all():
        raise AssertionError("Some training participants lack outer-fold predictions")
    repeated_cv = [metrics(y_train, p) for p in repeat_probabilities]

    final_model = tuned_model(seed=42, folds=5)
    final_model.fit(x_train, y_train)
    validation_probabilities = final_model.predict_proba(x_validation)[:, 1]
    result = {
        "analysis_scope": "development_only_exploratory",
        "feature_type": "fixed_4x4x4_spatial_grid_mean_zALFF_not_anatomical_atlas",
        "n_features": int(x_train.shape[1]),
        "split_counts": split_counts,
        "locked_test_features_extracted": False,
        "decision_threshold": 0.5,
        "selection_metric": "inner_cv_balanced_accuracy",
        "candidate_C": [0.01, 0.1, 1.0, 10.0],
        "outer_cv": {
            "design": "3 repeats of 5-fold stratified CV on 68 train participants; inner 3-fold tuning",
            "repeat_metrics": repeated_cv,
            "mean_balanced_accuracy": float(np.mean([r["balanced_accuracy"] for r in repeated_cv])),
            "mean_roc_auc": float(np.mean([r["roc_auc"] for r in repeated_cv])),
            "folds": fold_results,
        },
        "validation": {
            "note": "Exploratory: these same 15 validation participants informed earlier CNN work",
            "model_selected_C": float(final_model.best_params_["classifier__C"]),
            "metrics": metrics(y_validation, validation_probabilities),
            "predictions": [
                {"subject_id": r["subject_id"], "target": int(y), "probability": float(p)}
                for r, y, p in zip(validation, y_validation, validation_probabilities, strict=True)
            ],
        },
        "input_audit": {
            "sha256_verified_subjects": len(audit),
            "affine_and_shape_matched_subjects": len(audit),
            "nonzero_voxels_min": min(r["nonzero_voxels"] for r in audit),
            "nonzero_voxels_max": max(r["nonzero_voxels"] for r in audit),
            "foreground_std_min": min(r["foreground_std"] for r in audit),
            "foreground_std_max": max(r["foreground_std"] for r in audit),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(json.dumps({k: result[k] for k in ("feature_type", "input_audit", "outer_cv", "validation") if k != "outer_cv" and k != "validation"}, sort_keys=True))
    print("CV", json.dumps({k: result["outer_cv"][k] for k in ("mean_balanced_accuracy", "mean_roc_auc", "repeat_metrics")}, sort_keys=True))
    print("VALIDATION", json.dumps({k: result["validation"][k] for k in ("model_selected_C", "metrics")}, sort_keys=True))
    print("OUTPUT", args.output)


if __name__ == "__main__":
    main()
