"""Compare pretrained and V2 checkpoint representations on development data."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.data import load_zalff  # noqa: E402
from capstone.evaluation import summarise_probabilities  # noqa: E402
from capstone.model import load_medicalnet_weights, medicalnet_resnet18  # noqa: E402
from capstone.train import ZalffDataset, read_tuning_manifest, verify_tuning_manifest_lock  # noqa: E402


def representation_summary(features: np.ndarray) -> dict[str, float | int]:
    """Describe across-subject variation without using diagnosis labels."""
    array = np.asarray(features, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 2 or not np.isfinite(array).all():
        raise ValueError("Features must be a finite subject-by-channel matrix")
    standard_deviation = array.std(axis=0)
    norms = np.linalg.norm(array, axis=1)
    unit = array / np.maximum(norms[:, None], 1e-12)
    upper = np.triu_indices(array.shape[0], k=1)
    pairwise_cosine_distance = 1.0 - (unit @ unit.T)[upper]
    return {
        "subjects": int(array.shape[0]),
        "channels": int(array.shape[1]),
        "near_constant_channels": int(np.sum(standard_deviation < 1e-6)),
        "median_channel_std": float(np.median(standard_deviation)),
        "maximum_channel_std": float(np.max(standard_deviation)),
        "mean_feature_norm": float(np.mean(norms)),
        "mean_pairwise_cosine_distance": float(np.mean(pairwise_cosine_distance)),
    }


def frozen_feature_probe(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    validation_features: np.ndarray,
    validation_targets: np.ndarray,
) -> dict[str, object]:
    """Use a fixed linear probe; fit the scaler only inside each train fold."""
    def make_model() -> Pipeline:
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        solver="liblinear",
                        max_iter=5000,
                    ),
                ),
            ]
        )

    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    out_of_fold = np.full((3, len(train_targets)), np.nan)
    for fold, (fit_indices, holdout_indices) in enumerate(
        outer.split(train_features, train_targets)
    ):
        model = make_model()
        model.fit(train_features[fit_indices], train_targets[fit_indices])
        out_of_fold[fold // 5, holdout_indices] = model.predict_proba(
            train_features[holdout_indices]
        )[:, 1]
    if not np.isfinite(out_of_fold).all():
        raise AssertionError("Missing out-of-fold predictions")
    repeat_metrics = [
        summarise_probabilities(probabilities=values, targets=train_targets, threshold=0.5)
        for values in out_of_fold
    ]
    final_model = make_model()
    final_model.fit(train_features, train_targets)
    validation_probabilities = final_model.predict_proba(validation_features)[:, 1]
    return {
        "classifier": "standardised_balanced_L2_logistic_regression",
        "fixed_C": 1.0,
        "outer_cv": "3 repeats of 5-fold stratified CV on 68 training subjects",
        "repeat_metrics": repeat_metrics,
        "mean_outer_auc": float(np.mean([r["roc_auc"] for r in repeat_metrics])),
        "mean_outer_balanced_accuracy": float(
            np.mean([r["balanced_accuracy"] for r in repeat_metrics])
        ),
        "validation_metrics": summarise_probabilities(
            probabilities=validation_probabilities,
            targets=validation_targets,
            threshold=0.5,
        ),
    }


def extract_features(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.to(device)
    model.eval()
    collected = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start : start + batch_size].to(device)
            pooled = model.pool(model.forward_features(batch)).flatten(1)
            collected.append(pooled.cpu().numpy())
    features = np.concatenate(collected, axis=0)
    if features.shape != (len(inputs), 512) or not np.isfinite(features).all():
        raise ValueError("Unexpected or non-finite feature matrix")
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tuning-manifest", type=Path, required=True)
    parser.add_argument("--tuning-lock", type=Path, required=True)
    parser.add_argument("--medicalnet-weights", type=Path, required=True)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError(arguments.output)
    if arguments.batch_size < 1:
        raise ValueError("Batch size must be positive")
    verify_tuning_manifest_lock(arguments.tuning_manifest, arguments.tuning_lock)
    rows = read_tuning_manifest(arguments.tuning_manifest)
    train_rows = [row for row in rows if row.split == "train"]
    validation_rows = [row for row in rows if row.split == "validation"]
    if len(rows) != 83 or len(train_rows) != 68 or len(validation_rows) != 15:
        raise ValueError("Expected the locked 68/15 development split")
    ordered_rows = train_rows + validation_rows
    reference = load_zalff(train_rows[0].zalff_path, train_rows[0].subject_id)
    dataset = ZalffDataset(
        ordered_rows,
        expected_affine=reference.affine,
        training=False,
        seed=42,
        augmentation_mode="none",
    )
    inputs = torch.stack([dataset[index][0] for index in range(len(dataset))])
    train_targets = np.asarray([row.label for row in train_rows], dtype=int)
    validation_targets = np.asarray([row.label for row in validation_rows], dtype=int)
    if set(train_targets) != {0, 1} or set(validation_targets) != {0, 1}:
        raise ValueError("Both development splits need both classes")

    configuration = yaml.safe_load(arguments.config.read_text(encoding="ascii"))
    model_settings = configuration["model"]
    device = torch.device(arguments.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.manual_seed(42)

    def new_model() -> torch.nn.Module:
        return medicalnet_resnet18(
            hidden_units=int(model_settings["hidden_units"]),
            dropout=float(model_settings["dropout"]),
            freeze_batch_norm_statistics=bool(model_settings["freeze_batch_norm_statistics"]),
            fine_tune_scope=str(model_settings["fine_tune_scope"]),
        )

    result: dict[str, object] = {
        "data_scope": "train_and_validation_only",
        "run_directory": str(arguments.run_directory),
        "feature_layer": "global_average_pool_after_layer4",
        "representation_summaries": {},
    }
    pretrained_features: np.ndarray | None = None
    for stage in ("pretrained", "head", "fine_tune"):
        model = new_model()
        if stage == "pretrained":
            load_report = load_medicalnet_weights(model, arguments.medicalnet_weights)
            result["pretrained_loaded_keys"] = len(load_report.loaded_keys)
            result["pretrained_missing_backbone_keys"] = [
                key for key in load_report.missing_keys
                if not key.startswith("classifier.")
            ]
            if not any(key.startswith("layer4.") for key in load_report.loaded_keys):
                raise ValueError("Pretrained layer4 weights were not loaded")
        else:
            checkpoint_path = arguments.run_directory / f"{stage}_best.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model_state_dict"])
            result[f"{stage}_checkpoint_epoch"] = int(checkpoint["epoch"])
        features = extract_features(model, inputs, device, arguments.batch_size)
        if pretrained_features is None:
            pretrained_features = features.copy()
        else:
            result[f"{stage}_feature_max_abs_change_from_pretrained"] = float(
                np.max(np.abs(features - pretrained_features))
            )
            result[f"{stage}_feature_mean_l2_change_from_pretrained"] = float(
                np.mean(np.linalg.norm(features - pretrained_features, axis=1))
            )
        train_features = features[: len(train_rows)]
        validation_features = features[len(train_rows) :]
        result["representation_summaries"][stage] = {
            "train": representation_summary(train_features),
            "validation": representation_summary(validation_features),
        }
        if stage == "pretrained":
            result["pretrained_frozen_linear_probe"] = frozen_feature_probe(
                train_features,
                train_targets,
                validation_features,
                validation_targets,
            )
        del model, features
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
