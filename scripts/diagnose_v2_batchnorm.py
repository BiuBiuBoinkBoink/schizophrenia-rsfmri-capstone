"""Test training-only BatchNorm-stat adaptation on an existing V2 checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.data import load_zalff  # noqa: E402
from capstone.evaluation import summarise_probabilities  # noqa: E402
from capstone.model import medicalnet_resnet18  # noqa: E402
from capstone.train import ZalffDataset, read_tuning_manifest, verify_tuning_manifest_lock  # noqa: E402
from diagnose_v2_features import representation_summary  # noqa: E402


def adapt_batchnorm_statistics(
    model: nn.Module,
    training_inputs: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> int:
    """Update only BN running statistics using unlabeled training inputs."""
    if batch_size < 2:
        raise ValueError("Batch size must be at least two for BatchNorm")
    modules = [module for module in model.modules() if isinstance(module, nn.BatchNorm3d)]
    if not modules:
        raise ValueError("Model has no 3D BatchNorm modules")
    model.to(device)
    model.eval()
    for module in modules:
        module.reset_running_stats()
        module.momentum = None
        module.train()
    with torch.no_grad():
        for start in range(0, len(training_inputs), batch_size):
            batch = training_inputs[start : start + batch_size].to(device)
            if len(batch) < 2:
                raise ValueError("Last adaptation batch has fewer than two subjects")
            model(batch)
    model.eval()
    return len(modules)


def collect_scores_and_features(
    model: nn.Module,
    inputs: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.to(device)
    model.eval()
    probabilities = []
    features = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start : start + batch_size].to(device)
            pooled = model.pool(model.forward_features(batch)).flatten(1)
            logits = model.classifier(pooled).flatten()
            features.append(pooled.cpu().numpy())
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    return np.asarray(probabilities, dtype=float), np.concatenate(features)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tuning-manifest", type=Path, required=True)
    parser.add_argument("--tuning-lock", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError(arguments.output)
    if arguments.batch_size < 2 or 68 % arguments.batch_size == 1:
        raise ValueError("Batch size would leave a one-subject BN batch")
    verify_tuning_manifest_lock(arguments.tuning_manifest, arguments.tuning_lock)
    rows = read_tuning_manifest(arguments.tuning_manifest)
    train_rows = [row for row in rows if row.split == "train"]
    validation_rows = [row for row in rows if row.split == "validation"]
    if len(rows) != 83 or len(train_rows) != 68 or len(validation_rows) != 15:
        raise ValueError("Expected the locked 68/15 development split")
    reference = load_zalff(train_rows[0].zalff_path, train_rows[0].subject_id)
    dataset = ZalffDataset(
        train_rows + validation_rows,
        expected_affine=reference.affine,
        training=False,
        seed=42,
        augmentation_mode="none",
    )
    inputs = torch.stack([dataset[index][0] for index in range(len(dataset))])
    labels = {
        "train": [row.label for row in train_rows],
        "validation": [row.label for row in validation_rows],
    }
    configuration = yaml.safe_load(arguments.config.read_text(encoding="ascii"))
    settings = configuration["model"]
    model = medicalnet_resnet18(
        hidden_units=int(settings["hidden_units"]),
        dropout=float(settings["dropout"]),
        freeze_batch_norm_statistics=bool(settings["freeze_batch_norm_statistics"]),
        fine_tune_scope=str(settings["fine_tune_scope"]),
    )
    checkpoint = torch.load(arguments.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device(arguments.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    result: dict[str, object] = {
        "data_scope": "train_and_validation_only",
        "checkpoint": str(arguments.checkpoint),
        "method": "reset_and_reestimate_bn_running_statistics_on_unlabeled_train_only",
        "gradient_updates": 0,
    }
    for phase in ("before", "after"):
        if phase == "after":
            result["batchnorm_modules_updated"] = adapt_batchnorm_statistics(
                model, inputs[: len(train_rows)], device, arguments.batch_size
            )
        probabilities, features = collect_scores_and_features(
            model, inputs, device, arguments.batch_size
        )
        result[phase] = {}
        for split, start, stop in (
            ("train", 0, len(train_rows)),
            ("validation", len(train_rows), len(rows)),
        ):
            result[phase][split] = {
                "metrics": summarise_probabilities(
                    probabilities=probabilities[start:stop],
                    targets=labels[split],
                    threshold=0.5,
                ),
                "representation": representation_summary(features[start:stop]),
            }

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
