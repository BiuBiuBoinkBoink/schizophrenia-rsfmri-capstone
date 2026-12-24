"""Diagnose saved checkpoints using validation data only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.data import load_zalff
from capstone.evaluation import collect_probabilities, summarise_probabilities
from capstone.model import medicalnet_resnet18
from capstone.train import (
    ZalffDataset,
    read_tuning_manifest,
    verify_tuning_manifest_lock,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tuning-manifest", type=Path, required=True)
    parser.add_argument("--tuning-lock", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    if arguments.output.exists():
        raise FileExistsError(f"Diagnostic output already exists: {arguments.output}")
    verify_tuning_manifest_lock(arguments.tuning_manifest, arguments.tuning_lock)
    rows = read_tuning_manifest(arguments.tuning_manifest)
    train_rows = [row for row in rows if row.split == "train"]
    validation_rows = [row for row in rows if row.split == "validation"]
    selected_rows = train_rows if arguments.split == "train" else validation_rows
    reference = load_zalff(train_rows[0].zalff_path, train_rows[0].subject_id)

    configuration = yaml.safe_load(arguments.config.read_text(encoding="ascii"))
    model_configuration = configuration.get("model", {})
    training_configuration = configuration.get("training", {})
    dataset = ZalffDataset(
        selected_rows,
        expected_affine=reference.affine,
        training=False,
        seed=42,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(training_configuration.get("batch_size", 4)),
        shuffle=False,
        num_workers=0,
    )
    device = torch.device(arguments.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    reports: list[dict[str, object]] = []
    for checkpoint_path in arguments.checkpoint:
        model = medicalnet_resnet18(
            hidden_units=int(model_configuration.get("hidden_units", 128)),
            dropout=float(model_configuration.get("dropout", 0.5)),
            freeze_batch_norm_statistics=bool(
                model_configuration.get("freeze_batch_norm_statistics", True)
            ),
            fine_tune_scope=str(model_configuration.get("fine_tune_scope", "layer4")),
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        probabilities, targets = collect_probabilities(model, loader, device)
        reports.append(
            {
                "checkpoint": str(checkpoint_path),
                "checkpoint_stage": checkpoint.get("stage"),
                "checkpoint_epoch": checkpoint.get("epoch"),
                "checkpoint_validation_loss": checkpoint.get("validation_loss"),
                "summary": summarise_probabilities(
                    probabilities=probabilities,
                    targets=targets,
                    threshold=arguments.threshold,
                ),
                "predictions": [
                    {
                        "subject_id": row.subject_id,
                        "target": target,
                        "probability": probability,
                    }
                    for row, target, probability in zip(
                        selected_rows,
                        targets,
                        probabilities,
                        strict=True,
                    )
                ],
            }
        )

    document = {
        "data_scope": f"{arguments.split}_only",
        "data_split": arguments.split,
        "classification_threshold": arguments.threshold,
        "examples": len(selected_rows),
        "reports": reports,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )
    print(json.dumps(document, sort_keys=True))


if __name__ == "__main__":
    main()
