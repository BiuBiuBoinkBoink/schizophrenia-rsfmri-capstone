"""Test whether the full MedicalNet model can memorise eight training subjects."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.data import load_zalff
from capstone.evaluation import (
    collect_probabilities,
    select_balanced_training_rows,
    summarise_probabilities,
)
from capstone.model import load_medicalnet_weights, medicalnet_resnet18
from capstone.train import ZalffDataset, read_tuning_manifest, run_epoch, verify_tuning_manifest_lock


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning-manifest", type=Path, required=True)
    parser.add_argument("--tuning-lock", type=Path, required=True)
    parser.add_argument("--medicalnet-weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--maximum-epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    if arguments.output.exists():
        raise FileExistsError(f"Tiny-overfit output already exists: {arguments.output}")
    if arguments.maximum_epochs <= 0 or arguments.learning_rate <= 0.0:
        raise ValueError("Epochs and learning rate must be positive")

    random.seed(arguments.seed)
    np.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(arguments.seed)

    verify_tuning_manifest_lock(arguments.tuning_manifest, arguments.tuning_lock)
    rows = read_tuning_manifest(arguments.tuning_manifest)
    selected = select_balanced_training_rows(rows, per_class=4)
    reference = load_zalff(selected[0].zalff_path, selected[0].subject_id)
    dataset = ZalffDataset(
        selected,
        expected_affine=reference.affine,
        training=False,
        seed=arguments.seed,
    )
    generator = torch.Generator().manual_seed(arguments.seed)
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    evaluation_loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)

    device = torch.device(arguments.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    model = medicalnet_resnet18(
        hidden_units=128,
        dropout=0.0,
        freeze_batch_norm_statistics=True,
    )
    load_report = load_medicalnet_weights(model, arguments.medicalnet_weights)
    for parameter in model.parameters():
        parameter.requires_grad = True
    model.to(device)
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=arguments.learning_rate,
        weight_decay=0.0,
    )
    criterion = nn.BCEWithLogitsLoss()

    started = time.perf_counter()
    history: list[dict[str, object]] = []
    passed = False
    for epoch in range(1, arguments.maximum_epochs + 1):
        training = run_epoch(
            model,
            loader,
            criterion,
            device,
            optimiser=optimiser,
            threshold=0.5,
        )
        evaluation = run_epoch(
            model,
            evaluation_loader,
            criterion,
            device,
            threshold=0.5,
        )
        history.append(
            {
                "epoch": epoch,
                "training": asdict(training),
                "evaluation": asdict(evaluation),
            }
        )
        passed = (
            evaluation.accuracy == 1.0
            and evaluation.f1 == 1.0
            and evaluation.loss <= 0.1
        )
        if passed:
            break

    probabilities, targets = collect_probabilities(model, evaluation_loader, device)
    document = {
        "data_scope": "eight_training_subjects_only",
        "augmentation_enabled": False,
        "full_backbone_trainable": True,
        "dropout": 0.0,
        "batch_norm_statistics_frozen": True,
        "learning_rate": arguments.learning_rate,
        "maximum_epochs": arguments.maximum_epochs,
        "epochs_completed": len(history),
        "passed": passed,
        "runtime_seconds": time.perf_counter() - started,
        "loaded_medicalnet_keys": len(load_report.loaded_keys),
        "subjects": [
            {"subject_id": row.subject_id, "label": row.label} for row in selected
        ],
        "final_summary": summarise_probabilities(
            probabilities=probabilities,
            targets=targets,
            threshold=0.5,
        ),
        "history": history,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )
    print(json.dumps({key: document[key] for key in (
        "passed",
        "epochs_completed",
        "runtime_seconds",
        "final_summary",
    )}, sort_keys=True))


if __name__ == "__main__":
    main()
