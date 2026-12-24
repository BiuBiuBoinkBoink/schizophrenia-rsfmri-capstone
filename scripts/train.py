"""Run locked two-stage MedicalNet training or a synthetic CPU smoke test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.data import load_zalff
from capstone.model import load_medicalnet_weights, medicalnet_resnet18
from capstone.train import (
    ManifestRow,
    StageConfig,
    TrainingConfig,
    ZalffDataset,
    load_training_config,
    read_tuning_manifest,
    train_two_stage,
    verify_tuning_manifest_lock,
    write_run_artifacts,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = torch.device(name)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return selected


def _prepare_output_directory(path: Path) -> Path:
    path = Path(path)
    if (path / "run_metadata.json").exists():
        raise FileExistsError(f"Completed run already exists: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _model_settings(config_path: Path) -> tuple[int, float, bool, str, int]:
    document = yaml.safe_load(Path(config_path).read_text(encoding="ascii"))
    model = document.get("model", {})
    training = document.get("training", {})
    return (
        int(model.get("hidden_units", 128)),
        float(model.get("dropout", 0.5)),
        bool(model.get("freeze_batch_norm_statistics", True)),
        str(model.get("fine_tune_scope", "layer4")),
        int(training.get("batch_size", 4)),
    )


def _run_training(
    *,
    model: torch.nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    config: TrainingConfig,
    output_directory: Path,
    device: torch.device,
    labels: list[int],
    seed: int,
    split_sha256: str,
) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    result = train_two_stage(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        config=config,
        output_directory=output_directory,
        device=device,
        train_labels=labels,
    )
    runtime = time.perf_counter() - started
    peak_vram = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    )
    metrics_path, metadata_path = write_run_artifacts(
        result=result,
        config=config,
        output_directory=output_directory,
        seed=seed,
        split_sha256=split_sha256,
        runtime_seconds=runtime,
        peak_vram_bytes=peak_vram,
    )
    print(
        json.dumps(
            {
                "best_checkpoint": str(result.best_checkpoint),
                "best_validation_loss": result.best_validation_loss,
                "device": str(device),
                "epoch_metrics": str(metrics_path),
                "run_metadata": str(metadata_path),
            },
            sort_keys=True,
        )
    )


def run_synthetic_smoke(output_directory: Path, seed: int) -> None:
    set_seed(seed)
    output_directory = _prepare_output_directory(output_directory)
    inputs = torch.zeros((4, 1, 16, 20, 16), dtype=torch.float32)
    inputs[0, :, 2:6, 2:6, 2:6] = -1.0
    inputs[1, :, 10:14, 12:16, 10:14] = 1.0
    inputs[2, :, 3:7, 3:7, 3:7] = -1.0
    inputs[3, :, 9:13, 11:15, 9:13] = 1.0
    targets = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float32)
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2, shuffle=False)
    model = medicalnet_resnet18(hidden_units=128, dropout=0.5)
    config = TrainingConfig(
        head=StageConfig(learning_rate=1e-3, maximum_epochs=1),
        fine_tune=StageConfig(learning_rate=5e-5, maximum_epochs=1),
        patience=1,
        minimum_delta=1e-4,
        weight_decay=1e-5,
        threshold=0.5,
    )
    _run_training(
        model=model,
        train_loader=loader,
        validation_loader=loader,
        config=config,
        output_directory=output_directory,
        device=torch.device("cpu"),
        labels=[0, 1, 0, 1],
        seed=seed,
        split_sha256="synthetic-smoke",
    )


def run_locked_training(arguments: argparse.Namespace) -> None:
    set_seed(arguments.seed)
    split_sha256 = verify_tuning_manifest_lock(
        arguments.tuning_manifest,
        arguments.tuning_lock,
    )
    rows = read_tuning_manifest(arguments.tuning_manifest)
    train_rows = [row for row in rows if row.split == "train"]
    validation_rows = [row for row in rows if row.split == "validation"]
    reference = load_zalff(train_rows[0].zalff_path, train_rows[0].subject_id)
    hidden_units, dropout, freeze_bn, fine_tune_scope, batch_size = _model_settings(
        arguments.config
    )
    training_config = load_training_config(arguments.config)
    train_dataset = ZalffDataset(
        train_rows,
        expected_affine=reference.affine,
        training=True,
        seed=arguments.seed,
        augmentation_mode=training_config.augmentation_mode,
    )
    validation_dataset = ZalffDataset(
        validation_rows,
        expected_affine=reference.affine,
        training=False,
        seed=arguments.seed,
    )
    generator = torch.Generator().manual_seed(arguments.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=arguments.num_workers,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=arguments.num_workers,
    )
    model = medicalnet_resnet18(
        hidden_units=hidden_units,
        dropout=dropout,
        freeze_batch_norm_statistics=freeze_bn,
        fine_tune_scope=fine_tune_scope,
    )
    report = load_medicalnet_weights(model, arguments.medicalnet_weights)
    if not any(key.startswith("layer4.") for key in report.loaded_keys):
        raise ValueError("MedicalNet checkpoint did not load layer4 weights")
    output_directory = _prepare_output_directory(arguments.output)
    device = _device(arguments.device)
    _run_training(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        config=training_config,
        output_directory=output_directory,
        device=device,
        labels=[row.label for row in train_rows],
        seed=arguments.seed,
        split_sha256=split_sha256,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    smoke = subparsers.add_parser("smoke", help="Run a synthetic CPU pipeline check")
    smoke.add_argument("--output", type=Path, required=True)
    smoke.add_argument("--seed", type=int, default=42)

    run = subparsers.add_parser("run", help="Train from the locked tuning manifest")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--tuning-manifest", type=Path, required=True)
    run.add_argument("--tuning-lock", type=Path, required=True)
    run.add_argument("--medicalnet-weights", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--seed", type=int, choices=(42, 123, 2026), required=True)
    run.add_argument("--device", default="auto")
    run.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.command == "smoke":
        run_synthetic_smoke(args.output, args.seed)
    else:
        run_locked_training(args)
