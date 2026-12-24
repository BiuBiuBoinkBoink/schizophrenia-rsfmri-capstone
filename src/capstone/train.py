"""Two-stage MedicalNet training, checkpointing and audit logging."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import yaml

from capstone.data import augment_zalff, load_zalff, prepare_zalff


@dataclass(frozen=True)
class StageConfig:
    learning_rate: float
    maximum_epochs: int

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.maximum_epochs <= 0:
            raise ValueError("maximum_epochs must be positive")


@dataclass(frozen=True)
class TrainingConfig:
    head: StageConfig
    fine_tune: StageConfig
    patience: int = 5
    minimum_delta: float = 1e-4
    weight_decay: float = 1e-5
    threshold: float = 0.5
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    class_weight_threshold: float = 0.4
    augmentation_mode: str = "fixed"

    def __post_init__(self) -> None:
        if self.patience <= 0:
            raise ValueError("patience must be positive")
        if self.minimum_delta < 0.0:
            raise ValueError("minimum_delta must be non-negative")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be between zero and one")
        if not 0.0 < self.class_weight_threshold < 0.5:
            raise ValueError("class_weight_threshold must be between zero and 0.5")
        if self.augmentation_mode not in {"none", "fixed", "epoch"}:
            raise ValueError("augmentation_mode must be none, fixed or epoch")


@dataclass(frozen=True)
class EpochSummary:
    loss: float
    accuracy: float
    f1: float
    examples: int


@dataclass(frozen=True)
class EpochRecord:
    stage: str
    epoch: int
    train_loss: float
    train_accuracy: float
    train_f1: float
    validation_loss: float
    validation_accuracy: float
    validation_f1: float
    checkpoint_improved: bool


@dataclass(frozen=True)
class TrainingResult:
    epochs: tuple[EpochRecord, ...]
    best_checkpoint: Path
    best_validation_loss: float
    class_positive_weight: float | None


@dataclass(frozen=True)
class ManifestRow:
    subject_id: str
    diagnosis: str
    label: int
    split: str
    zalff_path: Path


class ZalffDataset(Dataset):
    def __init__(
        self,
        rows: Iterable[ManifestRow],
        *,
        expected_affine: np.ndarray,
        target_shape: tuple[int, int, int] = (64, 80, 64),
        training: bool,
        seed: int,
        augmentation_mode: str = "fixed",
    ) -> None:
        self.rows = tuple(rows)
        if not self.rows:
            raise ValueError("Dataset contains no subjects")
        self.expected_affine = np.asarray(expected_affine, dtype=float)
        if self.expected_affine.shape != (4, 4):
            raise ValueError("Expected affine must have shape 4 x 4")
        self.target_shape = target_shape
        self.training = training
        self.seed = seed
        if augmentation_mode not in {"none", "fixed", "epoch"}:
            raise ValueError("augmentation_mode must be none, fixed or epoch")
        self.augmentation_mode = augmentation_mode
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        loaded = load_zalff(
            row.zalff_path,
            row.subject_id,
            expected_affine=self.expected_affine,
        )
        tensor = prepare_zalff(loaded.volume, target_shape=self.target_shape)
        if self.augmentation_mode == "epoch":
            rng = np.random.default_rng(
                np.random.SeedSequence([self.seed, index, self.epoch])
            )
        else:
            rng = np.random.default_rng(self.seed + index)
        tensor = augment_zalff(
            tensor,
            training=self.training and self.augmentation_mode != "none",
            rng=rng,
        )
        return tensor, torch.tensor(float(row.label), dtype=torch.float32)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_split_lock(split_csv: Path, lock_json: Path) -> str:
    lock = json.loads(Path(lock_json).read_text(encoding="ascii"))
    expected = lock.get("split_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("Split lock contains no valid SHA-256 checksum")
    actual = _sha256_file(Path(split_csv))
    if actual != expected:
        raise ValueError(f"Split checksum mismatch: expected {expected}, got {actual}")
    return actual


def verify_tuning_manifest_lock(manifest_csv: Path, lock_json: Path) -> str:
    manifest_csv = Path(manifest_csv)
    lock = json.loads(Path(lock_json).read_text(encoding="ascii"))
    expected_checksum = lock.get("tuning_manifest_sha256")
    if not isinstance(expected_checksum, str) or len(expected_checksum) != 64:
        raise ValueError("Tuning lock contains no valid manifest SHA-256 checksum")
    actual_checksum = _sha256_file(manifest_csv)
    if actual_checksum != expected_checksum:
        raise ValueError(
            "Tuning manifest checksum mismatch: "
            f"expected {expected_checksum}, got {actual_checksum}"
        )

    parent_checksum = lock.get("parent_split_sha256")
    if not isinstance(parent_checksum, str) or len(parent_checksum) != 64:
        raise ValueError("Tuning lock contains no valid parent split checksum")
    allowed_splits = lock.get("allowed_splits")
    if allowed_splits != ["train", "validation"]:
        raise ValueError("Tuning lock must allow only train and validation")
    expected_counts = lock.get("split_counts")
    if expected_counts != {"train": 68, "validation": 15}:
        raise ValueError("Tuning lock must require 68 train and 15 validation rows")

    counts = {"train": 0, "validation": 0}
    seen: set[str] = set()
    with manifest_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"subject_id", "diagnosis", "split", "zalff_path"}
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(
                "Tuning manifest is missing columns: " + ", ".join(missing)
            )
        for raw in reader:
            subject_id = raw["subject_id"].strip().upper()
            split = raw["split"].strip()
            if not subject_id or subject_id in seen:
                raise ValueError(f"Duplicate or missing subject ID: {subject_id}")
            if split not in counts:
                raise ValueError("Tuning manifest must not contain test rows")
            seen.add(subject_id)
            counts[split] += 1
    if counts != expected_counts or len(seen) != 83:
        raise ValueError(
            f"Tuning manifest counts do not match lock: expected {expected_counts}, "
            f"got {counts}"
        )
    return parent_checksum


def read_tuning_manifest(path: Path) -> list[ManifestRow]:
    diagnosis_labels = {"healthy_control": 0, "schizophrenia": 1}
    rows: list[ManifestRow] = []
    seen: set[str] = set()
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"subject_id", "diagnosis", "split", "zalff_path"}
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError("Tuning manifest is missing columns: " + ", ".join(missing))
        for raw in reader:
            subject_id = raw["subject_id"].strip().upper()
            diagnosis = raw["diagnosis"].strip()
            split = raw["split"].strip()
            zalff_path = raw["zalff_path"].strip()
            if split == "test":
                raise ValueError("Tuning manifest must not contain test rows")
            if split not in {"train", "validation"}:
                raise ValueError(f"Unsupported split for {subject_id}: {split}")
            if diagnosis not in diagnosis_labels:
                raise ValueError(f"Unsupported diagnosis for {subject_id}: {diagnosis}")
            if not subject_id or subject_id in seen:
                raise ValueError(f"Duplicate or missing subject ID: {subject_id}")
            if not zalff_path:
                raise ValueError(f"Missing zALFF path for {subject_id}")
            seen.add(subject_id)
            rows.append(
                ManifestRow(
                    subject_id=subject_id,
                    diagnosis=diagnosis,
                    label=diagnosis_labels[diagnosis],
                    split=split,
                    zalff_path=Path(zalff_path),
                )
            )
    if not rows:
        raise ValueError("Tuning manifest contains no rows")
    present_splits = {row.split for row in rows}
    if present_splits != {"train", "validation"}:
        raise ValueError("Tuning manifest must contain train and validation rows")
    return rows


def verify_tuning_manifest_against_split(
    rows: Iterable[ManifestRow],
    split_csv: Path,
) -> None:
    expected: dict[str, tuple[str, str]] = {}
    with Path(split_csv).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"subject_id", "diagnosis", "split"}
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError("Locked split is missing columns: " + ", ".join(missing))
        for raw in reader:
            split = raw["split"].strip()
            if split not in {"train", "validation"}:
                continue
            subject_id = raw["subject_id"].strip().upper()
            if subject_id in expected:
                raise ValueError(f"Duplicate subject in locked split: {subject_id}")
            expected[subject_id] = (raw["diagnosis"].strip(), split)

    actual_rows = tuple(rows)
    actual_ids = {row.subject_id for row in actual_rows}
    if actual_ids != set(expected) or len(actual_rows) != len(expected):
        raise ValueError("Tuning manifest coverage does not match locked split")
    for row in actual_rows:
        if (row.diagnosis, row.split) != expected[row.subject_id]:
            raise ValueError(
                f"Tuning manifest row for {row.subject_id} does not match locked split"
            )


def load_training_config(path: Path) -> TrainingConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="ascii"))
    if not isinstance(document, dict) or not isinstance(document.get("training"), dict):
        raise ValueError("Configuration must contain a training mapping")
    values = document["training"]
    required = {
        "head_learning_rate",
        "fine_tune_learning_rate",
        "head_maximum_epochs",
        "fine_tune_maximum_epochs",
        "early_stopping_patience",
        "minimum_validation_loss_improvement",
        "weight_decay",
        "classification_threshold",
    }
    missing = sorted(required - set(values))
    if missing:
        raise ValueError("Training configuration is missing: " + ", ".join(missing))
    return TrainingConfig(
        head=StageConfig(
            learning_rate=float(values["head_learning_rate"]),
            maximum_epochs=int(values["head_maximum_epochs"]),
        ),
        fine_tune=StageConfig(
            learning_rate=float(values["fine_tune_learning_rate"]),
            maximum_epochs=int(values["fine_tune_maximum_epochs"]),
        ),
        patience=int(values["early_stopping_patience"]),
        minimum_delta=float(values["minimum_validation_loss_improvement"]),
        weight_decay=float(values["weight_decay"]),
        threshold=float(values["classification_threshold"]),
        adam_beta1=float(values.get("adam_beta1", 0.9)),
        adam_beta2=float(values.get("adam_beta2", 0.999)),
        adam_epsilon=float(values.get("adam_epsilon", 1e-8)),
        class_weight_threshold=float(values.get("class_weight_threshold", 0.4)),
        augmentation_mode=str(values.get("augmentation_mode", "fixed")),
    )


def compute_positive_class_weight(
    labels: Iterable[int | float],
    threshold: float = 0.4,
) -> float | None:
    values = [int(value) for value in labels]
    if not values or any(value not in {0, 1} for value in values):
        raise ValueError("Training labels must contain only zero and one")
    positives = sum(values)
    negatives = len(values) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Training labels must contain both classes")
    minority_fraction = min(positives, negatives) / len(values)
    if minority_fraction >= threshold:
        return None
    return negatives / positives


def _binary_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float) -> tuple[int, int, int]:
    predictions = (torch.sigmoid(logits) >= threshold).to(torch.int64)
    truth = targets.to(torch.int64)
    correct = int((predictions == truth).sum().item())
    true_positive = int(((predictions == 1) & (truth == 1)).sum().item())
    false_positive = int(((predictions == 1) & (truth == 0)).sum().item())
    false_negative = int(((predictions == 0) & (truth == 1)).sum().item())
    return correct, true_positive, false_positive + false_negative


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    optimiser: torch.optim.Optimizer | None = None,
    threshold: float = 0.5,
) -> EpochSummary:
    training = optimiser is not None
    model.train(training)
    total_loss = 0.0
    total_examples = 0
    total_correct = 0
    true_positive = 0
    false_positive_or_negative = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device=device, dtype=torch.float32)
            targets = targets.to(device=device, dtype=torch.float32).reshape(-1)
            if training:
                optimiser.zero_grad(set_to_none=True)
            logits = model(inputs).reshape(-1)
            if logits.shape != targets.shape:
                raise ValueError("Model logits and targets must have matching shapes")
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimiser.step()
            examples = targets.numel()
            total_loss += float(loss.detach().item()) * examples
            total_examples += examples
            correct, batch_true_positive, batch_fp_or_fn = _binary_metrics(
                logits.detach(),
                targets,
                threshold,
            )
            total_correct += correct
            true_positive += batch_true_positive
            false_positive_or_negative += batch_fp_or_fn

    if total_examples == 0:
        raise ValueError("Data loader contains no examples")
    f1_denominator = 2 * true_positive + false_positive_or_negative
    f1 = 0.0 if f1_denominator == 0 else 2 * true_positive / f1_denominator
    return EpochSummary(
        loss=total_loss / total_examples,
        accuracy=total_correct / total_examples,
        f1=f1,
        examples=total_examples,
    )


class BestCheckpoint:
    def __init__(self, path: Path, patience: int, minimum_delta: float) -> None:
        if patience <= 0:
            raise ValueError("patience must be positive")
        if minimum_delta < 0.0:
            raise ValueError("minimum_delta must be non-negative")
        self.path = Path(path)
        self.patience = patience
        self.minimum_delta = minimum_delta
        self.best_loss = float("inf")
        self.patience_reference_loss = float("inf")
        self.epochs_without_improvement = 0

    @property
    def should_stop(self) -> bool:
        return self.epochs_without_improvement >= self.patience

    def update(
        self,
        validation_loss: float,
        model: nn.Module,
        *,
        epoch: int,
        stage: str,
    ) -> bool:
        checkpoint_improved = validation_loss < self.best_loss
        if checkpoint_improved:
            self.best_loss = validation_loss
            self.path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "stage": stage,
                    "validation_loss": validation_loss,
                },
                self.path,
            )

        significant_improvement = (
            validation_loss < self.patience_reference_loss - self.minimum_delta
        )
        if significant_improvement:
            self.patience_reference_loss = validation_loss
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        return checkpoint_improved

    def restore(self, model: nn.Module) -> dict[str, object]:
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        checkpoint = torch.load(self.path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        return checkpoint


def _train_stage(
    *,
    model: nn.Module,
    stage: str,
    stage_config: StageConfig,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    criterion: nn.Module,
    config: TrainingConfig,
    output_directory: Path,
    device: torch.device,
    epoch_offset: int,
) -> tuple[list[EpochRecord], Path, float]:
    if not hasattr(model, "set_training_stage"):
        raise TypeError("Model must implement set_training_stage")
    model.set_training_stage(stage)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError(f"Training stage {stage} has no trainable parameters")
    optimiser = torch.optim.Adam(
        trainable,
        lr=stage_config.learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_epsilon,
        weight_decay=config.weight_decay,
    )
    checkpoint_path = Path(output_directory) / f"{stage}_best.pt"
    tracker = BestCheckpoint(
        path=checkpoint_path,
        patience=config.patience,
        minimum_delta=config.minimum_delta,
    )
    records: list[EpochRecord] = []
    for epoch in range(1, stage_config.maximum_epochs + 1):
        set_epoch = getattr(train_loader.dataset, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch_offset + epoch)
        train_summary = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimiser=optimiser,
            threshold=config.threshold,
        )
        validation_summary = run_epoch(
            model,
            validation_loader,
            criterion,
            device,
            threshold=config.threshold,
        )
        improved = tracker.update(
            validation_summary.loss,
            model,
            epoch=epoch,
            stage=stage,
        )
        records.append(
            EpochRecord(
                stage=stage,
                epoch=epoch,
                train_loss=train_summary.loss,
                train_accuracy=train_summary.accuracy,
                train_f1=train_summary.f1,
                validation_loss=validation_summary.loss,
                validation_accuracy=validation_summary.accuracy,
                validation_f1=validation_summary.f1,
                checkpoint_improved=improved,
            )
        )
        if tracker.should_stop:
            break
    restored = tracker.restore(model)
    model.to(device)
    return records, checkpoint_path, float(restored["validation_loss"])


def train_two_stage(
    *,
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    config: TrainingConfig,
    output_directory: Path,
    device: torch.device,
    train_labels: Iterable[int | float],
) -> TrainingResult:
    labels = list(train_labels)
    positive_weight = compute_positive_class_weight(
        labels,
        threshold=config.class_weight_threshold,
    )
    weight_tensor = (
        None
        if positive_weight is None
        else torch.tensor([positive_weight], dtype=torch.float32, device=device)
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight_tensor)
    model.to(device)

    all_records: list[EpochRecord] = []
    head_records, _, _ = _train_stage(
        model=model,
        stage="head",
        stage_config=config.head,
        train_loader=train_loader,
        validation_loader=validation_loader,
        criterion=criterion,
        config=config,
        output_directory=output_directory,
        device=device,
        epoch_offset=0,
    )
    all_records.extend(head_records)
    fine_records, fine_checkpoint, fine_best_loss = _train_stage(
        model=model,
        stage="fine_tune",
        stage_config=config.fine_tune,
        train_loader=train_loader,
        validation_loader=validation_loader,
        criterion=criterion,
        config=config,
        output_directory=output_directory,
        device=device,
        epoch_offset=len(head_records),
    )
    all_records.extend(fine_records)
    return TrainingResult(
        epochs=tuple(all_records),
        best_checkpoint=fine_checkpoint,
        best_validation_loss=fine_best_loss,
        class_positive_weight=positive_weight,
    )


def _configuration_digest(config: TrainingConfig) -> str:
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def write_run_artifacts(
    *,
    result: TrainingResult,
    config: TrainingConfig,
    output_directory: Path,
    seed: int,
    split_sha256: str,
    runtime_seconds: float,
    peak_vram_bytes: int,
) -> tuple[Path, Path]:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    metrics_path = output_directory / "epoch_metrics.csv"
    fieldnames = list(asdict(result.epochs[0]).keys()) if result.epochs else []
    if not fieldnames:
        raise ValueError("Training result contains no epoch records")
    with metrics_path.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(record) for record in result.epochs)

    cuda_version = torch.version.cuda
    metadata = {
        "best_checkpoint": str(result.best_checkpoint),
        "best_validation_loss": result.best_validation_loss,
        "class_positive_weight": result.class_positive_weight,
        "configuration": asdict(config),
        "configuration_sha256": _configuration_digest(config),
        "environment": {
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": cuda_version,
            "cudnn_version": torch.backends.cudnn.version(),
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
        },
        "peak_vram_bytes": int(peak_vram_bytes),
        "runtime_seconds": float(runtime_seconds),
        "seed": int(seed),
        "split_sha256": split_sha256,
    }
    metadata_path = output_directory / "run_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )
    return metrics_path, metadata_path
