from __future__ import annotations

import csv
import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.train import (
    BestCheckpoint,
    ManifestRow,
    StageConfig,
    TrainingConfig,
    ZalffDataset,
    compute_positive_class_weight,
    load_training_config,
    read_tuning_manifest,
    run_epoch,
    train_two_stage,
    verify_split_lock,
    verify_tuning_manifest_lock,
    verify_tuning_manifest_against_split,
    write_run_artifacts,
)


class TinyStagedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Linear(2, 2)
        self.classifier = nn.Linear(2, 1)
        self.stage_history: list[str] = []

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.relu(self.backbone(inputs)))

    def set_training_stage(self, stage: str) -> None:
        self.stage_history.append(stage)
        for parameter in self.parameters():
            parameter.requires_grad = False
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True
        if stage == "fine_tune":
            for parameter in self.backbone.parameters():
                parameter.requires_grad = True


def _loader() -> DataLoader:
    inputs = torch.tensor(
        [[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]],
        dtype=torch.float32,
    )
    targets = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32)
    return DataLoader(TensorDataset(inputs, targets), batch_size=2, shuffle=False)


def _write_nifti(path: Path, volume: np.ndarray, affine: np.ndarray) -> None:
    data = np.asarray(volume, dtype="<f4")
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    dimensions = [data.ndim, *data.shape, 1, 1, 1, 1]
    struct.pack_into("<8h", header, 40, *dimensions)
    struct.pack_into("<h", header, 70, 16)
    struct.pack_into("<h", header, 72, 32)
    struct.pack_into("<8f", header, 76, 1.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<f", header, 112, 1.0)
    struct.pack_into("<h", header, 254, 1)
    struct.pack_into("<4f", header, 280, *affine[0])
    struct.pack_into("<4f", header, 296, *affine[1])
    struct.pack_into("<4f", header, 312, *affine[2])
    header[344:348] = b"n+1\x00"
    with path.open("wb") as stream:
        stream.write(header)
        stream.write(data.tobytes(order="F"))


def test_class_weight_is_training_only_and_activated_below_forty_percent() -> None:
    assert compute_positive_class_weight([0, 0, 0, 1]) == pytest.approx(3.0)
    assert compute_positive_class_weight([0, 0, 1, 1]) is None
    with pytest.raises(ValueError, match="both classes"):
        compute_positive_class_weight([0, 0, 0])


def test_run_epoch_updates_only_when_an_optimizer_is_supplied() -> None:
    torch.manual_seed(42)
    model = TinyStagedModel()
    criterion = nn.BCEWithLogitsLoss()
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}

    validation = run_epoch(model, _loader(), criterion, torch.device("cpu"))
    assert model.state_dict().keys() == before.keys()
    assert all(torch.equal(model.state_dict()[name], value) for name, value in before.items())
    assert validation.examples == 4
    assert 0.0 <= validation.f1 <= 1.0

    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    training = run_epoch(
        model,
        _loader(),
        criterion,
        torch.device("cpu"),
        optimiser=optimiser,
    )
    assert training.examples == 4
    assert any(
        not torch.equal(model.state_dict()[name], value)
        for name, value in before.items()
    )


def test_best_checkpoint_uses_minimum_delta_patience_and_restores_weights(
    tmp_path: Path,
) -> None:
    model = nn.Linear(1, 1, bias=False)
    path = tmp_path / "best.pt"
    tracker = BestCheckpoint(path=path, patience=2, minimum_delta=1e-4)

    model.weight.data.fill_(1.0)
    assert tracker.update(1.0, model, epoch=1, stage="head") is True
    model.weight.data.fill_(2.0)
    assert tracker.update(0.99995, model, epoch=2, stage="head") is True
    assert tracker.should_stop is False
    model.weight.data.fill_(3.0)
    assert tracker.update(1.1, model, epoch=3, stage="head") is False
    assert tracker.should_stop is True

    restored = tracker.restore(model)
    assert restored["epoch"] == 2
    assert restored["stage"] == "head"
    assert restored["validation_loss"] == pytest.approx(0.99995)
    assert model.weight.item() == pytest.approx(2.0)


def test_two_stage_training_runs_head_then_fine_tune_and_restores_final_best(
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)
    model = TinyStagedModel()
    config = TrainingConfig(
        head=StageConfig(learning_rate=1e-2, maximum_epochs=2),
        fine_tune=StageConfig(learning_rate=1e-3, maximum_epochs=2),
        patience=2,
        minimum_delta=1e-4,
        weight_decay=1e-5,
        threshold=0.5,
    )

    result = train_two_stage(
        model=model,
        train_loader=_loader(),
        validation_loader=_loader(),
        config=config,
        output_directory=tmp_path,
        device=torch.device("cpu"),
        train_labels=[0, 0, 1, 1],
    )

    assert model.stage_history == ["head", "fine_tune"]
    assert [record.stage for record in result.epochs] == [
        "head",
        "head",
        "fine_tune",
        "fine_tune",
    ]
    assert result.best_checkpoint == tmp_path / "fine_tune_best.pt"
    checkpoint = torch.load(result.best_checkpoint, map_location="cpu", weights_only=True)
    assert result.best_validation_loss == pytest.approx(checkpoint["validation_loss"])
    for name, value in model.state_dict().items():
        assert torch.equal(value, checkpoint["model_state_dict"][name])


def test_two_stage_training_advances_augmentation_epoch_across_stages(
    tmp_path: Path,
) -> None:
    class RecordingDataset(TensorDataset):
        def __init__(self, *tensors: torch.Tensor) -> None:
            super().__init__(*tensors)
            self.epochs: list[int] = []

        def set_epoch(self, epoch: int) -> None:
            self.epochs.append(epoch)

    original = _loader().dataset
    dataset = RecordingDataset(*original.tensors)
    train_loader = DataLoader(dataset, batch_size=2, shuffle=False)
    train_two_stage(
        model=TinyStagedModel(),
        train_loader=train_loader,
        validation_loader=_loader(),
        config=TrainingConfig(
            head=StageConfig(learning_rate=1e-2, maximum_epochs=2),
            fine_tune=StageConfig(learning_rate=1e-3, maximum_epochs=2),
            patience=10,
        ),
        output_directory=tmp_path,
        device=torch.device("cpu"),
        train_labels=[0, 0, 1, 1],
    )
    assert dataset.epochs == [1, 2, 3, 4]


def test_augmentation_mode_changes_across_epochs_and_replays_seed(
    tmp_path: Path,
) -> None:
    affine = np.array(
        [[3.0, 0.0, 0.0, -90.0], [0.0, 3.0, 0.0, -126.0],
         [0.0, 0.0, 3.0, -72.0], [0.0, 0.0, 0.0, 1.0]]
    )
    path = tmp_path / "subject.nii"
    volume = np.arange(4 * 5 * 4, dtype=np.float32).reshape((4, 5, 4)) + 1.0
    _write_nifti(path, volume, affine)
    row = ManifestRow("A0001", "schizophrenia", 1, "train", path)

    changing = ZalffDataset(
        [row], expected_affine=affine, target_shape=(8, 10, 8),
        training=True, seed=42, augmentation_mode="epoch",
    )
    changing.set_epoch(1)
    first = changing[0][0]
    assert torch.equal(first, changing[0][0])
    changed_epoch = None
    for epoch in range(2, 11):
        changing.set_epoch(epoch)
        if not torch.equal(first, changing[0][0]):
            changed_epoch = epoch
            break
    assert changed_epoch is not None
    changing.set_epoch(changed_epoch)
    second = changing[0][0]

    replay = ZalffDataset(
        [row], expected_affine=affine, target_shape=(8, 10, 8),
        training=True, seed=42, augmentation_mode="epoch",
    )
    replay.set_epoch(changed_epoch)
    assert torch.equal(second, replay[0][0])

    fixed = ZalffDataset(
        [row], expected_affine=affine, target_shape=(8, 10, 8),
        training=True, seed=42, augmentation_mode="fixed",
    )
    fixed.set_epoch(2)
    fixed_first = fixed[0][0]
    fixed.set_epoch(3)
    assert torch.equal(fixed_first, fixed[0][0])

    none = ZalffDataset(
        [row], expected_affine=affine, target_shape=(8, 10, 8),
        training=True, seed=42, augmentation_mode="none",
    )
    validation = ZalffDataset(
        [row], expected_affine=affine, target_shape=(8, 10, 8),
        training=False, seed=42, augmentation_mode="epoch",
    )
    assert torch.equal(none[0][0], validation[0][0])
    validation.set_epoch(3)
    assert torch.equal(validation[0][0], none[0][0])


def test_run_artifacts_contain_epoch_metrics_configuration_and_environment(
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)
    model = TinyStagedModel()
    config = TrainingConfig(
        head=StageConfig(learning_rate=1e-2, maximum_epochs=1),
        fine_tune=StageConfig(learning_rate=1e-3, maximum_epochs=1),
        patience=2,
        minimum_delta=1e-4,
        weight_decay=1e-5,
        threshold=0.5,
    )
    result = train_two_stage(
        model=model,
        train_loader=_loader(),
        validation_loader=_loader(),
        config=config,
        output_directory=tmp_path,
        device=torch.device("cpu"),
        train_labels=[0, 0, 1, 1],
    )

    metrics_path, metadata_path = write_run_artifacts(
        result=result,
        config=config,
        output_directory=tmp_path,
        seed=42,
        split_sha256="a" * 64,
        runtime_seconds=1.25,
        peak_vram_bytes=0,
    )

    with metrics_path.open(newline="", encoding="ascii") as stream:
        rows = list(csv.DictReader(stream))
    metadata = json.loads(metadata_path.read_text(encoding="ascii"))
    assert len(rows) == 2
    assert {row["stage"] for row in rows} == {"head", "fine_tune"}
    assert metadata["seed"] == 42
    assert metadata["split_sha256"] == "a" * 64
    assert metadata["configuration_sha256"]
    assert metadata["runtime_seconds"] == pytest.approx(1.25)
    assert metadata["peak_vram_bytes"] == 0
    assert metadata["environment"]["torch_version"] == torch.__version__


def test_training_manifest_rejects_test_rows_and_maps_diagnoses(tmp_path: Path) -> None:
    safe_path = tmp_path / "tuning.csv"
    safe_path.write_text(
        "subject_id,diagnosis,split,zalff_path\n"
        "A0001,healthy_control,train,a.nii\n"
        "A0002,schizophrenia,validation,b.nii\n",
        encoding="ascii",
    )
    rows = read_tuning_manifest(safe_path)
    assert [(row.subject_id, row.label, row.split) for row in rows] == [
        ("A0001", 0, "train"),
        ("A0002", 1, "validation"),
    ]

    unsafe_path = tmp_path / "unsafe.csv"
    unsafe_path.write_text(
        "subject_id,diagnosis,split,zalff_path\n"
        "A0003,schizophrenia,test,c.nii\n",
        encoding="ascii",
    )
    with pytest.raises(ValueError, match="test rows"):
        read_tuning_manifest(unsafe_path)


def test_split_lock_verification_detects_tampering(tmp_path: Path) -> None:
    split_path = tmp_path / "split.csv"
    split_path.write_text("subject_id,split\nA0001,train\n", encoding="ascii")
    import hashlib

    expected = hashlib.sha256(split_path.read_bytes()).hexdigest()
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(
        json.dumps({"split_sha256": expected}) + "\n",
        encoding="ascii",
    )
    assert verify_split_lock(split_path, lock_path) == expected

    split_path.write_text("subject_id,split\nA0001,test\n", encoding="ascii")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_split_lock(split_path, lock_path)


def test_tuning_manifest_must_match_locked_subject_labels_and_assignments(
    tmp_path: Path,
) -> None:
    split_path = tmp_path / "split.csv"
    split_path.write_text(
        "subject_id,diagnosis,split,zalff_path\n"
        "A0001,healthy_control,train,local-a.nii\n"
        "A0002,schizophrenia,validation,local-b.nii\n"
        "A0003,schizophrenia,test,local-c.nii\n",
        encoding="ascii",
    )
    rows = [
        ManifestRow("A0001", "healthy_control", 0, "train", Path("hpc-a.nii")),
        ManifestRow("A0002", "schizophrenia", 1, "validation", Path("hpc-b.nii")),
    ]
    verify_tuning_manifest_against_split(rows, split_path)

    wrong_label = [
        ManifestRow("A0001", "schizophrenia", 1, "train", Path("hpc-a.nii")),
        rows[1],
    ]
    with pytest.raises(ValueError, match="does not match locked split"):
        verify_tuning_manifest_against_split(wrong_label, split_path)

    with pytest.raises(ValueError, match="coverage"):
        verify_tuning_manifest_against_split(rows[:1], split_path)


def test_tuning_manifest_lock_requires_exact_83_row_manifest(tmp_path: Path) -> None:
    import hashlib

    manifest = tmp_path / "tuning.csv"
    rows = []
    for index in range(83):
        split = "train" if index < 68 else "validation"
        rows.append(
            f"A{index:08d},healthy_control,{split},data/zalff/A{index:08d}.nii\n"
        )
    manifest.write_text(
        "subject_id,diagnosis,split,zalff_path\n" + "".join(rows),
        encoding="ascii",
    )
    checksum = hashlib.sha256(manifest.read_bytes()).hexdigest()
    lock = tmp_path / "tuning.lock.json"
    lock.write_text(
        json.dumps(
            {
                "allowed_splits": ["train", "validation"],
                "parent_split_sha256": "a" * 64,
                "split_counts": {"train": 68, "validation": 15},
                "tuning_manifest_sha256": checksum,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="ascii",
    )

    assert verify_tuning_manifest_lock(manifest, lock) == "a" * 64

    manifest.write_text(
        manifest.read_text(encoding="ascii").replace(
            ",validation,", ",test,", 1
        ),
        encoding="ascii",
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_tuning_manifest_lock(manifest, lock)


def test_training_config_loads_fixed_chapter_three_values(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "training:\n"
        "  head_learning_rate: 0.001\n"
        "  fine_tune_learning_rate: 0.00005\n"
        "  head_maximum_epochs: 30\n"
        "  fine_tune_maximum_epochs: 50\n"
        "  early_stopping_patience: 5\n"
        "  minimum_validation_loss_improvement: 0.0001\n"
        "  weight_decay: 0.00001\n"
        "  classification_threshold: 0.5\n",
        encoding="ascii",
    )
    config = load_training_config(config_path)
    assert config.head == StageConfig(learning_rate=1e-3, maximum_epochs=30)
    assert config.fine_tune == StageConfig(
        learning_rate=5e-5,
        maximum_epochs=50,
    )
    assert config.patience == 5
    assert config.minimum_delta == pytest.approx(1e-4)
    assert config.weight_decay == pytest.approx(1e-5)
    assert config.augmentation_mode == "fixed"

    config_path.write_text(
        config_path.read_text(encoding="ascii").replace(
            "  classification_threshold: 0.5\n",
            "  classification_threshold: 0.5\n  augmentation_mode: epoch\n",
        ),
        encoding="ascii",
    )
    assert load_training_config(config_path).augmentation_mode == "epoch"


def test_zalff_dataset_loads_real_nifti_and_returns_label(tmp_path: Path) -> None:
    affine = np.array(
        [
            [3.0, 0.0, 0.0, -90.0],
            [0.0, 3.0, 0.0, -126.0],
            [0.0, 0.0, 3.0, -72.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    path = tmp_path / "subject.nii"
    volume = np.arange(4 * 5 * 4, dtype=np.float32).reshape((4, 5, 4)) + 1.0
    _write_nifti(path, volume, affine)
    row = ManifestRow(
        subject_id="A0001",
        diagnosis="schizophrenia",
        label=1,
        split="validation",
        zalff_path=path,
    )
    dataset = ZalffDataset(
        [row],
        expected_affine=affine,
        target_shape=(8, 10, 8),
        training=False,
        seed=42,
    )

    tensor, label = dataset[0]
    assert tensor.shape == (1, 8, 10, 8)
    assert torch.isfinite(tensor).all()
    assert label.item() == pytest.approx(1.0)
