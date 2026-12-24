"""Evaluate the frozen ensemble on the released locked test set exactly once."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.data import load_zalff
from capstone.evaluation import stratified_bootstrap_metrics, summarise_probabilities
from capstone.model import medicalnet_resnet18
from capstone.train import ManifestRow, ZalffDataset


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_final_output_directory(path: Path) -> Path:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Final test output already exists: {path}")
    path.mkdir(parents=True)
    return path


def load_locked_test_rows(
    test_release: Path,
    tuning_manifest: Path,
) -> list[ManifestRow]:
    diagnosis_labels = {"healthy_control": 0, "schizophrenia": 1}
    tuning_ids: set[str] = set()
    with Path(tuning_manifest).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if "subject_id" not in (reader.fieldnames or ()):
            raise ValueError("Tuning manifest is missing subject_id")
        for raw in reader:
            subject_id = raw["subject_id"].strip().upper()
            if subject_id:
                tuning_ids.add(subject_id)

    rows: list[ManifestRow] = []
    seen: set[str] = set()
    with Path(test_release).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"subject_id", "diagnosis", "split", "zalff_path"}
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError("Test release is missing columns: " + ", ".join(missing))
        for raw in reader:
            subject_id = raw["subject_id"].strip().upper()
            diagnosis = raw["diagnosis"].strip()
            split = raw["split"].strip()
            zalff_path = raw["zalff_path"].strip()
            if not subject_id or subject_id in seen:
                raise ValueError(f"Duplicate or missing test subject: {subject_id}")
            if subject_id in tuning_ids:
                raise ValueError(f"Test/tuning subject overlap: {subject_id}")
            if diagnosis not in diagnosis_labels:
                raise ValueError(f"Unsupported diagnosis for {subject_id}: {diagnosis}")
            if split != "test":
                raise ValueError(f"Released subject is not assigned to test: {subject_id}")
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
    if len(rows) != 15:
        raise ValueError(f"Expected 15 locked test subjects, found {len(rows)}")
    if {row.label for row in rows} != {0, 1}:
        raise ValueError("Locked test release must contain both classes")
    return rows


def _verify_artifact_list(
    *,
    label: str,
    provided: list[Path],
    frozen: object,
) -> None:
    if not isinstance(frozen, list) or len(frozen) != len(provided):
        raise ValueError(f"Frozen {label} list does not match supplied artifacts")
    for path, record in zip(provided, frozen, strict=True):
        if not isinstance(record, dict) or record.get("path") != str(path):
            raise ValueError(f"Frozen {label} path does not match: {path}")
        if record.get("sha256") != _sha256(path):
            raise ValueError(f"{label} checksum mismatch: {path}")


def verify_frozen_artifacts(
    *,
    freeze: Path,
    checkpoints: list[Path],
    configs: list[Path],
    evaluation_code: Path,
) -> dict[str, object]:
    document = json.loads(Path(freeze).read_text(encoding="ascii"))
    if document.get("status") != "frozen":
        raise ValueError("Freeze artifact status must be frozen")
    _verify_artifact_list(
        label="checkpoint",
        provided=[Path(path) for path in checkpoints],
        frozen=document.get("checkpoint_artifacts"),
    )
    _verify_artifact_list(
        label="configuration",
        provided=[Path(path) for path in configs],
        frozen=document.get("configuration_artifacts"),
    )
    if document.get("evaluation_code_sha256") != _sha256(evaluation_code):
        raise ValueError("Evaluation code checksum mismatch")
    if document.get("test_evaluations_completed") != 0:
        raise ValueError("Freeze artifact does not permit another test evaluation")
    return document


def _collect_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[float], list[float], list[int]]:
    model.to(device)
    model.eval()
    logits: list[float] = []
    probabilities: list[float] = []
    targets: list[int] = []
    with torch.no_grad():
        for inputs, batch_targets in loader:
            batch_logits = model(inputs.to(device=device, dtype=torch.float32)).reshape(-1)
            logits.extend(float(value) for value in batch_logits.cpu().tolist())
            probabilities.extend(
                float(value) for value in torch.sigmoid(batch_logits).cpu().tolist()
            )
            targets.extend(
                int(value)
                for value in batch_targets.reshape(-1).to(torch.int64).cpu().tolist()
            )
    if not logits:
        raise ValueError("Locked test data loader contains no examples")
    return logits, probabilities, targets


def _confidence_intervals(
    bootstrap: list[dict[str, float | int | None]],
) -> dict[str, dict[str, float] | None]:
    intervals: dict[str, dict[str, float] | None] = {}
    for metric in (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "f1",
        "roc_auc",
    ):
        values = [float(row[metric]) for row in bootstrap if row[metric] is not None]
        intervals[metric] = (
            None
            if not values
            else {
                "lower_95": float(np.percentile(values, 2.5)),
                "upper_95": float(np.percentile(values, 97.5)),
            }
        )
    return intervals


def evaluate_locked_test(arguments: argparse.Namespace) -> Path:
    checkpoints = [Path(path) for path in arguments.checkpoints]
    configs = [Path(path) for path in arguments.configs]
    freeze = verify_frozen_artifacts(
        freeze=arguments.freeze,
        checkpoints=checkpoints,
        configs=configs,
        evaluation_code=Path(__file__),
    )
    rows = load_locked_test_rows(arguments.test_release, arguments.tuning_manifest)
    device = torch.device(arguments.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    configurations = [yaml.safe_load(path.read_text(encoding="ascii")) for path in configs]
    first_training = configurations[0].get("training", {})
    reference = load_zalff(rows[0].zalff_path, rows[0].subject_id)
    dataset = ZalffDataset(
        rows,
        expected_affine=reference.affine,
        training=False,
        seed=42,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(first_training.get("batch_size", 4)),
        shuffle=False,
        num_workers=0,
    )

    model_logits: list[list[float]] = []
    model_probabilities: list[list[float]] = []
    targets: list[int] | None = None
    for checkpoint_path, configuration in zip(checkpoints, configurations, strict=True):
        model_configuration = configuration.get("model", {})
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
        logits, probabilities, collected_targets = _collect_logits(model, loader, device)
        if targets is not None and collected_targets != targets:
            raise ValueError("Target order changed between ensemble models")
        targets = collected_targets
        model_logits.append(logits)
        model_probabilities.append(probabilities)

    assert targets is not None
    ensemble_probabilities = [
        statistics.fmean(run[index] for run in model_probabilities)
        for index in range(len(rows))
    ]
    threshold = float(freeze["decision_threshold"])
    point = summarise_probabilities(
        probabilities=ensemble_probabilities,
        targets=targets,
        threshold=threshold,
    )
    bootstrap = stratified_bootstrap_metrics(
        probabilities=ensemble_probabilities,
        targets=targets,
        threshold=threshold,
        repetitions=arguments.bootstrap_repetitions,
        seed=arguments.bootstrap_seed,
    )

    output = prepare_final_output_directory(arguments.output_directory)
    prediction_fields = ["subject_id", "diagnosis", "target"]
    for index in range(len(checkpoints)):
        prediction_fields.extend([f"model_{index + 1}_logit", f"model_{index + 1}_probability"])
    prediction_fields.extend(["ensemble_probability", "prediction"])
    with (output / "test_predictions.csv").open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=prediction_fields, lineterminator="\n")
        writer.writeheader()
        for row_index, row in enumerate(rows):
            record: dict[str, object] = {
                "subject_id": row.subject_id,
                "diagnosis": row.diagnosis,
                "target": targets[row_index],
                "ensemble_probability": ensemble_probabilities[row_index],
                "prediction": int(ensemble_probabilities[row_index] >= threshold),
            }
            for model_index in range(len(checkpoints)):
                record[f"model_{model_index + 1}_logit"] = model_logits[model_index][row_index]
                record[f"model_{model_index + 1}_probability"] = model_probabilities[model_index][row_index]
            writer.writerow(record)

    with (output / "bootstrap_metrics.csv").open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(bootstrap[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(bootstrap)
    metrics = {
        "data_scope": "locked_test_only",
        "ensemble_size": len(checkpoints),
        "decision_threshold": threshold,
        "bootstrap_repetitions": arguments.bootstrap_repetitions,
        "bootstrap_seed": arguments.bootstrap_seed,
        "point_estimates": point,
        "confidence_intervals": _confidence_intervals(bootstrap),
        "freeze_sha256": _sha256(arguments.freeze),
    }
    (output / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", dest="checkpoints", required=True)
    parser.add_argument("--config", type=Path, action="append", dest="configs", required=True)
    parser.add_argument("--test-release", type=Path, required=True)
    parser.add_argument("--tuning-manifest", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    print(evaluate_locked_test(parse_args()))
