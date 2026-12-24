"""Validation-only probability diagnostics for binary classification."""

from __future__ import annotations

import math
import statistics
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def select_balanced_training_rows(
    rows: Iterable[object],
    *,
    per_class: int = 4,
) -> list[object]:
    """Select a deterministic balanced subset from training rows only."""

    if per_class <= 0:
        raise ValueError("Examples per class must be positive")
    selected: list[object] = []
    for label in (0, 1):
        candidates = [
            row
            for row in rows
            if getattr(row, "split", None) == "train"
            and int(getattr(row, "label", -1)) == label
        ]
        if len(candidates) < per_class:
            raise ValueError(f"Tiny overfit requires {per_class} examples per class")
        selected.extend(candidates[:per_class])
    return selected


def collect_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[float], list[int]]:
    """Collect sigmoid probabilities and binary targets in loader order."""

    model.to(device)
    model.eval()
    probabilities: list[float] = []
    targets: list[int] = []
    with torch.no_grad():
        for inputs, batch_targets in loader:
            logits = model(inputs.to(device=device, dtype=torch.float32)).reshape(-1)
            batch_probabilities = torch.sigmoid(logits).cpu().tolist()
            batch_values = batch_targets.reshape(-1).to(torch.int64).cpu().tolist()
            probabilities.extend(float(value) for value in batch_probabilities)
            targets.extend(int(value) for value in batch_values)
    if not probabilities:
        raise ValueError("Data loader contains no examples")
    return probabilities, targets


def _roc_auc(probabilities: list[float], targets: list[int]) -> float:
    positive = [value for value, target in zip(probabilities, targets, strict=True) if target == 1]
    negative = [value for value, target in zip(probabilities, targets, strict=True) if target == 0]
    if not positive or not negative:
        raise ValueError("Targets must contain both classes")
    favourable = 0.0
    for positive_value in positive:
        for negative_value in negative:
            if positive_value > negative_value:
                favourable += 1.0
            elif positive_value == negative_value:
                favourable += 0.5
    return favourable / (len(positive) * len(negative))


def summarise_probabilities(
    *,
    probabilities: Iterable[float],
    targets: Iterable[int],
    threshold: float = 0.5,
) -> dict[str, float | int | None]:
    """Summarise discrimination, probability spread and thresholded confusion."""

    values = [float(value) for value in probabilities]
    labels = [int(value) for value in targets]
    if not values or len(values) != len(labels):
        raise ValueError("Probabilities and targets must have equal non-zero lengths")
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("Probabilities must be finite values between zero and one")
    if any(value not in {0, 1} for value in labels):
        raise ValueError("Targets must contain only zero and one")
    if set(labels) != {0, 1}:
        raise ValueError("Targets must contain both classes")
    if not 0.0 < threshold < 1.0:
        raise ValueError("Threshold must be between zero and one")

    predictions = [int(value >= threshold) for value in values]
    true_positive = sum(prediction == 1 and target == 1 for prediction, target in zip(predictions, labels, strict=True))
    true_negative = sum(prediction == 0 and target == 0 for prediction, target in zip(predictions, labels, strict=True))
    false_positive = sum(prediction == 1 and target == 0 for prediction, target in zip(predictions, labels, strict=True))
    false_negative = sum(prediction == 0 and target == 1 for prediction, target in zip(predictions, labels, strict=True))
    denominator = 2 * true_positive + false_positive + false_negative
    f1 = 0.0 if denominator == 0 else 2 * true_positive / denominator
    predicted_positive = true_positive + false_positive
    precision = (
        None if predicted_positive == 0 else true_positive / predicted_positive
    )
    sensitivity = true_positive / (true_positive + false_negative)
    specificity = true_negative / (true_negative + false_positive)
    return {
        "examples": len(values),
        "threshold": threshold,
        "probability_minimum": min(values),
        "probability_maximum": max(values),
        "probability_mean": statistics.fmean(values),
        "probability_std": statistics.pstdev(values),
        "roc_auc": _roc_auc(values, labels),
        "accuracy": (true_positive + true_negative) / len(values),
        "balanced_accuracy": (sensitivity + specificity) / 2.0,
        "precision": precision,
        "f1": f1,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "predicted_positive": predicted_positive,
    }


def stratified_bootstrap_metrics(
    *,
    probabilities: Iterable[float],
    targets: Iterable[int],
    threshold: float,
    repetitions: int = 2000,
    seed: int = 42,
) -> list[dict[str, float | int | None]]:
    """Return deterministic class-stratified bootstrap metric samples."""

    values = [float(value) for value in probabilities]
    labels = [int(value) for value in targets]
    if repetitions <= 0:
        raise ValueError("Bootstrap repetitions must be positive")
    if len(values) != len(labels) or not values:
        raise ValueError("Probabilities and targets must have equal non-zero lengths")
    class_indices = {
        label: np.asarray(
            [index for index, target in enumerate(labels) if target == label],
            dtype=np.int64,
        )
        for label in (0, 1)
    }
    if any(indices.size == 0 for indices in class_indices.values()):
        raise ValueError("Targets must contain both classes")

    rng = np.random.default_rng(seed)
    samples: list[dict[str, float | int | None]] = []
    for repetition in range(repetitions):
        selected = np.concatenate(
            [
                rng.choice(indices, size=indices.size, replace=True)
                for indices in class_indices.values()
            ]
        )
        summary = summarise_probabilities(
            probabilities=[values[int(index)] for index in selected],
            targets=[labels[int(index)] for index in selected],
            threshold=threshold,
        )
        samples.append({"bootstrap_repetition": repetition + 1, **summary})
    return samples


def calibrate_probability_ensemble(
    *,
    probability_runs: Iterable[Iterable[float]],
    targets: Iterable[int],
) -> dict[str, object]:
    """Average validation probabilities and select a balanced-accuracy threshold."""

    runs = [[float(value) for value in run] for run in probability_runs]
    labels = [int(value) for value in targets]
    if not runs:
        raise ValueError("At least one probability run is required")
    if any(len(run) != len(labels) for run in runs):
        raise ValueError("Every probability run must contain the same number of examples")
    ensemble = [
        statistics.fmean(run[index] for run in runs)
        for index in range(len(labels))
    ]
    unique = sorted(set(ensemble))
    if len(unique) == 1:
        candidates = [unique[0]]
    else:
        candidates = [max(1e-12, unique[0] / 2.0)]
        candidates.extend(
            (left + right) / 2.0 for left, right in zip(unique, unique[1:])
        )
        candidates.append(min(1.0 - 1e-12, (unique[-1] + 1.0) / 2.0))
    evaluated = [
        (
            threshold,
            summarise_probabilities(
                probabilities=ensemble,
                targets=labels,
                threshold=threshold,
            ),
        )
        for threshold in candidates
    ]
    selected_threshold, calibrated = max(
        evaluated,
        key=lambda item: (
            float(item[1]["balanced_accuracy"]),
            float(item[1]["f1"]),
            -abs(item[0] - 0.5),
        ),
    )
    return {
        "selection_metric": "validation_balanced_accuracy",
        "tie_breaks": ["validation_f1", "threshold_closest_to_0.5"],
        "selected_threshold": selected_threshold,
        "ensemble_probabilities": ensemble,
        "uncalibrated_summary": summarise_probabilities(
            probabilities=ensemble,
            targets=labels,
            threshold=0.5,
        ),
        "calibrated_summary": calibrated,
    }
