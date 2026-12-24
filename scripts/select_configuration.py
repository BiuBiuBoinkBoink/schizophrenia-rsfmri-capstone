"""Select a MedicalNet configuration using validation artifacts only."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


GPU_RATE_RM_PER_HOUR = 5.04


def _run_result(runs_root: Path, row: dict[str, str]) -> dict[str, object]:
    directory = runs_root / row["run_id"]
    metadata_path = directory / "run_metadata.json"
    metrics_path = directory / "epoch_metrics.csv"
    metadata = json.loads(metadata_path.read_text(encoding="ascii"))
    with metrics_path.open(newline="", encoding="ascii") as stream:
        metrics = list(csv.DictReader(stream))
    if not metrics:
        raise ValueError(f"Run {row['run_id']} has no epoch metrics")
    best_loss = float(metadata["best_validation_loss"])
    runtime = float(metadata["runtime_seconds"])
    peak_vram = int(metadata.get("peak_vram_bytes", 0))
    if not math.isfinite(best_loss) or not math.isfinite(runtime):
        raise ValueError(f"Run {row['run_id']} contains non-finite metadata")
    if runtime < 0 or peak_vram <= 0:
        raise ValueError(f"Run {row['run_id']} contains invalid resource evidence")
    parsed = []
    for metric in metrics:
        loss = float(metric["validation_loss"])
        f1 = float(metric["validation_f1"])
        if not math.isfinite(loss) or not math.isfinite(f1):
            raise ValueError(f"Run {row['run_id']} contains non-finite metrics")
        parsed.append((abs(loss - best_loss), loss, f1))
    difference, selected_loss, selected_f1 = min(parsed, key=lambda item: item[0])
    if difference > 1e-9:
        raise ValueError(f"Run {row['run_id']} metrics do not match its best checkpoint")
    checkpoint = Path(str(metadata.get("best_checkpoint", "")))
    if not checkpoint.is_file():
        raise ValueError(f"Run {row['run_id']} checkpoint is missing: {checkpoint}")
    return {
        "run_id": row["run_id"],
        "seed": int(row["seed"]),
        "validation_f1": selected_f1,
        "validation_loss": selected_loss,
        "runtime_seconds": runtime,
        "cost_rm": runtime / 3600.0 * GPU_RATE_RM_PER_HOUR,
        "checkpoint": str(checkpoint),
    }


def select_configuration(
    *,
    matrix: Path,
    runs_root: Path,
    output: Path,
    expected_seeds: tuple[int, ...],
    candidate_value: float | None = None,
) -> dict[str, object]:
    matrix = Path(matrix)
    runs_root = Path(runs_root)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Configuration selection already exists: {output}")
    with matrix.open(newline="", encoding="ascii") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Experiment matrix is empty")
    if any("test" in row.get("tuning_manifest", "").lower() for row in rows):
        raise ValueError("Experiment matrix contains a test-set input")
    if candidate_value is not None:
        rows = [
            row
            for row in rows
            if math.isclose(
                float(row["candidate_value"]),
                candidate_value,
                rel_tol=0,
                abs_tol=1e-12,
            )
        ]
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault((row["candidate_name"], row["candidate_value"]), []).append(row)
    expected = set(expected_seeds)
    summaries: list[dict[str, object]] = []
    all_results: dict[tuple[str, str], list[dict[str, object]]] = {}
    for key, candidate_rows in grouped.items():
        actual = {int(row["seed"]) for row in candidate_rows}
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"Candidate {key[1]} has missing seeds {missing} and extra seeds {extra}"
            )
        results = [_run_result(runs_root, row) for row in candidate_rows]
        all_results[key] = results
        f1_values = [float(item["validation_f1"]) for item in results]
        losses = [float(item["validation_loss"]) for item in results]
        summaries.append(
            {
                "candidate_name": key[0],
                "candidate_value": float(key[1]),
                "seeds": sorted(actual),
                "validation_f1_mean": statistics.fmean(f1_values),
                "validation_f1_std": statistics.pstdev(f1_values),
                "validation_loss_mean": statistics.fmean(losses),
                "validation_loss_std": statistics.pstdev(losses),
                "runtime_seconds_total": sum(float(item["runtime_seconds"]) for item in results),
                "cost_rm_total": sum(float(item["cost_rm"]) for item in results),
                "runs": results,
            }
        )
    selected = min(
        summaries,
        key=lambda item: (
            -float(item["validation_f1_mean"]),
            float(item["validation_loss_mean"]),
            float(item["cost_rm_total"]),
            float(item["candidate_value"]),
        ),
    )
    selected_key = next(
        key
        for key in all_results
        if key[0] == selected["candidate_name"]
        and math.isclose(
            float(key[1]),
            float(selected["candidate_value"]),
            rel_tol=0,
            abs_tol=1e-12,
        )
    )
    selected_run = min(
        all_results[selected_key],
        key=lambda item: (
            -float(item["validation_f1"]),
            float(item["validation_loss"]),
            int(item["seed"]),
        ),
    )
    document = {
        "selection_metric": "mean_validation_f1",
        "tie_breaks": ["lower_validation_loss", "lower_computational_cost"],
        "expected_seeds": list(expected_seeds),
        "selected_candidate_name": selected["candidate_name"],
        "selected_candidate_value": selected["candidate_value"],
        "selected_checkpoint": selected_run["checkpoint"],
        "selected_run_id": selected_run["run_id"],
        "candidate_summaries": sorted(
            summaries,
            key=lambda item: float(item["candidate_value"]),
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )
    return document


def _seeds(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-seeds", type=_seeds, required=True)
    parser.add_argument("--candidate-value", type=float)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(json.dumps(select_configuration(**vars(arguments)), sort_keys=True))
