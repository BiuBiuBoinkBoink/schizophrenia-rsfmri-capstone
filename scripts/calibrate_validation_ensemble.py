"""Build a validation-only probability ensemble and select its threshold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from capstone.evaluation import calibrate_probability_ensemble


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    if arguments.output.exists():
        raise FileExistsError(f"Ensemble output already exists: {arguments.output}")

    subject_ids: list[str] | None = None
    targets: list[int] | None = None
    probability_runs: list[list[float]] = []
    checkpoints: list[str] = []
    for input_path in arguments.input:
        document = json.loads(input_path.read_text(encoding="ascii"))
        if document.get("data_split") not in {None, "validation"}:
            raise ValueError(f"Input is not validation-only: {input_path}")
        if document.get("data_scope") != "validation_only":
            raise ValueError(f"Input is not validation-only: {input_path}")
        for report in document.get("reports", []):
            predictions = report.get("predictions")
            if not isinstance(predictions, list) or not predictions:
                raise ValueError(f"Input contains no predictions: {input_path}")
            current_ids = [str(item["subject_id"]) for item in predictions]
            current_targets = [int(item["target"]) for item in predictions]
            current_probabilities = [float(item["probability"]) for item in predictions]
            if subject_ids is None:
                subject_ids = current_ids
                targets = current_targets
            elif current_ids != subject_ids or current_targets != targets:
                raise ValueError("Validation subjects or targets differ between runs")
            probability_runs.append(current_probabilities)
            checkpoints.append(str(report["checkpoint"]))

    if subject_ids is None or targets is None:
        raise ValueError("No validation reports were supplied")
    result = calibrate_probability_ensemble(
        probability_runs=probability_runs,
        targets=targets,
    )
    result.update(
        {
            "data_scope": "validation_only",
            "ensemble_size": len(probability_runs),
            "checkpoints": checkpoints,
            "subject_ids": subject_ids,
            "targets": targets,
        }
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
