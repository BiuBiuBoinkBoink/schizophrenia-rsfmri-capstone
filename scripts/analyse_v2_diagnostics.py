"""Summarise the nine V2 augmentation runs from a compact HPC tar archive."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capstone.evaluation import summarise_probabilities  # noqa: E402


def read_member(archive: tarfile.TarFile, name: str) -> bytes:
    member = archive.getmember(name)
    if not member.isfile():
        raise ValueError(f"Expected regular file: {name}")
    stream = archive.extractfile(member)
    if stream is None:
        raise ValueError(f"Could not read: {name}")
    return stream.read()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs" / "v2" / "augmentation_archive_analysis.json",
    )
    args = parser.parse_args()

    run_results = []
    ensembles = []
    subject_ids = None
    targets = None
    with tarfile.open(args.archive, "r:gz") as archive:
        for mode in ("none", "fixed", "epoch"):
            probabilities_by_seed = []
            for seed in (42, 123, 2026):
                run_id = f"v2_aug_{mode}_seed{seed}"
                diagnostic = json.loads(
                    read_member(
                        archive,
                        f"artifacts/v2_augmentation_diagnostics/{run_id}.json",
                    )
                )
                metadata = json.loads(
                    read_member(archive, f"runs/tuning/{run_id}/run_metadata.json")
                )
                epochs = list(
                    csv.DictReader(
                        io.StringIO(
                            read_member(
                                archive, f"runs/tuning/{run_id}/epoch_metrics.csv"
                            ).decode("ascii")
                        )
                    )
                )
                if diagnostic["data_scope"] != "validation_only":
                    raise ValueError(f"{run_id} is not validation-only")
                if metadata["seed"] != seed or metadata["configuration"]["augmentation_mode"] != mode:
                    raise ValueError(f"{run_id} metadata disagrees with filename")
                if len(epochs) != 80:
                    raise ValueError(f"{run_id} has {len(epochs)} rather than 80 epochs")
                if len(diagnostic["reports"]) != 1:
                    raise ValueError(f"{run_id} has an unexpected number of reports")
                report = diagnostic["reports"][0]
                predictions = report["predictions"]
                current_ids = [p["subject_id"] for p in predictions]
                current_targets = [int(p["target"]) for p in predictions]
                current_probabilities = [float(p["probability"]) for p in predictions]
                if subject_ids is None:
                    subject_ids, targets = current_ids, current_targets
                elif current_ids != subject_ids or current_targets != targets:
                    raise ValueError(f"{run_id} subject order or targets differ")
                if len(current_ids) != 15 or set(current_targets) != {0, 1}:
                    raise ValueError(f"{run_id} does not have the expected validation set")
                computed_summary = summarise_probabilities(
                    probabilities=current_probabilities,
                    targets=current_targets,
                    threshold=0.5,
                )
                for key in ("accuracy", "roc_auc", "f1", "predicted_positive"):
                    if not np.isclose(computed_summary[key], report["summary"][key]):
                        raise ValueError(f"{run_id} {key} summary disagrees with predictions")

                selected = [
                    row for row in epochs
                    if row["stage"] == report["checkpoint_stage"]
                    and int(row["epoch"]) == int(report["checkpoint_epoch"])
                ]
                if len(selected) != 1:
                    raise ValueError(f"{run_id} selected epoch is missing or duplicated")
                run_results.append(
                    {
                        "run_id": run_id,
                        "mode": mode,
                        "seed": seed,
                        "best_checkpoint_stage": report["checkpoint_stage"],
                        "best_checkpoint_epoch": report["checkpoint_epoch"],
                        "selected_epoch_train_loss": float(selected[0]["train_loss"]),
                        "selected_epoch_train_f1": float(selected[0]["train_f1"]),
                        "best_validation_loss": float(metadata["best_validation_loss"]),
                        "minimum_train_loss": min(float(r["train_loss"]) for r in epochs),
                        "last_train_loss": float(epochs[-1]["train_loss"]),
                        "maximum_train_accuracy": max(float(r["train_accuracy"]) for r in epochs),
                        "maximum_train_f1": max(float(r["train_f1"]) for r in epochs),
                        "maximum_validation_accuracy": max(float(r["validation_accuracy"]) for r in epochs),
                        "maximum_validation_f1": max(float(r["validation_f1"]) for r in epochs),
                        "runtime_seconds": float(metadata["runtime_seconds"]),
                        "validation": computed_summary,
                    }
                )
                probabilities_by_seed.append(current_probabilities)
            ensemble_probabilities = np.mean(probabilities_by_seed, axis=0).tolist()
            ensembles.append(
                {
                    "mode": mode,
                    "seeds": [42, 123, 2026],
                    "validation": summarise_probabilities(
                        probabilities=ensemble_probabilities,
                        targets=targets,
                        threshold=0.5,
                    ),
                    "probabilities": ensemble_probabilities,
                }
            )

    result = {
        "source_archive": str(args.archive),
        "source_archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "data_scope": "validation_only",
        "subject_ids": subject_ids,
        "targets": targets,
        "runs": run_results,
        "ensembles": ensembles,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="ascii")
    for mode in ("none", "fixed", "epoch"):
        runs = [r for r in run_results if r["mode"] == mode]
        ensemble = next(e for e in ensembles if e["mode"] == mode)
        print(
            mode,
            "individual_auc",
            [round(r["validation"]["roc_auc"], 3) for r in runs],
            "train_loss_min",
            [round(r["minimum_train_loss"], 4) for r in runs],
            "train_f1_at_best",
            [round(r["selected_epoch_train_f1"], 3) for r in runs],
            "ensemble_auc",
            round(ensemble["validation"]["roc_auc"], 3),
            "ensemble_balanced_accuracy",
            round(ensemble["validation"]["balanced_accuracy"], 3),
            "ensemble_probability_std",
            round(ensemble["validation"]["probability_std"], 6),
        )
    print("OUTPUT", args.output)


if __name__ == "__main__":
    main()
