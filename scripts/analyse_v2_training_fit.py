"""Compare V2 checkpoint scores on training and validation participants."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import zipfile

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capstone.evaluation import summarise_probabilities  # noqa: E402


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_zip", type=Path)
    parser.add_argument("validation_tar", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs" / "v2" / "training_fit_analysis.json",
    )
    args = parser.parse_args()

    split_rows = read_csv(ROOT / "metadata" / "split_seed42.csv")
    labels = {"healthy_control": 0, "schizophrenia": 1}
    expected = {
        row["subject_id"]: (row["split"], labels[row["diagnosis"]])
        for row in split_rows
    }
    motion = {
        row["subject_id"]: float(row["mean_fd_power_mm"])
        for row in read_csv(ROOT / "metadata" / "cohort_motion_audit.csv")
    }
    output: dict[str, object] = {
        "data_scope": "train_and_validation_only",
        "training_archive_sha256": hashlib.sha256(args.training_zip.read_bytes()).hexdigest(),
        "validation_archive_sha256": hashlib.sha256(args.validation_tar.read_bytes()).hexdigest(),
        "runs": [],
        "ensembles": {},
    }
    ensemble_parts: dict[str, list[list[float]]] = {"train": [], "validation": []}
    reference_ids: dict[str, list[str]] = {}
    reference_targets: dict[str, list[int]] = {}
    with zipfile.ZipFile(args.training_zip) as training_archive, tarfile.open(
        args.validation_tar, "r:gz"
    ) as validation_archive:
        if training_archive.testzip() is not None:
            raise ValueError("Training ZIP failed CRC check")
        for seed in (42, 123, 2026):
            run_id = f"v2_aug_none_seed{seed}"
            documents = {
                "train": json.loads(training_archive.read(f"{run_id}.json")),
                "validation": json.load(
                    validation_archive.extractfile(
                        f"artifacts/v2_augmentation_diagnostics/{run_id}.json"
                    )
                ),
            }
            for split, document in documents.items():
                if document["data_scope"] != f"{split}_only":
                    raise ValueError(f"Unexpected data scope for {run_id} {split}")
                if len(document["reports"]) != 1:
                    raise ValueError(f"Unexpected report count for {run_id} {split}")
                report = document["reports"][0]
                predictions = report["predictions"]
                ids = [p["subject_id"] for p in predictions]
                targets = [int(p["target"]) for p in predictions]
                probabilities = [float(p["probability"]) for p in predictions]
                if len(ids) != (68 if split == "train" else 15) or len(set(ids)) != len(ids):
                    raise ValueError(f"Unexpected subjects for {run_id} {split}")
                if any(expected[subject] != (split, target) for subject, target in zip(ids, targets, strict=True)):
                    raise ValueError(f"Split or label mismatch for {run_id} {split}")
                if split not in reference_ids:
                    reference_ids[split], reference_targets[split] = ids, targets
                elif ids != reference_ids[split] or targets != reference_targets[split]:
                    raise ValueError(f"Subject order mismatch for {run_id} {split}")
                summary = summarise_probabilities(
                    probabilities=probabilities, targets=targets, threshold=0.5
                )
                if not np.isclose(summary["roc_auc"], report["summary"]["roc_auc"]):
                    raise ValueError(f"AUC mismatch for {run_id} {split}")
                positive_scores = [p for p, y in zip(probabilities, targets, strict=True) if y]
                negative_scores = [p for p, y in zip(probabilities, targets, strict=True) if not y]
                output["runs"].append(
                    {
                        "run_id": run_id,
                        "split": split,
                        "summary": summary,
                        "mean_positive_score": float(np.mean(positive_scores)),
                        "mean_negative_score": float(np.mean(negative_scores)),
                        "score_motion_spearman": float(
                            spearmanr(probabilities, [motion[s] for s in ids]).statistic
                        ),
                    }
                )
                ensemble_parts[split].append(probabilities)

    for split in ("train", "validation"):
        probabilities = np.mean(ensemble_parts[split], axis=0).tolist()
        targets = reference_targets[split]
        ids = reference_ids[split]
        output["ensembles"][split] = {
            "summary": summarise_probabilities(
                probabilities=probabilities, targets=targets, threshold=0.5
            ),
            "score_motion_spearman": float(
                spearmanr(probabilities, [motion[s] for s in ids]).statistic
            ),
        }
    for split in ("train", "validation"):
        ids = reference_ids[split]
        output["ensembles"][split]["mean_fd_mm"] = float(
            np.mean([motion[s] for s in ids])
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="ascii")
    for split in ("train", "validation"):
        ensemble = output["ensembles"][split]
        print(
            split,
            "n",
            ensemble["summary"]["examples"],
            "ensemble_auc",
            round(ensemble["summary"]["roc_auc"], 3),
            "positives_at_0.5",
            ensemble["summary"]["predicted_positive"],
            "score_motion_spearman",
            round(ensemble["score_motion_spearman"], 3),
            "mean_fd_mm",
            round(ensemble["mean_fd_mm"], 3),
        )
    print("OUTPUT", args.output)


if __name__ == "__main__":
    main()
