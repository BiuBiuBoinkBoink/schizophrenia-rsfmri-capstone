"""Freeze the validation-selected ensemble before locked-test release."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze_final_model(
    *,
    ensemble: Path,
    checkpoints: list[Path],
    configs: list[Path],
    tuning_manifest: Path,
    tuning_lock: Path,
    evaluation_code: Path,
    output: Path,
) -> Path:
    ensemble = Path(ensemble)
    checkpoints = [Path(path) for path in checkpoints]
    configs = [Path(path) for path in configs]
    tuning_manifest = Path(tuning_manifest)
    tuning_lock = Path(tuning_lock)
    evaluation_code = Path(evaluation_code)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Final freeze already exists: {output}")

    ensemble_document = json.loads(ensemble.read_text(encoding="ascii"))
    if ensemble_document.get("data_scope") != "validation_only":
        raise ValueError("Final selection must be validation-only")
    if ensemble_document.get("ensemble_size") != len(checkpoints):
        raise ValueError("Ensemble size does not match checkpoint count")
    expected_checkpoints = ensemble_document.get("checkpoints")
    if expected_checkpoints != [str(path) for path in checkpoints]:
        raise ValueError("Frozen checkpoints do not match the validation ensemble")
    if len(configs) != len(checkpoints):
        raise ValueError("Every checkpoint must have one configuration")
    threshold = float(ensemble_document["selected_threshold"])
    if not 0.0 < threshold < 1.0:
        raise ValueError("Decision threshold must be between zero and one")

    lock = json.loads(tuning_lock.read_text(encoding="ascii"))
    expected_tuning_sha = lock.get("tuning_manifest_sha256")
    if _sha256(tuning_manifest) != expected_tuning_sha:
        raise ValueError("Tuning manifest checksum mismatch")
    split_sha = lock.get("parent_split_sha256")
    if not isinstance(split_sha, str) or len(split_sha) != 64:
        raise ValueError("Tuning lock contains no parent split checksum")

    document = {
        "status": "frozen",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection_scope": "validation_only",
        "selection_metric": ensemble_document.get("selection_metric"),
        "decision_threshold": threshold,
        "threshold_source": "validation_balanced_accuracy",
        "ensemble_size": len(checkpoints),
        "split_sha256": split_sha,
        "tuning_manifest_sha256": expected_tuning_sha,
        "tuning_lock_sha256": _sha256(tuning_lock),
        "validation_ensemble_path": str(ensemble),
        "validation_ensemble_sha256": _sha256(ensemble),
        "evaluation_code_path": str(evaluation_code),
        "evaluation_code_sha256": _sha256(evaluation_code),
        "checkpoint_artifacts": [
            {"path": str(path), "sha256": _sha256(path)} for path in checkpoints
        ],
        "configuration_artifacts": [
            {"path": str(path), "sha256": _sha256(path)} for path in configs
        ],
        "test_evaluations_completed": 0,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensemble", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", dest="checkpoints", required=True)
    parser.add_argument("--config", type=Path, action="append", dest="configs", required=True)
    parser.add_argument("--tuning-manifest", type=Path, required=True)
    parser.add_argument("--tuning-lock", type=Path, required=True)
    parser.add_argument("--evaluation-code", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(freeze_final_model(**vars(arguments)))
