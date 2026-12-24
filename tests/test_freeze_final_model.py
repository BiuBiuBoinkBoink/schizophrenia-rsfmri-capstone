from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.freeze_final_model import freeze_final_model


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path: Path) -> dict[str, object]:
    checkpoints = []
    configs = []
    for seed in (42, 123, 2026):
        checkpoint = tmp_path / f"seed{seed}.pt"
        checkpoint.write_bytes(f"checkpoint-{seed}".encode("ascii"))
        checkpoints.append(checkpoint)
        config = tmp_path / f"seed{seed}.yaml"
        config.write_text(f"seed: {seed}\n", encoding="ascii")
        configs.append(config)
    tuning_manifest = tmp_path / "tuning.csv"
    tuning_manifest.write_text("subject_id,split\nA1,train\n", encoding="ascii")
    tuning_lock = tmp_path / "tuning.lock.json"
    tuning_lock.write_text(
        json.dumps(
            {
                "tuning_manifest_sha256": _sha256(tuning_manifest),
                "parent_split_sha256": "a" * 64,
            }
        )
        + "\n",
        encoding="ascii",
    )
    evaluation_code = tmp_path / "evaluate.py"
    evaluation_code.write_text("print('evaluate')\n", encoding="ascii")
    ensemble = tmp_path / "ensemble.json"
    ensemble.write_text(
        json.dumps(
            {
                "data_scope": "validation_only",
                "ensemble_size": 3,
                "checkpoints": [str(path) for path in checkpoints],
                "selected_threshold": 0.467,
            }
        )
        + "\n",
        encoding="ascii",
    )
    return {
        "ensemble": ensemble,
        "checkpoints": checkpoints,
        "configs": configs,
        "tuning_manifest": tuning_manifest,
        "tuning_lock": tuning_lock,
        "evaluation_code": evaluation_code,
        "output": tmp_path / "freeze.json",
    }


def test_freeze_binds_all_validation_selected_artifacts(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)

    output = freeze_final_model(**paths)
    document = json.loads(output.read_text(encoding="ascii"))

    assert document["status"] == "frozen"
    assert document["decision_threshold"] == pytest.approx(0.467)
    assert document["split_sha256"] == "a" * 64
    assert document["tuning_manifest_sha256"] == _sha256(paths["tuning_manifest"])
    assert document["validation_ensemble_sha256"] == _sha256(paths["ensemble"])
    assert document["evaluation_code_sha256"] == _sha256(paths["evaluation_code"])
    assert len(document["checkpoint_artifacts"]) == 3
    assert len(document["configuration_artifacts"]) == 3
    assert all(len(item["sha256"]) == 64 for item in document["checkpoint_artifacts"])
    assert document["created_at"].endswith("+00:00")


def test_freeze_rejects_non_validation_ensemble(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    ensemble = paths["ensemble"]
    document = json.loads(ensemble.read_text(encoding="ascii"))
    document["data_scope"] = "test"
    ensemble.write_text(json.dumps(document) + "\n", encoding="ascii")

    with pytest.raises(ValueError, match="validation-only"):
        freeze_final_model(**paths)


def test_freeze_is_immutable(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    freeze_final_model(**paths)

    with pytest.raises(FileExistsError):
        freeze_final_model(**paths)
