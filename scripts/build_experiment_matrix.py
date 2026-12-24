"""Build a sequential validation-only MedicalNet experiment matrix."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
from typing import Iterable

import yaml


SEEDS = (42, 123, 2026)
TUNING_MANIFEST = "metadata/split_seed42_tuning_hpc.csv"
TUNING_LOCK = "metadata/split_seed42_tuning.lock.json"
FIELDS = (
    "run_id",
    "path",
    "stage",
    "candidate_name",
    "candidate_value",
    "seed",
    "config_path",
    "output_directory",
    "tuning_manifest",
    "tuning_lock",
)


def _token(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.0e}"
    return str(value).replace(".", "p")


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="ascii") as stream:
        return list(csv.DictReader(stream))


def _write_rows(path: Path, rows: Iterable[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _apply_value(config: dict[str, object], name: str, value: object) -> None:
    section = "model" if name == "dropout" else "training"
    mapping = config.get(section)
    if not isinstance(mapping, dict):
        raise ValueError(f"Base configuration has no {section} mapping")
    mapping[name] = value


def _load_selection(path: Path | None) -> dict[str, object]:
    if path is None:
        raise ValueError("This stage requires a previous selection")
    document = json.loads(Path(path).read_text(encoding="ascii"))
    if not isinstance(document, dict):
        raise ValueError("Previous selection must be a JSON object")
    return document


def build_experiment_matrix(
    *,
    base_config: Path,
    pilot_gate: Path,
    output: Path,
    config_directory: Path,
    stage: str,
    previous_selection: Path | None = None,
) -> list[dict[str, str]]:
    base_config = Path(base_config)
    output = Path(output)
    config_directory = Path(config_directory)
    gate = json.loads(Path(pilot_gate).read_text(encoding="ascii"))
    selected_path = gate.get("selected_path")
    if selected_path not in {"full", "reduced"}:
        raise ValueError("Pilot gate must select full or reduced")
    base = yaml.safe_load(base_config.read_text(encoding="ascii"))
    if not isinstance(base, dict):
        raise ValueError("Base configuration must be a mapping")

    existing = _read_rows(output)
    if stage == "learning_rate":
        if existing:
            raise ValueError("Experiment matrix already exists")
        candidate_name = "fine_tune_learning_rate"
        candidates: tuple[object, ...] = (1e-4, 5e-5, 1e-5)
        seeds = SEEDS if selected_path == "full" else (42,)
        selected_values: dict[str, object] = {}
    elif stage == "confirmation":
        if selected_path != "reduced":
            raise ValueError("Confirmation stage is only valid for the reduced path")
        if any(row.get("stage") == "confirmation" for row in existing):
            raise ValueError("Experiment matrix already contains confirmation jobs")
        if len(existing) != 3:
            raise ValueError("Reduced confirmation requires three completed matrix rows")
        selection = _load_selection(previous_selection)
        candidate_name = str(selection.get("selected_candidate_name", ""))
        if candidate_name != "fine_tune_learning_rate":
            raise ValueError("Reduced confirmation requires a learning-rate selection")
        selected_value = float(selection["selected_candidate_value"])
        candidates = (selected_value,)
        seeds = (123, 2026)
        selected_values = {candidate_name: selected_value}
    elif stage in {"batch_size", "dropout"}:
        if selected_path != "full":
            raise ValueError(f"Reduced path does not allow the {stage} stage")
        selection = _load_selection(previous_selection)
        selected_values = dict(selection.get("selected_configuration", {}))
        candidate_name = stage
        candidates = (2, 4, 8) if stage == "batch_size" else (0.3, 0.5, 0.7)
        seeds = SEEDS
    else:
        raise ValueError(f"Unsupported matrix stage: {stage}")

    config_directory.mkdir(parents=True, exist_ok=True)
    new_rows: list[dict[str, str]] = []
    for candidate in candidates:
        for seed in seeds:
            run_id = f"{selected_path}_{stage}_{candidate_name}_{_token(candidate)}_seed{seed}"
            if any(row.get("run_id") == run_id for row in existing + new_rows):
                raise ValueError(f"Duplicate immutable run ID: {run_id}")
            config = copy.deepcopy(base)
            for name, value in selected_values.items():
                _apply_value(config, str(name), value)
            _apply_value(config, candidate_name, candidate)
            config["experiment"] = {
                "path": selected_path,
                "stage": stage,
                "candidate_name": candidate_name,
                "candidate_value": candidate,
                "seed": seed,
                "run_id": run_id,
            }
            config_path = config_directory / f"{run_id}.yaml"
            if config_path.exists():
                raise FileExistsError(f"Generated configuration already exists: {config_path}")
            config_path.write_text(
                yaml.safe_dump(config, sort_keys=False),
                encoding="ascii",
            )
            new_rows.append(
                {
                    "run_id": run_id,
                    "path": selected_path,
                    "stage": stage,
                    "candidate_name": candidate_name,
                    "candidate_value": str(candidate),
                    "seed": str(seed),
                    "config_path": str(config_path).replace("\\", "/"),
                    "output_directory": f"runs/tuning/{run_id}",
                    "tuning_manifest": TUNING_MANIFEST,
                    "tuning_lock": TUNING_LOCK,
                }
            )
    rows = existing + new_rows
    _write_rows(output, rows)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--pilot-gate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config-directory", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("learning_rate", "confirmation", "batch_size", "dropout"),
        required=True,
    )
    parser.add_argument("--previous-selection", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    built = build_experiment_matrix(**vars(arguments))
    print(json.dumps({"matrix_rows": len(built), "stage": arguments.stage}, sort_keys=True))
