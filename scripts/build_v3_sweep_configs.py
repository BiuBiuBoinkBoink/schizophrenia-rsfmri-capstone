"""Create the version-three one-factor sweep around the repaired configuration.

Each candidate changes one setting of the repaired full-backbone configuration
(learning rate 1e-4, batch size 4, dropout 0.5). The repaired runs themselves are
the centre point and are not regenerated. Augmentation stays "fixed", which is the
behaviour the repaired model was trained with.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml


SEEDS = (42, 123, 2026)
# (stage, [(section, key, value), ...], tag). The first block is one change around the
# repaired centre. The second block continues the Chapter 3 sequential order: learning
# rate 1e-5 won stage 1 on mean validation F1, so batch size and dropout are then
# varied at that rate.
CANDIDATES = (
    ("learning_rate", [("training", "fine_tune_learning_rate", 5e-05)], "lr5e-05"),
    ("learning_rate", [("training", "fine_tune_learning_rate", 1e-05)], "lr1e-05"),
    ("batch_size", [("training", "batch_size", 2)], "bs2"),
    ("batch_size", [("training", "batch_size", 8)], "bs8"),
    ("dropout", [("model", "dropout", 0.3)], "do0.3"),
    ("dropout", [("model", "dropout", 0.7)], "do0.7"),
    ("sequential_batch_size", [("training", "fine_tune_learning_rate", 1e-05), ("training", "batch_size", 2)], "lr1e-05_bs2"),
    ("sequential_batch_size", [("training", "fine_tune_learning_rate", 1e-05), ("training", "batch_size", 8)], "lr1e-05_bs8"),
    ("sequential_dropout", [("training", "fine_tune_learning_rate", 1e-05), ("model", "dropout", 0.3)], "lr1e-05_do0.3"),
    ("sequential_dropout", [("training", "fine_tune_learning_rate", 1e-05), ("model", "dropout", 0.7)], "lr1e-05_do0.7"),
)


def build_configs(base_path: Path, output_directory: Path) -> list[Path]:
    base = yaml.safe_load(base_path.read_text(encoding="ascii"))
    if base["model"]["fine_tune_scope"] != "full":
        raise ValueError("Expected the repaired full-backbone configuration")
    if base["training"]["fine_tune_learning_rate"] != 0.0001 or base["training"]["batch_size"] != 4 or base["model"]["dropout"] != 0.5:
        raise ValueError("Base is not the repaired centre point")
    output_directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for stage, changes, tag in CANDIDATES:
        section, key, value = changes[-1]
        for seed in SEEDS:
            document = copy.deepcopy(base)
            run_id = f"v3_{tag}_seed{seed}"
            for change_section, change_key, change_value in changes:
                document[change_section][change_key] = change_value
            document["training"]["augmentation_mode"] = "fixed"
            document["experiment"] = {
                "path": "v3",
                "stage": stage,
                "candidate_name": key,
                "candidate_value": value,
                "seed": seed,
                "run_id": run_id,
            }
            path = output_directory / f"{run_id}.yaml"
            content = yaml.safe_dump(document, sort_keys=False, allow_unicode=False)
            if path.exists() and path.read_text(encoding="ascii") != content:
                raise FileExistsError(f"Configuration already differs: {path}")
            path.write_text(content, encoding="ascii", newline="\n")
            paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    for path in build_configs(args.base, args.output_directory):
        print(path)


if __name__ == "__main__":
    main()
