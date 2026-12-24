"""Create matched version-two augmentation configurations."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml


MODES = ("none", "fixed", "epoch")
SEEDS = (42, 123, 2026)


def build_configs(base_path: Path, output_directory: Path) -> list[Path]:
    base = yaml.safe_load(base_path.read_text(encoding="ascii"))
    if base["model"]["fine_tune_scope"] != "full":
        raise ValueError("Expected the final full-backbone configuration")
    output_directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for mode in MODES:
        for seed in SEEDS:
            document = copy.deepcopy(base)
            run_id = f"v2_aug_{mode}_seed{seed}"
            document["training"]["augmentation_mode"] = mode
            document["experiment"] = {
                "path": "v2",
                "stage": "augmentation_comparison",
                "candidate_name": "augmentation_mode",
                "candidate_value": mode,
                "seed": seed,
                "run_id": run_id,
            }
            path = output_directory / f"{run_id}.yaml"
            content = yaml.safe_dump(document, sort_keys=False, allow_unicode=False)
            if path.exists() and path.read_text(encoding="ascii") != content:
                raise FileExistsError(f"Configuration already differs: {path}")
            path.write_text(content, encoding="ascii")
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
