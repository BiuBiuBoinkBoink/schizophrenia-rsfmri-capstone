"""Collect reproducibility details from the active training environment."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

import torch


def _package_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def collect_environment() -> dict[str, object]:
    cuda_available = torch.cuda.is_available()
    gpu_names = (
        [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
        if cuda_available
        else []
    )
    return {
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_names": gpu_names,
        "packages": {
            name: _package_version(distribution)
            for name, distribution in (
                ("nibabel", "nibabel"),
                ("numpy", "numpy"),
                ("pandas", "pandas"),
                ("pytest", "pytest"),
                ("pyyaml", "PyYAML"),
                ("scikit_learn", "scikit-learn"),
            )
        },
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
    }


def write_environment(output: Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(collect_environment(), indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    write_environment(arguments.output)
