"""Verify the locked MedicalNet pretrained weight artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_medicalnet_weight(weight: Path, metadata: Path) -> dict[str, object]:
    weight = Path(weight)
    document = json.loads(Path(metadata).read_text(encoding="ascii"))
    expected_name = document.get("weight_file")
    expected_size = document.get("weight_size_bytes")
    expected_sha256 = document.get("weight_sha256")
    if not isinstance(expected_name, str) or not expected_name:
        raise ValueError("Dependency metadata contains no weight filename")
    if weight.name != expected_name:
        raise ValueError(
            f"MedicalNet filename mismatch: expected {expected_name}, got {weight.name}"
        )
    if not isinstance(expected_size, int) or expected_size < 0:
        raise ValueError("Dependency metadata contains no valid weight size")
    actual_size = weight.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"MedicalNet size mismatch: expected {expected_size}, got {actual_size}"
        )
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError("Dependency metadata contains no valid weight SHA-256")
    actual_sha256 = _sha256(weight)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "MedicalNet SHA-256 mismatch: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )
    return {
        "weight_file": weight.name,
        "weight_sha256": actual_sha256,
        "weight_size_bytes": actual_size,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(
        json.dumps(
            verify_medicalnet_weight(arguments.weight, arguments.metadata),
            sort_keys=True,
        )
    )
