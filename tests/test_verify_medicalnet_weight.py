from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.verify_medicalnet_weight import verify_medicalnet_weight


def _fixture(tmp_path: Path) -> tuple[Path, Path, bytes]:
    payload = b"verified-medicalnet-weight"
    weight = tmp_path / "resnet_18_23dataset.pth"
    weight.write_bytes(payload)
    metadata = tmp_path / "medicalnet_dependency.json"
    metadata.write_text(
        json.dumps(
            {
                "weight_file": weight.name,
                "weight_sha256": hashlib.sha256(payload).hexdigest(),
                "weight_size_bytes": len(payload),
            },
            sort_keys=True,
        )
        + "\n",
        encoding="ascii",
    )
    return weight, metadata, payload


def test_verifier_accepts_exact_filename_size_and_sha256(tmp_path: Path) -> None:
    weight, metadata, payload = _fixture(tmp_path)

    report = verify_medicalnet_weight(weight, metadata)

    assert report == {
        "weight_file": "resnet_18_23dataset.pth",
        "weight_sha256": hashlib.sha256(payload).hexdigest(),
        "weight_size_bytes": len(payload),
    }


def test_verifier_rejects_wrong_filename(tmp_path: Path) -> None:
    weight, metadata, _ = _fixture(tmp_path)
    renamed = weight.with_name("wrong.pth")
    weight.rename(renamed)

    with pytest.raises(ValueError, match="filename mismatch"):
        verify_medicalnet_weight(renamed, metadata)


@pytest.mark.parametrize("field", ["weight_size_bytes", "weight_sha256"])
def test_verifier_rejects_size_or_checksum_mismatch(
    tmp_path: Path,
    field: str,
) -> None:
    weight, metadata, _ = _fixture(tmp_path)
    document = json.loads(metadata.read_text(encoding="ascii"))
    document[field] = 0 if field == "weight_size_bytes" else "0" * 64
    metadata.write_text(json.dumps(document) + "\n", encoding="ascii")

    with pytest.raises(ValueError, match="mismatch"):
        verify_medicalnet_weight(weight, metadata)


def test_project_metadata_locks_official_weight_identity() -> None:
    document = json.loads(
        (ROOT / "metadata" / "medicalnet_dependency.json").read_text(
            encoding="ascii"
        )
    )

    assert document["weight_file"] == "resnet_18_23dataset.pth"
    assert document["weight_size_bytes"] == 131992196
    assert document["weight_sha256"] == (
        "61224f9317fcce873366deb3703183e92cc47325b726b69691b33536244e10f4"
    )
