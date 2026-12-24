from __future__ import annotations

import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from collect_environment import collect_environment, write_environment


def test_collect_environment_reports_reproducibility_fields() -> None:
    environment = collect_environment()

    assert environment["python_version"]
    assert environment["torch_version"]
    assert isinstance(environment["cuda_available"], bool)
    assert "cuda_version" in environment
    assert "cudnn_version" in environment
    assert "gpu_names" in environment
    assert environment["platform"]


def test_write_environment_creates_ascii_json(tmp_path: Path) -> None:
    output = tmp_path / "environment.json"

    write_environment(output)

    payload = json.loads(output.read_text(encoding="ascii"))
    assert payload["python_version"]
    assert output.read_bytes().endswith(b"\n")
