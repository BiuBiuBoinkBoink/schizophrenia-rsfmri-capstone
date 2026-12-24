import json
from pathlib import Path

import pytest

from scripts.prepare_v4_cobre_holdouts import select_holdouts


def _row(subject_id, split, *, cohort="cobre", role="development"):
    return {
        "cohort": cohort, "role": role, "subject_id": subject_id,
        "source_split": split, "eligibility": "eligible",
        "source_paths": {"bold": [f"/raw/{subject_id}.nii.gz"]},
        "source_sha256": {"bold": "a" * 64},
        "frames": 150, "tr_seconds": 2.0,
        "diagnosis": "schizophrenia",
    }


def test_selects_only_retired_cobre_holdouts_without_labels():
    inventory = {"subjects": [
        _row("A001", "train"), _row("A002", "validation"),
        _row("A003", "test"), _row("sub-101", "train", cohort="ds001461"),
        _row("sub-301", "test", cohort="ds000030", role="external_test"),
    ]}
    rows = select_holdouts(inventory)
    assert [row["stage_id"] for row in rows] == ["cobre_A002", "cobre_A003"]
    assert all("diagnosis" not in row for row in rows)
    assert {row["source_split"] for row in rows} == {"validation", "test"}


def test_rejects_short_or_duplicate_holdouts():
    row = _row("A002", "validation")
    with pytest.raises(ValueError, match="Duplicate"):
        select_holdouts({"subjects": [row, row]})
    short = _row("A003", "test")
    short["frames"] = 149
    with pytest.raises(ValueError, match="150"):
        select_holdouts({"subjects": [short]})
