import json
from pathlib import Path

import pytest

from scripts.run_v4_cobre_holdout_batch import validate_plan


def test_requires_exact_v4_holdout_protocol(tmp_path):
    plan = tmp_path / "development_manifest.json"
    plan.write_text(json.dumps({"protocol": "v4_cobre_retired_holdouts_v3b_150_10_140_tr2",
                                "subject_count": 30,
                                "batches": [{"batch_id": f"holdout_{i:04d}"} for i in range(1, 5)]}),
                    encoding="ascii")
    assert validate_plan(plan)["subject_count"] == 30
    plan.write_text(json.dumps({"protocol": "v3b_epi_150_stage_10_discard_140_analysis_tr2",
                                "subject_count": 30, "batches": []}), encoding="ascii")
    with pytest.raises(ValueError, match="V4 holdout"):
        validate_plan(plan)
