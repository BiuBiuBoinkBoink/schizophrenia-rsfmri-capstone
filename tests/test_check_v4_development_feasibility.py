import pytest

from scripts.check_v4_development_feasibility import merge_plans


def _subject(stage_id, source_hash):
    return {"stage_id": stage_id, "role": "development",
            "source_sha256": source_hash}


def test_merges_reused_and_new_batches_without_external_subjects():
    v3b = {"subjects": [_subject("cobre_A1", "a" * 64),
                        _subject("ds001461_sub-1", "b" * 64)],
           "batches": [{"batch_id": "batch_0001", "stage_ids": ["cobre_A1"]},
                       {"batch_id": "batch_0002", "stage_ids": ["ds001461_sub-1"]}]}
    extra = {"subjects": [_subject("cobre_A2", "c" * 64)],
             "batches": [{"batch_id": "holdout_0001", "stage_ids": ["cobre_A2"]}]}
    inventory = {"subjects": [
        {"cohort": "cobre", "subject_id": "A1", "role": "development",
         "eligibility": "eligible", "source_sha256": {"bold": "a" * 64}},
        {"cohort": "cobre", "subject_id": "A2", "role": "development",
         "eligibility": "eligible", "source_sha256": {"bold": "c" * 64}},
        {"cohort": "ds001461", "subject_id": "sub-1", "role": "development",
         "eligibility": "eligible", "source_sha256": {"bold": "b" * 64}},
        {"cohort": "ds000030", "subject_id": "sub-2", "role": "external_test",
         "eligibility": "eligible", "source_sha256": {"bold": "d" * 64}},
    ]}
    plan = merge_plans(v3b, extra, inventory, reused_batches=1)
    assert [row["batch_id"] for row in plan["batches"]] == [
        "v3b_batch_0001", "v4_holdout_0001", "v3b_batch_0002"]
    assert plan["subject_count"] == 3
    assert "ds000030_sub-2" not in {row["stage_id"] for row in plan["subjects"]}


def test_rejects_duplicate_development_id():
    v3b = {"subjects": [_subject("cobre_A1", "a" * 64)],
           "batches": [{"batch_id": "batch_0001", "stage_ids": ["cobre_A1"]}]}
    extra = {"subjects": [_subject("cobre_A1", "a" * 64)],
             "batches": [{"batch_id": "holdout_0001", "stage_ids": ["cobre_A1"]}]}
    inventory = {"subjects": [{"cohort": "cobre", "subject_id": "A1",
                                "role": "development", "eligibility": "eligible",
                                "source_sha256": {"bold": "a" * 64}}]}
    with pytest.raises(ValueError, match="duplicate"):
        merge_plans(v3b, extra, inventory, reused_batches=1)
