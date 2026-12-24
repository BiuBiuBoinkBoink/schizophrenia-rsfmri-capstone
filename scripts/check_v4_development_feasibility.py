"""Apply the fixed sample gate to reused V3b and new V4 development QC."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from scripts.check_v3_development_feasibility import check_feasibility
else:
    from check_v3_development_feasibility import check_feasibility


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def merge_plans(v3b: dict, holdout: dict, inventory: dict,
                *, reused_batches: int = 4) -> dict:
    source_rows = v3b["subjects"] + holdout["subjects"]
    ids = [row["stage_id"] for row in source_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate development stage ID across plans")
    expected = {}
    for row in inventory["subjects"]:
        if row["role"] != "development" or row["eligibility"] != "eligible":
            continue
        stage_id = f"{row['cohort']}_{row['subject_id']}"
        expected[stage_id] = row["source_sha256"]["bold"]
    if set(ids) != set(expected):
        raise ValueError("Combined development IDs differ from V4 inventory")
    for row in source_rows:
        if (row["role"] != "development" or "diagnosis" in row or
                row["source_sha256"] != expected[row["stage_id"]]):
            raise ValueError("Development source hash or label boundary differs")
    if reused_batches < 1 or reused_batches > len(v3b["batches"]):
        raise ValueError("Invalid number of reused V3b batches")
    batches = []
    def add(source: dict, origin: str, qc_root: str) -> None:
        batches.append({
            "batch_id": f"{origin}_{source['batch_id']}",
            "stage_ids": source["stage_ids"],
            "source_config_sha256": source.get("config_sha256"),
            "source_manifest_sha256": source.get("manifest_sha256"),
            "qc_path": f"artifacts/{qc_root}/{source['batch_id']}.qc.json",
        })
    for batch in v3b["batches"][:reused_batches]:
        add(batch, "v3b", "v3b_features")
    for batch in holdout["batches"]:
        add(batch, "v4", "v4_features")
    for batch in v3b["batches"][reused_batches:]:
        add(batch, "v3b", "v3b_features")
    return {"protocol": "v4_expanded_cobre_v3b_150_10_140_tr2",
            "subject_count": len(ids), "subjects": source_rows,
            "batches": batches}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path,
                        default=Path("metadata/v4_cohort_inventory.json"))
    parser.add_argument("--v3b-plan", type=Path,
                        default=Path("artifacts/v3b_development_batches/development_manifest.json"))
    parser.add_argument("--holdout-plan", type=Path,
                        default=Path("artifacts/v4_cobre_holdout_batches/development_manifest.json"))
    parser.add_argument("--plan", type=Path,
                        default=Path("artifacts/v4_development_plan.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/v4_features/feasibility_gate.json"))
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text(encoding="ascii"))
    v3b = json.loads(args.v3b_plan.read_text(encoding="ascii"))
    holdout = json.loads(args.holdout_plan.read_text(encoding="ascii"))
    if (v3b["protocol"] != "v3b_epi_150_stage_10_discard_140_analysis_tr2"
            or holdout["protocol"] != "v4_cobre_retired_holdouts_v3b_150_10_140_tr2"):
        raise ValueError("Source preprocessing protocol differs")
    plan = merge_plans(v3b, holdout, inventory)
    if plan["subject_count"] != 179:
        raise ValueError("Expected 179 V4 development subjects")
    plan.update({"inventory_sha256": sha256(args.inventory),
                 "v3b_plan_sha256": sha256(args.v3b_plan),
                 "holdout_plan_sha256": sha256(args.holdout_plan)})
    content = json.dumps(plan, indent=2, sort_keys=True) + "\n"
    if args.plan.exists():
        if args.plan.read_text(encoding="ascii") != content:
            raise ValueError("Existing V4 development plan changed")
    else:
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        args.plan.write_text(content, encoding="ascii")
    qc_paths = []
    for batch in plan["batches"]:
        path = Path(batch["qc_path"])
        if not path.is_file():
            break
        qc_paths.append(path)
    result = check_feasibility(args.inventory, args.plan, qc_paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                           encoding="ascii")
    print(json.dumps({"status": result["status"],
                      "processed": result["processed_subjects"],
                      "batches_checked": len(qc_paths),
                      "cobre": result["counts"]["cobre"],
                      "blocking_cells": result["blocking_cells"]}, sort_keys=True))


if __name__ == "__main__":
    main()
