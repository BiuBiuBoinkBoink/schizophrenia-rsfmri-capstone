"""Run one V4 COBRE holdout batch with the checked V3b DPABI settings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from scripts import run_v3b_dpabi_batch as v3b
else:
    import run_v3b_dpabi_batch as v3b


ROOT = Path(__file__).resolve().parents[1]
BATCHES = ROOT / "artifacts" / "v4_cobre_holdout_batches"


def validate_plan(path: Path) -> dict:
    plan = json.loads(path.read_text(encoding="ascii"))
    if (plan.get("protocol") != "v4_cobre_retired_holdouts_v3b_150_10_140_tr2"
            or plan.get("subject_count") != 30
            or [row.get("batch_id") for row in plan.get("batches", [])]
            != [f"holdout_{index:04d}" for index in range(1, 5)]):
        raise ValueError("V4 holdout batch plan differs from the locked protocol")
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_index", type=int)
    args = parser.parse_args()
    pilot = json.loads((v3b.PILOT / "technical_completion.json").read_text(encoding="ascii"))
    if (pilot["status"] != "technical_complete" or
            pilot["config_sha256"] != v3b.runner.sha256(v3b.PILOT / "dpabi_config.mat")):
        raise ValueError("Checked 150/10 pilot changed")
    plan = validate_plan(BATCHES / "development_manifest.json")
    inventory_path = ROOT / "metadata" / "v4_cohort_inventory.json"
    if plan["inventory_sha256"] != v3b.runner.sha256(inventory_path):
        raise ValueError("V4 inventory changed after staging")
    inventory = json.loads(inventory_path.read_text(encoding="ascii"))
    if any("diagnosis" in row for row in inventory["subjects"]
           if row["cohort"] == "ds000030"):
        raise ValueError("External diagnoses must remain sealed")
    v3b.runner.BATCHES = BATCHES
    v3b.runner.assert_config_filename = v3b.assert_v3b_config_filename
    v3b.runner.assert_loaded_config = v3b.assert_v3b_loaded_config
    v3b.runner.run_batch(args.batch_index, container_prefix="dpabi-v4-cobre",
                         port_base=6000)


if __name__ == "__main__":
    main()
