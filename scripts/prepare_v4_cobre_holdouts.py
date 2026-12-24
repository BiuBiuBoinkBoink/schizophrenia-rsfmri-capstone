"""Stage retired COBRE validation/test scans for the separate V4 study."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from scripts.stage_v3_bids import build_pilot_config, stage_pilot
else:
    from stage_v3_bids import build_pilot_config, stage_pilot


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_holdouts(inventory: dict) -> list[dict]:
    """Return image metadata only; discard diagnoses before staging."""
    selected = []
    seen = set()
    for row in inventory["subjects"]:
        if row["cohort"] != "cobre" or row["eligibility"] != "eligible":
            continue
        split = row.get("source_split")
        if split not in ("train", "validation", "test"):
            raise ValueError("Missing original COBRE split")
        if split == "train":
            continue
        if row["role"] != "development":
            raise ValueError("Retired COBRE holdout must have V4 development role")
        stage_id = f"cobre_{row['subject_id']}"
        if stage_id in seen:
            raise ValueError("Duplicate COBRE holdout")
        seen.add(stage_id)
        bold = row["source_paths"]["bold"]
        source_hash = row["source_sha256"]["bold"]
        if len(bold) != 1 or not isinstance(source_hash, str) or len(source_hash) != 64:
            raise ValueError("Holdout requires one hashed resting-state scan")
        if row["frames"] < 150 or not math.isclose(row["tr_seconds"], 2.0, abs_tol=0.0001):
            raise ValueError("Holdout requires at least 150 frames at TR 2")
        selected.append({
            "cohort": "cobre", "role": "development",
            "subject_id": row["subject_id"], "stage_id": stage_id,
            "source_split": split, "source_bold": bold[0],
            "source_sha256": source_hash, "source_frames": row["frames"],
            "tr_seconds": row["tr_seconds"],
        })
    return sorted(selected, key=lambda row: row["subject_id"])


def prepare(inventory_path: Path, base_config: Path, output_root: Path) -> dict:
    if output_root.exists():
        raise FileExistsError(output_root)
    if output_root.resolve().drive.upper() == "E:":
        raise ValueError("Derived output must not be written on E:")
    inventory = json.loads(inventory_path.read_text(encoding="ascii"))
    selected = select_holdouts(inventory)
    if len(selected) != 30:
        raise ValueError(f"Expected 30 retired COBRE holdouts, got {len(selected)}")
    groups = [selected[start:start + 9] for start in range(0, len(selected), 9)]
    output_root.mkdir(parents=True)
    batches, records = [], []
    for index, group in enumerate(groups, 1):
        batch_id = f"holdout_{index:04d}"
        root = output_root / batch_id
        manifest = root / "development_batch_manifest.json"
        config = root / "dpabi_config.mat"
        staged = stage_pilot(group, root, manifest,
                             staged_frames=150, discard_frames=10)
        build_pilot_config(base_config, config,
                           [row["stage_id"] for row in group],
                           auto_mask=False, staged_frames=150,
                           discard_frames=10)
        batches.append({
            "batch_id": batch_id, "subject_count": len(group),
            "stage_ids": [row["stage_id"] for row in group],
            "manifest_sha256": sha256(manifest),
            "config_sha256": sha256(config),
        })
        records.extend({**row, "batch_id": batch_id}
                       for row in staged["subjects"])
    result = {
        "protocol": "v4_cobre_retired_holdouts_v3b_150_10_140_tr2",
        "inventory_sha256": sha256(inventory_path),
        "base_config_sha256": sha256(base_config),
        "subject_count": len(selected), "batch_size": 9,
        "batches": batches, "subjects": records,
    }
    (output_root / "development_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path,
                        default=Path("metadata/v4_cohort_inventory.json"))
    parser.add_argument("--base-config", type=Path,
                        default=Path("configs/dpabi/dparsf_base.mat"))
    parser.add_argument("--output-root", type=Path,
                        default=Path("artifacts/v4_cobre_holdout_batches"))
    args = parser.parse_args()
    result = prepare(args.inventory, args.base_config, args.output_root)
    print(json.dumps({"subject_count": result["subject_count"],
                      "batches": len(result["batches"])}))


if __name__ == "__main__":
    main()
