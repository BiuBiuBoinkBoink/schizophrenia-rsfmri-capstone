"""Materialise an auditable cohort from an existing dual-policy motion audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping


POLICIES = {
    "pilot_3mm": {
        "status_field": "pilot_3mm_status",
        "reason_field": "pilot_3mm_exclusion_reasons",
        "rule": "exclude if maximum translation > 3 mm or maximum rotation > 3 degrees",
    },
    "chapter3": {
        "status_field": "chapter3_status",
        "reason_field": "chapter3_exclusion_reasons",
        "rule": (
            "exclude if maximum translation > 2 mm, maximum rotation > 2 degrees, "
            "mean Power FD > 0.20 mm, or more than 20 percent of volumes have "
            "Power FD > 0.50 mm"
        ),
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_motion_cohort(
    audit_rows: Iterable[Mapping[str, str]],
    policy: str,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if policy not in POLICIES:
        raise ValueError(f"Unknown motion policy: {policy}")
    definition = POLICIES[policy]
    status_field = definition["status_field"]
    reason_field = definition["reason_field"]
    retained: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []

    for source_row in sorted(audit_rows, key=lambda row: row["subject_id"]):
        row = dict(source_row)
        if row.get("processing_status", "").strip().casefold() != "complete":
            decision = "exclude"
            reasons = "motion_screening_incomplete"
        else:
            status = row.get(status_field, "").strip().upper()
            if status not in {"PASS", "FAIL"}:
                raise ValueError(
                    f"{row.get('subject_id', '<unknown>')} has invalid {status_field}: "
                    f"{status or '<blank>'}"
                )
            decision = "retain" if status == "PASS" else "exclude"
            reasons = row.get(reason_field, "").strip()

        row["selected_motion_policy"] = policy
        row["cohort_decision"] = decision
        row["selected_exclusion_reasons"] = reasons
        (retained if decision == "retain" else excluded).append(row)

    return retained, excluded


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def lock_motion_policy(
    audit_path: Path,
    retained_path: Path,
    excluded_path: Path,
    checkpoint_path: Path,
    policy: str,
    policy_status: str,
    checkpoint_id: str,
    decision_date: str,
) -> None:
    if policy not in POLICIES:
        raise ValueError(f"Unknown motion policy: {policy}")
    with audit_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        source_fieldnames = list(reader.fieldnames or ())
        definition = POLICIES[policy]
        required = {
            "subject_id",
            "diagnosis",
            "processing_status",
            definition["status_field"],
            definition["reason_field"],
        }
        missing = sorted(required - set(source_fieldnames))
        if missing:
            raise ValueError("Motion audit is missing columns: " + ", ".join(missing))
        retained, excluded = select_motion_cohort(reader, policy)

    output_fieldnames = source_fieldnames + [
        "selected_motion_policy",
        "cohort_decision",
        "selected_exclusion_reasons",
    ]
    write_rows(retained_path, retained, output_fieldnames)
    write_rows(excluded_path, excluded, output_fieldnames)

    retained_counts = Counter(row["diagnosis"] for row in retained)
    excluded_counts = Counter(row["diagnosis"] for row in excluded)
    checkpoint = {
        "checkpoint_id": checkpoint_id,
        "decision_date": decision_date,
        "policy": policy,
        "policy_rule": POLICIES[policy]["rule"],
        "policy_status": policy_status,
        "source_audit": audit_path.as_posix(),
        "source_audit_sha256": sha256_file(audit_path),
        "retained_manifest": retained_path.as_posix(),
        "retained_manifest_sha256": sha256_file(retained_path),
        "retained_subjects": len(retained),
        "retained_by_diagnosis": dict(sorted(retained_counts.items())),
        "excluded_manifest": excluded_path.as_posix(),
        "excluded_manifest_sha256": sha256_file(excluded_path),
        "excluded_subjects": len(excluded),
        "excluded_by_diagnosis": dict(sorted(excluded_counts.items())),
        "rollback_instruction": (
            "Restore preprocessing.motion_policy to unresolved_repository_conflict "
            "and stop using the generated provisional manifests."
        ),
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(
        json.dumps(checkpoint, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_path", type=Path)
    parser.add_argument("retained_path", type=Path)
    parser.add_argument("excluded_path", type=Path)
    parser.add_argument("checkpoint_path", type=Path)
    parser.add_argument("--policy", choices=sorted(POLICIES), required=True)
    parser.add_argument("--policy-status", required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--decision-date", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    lock_motion_policy(
        audit_path=arguments.audit_path,
        retained_path=arguments.retained_path,
        excluded_path=arguments.excluded_path,
        checkpoint_path=arguments.checkpoint_path,
        policy=arguments.policy,
        policy_status=arguments.policy_status,
        checkpoint_id=arguments.checkpoint_id,
        decision_date=arguments.decision_date,
    )
