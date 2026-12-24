"""Select one deterministic resting-state and T1 series per eligible subject."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Iterable, Mapping


SUBJECT_PATTERN = re.compile(r"A\d{8}")
SESSION_PATTERN = re.compile(r"Session_(\d+)", re.IGNORECASE)

FIELDNAMES = [
    "subject_id",
    "diagnosis",
    "rest_archive",
    "rest_session",
    "rest_series",
    "t1_archive",
    "t1_session",
    "t1_series",
    "same_session",
    "session_gap",
    "selection_rule",
]


@dataclass(frozen=True)
class SeriesRef:
    archive: str
    session: str
    series: str
    session_number: int


@dataclass(frozen=True)
class SeriesPair:
    rest: SeriesRef
    t1: SeriesRef
    same_session: bool
    session_gap: int


def parse_series_list(value: str, field_name: str) -> tuple[SeriesRef, ...]:
    entries: list[SeriesRef] = []
    for raw_entry in value.split(";"):
        entry = raw_entry.strip()
        if not entry:
            continue
        parts = entry.split(":", maxsplit=2)
        if len(parts) != 3:
            raise ValueError(f"Malformed {field_name} entry: {entry!r}")
        archive, session, series = parts
        session_match = SESSION_PATTERN.fullmatch(session)
        if session_match is None:
            raise ValueError(f"Malformed {field_name} session: {session!r}")
        if not archive or not series:
            raise ValueError(f"Malformed {field_name} entry: {entry!r}")
        entries.append(
            SeriesRef(
                archive=archive,
                session=session,
                series=series,
                session_number=int(session_match.group(1)),
            )
        )
    if not entries:
        raise ValueError(f"Eligible subject has no {field_name} entries")
    return tuple(entries)


def select_series_pair(rest_series: str, t1_series: str) -> SeriesPair:
    rest_refs = parse_series_list(rest_series, "rest_series")
    t1_refs = parse_series_list(t1_series, "t1_series")
    candidates = [(rest, t1) for rest in rest_refs for t1 in t1_refs]
    rest, t1 = min(
        candidates,
        key=lambda pair: (
            0 if pair[0].session_number == pair[1].session_number else 1,
            abs(pair[0].session_number - pair[1].session_number),
            pair[0].session_number,
            pair[1].session_number,
            pair[0].archive.casefold(),
            pair[0].series.casefold(),
            pair[1].archive.casefold(),
            pair[1].series.casefold(),
        ),
    )
    gap = abs(rest.session_number - t1.session_number)
    return SeriesPair(
        rest=rest,
        t1=t1,
        same_session=gap == 0,
        session_gap=gap,
    )


def _selected_for_scope(row: Mapping[str, str], scope: str) -> bool:
    if scope == "eligible":
        return row.get("eligibility", "").strip().casefold() == "eligible"
    if scope == "outside_target_binary_complete":
        return (
            row.get("in_target_cohort", "").strip().casefold() == "no"
            and row.get("download_status", "").strip().casefold() == "downloaded"
            and row.get("has_resting_state", "").strip().casefold() == "yes"
            and row.get("has_t1", "").strip().casefold() == "yes"
            and row.get("diagnosis", "").strip()
            in {"healthy_control", "schizophrenia"}
        )
    raise ValueError(f"Unsupported queue scope: {scope}")


def build_queue(
    rows: Iterable[Mapping[str, str]],
    scope: str = "eligible",
) -> list[dict[str, str | int]]:
    queue: list[dict[str, str | int]] = []
    seen_subjects: set[str] = set()
    for row in rows:
        if not _selected_for_scope(row, scope):
            continue
        subject_id = row.get("subject_id", "").strip().upper()
        if SUBJECT_PATTERN.fullmatch(subject_id) is None:
            raise ValueError(f"Invalid eligible subject ID {subject_id!r}")
        if subject_id in seen_subjects:
            raise ValueError(f"Duplicate eligible subject ID {subject_id}")
        seen_subjects.add(subject_id)
        diagnosis = row.get("diagnosis", "").strip()
        if not diagnosis:
            raise ValueError(f"Eligible subject {subject_id} has no diagnosis")
        selection = select_series_pair(
            row.get("rest_series", ""),
            row.get("t1_series", ""),
        )
        queue.append(
            {
                "subject_id": subject_id,
                "diagnosis": diagnosis,
                "rest_archive": selection.rest.archive,
                "rest_session": selection.rest.session,
                "rest_series": selection.rest.series,
                "t1_archive": selection.t1.archive,
                "t1_session": selection.t1.session,
                "t1_series": selection.t1.series,
                "same_session": "yes" if selection.same_session else "no",
                "session_gap": selection.session_gap,
                "selection_rule": (
                    "same_session_earliest"
                    if selection.same_session
                    else "nearest_session_earliest_tie"
                ),
            }
        )
    if not queue:
        raise ValueError("Manifest contains no eligible subjects")
    return sorted(queue, key=lambda row: str(row["subject_id"]))


def summarise_queue(rows: Iterable[Mapping[str, str | int]]) -> dict[str, object]:
    row_list = list(rows)
    by_diagnosis: dict[str, int] = {}
    for row in row_list:
        diagnosis = str(row["diagnosis"])
        by_diagnosis[diagnosis] = by_diagnosis.get(diagnosis, 0) + 1
    same_session_pairs = sum(1 for row in row_list if row["same_session"] == "yes")
    return {
        "by_diagnosis": dict(sorted(by_diagnosis.items())),
        "cross_session_pairs": len(row_list) - same_session_pairs,
        "same_session_pairs": same_session_pairs,
        "selected_subjects": len(row_list),
    }


def main(
    manifest_csv: Path,
    output_csv: Path,
    summary_json: Path,
    scope: str = "eligible",
) -> None:
    with manifest_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"subject_id", "diagnosis", "eligibility", "rest_series", "t1_series"}
        if scope == "outside_target_binary_complete":
            required.update(
                {
                    "in_target_cohort",
                    "download_status",
                    "has_resting_state",
                    "has_t1",
                }
            )
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError("Manifest is missing columns: " + ", ".join(missing))
        queue = build_queue(reader, scope=scope)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(queue)

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summarise_queue(queue), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("summary_json", type=Path)
    parser.add_argument(
        "--scope",
        choices=("eligible", "outside_target_binary_complete"),
        default="eligible",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    main(
        arguments.manifest_csv,
        arguments.output_csv,
        arguments.summary_json,
        arguments.scope,
    )
