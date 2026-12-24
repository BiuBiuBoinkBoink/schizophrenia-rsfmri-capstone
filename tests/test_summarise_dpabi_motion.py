from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.summarise_dpabi_motion import compute_motion_metrics, summarise


def test_compute_motion_metrics_reports_both_locked_policy_candidates() -> None:
    motion = np.zeros((140, 6), dtype=float)
    motion[10, 0] = 2.5
    motion[11, 3] = np.deg2rad(1.5)
    fd = np.full(140, 0.1, dtype=float)
    fd[:30] = 0.6

    metrics = compute_motion_metrics("A00000001", motion, fd)

    assert metrics["max_translation_mm"] == 2.5
    assert metrics["max_rotation_deg"] == pytest.approx(1.5)
    assert metrics["mean_fd_power_mm"] == pytest.approx(np.mean(fd))
    assert metrics["high_motion_volumes"] == 30
    assert metrics["high_motion_percent"] == pytest.approx(100.0 * 30 / 140)
    assert metrics["pilot_3mm_status"] == "PASS"
    assert metrics["chapter3_status"] == "FAIL"
    assert metrics["chapter3_exclusion_reasons"] == (
        "max_translation_above_2_mm;mean_fd_above_0.20_mm;"
        "high_motion_percent_above_20"
    )


def test_compute_motion_metrics_rejects_mismatched_or_nonfinite_inputs() -> None:
    motion = np.zeros((140, 6), dtype=float)
    fd = np.zeros(139, dtype=float)

    try:
        compute_motion_metrics("A00000001", motion, fd)
    except ValueError as error:
        assert "A00000001" in str(error)
        assert "rows" in str(error)
    else:
        raise AssertionError("Mismatched motion and FD lengths were accepted")

    fd = np.zeros(140, dtype=float)
    fd[5] = np.nan
    try:
        compute_motion_metrics("A00000001", motion, fd)
    except ValueError as error:
        assert "A00000001" in str(error)
        assert "finite" in str(error)
    else:
        raise AssertionError("Non-finite FD values were accepted")


def test_summarise_reports_policy_counts_by_diagnosis() -> None:
    audit = [
        {
            "diagnosis": "healthy_control",
            "processing_status": "complete",
            "pilot_3mm_status": "PASS",
            "chapter3_status": "PASS",
        },
        {
            "diagnosis": "healthy_control",
            "processing_status": "complete",
            "pilot_3mm_status": "PASS",
            "chapter3_status": "FAIL",
        },
        {
            "diagnosis": "schizophrenia",
            "processing_status": "complete",
            "pilot_3mm_status": "FAIL",
            "chapter3_status": "FAIL",
        },
    ]

    summary = summarise(audit)

    assert summary["pilot_3mm_by_diagnosis"] == {
        "healthy_control": {"pass": 2, "fail": 0},
        "schizophrenia": {"pass": 0, "fail": 1},
    }
    assert summary["chapter3_by_diagnosis"] == {
        "healthy_control": {"pass": 1, "fail": 1},
        "schizophrenia": {"pass": 0, "fail": 1},
    }
