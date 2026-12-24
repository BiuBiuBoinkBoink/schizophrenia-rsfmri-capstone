"""Validate a real-data pilot and write the measured deadline gate."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path


GPU_RATE_RM_PER_HOUR = 5.04
RESERVE_FRACTION = 0.25
OPERATIONAL_CEILING_RM = 1500.0
PILOT_EPOCHS = 4
PRODUCTION_EPOCHS = 80
FULL_MATRIX_JOBS = 27
FINAL_EVALUATION_XAI_EQUIVALENT_JOBS = 2


def _elapsed_seconds(value: str) -> int:
    day_parts = value.strip().split("-", maxsplit=1)
    days = 0
    clock = day_parts[0]
    if len(day_parts) == 2:
        days = int(day_parts[0])
        clock = day_parts[1]
    parts = [int(part) for part in clock.split(":")]
    if len(parts) == 3:
        hours, minutes, seconds = parts
    elif len(parts) == 2:
        hours = 0
        minutes, seconds = parts
    else:
        raise ValueError(f"Unsupported Slurm elapsed value: {value}")
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def _read_parent_job(path: Path) -> dict[str, str]:
    with Path(path).open(newline="", encoding="ascii") as stream:
        rows = list(csv.DictReader(stream, delimiter="|"))
    parent_rows = [
        {str(key): str(value).strip() for key, value in row.items() if key is not None}
        for row in rows
        if row.get("JobID") and "." not in str(row["JobID"])
    ]
    if len(parent_rows) != 1:
        raise ValueError(f"Expected one parent Slurm job row, found {len(parent_rows)}")
    row = parent_rows[0]
    if row.get("State") != "COMPLETED" or row.get("ExitCode") != "0:0":
        raise ValueError(
            f"Pilot job did not complete cleanly: {row.get('State')} {row.get('ExitCode')}"
        )
    return row


def _read_metrics(path: Path) -> tuple[list[str], bool]:
    with Path(path).open(newline="", encoding="ascii") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Pilot epoch metrics are empty")
    stages = [stage for stage in ("head", "fine_tune") if any(row["stage"] == stage for row in rows)]
    if stages != ["head", "fine_tune"]:
        raise ValueError("Pilot must contain both head and fine_tune stages")
    losses = [
        float(row[column])
        for row in rows
        for column in ("train_loss", "validation_loss")
    ]
    finite = all(math.isfinite(value) for value in losses)
    if not finite:
        raise ValueError("Pilot contains a non-finite loss")
    return stages, finite


def build_gate(
    *,
    sacct_path: Path,
    run_metadata_path: Path,
    epoch_metrics_path: Path,
    generated_at: datetime,
    deadline: datetime,
    gpu_rate_rm_per_hour: float = GPU_RATE_RM_PER_HOUR,
    current_spend_rm: float = 0.0,
    operational_ceiling_rm: float = OPERATIONAL_CEILING_RM,
) -> dict[str, object]:
    job = _read_parent_job(sacct_path)
    elapsed_seconds = _elapsed_seconds(job["Elapsed"])
    gpu_hours = elapsed_seconds / 3600.0
    metadata = json.loads(Path(run_metadata_path).read_text(encoding="ascii"))
    environment = metadata.get("environment", {})
    cuda_available = environment.get("cuda_available") is True
    if not cuda_available:
        raise ValueError("Pilot metadata indicates CUDA was unavailable")
    peak_vram_bytes = int(metadata.get("peak_vram_bytes", 0))
    if peak_vram_bytes <= 0:
        raise ValueError("Pilot metadata contains no GPU memory evidence")
    checkpoint = Path(str(metadata.get("best_checkpoint", "")))
    if not checkpoint.is_file():
        raise ValueError(f"Pilot best checkpoint is missing: {checkpoint}")
    stages, finite_losses = _read_metrics(epoch_metrics_path)

    production_job_hours = gpu_hours * (PRODUCTION_EPOCHS / PILOT_EPOCHS)
    full_equivalent_jobs = FULL_MATRIX_JOBS + FINAL_EVALUATION_XAI_EQUIVALENT_JOBS
    projected_full_gpu_hours = production_job_hours * full_equivalent_jobs
    projected_full_cost_rm = projected_full_gpu_hours * gpu_rate_rm_per_hour
    available_hours = max(0.0, (deadline - generated_at).total_seconds() / 3600.0)
    usable_hours = available_hours * (1.0 - RESERVE_FRACTION)
    remaining_operational_budget_rm = max(0.0, operational_ceiling_rm - current_spend_rm)
    usable_cost_rm = remaining_operational_budget_rm * (1.0 - RESERVE_FRACTION)
    time_fits = projected_full_gpu_hours <= usable_hours
    cost_fits = projected_full_cost_rm <= usable_cost_rm
    selected_path = "full" if time_fits and cost_fits else "reduced"
    if selected_path == "full":
        reasons = ["Full projection fits the time and cost budgets with 25 percent reserve."]
    else:
        reasons = []
        if not time_fits:
            reasons.append("Full projection exceeds the usable time budget.")
        if not cost_fits:
            reasons.append("Full projection exceeds the usable cost budget.")

    return {
        "job_id": job["JobID"],
        "job_state": job["State"],
        "exit_code": job["ExitCode"],
        "elapsed_seconds": elapsed_seconds,
        "gpu_hours": gpu_hours,
        "measured_cost_rm": gpu_hours * gpu_rate_rm_per_hour,
        "peak_vram_bytes": peak_vram_bytes,
        "completed_stages": stages,
        "finite_losses": finite_losses,
        "cuda_available": cuda_available,
        "generated_at": generated_at.isoformat(),
        "deadline": deadline.isoformat(),
        "selected_path": selected_path,
        "selection_reasons": reasons,
        "projection": {
            "gpu_rate_rm_per_hour": gpu_rate_rm_per_hour,
            "reserve_fraction": RESERVE_FRACTION,
            "pilot_epochs": PILOT_EPOCHS,
            "production_epochs_per_job": PRODUCTION_EPOCHS,
            "full_matrix_jobs": FULL_MATRIX_JOBS,
            "final_evaluation_xai_equivalent_jobs": FINAL_EVALUATION_XAI_EQUIVALENT_JOBS,
            "projected_production_job_gpu_hours": production_job_hours,
            "projected_full_gpu_hours": projected_full_gpu_hours,
            "projected_full_cost_rm": projected_full_cost_rm,
            "available_hours_before_deadline": available_hours,
            "usable_hours_after_reserve": usable_hours,
            "operational_ceiling_rm": operational_ceiling_rm,
            "current_spend_rm": current_spend_rm,
            "usable_cost_rm_after_reserve": usable_cost_rm,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sacct", type=Path, required=True)
    parser.add_argument("--run-metadata", type=Path, required=True)
    parser.add_argument("--epoch-metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generated-at", required=True)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--gpu-rate-rm-per-hour", type=float, default=GPU_RATE_RM_PER_HOUR)
    parser.add_argument("--current-spend-rm", type=float, default=0.0)
    parser.add_argument("--operational-ceiling-rm", type=float, default=OPERATIONAL_CEILING_RM)
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    gate = build_gate(
        sacct_path=arguments.sacct,
        run_metadata_path=arguments.run_metadata,
        epoch_metrics_path=arguments.epoch_metrics,
        generated_at=datetime.fromisoformat(arguments.generated_at),
        deadline=datetime.fromisoformat(arguments.deadline),
        gpu_rate_rm_per_hour=arguments.gpu_rate_rm_per_hour,
        current_spend_rm=arguments.current_spend_rm,
        operational_ceiling_rm=arguments.operational_ceiling_rm,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )
    print(json.dumps(gate, sort_keys=True))


if __name__ == "__main__":
    main()
