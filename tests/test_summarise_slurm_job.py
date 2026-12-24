from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_completed_pilot_is_costed_and_deadline_gated(tmp_path: Path) -> None:
    sacct_path = tmp_path / "sacct.txt"
    sacct_path.write_text(
        "JobID|JobName|State|Elapsed|ExitCode|NodeList\n"
        "9001|cp2-pilot|COMPLETED|00:02:19|0:0|gpu-l4-1\n"
        "9001.batch|batch|COMPLETED|00:02:19|0:0|gpu-l4-1\n",
        encoding="ascii",
    )
    checkpoint = tmp_path / "fine_tune_best.pt"
    checkpoint.write_bytes(b"checkpoint")
    metadata_path = tmp_path / "run_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "best_checkpoint": str(checkpoint),
                "environment": {
                    "cuda_available": True,
                    "cuda_version": "11.8",
                    "torch_version": "2.7.1+cu118",
                },
                "peak_vram_bytes": 3_221_225_472,
                "runtime_seconds": 128.5,
                "seed": 42,
            }
        ),
        encoding="ascii",
    )
    metrics_path = tmp_path / "epoch_metrics.csv"
    metrics_path.write_text(
        "stage,epoch,train_loss,validation_loss\n"
        "head,1,0.71,0.69\n"
        "head,2,0.66,0.65\n"
        "fine_tune,1,0.61,0.63\n"
        "fine_tune,2,0.57,0.60\n",
        encoding="ascii",
    )
    output_path = tmp_path / "pilot_gate.json"

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/summarise_slurm_job.py",
            "--sacct",
            str(sacct_path),
            "--run-metadata",
            str(metadata_path),
            "--epoch-metrics",
            str(metrics_path),
            "--output",
            str(output_path),
            "--generated-at",
            "2026-11-20T10:00:00+08:00",
            "--deadline",
            "2026-11-21T10:00:00+08:00",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    gate = json.loads(output_path.read_text(encoding="ascii"))
    assert gate["job_id"] == "9001"
    assert gate["elapsed_seconds"] == 139
    assert gate["gpu_hours"] == pytest.approx(139 / 3600)
    assert gate["measured_cost_rm"] == pytest.approx((139 / 3600) * 5.04)
    assert gate["peak_vram_bytes"] == 3_221_225_472
    assert gate["completed_stages"] == ["head", "fine_tune"]
    assert gate["finite_losses"] is True
    assert gate["cuda_available"] is True
    assert gate["selected_path"] == "reduced"
    assert gate["projection"]["gpu_rate_rm_per_hour"] == pytest.approx(5.04)
    assert gate["projection"]["reserve_fraction"] == pytest.approx(0.25)
    assert gate["selection_reasons"]


def test_pilot_configuration_and_slurm_job_enforce_locked_preflight() -> None:
    config = yaml.safe_load((ROOT / "configs" / "pilot.yaml").read_text(encoding="ascii"))
    training = config["training"]
    assert training["batch_size"] == 4
    assert training["head_maximum_epochs"] == 2
    assert training["fine_tune_maximum_epochs"] == 2
    assert config["deadline_gate"] == {
        "soft_deadline": "2026-11-20T23:59:59+08:00",
        "gpu_rate_rm_per_hour": 5.04,
        "operational_ceiling_rm": 1500.0,
        "reserve_fraction": 0.25,
    }

    batch = (ROOT / "slurm" / "pilot.sbatch").read_text(encoding="ascii")
    assert "FULL_LABELLED_SPLIT_PRESENT" in batch
    assert "TUNING_ROW_COUNT_MISMATCH" in batch
    assert "TUNING_SPLIT_COUNT_MISMATCH" in batch
    assert "TUNING_TEST_ROWS_PRESENT" in batch
    assert "scripts/verify_medicalnet_weight.py" in batch
    assert "CUDA_UNAVAILABLE" in batch
    assert "torch.cuda.is_available()" in batch
    assert "metadata/split_seed42_tuning_hpc.csv" in batch
    assert "metadata/split_seed42_tuning.lock.json" in batch
    assert 'PYTHON_BIN="${HOME}/.conda/envs/capstone-cp2/bin/python"' in batch
    assert 'if [[ ! -x "${PYTHON_BIN}" ]]' in batch
    assert batch.count('"${PYTHON_BIN}"') >= 5
    assert "conda activate capstone-cp2" not in batch
