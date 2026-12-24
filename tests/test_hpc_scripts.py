from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_gpu_smoke_resolves_conda_base_from_loaded_module():
    text = (ROOT / "slurm" / "gpu_smoke.sbatch").read_text(encoding="ascii")
    assert "/application/miniconda3/" not in text
    assert 'source "$(conda info --base)/etc/profile.d/conda.sh"' in text


def test_gpu_smoke_proves_full_medicalnet_training_step() -> None:
    text = (ROOT / "slurm" / "gpu_smoke.sbatch").read_text(encoding="ascii")

    assert "#SBATCH --partition=gpu-2c-l4-1g" in text
    assert "#SBATCH --gres=gpu:1" in text
    assert "set -euo pipefail" in text
    assert "scripts/verify_medicalnet_weight.py" in text
    assert "torch.cuda.is_available()" in text
    assert "CUDA is unavailable" in text
    assert "load_medicalnet_weights" in text
    assert "layer4." in text
    assert "loss.backward()" in text
    assert "optimiser.step()" in text
    assert "torch.isfinite(loss)" in text
    assert "gpu_smoke_environment.json" in text
