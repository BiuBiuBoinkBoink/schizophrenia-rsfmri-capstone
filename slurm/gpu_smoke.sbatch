#!/bin/bash
#SBATCH --job-name=cp2-gpu-smoke
#SBATCH --partition=gpu-2c-l4-1g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

module purge
module load miniconda3/25.7.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate capstone-cp2

cd "${SLURM_SUBMIT_DIR}"
mkdir -p artifacts/hpc_environment

nvidia-smi
python scripts/verify_medicalnet_weight.py \
  --weight weights/resnet_18_23dataset.pth \
  --metadata metadata/medicalnet_dependency.json

PYTHONPATH=src python - <<'PY'
import torch

from capstone.model import load_medicalnet_weights, medicalnet_resnet18


if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable")

device = torch.device("cuda")
model = medicalnet_resnet18().to(device)
report = load_medicalnet_weights(model, "weights/resnet_18_23dataset.pth")
loaded_layer4 = [key for key in report.loaded_keys if key.startswith("layer4.")]
if not loaded_layer4:
    raise RuntimeError("MedicalNet checkpoint did not load layer4 weights")

model.set_training_stage("fine_tune")
trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
optimiser = torch.optim.Adam(trainable, lr=5e-5)
inputs = torch.randn((1, 1, 64, 80, 64), device=device)
targets = torch.ones((1,), device=device)
optimiser.zero_grad(set_to_none=True)
logits = model(inputs).reshape(-1)
loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
if not torch.isfinite(loss):
    raise RuntimeError("MedicalNet smoke loss is non-finite")
loss.backward()
optimiser.step()
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_version", torch.version.cuda)
print("device_count", torch.cuda.device_count())
print("device_name", torch.cuda.get_device_name(0))
print("loaded_layer4_keys", len(loaded_layer4))
print("smoke_loss", float(loss.detach().cpu()))
print("optimizer_step", "complete")
PY

python scripts/collect_environment.py artifacts/hpc_environment/gpu_smoke_environment.json
