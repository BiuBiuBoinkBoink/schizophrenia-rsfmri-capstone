import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from xai.experiment import run_synthetic_validation
from xai.gradcam import generate_gradcam
from xai.nifti import load_nifti_3d, prepare_volume


def save_synthetic_figure(
    sample: torch.Tensor,
    mask: torch.Tensor,
    heatmap: torch.Tensor,
    path: Path,
) -> None:
    mask_3d = mask[0, 0].numpy()
    slice_index = int(mask_3d.sum(axis=(1, 2)).argmax())
    image = sample[0, 0, slice_index].numpy()
    known_region = mask_3d[slice_index]
    cam_slice = heatmap[slice_index].numpy()

    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Synthetic input")
    axes[1].imshow(image, cmap="gray")
    axes[1].imshow(known_region, cmap="Blues", alpha=0.65, vmin=0, vmax=1)
    axes[1].set_title("Known signal region")
    axes[2].imshow(image, cmap="gray")
    axes[2].imshow(cam_slice, cmap="hot", alpha=0.6, vmin=0, vmax=1)
    axes[2].set_title("Grad-CAM")
    for axis in axes:
        axis.axis("off")
    figure.suptitle("Synthetic 3D XAI localisation validation")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_real_figure(
    tensor: torch.Tensor,
    heatmap: torch.Tensor,
    subject: str,
    path: Path,
) -> None:
    volume = tensor[0, 0].numpy()
    slice_index = int(np.abs(volume).sum(axis=(1, 2)).argmax())
    image = volume[slice_index]
    cam_slice = heatmap[slice_index].numpy()

    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image, cmap="coolwarm")
    axes[0].set_title("Prepared zALFF input")
    axes[1].imshow(cam_slice, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title("Synthetic-trained Grad-CAM")
    axes[2].imshow(image, cmap="gray")
    axes[2].imshow(cam_slice, cmap="hot", alpha=0.55, vmin=0, vmax=1)
    axes[2].set_title("Engineering overlay")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(
        f"{subject}: engineering smoke test only, not a clinical explanation"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def run_smoke_test(
    real_zalff: Path,
    subject: str,
    output_dir: Path,
    seed: int = 42,
) -> dict:
    real_zalff = Path(real_zalff)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, synthetic_metrics, sample, mask = run_synthetic_validation(seed=seed)
    synthetic_heatmap, _, _ = generate_gradcam(
        model,
        sample,
        target_layer=model.features,
        target_class=1,
    )
    save_synthetic_figure(
        sample,
        mask,
        synthetic_heatmap,
        output_dir / "synthetic_gradcam.png",
    )

    real_volume = load_nifti_3d(real_zalff)
    real_tensor = prepare_volume(real_volume, output_size=(32, 32, 32))
    real_heatmap, predicted_class, logits = generate_gradcam(
        model,
        real_tensor,
        target_layer=model.features,
    )
    probabilities = torch.softmax(logits, dim=1)[0]
    save_real_figure(
        real_tensor,
        real_heatmap,
        subject,
        output_dir / f"{subject}_engineering_gradcam.png",
    )

    metrics = {
        "purpose": "engineering_smoke_test_only",
        "clinical_interpretation_valid": False,
        **synthetic_metrics,
        "real_subject": subject,
        "real_source": str(real_zalff),
        "real_original_shape": list(real_volume.shape),
        "real_tensor_shape": list(real_tensor.shape),
        "real_values_finite": bool(np.isfinite(real_volume).all()),
        "real_engineering_predicted_synthetic_class": predicted_class,
        "real_engineering_synthetic_class_probabilities": [
            float(value) for value in probabilities
        ],
        "real_output_warning": (
            "The classifier was trained only on artificial signal cubes. "
            "This output has no diagnostic or clinical meaning."
        ),
    }
    metrics_path = output_dir / "xai_smoke_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="ascii")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the local 3D Grad-CAM engineering smoke test."
    )
    parser.add_argument("--real-zalff", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    result = run_smoke_test(
        real_zalff=arguments.real_zalff,
        subject=arguments.subject,
        output_dir=arguments.output_dir,
        seed=arguments.seed,
    )
    json.dump(result, sys.stdout, indent=2)
    print()
