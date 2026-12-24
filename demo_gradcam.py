"""Grad-CAM demo on made-up data. Needs no scans and no trained weights.

Trains a very small 3D network to spot a bright cube, then checks that Grad-CAM
points at the cube. This is not the V1 model and has no clinical meaning.
"""
from pathlib import Path

from scripts.run_xai_smoke_test import save_synthetic_figure
from xai.experiment import run_synthetic_validation
from xai.gradcam import generate_gradcam

out = Path("demo_output")
out.mkdir(exist_ok=True)
model, metrics, sample, mask = run_synthetic_validation(seed=42)
heatmap, _, _ = generate_gradcam(model, sample, target_layer=model.features, target_class=1)
save_synthetic_figure(sample, mask, heatmap, out / "gradcam_demo.png")
for name, value in metrics.items():
    print(f"{name}: {value}")
print("Picture saved to", out / "gradcam_demo.png")
