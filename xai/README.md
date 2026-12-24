# Local 3D XAI Engineering Smoke Test

## Purpose

This package verifies that the capstone can load a three-dimensional DPABI zALFF map, prepare a PyTorch tensor, run a three-dimensional CNN and generate a Grad-CAM heatmap. It is an engineering proof of concept. It is not a schizophrenia classifier and it does not produce a clinically meaningful explanation.

## Validation method

The test creates deterministic synthetic 16 x 16 x 16 volumes. Half contain a bright cube in a known region and half contain only background noise. A compact 3D CNN is trained with seed 42 and evaluated on a separate synthetic test set. Grad-CAM is then compared with the planted signal mask.

Acceptance thresholds:

- Held-out synthetic accuracy of at least 0.90.
- Grad-CAM energy density inside the planted region at least 3 times the density outside it.
- Real zALFF input contains finite values and becomes a 1 x 1 x 32 x 32 x 32 tensor.
- JSON metrics and both figures are created.

Observed result on 23 October 2026:

- Synthetic training samples: 64.
- Synthetic test samples: 24.
- Synthetic test accuracy: 1.00.
- Grad-CAM inside-to-outside energy-density ratio: 13.903.
- A99990003 original zALFF shape: 61 x 73 x 61.
- A99990003 prepared tensor shape: 1 x 1 x 32 x 32 x 32.
- A99990003 finite-value check: passed.

## Command

```text
python scripts/run_xai_smoke_test.py --real-zalff "E:\MRI data\raw\cobre_schizconnect\pilot\dpabi_work\Results\ALFF_FunImgARCWD\zALFFMap_A99990003.nii" --subject A99990003 --output-dir "xai\results" --seed 42
```

## Outputs

- `results/xai_smoke_metrics.json`: machine-readable metrics and warning labels.
- `results/synthetic_gradcam.png`: synthetic input, known region and Grad-CAM comparison.
- `results/A99990003_engineering_gradcam.png`: real input and engineering-only synthetic-trained heatmap.

## Interpretation boundary

The prediction shown for A99990003 is a synthetic class index from a network trained only to recognise artificial cubes. It has no diagnostic meaning. Valid clinical XAI requires the final MedicalNet model, a complete QC-approved cohort, a locked subject-level split and explanations generated from the independent test set.
