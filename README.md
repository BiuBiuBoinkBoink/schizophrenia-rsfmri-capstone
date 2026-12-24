# Explainable Transfer Learning for Schizophrenia Classification Using 3D Resting-State ALFF Maps

Source code for PRJ3213 Capstone Project 2.

This is research code. It is not a medical device and must not be used for diagnosis.

## What it does

1. Selects and converts COBRE resting-state fMRI scans, then prepares them for DPABI.
2. Checks head motion and the finished zALFF maps.
3. Makes one locked split: 68 training, 15 validation and 15 test participants.
4. Trains a MedicalNet 3D ResNet-18 in two stages, with three seeds.
5. Sets the threshold on validation data, freezes the model, then scores the locked test once.
6. Makes 3D Grad-CAM maps and runs sanity checks on them.
7. Runs the comparison studies: simple linear models (V2), the hyperparameter search (V3 configs) and testing on an unseen site (V4).

## Folders

| Folder | Contents |
| --- | --- |
| src/capstone | Data loading, model, training and evaluation code |
| scripts | One script per pipeline step. See `scripts/README.md`, grouped by stage and objective |
| xai | Grad-CAM code and a small synthetic check |
| slurm | HPC job files (Sunway HPC, one GPU) |
| configs | Training settings and the base DPABI settings |
| metadata | Split locks, motion summary and pretrained weight checksum |
| preprocessing | DPABI protocol |
| tests | Automated tests, using made-up data |
| results | Grad-CAM figure from the report |

## Setup

Python 3.13 was used for the local tests. Run everything from this folder.

```text
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux, activate with `source .venv/bin/activate`.

The HPC runs used Python 3.11, PyTorch 2.7.1 with CUDA 11.8, and an NVIDIA GPU.

## Quick check, no scans needed

Run the tests:

```text
python -m pytest
```

Run a short training check on synthetic data, on CPU:

```text
python scripts/train.py smoke --output demo_output
```

This only shows that the pipeline runs. The numbers it gives mean nothing clinically.

Run the Grad-CAM demo, also on CPU:

```text
python demo_gradcam.py
```

It trains a very small 3D network on made-up volumes with a bright cube, then saves `demo_output/gradcam_demo.png`. The picture shows the input, where the cube really is, and where Grad-CAM points. It uses the same method as the study but not the V1 model.

## Grad-CAM results from the study

`results/figure_4_3_gradcam.png` is Figure 4.3 of the report: one true positive, true negative, false positive and false negative from the locked test.

- `scripts/run_final_gradcam.py` made the V1 maps for all 15 test participants.
- `scripts/run_xai_checks.py` ran the weight shuffling, earlier-layer and occlusion checks.

Both need the scans and trained weights, so they cannot be run from this package alone. The maps did not repeat across training seeds and disagreed with occlusion, so they are not evidence of affected brain regions.

## What is not included

- Brain scans, zALFF maps and participant lists. COBRE and UCLA (OpenNeuro ds000030) data must be requested or downloaded from their owners.
- Trained model weights.
- MedicalNet pretrained weights. Download `resnet_18_23dataset.pth` from the link in `metadata/medicalnet_dependency.json` and put it in `weights/`.

The full pipeline cannot be re-run without these. Paths starting with `E:/MRI data` in some scripts are defaults from the original computer and need changing.

Participant IDs in the tests and protocol were replaced with dummy IDs starting with A9999.

## Full pipeline order

Add `--help` to any script to see its arguments.

| Step | File |
| --- | --- |
| Build the participant list | scripts/build_subject_manifest.py |
| Choose, extract and convert scans | scripts/build_preprocessing_queue.py, extract_preprocessing_queue.py, convert_preprocessing_queue.py |
| Stage for DPABI | scripts/stage_dpabi_cohort.py |
| Preprocess in DPABI | preprocessing/DPABI_protocol.md |
| Motion check and rule | scripts/summarise_dpabi_motion.py, lock_motion_policy.py |
| Check the zALFF maps | scripts/validate_alff.py |
| Make the locked split | scripts/make_split.py |
| Check the pretrained weights | scripts/verify_medicalnet_weight.py |
| Train | scripts/train.py run, or slurm/train.sbatch |
| Score validation data | scripts/diagnose_validation_predictions.py |
| Set the ensemble threshold | scripts/calibrate_validation_ensemble.py |
| Freeze the model | scripts/freeze_final_model.py |
| Release and score the locked test | scripts/build_test_release.py, evaluate_locked_test.py |
| Grad-CAM maps and checks | scripts/run_final_gradcam.py, run_xai_checks.py |
| Pretrained against random weights | scripts/run_transfer_cv.py |
| Hyperparameter search | scripts/build_v3_sweep_configs.py, v3_submit.sh, summarise_v3_sweep.py |
| V4 unseen-site test | scripts/freeze_v4_external.py, evaluate_v4_external.py |

The V1 settings are the three `repair_full_backbone_lr1e-4_patience50_seed*.yaml` files in `configs/production`.

The 3 mm or 3 degree motion rule was approved on 18 November 2026. Some earlier notes and settings still say approval is pending, because they were kept as first written.

## Main results

| Result | Balanced accuracy |
| --- | --- |
| V1 ensemble, locked test, 15 people | 80.6% (95% interval 58.3% to 100.0%), AUC 0.889 |
| Same setup, cross-validated on the 68 training participants | 56.3% |
| Random weights instead of pretrained, same folds | 56.1% |
| V4 linear model, unseen site | 57.5% |

The locked test is small and the cross-validated score is close to chance, so the 80.6% is probably optimistic. See the final report for the full discussion.

## Credits

- MedicalNet: https://github.com/Tencent/MedicalNet
- DPABI and SPM for preprocessing
- COBRE and the UCLA Consortium for Neuropsychiatric Phenomics for the data
