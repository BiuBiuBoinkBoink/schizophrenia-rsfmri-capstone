# COBRE DPABI Preprocessing Protocol

## Purpose

This protocol converts one COBRE resting-state fMRI scan and its paired T1-weighted scan into subject-level ALFF, zALFF, fALFF and zfALFF maps. It records the fixed CP2 settings and the operational checks needed to reproduce the pilot and later cohort runs.

## Software and storage

- DPABI release: V10.0_260625 standalone Docker image
- DPARSF Advanced Edition: V5.5_250415
- SPM: SPM25 bundled with DPABI
- Container image: `cgyan/dpabi:latest`
- External pilot root: `E:\MRI data\raw\cobre_schizconnect\pilot\dpabi_work`
- External cohort motion-QC root: `E:\MRI data\raw\cobre_schizconnect\cohort\dpabi_motion_qc`
- Container mount: external pilot root mounted read-write at `/data`

Raw DICOM, converted NIfTI files and participant-level DPABI outputs remain outside Git. Git stores only scripts, configuration evidence, QC summaries and checksums.

## Required input layout

For each subject ID `<SUBJECT>`:

```text
FunImg/<SUBJECT>/<SUBJECT>_rest.nii
T1Img/<SUBJECT>/<SUBJECT>_T1w.nii
```

The resting-state input must contain 150 volumes. The T1 and resting-state files must belong to the same participant.

For the full cohort, series selection is recorded in `metadata/preprocessing_queue.csv`. The resting-state series is paired with the RMS-combined MPRAGE T1 series. Same-session pairs are preferred; otherwise, the closest chronological session is used with deterministic tie-breaking. The conversion audit must mark both modalities as `pass` before a subject is staged. Secondary dcm2niix outputs such as `_Eq_1.nii.gz` are retained as audit evidence but are not staged or analysed.

The conversion audit contains 109 modality-complete binary-class candidates. Five are excluded under the existing incomplete-scan rule: three have incomplete resting-state volume counts and two have incomplete T1 slice counts with secondary equidistant-resampling outputs. Their source and secondary files remain preserved as evidence but are not analysed. The motion-QC workspace therefore starts with 104 clean subject pairs: 50 schizophrenia participants and 54 healthy controls.

## Acquisition metadata files

`TRInfo.tsv` contains:

```text
Subject ID    TR    Slice Number    Time Points    Voxel Size
<SUBJECT>     2     33              150            3.75 3.75 4.55
```

`SliceOrderInfo.tsv` contains:

```text
Subject ID    Slice Order
<SUBJECT>     IA
```

DPABI indexes the rows of `SliceOrderInfo.tsv` using the configured subject order. Therefore, the row order must exactly match `Cfg.SubjectID`. For a one-subject pilot, the active subject must be the first data row. `IA` means interleaved ascending acquisition.

## Fixed preprocessing settings

| Setting | Value |
| --- | --- |
| Initial volumes removed | 10 |
| Retained volumes | 140 |
| TR | 2.0 seconds, read through `TRInfo.tsv` when config value is 0 |
| Slice timing | Enabled, 33 slices, interleaved ascending |
| Realignment | Enabled |
| Head-motion model | Friston 24 |
| Motion spike regressors | Power FD above 0.5 mm |
| White-matter regression | Mean signal |
| CSF regression | Mean signal |
| Global signal regression | Disabled |
| T1 coregistration | Enabled |
| Segmentation | New Segment |
| Normalisation | T1-assisted DARTEL |
| Output voxel size | 3 x 3 x 3 mm |
| Bounding box | [-90 -126 -72] to [90 90 108] |
| Detrending | Linear trend removed |
| Separate temporal filter | Disabled |
| ALFF band | 0.01 to 0.08 Hz |
| Result smoothing | 6 x 6 x 6 mm FWHM |

DPABI prompts for confirmation when TR is read from the NIfTI metadata table and when the original T1 is used without an existing `co*` file. Both prompts are accepted for the COBRE pilot inputs.

## Configuration generation

Generate one subject-specific MATLAB configuration from the versioned base configuration:

```text
python scripts/build_dpabi_pilot_config.py configs/dpabi/dparsf_base.mat configs/dpabi/<SUBJECT>/pilot_<SUBJECT>.mat <SUBJECT>
```

The builder verifies 16 critical settings after saving the file. Copy the verified configuration into `/data/config` before loading it in DPARSF Advanced Edition.

## Execution sequence

1. Verify the input filenames, NIfTI dimensions and participant pairing.
2. Verify that `TRInfo.tsv` and `SliceOrderInfo.tsv` contain the active subject in the correct row order.
3. Load the subject-specific `.mat` configuration in DPARSF Advanced Edition.
4. Confirm retrieval of TR information from the NIfTI metadata table.
5. Confirm use of the original T1 image when no pre-cropped `co*` image exists.
6. Monitor the subject-specific log through slice timing, realignment, BET, coregistration, segmentation, DARTEL, nuisance regression, normalisation, detrending, ALFF/fALFF and result smoothing.
7. Do not rerun the full configuration after an interruption that occurred after removal of the first 10 volumes. Restore the original 150-volume input first, or use a stage-specific recovery configuration.

The one-subject DARTEL pilot is used only to verify that the pipeline executes and produces spatially plausible outputs. The final retained cohort must be processed with one locked, ordered subject list so DPABI creates and applies the cohort-level DARTEL template consistently. Pilot templates must not be reused as the final cohort template.

## Required output checks

Run the subject-aware output verifier:

```text
python scripts/verify_dpabi_outputs.py "E:\MRI data\raw\cobre_schizconnect\pilot\dpabi_work" <SUBJECT>
```

The verifier requires the nuisance-regressed and detrended four-dimensional volumes plus 12 ALFF/fALFF result maps. Every output must contain finite values and at least one non-zero voxel.

## Motion and visual QC

Create the QC evidence package with:

```text
python scripts/qc_dpabi_motion.py --subject <SUBJECT> --dpabi-root "E:\MRI data\raw\cobre_schizconnect\pilot\dpabi_work" --output-dir qc/<SUBJECT>
```

Record:

- maximum absolute translation in mm
- maximum absolute rotation in degrees
- mean and median Power FD
- maximum Power FD
- number and percentage of volumes above 0.5 mm Power FD
- visual normalisation decision

The pilot record used a maximum translation or rotation limit of 3 mm or 3 degrees. The current Chapter 3 draft instead specifies all four exclusion conditions: translation above 2 mm, rotation above 2 degrees, mean Power FD above 0.20 mm, or more than 20 percent of retained volumes above 0.50 mm Power FD. On 24 October 2026, the 3 mm or 3 degree rule was selected as the provisional primary rule so implementation can continue from a traceable checkpoint. Supervisor approval and a formal Chapter 3 amendment remain pending. The stricter Chapter 3 decision remains preserved for sensitivity analysis, and no threshold was selected using model performance.

The cohort motion-screening pass runs only removal of the first 10 volumes, slice timing and realignment. DARTEL, nuisance regression, normalisation and ALFF are disabled during this pass. Only subjects retained after the motion policy is locked proceed to the cohort-level DARTEL and zALFF run.

The motion-screening pass completed for all 104 staged subjects with no processing errors. Under the provisionally selected 3 mm or 3 degree rule, 98 pass: 54 healthy controls and 44 schizophrenia participants. Six schizophrenia participants are excluded. Under the compound rule written in the current Chapter 3 draft, 28 pass: 18 healthy controls and 10 schizophrenia participants. The source audit and both decisions remain unchanged. The provisional cohort must not be represented as the final approved cohort until supervisor approval is recorded.

The 98-subject configuration starts from the completed `FunImgAR` realignment outputs with 140 retained volumes and TR 2.0 seconds. It skips removal of initial volumes, slice timing and realignment, then enables T1 coregistration, segmentation, cohort-level DARTEL, nuisance regression, detrending, normalisation, ALFF and result smoothing. The provisional run completed on 25 October 2026 and produced one unsmoothed and one 6 mm FWHM-smoothed zALFF map for every selected subject. The configuration is stored under `configs/dpabi/cohort_provisional_3mm`. Supervisor approval for treating the 3 mm rule as the final primary methodology remains pending.

The cohort-level normalisation review retained all 98 subjects. Ninety-five were recorded as `pass`; A99990006, A99990007 and A99990008 were recorded as `pass_with_note` because frontal EPI signal dropout was visible while broad spatial alignment remained acceptable. No new exclusion threshold was introduced after inspecting the images. The model-input manifest uses the smoothed `szALFFMap` files because Chapter 3 prespecifies 6 mm FWHM spatial smoothing. The earlier unsmoothed two-subject pilot manifest remains only a data-loader test and does not define the final model input.

## Pilot record

- A99990004 completed the full pipeline but failed motion QC because maximum translation was 3.822 mm.
- A99990003 completed the full pipeline. All 14 required outputs passed the numerical verifier, motion QC passed with maximum translation of 0.599 mm and maximum rotation of 0.852 degrees, and pilot-level visual normalisation QC passed.
- A99990005 completed the full pipeline. All 14 required outputs passed the numerical verifier, maximum translation was 0.842 mm, maximum rotation was 0.990 degrees, and pilot-level visual normalisation QC passed. It is retained under the prespecified 3 mm or 3 degree exclusion rule. Its mean Power FD of 0.537 mm and 70 of 140 volumes above 0.5 mm are retained as a high-motion caution for later sensitivity analysis.
- The two-class preprocessing execution gate is closed with retained schizophrenia participant A99990005 and retained healthy-control participant A99990003. Pilot DARTEL templates remain execution evidence only and will not be reused for the final cohort.
