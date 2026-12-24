# Scripts by stage

All scripts stay in one folder because they import each other and the HPC job files call them by path. Use this list to find one. Most accept `--help`.

## 1. Choose and convert the COBRE scans

- build_subject_manifest.py - list the participants
- build_preprocessing_queue.py, verify_preprocessing_queue.py - pick one resting-state and one T1 scan each, then check them
- extract_preprocessing_queue.py, convert_preprocessing_queue.py - unzip and convert to NIfTI

## 2. DPABI preprocessing and quality checks

- build_dpabi_pilot_config.py, stage_dpabi_cohort.py - prepare files for DPABI
- verify_dpabi_outputs.py, qc_dpabi_motion.py, summarise_dpabi_motion.py - check outputs and head motion
- lock_motion_policy.py - apply the approved motion rule
- validate_alff.py - check the finished zALFF maps

## 3. Objective 1: V1, the main model

- make_split.py - locked 68/15/15 split
- verify_medicalnet_weight.py, collect_environment.py, hpc_preflight.sh - checks before training
- train.py - two-stage MedicalNet training
- run_tiny_overfit.py - can the network memorise eight people
- diagnose_validation_predictions.py - score validation data
- calibrate_validation_ensemble.py - set the ensemble threshold
- freeze_final_model.py - lock the model
- build_test_release.py, evaluate_locked_test.py - score the locked test once

## 4. Objective 1: simpler models and pretraining (V2)

- evaluate_v2_aal_svm.py, evaluate_v2_connectivity.py, evaluate_v2_fc_zalff_fusion.py, evaluate_v2_spatial_grid_baseline.py - linear models
- build_v2_augmentation_configs.py, analyse_v2_diagnostics.py, analyse_v2_training_fit.py - augmentation comparison
- diagnose_v2_batchnorm.py, diagnose_v2_features.py - why the network learned little
- run_transfer_cv.py - pretrained against random weights
- summarise_ch4_runs.py - summary of the transfer and Grad-CAM checks

## 5. Objective 1: unseen site (V4)

Files named v3 or v3b here prepare the second cohort, which V4 reuses. They are not the hyperparameter search.

- audit_v3_cohorts.py, stage_v3_bids.py, verify_v3_pilot.py, prepare_v3_development.py - prepare the cohorts
- run_v3_dpabi_batches.py, run_v3b_dpabi_batch.py, run_v3_development.py, vnc_rfb_client.py - run DPABI in batches
- extract_v3_features.py, combine_v3_features.py, check_v3_development_feasibility.py - regional features and sample checks
- train_v3_site_cv.py - choose features with one site held out
- prepare_v4_cobre_holdouts.py, run_v4_cobre_holdout_batch.py, check_v4_development_feasibility.py - add the remaining COBRE scans
- diagnose_v4_synthetic_augmentation.py - feature-mixing check
- prepare_v4_external.py, run_v4_external_batch.py, run_v4_external_all.py, combine_v4_external.py - process UCLA without its labels
- freeze_v4_external.py, evaluate_v4_external.py - lock V4, then score UCLA once

## 6. Objective 2: hyperparameter search

- build_experiment_matrix.py, summarise_slurm_job.py - planned runs and the compute limit
- select_configuration.py - choose using validation results only
- build_v3_sweep_configs.py, v3_submit.sh, summarise_v3_sweep.py - the full search

## 7. Objective 3: Grad-CAM

- run_final_gradcam.py - V1 maps for the 15 test participants
- run_xai_checks.py - weight shuffling, earlier layers and occlusion
- run_xai_smoke_test.py - early check of the Grad-CAM code

The Grad-CAM method itself is in `xai/gradcam.py`. For a quick look, run `python demo_gradcam.py` from the main folder.
