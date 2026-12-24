from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_dpabi_pilot_config import (
    build_cohort_config,
    build_config,
    build_motion_qc_config,
    build_post_nuisance_config,
    build_realign_recovery_config,
    build_resume_config,
)


BASE_CONFIG = Path("configs/dpabi/dparsf_base.mat")


def raw_cfg(path: Path):
    return loadmat(path, struct_as_record=True, squeeze_me=False)["Cfg"]


def test_slice_timing_uses_dpabi_auto_detect_path_for_spm25(tmp_path: Path) -> None:
    output = tmp_path / "pilot.mat"
    build_config(BASE_CONFIG, output)

    cfg = raw_cfg(output)
    slice_timing = cfg["SliceTiming"][0, 0]

    assert slice_timing["SliceNumber"][0, 0].item() == 0
    assert slice_timing["ReferenceSlice"][0, 0].item() == 0
    assert (tmp_path / "SliceOrderInfo.tsv").read_text(encoding="ascii") == (
        "Subject ID\tSlice Order\nA99990004\tIA\n"
    )


def test_build_config_writes_requested_subject_to_mat_and_slice_order(
    tmp_path: Path,
) -> None:
    output = tmp_path / "pilot_A99990003.mat"
    build_config(BASE_CONFIG, output, subject="A99990003")

    cfg = raw_cfg(output)

    assert cfg["SubjectID"][0, 0].item() == "A99990003"
    assert (tmp_path / "SliceOrderInfo.tsv").read_text(encoding="ascii") == (
        "Subject ID\tSlice Order\nA99990003\tIA\n"
    )


def test_motion_qc_config_uses_ordered_cohort_and_stops_after_realign(
    tmp_path: Path,
) -> None:
    output = tmp_path / "cohort_motion_qc.mat"
    subjects = ["A00000002", "A00000001"]

    build_motion_qc_config(BASE_CONFIG, output, subjects)

    cfg = loadmat(output, simplify_cells=True)["Cfg"]
    assert list(cfg["SubjectID"]) == subjects
    assert cfg["StartingDirName"] == "FunImg"
    assert cfg["TimePoints"] == 150
    assert cfg["TR"] == 0.0
    assert cfg["IsRemoveFirstTimePoints"] == 1
    assert cfg["RemoveFirstTimePoints"] == 10
    assert cfg["IsSliceTiming"] == 1
    assert cfg["IsRealign"] == 1
    assert cfg["IsNeedT1CoregisterToFun"] == 0
    assert cfg["IsSegment"] == 0
    assert cfg["IsDARTEL"] == 0
    assert cfg["IsCovremove"] == 0
    assert cfg["IsNormalize"] == 0
    assert cfg["IsDetrend"] == 0
    assert cfg["IsCalALFF"] == 0
    assert cfg["IsSmooth"] == 0
    assert (tmp_path / "SliceOrderInfo.tsv").read_text(encoding="ascii") == (
        "Subject ID\tSlice Order\nA00000002\tIA\nA00000001\tIA\n"
    )
    assert (tmp_path / "TRInfo.tsv").read_text(encoding="ascii") == (
        "Subject ID\tTR\tSlice Number\tTime Points\tVoxel Size\n"
        "A00000002\t2\t33\t150\t3.75 3.75 4.55\n"
        "A00000001\t2\t33\t150\t3.75 3.75 4.55\n"
    )


def test_cohort_config_reuses_realign_outputs_and_runs_full_dartel_pipeline(
    tmp_path: Path,
) -> None:
    output = tmp_path / "cohort_full.mat"
    subjects = ["A00000002", "A00000001"]

    build_cohort_config(BASE_CONFIG, output, subjects)

    cfg = loadmat(output, simplify_cells=True)["Cfg"]
    assert list(cfg["SubjectID"]) == subjects
    assert cfg["StartingDirName"] == "FunImgAR"
    assert cfg["TimePoints"] == 140
    assert cfg["TR"] == 2.0
    assert cfg["IsRemoveFirstTimePoints"] == 0
    assert cfg["RemoveFirstTimePoints"] == 0
    assert cfg["IsSliceTiming"] == 0
    assert cfg["IsRealign"] == 0
    assert cfg["IsBet"] == 1
    assert cfg["IsNeedT1CoregisterToFun"] == 1
    assert cfg["IsSegment"] == 2
    assert cfg["IsDARTEL"] == 1
    assert cfg["IsCovremove"] == 1
    assert cfg["IsNormalize"] == 3
    assert cfg["IsDetrend"] == 1
    assert cfg["IsCalALFF"] == 1
    assert cfg["IsSmooth"] == 1
    assert cfg["Covremove"]["HeadMotion"] == 4
    assert cfg["Covremove"]["IsHeadMotionScrubbingRegressors"] == 1
    assert cfg["Covremove"]["HeadMotionScrubbingRegressors"]["FDThreshold"] == 0.5
    assert (tmp_path / "subjects_provisional_3mm.txt").read_text(
        encoding="ascii"
    ) == "A00000002\nA00000001\n"
    assert (tmp_path / "TRInfo.tsv").read_text(encoding="ascii") == (
        "Subject ID\tTR\tSlice Number\tTime Points\tVoxel Size\n"
        "A00000002\t2\t33\t140\t3.75 3.75 4.55\n"
        "A00000001\t2\t33\t140\t3.75 3.75 4.55\n"
    )


def test_cohort_config_rejects_duplicate_subject_ids(tmp_path: Path) -> None:
    output = tmp_path / "cohort_full.mat"

    try:
        build_cohort_config(
            BASE_CONFIG,
            output,
            ["A00000001", "A00000001"],
        )
    except ValueError as error:
        assert "duplicate" in str(error).casefold()
    else:
        raise AssertionError("Duplicate cohort subject IDs were accepted")


def test_tr_uses_nifti_header_to_avoid_gui_integer_cast(tmp_path: Path) -> None:
    output = tmp_path / "pilot.mat"
    build_config(BASE_CONFIG, output)

    cfg = raw_cfg(output)
    tr = cfg["TR"][0, 0]

    assert tr.dtype == np.float64
    assert tr.item() == 0.0


def test_polynomial_trend_is_double_for_matlab_power_operation(tmp_path: Path) -> None:
    output = tmp_path / "pilot.mat"
    build_config(BASE_CONFIG, output)

    cfg = raw_cfg(output)
    covremove = cfg["Covremove"][0, 0]
    polynomial_trend = covremove["PolynomialTrend"][0, 0]

    assert polynomial_trend.dtype == np.float64
    assert polynomial_trend.item() == 1.0


def test_normalisation_and_smoothing_arrays_are_matlab_doubles(tmp_path: Path) -> None:
    output = tmp_path / "pilot.mat"
    build_config(BASE_CONFIG, output)

    cfg = raw_cfg(output)
    normalize = cfg["Normalize"][0, 0]
    smooth = cfg["Smooth"][0, 0]

    assert normalize["BoundingBox"][0, 0].dtype == np.float64
    assert normalize["VoxSize"][0, 0].dtype == np.float64
    assert smooth["FWHM"][0, 0].dtype == np.float64


def test_resume_config_starts_after_completed_dartel_stage(tmp_path: Path) -> None:
    output = tmp_path / "pilot_resume.mat"
    build_resume_config(BASE_CONFIG, output)

    cfg = raw_cfg(output)

    assert cfg["SubjectID"][0, 0].dtype == object
    assert cfg["StartingDirName"][0, 0].item() == "FunImgAR"
    assert cfg["TR"][0, 0].item() == 2.0
    assert cfg["TimePoints"][0, 0].item() == 140
    assert cfg["IsRemoveFirstTimePoints"][0, 0].item() == 0
    assert cfg["RemoveFirstTimePoints"][0, 0].item() == 0
    assert cfg["IsSliceTiming"][0, 0].item() == 0
    assert cfg["IsRealign"][0, 0].item() == 0
    assert cfg["IsBet"][0, 0].item() == 0
    assert cfg["IsAutoMask"][0, 0].item() == 0
    assert cfg["IsNeedT1CoregisterToFun"][0, 0].item() == 0
    assert cfg["IsSegment"][0, 0].item() == 0
    assert cfg["IsDARTEL"][0, 0].item() == 0
    assert cfg["IsCovremove"][0, 0].item() == 1
    assert cfg["IsNormalize"][0, 0].item() == 3
    assert cfg["IsDetrend"][0, 0].item() == 1
    assert cfg["IsCalALFF"][0, 0].item() == 1


def test_realign_recovery_starts_from_intact_slice_timed_data(tmp_path: Path) -> None:
    output = tmp_path / "pilot_realign_recovery.mat"
    build_realign_recovery_config(BASE_CONFIG, output)

    cfg = raw_cfg(output)

    assert cfg["StartingDirName"][0, 0].item() == "FunImgA"
    assert cfg["TimePoints"][0, 0].item() == 140
    assert cfg["RemoveFirstTimePoints"][0, 0].item() == 0
    assert cfg["IsSliceTiming"][0, 0].item() == 0
    assert cfg["IsRealign"][0, 0].item() == 1
    assert cfg["IsCovremove"][0, 0].item() == 1


def test_post_nuisance_resume_skips_completed_regression(tmp_path: Path) -> None:
    output = tmp_path / "pilot_post_nuisance.mat"
    build_post_nuisance_config(BASE_CONFIG, output)

    cfg = raw_cfg(output)

    assert cfg["StartingDirName"][0, 0].item() == "FunImgARC"
    assert cfg["TimePoints"][0, 0].item() == 140
    assert cfg["RemoveFirstTimePoints"][0, 0].item() == 0
    assert cfg["IsRealign"][0, 0].item() == 0
    assert cfg["IsCovremove"][0, 0].item() == 0
    assert cfg["IsNormalize"][0, 0].item() == 3
    assert cfg["IsDetrend"][0, 0].item() == 1
    assert cfg["IsCalALFF"][0, 0].item() == 1
