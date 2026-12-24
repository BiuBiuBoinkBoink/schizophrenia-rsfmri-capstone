from pathlib import Path
import re
import sys

import numpy as np
from scipy.io import loadmat, savemat


SUBJECT = "A99990004"
SLICE_ORDER = np.array(
    [
        1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33,
        2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
    ],
    dtype=np.float64,
)


def subject_cell(subject: str) -> np.ndarray:
    value = np.empty((1,), dtype=object)
    value[0] = subject
    return value


def subjects_cell(subjects: list[str]) -> np.ndarray:
    value = np.empty((len(subjects),), dtype=object)
    for index, subject in enumerate(subjects):
        value[index] = subject
    return value


def build_config(
    base_path: Path,
    output_path: Path,
    subject: str = SUBJECT,
) -> dict:
    mat = loadmat(base_path, simplify_cells=True)
    cfg = mat["Cfg"]

    cfg.update(
        {
            "WorkingDir": "/data",
            "DataProcessDir": "/data",
            "SubjectID": subject_cell(subject),
            "TimePoints": 150,
            "TR": 0.0,
            "IsNeedConvertFunDCM2IMG": 0,
            "IsRemoveFirstTimePoints": 1,
            "RemoveFirstTimePoints": 10,
            "IsSliceTiming": 1,
            "IsRealign": 1,
            "IsCalVoxelSpecificHeadMotion": 0,
            "IsNeedReorientFunImgInteractively": 0,
            "IsNeedConvertT1DCM2IMG": 0,
            "IsNeedReorientCropT1Img": 0,
            "IsNeedReorientT1ImgInteractively": 0,
            "IsNeedT1CoregisterToFun": 1,
            "IsNeedReorientInteractivelyAfterCoreg": 0,
            "IsSegment": 2,
            "IsDARTEL": 1,
            "IsCovremove": 1,
            "IsFilter": 0,
            "IsNormalize": 3,
            "IsSmooth": 1,
            "IsWarpMasksIntoIndividualSpace": 0,
            "IsDetrend": 1,
            "IsCalALFF": 1,
            "IsScrubbing": 0,
            "IsCalReHo": 0,
            "IsCalDegreeCentrality": 0,
            "IsCalFC": 0,
            "IsExtractROISignals": 0,
            "IsDefineROIInteractively": 0,
            "IsExtractAALTC": 0,
            "IsCalVMHC": 0,
            "IsCWAS": 0,
            "FunctionalSessionNumber": 1,
            "StartingDirName": "FunImg",
            "ParallelWorkersNumber": 0,
            "IsNormalizeToSymmetricGroupT1Mean": 0,
            "IsApplyDownloadedReorientMats": 0,
            "IsBet": 1,
            "IsAutoMask": 1,
            "IsSmoothBeforeVMHC": 0,
            "IsBIDStoDPARSF": 0,
        }
    )

    cfg["SliceTiming"].update(
        {
            "SliceNumber": 0,
            "SliceOrder": SLICE_ORDER,
            "ReferenceSlice": 0,
        }
    )
    cfg["Segment"]["AffineRegularisationInSegmentation"] = "mni"

    cfg["Covremove"].update(
        {
            "Timing": "AfterRealign",
            "PolynomialTrend": np.float64(1.0),
            "HeadMotion": 4,
            "IsHeadMotionScrubbingRegressors": 1,
            "IsAddMeanBack": 0,
        }
    )
    cfg["Covremove"]["HeadMotionScrubbingRegressors"].update(
        {
            "FDThreshold": 0.5,
            "PreviousPoints": 0,
            "LaterPoints": 0,
            "FDType": "FD_Power",
        }
    )
    cfg["Covremove"]["WholeBrain"].update(
        {"IsRemove": 0, "IsBothWithWithoutGSR": 0}
    )
    cfg["Covremove"]["WM"].update({"IsRemove": 1, "Method": "Mean"})
    cfg["Covremove"]["CSF"].update({"IsRemove": 1, "Method": "Mean"})

    cfg["Normalize"].update(
        {
            "Timing": "OnFunctionalData",
            "BoundingBox": np.array(
                [[-90, -126, -72], [90, 90, 108]], dtype=np.float64
            ),
            "VoxSize": np.array([3, 3, 3], dtype=np.float64),
        }
    )
    cfg["Smooth"].update(
        {
            "Timing": "OnResults",
            "FWHM": np.array([6, 6, 6], dtype=np.float64),
        }
    )
    cfg["CalALFF"].update(
        {"AHighPass_LowCutoff": 0.01, "ALowPass_HighCutoff": 0.08}
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    savemat(output_path, {"Cfg": cfg}, do_compression=True, long_field_names=True)
    (output_path.parent / "SliceOrderInfo.tsv").write_text(
        "Subject ID\tSlice Order\n" + subject + "\tIA\n",
        encoding="ascii",
        newline="\n",
    )
    return cfg


def build_resume_config(
    base_path: Path,
    output_path: Path,
    subject: str = SUBJECT,
) -> dict[str, object]:
    cfg = build_config(base_path, output_path, subject=subject)

    cfg.update(
        {
            "TR": np.float64(2.0),
            "TimePoints": 140,
            "IsRemoveFirstTimePoints": 0,
            "RemoveFirstTimePoints": 0,
            "IsSliceTiming": 0,
            "IsRealign": 0,
            "IsBet": 0,
            "IsAutoMask": 0,
            "IsNeedT1CoregisterToFun": 0,
            "IsSegment": 0,
            "IsDARTEL": 0,
            "StartingDirName": "FunImgAR",
        }
    )

    savemat(output_path, {"Cfg": cfg}, do_compression=True, long_field_names=True)
    return cfg


def build_realign_recovery_config(
    base_path: Path,
    output_path: Path,
    subject: str = SUBJECT,
) -> dict[str, object]:
    cfg = build_resume_config(base_path, output_path, subject=subject)
    cfg.update(
        {
            "StartingDirName": "FunImgA",
            "IsRealign": 1,
        }
    )
    savemat(output_path, {"Cfg": cfg}, do_compression=True, long_field_names=True)
    return cfg


def build_post_nuisance_config(
    base_path: Path,
    output_path: Path,
    subject: str = SUBJECT,
) -> dict[str, object]:
    cfg = build_resume_config(base_path, output_path, subject=subject)
    cfg.update(
        {
            "StartingDirName": "FunImgARC",
            "IsCovremove": 0,
        }
    )
    savemat(output_path, {"Cfg": cfg}, do_compression=True, long_field_names=True)
    return cfg


def build_motion_qc_config(
    base_path: Path,
    output_path: Path,
    subjects: list[str],
) -> dict[str, object]:
    if not subjects:
        raise ValueError("Motion-QC config requires at least one subject")
    cleaned = [subject.strip().upper() for subject in subjects]
    invalid = [subject for subject in cleaned if not re.fullmatch(r"A\d{8}", subject)]
    if invalid:
        raise ValueError("Invalid COBRE subject IDs: " + ", ".join(invalid))
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("Motion-QC subject list contains duplicate IDs")

    cfg = build_config(base_path, output_path, subject=cleaned[0])
    cfg.update(
        {
            "SubjectID": subjects_cell(cleaned),
            "StartingDirName": "FunImg",
            "TimePoints": 150,
            "TR": np.float64(0.0),
            "IsRemoveFirstTimePoints": 1,
            "RemoveFirstTimePoints": 10,
            "IsSliceTiming": 1,
            "IsRealign": 1,
            "IsBet": 0,
            "IsAutoMask": 0,
            "IsNeedT1CoregisterToFun": 0,
            "IsSegment": 0,
            "IsDARTEL": 0,
            "IsCovremove": 0,
            "IsFilter": 0,
            "IsNormalize": 0,
            "IsSmooth": 0,
            "IsDetrend": 0,
            "IsCalALFF": 0,
        }
    )
    savemat(output_path, {"Cfg": cfg}, do_compression=True, long_field_names=True)
    (output_path.parent / "SliceOrderInfo.tsv").write_text(
        "Subject ID\tSlice Order\n"
        + "".join(f"{subject}\tIA\n" for subject in cleaned),
        encoding="ascii",
        newline="\n",
    )
    (output_path.parent / "TRInfo.tsv").write_text(
        "Subject ID\tTR\tSlice Number\tTime Points\tVoxel Size\n"
        + "".join(
            f"{subject}\t2\t33\t150\t3.75 3.75 4.55\n"
            for subject in cleaned
        ),
        encoding="ascii",
        newline="\n",
    )
    return cfg


def build_cohort_config(
    base_path: Path,
    output_path: Path,
    subjects: list[str],
) -> dict[str, object]:
    if not subjects:
        raise ValueError("Cohort config requires at least one subject")
    cleaned = [subject.strip().upper() for subject in subjects]
    invalid = [subject for subject in cleaned if not re.fullmatch(r"A\d{8}", subject)]
    if invalid:
        raise ValueError("Invalid COBRE subject IDs: " + ", ".join(invalid))
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("Cohort subject list contains duplicate IDs")

    cfg = build_config(base_path, output_path, subject=cleaned[0])
    cfg.update(
        {
            "SubjectID": subjects_cell(cleaned),
            "StartingDirName": "FunImgAR",
            "TimePoints": 140,
            "TR": np.float64(2.0),
            "IsRemoveFirstTimePoints": 0,
            "RemoveFirstTimePoints": 0,
            "IsSliceTiming": 0,
            "IsRealign": 0,
            "IsBet": 1,
            "IsAutoMask": 1,
            "IsNeedT1CoregisterToFun": 1,
            "IsSegment": 2,
            "IsDARTEL": 1,
            "IsCovremove": 1,
            "IsFilter": 0,
            "IsNormalize": 3,
            "IsSmooth": 1,
            "IsDetrend": 1,
            "IsCalALFF": 1,
        }
    )
    savemat(output_path, {"Cfg": cfg}, do_compression=True, long_field_names=True)
    (output_path.parent / "subjects_provisional_3mm.txt").write_text(
        "".join(f"{subject}\n" for subject in cleaned),
        encoding="ascii",
        newline="\n",
    )
    (output_path.parent / "SliceOrderInfo.tsv").write_text(
        "Subject ID\tSlice Order\n"
        + "".join(f"{subject}\tIA\n" for subject in cleaned),
        encoding="ascii",
        newline="\n",
    )
    (output_path.parent / "TRInfo.tsv").write_text(
        "Subject ID\tTR\tSlice Number\tTime Points\tVoxel Size\n"
        + "".join(
            f"{subject}\t2\t33\t140\t3.75 3.75 4.55\n"
            for subject in cleaned
        ),
        encoding="ascii",
        newline="\n",
    )
    return cfg


def verify_config(path: Path, subject: str = SUBJECT) -> None:
    cfg = loadmat(path, simplify_cells=True)["Cfg"]
    checks = {
        "subject": cfg["SubjectID"] == subject,
        "working_dir": cfg["WorkingDir"] == "/data",
        "time_points": cfg["TimePoints"] == 150,
        "tr_from_nifti_header": cfg["TR"] == 0.0,
        "slice_count_from_nifti": cfg["SliceTiming"]["SliceNumber"] == 0,
        "slice_order": np.array_equal(cfg["SliceTiming"]["SliceOrder"], SLICE_ORDER),
        "reference_slice_from_acquisition_midpoint": cfg["SliceTiming"]["ReferenceSlice"] == 0,
        "remove_first": cfg["RemoveFirstTimePoints"] == 10,
        "friston_24": cfg["Covremove"]["HeadMotion"] == 4,
        "motion_spikes": cfg["Covremove"]["IsHeadMotionScrubbingRegressors"] == 1,
        "fd_threshold": cfg["Covremove"]["HeadMotionScrubbingRegressors"]["FDThreshold"] == 0.5,
        "no_gsr": cfg["Covremove"]["WholeBrain"]["IsRemove"] == 0,
        "no_separate_filter": cfg["IsFilter"] == 0,
        "alff_band": cfg["CalALFF"]["AHighPass_LowCutoff"] == 0.01
        and cfg["CalALFF"]["ALowPass_HighCutoff"] == 0.08,
        "smooth_6mm": np.array_equal(cfg["Smooth"]["FWHM"], [6, 6, 6]),
        "funimg_input": cfg["StartingDirName"] == "FunImg",
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError("Config verification failed: " + ", ".join(failed))
    print(f"Verified {len(checks)} pilot settings in {path}")


def verify_resume_config(path: Path, subject: str = SUBJECT) -> None:
    cfg = loadmat(path, simplify_cells=True)["Cfg"]
    checks = {
        "subject": cfg["SubjectID"] == subject,
        "working_dir": cfg["WorkingDir"] == "/data",
        "tr": cfg["TR"] == 2.0,
        "time_points_after_discard": cfg["TimePoints"] == 140,
        "start_after_realign": cfg["StartingDirName"] == "FunImgAR",
        "skip_remove_first": cfg["IsRemoveFirstTimePoints"] == 0,
        "remove_first_count_zero": cfg["RemoveFirstTimePoints"] == 0,
        "skip_slice_timing": cfg["IsSliceTiming"] == 0,
        "skip_realign": cfg["IsRealign"] == 0,
        "skip_bet": cfg["IsBet"] == 0,
        "skip_coregister": cfg["IsNeedT1CoregisterToFun"] == 0,
        "skip_segment": cfg["IsSegment"] == 0,
        "skip_dartel": cfg["IsDARTEL"] == 0,
        "nuisance_regression": cfg["IsCovremove"] == 1,
        "normalize": cfg["IsNormalize"] == 3,
        "detrend": cfg["IsDetrend"] == 1,
        "alff": cfg["IsCalALFF"] == 1,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError("Resume config verification failed: " + ", ".join(failed))
    print(f"Verified {len(checks)} resume settings in {path}")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--cohort-full":
        subject_path = Path(sys.argv[4])
        selected_subjects = [
            line.strip()
            for line in subject_path.read_text(encoding="ascii").splitlines()
            if line.strip()
        ]
        build_cohort_config(
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            selected_subjects,
        )
        raise SystemExit(0)
    if len(sys.argv) == 5 and sys.argv[1] == "--motion-qc":
        subject_path = Path(sys.argv[4])
        selected_subjects = [
            line.strip()
            for line in subject_path.read_text(encoding="ascii").splitlines()
            if line.strip()
        ]
        build_motion_qc_config(
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            selected_subjects,
        )
        raise SystemExit(0)
    if len(sys.argv) not in (3, 4):
        raise SystemExit(
            "Usage: build_dpabi_pilot_config.py BASE.mat OUTPUT.mat [SUBJECT]\n"
            "   or: build_dpabi_pilot_config.py --motion-qc BASE.mat OUTPUT.mat "
            "SUBJECTS.txt\n"
            "   or: build_dpabi_pilot_config.py --cohort-full BASE.mat OUTPUT.mat "
            "SUBJECTS.txt"
        )
    selected_subject = sys.argv[3] if len(sys.argv) == 4 else SUBJECT
    build_config(Path(sys.argv[1]), Path(sys.argv[2]), subject=selected_subject)
    verify_config(Path(sys.argv[2]), subject=selected_subject)
