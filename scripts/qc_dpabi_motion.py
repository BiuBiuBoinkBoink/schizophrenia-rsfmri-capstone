from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create motion and normalisation QC evidence for one DPABI subject."
    )
    parser.add_argument("--subject", required=True)
    parser.add_argument("--dpabi-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fd-threshold", type=float, default=0.5)
    parser.add_argument("--motion-limit", type=float, default=3.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    subject = args.subject
    motion_dir = args.dpabi_root / "RealignParameter" / subject
    rp_path = motion_dir / f"rp_a{subject}_rest.txt"
    fd_path = motion_dir / f"FD_Power_{subject}.txt"
    normalisation_tif = (
        args.dpabi_root / "PicturesForChkNormalization" / f"{subject}.tif"
    )

    for path in (rp_path, fd_path, normalisation_tif):
        if not path.is_file():
            raise FileNotFoundError(path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    motion = np.loadtxt(rp_path)
    fd = np.loadtxt(fd_path).reshape(-1)
    if motion.ndim != 2 or motion.shape[1] != 6:
        raise ValueError(f"Unexpected realignment shape: {motion.shape}")
    if motion.shape[0] != fd.size:
        raise ValueError(
            f"Motion rows ({motion.shape[0]}) do not match FD values ({fd.size})"
        )

    translations = motion[:, :3]
    rotations_deg = np.rad2deg(motion[:, 3:])
    high_motion = fd > args.fd_threshold
    max_translation = float(np.max(np.abs(translations)))
    max_rotation = float(np.max(np.abs(rotations_deg)))
    status = "FAIL" if max(max_translation, max_rotation) > args.motion_limit else "PASS"

    metrics = {
        "subject_id": subject,
        "volumes_after_discard": int(fd.size),
        "max_translation_mm": max_translation,
        "max_rotation_deg": max_rotation,
        "mean_fd_power_mm": float(np.mean(fd)),
        "median_fd_power_mm": float(np.median(fd)),
        "max_fd_power_mm": float(np.max(fd)),
        "fd_threshold_mm": args.fd_threshold,
        "high_motion_volumes": int(np.sum(high_motion)),
        "high_motion_percent": float(100.0 * np.mean(high_motion)),
        "motion_limit_mm_or_deg": args.motion_limit,
        "motion_qc_status": status,
    }

    csv_path = args.output_dir / "motion_metrics.csv"
    with csv_path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics))
        writer.writeheader()
        writer.writerow(metrics)

    timepoints = np.arange(1, fd.size + 1)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(timepoints, translations)
    axes[0].axhline(args.motion_limit, color="black", linestyle="--", linewidth=1)
    axes[0].axhline(-args.motion_limit, color="black", linestyle="--", linewidth=1)
    axes[0].set_ylabel("Translation (mm)")
    axes[0].legend(["x", "y", "z"], loc="upper left", ncol=3)
    axes[0].set_title(f"{subject} DPABI motion quality control")

    axes[1].plot(timepoints, rotations_deg)
    axes[1].axhline(args.motion_limit, color="black", linestyle="--", linewidth=1)
    axes[1].axhline(-args.motion_limit, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("Rotation (degrees)")
    axes[1].legend(["pitch", "roll", "yaw"], loc="upper left", ncol=3)

    axes[2].plot(timepoints, fd, color="#325d88", linewidth=1)
    axes[2].axhline(args.fd_threshold, color="#b22222", linestyle="--", linewidth=1)
    axes[2].fill_between(
        timepoints,
        0,
        fd,
        where=high_motion,
        color="#b22222",
        alpha=0.35,
    )
    axes[2].set_ylabel("Power FD (mm)")
    axes[2].set_xlabel("Retained volume")
    axes[2].set_ylim(bottom=0)
    axes[2].text(
        0.01,
        0.95,
        f"Mean FD: {metrics['mean_fd_power_mm']:.3f} mm; "
        f"> {args.fd_threshold:.1f} mm: {metrics['high_motion_percent']:.1f} percent; "
        f"QC: {status}",
        transform=axes[2].transAxes,
        va="top",
    )
    fig.tight_layout()
    fig.savefig(args.output_dir / "motion_qc.png", dpi=180)
    plt.close(fig)

    with Image.open(normalisation_tif) as image:
        image.seek(0)
        converted = image.convert("RGB")
        converted.save(args.output_dir / "normalisation_check.png")

    summary_path = args.output_dir / "qc_summary.md"
    summary = [
        f"# DPABI QC Summary: {subject}",
        "",
        f"Motion QC status: {status}",
        "",
        f"- Retained volumes: {metrics['volumes_after_discard']}",
        f"- Maximum absolute translation: {max_translation:.3f} mm",
        f"- Maximum absolute rotation: {max_rotation:.3f} degrees",
        f"- Mean Power FD: {metrics['mean_fd_power_mm']:.3f} mm",
        f"- Median Power FD: {metrics['median_fd_power_mm']:.3f} mm",
        f"- Maximum Power FD: {metrics['max_fd_power_mm']:.3f} mm",
        f"- Volumes above {args.fd_threshold:.1f} mm FD: "
        f"{metrics['high_motion_volumes']} of {fd.size} "
        f"({metrics['high_motion_percent']:.1f} percent)",
        f"- Motion exclusion limit: {args.motion_limit:.1f} mm or degrees",
        "",
        "Interpretation:",
        "",
        (
            f"The subject exceeds the {args.motion_limit:.1f} mm translation limit "
            "and should be excluded from the modelling cohort. The preprocessing "
            "outputs remain useful as pipeline proof-of-concept evidence."
            if status == "FAIL"
            else "The subject remains within the configured maximum motion limit."
        ),
        "",
        "Visual normalisation status: Pending human review of normalisation_check.png.",
    ]
    summary_path.write_text("\n".join(summary) + "\n", encoding="ascii")

    print(f"subject={subject}")
    print(f"motion_qc_status={status}")
    print(f"max_translation_mm={max_translation:.6f}")
    print(f"max_rotation_deg={max_rotation:.6f}")
    print(f"mean_fd_power_mm={metrics['mean_fd_power_mm']:.6f}")
    print(f"high_motion_percent={metrics['high_motion_percent']:.6f}")
    print(f"output_dir={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
