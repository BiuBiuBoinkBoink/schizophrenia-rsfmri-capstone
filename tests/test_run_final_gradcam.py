from __future__ import annotations

from pathlib import Path
import csv
import json
import struct
import subprocess
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.run_final_gradcam import (
    combine_model_cams,
    confusion_category,
    load_final_prediction_rows,
    restore_cam_to_source,
    save_subject_outputs,
    select_representatives,
    write_final_xai_artifacts,
)
from capstone.train import ManifestRow
from xai.nifti import load_nifti_3d


def _write_nifti(path: Path, volume: np.ndarray) -> None:
    data = np.asarray(volume, dtype="<f4")
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, *data.shape, 1, 1, 1, 1)
    struct.pack_into("<h", header, 70, 16)
    struct.pack_into("<h", header, 72, 32)
    struct.pack_into("<8f", header, 76, 1.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<f", header, 112, 1.0)
    struct.pack_into("<h", header, 254, 1)
    struct.pack_into("<4f", header, 280, 3.0, 0.0, 0.0, -90.0)
    struct.pack_into("<4f", header, 296, 0.0, 3.0, 0.0, -126.0)
    struct.pack_into("<4f", header, 312, 0.0, 0.0, 3.0, -72.0)
    header[344:348] = b"n+1\x00"
    with path.open("wb") as stream:
        stream.write(header)
        stream.write(data.tobytes(order="F"))


def test_restore_cam_returns_source_geometry_and_masks_outside_brain() -> None:
    prepared = np.linspace(0.0, 1.0, 8 * 10 * 8, dtype=np.float32).reshape((8, 10, 8))
    source = np.ones((6, 7, 6), dtype=np.float32)
    source[0] = 0.0

    restored = restore_cam_to_source(prepared, source)

    assert restored.shape == source.shape
    assert np.isfinite(restored).all()
    assert np.count_nonzero(restored[source == 0]) == 0
    assert float(restored.min()) == 0.0
    assert float(restored.max()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("target", "prediction", "expected"),
    [(1, 1, "true_positive"), (0, 0, "true_negative"), (0, 1, "false_positive"), (1, 0, "false_negative")],
)
def test_confusion_category_is_explicit(target: int, prediction: int, expected: str) -> None:
    assert confusion_category(target, prediction) == expected


def test_representatives_are_selected_by_confidence_not_input_order() -> None:
    rows = [
        {"subject_id": "A", "confusion_category": "true_positive", "confidence": 0.1},
        {"subject_id": "B", "confusion_category": "true_positive", "confidence": 0.4},
        {"subject_id": "C", "confusion_category": "false_negative", "confidence": 0.2},
    ]

    selected = select_representatives(rows)

    assert selected == {"true_positive": "B", "false_negative": "C"}


def test_combine_model_cams_averages_normalises_and_masks() -> None:
    first = np.linspace(0.0, 1.0, 8 * 10 * 8, dtype=np.float32).reshape((8, 10, 8))
    second = first[::-1].copy()
    source = np.ones((6, 7, 6), dtype=np.float32)
    source[:, 0, :] = 0.0

    combined = combine_model_cams([first, second], source)

    assert combined.shape == source.shape
    assert np.isfinite(combined).all()
    assert np.count_nonzero(combined[source == 0]) == 0
    assert 0.0 <= float(combined.min()) <= float(combined.max()) <= 1.0


def test_prediction_rows_must_match_all_released_subjects(tmp_path: Path) -> None:
    rows = [
        ManifestRow(
            subject_id=f"T{index:02d}",
            diagnosis="healthy_control" if index < 9 else "schizophrenia",
            label=0 if index < 9 else 1,
            split="test",
            zalff_path=Path(f"T{index:02d}.nii"),
        )
        for index in range(15)
    ]
    predictions = tmp_path / "predictions.csv"
    with predictions.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "subject_id",
                "diagnosis",
                "target",
                "ensemble_probability",
                "prediction",
            ),
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "subject_id": row.subject_id,
                    "diagnosis": row.diagnosis,
                    "target": row.label,
                    "ensemble_probability": 0.6 if row.label else 0.4,
                    "prediction": row.label,
                }
            )

    loaded = load_final_prediction_rows(rows, predictions)
    assert len(loaded) == 15
    assert loaded[0]["subject_id"] == "T00"

    text = predictions.read_text(encoding="ascii").replace("T00,healthy_control,0", "T00,healthy_control,1", 1)
    predictions.write_text(text, encoding="ascii")
    with pytest.raises(ValueError, match="target mismatch"):
        load_final_prediction_rows(rows, predictions)


def test_subject_outputs_preserve_nifti_geometry_and_fixed_figure_scale(tmp_path: Path) -> None:
    source = np.arange(6 * 7 * 6, dtype=np.float32).reshape((6, 7, 6))
    source[0] = 0.0
    reference = tmp_path / "subject.nii"
    _write_nifti(reference, source)
    cam = np.linspace(0.0, 1.0, source.size, dtype=np.float32).reshape(source.shape)
    cam[source == 0] = 0.0
    output = tmp_path / "xai"

    record = save_subject_outputs(
        reference_path=reference,
        source_volume=source,
        cam=cam,
        subject_id="T01",
        title="T01 true_positive",
        output_directory=output,
        cam_threshold=0.5,
    )

    assert Path(record["cam_path"]).is_file()
    assert Path(record["figure_path"]).is_file()
    np.testing.assert_allclose(load_nifti_3d(Path(record["cam_path"])), cam, atol=1e-7)


def test_final_xai_artifacts_require_all_fifteen_subjects(tmp_path: Path) -> None:
    records = [
        {
            "subject_id": f"T{index:02d}",
            "diagnosis": "healthy_control" if index < 9 else "schizophrenia",
            "target": 0 if index < 9 else 1,
            "prediction": 0 if index < 8 else 1,
            "ensemble_probability": 0.4 if index < 8 else 0.6,
            "confusion_category": "true_negative" if index < 8 else ("false_positive" if index == 8 else "true_positive"),
            "confidence": 0.1 + index / 100.0,
            "cam_path": f"nifti/T{index:02d}.nii",
            "figure_path": f"figures/T{index:02d}.png",
        }
        for index in range(15)
    ]

    manifest, summary = write_final_xai_artifacts(
        records=records,
        output_directory=tmp_path,
        cam_threshold=0.5,
        target_layer="layer4.1.conv2",
        ensemble_size=3,
    )

    assert len(list(csv.DictReader(manifest.open(encoding="ascii")))) == 15
    document = json.loads(summary.read_text(encoding="ascii"))
    assert document["subjects"] == 15
    assert document["ensemble_size"] == 3
    assert document["clinical_localisation_evidence"] is False

    with pytest.raises(ValueError, match="15"):
        write_final_xai_artifacts(
            records=records[:-1],
            output_directory=tmp_path / "short",
            cam_threshold=0.5,
            target_layer="layer4.1.conv2",
            ensemble_size=3,
        )


def test_final_gradcam_cli_exposes_frozen_ensemble_inputs() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/run_final_gradcam.py", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--freeze" in result.stdout
    assert "--checkpoint" in result.stdout
    assert "--test-predictions" in result.stdout
    assert "--tuning-manifest" in result.stdout
    assert "--output-directory" in result.stdout
