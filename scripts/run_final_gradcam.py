"""Generate ensemble-consistent Grad-CAM evidence for the frozen test run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from capstone.data import load_zalff, prepare_zalff
from capstone.model import medicalnet_resnet18
from capstone.train import ManifestRow
from scripts.evaluate_locked_test import load_locked_test_rows, verify_frozen_artifacts
from xai.gradcam import generate_gradcam
from xai.nifti import save_nifti_like


def _center_to_shape(array: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    result = np.asarray(array, dtype=np.float32)
    slices: list[slice] = []
    for current, target in zip(result.shape, shape, strict=True):
        start = max((current - target) // 2, 0)
        slices.append(slice(start, start + min(current, target)))
    result = result[tuple(slices)]
    padding: list[tuple[int, int]] = []
    for current, target in zip(result.shape, shape, strict=True):
        total = target - current
        before = total // 2
        padding.append((before, total - before))
    return np.pad(result, padding, mode="constant", constant_values=0)


def restore_cam_to_source(prepared_cam: np.ndarray, source_volume: np.ndarray) -> np.ndarray:
    """Undo model-axis preparation and apply the source non-zero brain mask."""

    prepared = np.asarray(prepared_cam, dtype=np.float32)
    source = np.asarray(source_volume, dtype=np.float32)
    if prepared.ndim != 3 or source.ndim != 3:
        raise ValueError("CAM and source volume must be three-dimensional")
    source_dhw_shape = (source.shape[2], source.shape[1], source.shape[0])
    restored_dhw = _center_to_shape(prepared, source_dhw_shape)
    restored = np.transpose(restored_dhw, (2, 1, 0)).copy()
    restored[source == 0] = 0.0
    mask = source != 0
    values = restored[mask]
    if values.size and float(values.max() - values.min()) > 1e-12:
        restored[mask] = (values - values.min()) / (values.max() - values.min())
    else:
        restored.fill(0.0)
    return restored


def combine_model_cams(
    model_cams: Iterable[np.ndarray],
    source_volume: np.ndarray,
) -> np.ndarray:
    cams = [np.asarray(cam, dtype=np.float32) for cam in model_cams]
    if not cams or any(cam.shape != cams[0].shape for cam in cams):
        raise ValueError("Model CAMs must contain at least one common shape")
    if any(cam.ndim != 3 or not np.isfinite(cam).all() for cam in cams):
        raise ValueError("Model CAMs must be finite three-dimensional arrays")
    return restore_cam_to_source(np.mean(cams, axis=0), source_volume)


def load_final_prediction_rows(
    rows: Iterable[ManifestRow],
    predictions_path: Path,
) -> list[dict[str, object]]:
    released = list(rows)
    predictions: dict[str, dict[str, str]] = {}
    with Path(predictions_path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {
            "subject_id",
            "diagnosis",
            "target",
            "ensemble_probability",
            "prediction",
        }
        missing = sorted(required - set(reader.fieldnames or ()))
        if missing:
            raise ValueError("Final predictions are missing columns: " + ", ".join(missing))
        for raw in reader:
            subject_id = raw["subject_id"].strip().upper()
            if not subject_id or subject_id in predictions:
                raise ValueError(f"Duplicate or missing prediction subject: {subject_id}")
            predictions[subject_id] = raw
    released_ids = {row.subject_id for row in released}
    if set(predictions) != released_ids or len(released) != 15:
        raise ValueError("Final predictions must match all 15 released test subjects")

    ordered: list[dict[str, object]] = []
    for row in released:
        raw = predictions[row.subject_id]
        target = int(raw["target"])
        prediction = int(raw["prediction"])
        probability = float(raw["ensemble_probability"])
        if raw["diagnosis"].strip() != row.diagnosis:
            raise ValueError(f"Prediction diagnosis mismatch for {row.subject_id}")
        if target != row.label:
            raise ValueError(f"Prediction target mismatch for {row.subject_id}")
        if prediction not in {0, 1} or not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError(f"Invalid final prediction for {row.subject_id}")
        ordered.append(
            {
                "subject_id": row.subject_id,
                "diagnosis": row.diagnosis,
                "target": target,
                "ensemble_probability": probability,
                "prediction": prediction,
            }
        )
    return ordered


def confusion_category(target: int, prediction: int) -> str:
    categories = {
        (1, 1): "true_positive",
        (0, 0): "true_negative",
        (0, 1): "false_positive",
        (1, 0): "false_negative",
    }
    try:
        return categories[(int(target), int(prediction))]
    except KeyError as error:
        raise ValueError("Target and prediction must be binary") from error


def select_representatives(rows: Iterable[dict[str, object]]) -> dict[str, str]:
    selected: dict[str, dict[str, object]] = {}
    for row in rows:
        category = str(row["confusion_category"])
        current = selected.get(category)
        key = (float(row["confidence"]), str(row["subject_id"]))
        if current is None or key > (
            float(current["confidence"]),
            str(current["subject_id"]),
        ):
            selected[category] = row
    return {category: str(row["subject_id"]) for category, row in selected.items()}


def save_subject_outputs(
    *,
    reference_path: Path,
    source_volume: np.ndarray,
    cam: np.ndarray,
    subject_id: str,
    title: str,
    output_directory: Path,
    cam_threshold: float,
) -> dict[str, str]:
    if not 0.0 < cam_threshold < 1.0:
        raise ValueError("CAM threshold must be between zero and one")
    source = np.asarray(source_volume, dtype=np.float32)
    heatmap = np.asarray(cam, dtype=np.float32)
    if source.shape != heatmap.shape or source.ndim != 3:
        raise ValueError("Source and CAM must have the same three-dimensional shape")
    output_directory = Path(output_directory)
    nifti_directory = output_directory / "nifti"
    figure_directory = output_directory / "figures"
    nifti_directory.mkdir(parents=True, exist_ok=True)
    figure_directory.mkdir(parents=True, exist_ok=True)
    cam_path = nifti_directory / f"{subject_id}_ensemble_gradcam.nii"
    figure_path = figure_directory / f"{subject_id}_ensemble_gradcam.png"
    save_nifti_like(reference_path, heatmap, cam_path)

    activation = np.ma.masked_less(heatmap, cam_threshold)
    axial = int(heatmap.sum(axis=(0, 1)).argmax())
    coronal = int(heatmap.sum(axis=(0, 2)).argmax())
    sagittal = int(heatmap.sum(axis=(1, 2)).argmax())
    panels = (
        (source[:, :, axial].T, activation[:, :, axial].T, "Axial"),
        (source[:, coronal, :].T, activation[:, coronal, :].T, "Coronal"),
        (source[sagittal, :, :].T, activation[sagittal, :, :].T, "Sagittal"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    for axis, (image, overlay, label) in zip(axes, panels, strict=True):
        axis.imshow(image, cmap="gray")
        axis.imshow(overlay, cmap="hot", alpha=0.60, vmin=0.0, vmax=1.0)
        axis.set_title(f"{label} max activation")
        axis.axis("off")
    figure.suptitle(f"{title}: research Grad-CAM, not clinical localisation evidence")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return {"cam_path": str(cam_path), "figure_path": str(figure_path)}


def write_final_xai_artifacts(
    *,
    records: Iterable[dict[str, object]],
    output_directory: Path,
    cam_threshold: float,
    target_layer: str,
    ensemble_size: int,
) -> tuple[Path, Path]:
    rows = list(records)
    if len(rows) != 15 or len({str(row["subject_id"]) for row in rows}) != 15:
        raise ValueError("Final XAI artifacts require exactly 15 unique subjects")
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = output_directory / "gradcam_manifest.csv"
    summary_path = output_directory / "group_summary.json"
    if manifest_path.exists() or summary_path.exists():
        raise FileExistsError("Final XAI manifest or summary already exists")
    fieldnames = list(rows[0])
    with manifest_path.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    categories: dict[str, int] = {}
    for row in rows:
        category = str(row["confusion_category"])
        categories[category] = categories.get(category, 0) + 1
    summary = {
        "purpose": "final_locked_test_ensemble_gradcam",
        "clinical_localisation_evidence": False,
        "subjects": 15,
        "ensemble_size": ensemble_size,
        "target_layer": target_layer,
        "cam_display_threshold": cam_threshold,
        "confusion_counts": categories,
        "representative_subjects": select_representatives(rows),
        "representative_selection_rule": "largest absolute distance from frozen decision threshold within each confusion category",
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="ascii",
    )
    return manifest_path, summary_path


def run_final_gradcam(arguments: argparse.Namespace) -> tuple[Path, Path]:
    output_directory = Path(arguments.output_directory)
    if output_directory.exists():
        raise FileExistsError(f"Final XAI output already exists: {output_directory}")
    checkpoints = [Path(path) for path in arguments.checkpoints]
    configs = [Path(path) for path in arguments.configs]
    freeze_document = json.loads(Path(arguments.freeze).read_text(encoding="ascii"))
    evaluation_code = Path(str(freeze_document.get("evaluation_code_path", "")))
    freeze_document = verify_frozen_artifacts(
        freeze=arguments.freeze,
        checkpoints=checkpoints,
        configs=configs,
        evaluation_code=evaluation_code,
    )
    if len(checkpoints) != 3:
        raise ValueError("Final XAI requires the frozen three-checkpoint ensemble")
    rows = load_locked_test_rows(arguments.test_release, arguments.tuning_manifest)
    prediction_rows = load_final_prediction_rows(rows, arguments.test_predictions)
    threshold = float(freeze_document["decision_threshold"])
    device = torch.device(arguments.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    models: list[torch.nn.Module] = []
    for checkpoint_path, config_path in zip(checkpoints, configs, strict=True):
        configuration = yaml.safe_load(config_path.read_text(encoding="ascii"))
        model_configuration = configuration.get("model", {})
        model = medicalnet_resnet18(
            hidden_units=int(model_configuration.get("hidden_units", 128)),
            dropout=float(model_configuration.get("dropout", 0.5)),
            freeze_batch_norm_statistics=bool(
                model_configuration.get("freeze_batch_norm_statistics", True)
            ),
            fine_tune_scope=str(model_configuration.get("fine_tune_scope", "layer4")),
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        models.append(model)

    output_directory.mkdir(parents=True)
    records: list[dict[str, object]] = []
    reference_affine: np.ndarray | None = None
    for row, prediction_row in zip(rows, prediction_rows, strict=True):
        loaded = load_zalff(
            row.zalff_path,
            row.subject_id,
            expected_affine=reference_affine,
        )
        if reference_affine is None:
            reference_affine = loaded.affine
        input_tensor = prepare_zalff(loaded.volume).unsqueeze(0).to(device)
        target_class = int(prediction_row["prediction"])
        prepared_cams: list[np.ndarray] = []
        probabilities: list[float] = []
        for model in models:
            heatmap, _, logits = generate_gradcam(
                model,
                input_tensor,
                target_layer=model.layer4[-1].conv2,
                target_class=target_class,
                decision_threshold=threshold,
            )
            prepared_cams.append(heatmap.numpy())
            probabilities.append(float(torch.sigmoid(logits[0, 0]).item()))
        ensemble_probability = float(np.mean(probabilities))
        expected_probability = float(prediction_row["ensemble_probability"])
        if abs(ensemble_probability - expected_probability) > 1e-5:
            raise ValueError(
                f"Recomputed ensemble probability mismatch for {row.subject_id}: "
                f"expected {expected_probability}, got {ensemble_probability}"
            )
        recomputed_prediction = int(ensemble_probability >= threshold)
        if recomputed_prediction != target_class:
            raise ValueError(f"Recomputed prediction mismatch for {row.subject_id}")
        combined_cam = combine_model_cams(prepared_cams, loaded.volume)
        category = confusion_category(row.label, target_class)
        paths = save_subject_outputs(
            reference_path=row.zalff_path,
            source_volume=loaded.volume,
            cam=combined_cam,
            subject_id=row.subject_id,
            title=f"{row.subject_id} {category}",
            output_directory=output_directory,
            cam_threshold=arguments.cam_threshold,
        )
        records.append(
            {
                "subject_id": row.subject_id,
                "diagnosis": row.diagnosis,
                "target": row.label,
                "prediction": target_class,
                "ensemble_probability": expected_probability,
                "decision_threshold": threshold,
                "confusion_category": category,
                "confidence": abs(expected_probability - threshold),
                "gradcam_target_class": target_class,
                "target_layer": "layer4.1.conv2",
                "cam_display_threshold": arguments.cam_threshold,
                "source_path": str(row.zalff_path),
                **paths,
            }
        )
    return write_final_xai_artifacts(
        records=records,
        output_directory=output_directory,
        cam_threshold=arguments.cam_threshold,
        target_layer="layer4.1.conv2",
        ensemble_size=len(models),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", dest="checkpoints", required=True)
    parser.add_argument("--config", type=Path, action="append", dest="configs", required=True)
    parser.add_argument("--test-release", type=Path, required=True)
    parser.add_argument("--tuning-manifest", type=Path, required=True)
    parser.add_argument("--test-predictions", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cam-threshold", type=float, default=0.5)
    return parser.parse_args()


if __name__ == "__main__":
    manifest, summary = run_final_gradcam(parse_args())
    print(json.dumps({"gradcam_manifest": str(manifest), "group_summary": str(summary)}, sort_keys=True))
