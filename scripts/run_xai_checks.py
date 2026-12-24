"""Sanity checks on the frozen V1 Grad-CAM maps. Nothing is retrained and no new test metric is made."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from capstone.data import _center_crop_or_pad, load_zalff, prepare_zalff  # noqa: E402
from capstone.model import medicalnet_resnet18  # noqa: E402
from scripts.evaluate_locked_test import load_locked_test_rows, verify_frozen_artifacts  # noqa: E402
from scripts.run_final_gradcam import combine_model_cams, load_final_prediction_rows  # noqa: E402
from xai.gradcam import generate_gradcam  # noqa: E402

STAGES = ("classifier", "layer4", "layer3", "layer2", "layer1", "conv1")
LAYERS = ("layer1", "layer2", "layer3", "layer4")
TOP = 0.10


def average_ranks(values: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return (ends - (counts - 1) / 2.0)[inverse.reshape(-1)]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    x, y = average_ranks(a), average_ranks(b)
    x, y = x - x.mean(), y - y.mean()
    scale = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / scale) if scale > 0 else 0.0


def top_mask(values: np.ndarray, count: int) -> np.ndarray:
    mask = np.zeros(values.size, dtype=bool)
    if float(values.max()) > 0:
        mask[np.argsort(-values, kind="stable")[:count]] = True
        mask &= values > 0
    return mask


def dice(a: np.ndarray, b: np.ndarray) -> float:
    total = int(a.sum() + b.sum())
    return float(2.0 * (a & b).sum() / total) if total else 0.0


def erode(mask: np.ndarray, steps: int) -> np.ndarray:
    result = np.pad(mask, 1)
    for _ in range(steps):
        current = result.copy()
        for axis in range(3):
            for shift in (-1, 1):
                current &= np.roll(result, shift, axis=axis)
        result = current
    return result[1:-1, 1:-1, 1:-1]


def shuffle_stage(model: nn.Module, stage: str, generator: torch.Generator) -> None:
    """Shuffle trained values inside one stage; batch norm channels keep matched statistics."""
    parts = [model.conv1, model.bn1] if stage == "conv1" else [getattr(model, stage)]
    with torch.no_grad():
        for part in parts:
            for module in part.modules():
                if isinstance(module, nn.BatchNorm3d):
                    order = torch.randperm(module.num_features, generator=generator)
                    for tensor in (module.weight, module.bias, module.running_mean, module.running_var):
                        tensor.copy_(tensor.detach().cpu()[order].to(tensor.device))
                elif isinstance(module, (nn.Conv3d, nn.Linear)):
                    for tensor in (module.weight, module.bias):
                        if tensor is None:
                            continue
                        flat = tensor.detach().cpu().reshape(-1)
                        order = torch.randperm(flat.numel(), generator=generator)
                        tensor.copy_(flat[order].reshape(tensor.shape).to(tensor.device))


def random_blob(coordinates: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    centre = coordinates[rng.integers(len(coordinates))]
    distance = ((coordinates - centre) ** 2).sum(axis=1)
    return np.argpartition(distance, count - 1)[:count]


@torch.no_grad()
def masked_logits(models, inputs, brain_flat, index_sets, device, batch=32) -> np.ndarray:
    """Mean ensemble logit after setting each index set (positions in the brain list) to zero."""
    results = []
    base = inputs.reshape(-1)
    for start in range(0, len(index_sets), batch):
        chunk = index_sets[start : start + batch]
        stack = base.repeat(len(chunk), 1)
        for row, indices in enumerate(chunk):
            stack[row, torch.as_tensor(brain_flat[indices], device=device)] = 0.0
        stack = stack.reshape(len(chunk), *inputs.shape[1:])
        results.append(torch.stack([m(stack).reshape(-1) for m in models]).mean(0).cpu().numpy())
    return np.concatenate(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", dest="checkpoints", required=True)
    parser.add_argument("--config", type=Path, action="append", dest="configs", required=True)
    parser.add_argument("--test-release", type=Path, required=True)
    parser.add_argument("--tuning-manifest", type=Path, required=True)
    parser.add_argument("--test-predictions", type=Path, required=True)
    parser.add_argument("--region-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--blobs", type=int, default=5)
    parser.add_argument("--smoke-subjects", type=int, default=0, help="local test: skip frozen checks")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    smoke = args.smoke_subjects > 0
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    freeze = json.loads(args.freeze.read_text(encoding="ascii"))
    if not smoke:
        freeze = verify_frozen_artifacts(
            freeze=args.freeze,
            checkpoints=args.checkpoints,
            configs=args.configs,
            evaluation_code=Path(str(freeze["evaluation_code_path"])),
        )
    threshold = float(freeze["decision_threshold"])
    rows = load_locked_test_rows(args.test_release, args.tuning_manifest)
    predictions = load_final_prediction_rows(rows, args.test_predictions)
    if smoke:
        rows, predictions = rows[: args.smoke_subjects], predictions[: args.smoke_subjects]

    models = []
    for checkpoint_path, config_path in zip(args.checkpoints, args.configs, strict=True):
        settings = yaml.safe_load(config_path.read_text(encoding="ascii"))["model"]
        model = medicalnet_resnet18(
            hidden_units=int(settings["hidden_units"]),
            dropout=float(settings["dropout"]),
            freeze_batch_norm_statistics=bool(settings["freeze_batch_norm_statistics"]),
            fine_tune_scope=str(settings["fine_tune_scope"]),
        )
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        models.append(model.to(device).eval())

    # Shared brain mask, region map and edge shell on the source grid.
    maps_file = np.load(args.region_map)
    region_map = maps_file["regions"].astype(np.int32)
    head = maps_file["brain"].astype(bool)
    volumes, inputs, affine = [], [], None
    for row in rows:
        loaded = load_zalff(row.zalff_path, row.subject_id, expected_affine=affine)
        affine = loaded.affine if affine is None else affine
        volumes.append(loaded.volume)
        inputs.append(prepare_zalff(loaded.volume).unsqueeze(0).to(device))
    brain = volumes[0] != 0
    if any(not np.array_equal(v != 0, brain) for v in volumes) or region_map.shape != brain.shape:
        raise ValueError("Brain masks or region map do not match")
    # "brain" is the non-zero input mask, which is wider than the head's brain outline ("head").
    inside = head[brain]
    edge = (~erode(~head, 2) & ~erode(head, 2))[brain]
    regions = region_map[brain]
    region_ids = [int(v) for v in np.unique(regions) if v]
    top_count = int(round(TOP * brain.sum()))
    # Position of every brain voxel inside the flattened model input.
    index_volume = np.zeros(brain.shape, dtype=np.float64)
    index_volume[brain] = np.arange(1, int(brain.sum()) + 1)
    shaped = _center_crop_or_pad(np.transpose(index_volume, (2, 1, 0)), (64, 80, 64)).reshape(-1)
    positions = np.flatnonzero(shaped)
    if positions.size != brain.sum():
        raise ValueError("Brain voxels were cropped by the model input")
    brain_flat = np.empty(positions.size, dtype=np.int64)
    brain_flat[shaped[positions].astype(np.int64) - 1] = positions
    coordinates = np.argwhere(brain)

    def ensemble_cam(current_models, number: int, layer: str) -> tuple[np.ndarray, list[np.ndarray], float]:
        target = int(predictions[number]["prediction"])
        cams, probabilities = [], []
        for model in current_models:
            cam, _, logits = generate_gradcam(
                model,
                inputs[number],
                target_layer=getattr(model, layer)[-1].conv2,
                target_class=target,
                decision_threshold=threshold,
            )
            cams.append(cam.numpy())
            probabilities.append(float(torch.sigmoid(logits[0, 0])))
        combined = combine_model_cams(cams, volumes[number])[brain]
        singles = [combine_model_cams([cam], volumes[number])[brain] for cam in cams]
        return combined, singles, float(np.mean(probabilities))

    def location(values: np.ndarray) -> dict[str, float]:
        mask = top_mask(values, top_count)
        half = values >= 0.5
        return {
            "top10_in_aal": float((regions[mask] > 0).mean()) if mask.any() else None,
            "top10_in_edge": float(edge[mask].mean()) if mask.any() else None,
            "top10_outside_brain": float((~inside[mask]).mean()) if mask.any() else None,
            "half_voxels": int(half.sum()),
            "half_outside_brain": float((~inside[half]).mean()) if half.any() else None,
            "half_in_aal": float((regions[half] > 0).mean()) if half.any() else None,
            "half_in_edge": float(edge[half].mean()) if half.any() else None,
        }

    subjects, original, seed_similarity = [], [], []
    for number, row in enumerate(rows):
        maps = {}
        for layer in LAYERS:
            combined, singles, probability = ensemble_cam(models, number, layer)
            maps[layer] = combined
            if layer == "layer4":
                pairs = ((0, 1), (0, 2), (1, 2))
                seed_similarity.append(float(np.mean([spearman(singles[a], singles[b]) for a, b in pairs])))
        expected = float(predictions[number]["ensemble_probability"])
        if not smoke and abs(probability - expected) > 1e-5:
            raise ValueError(f"Probability mismatch for {row.subject_id}: {probability} vs {expected}")
        original.append(maps["layer4"])
        subjects.append(
            {
                "subject_id": row.subject_id,
                "prediction": int(predictions[number]["prediction"]),
                "target": row.label,
                "probability_difference": probability - expected,
                "layers": {
                    layer: {
                        "spearman_with_layer4": spearman(maps[layer], maps["layer4"]),
                        "dice_top10_with_layer4": dice(
                            top_mask(maps[layer], top_count), top_mask(maps["layer4"], top_count)
                        ),
                        "zero_map": bool(maps[layer].max() <= 0),
                        **location(maps[layer]),
                    }
                    for layer in LAYERS
                },
            }
        )
    between = [
        {"a": i, "b": j, "spearman": spearman(original[i], original[j]),
         "dice_top10": dice(top_mask(original[i], top_count), top_mask(original[j], top_count))}
        for i in range(len(rows)) for j in range(i + 1, len(rows))
    ]
    print("MAPS_DONE", round(time.perf_counter() - started), flush=True)

    randomisation = []
    for draw in range(args.draws):
        generator = torch.Generator().manual_seed(7000 + draw)
        shuffled = [copy.deepcopy(model) for model in models]
        for stage in STAGES:
            for model in shuffled:
                shuffle_stage(model, stage, generator)
            for number, row in enumerate(rows):
                values, _, _ = ensemble_cam(shuffled, number, "layer4")
                randomisation.append(
                    {
                        "draw": draw,
                        "stage": stage,
                        "subject_id": row.subject_id,
                        "spearman": spearman(values, original[number]),
                        "dice_top10": dice(
                            top_mask(values, top_count), top_mask(original[number], top_count)
                        ),
                        "zero_map": bool(values.max() <= 0),
                    }
                )
    print("RANDOMISATION_DONE", round(time.perf_counter() - started), flush=True)

    rng = np.random.default_rng(9000)
    region_sets = [np.flatnonzero(regions == region) for region in region_ids]
    blob_sets = [
        random_blob(coordinates, len(indices), rng) for indices in region_sets for _ in range(args.blobs)
    ]
    for number, row in enumerate(rows):
        sign = 1.0 if subjects[number]["prediction"] == 1 else -1.0
        top_indices = np.flatnonzero(top_mask(original[number], top_count))
        size = max(len(top_indices), 1)
        top_blobs = [random_blob(coordinates, size, rng) for _ in range(args.blobs)]
        sets = [np.array([], dtype=np.int64), top_indices, np.flatnonzero(edge),
                np.flatnonzero(~inside), np.flatnonzero(inside)]
        logits = masked_logits(models, inputs[number], brain_flat, sets + top_blobs + region_sets + blob_sets, device)
        drop = sign * (logits[0] - logits)  # positive: support for the predicted class was lost
        first = len(sets) + len(top_blobs)
        region_drop = drop[first : first + len(region_sets)]
        blob_drop = drop[first + len(region_sets) :].reshape(len(region_sets), args.blobs)
        cam_means = np.array([original[number][indices].mean() for indices in region_sets])
        subjects[number]["occlusion"] = {
            "baseline_logit": float(logits[0]),
            "top10_drop": float(drop[1]),
            "top10_blob_drops": drop[len(sets) : first].tolist(),
            "edge_drop": float(drop[2]),
            "outside_brain_drop": float(drop[3]),
            "inside_brain_drop": float(drop[4]),
            "region_drop": region_drop.round(7).tolist(),
            "blob_abs_mean": np.abs(blob_drop).mean(axis=1).round(7).tolist(),
            "region_cam_mean": cam_means.round(5).tolist(),
            "spearman_cam_drop": spearman(cam_means, region_drop),
            "spearman_cam_abs_drop": spearman(cam_means, np.abs(region_drop)),
            "spearman_size_abs_drop": spearman(
                np.array([len(i) for i in region_sets], dtype=float), np.abs(region_drop)
            ),
        }
    print("OCCLUSION_DONE", round(time.perf_counter() - started), flush=True)

    document = {
        "purpose": "sanity checks on frozen V1 Grad-CAM, 15 already explained participants",
        "smoke": smoke,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "brain_voxels": int(brain.sum()),
        "top10_voxels": top_count,
        "expected_aal_share": float((regions > 0).mean()),
        "expected_edge_share": float(edge.mean()),
        "expected_outside_brain_share": float((~inside).mean()),
        "region_ids": region_ids,
        "region_voxels": [int(len(i)) for i in region_sets],
        "subjects": subjects,
        "between_subject": between,
        "between_seed_spearman": seed_similarity,
        "randomisation": randomisation,
        "runtime_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="ascii")
    print("XAI_CHECKS_DONE", args.output, flush=True)


if __name__ == "__main__":
    main()
