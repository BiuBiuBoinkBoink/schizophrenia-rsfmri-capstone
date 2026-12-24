"""Pretrained versus random weights on the V2 outer folds (68 training participants only)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from capstone.data import load_zalff  # noqa: E402
from capstone.evaluation import calibrate_probability_ensemble  # noqa: E402
from capstone.model import load_medicalnet_weights, medicalnet_resnet18  # noqa: E402
from capstone.train import (  # noqa: E402
    ZalffDataset,
    load_training_config,
    read_tuning_manifest,
    train_two_stage,
    verify_tuning_manifest_lock,
)
from scripts.train import set_seed  # noqa: E402

ARMS = ("pretrained", "random_same", "random_bn")


def balanced_accuracy(targets: np.ndarray, predictions: np.ndarray) -> float:
    return float(np.mean([(predictions[targets == value] == value).mean() for value in (0, 1)]))


def pick_threshold(targets: np.ndarray, logits: np.ndarray) -> float:
    """V1's own validation rule (calibrate_probability_ensemble), returned as a logit."""
    result = calibrate_probability_ensemble(
        probability_runs=[(1.0 / (1.0 + np.exp(-logits))).tolist()],
        targets=targets.tolist(),
    )
    cut = float(result["selected_threshold"])
    return float(np.log(cut / (1.0 - cut)))


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    parts = [model(inputs.to(device)).reshape(-1).cpu().double().numpy() for inputs, _ in loader]
    return np.concatenate(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tuning-manifest", type=Path, required=True)
    parser.add_argument("--tuning-lock", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--medicalnet-weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-folds", type=int, default=15)
    parser.add_argument("--max-epochs", type=int, default=None, help="local smoke test only")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    verify_tuning_manifest_lock(args.tuning_manifest, args.tuning_lock)
    rows = {r.subject_id: r for r in read_tuning_manifest(args.tuning_manifest) if r.split == "train"}
    document = json.loads(args.folds.read_text(encoding="ascii"))
    if len(rows) != 68 or set(document["subjects"]) != set(rows):
        raise ValueError("Fold file does not match the 68 training participants")
    config = load_training_config(args.config)
    if args.max_epochs:
        from dataclasses import replace

        config = replace(
            config,
            head=replace(config.head, maximum_epochs=args.max_epochs),
            fine_tune=replace(config.fine_tune, maximum_epochs=args.max_epochs),
        )
    reference = load_zalff(rows[document["subjects"][0]].zalff_path, document["subjects"][0]).affine
    args.output.mkdir(parents=True, exist_ok=True)

    for fold in document["folds"][: args.max_folds]:
        name = f"r{fold['repeat']}f{fold['fold']}"
        target_file = args.output / f"{args.arm}_{name}.json"
        if target_file.exists():
            print("SKIP_EXISTS", target_file, flush=True)
            continue
        if set(fold["holdout"]) & (set(fold["inner_train"]) | set(fold["inner_validation"])):
            raise ValueError("Holdout participant found in the fit set")
        started = time.perf_counter()
        set_seed(42)

        def loader(ids: list[str], training: bool) -> DataLoader:
            dataset = ZalffDataset(
                [rows[i] for i in ids],
                expected_affine=reference,
                training=training,
                seed=42,
                augmentation_mode=config.augmentation_mode,
            )
            generator = torch.Generator().manual_seed(42) if training else None
            return DataLoader(dataset, batch_size=4, shuffle=training, generator=generator)

        train_loader = loader(fold["inner_train"], True)
        validation_loader = loader(fold["inner_validation"], False)
        holdout_loader = loader(fold["holdout"], False)
        model = medicalnet_resnet18(
            hidden_units=128,
            dropout=0.5,
            freeze_batch_norm_statistics=args.arm != "random_bn",
            fine_tune_scope="full",
        )
        if args.arm == "pretrained":
            report = load_medicalnet_weights(model, args.medicalnet_weights)
            if not any(key.startswith("layer4.") for key in report.loaded_keys):
                raise ValueError("MedicalNet weights did not load")
        result = train_two_stage(
            model=model,
            train_loader=train_loader,
            validation_loader=validation_loader,
            config=config,
            output_directory=args.output / f"tmp_{args.arm}",
            device=device,
            train_labels=[rows[i].label for i in fold["inner_train"]],
        )
        validation_logits = predict(model, validation_loader, device)
        holdout_logits = predict(model, holdout_loader, device)
        train_logits = predict(model, loader(fold["inner_train"], False), device)
        validation_targets = np.array([rows[i].label for i in fold["inner_validation"]])
        holdout_targets = np.array([rows[i].label for i in fold["holdout"]])
        threshold = pick_threshold(validation_targets, validation_logits)
        fine = [e for e in result.epochs if e.stage == "fine_tune"]
        record = {
            "arm": args.arm,
            "repeat": fold["repeat"],
            "fold": fold["fold"],
            "holdout_subjects": fold["holdout"],
            "holdout_targets": holdout_targets.tolist(),
            "holdout_logits": holdout_logits.tolist(),
            "threshold_logit": threshold,
            "validation_targets": validation_targets.tolist(),
            "validation_logits": validation_logits.tolist(),
            "train_targets": [rows[i].label for i in fold["inner_train"]],
            "train_logits": train_logits.tolist(),
            "best_validation_loss": result.best_validation_loss,
            "best_fine_tune_epoch": int(np.argmin([e.validation_loss for e in fine])) + 1,
            "final_train_loss": fine[-1].train_loss,
            "epochs": len(result.epochs),
            "runtime_seconds": time.perf_counter() - started,
            "folds_sha256": hashlib.sha256(args.folds.read_bytes()).hexdigest(),
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        }
        target_file.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="ascii")
        ba = balanced_accuracy(holdout_targets, (holdout_logits >= threshold).astype(int))
        print(f"FOLD_DONE {args.arm} {name} ba={ba:.3f} seconds={record['runtime_seconds']:.0f}", flush=True)
    print("TRANSFER_CV_DONE", args.arm, flush=True)


if __name__ == "__main__":
    main()
