"""Summarise the v3 one-factor sweep from per-run validation predictions.

Input: artifacts/v3_sweep/v3_validation_predictions.json, copied from the HPC scoring
job (job 9747). Validation only; the locked test set is never read.
For each setting: per-seed AUC (recomputed here and checked against the HPC value),
the three-seed ensemble AUC on mean probabilities, positives at 0.5, and how far the
ensemble probabilities spread.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean, pstdev

ORDER = ("repaired", "lr5e-05", "lr1e-05", "bs2", "bs8", "do0.3", "do0.7",
         "lr1e-05_bs2", "lr1e-05_bs8", "lr1e-05_do0.3", "lr1e-05_do0.7")
LABELS = {
    "repaired": "Repaired centre (lr 1e-4, batch 4, dropout 0.5)",
    "lr5e-05": "Learning rate 5e-5",
    "lr1e-05": "Learning rate 1e-5",
    "bs2": "Batch size 2",
    "bs8": "Batch size 8",
    "do0.3": "Dropout 0.3",
    "do0.7": "Dropout 0.7",
    "lr1e-05_bs2": "Learning rate 1e-5, batch size 2",
    "lr1e-05_bs8": "Learning rate 1e-5, batch size 8",
    "lr1e-05_do0.3": "Learning rate 1e-5, dropout 0.3",
    "lr1e-05_do0.7": "Learning rate 1e-5, dropout 0.7",
}
# Chapter 3 sequential order. Each stage keeps the winner of the stage before it.
STAGES = (
    ("learning_rate", {"repaired": "1e-4", "lr5e-05": "5e-5", "lr1e-05": "1e-5"}),
)
SEQUENTIAL = {
    "1e-5": (("batch_size", {"lr1e-05_bs2": 2, "lr1e-05": 4, "lr1e-05_bs8": 8}),
             ("dropout", {"lr1e-05_do0.3": 0.3, "lr1e-05": 0.5, "lr1e-05_do0.7": 0.7})),
    "1e-4": (("batch_size", {"bs2": 2, "repaired": 4, "bs8": 8}),
             ("dropout", {"do0.3": 0.3, "repaired": 0.5, "do0.7": 0.7})),
}


def roc_auc(probabilities, targets):
    pos = [p for p, t in zip(probabilities, targets) if t == 1]
    neg = [p for p, t in zip(probabilities, targets) if t == 0]
    wins = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def f1_at_half(probabilities, targets):
    tp = sum(1 for p, t in zip(probabilities, targets) if p >= 0.5 and t == 1)
    fp = sum(1 for p, t in zip(probabilities, targets) if p >= 0.5 and t == 0)
    fn = sum(1 for p, t in zip(probabilities, targets) if p < 0.5 and t == 1)
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def pick(settings_by_name, candidates):
    """Chapter 3 rule: highest mean validation F1, then lower mean validation loss."""
    return min(candidates, key=lambda n: (-settings_by_name[n]["seed_f1_mean"], settings_by_name[n]["val_loss_mean"]))


def setting_of(filename):
    if filename.startswith("repair_full_backbone_lr1e-4_patience50_"):
        return "repaired"
    match = re.match(r"v3_(.+)_seed\d+\.json$", filename)
    if not match:
        raise ValueError(filename)
    return match.group(1)


def seed_of(filename):
    return int(re.search(r"_seed(\d+)\.json$", filename).group(1))


def summarise(document):
    targets = document["targets"]
    per_run = []
    for run in document["runs"]:
        auc = roc_auc(run["probabilities"], targets)
        if abs(auc - run["hpc_roc_auc"]) > 1e-12:
            raise ValueError(f"AUC mismatch for {run['file']}")
        positives = sum(1 for p in run["probabilities"] if p >= 0.5)
        if positives != run["predicted_positive"]:
            raise ValueError(f"Positive count mismatch for {run['file']}")
        per_run.append({
            "file": run["file"], "setting": setting_of(run["file"]), "seed": seed_of(run["file"]),
            "best_epoch": run["best_epoch"], "roc_auc": auc, "predicted_positive": positives,
            "f1": f1_at_half(run["probabilities"], targets), "val_loss": run["val_loss"],
            "probability_range": max(run["probabilities"]) - min(run["probabilities"]),
            "probabilities": run["probabilities"],
        })
    settings = []
    present = {r["setting"] for r in per_run}
    for setting in [o for o in ORDER if o in present]:
        group = sorted((r for r in per_run if r["setting"] == setting), key=lambda r: r["seed"])
        if len(group) != 3:
            raise ValueError(f"{setting} has {len(group)} seeds")
        ensemble = [mean(r["probabilities"][i] for r in group) for i in range(len(targets))]
        aucs = [r["roc_auc"] for r in group]
        settings.append({
            "setting": setting, "label": LABELS[setting],
            "seeds": [r["seed"] for r in group],
            "seed_auc": aucs, "seed_auc_mean": mean(aucs), "seed_auc_sd": pstdev(aucs),
            "seed_auc_min": min(aucs), "seed_auc_max": max(aucs),
            "ensemble_auc": roc_auc(ensemble, targets),
            "ensemble_predicted_positive": sum(1 for p in ensemble if p >= 0.5),
            "seed_predicted_positive": [r["predicted_positive"] for r in group],
            "ensemble_probability_min": min(ensemble), "ensemble_probability_max": max(ensemble),
            "ensemble_probability_range": max(ensemble) - min(ensemble),
            "best_epochs": [r["best_epoch"] for r in group],
            "seed_f1": [r["f1"] for r in group], "seed_f1_mean": mean(r["f1"] for r in group),
            "seed_f1_sd": pstdev([r["f1"] for r in group]),
            "val_loss_mean": mean(r["val_loss"] for r in group),
        })
    by_name = {s["setting"]: s for s in settings}
    sequence = []
    stage_name, options = STAGES[0]
    chosen = pick(by_name, list(options))
    sequence.append({"stage": stage_name, "candidates": list(options), "selected": chosen, "value": options[chosen]})
    lr = options[chosen]
    for stage_name, options in SEQUENTIAL[lr]:
        if not all(o in by_name for o in options):
            sequence.append({"stage": stage_name, "candidates": list(options), "selected": None, "missing": [o for o in options if o not in by_name]})
            break
        chosen = pick(by_name, list(options))
        sequence.append({"stage": stage_name, "candidates": list(options), "selected": chosen, "value": options[chosen]})
    for r in per_run:
        r.pop("probabilities")
    best = max(settings, key=lambda s: s["seed_auc_mean"])
    return {
        "data_scope": "validation_only",
        "validation_examples": len(targets),
        "validation_positives": sum(targets),
        "runs": len(per_run),
        "settings": settings,
        "per_run": per_run,
        "highest_mean_auc_setting": best["setting"],
        "selection_rule": "highest mean validation F1 at 0.5 over three seeds, then lower mean validation loss",
        "sequential_selection": sequence,
        "any_ensemble_positive_at_0_5": any(s["ensemble_predicted_positive"] for s in settings),
        "max_seed_positive_at_0_5": max(r["predicted_positive"] for r in per_run),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarise(json.loads(args.input.read_text(encoding="ascii")))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="ascii")
    for s in result["settings"]:
        print("%-14s mean %.3f sd %.3f [%.3f-%.3f] ens %.3f pos %d seedpos %s range %.4f (%.4f-%.4f) ep %s" % (
            s["setting"], s["seed_auc_mean"], s["seed_auc_sd"], s["seed_auc_min"], s["seed_auc_max"],
            s["ensemble_auc"], s["ensemble_predicted_positive"], s["seed_predicted_positive"],
            s["ensemble_probability_range"], s["ensemble_probability_min"], s["ensemble_probability_max"],
            s["best_epochs"]))
    print("best by mean seed AUC:", result["highest_mean_auc_setting"])
    for s in result["settings"]:
        print("%-14s F1 %.3f sd %.3f loss %.5f" % (s["setting"], s["seed_f1_mean"], s["seed_f1_sd"], s["val_loss_mean"]))
    for step in result["sequential_selection"]:
        print(step)


if __name__ == "__main__":
    main()
