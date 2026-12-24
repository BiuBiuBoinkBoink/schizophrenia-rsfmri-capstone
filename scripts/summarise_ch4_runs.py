"""Summarise the transfer comparison and the Grad-CAM checks into one small JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("pretrained", "random_same", "random_bn")


def auc(y: np.ndarray, s: np.ndarray) -> float:
    diff = s[y == 1][:, None] - s[y == 0][None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def rates(y: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    sensitivity, specificity = float(p[y == 1].mean()), float(1 - p[y == 0].mean())
    return (sensitivity + specificity) / 2, sensitivity, specificity


def transfer(directory: Path) -> dict:
    out, scores, targets = {}, {}, None
    for arm in ARMS:
        records = [json.loads(p.read_text()) for p in sorted(directory.glob(f"{arm}_r*f*.json"))]
        ids = sorted({i for r in records for i in r["holdout_subjects"]})
        out[arm] = {"folds_done": len(records)}
        if len(records) != 15:
            continue
        column = {s: k for k, s in enumerate(ids)}
        margin, y = np.full((3, len(ids)), np.nan), np.zeros(len(ids), int)
        fold_auc, train_auc, train_ba, spread = [], [], [], []
        for r in records:
            t, l = np.array(r["holdout_targets"]), np.array(r["holdout_logits"])
            for s, a, b in zip(r["holdout_subjects"], t, l, strict=True):
                margin[r["repeat"] - 1, column[s]], y[column[s]] = b - r["threshold_logit"], a
            fold_auc.append(auc(t, l))
            tt, tl = np.array(r["train_targets"]), np.array(r["train_logits"])
            train_auc.append(auc(tt, tl))
            train_ba.append(rates(tt, (tl >= r["threshold_logit"]).astype(int))[0])
            spread.append(float(np.std(1 / (1 + np.exp(-l)))))
        assert np.isfinite(margin).all() and len(ids) == 68
        per = [rates(y, (m >= 0).astype(int)) for m in margin]
        out[arm].update(
            balanced_accuracy=float(np.mean([p[0] for p in per])),
            balanced_accuracy_by_repeat=[p[0] for p in per],
            sensitivity=float(np.mean([p[1] for p in per])),
            specificity=float(np.mean([p[2] for p in per])),
            pooled_auc=float(np.mean([auc(y, m) for m in margin])),
            mean_fold_auc=float(np.mean(fold_auc)),
            train_auc=float(np.mean(train_auc)),
            train_balanced_accuracy=float(np.mean(train_ba)),
            holdout_probability_sd=float(np.mean(spread)),
            mean_best_epoch=float(np.mean([r["best_fine_tune_epoch"] for r in records])),
            runtime_hours=sum(r["runtime_seconds"] for r in records) / 3600,
            device=records[0]["device"],
        )
        scores[arm], targets = margin, y
    for other in ARMS[1:]:
        if "pretrained" in scores and other in scores:
            rng, draws = np.random.default_rng(42), []
            groups = [np.flatnonzero(targets == v) for v in (0, 1)]

            def ba(arm: str, pick: np.ndarray) -> float:
                return np.mean([rates(targets[pick], (m[pick] >= 0).astype(int))[0] for m in scores[arm]])

            for _ in range(2000):
                pick = np.concatenate([rng.choice(g, len(g)) for g in groups])
                draws.append(ba("pretrained", pick) - ba(other, pick))
            everyone = np.arange(len(targets))
            out[f"pretrained_minus_{other}"] = {
                "balanced_accuracy": float(ba("pretrained", everyone) - ba(other, everyone)),
                "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
            }
    return out


def checks(path: Path) -> dict:
    d = json.loads(path.read_text())
    subjects = d["subjects"]

    def stat(values) -> dict:
        v = np.array([x for x in values if x is not None], float)
        return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max())}

    out = {k: d[k] for k in ("device", "brain_voxels", "expected_aal_share", "expected_edge_share",
                             "expected_outside_brain_share", "runtime_seconds")}
    out["max_probability_difference"] = max(abs(s["probability_difference"]) for s in subjects)
    out["between_subject_spearman"] = stat([b["spearman"] for b in d["between_subject"]])
    out["between_subject_dice"] = stat([b["dice_top10"] for b in d["between_subject"]])
    out["between_seed_spearman"] = stat(d["between_seed_spearman"])
    out["randomisation"] = {
        stage: {
            "spearman": stat([r["spearman"] for r in d["randomisation"] if r["stage"] == stage]),
            "dice": stat([r["dice_top10"] for r in d["randomisation"] if r["stage"] == stage]),
            "zero_maps": sum(r["zero_map"] for r in d["randomisation"] if r["stage"] == stage),
        }
        for stage in ("classifier", "layer4", "layer3", "layer2", "layer1", "conv1")
    }
    out["layers"] = {
        layer: {k: stat([s["layers"][layer][k] for s in subjects])
                for k in subjects[0]["layers"][layer] if k != "zero_map"}
        for layer in ("layer1", "layer2", "layer3", "layer4")
    }
    o = [s["occlusion"] for s in subjects]
    out["occlusion"] = {k: stat([x[k] for x in o]) for k in (
        "top10_drop", "edge_drop", "outside_brain_drop", "inside_brain_drop",
        "spearman_cam_drop", "spearman_cam_abs_drop", "spearman_size_abs_drop")}
    out["occlusion"]["top10_blob_mean"] = stat([np.mean(x["top10_blob_drops"]) for x in o])
    out["occlusion"]["top10_beats_all_blobs"] = sum(x["top10_drop"] > max(x["top10_blob_drops"]) for x in o)
    out["occlusion"]["baseline_logit"] = stat([x["baseline_logit"] for x in o])
    region, blob = np.array([x["region_drop"] for x in o]), np.array([x["blob_abs_mean"] for x in o])
    ratio = np.abs(region).mean(0) / blob.mean(0)
    out["occlusion"]["region_abs_mean"], out["occlusion"]["blob_abs_mean"] = float(np.abs(region).mean()), float(blob.mean())
    out["occlusion"]["top_regions"] = [
        {"id": d["region_ids"][i], "voxels": d["region_voxels"][i], "mean_drop": float(region[:, i].mean()),
         "same_sign_subjects": int(max((region[:, i] > 0).sum(), (region[:, i] < 0).sum())), "ratio_to_blob": float(ratio[i])}
        for i in np.argsort(-np.abs(region).mean(0))[:12]
    ]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--checks", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {}
    if args.transfer:
        result["transfer"] = transfer(args.transfer)
    if args.checks and args.checks.exists():
        result["checks"] = checks(args.checks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))
