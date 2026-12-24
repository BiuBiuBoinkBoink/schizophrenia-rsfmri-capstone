from pathlib import Path

import yaml

from scripts.build_v3_sweep_configs import CANDIDATES, SEEDS, build_configs

BASE = Path("configs/production/repair_full_backbone_lr1e-4_patience50_seed42.yaml")


def test_one_change_per_config(tmp_path):
    base = yaml.safe_load(BASE.read_text(encoding="ascii"))
    paths = build_configs(BASE, tmp_path)
    assert len(paths) == len(CANDIDATES) * len(SEEDS) == 30
    declared = {f"v3_{tag}_seed{seed}": {k for _, k, _ in changes} for _, changes, tag in CANDIDATES for seed in SEEDS}
    for path in paths:
        doc = yaml.safe_load(path.read_text(encoding="ascii"))
        changed = []
        for section in ("model", "training"):
            for key, value in doc[section].items():
                if key == "augmentation_mode":
                    assert value == "fixed"
                    continue
                if base[section].get(key) != value:
                    changed.append(key)
        assert set(changed) == declared[path.stem], (path.name, changed)
        assert doc["experiment"]["candidate_name"] in changed
        assert doc["experiment"]["run_id"] == path.stem
        assert doc["experiment"]["seed"] in SEEDS
        assert doc["data"] == base["data"]


def test_rerun_is_stable(tmp_path):
    first = [p.read_text(encoding="ascii") for p in build_configs(BASE, tmp_path)]
    second = [p.read_text(encoding="ascii") for p in build_configs(BASE, tmp_path)]
    assert first == second
