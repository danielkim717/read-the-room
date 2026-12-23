"""Experiment configs: configs/stage1.yaml (base) <- experiment `overrides` <- sweep values <- method `model`/`train`.

Results layout: <work_root>/results/<exp>/<dataset>/<sweep_tag>/<method>/seed<k>/
"""
from __future__ import annotations

import copy
import itertools
from pathlib import Path

from ..config import CONFIG_DIR, REPO_ROOT, load_yaml, work_root


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def set_dotted(d: dict, key: str, value) -> dict:
    d = copy.deepcopy(d)
    cur = d
    parts = key.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value
    return d


def load_experiment(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        p = REPO_ROOT / path
    if not p.exists():
        p = CONFIG_DIR / "experiments" / f"{path}.yaml"
    exp = load_yaml(p)
    exp["_path"] = str(p)
    return exp


def sweep_points(exp: dict) -> list[tuple[str, dict]]:
    """[(tag, overrides)]: 'main' when no sweep; otherwise one tag per combination, e.g. 'labels.delta_norm=0.25'."""
    sw = exp.get("sweep") or {}
    if not sw:
        return [("main", {})]
    keys = list(sw)
    pts = []
    for combo in itertools.product(*[sw[k] for k in keys]):
        ov = {}
        for k, v in zip(keys, combo):
            ov = set_dotted(ov, k, v)
        pts.append(("__".join(f"{k.split('.')[-1]}={v}" for k, v in zip(keys, combo)), ov))
    return pts


def stage1_config(exp: dict, sweep_ov: dict) -> dict:
    base = load_yaml(CONFIG_DIR / "stage1.yaml")
    return deep_merge(deep_merge(base, exp.get("overrides", {})), sweep_ov)


def results_dir(exp_name: str, dataset: str, tag: str, method: str | None = None, seed: int | None = None) -> Path:
    d = work_root() / "results" / exp_name / dataset / tag
    if method is not None:
        d = d / method
    if seed is not None:
        d = d / f"seed{seed}"
    return d
