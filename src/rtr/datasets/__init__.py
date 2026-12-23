"""Dataset registry: one adapter per dataset, all producing the unified unit table (datasets/base.py)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import CONFIG_DIR, DATASETS, dataset_raw, load_yaml, work_root
from .base import label_summary, load_units, save_units


def dataset_config(name: str) -> dict:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name}; choose from {DATASETS}")
    return load_yaml(CONFIG_DIR / "datasets" / f"{name}.yaml")


def build_units(name: str) -> pd.DataFrame:
    cfg = dataset_config(name)
    if name == "kemocon":
        from .kemocon import build_units as b
        return b()
    if name == "iemocap":
        from .iemocap import build_units as b
        return b(dataset_raw(name))
    if name == "werewolf":
        from .werewolf import build_units as b
        return b(dataset_raw(name))
    if name == "send":
        from .send import build_units as b
        return b(dataset_raw(name), cfg)
    raise ValueError(name)


def prepare(name: str, root: Path | None = None) -> tuple[pd.DataFrame, Path]:
    df = build_units(name)
    f = save_units(df, root or work_root(), name)
    return df, f


__all__ = ["dataset_config", "build_units", "prepare", "load_units", "label_summary"]
