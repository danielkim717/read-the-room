"""Cross-validation folds over CV groups (never split a group: debate pair / IEMOCAP session / Werewolf session / SEND target).

Strategies (configs/datasets/<name>.yaml -> cv.strategy)
  fixed    : folds listed in a yaml file (K-EmoCon: configs/folds.yaml, pairs -> group ids)
  group    : deterministic balanced assignment of groups to n_folds (greedy on hidden-label count)
  official : the dataset's own train / valid / test split (SEND) -> a single fold
Optional person_disjoint (Werewolf-XL): the same person appears in several sessions, so training units of people who
also appear in the test fold are dropped (reported as `dropped_overlap`).
Inner validation: `inner_val_groups` groups drawn from the training groups (seeded) for early stopping / thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import CONFIG_DIR, load_yaml, pair_name


@dataclass
class Fold:
    name: str
    test_groups: list
    val_groups: list
    train_groups: list
    excluded_subjects: list = field(default_factory=list)

    def masks(self, units: pd.DataFrame) -> dict[str, np.ndarray]:
        g, s = units.group_id.to_numpy(), units.subject_id.to_numpy()
        test = np.isin(g, self.test_groups)
        val = np.isin(g, self.val_groups)
        train = np.isin(g, self.train_groups) & ~np.isin(s, self.excluded_subjects)
        return {"train": train, "val": val & ~np.isin(s, self.excluded_subjects), "test": test}


def _balanced(groups: pd.Series, weight: pd.Series, k: int) -> list[list]:
    """Greedy: heaviest group first into the currently lightest fold (deterministic)."""
    order = sorted(groups, key=lambda g: (-weight.get(g, 0), str(g)))
    folds, load = [[] for _ in range(k)], np.zeros(k)
    for g in order:
        i = int(np.argmin(load))
        folds[i].append(g)
        load[i] += weight.get(g, 0) + 1e-3
    return [sorted(f) for f in folds]


def make_folds(units: pd.DataFrame, cv: dict, seed: int = 42) -> list[Fold]:
    strat = cv.get("strategy", "group")
    groups = sorted(units.group_id.unique())
    rng = np.random.default_rng(seed)
    if strat == "fixed":
        raw = load_yaml(CONFIG_DIR / cv["fixed_file"])["folds"]
        tests = {k: [pair_name(tuple(p)) for p in v] for k, v in raw.items()}
    elif strat == "official":
        sp = units.groupby("group_id")["split"].first()
        tests = {"official": sorted(sp[sp == "test"].index)}
        val = sorted(sp[sp == "valid"].index)
        return [Fold("official", tests["official"], val, [g for g in groups if g not in tests["official"] + val])]
    else:
        w = units[units.has_hid].groupby("group_id").size() if units.has_hid.any() else units.groupby("group_id").size()
        tests = {f"F{i + 1}": f for i, f in enumerate(_balanced(pd.Series(groups), w, cv.get("n_folds", 5)))}
    folds = []
    for name, test in tests.items():
        rest = [g for g in groups if g not in test]
        # prefer validation groups that carry hidden labels (thresholds / early stopping need them)
        with_hid = [g for g in rest if units.loc[units.group_id == g, "has_hid"].any()] or rest
        nv = min(cv.get("inner_val_groups", 2), max(len(with_hid) - 1, 1))
        val = sorted(rng.choice(with_hid, size=nv, replace=False).tolist())
        train = [g for g in rest if g not in val]
        excl = []
        if cv.get("person_disjoint"):
            test_people = set(units.loc[units.group_id.isin(test), "subject_id"])
            excl = sorted(test_people & set(units.loc[units.group_id.isin(train + val), "subject_id"]))
        folds.append(Fold(name, sorted(test), val, train, excl))
    check_folds(folds, groups)
    return folds


def check_folds(folds: list[Fold], groups) -> None:
    for f in folds:
        assert not set(f.test_groups) & set(f.train_groups), f"{f.name}: test/train overlap"
        assert not set(f.test_groups) & set(f.val_groups), f"{f.name}: test/val overlap"
        assert not set(f.val_groups) & set(f.train_groups), f"{f.name}: val/train overlap"
    if len(folds) > 1:
        all_test = [g for f in folds for g in f.test_groups]
        assert len(all_test) == len(set(all_test)), "a group is tested twice"
