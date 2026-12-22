"""Evaluation metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def ccc(x, y) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    if len(x) < 2:
        return float("nan")
    mx, my = x.mean(), y.mean()
    cov = ((x - mx) * (y - my)).mean()
    den = x.var() + y.var() + (mx - my) ** 2
    return float(2 * cov / den) if den > 0 else 0.0


def discretize3(v) -> np.ndarray:
    """1~2 / 3 / 4~5 (continuous values: <2.5 / [2.5, 3.5) / >=3.5)."""
    v = np.asarray(v, dtype=float)
    return np.where(v < 2.5, 0, np.where(v < 3.5, 1, 2))


def macro_f1_3(y_true, y_pred) -> float:
    return float(f1_score(discretize3(y_true), discretize3(y_pred), average="macro", labels=[0, 1, 2], zero_division=0))


def binary_scores(y, score, threshold: float | None = None) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    out = {"prevalence": float(y.mean()) if len(y) else float("nan")}
    if len(np.unique(y)) < 2:
        out.update(auroc=float("nan"), auprc=float("nan"), f1=float("nan"))
        return out
    out["auroc"] = float(roc_auc_score(y, score))
    out["auprc"] = float(average_precision_score(y, score))
    if threshold is not None:
        out["f1"] = float(f1_score(y, score >= threshold, zero_division=0))
    return out


def best_f1_threshold(y, score) -> float:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return float(np.median(score))
    cands = np.unique(np.quantile(score, np.linspace(0.01, 0.99, 99)))
    f1s = [f1_score(y, score >= t, zero_division=0) for t in cands]
    return float(cands[int(np.argmax(f1s))])


def pair_bootstrap(df, fn, group_col: str = "pair", n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI of fn(df) by resampling debate pairs with replacement."""
    rng = np.random.default_rng(seed)
    groups = df[group_col].unique()
    parts = {g: df[df[group_col] == g] for g in groups}
    vals = []
    import pandas as pd

    for _ in range(n):
        pick = rng.choice(groups, size=len(groups), replace=True)
        v = fn(pd.concat([parts[g] for g in pick], ignore_index=True))
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
