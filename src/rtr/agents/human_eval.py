"""Human evaluation kit: blinded export + analysis of returned ratings.

export_blinded(): one row per (item, condition) with a random rating_id, rows shuffled, NO condition column;
                  the key (rating_id -> condition, path) is written to a separate file kept by the experimenter.
analyze(): joins returned ratings (rater_id, rating_id, <rubric columns>) with the key -> per-condition means and
           Krippendorff's alpha (interval) per rubric item.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from .judge import RUBRIC


def export_blinded(resp: pd.DataFrame, out_dir: Path, seed: int = 0) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    df = resp.copy()
    df["rating_id"] = [uuid.UUID(int=int(rng.integers(0, 2 ** 63)) << 64 | i).hex[:12] for i in range(len(df))]
    df["context_text"] = df["context"].map(lambda c: "\n".join(f"{s}: {t}" for s, t in (c or [])))
    sheet = df[["rating_id", "unit_id", "context_text", "transcript", "response"]].iloc[rng.permutation(len(df))]
    for k in RUBRIC:
        sheet[k] = ""
    f_sheet, f_key = out_dir / "human_eval_sheet.csv", out_dir / "human_eval_KEY_do_not_share.csv"
    sheet.to_csv(f_sheet, index=False, encoding="utf-8-sig")
    df[["rating_id", "unit_id", "condition", "path"]].to_csv(f_key, index=False)
    return f_sheet, f_key


def krippendorff_alpha_interval(data: np.ndarray) -> float:
    """data: (raters, units) with NaN for missing. Interval metric (squared differences)."""
    data = np.asarray(data, float)
    vals, Do = [], 0.0
    for u in data.T:
        v = u[np.isfinite(u)]
        if len(v) < 2:
            continue
        Do += ((v[:, None] - v[None, :]) ** 2).sum() / (len(v) - 1)
        vals.append(v)
    if not vals:
        return float("nan")
    allv = np.concatenate(vals)
    n = len(allv)
    De = ((allv[:, None] - allv[None, :]) ** 2).sum() / (n * (n - 1))
    return float(1 - (Do / n) / De) if De > 0 else 1.0


def analyze(ratings: pd.DataFrame, key: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    R = ratings.merge(key, on="rating_id", how="inner")
    means = R.groupby("condition")[[k for k in RUBRIC if k in R]].agg(["mean", "std", "count"])
    alpha = {}
    for k in RUBRIC:
        if k in R:
            M = R.pivot_table(index="rater_id", columns="rating_id", values=k, aggfunc="mean")
            alpha[k] = krippendorff_alpha_interval(M.to_numpy())
    return means, alpha
