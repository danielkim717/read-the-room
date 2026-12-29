"""Stage-1 evaluation: build comparable prediction tables for each method and compute metrics.

Methods
  full              : ours
  joint             : self/observer joint modeling (Zhang et al., ICMI 2016 style)
  indep             : two independent models (direct_vis, direct_hid); Δ̂ = hid - vis
  observer_to_self  : observer-trained model applied to self labels (Δ̂ undefined)
  self_neutral      : trivial — Visible VA fixed at 3, Hidden from direct_hid; Δ̂ = hid - 3
  const             : trivial — training-fold label means for everything
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ..config import EMOTIONS, VA, load_folds
from ..utils.metrics import binary_scores, ccc, macro_f1_3, pair_bootstrap

T7 = VA + EMOTIONS


def _load(paths, tag):
    f = paths.runs / tag / "predictions.csv"
    return pd.read_csv(f) if f.exists() else None


def method_tables(paths, W: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for tag in ("full", "joint"):
        P = _load(paths, tag)
        if P is not None:
            out[tag] = P
    dv, dh = _load(paths, "direct_vis"), _load(paths, "direct_hid")
    key = ["pid", "win", "split", "fold"]
    if dv is not None and dh is not None:
        base = dv.drop(columns=[f"pred_{c}" for c in T7])
        m = base.merge(dv[key + [f"pred_{c}" for c in T7]].rename(columns={f"pred_{c}": f"pred_vis_{c}" for c in T7}), on=key)
        m = m.merge(dh[key + [f"pred_{c}" for c in T7]].rename(columns={f"pred_{c}": f"pred_hid_{c}" for c in T7}), on=key)
        for c in VA:
            m[f"pred_d_{c}"] = m[f"pred_hid_{c}"] - m[f"pred_vis_{c}"]
        out["indep"] = m
        o = m.copy()
        for c in T7:
            o[f"pred_hid_{c}"] = o[f"pred_vis_{c}"]
        for c in VA:
            o[f"pred_d_{c}"] = np.nan
        out["observer_to_self"] = o
        sn = m.copy()
        for c in VA:
            sn[f"pred_vis_{c}"] = 3.0
            sn[f"pred_d_{c}"] = sn[f"pred_hid_{c}"] - 3.0
        out["self_neutral"] = sn
    if out:  # const baseline from training-fold means
        ref = next(iter(out.values()))
        folds = load_folds()
        rows = []
        for fold, pairs in folds.items():
            sub = ref[ref.fold == fold].copy()
            sub = sub.drop(columns=[c for c in sub if c.startswith("sigma_")])
            held = set(sub.pid)
            tr = W[~W.pid.isin(held)]
            for c in T7:
                sub[f"pred_vis_{c}"] = tr[f"vis_{c}"].mean()
                sub[f"pred_hid_{c}"] = tr[f"hid_{c}"].mean()
            for c in VA:
                sub[f"pred_d_{c}"] = tr[f"d_{c}"].mean()
            rows.append(sub)
        out["const"] = pd.concat(rows, ignore_index=True)
    return out


def _scores(df: pd.DataFrame, c: str):
    s = df[f"pred_d_{c}"].abs()
    if f"sigma_d_{c}" in df:  # lower confidence bound of |Δ̂| (k = 1)
        s = s - df[f"sigma_d_{c}"]
    return s


def add_fold_thresholds(P: pd.DataFrame) -> pd.DataFrame:
    """Binary incongruence decision per fold, threshold = best F1 on that fold's inner-val split."""
    from ..utils.metrics import best_f1_threshold

    P = P.copy()
    for name, c in (("I_val", "valence"), ("I_aro", "arousal")):
        P[f"bin_{name}"] = np.nan
        if P[f"pred_d_{c}"].isna().all():
            continue
        for fold, g in P.groupby("fold"):
            v = g[g.split == "val"]
            thr = best_f1_threshold(v[name], _scores(v, c))
            P.loc[g.index, f"bin_{name}"] = (_scores(g, c) >= thr).astype(float)
    return P


def metrics_for(df: pd.DataFrame) -> dict:
    r = {}
    for side, lab in (("vis", "vis"), ("hid", "hid")):
        for c in VA:
            r[f"{side}_ccc_{c}"] = ccc(df[f"{lab}_{c}"], df[f"pred_{side}_{c}"])
            r[f"{side}_f1_{c}"] = macro_f1_3(df[f"{lab}_{c}"], df[f"pred_{side}_{c}"])
        r[f"{side}_emo_mae"] = float(np.mean([np.abs(df[f"{lab}_{e}"] - df[f"pred_{side}_{e}"]).mean() for e in EMOTIONS]))
        r[f"{side}_emo_ccc"] = float(np.nanmean([ccc(df[f"{lab}_{e}"], df[f"pred_{side}_{e}"]) for e in EMOTIONS]))
    for name, c in (("I_val", "valence"), ("I_aro", "arousal")):
        if df[f"pred_d_{c}"].isna().all():
            continue
        r.update({f"{name}_{k}": v for k, v in binary_scores(df[name], _scores(df, c)).items()})
        r[f"{name}_f1"] = float(f1_score(df[name], df[f"bin_{name}"], zero_division=0))
    return r


def subsets(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "all": df,
        "self_speaking": df[df.self_speaking],
        "listening": df[~df.self_speaking],
        "video21": df[df.video],
        "excl_P3P4": df[df.pair != 2],
        "first30s": df[df.win < 6],
        "after30s": df[df.win >= 6],
    }


def evaluate(paths, W: pd.DataFrame, n_boot: int = 1000) -> dict:
    tables = method_tables(paths, W)
    result = {}
    for name, P in tables.items():
        P = add_fold_thresholds(P)
        test = P[P.split == "test"]
        res = {}
        for sname, sub in subsets(test).items():
            if len(sub) == 0:
                continue
            res[sname] = {"n": int(len(sub)), **metrics_for(sub)}
        main = test[test.self_speaking]
        res["ci95"] = {
            "hid_ccc_valence": pair_bootstrap(main, lambda d: ccc(d.hid_valence, d.pred_hid_valence), n=n_boot),
        }
        if not main.pred_d_valence.isna().all():
            res["ci95"]["I_val_auprc"] = pair_bootstrap(
                main, lambda d: binary_scores(d.I_val, _scores(d, "valence")).get("auprc", np.nan), n=n_boot)
        result[name] = res
    (paths.runs / "metrics.json").write_text(json.dumps(result, indent=1))
    (paths.runs / "summary.md").write_text(summary_table(result), encoding="utf-8")
    return result


def summary_table(result: dict, subset: str = "self_speaking") -> str:
    cols = ["vis_ccc_valence", "vis_ccc_arousal", "hid_ccc_valence", "hid_ccc_arousal", "hid_f1_valence",
            "hid_emo_mae", "I_val_auprc", "I_val_auroc", "I_val_f1", "I_val_prevalence", "I_aro_auprc"]
    lines = [f"subset = {subset}", "", "| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for m, res in result.items():
        r = res.get(subset, {})
        lines.append(f"| {m} | " + " | ".join(f"{r.get(c, float('nan')):.3f}" for c in cols) + " |")
    return "\n".join(lines)
