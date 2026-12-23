"""Stage-1 evaluation on the unified prediction format (normalized [-1, 1] labels).

Derived methods (built from trained runs, same folds / units):
  indep            : direct_vis + direct_hid, Δ̂ = hid - vis                         (separate models)
  observer_to_self : direct_vis prediction used as the hidden prediction (Δ̂ = 0)   (third-party model on self-report)
  self_neutral     : visible fixed at 0 (neutral), hidden from direct_hid
  const            : training-fold label means (trivial)
Metrics (test split; thresholds from each fold's inner-validation split):
  vis / hid CCC (V, A), Δ CCC, incongruence AUROC / AUPRC / F1 (score = |Δ̂| - k·σ when σ exists),
  within-subject AUROC (mean over subjects with both classes), group-bootstrap 95 % CIs,
  personal calibration (first k labeled units of each test sequence shift Δ̂ by their mean residual, causal).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ..utils.metrics import best_f1_threshold, binary_scores, ccc, pair_bootstrap

VA = ["valence", "arousal"]
INC = (("I_val", "valence"), ("I_aro", "arousal"))


# ---------------------------------------------------------------- derived methods
def derive_methods(runs: dict[str, pd.DataFrame], units: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    out = {k: v for k, v in runs.items() if not k.startswith("direct_")}
    dv, dh = runs.get("direct_vis"), runs.get("direct_hid")
    key = ["unit_id", "fold", "split"]
    if dv is not None and dh is not None:
        m = dv.merge(dh[key + [f"pred_hid_{c}" for c in VA]], on=key, how="inner")
        for c in VA:
            m[f"pred_d_{c}"] = m[f"pred_hid_{c}"] - m[f"pred_vis_{c}"]
        out["indep"] = m.assign(method="indep")
        o = m.copy()
        for c in VA:
            o[f"pred_hid_{c}"], o[f"pred_d_{c}"] = o[f"pred_vis_{c}"], 0.0
        out["observer_to_self"] = o.assign(method="observer_to_self")
        sn = m.copy()
        for c in VA:
            sn[f"pred_vis_{c}"] = 0.0
            sn[f"pred_d_{c}"] = sn[f"pred_hid_{c}"]
        out["self_neutral"] = sn.assign(method="self_neutral")
    if units is not None and out:
        out["const"] = const_baseline(next(iter(out.values())), units)
    return out


def const_baseline(ref: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fold, sub in ref.groupby("fold"):
        sub = sub[[c for c in sub.columns if not c.startswith(("pred_", "sigma_", "u_", "mc_"))]].copy()
        tr = units[~units.group_id.isin(set(ref.loc[ref.fold == fold, "group_id"]))]
        for c in VA:
            sub[f"pred_vis_{c}"] = tr[f"vis_{c}"].mean()
            sub[f"pred_hid_{c}"] = tr[f"hid_{c}"].mean() if tr[f"hid_{c}"].notna().any() else 0.0
            sub[f"pred_d_{c}"] = (tr[f"hid_{c}"] - tr[f"vis_{c}"]).mean() if tr[f"hid_{c}"].notna().any() else 0.0
        rows.append(sub)
    return pd.concat(rows, ignore_index=True).assign(method="const")


# ---------------------------------------------------------------- scores / thresholds
def inc_score(df: pd.DataFrame, c: str, k: float = 1.0, use_sigma: bool = True) -> pd.Series:
    s = df[f"pred_d_{c}"].abs()
    if use_sigma and f"sigma_d_{c}" in df and df[f"sigma_d_{c}"].notna().any():
        s = s - k * df[f"sigma_d_{c}"]
    return s


def add_fold_thresholds(P: pd.DataFrame) -> pd.DataFrame:
    P = P.copy()
    for name, c in INC:
        P[f"bin_{name}"] = np.nan
        if f"pred_d_{c}" not in P or P[f"pred_d_{c}"].isna().all():
            continue
        for _, g in P.groupby("fold"):
            v = g[(g.split == "val") & g[name].notna()]
            thr = best_f1_threshold(v[name], inc_score(v, c)) if len(v) else float(inc_score(g, c).median())
            P.loc[g.index, f"bin_{name}"] = (inc_score(g, c) >= thr).astype(float)
    return P


def within_subject_auroc(df: pd.DataFrame, name: str, c: str) -> float:
    vals = []
    for _, g in df[df[name].notna()].groupby("subject_id"):
        if g[name].nunique() == 2:
            vals.append(binary_scores(g[name], inc_score(g, c))["auroc"])
    return float(np.mean(vals)) if vals else float("nan")


def metrics_for(df: pd.DataFrame) -> dict:
    r = {"n": int(len(df))}
    for side in ("vis", "hid"):
        for c in VA:
            lab, pr = f"{side}_{c}", f"pred_{side}_{c}"
            if lab in df and pr in df:
                m = df[lab].notna()
                r[f"{side}_ccc_{c}"] = ccc(df.loc[m, lab], df.loc[m, pr]) if m.sum() > 1 else float("nan")
                r[f"{side}_mae_{c}"] = float((df.loc[m, lab] - df.loc[m, pr]).abs().mean()) if m.any() else float("nan")
    for name, c in INC:
        if f"pred_d_{c}" not in df or df[name].notna().sum() == 0 or df[f"pred_d_{c}"].isna().all():
            continue
        g = df[df[name].notna()]
        r[f"d_ccc_{c}"] = ccc(g[f"d_{c}"], g[f"pred_d_{c}"])
        r.update({f"{name}_{k}": v for k, v in binary_scores(g[name], inc_score(g, c)).items()})
        r[f"{name}_auroc_raw"] = binary_scores(g[name], inc_score(g, c, use_sigma=False)).get("auroc", np.nan)
        if f"bin_{name}" in g and g[f"bin_{name}"].notna().any():
            r[f"{name}_f1"] = float(f1_score(g[name], g[f"bin_{name}"].fillna(0), zero_division=0))
        r[f"{name}_ws_auroc"] = within_subject_auroc(g, name, c)
    return r


def subsets(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {"all": df}
    if "speaking" in df and df.speaking.nunique() > 1:
        out["speaking"], out["not_speaking"] = df[df.speaking.astype(bool)], df[~df.speaking.astype(bool)]
    if "role" in df and df.role.nunique() > 1:
        for r in df.role.dropna().unique():
            out[f"role_{r}"] = df[df.role == r]
    return out


# ---------------------------------------------------------------- personal calibration
def personal_calibration(P: pd.DataFrame, k: int) -> pd.DataFrame:
    """Causal few-shot calibration: Δ̂ += mean(Δ - Δ̂) over the first k hidden-labeled units of each test sequence.
    Calibration units are removed from the evaluated set (flag `calib_used`)."""
    P = P.copy()
    P["calib_used"] = False
    for _, g in P[P.split == "test"].sort_values("order").groupby("seq_id"):
        lab = g[g.d_valence.notna() | g.d_arousal.notna()]
        if len(lab) <= k:
            P.loc[g.index, "calib_used"] = True
            continue
        cal = lab.iloc[:k]
        after = g.index[g.order > cal.order.max()]
        for c in VA:
            b = (cal[f"d_{c}"] - cal[f"pred_d_{c}"]).mean()
            if np.isfinite(b):
                P.loc[after, f"pred_d_{c}"] += b
                P.loc[after, f"pred_hid_{c}"] = np.clip(P.loc[after, f"pred_vis_{c}"] + P.loc[after, f"pred_d_{c}"], -1, 1)
        P.loc[g.index.difference(after), "calib_used"] = True
    return P


# ---------------------------------------------------------------- main entry
def evaluate_method(P: pd.DataFrame, n_boot: int = 1000, calib_k: tuple[int, ...] = (0,)) -> dict:
    P = add_fold_thresholds(P)
    res = {}
    for k in calib_k:
        Q = personal_calibration(P, k) if k else P
        test = Q[(Q.split == "test")]
        if k:
            test = test[~test.calib_used]
        tag = "" if k == 0 else f"calib{k}/"
        for sname, sub in subsets(test).items():
            if len(sub):
                res[f"{tag}{sname}"] = metrics_for(sub)
    test = P[P.split == "test"]
    ci = {}
    for c in VA:
        m = test[f"hid_{c}"].notna()
        if m.sum() > 10 and test.loc[m, "group_id"].nunique() > 1:
            ci[f"hid_ccc_{c}"] = pair_bootstrap(test[m], lambda d, c=c: ccc(d[f"hid_{c}"], d[f"pred_hid_{c}"]), "group_id", n_boot)
    for name, c in INC:
        g = test[test[name].notna()]
        if len(g) > 10 and f"pred_d_{c}" in g and g[f"pred_d_{c}"].notna().any() and g.group_id.nunique() > 1:
            ci[f"{name}_auprc"] = pair_bootstrap(g, lambda d, c=c, name=name: binary_scores(d[name], inc_score(d, c)).get("auprc", np.nan), "group_id", n_boot)
    res["ci95"] = ci
    return res


def summary_table(result: dict, subset: str = "all") -> str:
    cols = ["vis_ccc_valence", "vis_ccc_arousal", "hid_ccc_valence", "hid_ccc_arousal", "d_ccc_valence",
            "I_val_auprc", "I_val_auroc", "I_val_f1", "I_val_ws_auroc", "I_val_prevalence", "I_aro_auprc", "I_aro_auroc"]
    lines = [f"subset = {subset}", "", "| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for m, res in result.items():
        r = res.get(subset, {})
        lines.append(f"| {m} | " + " | ".join(f"{r.get(c, float('nan')):.3f}" for c in cols) + " |")
    return "\n".join(lines)
