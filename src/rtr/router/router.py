"""Stage 2: Uncertainty-Calibrated Congruence Router.

Per unit, from Stage-1 predictions (normalized VA, Δ̂ = hidden - visible, σ, stream reliabilities u_s):

  incongruence score (`score`)
    raw     : ||Δ̂||_∞ = max_c |Δ̂_c|
    lcb     : max_c (|Δ̂_c| - k σ_c)                      lower confidence bound (ours, default)
    figure  : ||Δ̂||_2 · Π_s (1 - unc_s), unc_s = 1 - u_s  over present streams (the formula in the framework figure)
  noise gate (`gate`)  -> route NOISE (fallback, Path A without emotion claims)
    none | reliability : max_s u_s < θ_u | sigma : mean_c σ_c > θ_σ | both
  decision
    route = B if score >= τ else A (after the gate)

Thresholds are fitted on each fold's inner-validation split only:
  τ  'f1'        : maximize F1 of B vs ground-truth incongruence
     'conformal' : split-conformal / Neyman-Pearson bound — τ = the ceil((n+1)(1-α))/n quantile of the scores of
                   congruent validation units, so P(route B | congruent) <= α for exchangeable data
  θ  coverage    : keep the `coverage` fraction of validation units with the best reliability (rest -> NOISE)
Route probability: isotonic regression of the ground truth on the score (validation) -> route_prob.
Cues for Stage 3: incongruence type (valence / arousal / both), direction of the hidden state relative to the visible
one, and the short-term trend of Δ̂_valence (slope over the previous `trend_k` units of the same sequence, causal).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

VA = ["valence", "arousal"]


@dataclass
class RouterConfig:
    score: str = "lcb"
    k_sigma: float = 1.0
    gate: str = "reliability"
    tau_rule: str = "conformal"        # conformal | f1
    alpha: float = 0.1                 # target false Path-B rate on congruent units
    coverage: float = 0.9              # fraction of units routed (non-NOISE) on validation
    delta_norm: float = 0.5            # δ used for per-dimension type / cues
    trend_k: int = 6
    extra: dict = field(default_factory=dict)


def _u_cols(P: pd.DataFrame) -> list[str]:
    return [c for c in P.columns if c.startswith("u_s")]


def incongruence_score(P: pd.DataFrame, cfg: RouterConfig) -> np.ndarray:
    d = np.stack([P[f"pred_d_{c}"].to_numpy(float) for c in VA], 1)
    has_sig = all(f"sigma_d_{c}" in P and P[f"sigma_d_{c}"].notna().any() for c in VA)
    sig = np.stack([P[f"sigma_d_{c}"].to_numpy(float) for c in VA], 1) if has_sig else np.zeros_like(d)
    finite = np.isfinite(d)
    if cfg.score == "raw":
        s = np.nanmax(np.where(finite, np.abs(d), -np.inf), 1)
    elif cfg.score == "lcb":
        s = np.nanmax(np.where(finite, np.abs(d) - cfg.k_sigma * np.nan_to_num(sig), -np.inf), 1)
    elif cfg.score == "figure":
        u = P[_u_cols(P)].to_numpy(float) if _u_cols(P) else np.ones((len(P), 1))
        present = u > 1e-2
        prod = np.where(present, u, 1.0).prod(1)  # Π (1 - unc_s) = Π u_s over present streams
        s = np.sqrt(np.nansum(np.where(finite, d, 0.0) ** 2, 1)) * prod
    else:
        raise ValueError(cfg.score)
    return np.where(np.isfinite(s), s, np.nan)


def reliability(P: pd.DataFrame, cfg: RouterConfig) -> np.ndarray:
    """Higher = more trustworthy. reliability: max_s u_s; sigma: -mean σ; both: product of their ranks."""
    u = P[_u_cols(P)].to_numpy(float).max(1) if _u_cols(P) else np.ones(len(P))
    has_sig = all(f"sigma_d_{c}" in P for c in VA)
    neg_sig = -np.nanmean(np.stack([P[f"sigma_d_{c}"].to_numpy(float) for c in VA], 1), 1) if has_sig else np.zeros(len(P))
    if cfg.gate == "sigma":
        return neg_sig
    if cfg.gate == "both":
        r1 = pd.Series(u).rank(pct=True).to_numpy()
        r2 = pd.Series(neg_sig).rank(pct=True).to_numpy()
        return r1 * r2
    return u


def gt_route(P: pd.DataFrame) -> np.ndarray:
    """B if incongruent in any labeled dimension, A if all labeled dims congruent, NaN if unlabeled."""
    I = P[["I_val", "I_aro"]].to_numpy(float)
    anyl = np.isfinite(I).any(1)
    pos = np.nanmax(np.where(np.isfinite(I), I, -1), 1) > 0.5
    return np.where(anyl, np.where(pos, 1.0, 0.0), np.nan)


@dataclass
class Fitted:
    tau: float
    theta: float
    iso_x: np.ndarray
    iso_y: np.ndarray


def conformal_tau(neg_scores: np.ndarray, alpha: float) -> float:
    s = np.sort(neg_scores[np.isfinite(neg_scores)])
    n = len(s)
    if n == 0:
        return np.inf
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(s[min(k, n) - 1]) + 1e-9 if k <= n else float(s[-1]) + 1e-9


def f1_tau(y: np.ndarray, s: np.ndarray) -> float:
    from ..utils.metrics import best_f1_threshold

    m = np.isfinite(y) & np.isfinite(s)
    return best_f1_threshold(y[m], s[m]) if m.sum() else np.inf


def fit(val: pd.DataFrame, cfg: RouterConfig) -> Fitted:
    from sklearn.isotonic import IsotonicRegression

    s, y, r = incongruence_score(val, cfg), gt_route(val), reliability(val, cfg)
    theta = -np.inf if cfg.gate == "none" else float(np.nanquantile(r, 1 - cfg.coverage))
    keep = r >= theta
    m = keep & np.isfinite(y) & np.isfinite(s)
    tau = conformal_tau(s[m & (y == 0)], cfg.alpha) if cfg.tau_rule == "conformal" else f1_tau(y[m], s[m])
    if m.sum() >= 5 and len(np.unique(y[m])) == 2:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s[m], y[m])
        xs = np.linspace(np.nanmin(s[m]), np.nanmax(s[m]), 64)
        return Fitted(tau, theta, xs, iso.predict(xs))
    return Fitted(tau, theta, np.array([0.0, 1.0]), np.array([np.nanmean(y[m]) if m.any() else 0.5] * 2))


def apply(P: pd.DataFrame, f: Fitted, cfg: RouterConfig) -> pd.DataFrame:
    P = P.copy()
    s, r = incongruence_score(P, cfg), reliability(P, cfg)
    P["score"], P["rel"] = s, r
    route = np.where(s >= f.tau, "B", "A").astype(object)
    route[~np.isfinite(s)] = "NOISE"
    if cfg.gate != "none":
        route[r < f.theta] = "NOISE"
    P["route"] = route
    P["route_prob"] = np.interp(np.nan_to_num(s, nan=-1e9), f.iso_x, f.iso_y)
    P["gt_route"] = pd.Series(gt_route(P), index=P.index).map({1.0: "B", 0.0: "A"})
    add_cues(P, cfg)
    return P


def add_cues(P: pd.DataFrame, cfg: RouterConfig) -> None:
    dv, da = P.pred_d_valence.to_numpy(float), P.pred_d_arousal.to_numpy(float)
    half = cfg.delta_norm / 2
    big_v, big_a = np.abs(dv) >= half, np.abs(da) >= half
    t = np.where(big_v & big_a, "both", np.where(big_v, "valence", np.where(big_a, "arousal", "")))
    P["inc_type"] = np.where(P.route == "B", t, "")
    P["cue_valence"] = np.where(big_v, np.where(dv < 0, "hidden_more_negative", "hidden_more_positive"), "")
    P["cue_arousal"] = np.where(big_a, np.where(da > 0, "hidden_more_aroused", "hidden_less_aroused"), "")
    trend = np.full(len(P), np.nan)
    order = P.sort_values(["seq_id", "order"]).index
    for _, idx in P.loc[order].groupby("seq_id").groups.items():
        x = P.loc[idx, "pred_d_valence"].to_numpy(float)
        for j in range(len(x)):
            w = x[max(0, j - cfg.trend_k + 1): j + 1]
            w = w[np.isfinite(w)]
            if len(w) >= 3:
                trend[P.index.get_loc(idx[j])] = np.polyfit(np.arange(len(w)), w, 1)[0]
    P["trend_valence"] = trend


def route_predictions(P: pd.DataFrame, cfg: RouterConfig) -> pd.DataFrame:
    """Fit per fold on its val split, apply to its test split. Returns test rows with route fields."""
    out = []
    for _, g in P.groupby("fold"):
        f = fit(g[g.split == "val"], cfg)
        r = apply(g[g.split == "test"], f, cfg)
        r["tau"], r["theta"] = f.tau, f.theta
        out.append(r)
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- metrics
def route_metrics(R: pd.DataFrame) -> dict:
    lab = R[R.gt_route.notna()]
    cov = lab.route != "NOISE"
    routed = lab[cov]
    y, yhat = (routed.gt_route == "B").to_numpy(), (routed.route == "B").to_numpy()
    tp, fp = int((y & yhat).sum()), int((~y & yhat).sum())
    fn, tn = int((y & ~yhat).sum()), int((~y & ~yhat).sum())
    out = {
        "n_labeled": int(len(lab)), "coverage": float(cov.mean()) if len(lab) else np.nan,
        "accuracy": float((y == yhat).mean()) if len(routed) else np.nan,
        "false_B_rate": fp / max(fp + tn, 1), "B_recall": tp / max(tp + fn, 1),
        "B_precision": tp / max(tp + fp, 1), "prevalence_B": float(y.mean()) if len(y) else np.nan,
        "share_B": float((R.route == "B").mean()), "share_noise": float((R.route == "NOISE").mean()),
    }
    out["F1_B"] = 2 * out["B_precision"] * out["B_recall"] / max(out["B_precision"] + out["B_recall"], 1e-9)
    out["balanced_acc"] = 0.5 * (out["B_recall"] + (1 - out["false_B_rate"]))
    out.update(risk_coverage(lab))
    out["ece"] = ece(lab)
    return out


def risk_coverage(lab: pd.DataFrame, n: int = 20) -> dict:
    """Selective routing: misroute risk vs coverage when abstaining on the least reliable units (AURC, lower = better)."""
    if not len(lab):
        return {"aurc": np.nan}
    order = np.argsort(-lab.rel.to_numpy(float))
    wrong = ((lab.route.replace("NOISE", "A") == "B") != (lab.gt_route == "B")).to_numpy()[order]
    risks = np.cumsum(wrong) / np.arange(1, len(wrong) + 1)
    covs = np.arange(1, len(wrong) + 1) / len(wrong)
    pick = np.linspace(0, len(wrong) - 1, n).astype(int)
    return {"aurc": float(np.trapezoid(risks, covs)) if hasattr(np, "trapezoid") else float(np.trapz(risks, covs)),
            "risk_at_cov": {f"{covs[i]:.2f}": float(risks[i]) for i in pick}}


def ece(lab: pd.DataFrame, bins: int = 10) -> float:
    if not len(lab):
        return np.nan
    p, y = lab.route_prob.to_numpy(float), (lab.gt_route == "B").to_numpy(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b if b < 1 else p <= b)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)
