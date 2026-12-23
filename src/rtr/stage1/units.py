"""Dataset-agnostic Stage-1 sequences built from the unified unit table + feature store.

Labels are on the normalized [-1, 1] scale. Any label may be missing (IEMOCAP: hidden only for 2,410 of 10,039 turns;
Werewolf-XL: hidden VA pending; SEND: valence only), so every target carries an element-wise mask and losses /
metrics only use observed entries.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from ..features.store import FeatureStore
from .dataset import causal_normalize

VA = ["valence", "arousal"]


def add_targets(units: pd.DataFrame, delta: float) -> pd.DataFrame:
    """Δ = hidden - visible and binary incongruence I = |Δ| >= δ (NaN where either side is missing)."""
    u = units.copy()
    for c in VA:
        u[f"d_{c}"] = u[f"hid_{c}"] - u[f"vis_{c}"]
    for name, c in (("I_val", "valence"), ("I_aro", "arousal")):
        d = u[f"d_{c}"]
        u[name] = np.where(d.notna(), (d.abs() >= delta - 1e-9).astype(float), np.nan)
    u.attrs["delta"] = delta
    return u


def emotion_cols(units: pd.DataFrame, emotions: list[str]) -> tuple[list[str], list[str]]:
    vis = [f"vis_emo_{e}" for e in emotions if f"vis_emo_{e}" in units]
    hid = [f"hid_emo_{e}" for e in emotions if f"hid_emo_{e}" in units]
    return vis, hid


@dataclass
class Seq:
    seq_id: str
    group: str
    subject: str
    feats: dict[str, np.ndarray]           # modality -> (T, D) raw, NaN = missing
    quality: np.ndarray                     # (T, Q)
    labels: pd.DataFrame                    # unit rows (T)
    norm: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def T(self) -> int:
        return len(self.labels)


def build_seqs(units: pd.DataFrame, store: FeatureStore, mods: list[str]) -> list[Seq]:
    units = units.sort_values(["seq_id", "order"]).reset_index(drop=True)
    feats, q, _ = store.aligned(units, mods)
    out = []
    for sid, idx in units.groupby("seq_id", sort=True).indices.items():
        lab = units.iloc[idx].reset_index(drop=True)
        out.append(Seq(str(sid), str(lab.group_id.iloc[0]), str(lab.subject_id.iloc[0]),
                       {m: f[idx] for m, f in feats.items()}, q[idx], lab))
    return out


def fit_prior(train: list[Seq]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    prior = {}
    for m in train[0].feats:
        X = np.concatenate([s.feats[m] for s in train])
        X = X[np.isfinite(X).all(1)]
        if len(X) == 0:
            d = train[0].feats[m].shape[1]
            prior[m] = (np.zeros(d), np.ones(d))
        else:
            prior[m] = (X.mean(0), X.var(0) + 1e-6)
    return prior


def apply_norm(seqs: list[Seq], prior, n0: float, causal: bool = True) -> None:
    """causal=True: per-sequence running statistics shrunk to the training prior (personal baseline, past only).
    causal=False (ablation): global training-fold z-score only."""
    for s in seqs:
        if causal:
            s.norm = {m: causal_normalize(s.feats[m], *prior[m], n0) for m in s.feats}
        else:
            s.norm = {}
            for m, x in s.feats.items():
                mu, var = prior[m]
                z = np.clip((np.nan_to_num(x) - mu) / np.sqrt(var), -5, 5)
                z[~np.isfinite(x).all(1)] = 0.0
                s.norm[m] = z.astype(np.float32)


def to_tensors(seqs: list[Seq], emotions: list[str] | None = None, device=None) -> dict[str, torch.Tensor]:
    B, T = len(seqs), max(s.T for s in seqs)
    emotions = emotions or []

    def pad(arrs, dim, fill=0.0):
        out = np.full((B, T, dim), fill, dtype=np.float32)
        for i, a in enumerate(arrs):
            out[i, : len(a)] = np.asarray(a, dtype=np.float32).reshape(len(a), dim)
        return torch.from_numpy(out)

    def lab(cols):
        if not cols:
            return torch.zeros(B, T, 0), torch.zeros(B, T, 0, dtype=torch.bool)
        y = pad([s.labels.reindex(columns=cols).to_numpy(dtype=np.float32) for s in seqs], len(cols), np.nan)
        m = torch.isfinite(y)
        return torch.nan_to_num(y, nan=0.0), m

    b = {"valid": pad([np.ones(s.T) for s in seqs], 1)[..., 0].bool()}
    for m in seqs[0].norm:
        b[f"x_{m}"] = pad([s.norm[m] for s in seqs], seqs[0].norm[m].shape[1])
        b[f"m_{m}"] = pad([np.isfinite(s.feats[m]).all(1) for s in seqs], 1)[..., 0].bool()
    b["quality"] = pad([s.quality for s in seqs], seqs[0].quality.shape[1])
    b["y_vis"], b["mk_vis"] = lab([f"vis_{c}" for c in VA])
    b["y_hid"], b["mk_hid"] = lab([f"hid_{c}" for c in VA])
    b["y_d"], b["mk_d"] = lab([f"d_{c}" for c in VA])
    b["y_par"], b["mk_par"] = lab([f"par_{c}" for c in VA])
    b["y_vis_emo"], b["mk_vis_emo"] = lab([f"vis_emo_{e}" for e in emotions])
    b["y_hid_emo"], b["mk_hid_emo"] = lab([f"hid_emo_{e}" for e in emotions])
    I, mI = lab(["I_val", "I_aro"])
    b["I"], b["mk_I"] = I, mI
    for k in ("mk_vis", "mk_hid", "mk_d", "mk_par", "mk_vis_emo", "mk_hid_emo", "mk_I"):
        b[k] = b[k] & b["valid"][..., None]
    if device is not None:
        b = {k: v.to(device) for k, v in b.items()}
    return b
