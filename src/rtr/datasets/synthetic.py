"""Synthetic dataset with a planted incongruence signal (CPU smoke tests and server sanity checks).

Each subject has sequences of units. Visible VA is a function of the 'audio' / 'face' features; the hidden residual
Δ is a function of 'rppg' and the 'text' features plus subject-level bias, so a model that disentangles the two
components should beat observer-only baselines. Some hidden labels are masked to mimic partial self-report.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..features.store import FeatureStore
from .base import finalize

DIMS = {"audio": 12, "text": 10, "text_ctx": 6, "face": 8, "rppg": 6}


def make(root: Path, n_groups: int = 6, subj_per_group: int = 2, T: int = 40, hid_frac: float = 0.6, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows, feats = [], {m: [] for m in DIMS}
    W = {m: rng.normal(size=(d, 2)) / np.sqrt(d) for m, d in DIMS.items()}
    for g in range(n_groups):
        for s in range(subj_per_group):
            sid = f"G{g}S{s}"
            bias = rng.normal(0, 0.15, 2)
            X = {m: rng.normal(size=(T, d)).astype(np.float32) for m, d in DIMS.items()}
            vis = np.tanh(X["audio"] @ W["audio"] + 0.5 * X["face"] @ W["face"]) * 0.6
            delta = np.tanh(X["rppg"] @ W["rppg"] + 0.7 * X["text"] @ W["text"]) * 0.6 + bias
            hid = np.clip(vis + delta, -1, 1)
            miss_text = rng.random(T) < 0.2
            X["text"][miss_text] = np.nan
            has_h = rng.random(T) < hid_frac
            for t in range(T):
                rows.append({"unit_id": f"{sid}_{t:03d}", "seq_id": sid, "subject_id": sid, "group_id": f"G{g}",
                             "order": t, "start": 5.0 * t, "end": 5.0 * (t + 1), "role": "window",
                             "transcript": None if miss_text[t] else f"utterance {t} of {sid}",
                             "vis_valence": vis[t, 0], "vis_arousal": vis[t, 1],
                             "hid_valence": hid[t, 0] if has_h[t] else np.nan,
                             "hid_arousal": hid[t, 1] if has_h[t] else np.nan})
            for m in DIMS:
                feats[m].append(X[m])
    units = finalize(pd.DataFrame(rows), "synthetic")
    store = FeatureStore(Path(root) / "synthetic" / "features")
    store.init(units.unit_id.tolist())
    for m in DIMS:
        store.save(m, np.concatenate(feats[m]))
    n = len(units)
    has_text = np.isfinite(np.concatenate(feats["text"])).all(1).astype(np.float32)
    store.save_quality({"has_audio": np.ones(n, np.float32), "has_text": has_text, "q_noise": rng.random(n).astype(np.float32)})
    (Path(root) / "synthetic").mkdir(parents=True, exist_ok=True)
    units.to_csv(Path(root) / "synthetic" / "units.csv", index=False)
    return units, store


CONFIG = {
    "name": "synthetic", "scale": [-1, 1], "emotions": [],
    "cv": {"strategy": "group", "n_folds": 3, "inner_val_groups": 1},
    "features": {"streams": {"s1": ["text", "audio"], "s2": ["face", "rppg"]}, "context": ["text_ctx"]},
}
