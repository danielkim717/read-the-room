"""Stage-1 sequences: one sequence per participant session (5 s windows), causal preprocessing only."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from ..config import EMOTIONS, VA, Paths, pair_of
from ..features.extract import load_pair_features

QUALITY = ["speech_self", "speech_partner", "nwords_self", "asr_conf_self", "snr", "has_audio", "has_text"]


@dataclass
class Session:
    pid: int
    pair: int
    feats: dict[str, np.ndarray]          # modality -> (T, D) raw (NaN = missing)
    quality: np.ndarray                    # (T, Q)
    labels: pd.DataFrame                   # window table rows for this pid (T rows)
    norm: dict[str, np.ndarray] = field(default_factory=dict)  # modality -> (T, D) normalized, 0 where missing

    @property
    def T(self) -> int:
        return len(self.labels)


def build_sessions(paths: Paths, W: pd.DataFrame, spk_map: dict[int, int], use_partner: bool = True) -> list[Session]:
    sessions, cache = [], {}
    for pid, lab in W.groupby("pid"):
        pair = pair_of(int(pid))
        if pair not in cache:
            cache[pair] = load_pair_features(paths, pair)
        F = cache[pair]
        k = lab["win"].to_numpy()
        k = np.minimum(k, F["audio"].shape[0] - 1)
        j = spk_map[int(pid)]
        o = 1 - j
        feats = {"audio": F["audio"][k, j], "text": F["text"][k, j]}
        if use_partner:
            feats["audio_p"] = F["audio"][k, o]
            feats["text_p"] = F["text"][k, o]
        q = np.stack([
            F["speech_sec"][k, j] / 5.0,
            F["speech_sec"][k, o] / 5.0,
            np.log1p(F["n_words"][k, j]),
            np.nan_to_num(F["asr_conf"][k, j], nan=0.0),
            np.nan_to_num(F["snr"][k], nan=0.0) / 20.0,
            np.isfinite(feats["audio"]).all(1).astype(np.float32),
            np.isfinite(feats["text"]).all(1).astype(np.float32),
        ], axis=1).astype(np.float32)
        sessions.append(Session(int(pid), int(lab["pair"].iloc[0]), feats, q, lab.reset_index(drop=True)))
    return sessions


def fit_prior(train: list[Session]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    prior = {}
    for m in train[0].feats:
        X = np.concatenate([s.feats[m] for s in train])
        X = X[np.isfinite(X).all(1)]
        prior[m] = (X.mean(0), X.var(0) + 1e-6)
    return prior


def causal_normalize(x: np.ndarray, mu_g: np.ndarray, var_g: np.ndarray, n0: float) -> np.ndarray:
    """z_t = (x_t - mu_t)/sd_t with stats from windows < t only, shrunk toward a global prior."""
    present = np.isfinite(x).all(1)
    xz = np.where(present[:, None], x, 0.0)
    cnt = np.concatenate([[0], np.cumsum(present)[:-1]])[:, None]
    s1 = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(xz, 0)[:-1]])
    s2 = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(xz ** 2, 0)[:-1]])
    mu = (n0 * mu_g + s1) / (n0 + cnt)
    ex2 = (n0 * (var_g + mu_g ** 2) + s2) / (n0 + cnt)
    sd = np.sqrt(np.maximum(ex2 - mu ** 2, 1e-6))
    z = (xz - mu) / sd
    z = np.clip(z, -5, 5)
    z[~present] = 0.0
    return z.astype(np.float32)


def apply_norm(sessions: list[Session], prior, n0: float) -> None:
    for s in sessions:
        s.norm = {m: causal_normalize(s.feats[m], *prior[m], n0) for m in s.feats}


def to_tensors(sessions: list[Session]) -> dict[str, torch.Tensor]:
    """Pad sessions into a batch: (B, T, ...)."""
    B, T = len(sessions), max(s.T for s in sessions)

    def pad(arrs, dim, fill=0.0):
        out = np.full((B, T, dim), fill, dtype=np.float32)
        for i, a in enumerate(arrs):
            out[i, : len(a)] = a.reshape(len(a), dim)
        return torch.from_numpy(out)

    batch = {"valid": pad([np.ones(s.T) for s in sessions], 1)[..., 0].bool()}
    for m in sessions[0].norm:
        batch[f"x_{m}"] = pad([s.norm[m] for s in sessions], sessions[0].norm[m].shape[1])
        batch[f"m_{m}"] = pad([np.isfinite(s.feats[m]).all(1) for s in sessions], 1)[..., 0].bool()
    batch["quality"] = pad([s.quality for s in sessions], sessions[0].quality.shape[1])
    L = lambda cols: pad([s.labels[cols].to_numpy(dtype=np.float32) for s in sessions], len(cols))  # noqa: E731
    batch["y_vis_va"] = L([f"vis_{c}" for c in VA])
    batch["y_vis_emo"] = L([f"vis_{c}" for c in EMOTIONS])
    batch["y_hid_va"] = L([f"hid_{c}" for c in VA])
    batch["y_hid_emo"] = L([f"hid_{c}" for c in EMOTIONS])
    batch["y_d_va"] = L([f"d_{c}" for c in VA])
    batch["I_val"] = L(["I_val"])[..., 0]
    return batch
