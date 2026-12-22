"""Two-speaker diarization without gated models.

VAD regions (from asr.json) -> 1.5 s sliding segments -> WavLM x-vector embeddings ->
centering + L2 norm + KMeans(k=2) -> 0.1 s grid majority vote -> mode smoothing -> speaker turns.
Overlapped speech is not modeled (each grid cell gets one speaker).
Output speakers are anonymous (spk0/spk1); mapping to participants is done in speaker_map.py.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..config import ALL_PAIRS, Paths, pair_name
from .asr import load_asr
from .io import SR, load16k


def make_segments(regions, seg_len: float, hop: float, min_region: float) -> list[tuple[float, float]]:
    segs = []
    for s, e in regions:
        L = e - s
        if L < min_region:
            continue
        if L <= seg_len:
            segs.append((s, e))
            continue
        t = s
        while t + seg_len < e:
            segs.append((t, t + seg_len))
            t += hop
        segs.append((e - seg_len, e))
    return segs


_MODEL_CACHE: dict = {}


def _xvector(model_name: str):
    if model_name not in _MODEL_CACHE:
        from transformers import AutoFeatureExtractor, WavLMForXVector

        _MODEL_CACHE.clear()
        _MODEL_CACHE[model_name] = (AutoFeatureExtractor.from_pretrained(model_name),
                                    WavLMForXVector.from_pretrained(model_name).eval())
    return _MODEL_CACHE[model_name]


def embed_segments(audio: np.ndarray, segs, model_name: str, batch: int = 8) -> np.ndarray:
    import torch

    fe, model = _xvector(model_name)
    embs = []
    with torch.inference_mode():
        for i in range(0, len(segs), batch):
            chunk = [audio[int(s * SR):int(e * SR)] for s, e in segs[i:i + batch]]
            inp = fe(chunk, sampling_rate=SR, return_tensors="pt", padding=True, return_attention_mask=True)
            embs.append(model(**inp).embeddings.cpu().numpy())
    return np.concatenate(embs) if embs else np.zeros((0, 512), dtype=np.float32)


def cluster2(emb: np.ndarray, seed: int = 0) -> tuple[np.ndarray, dict]:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    x = emb - emb.mean(0, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
    km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(x)
    lab = km.labels_
    diag = {"balance": float(min(lab.mean(), 1 - lab.mean())),
            "silhouette": float(silhouette_score(x, lab, metric="cosine")) if len(set(lab)) > 1 else 0.0}
    return lab, diag


def segments_to_grid(segs, labels, duration: float, grid: float, smooth: int) -> np.ndarray:
    n = int(np.ceil(duration / grid))
    votes = np.zeros((n, 2))
    for (s, e), l in zip(segs, labels):
        votes[int(s / grid):int(np.ceil(e / grid)), l] += 1
    g = np.where(votes.sum(1) > 0, votes.argmax(1), -1)
    if smooth > 1:  # mode filter over speech cells only
        h = smooth // 2
        sm = g.copy()
        for i in np.where(g >= 0)[0]:
            w = g[max(0, i - h):i + h + 1]
            w = w[w >= 0]
            sm[i] = np.bincount(w, minlength=2).argmax()
        g = sm
    return g


def grid_to_turns(g: np.ndarray, grid: float) -> pd.DataFrame:
    rows, start = [], 0
    for i in range(1, len(g) + 1):
        if i == len(g) or g[i] != g[start]:
            if g[start] >= 0:
                rows.append((start * grid, i * grid, int(g[start])))
            start = i
    return pd.DataFrame(rows, columns=["start", "end", "spk"])


def run_diarization(paths: Paths, cfg: dict, pairs=None, overwrite: bool = False) -> None:
    d = cfg["diarization"]
    paths.diar.mkdir(parents=True, exist_ok=True)
    summary = []
    for pair in pairs or ALL_PAIRS:
        name = pair_name(pair)
        out = paths.diar / f"{name}.grid.npy"
        if out.exists() and not overwrite:
            continue
        asr = load_asr(paths, pair)
        audio = load16k(paths, pair)
        segs = make_segments(asr["vad"], d["seg_len"], d["seg_hop"], d["min_region"])
        print(f"[diar] {name}: {len(segs)} segments")
        emb = embed_segments(audio, segs, d["embed_model"])
        lab, diag = cluster2(emb, cfg["train"]["seed"])
        g = segments_to_grid(segs, lab, len(audio) / SR, d["grid"], d["smooth"])
        np.save(out, g.astype(np.int8))
        grid_to_turns(g, d["grid"]).to_csv(paths.diar / f"{name}.turns.csv", index=False)
        diag.update(pair=name, speech_sec=float((g >= 0).sum() * d["grid"]),
                    spk0_share=float((g == 0).sum() / max((g >= 0).sum(), 1)))
        (paths.diar / f"{name}.diag.json").write_text(json.dumps(diag, indent=1))
        summary.append(diag)
        print("   ", diag)


def load_grid(paths: Paths, pair) -> np.ndarray:
    return np.load(paths.diar / f"{pair_name(pair)}.grid.npy")
