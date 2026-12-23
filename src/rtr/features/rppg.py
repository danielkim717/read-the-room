"""Remote photoplethysmography (rPPG) from a facial RGB trace: POS (Wang et al., IEEE TBME 2017) + spectral features.

rgb_trace(): per-frame mean RGB of a skin ROI (central part of the detected face box).
pos(): pulse signal by plane-orthogonal-to-skin projection with overlap-add (window 1.6 s).
rppg_features(): HR, spectral SNR, band powers, pulse amplitude -> fixed-size vector (FEATURE_NAMES).
All functions are causal in the sense that the caller passes only past + current frames.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, welch

FEATURE_NAMES = ["hr_bpm_norm", "snr_db_norm", "peak_prob", "amp_log", "lf_ratio", "hf_ratio"] + [f"band{i}" for i in range(8)]
LO_HZ, HI_HZ = 0.7, 3.0


def pos(rgb: np.ndarray, fs: float, win_sec: float = 1.6) -> np.ndarray:
    """rgb: (N, 3) mean skin colour per frame. Returns pulse signal (N,)."""
    n = len(rgb)
    L = max(int(round(win_sec * fs)), 2)
    H = np.zeros(n)
    P = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    for t in range(0, n - L + 1):
        C = rgb[t:t + L].T
        mu = C.mean(1, keepdims=True)
        if np.any(mu <= 0):
            continue
        Cn = C / mu
        S = P @ Cn
        sd1 = S[1].std()
        h = S[0] + (S[0].std() / sd1 if sd1 > 0 else 0.0) * S[1]
        H[t:t + L] += h - h.mean()
    return H


def bandpass(x: np.ndarray, fs: float) -> np.ndarray:
    if len(x) < 3 * int(fs) or fs <= 2 * HI_HZ:
        return x - x.mean()
    b, a = butter(3, [LO_HZ / (fs / 2), HI_HZ / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def rppg_features(rgb: np.ndarray, fs: float, min_sec: float = 6.0) -> tuple[np.ndarray, float]:
    """Returns (features, snr_db). NaN features when the trace is too short or invalid."""
    nanv = np.full(len(FEATURE_NAMES), np.nan, np.float32)
    rgb = rgb[np.isfinite(rgb).all(1)]
    if len(rgb) < min_sec * fs:
        return nanv, float("nan")
    s = bandpass(pos(rgb, fs), fs)
    f, p = welch(s, fs=fs, nperseg=min(len(s), int(fs * 8)), nfft=max(1024, int(fs * 16)))
    band = (f >= LO_HZ) & (f <= HI_HZ)
    if band.sum() < 4 or p[band].sum() <= 0:
        return nanv, float("nan")
    fb, pb = f[band], p[band]
    k = int(np.argmax(pb))
    hr = fb[k] * 60
    near = np.abs(fb - fb[k]) <= 0.1
    harm = np.abs(fb - 2 * fb[k]) <= 0.1
    sig = pb[near].sum() + pb[harm].sum()
    snr = 10 * np.log10(sig / max(pb.sum() - sig, 1e-12))
    edges = np.linspace(LO_HZ, HI_HZ, 9)
    bands = np.array([pb[(fb >= a) & (fb < b)].sum() for a, b in zip(edges[:-1], edges[1:])]) / pb.sum()
    lf = pb[fb < 1.2].sum() / pb.sum()
    hf = pb[fb > 2.0].sum() / pb.sum()
    feats = np.array([(hr - 75) / 25, snr / 10, pb[k] / pb.sum(), np.log(s.std() + 1e-8), lf, hf, *bands], np.float32)
    return feats, float(snr)


def skin_roi(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Central forehead+cheek region of a face box (x, y, w, h)."""
    x, y, w, h = box
    return x + int(0.2 * w), y + int(0.15 * h), int(0.6 * w), int(0.6 * h)
