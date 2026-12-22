"""Per-window, per-diarized-speaker features (mapping-independent).

For each pair and each 5 s window k (audio [5k, 5k+5)) and each speaker j in {spk0, spk1}:
  audio : WavLM (frozen) layer-averaged frames restricted to cells where diarization says j -> mean ‖ std
  text  : words (midpoint in window, speaker j) -> emotion-DistilRoBERTa mean-pooled hidden ‖ 7 emotion logits
  quality: speech seconds, number of words, mean word probability, window SNR estimate
Missing (speech < min_speech_sec / no words) -> NaN rows; masks are derived downstream.
"""
from __future__ import annotations

import numpy as np

from ..audio.asr import load_asr
from ..audio.diarize import load_grid
from ..audio.io import SR, load16k
from ..config import ALL_PAIRS, Paths, pair_name

FRAME = 0.02  # WavLM frame stride (s)


def wavlm_frames(audio: np.ndarray, model_name: str, layers, chunk_sec: float) -> np.ndarray:
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel

    fe = AutoFeatureExtractor.from_pretrained(model_name)
    model = WavLMModel.from_pretrained(model_name).eval()
    step = int(chunk_sec * SR)
    out = []
    with torch.inference_mode():
        for i in range(0, len(audio), step):
            x = audio[i:i + step]
            if len(x) < SR * 0.1:
                break
            inp = fe(x, sampling_rate=SR, return_tensors="pt")
            hs = model(**inp, output_hidden_states=True).hidden_states
            h = torch.stack([hs[l] for l in layers]).mean(0)[0]  # (T, D)
            # pad/trim so each chunk contributes exactly len(x)/FRAME frames
            n = int(round(len(x) / SR / FRAME))
            if h.shape[0] < n:
                h = torch.cat([h, h[-1:].repeat(n - h.shape[0], 1)])
            out.append(h[:n].numpy())
    return np.concatenate(out).astype(np.float32)


class TextEncoder:
    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        self.dim = self.model.config.hidden_size + self.model.config.num_labels

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = np.full((len(texts), self.dim), np.nan, dtype=np.float32)
        idx = [i for i, t in enumerate(texts) if t.strip()]
        torch = self.torch
        with torch.inference_mode():
            for b in range(0, len(idx), 32):
                ii = idx[b:b + 32]
                enc = self.tok([texts[i] for i in ii], return_tensors="pt", padding=True, truncation=True, max_length=64)
                o = self.model(**enc, output_hidden_states=True)
                h = o.hidden_states[-1]
                m = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (h * m).sum(1) / m.sum(1)
                out[ii] = torch.cat([pooled, o.logits], dim=1).numpy()
        return out


def window_snr(audio: np.ndarray, grid: np.ndarray, grid_sec: float, nwin: int, win_sec: float) -> np.ndarray:
    """Speech RMS vs non-speech RMS (dB) within each window; NaN if either part is empty."""
    per = int(round(grid_sec * SR))
    n = min(len(grid), len(audio) // per)
    rms = np.sqrt((audio[: n * per].reshape(n, per) ** 2).mean(1) + 1e-12)
    g = grid[:n]
    cells = int(round(win_sec / grid_sec))
    snr = np.full(nwin, np.nan, dtype=np.float32)
    for k in range(nwin):
        r, gg = rms[k * cells:(k + 1) * cells], g[k * cells:(k + 1) * cells]
        if (gg >= 0).any() and (gg < 0).any():
            snr[k] = 20 * np.log10(r[gg >= 0].mean() / r[gg < 0].mean())
    return snr


def extract_pair(paths: Paths, cfg: dict, pair, text_enc: TextEncoder) -> dict[str, np.ndarray]:
    f, d, win = cfg["features"], cfg["diarization"], cfg["labels"]["window_sec"]
    audio = load16k(paths, pair)
    grid = load_grid(paths, pair)
    asr = load_asr(paths, pair)
    nwin = int(np.ceil(len(audio) / SR / win))
    frames = wavlm_frames(audio, f["audio_model"], f["audio_layers"], f["audio_chunk_sec"])
    # speaker label per WavLM frame
    fg = grid[np.minimum((np.arange(len(frames)) * FRAME / d["grid"]).astype(int), len(grid) - 1)]
    D = frames.shape[1]
    A = np.full((nwin, 2, 2 * D), np.nan, dtype=np.float32)
    speech = np.zeros((nwin, 2), dtype=np.float32)
    fpw = int(round(win / FRAME))
    for k in range(nwin):
        fr, lab = frames[k * fpw:(k + 1) * fpw], fg[k * fpw:(k + 1) * fpw]
        for j in (0, 1):
            sel = fr[lab == j]
            speech[k, j] = len(sel) * FRAME
            if speech[k, j] >= f["min_speech_sec"]:
                A[k, j] = np.concatenate([sel.mean(0), sel.std(0)])

    texts = [["", ""] for _ in range(nwin)]
    probs = [[[], []] for _ in range(nwin)]
    for s in asr["segments"]:
        for w in s["words"]:
            mid = 0.5 * (w["start"] + w["end"])
            k = int(mid // win)
            gi = min(int(mid / d["grid"]), len(grid) - 1)
            j = int(grid[gi])
            if j < 0 or k >= nwin:  # word outside diarized speech: assign to nearest speech cell
                lo, hi = max(gi - 10, 0), min(gi + 11, len(grid))
                near = grid[lo:hi][grid[lo:hi] >= 0]
                if k >= nwin or len(near) == 0:
                    continue
                j = int(np.bincount(near, minlength=2).argmax())
            texts[k][j] += w["word"]
            probs[k][j].append(w["prob"])
    flat = [texts[k][j] for k in range(nwin) for j in (0, 1)]
    T = text_enc(flat).reshape(nwin, 2, -1)
    nwords = np.array([[len(probs[k][j]) for j in (0, 1)] for k in range(nwin)], dtype=np.float32)
    conf = np.array([[np.mean(probs[k][j]) if probs[k][j] else np.nan for j in (0, 1)] for k in range(nwin)],
                    dtype=np.float32)
    return dict(audio=A, text=T, speech_sec=speech, n_words=nwords, asr_conf=conf,
                snr=window_snr(audio, grid, d["grid"], nwin, win),
                transcript=np.array(flat, dtype=object).reshape(nwin, 2))


def extract_all(paths: Paths, cfg: dict, pairs=None, overwrite: bool = False) -> None:
    paths.features.mkdir(parents=True, exist_ok=True)
    enc = None
    for pair in pairs or ALL_PAIRS:
        out = paths.features / f"{pair_name(pair)}.npz"
        if out.exists() and not overwrite:
            continue
        enc = enc or TextEncoder(cfg["features"]["text_model"])
        print(f"[feat] {pair_name(pair)}")
        feats = extract_pair(paths, cfg, pair, enc)
        np.savez_compressed(out, **feats)


def load_pair_features(paths: Paths, pair) -> dict[str, np.ndarray]:
    with np.load(paths.features / f"{pair_name(pair)}.npz", allow_pickle=True) as z:
        return {k: z[k] for k in z.files}
