"""Third-party-trained speech emotion model as a baseline (El-Tawil et al. 2026 "Podcast-trained" setting).

Model: audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim (Wagner et al., IEEE TPAMI 2023; MSP-Podcast observer
labels; outputs arousal, dominance, valence in ~[0, 1]; licence CC BY-NC-SA 4.0, research use only).

Methods written in the Stage-1 prediction format (results/baselines/<dataset>/<method>/seed0/predictions.csv):
  ser_zeroshot : observer prediction used for both visible and hidden (Δ̂ = 0) -> observer->self transfer
  ser_linear   : per CV fold, ridge maps from the SER outputs (+ their per-sequence running mean, causal) to the
                 visible and hidden labels on training groups; Δ̂ = hidden - visible (val + test splits written)
Own speech only: IEMOCAP utterance wav, Werewolf-XL speaker clips, K-EmoCon window audio restricted to the
participant's diarized cells (other cells zeroed). Units without own speech get NaN predictions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import work_root
from ..datasets import dataset_config, load_units
from ..datasets.splits import make_folds

MODEL = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
VA = ["valence", "arousal"]


def _model(device: str):
    import torch
    import torch.nn as nn
    from transformers import Wav2Vec2Processor
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

    class RegressionHead(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class EmotionModel(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.wav2vec2 = Wav2Vec2Model(config)
            self.classifier = RegressionHead(config)
            self.init_weights()

        def forward(self, input_values):
            h = self.wav2vec2(input_values)[0].mean(1)
            return self.classifier(h)

    proc = Wav2Vec2Processor.from_pretrained(MODEL)
    return torch, proc, EmotionModel.from_pretrained(MODEL).to(device).eval()


def _kemocon_own_audio(units: pd.DataFrame):
    """Yield (row index, waveform) with non-own diarized cells zeroed (K-EmoCon pair audio)."""
    from ..audio.diarize import load_grid
    from ..audio.speaker_map import load_speaker_map
    from ..config import load_config, pair_of
    from ..features.media import SR, load_audio

    cfg = load_config()
    paths, grid_sec = cfg["_paths"], cfg["diarization"]["grid"]
    spk = load_speaker_map(paths)
    grids = {}
    for i, r in units.iterrows():
        pair = pair_of(int(r.pid))
        if pair not in grids:
            grids[pair] = load_grid(paths, pair)
        g = grids[pair]
        x = load_audio(r.audio_path, r.audio_start, r.audio_end)
        cells = g[int(r.audio_start / grid_sec): int(r.audio_start / grid_sec) + int(np.ceil(len(x) / (grid_sec * SR)))]
        keep = np.repeat(cells == spk[int(r.pid)], int(grid_sec * SR))[: len(x)]
        x = x[: len(keep)] * keep
        yield i, x if keep.sum() >= 0.5 * SR else None


def _waveforms(dataset: str, units: pd.DataFrame):
    from ..features.media import load_audio

    if dataset == "kemocon":
        yield from _kemocon_own_audio(units)
        return
    for i, r in units.iterrows():
        if dataset == "werewolf" and r.role != "speaker":
            yield i, None
            continue
        if not isinstance(r.audio_path, str):
            yield i, None
            continue
        yield i, load_audio(r.audio_path, r.audio_start, r.audio_end)


def extract(dataset: str, units: pd.DataFrame, device: str, limit: int | None = None) -> pd.DataFrame:
    torch, proc, model = _model(device)
    out = np.full((len(units), 3), np.nan, np.float32)
    pos = {idx: k for k, idx in enumerate(units.index)}
    for n, (i, x) in enumerate(_waveforms(dataset, units)):
        if limit and n >= limit:
            break
        if x is None or len(x) < 0.3 * 16000:
            continue
        with torch.inference_mode():
            y = proc(x[: 30 * 16000], sampling_rate=16000)["input_values"][0]
            o = model(torch.from_numpy(np.asarray(y)[None]).to(device))
        out[pos[i]] = o[0].float().cpu().numpy()  # arousal, dominance, valence
    return pd.DataFrame({"unit_id": units.unit_id.values, "ser_arousal": out[:, 0] * 2 - 1,
                         "ser_dominance": out[:, 1] * 2 - 1, "ser_valence": out[:, 2] * 2 - 1})


def _causal_mean(df: pd.DataFrame, col: str) -> np.ndarray:
    return df.groupby("seq_id")[col].transform(lambda s: s.shift(1).expanding().mean()).to_numpy()


def run(dataset: str, device: str = "cuda", limit: int | None = None) -> Path:
    from sklearn.linear_model import Ridge

    from ..stage1.units import add_targets

    units = load_units(work_root(), dataset).sort_values(["seq_id", "order"]).reset_index(drop=True)
    dcfg = dataset_config(dataset)
    cache = work_root() / dataset / "features" / "ser_audeering.csv"
    if cache.exists() and not limit:
        S = pd.read_csv(cache)
    else:
        S = extract(dataset, units, device, limit)
        cache.parent.mkdir(parents=True, exist_ok=True)
        S.to_csv(cache, index=False)
    from ..config import CONFIG_DIR, load_yaml

    U = add_targets(units, load_yaml(CONFIG_DIR / "stage1.yaml")["labels"]["delta_norm"]).merge(S, on="unit_id", how="left")
    for c in ("ser_valence", "ser_arousal", "ser_dominance"):
        U[f"{c}_run"] = _causal_mean(U, c)
    keep = ["unit_id", "seq_id", "group_id", "subject_id", "role", "order", "start", "end", "vis_valence", "vis_arousal",
            "hid_valence", "hid_arousal", "d_valence", "d_arousal", "I_val", "I_aro", "hid_category"]
    base = work_root() / "results" / "baselines" / dataset
    # zero-shot
    Z = U[keep].copy()
    for c in VA:
        Z[f"pred_vis_{c}"] = U[f"ser_{c}"].clip(-1, 1)
        Z[f"pred_hid_{c}"] = Z[f"pred_vis_{c}"]
        Z[f"pred_d_{c}"] = 0.0
    Z["speaking"], Z["fold"], Z["split"], Z["method"], Z["seed"] = U.ser_valence.notna(), "all", "test", "ser_zeroshot", 0
    (base / "ser_zeroshot" / "seed0").mkdir(parents=True, exist_ok=True)
    Z.to_csv(base / "ser_zeroshot" / "seed0" / "predictions.csv", index=False)
    # linear probe per fold
    X_cols = ["ser_valence", "ser_arousal", "ser_dominance", "ser_valence_run", "ser_arousal_run", "ser_dominance_run"]
    rows = []
    for fold in make_folds(U, dcfg["cv"]):
        m = fold.masks(U)
        X = U[X_cols].to_numpy(float)
        okx = np.isfinite(X[:, :3]).all(1)
        X = np.nan_to_num(X)
        preds = {}
        for side in ("vis", "hid"):
            for c in VA:
                y = U[f"{side}_{c}"].to_numpy(float)
                tr = m["train"] & okx & np.isfinite(y)
                if tr.sum() < 20:
                    preds[(side, c)] = np.full(len(U), np.nan)
                    continue
                preds[(side, c)] = np.where(okx, Ridge(alpha=1.0).fit(X[tr], y[tr]).predict(X), np.nan)
        for split in ("val", "test"):
            sel = m[split]
            P = U.loc[sel, keep].copy()
            for c in VA:
                P[f"pred_vis_{c}"] = np.clip(preds[("vis", c)][sel], -1, 1)
                P[f"pred_hid_{c}"] = np.clip(preds[("hid", c)][sel], -1, 1)
                P[f"pred_d_{c}"] = P[f"pred_hid_{c}"] - P[f"pred_vis_{c}"]
            P["speaking"], P["fold"], P["split"] = okx[sel], fold.name, split
            rows.append(P)
    L = pd.concat(rows, ignore_index=True)
    L["method"], L["seed"] = "ser_linear", 0
    (base / "ser_linear" / "seed0").mkdir(parents=True, exist_ok=True)
    L.to_csv(base / "ser_linear" / "seed0" / "predictions.csv", index=False)
    print(f"[ser] {dataset}: {int(U.ser_valence.notna().sum())} units with own speech -> {base}")
    return base
