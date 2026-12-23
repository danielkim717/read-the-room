"""Convert the existing K-EmoCon per-pair features (diarized, per window x speaker npz) into the unit feature store.

Self modalities: audio, text (this participant's diarized speech); context: audio_p, text_p (debate partner).
Quality: speech_self, speech_partner, nwords_self, asr_conf_self, snr, has_audio, has_text (same as the v0 pipeline).
Face / rPPG for the 21 video participants are added by features/media.py (`--modalities face,rppg`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..audio.speaker_map import load_speaker_map
from ..config import load_config, pair_of
from .extract import load_pair_features
from .store import FeatureStore


def export(units: pd.DataFrame, store: FeatureStore) -> None:
    paths = load_config()["_paths"]
    spk = load_speaker_map(paths)
    store.init(units.unit_id.tolist())
    N = len(units)
    cache, buf, q = {}, {}, {k: np.zeros(N, np.float32) for k in
                              ["speech_self", "speech_partner", "nwords_self", "asr_conf_self", "snr", "has_audio", "has_text"]}
    transcripts = np.empty(N, dtype=object)
    for pid, idx in units.groupby("pid").indices.items():
        pair = pair_of(int(pid))
        if pair not in cache:
            cache[pair] = load_pair_features(paths, pair)
        F = cache[pair]
        k = np.minimum(units.win.to_numpy()[idx], F["audio"].shape[0] - 1)
        j = spk[int(pid)]
        o = 1 - j
        for name, arr in (("audio", F["audio"][k, j]), ("text", F["text"][k, j]),
                          ("audio_p", F["audio"][k, o]), ("text_p", F["text"][k, o])):
            if name not in buf:
                buf[name] = np.full((N, arr.shape[1]), np.nan, np.float32)
            buf[name][idx] = arr
        q["speech_self"][idx] = F["speech_sec"][k, j] / 5.0
        q["speech_partner"][idx] = F["speech_sec"][k, o] / 5.0
        q["nwords_self"][idx] = np.log1p(F["n_words"][k, j])
        q["asr_conf_self"][idx] = np.nan_to_num(F["asr_conf"][k, j], nan=0.0)
        q["snr"][idx] = np.nan_to_num(F["snr"][k], nan=0.0) / 20.0
        q["has_audio"][idx] = np.isfinite(F["audio"][k, j]).all(1)
        q["has_text"][idx] = np.isfinite(F["text"][k, j]).all(1)
        if "transcript" in F:
            transcripts[idx] = F["transcript"][k, j]
    for name, arr in buf.items():
        store.save(name, arr)
    store.save_quality(q)
    pd.DataFrame({"unit_id": units.unit_id, "transcript": transcripts}).to_csv(store.root / "transcripts.csv", index=False)
    store.update_meta(source="kemocon_npz", audio="microsoft/wavlm-base-plus (layers 6-12, mean||std)",
                      text="j-hartmann/emotion-english-distilroberta-base (pooled||logits)")
