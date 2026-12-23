"""K-EmoCon adapter: wraps the existing 5 s window table (rtr.data.labels) into the unified unit table.

visible = mean of 5 external raters (or the source set in configs/default.yaml), hidden = self label,
partner = the debate partner's rating of this subject. VA 1~5 -> (x-3)/2. The 5 emotion intensities (1~4) are kept as
extra columns vis_emo_<e> / hid_emo_<e> rescaled to [0, 1] for the auxiliary emotion head.
Sequences: participant session. CV group: debate pair (configs/folds.yaml keeps the existing 5 folds).
Media: pair audio (audio16k/pX.pY.wav, both voices; per-speaker features come from the existing diarized npz files,
see features/kemocon_export.py), frontal video debate_recordings/p{pid}_*.mp4 (21 participants).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import EMOTIONS, load_config, pair_name, pair_of
from .base import finalize, to_norm


def build_units() -> pd.DataFrame:
    from ..data.labels import build_window_table
    from ..video.mouth import video_file

    cfg = load_config()
    paths, lab = cfg["_paths"], cfg["labels"]
    W = build_window_table(paths, lab["visible_source"], lab["scale_habit_correction"], lab["delta_main"])
    win = cfg["labels"]["window_sec"]
    vids = {pid: video_file(paths, pid) for pid in W.pid.unique()}
    df = pd.DataFrame({
        "unit_id": [f"P{p}_w{w:04d}" for p, w in zip(W.pid, W.win)],
        "seq_id": [f"P{p}" for p in W.pid], "subject_id": [f"P{p}" for p in W.pid],
        "group_id": [pair_name(pair_of(int(p))) for p in W.pid],
        "order": W.win.astype(int), "start": W.sec_end - win, "end": W.sec_end, "role": "window",
        "audio_path": [str(paths.audio16k / f"{pair_name(pair_of(int(p)))}.wav") for p in W.pid],
        "audio_start": W.sec_end - win, "audio_end": W.sec_end,
        "video_path": [str(vids[p]) if vids[p] is not None else None for p in W.pid],
        "video_start": W.sec_end - win, "video_end": W.sec_end, "face_region": "full",
        "vis_valence": to_norm(W.vis_valence, 1, 5), "vis_arousal": to_norm(W.vis_arousal, 1, 5),
        "vis_sd_valence": W.ext_sd_valence / 2.0, "vis_sd_arousal": W.ext_sd_arousal / 2.0, "vis_n": 5,
        "hid_valence": to_norm(W.hid_valence, 1, 5), "hid_arousal": to_norm(W.hid_arousal, 1, 5),
        "par_valence": to_norm(W.partner_valence, 1, 5), "par_arousal": to_norm(W.partner_arousal, 1, 5),
        "pid": W.pid.astype(int), "win": W.win.astype(int), "video": W.video.astype(bool),
    })
    for e in EMOTIONS:
        df[f"vis_emo_{e}"] = (W[f"vis_{e}"].to_numpy(float) - 1) / 3.0
        df[f"hid_emo_{e}"] = (W[f"hid_{e}"].to_numpy(float) - 1) / 3.0
    df["vis_valence"] = np.clip(df.vis_valence, -1, 1)
    return finalize(df, "kemocon")
