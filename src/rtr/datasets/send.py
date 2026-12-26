"""SENDv1 adapter (Stanford Emotional Narratives Dataset).

** 현재 실험에서 제외 (2026-12) ** 데이터를 받으면 그때 추가하고 설계한다. 그 전까지 config.ACTIVE_DATASETS 와
configs/experiments/*.yaml 에 넣지 않는다. 아래 내용은 공개 문서 기준의 초안이며, 수령 후
`python -m rtr.run inspect --dataset send` 로 실제 형식을 확인하고 configs/datasets/send.yaml 을 맞춘다.


What is known (Ong et al., IEEE TAFFC 2021; github.com/StanfordSocialNeuroscienceLab/SEND):
  193 clips, 49 narrators ("targets"), split 60:20:20 by target (train 114 / valid 40 / test 39 clips).
  Observer valence: continuous slider -1 (very negative) ~ +1 (very positive), sampled every 0.5 s, ~20 raters/clip,
  combined with the Evaluator Weighted Estimator (EWE).
  Self-report valence ratings of the narrator are listed in the access table (format not yet confirmed).
  Features shipped with both consent levels: Emotient AUs, eGeMAPS (openSMILE), GloVe (5 s windows);
  raw video + transcripts only for the Share-OK subset.

Design: continuous ratings are averaged into `window_sec` windows (default 5 s, matching K-EmoCon and the shipped
GloVe windows). visible = observer EWE (or mean), hidden = narrator self-rating. Only valence exists -> arousal NaN,
so SEND contributes to valence incongruence only. Sequence = clip, subject = target, CV = official split or GroupKFold.

All file patterns and column names come from configs/datasets/send.yaml so the parser can be adapted without code changes.
`python -m rtr.run inspect --dataset send` lists what was found.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .base import finalize, to_norm


def _read_series(f: Path, time_col: str, value_col: str) -> pd.DataFrame:
    d = pd.read_csv(f)
    if time_col not in d or value_col not in d:
        raise KeyError(f"{f.name}: expected columns '{time_col}', '{value_col}', got {list(d.columns)}")
    return d[[time_col, value_col]].rename(columns={time_col: "t", value_col: "v"})


def _windows(s: pd.DataFrame, win: float) -> pd.Series:
    k = np.floor(s.t.to_numpy(float) / win).astype(int)
    return pd.Series(s.v.to_numpy(float)).groupby(k).mean()


def build_units(raw: Path, cfg: dict) -> pd.DataFrame:
    raw = Path(raw)
    if not raw.exists():
        raise FileNotFoundError(f"SENDv1 not found at {raw} (데이터 수령 후 configs/paths.local.yaml 에 경로 지정)")
    f = cfg["files"]
    win = float(cfg.get("window_sec", 5))
    lo, hi = cfg.get("scale", [-1, 1])
    clip_re = re.compile(f["clip_id_regex"])
    obs = {clip_re.search(p.name).group(1): p for p in raw.glob(f["observer_glob"]) if clip_re.search(p.name)}
    slf = {clip_re.search(p.name).group(1): p for p in raw.glob(f["self_glob"]) if clip_re.search(p.name)}
    split = {}
    if f.get("split_glob"):
        for split_name in ("train", "valid", "test"):
            for p in raw.glob(f["split_glob"].format(split=split_name)):
                m = clip_re.search(p.name)
                if m:
                    split[m.group(1)] = split_name
    target_re = re.compile(f["target_id_regex"])
    rows = []
    for clip in sorted(set(obs) | set(slf)):
        o = _windows(_read_series(obs[clip], f["time_col"], f["observer_col"]), win) if clip in obs else pd.Series(dtype=float)
        s = _windows(_read_series(slf[clip], f["time_col"], f["self_col"]), win) if clip in slf else pd.Series(dtype=float)
        tm = target_re.search(clip)
        target = tm.group(1) if tm else clip
        for k in sorted(set(o.index) | set(s.index)):
            rows.append({
                "unit_id": f"{clip}_w{k:04d}", "seq_id": clip, "subject_id": f"T{target}",
                "group_id": f"T{target}", "order": int(k), "start": k * win, "end": (k + 1) * win, "role": "window",
                "vis_valence": float(np.clip(to_norm(o.get(k, np.nan), lo, hi), -1, 1)),
                "hid_valence": float(np.clip(to_norm(s.get(k, np.nan), lo, hi), -1, 1)),
                "split": split.get(clip),
                "video_path": str(next(raw.glob(f["video_glob"].format(clip=clip)), "")) or None if f.get("video_glob") else None,
                "video_start": k * win, "video_end": (k + 1) * win,
                "audio_path": None, "face_region": "full",
            })
    if not rows:
        raise FileNotFoundError(f"no SEND rating files matched {f['observer_glob']} / {f['self_glob']} under {raw}")
    df = pd.DataFrame(rows)
    # valence-only dataset: arousal stays NaN, so has_vis/has_hid are defined on valence for SEND
    df = finalize(df, "send")
    df["has_vis"], df["has_hid"] = df.vis_valence.notna(), df.hid_valence.notna()
    return df
