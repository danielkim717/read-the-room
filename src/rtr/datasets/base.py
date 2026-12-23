"""Unified unit table shared by all datasets.

One row = one labeled unit (K-EmoCon: 5 s window x participant, IEMOCAP: utterance, Werewolf-XL: clip x player,
SEND: window x narrator). Units with the same `seq_id` form one causal sequence (sorted by `order`).

All valence / arousal labels are rescaled to [-1, 1] (0 = neutral) so that a single δ applies across datasets:
    x_norm = (x - mid) / half_range        (K-EmoCon / IEMOCAP 1~5: (x-3)/2, Werewolf-XL -2~2: x/2, SEND -1~1: x)
The raw-scale δ = 1 on a 1~5 scale corresponds to δ_norm = 0.5.

Columns
  identity  dataset, unit_id, seq_id, subject_id, group_id, order, start, end, role
  media     audio_path, audio_start, audio_end, video_path, video_start, video_end, face_region, transcript
  visible   vis_valence, vis_arousal, vis_sd_valence, vis_sd_arousal, vis_n, vis_category
  hidden    hid_valence, hid_arousal, hid_category, hid_intensity
  partner   par_valence, par_arousal  (partner's perception of this subject; K-EmoCon only)
  flags     has_vis, has_hid (VA labels available)
Derived later (stage1.units): d_* = hid - vis, I_val / I_aro at a chosen δ_norm.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = ["dataset", "unit_id", "seq_id", "subject_id", "group_id", "order", "start", "end", "role"]
MEDIA_COLS = ["audio_path", "audio_start", "audio_end", "video_path", "video_start", "video_end", "face_region",
              "transcript"]
VIS_COLS = ["vis_valence", "vis_arousal", "vis_sd_valence", "vis_sd_arousal", "vis_n", "vis_category"]
HID_COLS = ["hid_valence", "hid_arousal", "hid_category", "hid_intensity"]
PAR_COLS = ["par_valence", "par_arousal"]
ALL_COLS = ID_COLS + MEDIA_COLS + VIS_COLS + HID_COLS + PAR_COLS + ["has_vis", "has_hid"]
VA = ["valence", "arousal"]


def to_norm(x, lo: float, hi: float):
    """Map a [lo, hi] rating scale to [-1, 1]."""
    mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0
    return (np.asarray(x, dtype=float) - mid) / half


def from_norm(x, lo: float, hi: float):
    mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0
    return np.asarray(x, dtype=float) * half + mid


def finalize(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Add missing columns, set flags and dtypes, sort, validate."""
    df = df.copy()
    df["dataset"] = dataset
    for c in ALL_COLS:
        if c not in df:
            df[c] = np.nan
    for c in ("transcript", "vis_category", "hid_category", "face_region", "audio_path", "video_path", "role"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    df["has_vis"] = df[["vis_valence", "vis_arousal"]].notna().all(axis=1)
    df["has_hid"] = df[["hid_valence", "hid_arousal"]].notna().all(axis=1)
    df = df.sort_values(["seq_id", "order"]).reset_index(drop=True)
    validate(df)
    extra = [c for c in df.columns if c not in ALL_COLS]
    return df[ALL_COLS + extra]


def validate(df: pd.DataFrame) -> None:
    assert df["unit_id"].is_unique, "unit_id must be unique"
    for c in ("vis_valence", "vis_arousal", "hid_valence", "hid_arousal", "par_valence", "par_arousal"):
        v = df[c].dropna()
        if len(v) and (v.min() < -1 - 1e-6 or v.max() > 1 + 1e-6):
            raise ValueError(f"{c} outside [-1, 1]: [{v.min()}, {v.max()}]")
    # each sequence must belong to one subject and one CV group
    g = df.groupby("seq_id")
    assert (g["subject_id"].nunique() == 1).all(), "a sequence spans several subjects"
    assert (g["group_id"].nunique() == 1).all(), "a sequence spans several CV groups"
    assert not g["order"].apply(lambda s: s.duplicated().any()).any(), "duplicate order inside a sequence"


def units_dir(work_root: Path, dataset: str) -> Path:
    return Path(work_root) / dataset


def save_units(df: pd.DataFrame, work_root: Path, dataset: str) -> Path:
    out = units_dir(work_root, dataset)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "units.csv"
    df.to_csv(f, index=False)
    return f


def load_units(work_root: Path, dataset: str) -> pd.DataFrame:
    f = units_dir(work_root, dataset) / "units.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run `python -m rtr.run prepare --dataset {dataset}` first")
    df = pd.read_csv(f, low_memory=False)
    for c in ("has_vis", "has_hid"):
        df[c] = df[c].astype(bool)
    return df


def label_summary(df: pd.DataFrame, deltas=(0.5, 0.75, 1.0)) -> str:
    """Markdown summary: counts, self-observer agreement, incongruence prevalence at several δ_norm."""
    from ..utils.metrics import ccc

    both = df[df.has_vis & df.has_hid]
    lines = [f"- units {len(df)}, sequences {df.seq_id.nunique()}, subjects {df.subject_id.nunique()}, "
             f"CV groups {df.group_id.nunique()}",
             f"- visible VA labels {int(df.has_vis.sum())}, hidden VA labels {int(df.has_hid.sum())}, both {len(both)}",
             f"- hidden category labels {int(df.hid_category.notna().sum())}"]
    if df["role"].notna().any():
        lines.append("- role: " + ", ".join(f"{k} {v}" for k, v in df["role"].value_counts().items()))
    if len(both):
        lines.append(f"- CCC(hidden, visible): valence {ccc(both.hid_valence, both.vis_valence):.3f}, "
                     f"arousal {ccc(both.hid_arousal, both.vis_arousal):.3f}")
        dv, da = both.hid_valence - both.vis_valence, both.hid_arousal - both.vis_arousal
        lines.append(f"- Δ valence mean {dv.mean():.3f} (sd {dv.std():.3f}), Δ arousal mean {da.mean():.3f} (sd {da.std():.3f})")
        lines += ["", "| δ_norm | I_val | I_aro | either |", "|---|---|---|---|"]
        for d in deltas:
            iv, ia = dv.abs() >= d - 1e-9, da.abs() >= d - 1e-9
            lines.append(f"| {d} | {iv.mean():.3f} | {ia.mean():.3f} | {(iv | ia).mean():.3f} |")
    return "\n".join(lines)
