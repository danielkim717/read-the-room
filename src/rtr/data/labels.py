"""Build the 5-second window label table.

Visible = external observer label (default: mean of 5 raters), Hidden = self label.
Hidden residual Δ = self - visible on raw 1~5 scale (no session z-scoring).

Timing note: annotation `seconds` are relative to each participant's debate start, and the pair audio
starts at the debate start (audio length ≈ debate length + ~2 s for every pair), so window k covers
audio [5(k-1), 5k). Absolute `startTime` differs between partners by up to ~50 s (device clocks) and
is used only to align each participant's physiological signals.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import EMOTIONS, VA, Paths, pair_of

TARGETS = VA + EMOTIONS


def _read(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[["seconds"] + TARGETS].copy()
    for c in TARGETS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.set_index("seconds")


def load_participant(paths: Paths, pid: int) -> dict[str, pd.DataFrame]:
    a = paths.annotations
    raters = sorted((a / "external_annotations").glob(f"P{pid}.R*.csv"))
    out = {
        "self": _read(a / "self_annotations" / f"P{pid}.self.csv"),
        "partner": _read(a / "partner_annotations" / f"P{pid}.partner.csv"),
        "external_agg": _read(a / "aggregated_external_annotations" / f"P{pid}.external.csv"),
    }
    for i, r in enumerate(raters, 1):
        out[f"R{i}"] = _read(r)
    return out


def debate_durations(paths: Paths) -> dict[int, float]:
    m = pd.read_csv(paths.metadata / "subjects.csv")
    return {int(r.pid): (r.endTime - r.startTime) / 1000.0 for r in m.itertuples()}


def video_pids(paths: Paths) -> set[int]:
    av = pd.read_csv(paths.metadata / "data_availability.csv")
    return set(av.loc[av["debate_recording"].astype(str).str.upper() == "TRUE", "pid"].astype(int))


def build_window_table(
    paths: Paths,
    visible_source: str = "external_mean",
    scale_habit_correction: bool = False,
    delta: float = 1.0,
) -> pd.DataFrame:
    dur = debate_durations(paths)
    video = video_pids(paths)
    parts = {pid: load_participant(paths, pid) for pid in range(1, 33)}

    # common windows and external mean per participant
    common: dict[int, pd.Index] = {}
    ext_mean: dict[int, pd.DataFrame] = {}
    for pid, d in parts.items():
        raters = [v for k, v in d.items() if k.startswith("R")]
        idx = d["self"].index
        for v in d.values():
            idx = idx.intersection(v.index)
        idx = idx[idx <= dur[pid] + 1e-6].sort_values()
        common[pid] = idx
        ext_mean[pid] = pd.concat([r.loc[idx] for r in raters]).groupby(level=0).mean()

    rows = []
    for pid, d in parts.items():
        idx = common[pid]
        raters = [v for k, v in d.items() if k.startswith("R")]
        df = pd.DataFrame(index=idx)
        df["pid"] = pid
        df["pair"] = pair_of(pid)[0] // 2 + 1  # pair id 1..16
        df["partner_pid"] = pair_of(pid)[1] if pid % 2 == 1 else pair_of(pid)[0]
        df["win"] = np.arange(len(idx))
        df["sec_end"] = idx.values
        df["video"] = pid in video
        for c in TARGETS:
            df[f"self_{c}"] = d["self"].loc[idx, c].values
            df[f"partner_{c}"] = d["partner"].loc[idx, c].values
            df[f"extagg_{c}"] = d["external_agg"].loc[idx, c].values
            df[f"ext_{c}"] = ext_mean[pid].loc[idx, c].values
        df["ext_sd_valence"] = pd.concat([r.loc[idx, "valence"] for r in raters], axis=1).std(axis=1).values
        df["ext_sd_arousal"] = pd.concat([r.loc[idx, "arousal"] for r in raters], axis=1).std(axis=1).values
        rows.append(df)
    W = pd.concat(rows, ignore_index=True)

    # scale-habit estimate: (my rating of partner) - (external rating of partner), per target
    for c in TARGETS:
        W[f"habit_{c}"] = 0.0
    for pid in range(1, 33):
        partner = int(W.loc[W.pid == pid, "partner_pid"].iloc[0])
        idx = common[partner]
        my_view = parts[partner]["partner"].loc[idx]   # partner's file = ratings given BY me (pid) OF partner
        for c in TARGETS:
            W.loc[W.pid == pid, f"habit_{c}"] = float((my_view[c] - ext_mean[partner].loc[idx, c]).mean())

    src = {"external_mean": "ext", "external_agg": "extagg", "partner": "partner"}[visible_source]
    for c in TARGETS:
        W[f"vis_{c}"] = W[f"{src}_{c}"]
        hid = W[f"self_{c}"] - (W[f"habit_{c}"] if scale_habit_correction else 0.0)
        if c in EMOTIONS:
            hid = hid.clip(1, 4)
        else:
            hid = hid.clip(1, 5)
        W[f"hid_{c}"] = hid
        W[f"d_{c}"] = W[f"hid_{c}"] - W[f"vis_{c}"]
    add_incongruence(W, delta)
    W.attrs.update(visible_source=visible_source, scale_habit_correction=scale_habit_correction, delta=delta)
    return W


def add_incongruence(W: pd.DataFrame, delta: float) -> pd.DataFrame:
    W["I_val"] = (W["d_valence"].abs() >= delta - 1e-9).astype(int)
    W["I_aro"] = (W["d_arousal"].abs() >= delta - 1e-9).astype(int)
    return W
