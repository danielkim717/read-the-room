"""Map anonymous diarization speakers (spk0/spk1) to participants.

Methods (priority from config):
  manual : configs/speaker_map_manual.csv
  video  : mouth-motion energy (video/mouth.py) correlated with each diarized speaker's activity.
           per video participant p: c_p = corr(motion_p, act_spk0) - corr(motion_p, act_spk1);
           score = mean(+c_odd, -c_even) over participants with video. Positive -> spk0 is the odd pid.
  physio : PROVISIONAL. Speaking tends to raise wrist movement (E4 ACC) and heart rate (Polar/E4).
           score = corr(s, f_odd) - corr(s, f_even), s(t) = act_spk0(t) - act_spk1(t).
           Positive -> spk0 is the odd pid. |score| is a weak confidence measure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import ALL_PAIRS, CONFIG_DIR, Paths, pair_name
from .diarize import load_grid


def _per_second(ts_ms, values, start_ms, dur_s, how="mean") -> np.ndarray:
    t = ((np.asarray(ts_ms) - start_ms) // 1000).astype(int)
    m = (t >= 0) & (t < dur_s)
    s = pd.Series(np.asarray(values)[m]).groupby(t[m])
    s = s.std() if how == "std" else s.mean()
    return s.reindex(range(dur_s)).to_numpy(dtype=float)


def physio_signals(paths: Paths, pid: int, dur_s: int, start_ms: float) -> dict[str, np.ndarray]:
    out = {}
    acc = paths.extracted / "e4_data" / str(pid) / "E4_ACC.csv"
    if acc.exists():
        d = pd.read_csv(acc, usecols=["timestamp", "x", "y", "z"])
        mag = np.sqrt(d.x ** 2 + d.y ** 2 + d.z ** 2)
        out["acc"] = _per_second(d.timestamp, mag, start_ms, dur_s, "std")
    for name, f in [("hr", paths.extracted / "neurosky_polar_data" / str(pid) / "Polar_HR.csv"),
                    ("hr", paths.extracted / "e4_data" / str(pid) / "E4_HR.csv")]:
        if "hr" in out or not f.exists():
            continue
        d = pd.read_csv(f, usecols=["timestamp", "value"])
        d = d[d.value > 0]
        hr = _per_second(d.timestamp, d.value, start_ms, dur_s)
        if np.isfinite(hr).mean() > 0.5:
            out["hr"] = hr
    return out


def _smooth(x, k):
    return pd.Series(x).rolling(k, center=True, min_periods=1).mean().to_numpy()


def _corr(a, b) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


def physio_score(paths: Paths, pair, grid_sec: float) -> tuple[float, dict]:
    meta = pd.read_csv(paths.metadata / "subjects.csv").set_index("pid")
    g = load_grid(paths, pair)
    per = int(round(1 / grid_sec))
    n = len(g) // per
    gg = g[: n * per].reshape(n, per)
    s = (gg == 0).mean(1) - (gg == 1).mean(1)
    corrs = {}
    for pid in pair:
        dur = int((meta.loc[pid, "endTime"] - meta.loc[pid, "startTime"]) / 1000)
        sig = physio_signals(paths, pid, min(dur, n), meta.loc[pid, "startTime"])
        ss = s[: min(dur, n)]
        c = []
        if "acc" in sig:
            c.append(_corr(_smooth(ss, 3), _smooth(sig["acc"], 3)))
        if "hr" in sig:  # HR lags speech by a few seconds
            lag = 3
            c.append(_corr(_smooth(ss, 10)[:-lag], sig["hr"][lag:]))
        corrs[pid] = [x for x in c if np.isfinite(x)]
    a, b = pair
    ca = np.mean(corrs[a]) if corrs[a] else 0.0
    cb = np.mean(corrs[b]) if corrs[b] else 0.0
    return float(ca - cb), {"corr_odd": ca, "corr_even": cb}


def _speaker_activity(paths: Paths, pair, grid_sec: float):
    g = load_grid(paths, pair)
    per = int(round(1 / grid_sec))
    n = len(g) // per
    gg = g[: n * per].reshape(n, per)
    return (gg == 0).mean(1), (gg == 1).mean(1)


def video_score(paths: Paths, pair, grid_sec: float):
    from ..video.mouth import load_mouth

    a0, a1 = _speaker_activity(paths, pair, grid_sec)
    comps, info = [], {}
    for pid in pair:
        mm = load_mouth(paths, pid)
        if mm is None:
            continue
        motion, _, dt = mm
        t = (np.arange(len(motion)) * dt).astype(int)
        sec = pd.Series(motion).groupby(t).mean().reindex(range(len(a0))).to_numpy()
        m = _smooth(sec, 2)
        c = _corr(m, a0) - _corr(m, a1)
        info[f"c_p{pid}"] = c
        if np.isfinite(c):
            comps.append(c if pid == pair[0] else -c)
    if not comps:
        return None, info
    return float(np.mean(comps)), info


def build_speaker_map(paths: Paths, cfg: dict) -> pd.DataFrame:
    manual = pd.read_csv(CONFIG_DIR / "speaker_map_manual.csv")
    manual = {r.pair: r for r in manual.itertuples()} if len(manual) else {}
    rows = []
    for pair in ALL_PAIRS:
        name = pair_name(pair)
        row = None
        for method in cfg["speaker_map"]["priority"]:
            if method == "manual" and name in manual:
                r = manual[name]
                row = dict(pair=name, spk0_pid=int(r.spk0_pid), spk1_pid=int(r.spk1_pid), method="manual", score=np.nan)
            elif method == "video":
                sc, info = video_score(paths, pair, cfg["diarization"]["grid"])
                if sc is not None:
                    spk0 = pair[0] if sc >= 0 else pair[1]
                    row = dict(pair=name, spk0_pid=spk0, spk1_pid=pair[0] + pair[1] - spk0, method="video",
                               score=sc, **info)
            elif method == "physio":
                sc, info = physio_score(paths, pair, cfg["diarization"]["grid"])
                spk0 = pair[0] if sc >= 0 else pair[1]
                row = dict(pair=name, spk0_pid=spk0, spk1_pid=pair[0] + pair[1] - spk0, method="physio",
                           score=sc, **info)
            if row:
                break
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(paths.diar / "speaker_map.csv", index=False)
    return df


def load_speaker_map(paths: Paths) -> dict[int, int]:
    """pid -> diarized speaker index (0/1)."""
    df = pd.read_csv(paths.diar / "speaker_map.csv")
    out = {}
    for r in df.itertuples():
        out[int(r.spk0_pid)] = 0
        out[int(r.spk1_pid)] = 1
    return out
