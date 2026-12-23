"""IEMOCAP adapter (utterance units).

Labels (verified on the release, see docs/DATASETS.md):
  visible = mean of dimensional external evaluators `A-E*` (val, act; 1~5), majority category from the header line
  hidden  = the actor's own rating of their own turn, `A-F<k>` / `A-M<k>` lines in the main EmoEvaluation file
            (2,410 turns in Sessions 1, 2, 3, 5; none in Session 4).
  !! The files under EmoEvaluation/Self-evaluation/*_atr.txt store valence and activation REVERSED (6 - x).
     They are not read here; the main-file lines are already on the correct scale. A regression test guards this.

Media
  audio: SessionN/sentences/wav/<dialog>/<utt>.wav
  video: SessionN/dialog/avi/DivX/<dialog>.avi, split screen 720x480. Left panel = the actor wearing MoCap markers
         (the F/M letter in the dialog name, e.g. Ses01F_* -> female on the left), right panel = the other actor.
Sequences: one per (dialog, speaker), causal over that speaker's turns. CV group: session (5 sessions).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .base import finalize, to_norm

LO, HI = 1.0, 5.0
HEAD = re.compile(r"^\[(\d+\.\d+)\s*-\s*(\d+\.\d+)\]\t(\S+)\t(\S+)\t\[")
DIM = re.compile(r"^A-([A-Z]\d+):\tval\s*(\d+);\s*act\s*(\d+);\s*dom\s*(\d+);")
CAT = re.compile(r"^C-([A-Z]\d+):\t(.*?)\t")
TRANS = re.compile(r"^(\S+)\s+\[(\d+\.\d+)-(\d+\.\d+)\]:\s*(.*)$")

CAT_MAP = {"neu": "neutral", "fru": "frustrated", "ang": "angry", "sad": "sad", "hap": "happy", "exc": "excited",
           "sur": "surprised", "fea": "fearful", "dis": "disgusted", "oth": "other", "xxx": None}


def _files(root: Path, pattern: str):
    return sorted(p for p in root.glob(pattern) if not p.name.startswith("._"))


def parse_eval_file(path: Path) -> list[dict]:
    """Parse one main EmoEvaluation/<dialog>.txt file into utterance dicts."""
    out, cur = [], None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = HEAD.match(line)
        if m:
            cur = {"utt": m.group(3), "start": float(m.group(1)), "end": float(m.group(2)), "cat": m.group(4),
                   "ext": [], "self": None, "self_cat": None}
            out.append(cur)
            continue
        if cur is None:
            continue
        m = DIM.match(line)
        if m:
            rater, v, a, d = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
            # out-of-scale values (0 / 6; 34 external + 4 self lines in the release) = not rated -> skip
            if not (1 <= v <= 5 and 1 <= a <= 5):
                continue
            if rater.startswith("E"):
                cur["ext"].append((v, a, d))
            elif rater[0] == cur["utt"].split("_")[-1][0]:  # actor rating their own turn (F1 on F turns, M3 on M turns)
                cur["self"] = (v, a, d)
            continue
        m = CAT.match(line)
        if m and not m.group(1).startswith("E") and m.group(1)[0] == cur["utt"].split("_")[-1][0]:
            cats = [c.strip() for c in m.group(2).split(";") if c.strip()]
            cur["self_cat"] = cats[0].lower() if cats else None
    return out


def parse_transcripts(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = TRANS.match(line.strip())
        if m:
            out[m.group(1)] = m.group(4).strip()
    return out


def build_units(raw: Path) -> pd.DataFrame:
    raw = Path(raw)
    if (raw / "IEMOCAP").is_dir() and not (raw / "Session1").is_dir():
        raw = raw / "IEMOCAP"
    rows = []
    for sess in range(1, 6):
        sd = raw / f"Session{sess}"
        for ef in _files(sd / "dialog" / "EmoEvaluation", "Ses*.txt"):
            dialog = ef.stem
            mocap_gender = dialog[5]  # Ses01F_impro01 -> 'F'
            tf = sd / "dialog" / "transcriptions" / f"{dialog}.txt"
            trans = parse_transcripts(tf) if tf.exists() else {}
            for u in parse_eval_file(ef):
                gender = u["utt"].split("_")[-1][0]
                ext = np.array(u["ext"], dtype=float) if u["ext"] else np.full((0, 3), np.nan)
                row = {
                    "unit_id": u["utt"], "seq_id": f"{dialog}_{gender}", "subject_id": f"Ses{sess:02d}{gender}",
                    "group_id": f"Ses{sess:02d}", "start": u["start"], "end": u["end"],
                    "role": "speaker",
                    "audio_path": str(sd / "sentences" / "wav" / dialog / f"{u['utt']}.wav"),
                    "audio_start": 0.0, "audio_end": u["end"] - u["start"],
                    "video_path": str(sd / "dialog" / "avi" / "DivX" / f"{dialog}.avi"),
                    "video_start": u["start"], "video_end": u["end"],
                    "face_region": "left" if gender == mocap_gender else "right",
                    "transcript": trans.get(u["utt"]),
                    "vis_category": CAT_MAP.get(u["cat"], u["cat"]), "vis_n": len(ext),
                    "hid_category": u["self_cat"],
                    "dialog": dialog, "script": "script" in dialog,
                }
                if len(ext):
                    row["vis_valence"] = float(to_norm(ext[:, 0].mean(), LO, HI))
                    row["vis_arousal"] = float(to_norm(ext[:, 1].mean(), LO, HI))
                    row["vis_sd_valence"] = float(ext[:, 0].std() / 2.0) if len(ext) > 1 else np.nan
                    row["vis_sd_arousal"] = float(ext[:, 1].std() / 2.0) if len(ext) > 1 else np.nan
                if u["self"] is not None:
                    row["hid_valence"] = float(to_norm(u["self"][0], LO, HI))
                    row["hid_arousal"] = float(to_norm(u["self"][1], LO, HI))
                rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"no IEMOCAP evaluation files under {raw}")
    df["order"] = df.groupby("seq_id")["start"].rank(method="first").astype(int) - 1
    return finalize(df, "iemocap")
