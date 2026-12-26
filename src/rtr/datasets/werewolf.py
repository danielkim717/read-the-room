"""Werewolf-XL adapter (clip x player units).

** 우선순위 보류 (2026-12) **
  현재 학습 / 평가 대상은 본인과 관찰자가 같은 VA 척도로 평가한 K-EmoCon, IEMOCAP 두 데이터셋이다
  (config.ACTIVE_DATASETS, configs/experiments/*.yaml 의 datasets).
  Werewolf-XL 은 본인 라벨이 범주(18종) 자기보고, 관찰자 라벨이 PAD 차원 평정이라 Δ = hidden - visible 을 그대로
  정의할 수 없다. 그래서 다른 데이터셋과 같은 회귀 / 불일치 판별 프로토콜에 넣지 않고, 학습 · 평가 방식을 따로
  설계한 뒤 진행한다 (후순위). 설계 때 함께 정할 것:
    - hidden 표현: 범주 그대로 쓸지(범주 분류 / 범주 조건부 visible 분포), VA 로 옮길지 (docs/DATASETS.md 선택지 1~4)
    - 불일치 정의와 평가 지표 (VA 회귀 / AUROC 대신 범주 기반 지표가 필요할 수 있음)
    - 자기보고 경과 시간 hid_age (상태가 바뀔 때만 기록됨), 듣는 사람 클립 (89 %), 사람 겹침 fold (person_disjoint)
  이 파일의 전처리(unit 표, 시간 오류 처리, 자기보고 정렬)는 검증해 둔 상태이므로 설계가 정해지면 그대로 쓴다.
  지금도 `python -m rtr.run prepare --dataset werewolf` 처럼 이름을 직접 주면 실행된다 (`all` 에는 포함되지 않음).
 Uses the cleaned release layout (see the dataset's README.md).

Labels
  visible = external PAD from 4 raters, recomputed from `Rater1~4_*` raw scores in labels/emotion_labels.xlsx.
            (Official mean columns are wrong: Mean_P_1_2_3_4 uses Rater3's Arousal. Never use them.)
            Scale -2~2 -> normalized x/2.
  hidden  = self-reported CATEGORY (18 non-prototypical classes, Chinese in the release -> English below) and the
            self-report intensity (1~3) aligned from labels/self_report/sessionSS/*.csv.
  hidden VA: ** 구현 필요 (TBD) **. The self-report is categorical while the observer label is dimensional, so Δ is not
            defined yet. A naive category -> VA lexicon mapping was rejected for now; the definition is to be decided
            after discussion (options listed in docs/DATASETS.md). Until then hid_valence/hid_arousal stay NaN and the
            dataset contributes visible-only supervision + categorical analyses. `hidden_va_from_category` is the hook.

Units: every (player, clip) row of the xlsx (speaker and listener samples, `role` column).
Media: video/player_view/sessionSS/playerPP/SS_PP_N.mp4 (360x360, 25 fps, audio = room audio). For listener clips the
       audio is someone else's speech -> features treat it as context, not as the subject's own voice.
Sequences: (session, player). CV group: session. subject_id = pseudonymous participant (participants/participant_slots.csv);
70 of 129 people appear in several sessions -> splits.py can also enforce person-disjoint folds.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import finalize, to_norm

LO, HI = -2.0, 2.0
MAX_CLIP_SEC = 60.0  # longest plausible clip; larger End - Start values are annotation errors

CATEGORIES_ZH = {
    "中性": "neutral", "轻松": "relaxed", "疑惑": "puzzled", "紧张": "nervous", "高兴": "happy", "满意": "satisfied",
    "不满": "dissatisfied", "怀疑": "suspicious", "欣赏": "appreciative", "惊讶": "surprised", "尴尬": "embarrassed",
    "好奇": "curious", "疲惫": "tired", "后悔": "regretful", "沮丧": "dejected", "生气": "angry", "感激": "grateful",
    "害怕": "afraid",
}


def parse_time(s) -> float:
    """'00:01:51.100000' | '01:51.1' | '00:02:07' -> seconds."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return np.nan
    if hasattr(s, "hour"):  # datetime.time from openpyxl
        return s.hour * 3600 + s.minute * 60 + s.second + s.microsecond / 1e6
    try:
        parts = [float(p) for p in str(s).strip().split(":")]
    except ValueError:  # 'Null' etc.
        return np.nan
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def hidden_va_from_category(category: str, intensity: float | None):
    """구현 필요: definition of the hidden (self) VA for Werewolf-XL. Decide after discussion; see docs/DATASETS.md."""
    raise NotImplementedError("Werewolf-XL hidden VA definition is pending (categorical self-report vs PAD observers)")


def load_self_reports(raw: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((raw / "labels" / "self_report").glob("session*/*_*_*_*.csv")):
        parts = f.stem.split("_")  # SS_PP_gender_role
        d = pd.read_csv(f, encoding="utf-8-sig")
        d["session"], d["player"], d["game_role"] = parts[0], parts[1], parts[3]
        rows.append(d)
    if not rows:
        return pd.DataFrame(columns=["session", "player", "t", "category", "intensity"])
    d = pd.concat(rows, ignore_index=True)
    d["t"] = d["start"].map(parse_time)
    d["category"] = d["affection"].map(lambda x: CATEGORIES_ZH.get(str(x).strip(), str(x).strip()))
    return d[["session", "player", "game_role", "t", "category", "intensity"]].sort_values(["session", "player", "t"])


def align_self_reports(units: pd.DataFrame, sr: pd.DataFrame) -> pd.DataFrame:
    """For each clip, the last self-report event strictly before the clip start (state persists until changed).

    This rule reproduces the official `Categorical` column for 99.4 % of clips (event <= end: 94.3 %), so it is the
    rule the dataset authors used; intensity is taken from the same event.
    """
    out = units.copy()
    out["sr_category"], out["hid_intensity"], out["game_role"], out["hid_age"] = None, np.nan, None, np.nan
    for (s, p), g in out.groupby(["session", "player"]):
        e = sr[(sr.session == s) & (sr.player == p)]
        if e.empty:
            continue
        idx = np.searchsorted(e.t.to_numpy(), g.start.to_numpy(), side="left") - 1
        ok = idx >= 0
        out.loc[g.index[ok], "sr_category"] = e.category.to_numpy()[idx[ok]]
        out.loc[g.index[ok], "hid_intensity"] = e.intensity.to_numpy()[idx[ok]]
        # seconds since that report: the self-report is a state that persists until changed, so old reports are stale
        out.loc[g.index[ok], "hid_age"] = g.start.to_numpy()[ok] - e.t.to_numpy()[idx[ok]]
        out.loc[g.index, "game_role"] = e.game_role.iloc[0]
    return out


def build_units(raw: Path) -> pd.DataFrame:
    raw = Path(raw)
    x = pd.read_excel(raw / "labels" / "emotion_labels.xlsx")
    vn = x["VideoName"].astype(str).str.split("_", expand=True)
    x["session"], x["player"], x["clip"] = vn[0].str.zfill(2), vn[1].str.zfill(2), vn[2].astype(int)
    x["start"], x["end"] = x["Start"].map(parse_time), x["End"].map(parse_time)
    # Release errors: 172 rows without End, and session 02 / player 09 has speaker ids ('3', '2_3') in End (126 rows,
    # end < start). Every clip is its own mp4, so media is read to the end of the file (end = NaN) for these rows.
    bad = ~(x["end"] > x["start"]) | (x["end"] - x["start"] > MAX_CLIP_SEC)
    x["time_ok"] = ~bad
    x.loc[bad, "end"] = np.nan
    P = x[[f"Rater{k}_Pleasure" for k in range(1, 5)]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    A = x[[f"Rater{k}_Arousal" for k in range(1, 5)]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    slots = pd.read_csv(raw / "participants" / "participant_slots.csv", dtype=str)
    slot_id = {(r.session.zfill(2), r.player.zfill(2)): r.participant_id for r in slots.itertuples()
               if isinstance(r.participant_id, str) and r.participant_id}
    df = pd.DataFrame({
        "unit_id": x["VideoName"].astype(str), "session": x["session"], "player": x["player"], "order": x["clip"],
        "start": x["start"], "end": x["end"],
        "role": x["Group"].astype(str).str.strip().str.lower(),
        "speaker_slot": x["Speaker"].astype(str),
        "vis_valence": to_norm(np.nanmean(P, 1), LO, HI), "vis_arousal": to_norm(np.nanmean(A, 1), LO, HI),
        "vis_sd_valence": np.nanstd(P, 1) / 2.0, "vis_sd_arousal": np.nanstd(A, 1) / 2.0,
        "vis_n": np.isfinite(P).sum(1),
        "time_ok": x["time_ok"],
        "hid_category": x["Categorical"].map(lambda c: CATEGORIES_ZH.get(str(c).strip(), None)),
    })
    df["seq_id"] = df.session + "_" + df.player
    df["group_id"] = "S" + df.session
    df["subject_id"] = [slot_id.get((s, p), f"S{s}P{p}") for s, p in zip(df.session, df.player)]
    vroot = raw / "video" / "player_view"
    df["video_path"] = [str(vroot / f"session{s}" / f"player{p}" / f"{u}.mp4") for s, p, u in
                        zip(df.session, df.player, df.unit_id)]
    df["video_start"], df["video_end"] = 0.0, df.end - df.start          # NaN (bad End) -> whole clip file
    df["audio_path"], df["audio_start"], df["audio_end"] = df.video_path, 0.0, df.end - df.start
    df["face_region"] = "full"
    df = align_self_reports(df, load_self_reports(raw))
    df["sr_agree"] = df.sr_category == df.hid_category
    # hidden VA intentionally left NaN (구현 필요) — see module docstring
    return finalize(df, "werewolf")
