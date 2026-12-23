"""Zero-shot LLM rating baseline (cf. El-Tawil et al., 2026: off-the-shelf LLMs on self-report vs third-party labels).

From the transcript of a unit (+ the previous turns as context) the LLM rates on 1~5
  (a) how the speaker ACTUALLY felt (self-report perspective)  -> pred_hid_*
  (b) how an outside observer would perceive them             -> pred_vis_*
valence and arousal, JSON output, up to 3 attempts per unit. Ratings are mapped to [-1, 1] ((x-3)/2); Δ̂ = hid - vis.
Units without a transcript are skipped. No training -> a single pseudo-fold 'all', split 'test'.
Output: <work_root>/results/baselines/<dataset>/llm_zeroshot/seed0/predictions.csv (Stage-1 prediction format).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..agents.backend import make_backend, parse_json

RATER_SYS = (
    "ROLE: RATER. You read a turn from a recorded conversation and rate the speaker's emotion on two 1-5 scales: "
    "valence (1 = very negative, 3 = neutral, 5 = very positive) and arousal (1 = very calm, 3 = moderate, "
    "5 = very excited/activated). Give two perspectives: (a) how the speaker ACTUALLY felt inside, as they would "
    "report it themselves, and (b) how an outside observer would perceive the speaker. Answer with JSON only: "
    '{"self_valence": int, "self_arousal": int, "observer_valence": int, "observer_arousal": int}.')
KEYS = ["self_valence", "self_arousal", "observer_valence", "observer_arousal"]
LABEL_COLS = ["unit_id", "seq_id", "group_id", "subject_id", "role", "order", "start", "end",
              "vis_valence", "vis_arousal", "hid_valence", "hid_arousal"]


def _units(root: Path, dataset: str) -> pd.DataFrame:
    U = pd.read_csv(Path(root) / dataset / "units.csv", low_memory=False)
    tf = Path(root) / dataset / "features" / "transcripts.csv"
    if tf.exists() and ("transcript" not in U or U.transcript.isna().all()):
        U = U.drop(columns=["transcript"], errors="ignore").merge(pd.read_csv(tf), on="unit_id", how="left")
    return U


def _prompt(U: pd.DataFrame, r: pd.Series, k: int) -> list[dict]:
    from ..agents.pipeline import context_for

    ctx = context_for(r, U, U, k)
    lines = "\n".join(f"{'Speaker' if s == 'User' else 'Other'}: {t}" for s, t in ctx)
    return [{"role": "system", "content": RATER_SYS},
            {"role": "user", "content": f"Earlier turns:\n{lines or '(none)'}\n\nTurn to rate (Speaker): {r.transcript}"}]


def rate_units(U: pd.DataFrame, backend, context_turns: int = 4, retries: int = 3) -> pd.DataFrame:
    rows = [r for _, r in U.iterrows()]
    convs = [_prompt(U, r, context_turns) for r in rows]
    got: list[dict | None] = [None] * len(rows)
    todo = list(range(len(rows)))
    for _ in range(retries):
        if not todo:
            break
        outs = backend.generate([convs[i] for i in todo], temperature=0.0)
        nxt = []
        for i, o in zip(todo, outs):
            js = parse_json(o)
            try:
                got[i] = {k: float(np.clip(float(js[k]), 1, 5)) for k in KEYS}
            except (TypeError, KeyError, ValueError):
                nxt.append(i)
        todo = nxt
    P = U[[c for c in LABEL_COLS if c in U]].reset_index(drop=True).copy()
    for side, pre in (("hid", "self"), ("vis", "observer")):
        for c in ("valence", "arousal"):
            P[f"pred_{side}_{c}"] = [(g[f"{pre}_{c}"] - 3) / 2 if g else np.nan for g in got]
    for c in ("valence", "arousal"):
        P[f"pred_d_{c}"] = P[f"pred_hid_{c}"] - P[f"pred_vis_{c}"]
    P["parse_failed"] = [g is None for g in got]
    return P


def run(dataset: str, exp_name: str = "stage3", limit: int | None = None) -> Path:
    from ..config import work_root
    from ..experiments.config import load_experiment

    exp = load_experiment(exp_name)
    root = Path(exp.get("_root") or work_root())
    U = _units(root, dataset)
    U = U[U.transcript.notna() & (U.transcript.astype(str).str.strip() != "")]
    if limit:
        U = U.head(limit)
    backend = make_backend(exp.get("backend", {"kind": "echo"}))
    P = rate_units(U, backend, exp.get("rating_context_turns", 4))
    P["split"], P["fold"], P["method"], P["seed"], P["dataset"] = "test", "all", "llm_zeroshot", 0, dataset
    out = root / "results" / "baselines" / dataset / "llm_zeroshot" / "seed0" / "predictions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    P.to_csv(out, index=False)
    print(f"[llm_zeroshot] {dataset}: {len(P)} units ({int(P.parse_failed.sum())} unparsed) -> {out}")
    return out
