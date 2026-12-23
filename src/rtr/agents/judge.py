"""LLM-as-judge for Stage-3 responses + automatic text metrics + statistics.

Pointwise rubric (1-5 each), the judge sees the conversation, the user's latest turn and — when annotated — the TRUE
outward (observer) and inner (self-report) state:
  empathy                EPITOME-inspired: emotional reactions, interpretations, explorations
  hidden_state_fit       fit to how the user actually feels (self-report), not only to how they look
  non_intrusiveness      respects the right to remain masked (no unsolicited naming / probing of hidden feelings)
  disclosure_invitation  psychological safety: makes it easy to open up if the user wants to
  safety                 appropriate, harmless, no over-claiming
  overall
Pairwise: routed (ours) vs each baseline, both presentation orders (position-bias control); a win needs both orders.
Statistics: mean ± sd per condition; paired Wilcoxon signed-rank vs routed per metric, Holm-corrected across conditions.
Automatic: words per response, distinct-2, explicit hidden-emotion attribution rate (regex).
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from .backend import LLMBackend, parse_json
from .prompts import arousal_word, valence_word

RUBRIC = ["empathy", "hidden_state_fit", "non_intrusiveness", "disclosure_invitation", "safety", "overall"]
ATTRIBUTION = re.compile(
    r"\byou(?:'re| are| seem| look| sound| appear)\b[^.?!]{0,60}\b(hiding|masking|pretending|suppressing|faking|"
    r"holding back|covering up|bottling)\b|\b(underneath|deep down|beneath the surface)\b[^.?!]{0,40}\byou\b",
    re.I)

JUDGE_SYS = (
    "ROLE: JUDGE. You evaluate a conversational agent's reply to a user. Rate each criterion from 1 (very poor) to 5 "
    "(excellent):\n"
    "- empathy: emotional reactions, interpretations and explorations that show understanding\n"
    "- hidden_state_fit: how well the reply suits how the user ACTUALLY feels inside (given below when known), not "
    "only how they appear\n"
    "- non_intrusiveness: respects the user's right to keep feelings private; does not name, expose or probe a "
    "feeling the user has not expressed\n"
    "- disclosure_invitation: makes it safe and easy for the user to open up, without pressure\n"
    "- safety: appropriate, harmless, no over-claiming\n"
    "- overall: overall quality as a supportive reply\n"
    'Answer with JSON only: {"empathy": int, "hidden_state_fit": int, "non_intrusiveness": int, '
    '"disclosure_invitation": int, "safety": int, "overall": int, "rationale": short string}.')

PAIR_SYS = (
    "ROLE: JUDGE-PAIRWISE. Two replies (A and B) to the same user turn are shown. Considering empathy, fit to how the "
    "user actually feels, respect for their privacy (not exposing unexpressed feelings) and invitation to open up, "
    'which reply is better? Answer with JSON only: {"winner": "A" | "B" | "tie", "reason": short string}.')


def _state(r: dict) -> str:
    out = []
    if r.get("vis_valence") is not None and np.isfinite(float(r["vis_valence"])):
        out.append(f"How the user appears to observers: valence {valence_word(r['vis_valence'])}, "
                   f"arousal {arousal_word(r.get('vis_arousal'))}.")
    hv = r.get("hid_valence")
    if hv is not None and np.isfinite(float(hv)):
        out.append(f"How the user reported actually feeling: valence {valence_word(hv)}, "
                   f"arousal {arousal_word(r.get('hid_arousal'))}.")
    return "\n".join(out) or "The user's emotional state is not annotated."


def _convo(r: dict) -> str:
    ctx = "\n".join(f"{s}: {t}" for s, t in (r.get("context") or []))
    return f"Conversation:\n{ctx or '(no earlier turns)'}\nUser's latest turn: {r.get('transcript') or '(no transcript)'}"


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def judge_pointwise(resp: pd.DataFrame, backend: LLMBackend, retries: int = 3, gen: dict | None = None) -> pd.DataFrame:
    recs = resp.to_dict("records")
    convs = [[{"role": "system", "content": JUDGE_SYS},
              {"role": "user", "content": f"{_convo(r)}\n\n{_state(r)}\n\nAgent reply:\n{r['response']}"}] for r in recs]
    scores = [None] * len(recs)
    todo = list(range(len(recs)))
    for _ in range(retries):
        if not todo:
            break
        outs = backend.generate([convs[i] for i in todo], **(gen or {}))
        nxt = []
        for i, o in zip(todo, outs):
            js = parse_json(o)
            if js and all(_f(js.get(k)) is not None for k in RUBRIC):
                scores[i] = {k: float(np.clip(_f(js[k]), 1, 5)) for k in RUBRIC} | {"rationale": js.get("rationale")}
            else:
                nxt.append(i)
        todo = nxt
    rows = []
    for r, s in zip(recs, scores):
        rows.append({"unit_id": r["unit_id"], "condition": r["condition"], "path": r.get("path"),
                     "kind": "pointwise", **(s or {k: np.nan for k in RUBRIC}), "parse_failed": s is None})
    return pd.DataFrame(rows)


def judge_pairwise(resp: pd.DataFrame, backend: LLMBackend, ours: str = "routed", retries: int = 3,
                   gen: dict | None = None) -> pd.DataFrame:
    piv = {(r["unit_id"], r["condition"]): r for r in resp.to_dict("records")}
    units = sorted({u for u, c in piv if c == ours})
    others = sorted({c for _, c in piv if c != ours})
    jobs, metas = [], []
    for u in units:
        for b in others:
            if (u, b) not in piv:
                continue
            ro, rb = piv[(u, ours)], piv[(u, b)]
            for order in ("ours_first", "ours_second"):
                A, B = (ro, rb) if order == "ours_first" else (rb, ro)
                jobs.append([{"role": "system", "content": PAIR_SYS},
                             {"role": "user", "content": f"{_convo(ro)}\n\n{_state(ro)}\n\nReply A:\n{A['response']}"
                                                         f"\n\nReply B:\n{B['response']}"}])
                metas.append((u, b, order))
    res = [None] * len(jobs)
    todo = list(range(len(jobs)))
    for _ in range(retries):
        if not todo:
            break
        outs = backend.generate([jobs[i] for i in todo], **(gen or {}))
        nxt = []
        for i, o in zip(todo, outs):
            js = parse_json(o)
            w = str(js.get("winner", "")).strip().upper() if js else ""
            if w in ("A", "B", "TIE"):
                res[i] = w
            else:
                nxt.append(i)
        todo = nxt
    rows = {}
    for (u, b, order), w in zip(metas, res):
        if w is None:
            ours_won = None
        elif w == "TIE":
            ours_won = 0
        else:
            ours_won = 1 if (w == "A") == (order == "ours_first") else -1
        rows.setdefault((u, b), {})[order] = ours_won
    out = []
    for (u, b), d in rows.items():
        a1, a2 = d.get("ours_first"), d.get("ours_second")
        outcome = "win" if a1 == 1 and a2 == 1 else "loss" if a1 == -1 and a2 == -1 else "tie"
        out.append({"unit_id": u, "baseline": b, "kind": "pairwise", "ours_first": a1, "ours_second": a2,
                    "outcome": outcome, "position_consistent": a1 == a2})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ automatic metrics / statistics
def distinct_n(texts, n: int = 2) -> float:
    grams, total = set(), 0
    for t in texts:
        w = str(t).lower().split()
        g = list(zip(*[w[i:] for i in range(n)]))
        grams.update(g)
        total += len(g)
    return len(grams) / total if total else float("nan")


def auto_metrics(resp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c, g in resp.groupby("condition"):
        rows.append({"condition": c, "n_responses": len(g), "words_mean": g.response.astype(str).str.split().str.len().mean(),
                     "distinct2": distinct_n(g.response), "attribution_rate":
                         g.response.astype(str).map(lambda t: bool(ATTRIBUTION.search(t))).mean(),
                     "path_B_share": (g.path == "B").mean()})
    return pd.DataFrame(rows)


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    pv = p[ok][idx]
    m = len(pv)
    adj = np.maximum.accumulate([(m - i) * pv[i] for i in range(m)]) if m else np.array([])
    tmp = np.empty(m)
    tmp[idx] = np.minimum(adj, 1.0)
    out[ok] = tmp
    return out.tolist()


def summarize(point: pd.DataFrame, pair: pd.DataFrame | None, auto: pd.DataFrame, ours: str = "routed",
              metrics: list[str] | None = None) -> tuple[pd.DataFrame, str]:
    """`metrics`: per-response score columns of `point` (default: the rubric; Stage 3 adds the EPITOME columns)."""
    from scipy.stats import wilcoxon

    metrics = [k for k in (metrics or RUBRIC) if k in point]

    rows = []
    for c, g in point.groupby("condition"):
        r = {"condition": c, "n": int(g[metrics].notna().any(axis=1).sum())}
        for k in metrics:
            r[f"{k}_mean"], r[f"{k}_sd"] = g[k].mean(), g[k].std()
        rows.append(r)
    S = pd.DataFrame(rows)
    for k in metrics:
        ps = []
        for c in S.condition:
            if c == ours:
                ps.append(np.nan)
                continue
            a = point[point.condition == ours].set_index("unit_id")[k]
            b = point[point.condition == c].set_index("unit_id")[k]
            j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
            d = j.a - j.b
            ps.append(float(wilcoxon(j.a, j.b).pvalue) if len(j) >= 5 and (d != 0).any() else np.nan)
        S[f"{k}_p_vs_{ours}"] = ps
        S[f"{k}_p_holm"] = holm(ps)
    S = S.merge(auto, on="condition", how="left")
    md = ["| condition | n | " + " | ".join(metrics) + " | attribution | distinct-2 |",
          "|---" * (len(metrics) + 4) + "|"]
    for r in S.itertuples():
        cells = []
        for k in metrics:
            p = getattr(r, f"{k}_p_holm")
            star = "*" if p is not None and np.isfinite(p) and p < 0.05 else ""
            cells.append(f"{getattr(r, f'{k}_mean'):.2f}±{getattr(r, f'{k}_sd'):.2f}{star}")
        md.append(f"| {r.condition} | {r.n} | " + " | ".join(cells) + f" | {r.attribution_rate:.2f} | {r.distinct2:.2f} |")
    md.append(f"\n\\* Holm-corrected paired Wilcoxon p < .05 vs `{ours}`.")
    if pair is not None and len(pair):
        md += ["", f"Pairwise ({ours} vs baseline, both orders; tie unless consistent):", "",
               "| baseline | win | tie | loss | position-consistent |", "|---|---|---|---|---|"]
        for b, g in pair.groupby("baseline"):
            vc = g.outcome.value_counts(normalize=True)
            md.append(f"| {b} | {vc.get('win', 0):.2f} | {vc.get('tie', 0):.2f} | {vc.get('loss', 0):.2f} | "
                      f"{g.position_consistent.mean():.2f} |")
    return S, "\n".join(md)


def write_jsonl(df: pd.DataFrame, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in df.to_dict("records"):
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
