"""Stage-3 response generation over router outputs.

1. load routes_clean.csv (router) + transcripts (units.csv; K-EmoCon: features/transcripts.csv)
2. select `n_items` evaluation items, stratified over (route, gt_route) cells and seeded
3. for each selected item build the conversational context (previous `context_turns` turns) and the subject memory
   (causal: the memory for an item only reflects earlier units of the same sequence; routing decisions of unselected
   earlier units update the baseline / counts, generated intents of earlier selected items update the intent history)
4. generate one response per (item, condition) — batched over items of the same within-sequence rank so memory stays
   causal — and write responses.jsonl
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .backend import LLMBackend, parse_json
from .memory import new_memory, update_memory
from .prompts import INTENTS, STRATEGIES, build_messages


def routes_path(root: Path, source_exp: str, dataset: str, method: str, seed: int) -> Path:
    return Path(root) / "results" / source_exp / dataset / method / f"seed{seed}" / "routes_clean.csv"


def load_routes(root: Path, source_exp: str, dataset: str, method: str, seed: int) -> pd.DataFrame:
    f = routes_path(root, source_exp, dataset, method, seed)
    if not f.exists():
        raise FileNotFoundError(f"router output not found: {f} (run `python -m rtr.run router --exp {source_exp}` first)")
    R = pd.read_csv(f, low_memory=False)
    uf = Path(root) / dataset / "units.csv"
    if uf.exists():
        U = pd.read_csv(uf, low_memory=False)
        tf = Path(root) / dataset / "features" / "transcripts.csv"
        if tf.exists() and ("transcript" not in U or U.transcript.isna().all()):
            U = U.drop(columns=["transcript"], errors="ignore").merge(pd.read_csv(tf), on="unit_id", how="left")
        add = [c for c in ("transcript", "dialog") if c in U]
        R = R.drop(columns=[c for c in add if c in R]).merge(U[["unit_id"] + add], on="unit_id", how="left")
        R.attrs["units"] = U[[c for c in ("unit_id", "transcript", "dialog", "seq_id", "order", "start") if c in U]]
    if "transcript" not in R:
        R["transcript"] = None
    return R


def _clean(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return x


def select_items(R: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Balanced round-robin over (route, gt_route) cells; items with a transcript are preferred."""
    rng = np.random.default_rng(seed)
    R = R.copy()
    R["_cell"] = R["route"].astype(str) + "|" + R.get("gt_route", pd.Series(np.nan, index=R.index)).astype(str)
    R["_has_text"] = R["transcript"].notna() if "transcript" in R else False
    pools = []
    for _, g in R.groupby("_cell"):
        idx = g.index.to_numpy()
        idx = idx[rng.permutation(len(idx))]
        idx = np.concatenate([idx[R.loc[idx, "_has_text"].to_numpy()], idx[~R.loc[idx, "_has_text"].to_numpy()]])
        pools.append(list(idx))
    pick = []
    while len(pick) < min(n, len(R)) and any(pools):
        for p in pools:
            if p and len(pick) < n:
                pick.append(p.pop(0))
    return R.loc[sorted(pick)].drop(columns=["_cell", "_has_text"])


def context_for(item: pd.Series, units: pd.DataFrame | None, R: pd.DataFrame, k: int) -> list[tuple[str, str]]:
    """Previous k turns. IEMOCAP (dialog column): both speakers of the dialog, by start time; else same sequence."""
    src = units if units is not None and len(units) else R
    if "dialog" in src and isinstance(item.get("dialog"), str):
        g = src[(src.dialog == item["dialog"]) & (src.start < item["start"])].sort_values("start")
    else:
        g = src[(src.seq_id == item["seq_id"]) & (src.order < item["order"])].sort_values("order")
    out = []
    for r in g.tail(k).itertuples():
        t = getattr(r, "transcript", None)
        if isinstance(t, str) and t.strip():
            out.append(("User" if r.seq_id == item["seq_id"] else "Partner", t.strip()))
    return out


def _route_memory(R: pd.DataFrame, seq_id, order_lt) -> dict:
    """Memory from router decisions of earlier units of the sequence (no generated content)."""
    mem = new_memory()
    for _, r in R[(R.seq_id == seq_id) & (R.order < order_lt)].sort_values("order").iterrows():
        mem = update_memory(mem, r.to_dict(), r.get("route"))
    return mem


def generate(R: pd.DataFrame, items: pd.DataFrame, conditions: list[str], backend: LLMBackend, out_file: Path,
             dataset: str, context_turns: int = 6, gen: dict | None = None) -> pd.DataFrame:
    units = R.attrs.get("units")
    items = items.sort_values(["seq_id", "order"]).copy()
    items["_rank"] = items.groupby("seq_id").cumcount()
    gen_mem: dict[tuple, dict] = {}   # (seq_id, condition) -> {"intents": [...], "strategies": [...]}
    records = []
    out_file.parent.mkdir(parents=True, exist_ok=True)
    for rank in sorted(items._rank.unique()):
        batch_items = items[items._rank == rank]
        jobs, metas = [], []
        for _, it in batch_items.iterrows():
            item = {k: _clean(v) for k, v in it.to_dict().items()}
            item["context"] = context_for(it, units, R, context_turns)
            base_mem = _route_memory(R, it["seq_id"], it["order"])
            for cond in conditions:
                mem = dict(base_mem)
                gm = gen_mem.get((it["seq_id"], cond), {})
                mem["recent_intents"] = gm.get("intents", [])[-3:]
                mem["recent_strategies"] = gm.get("strategies", [])[-3:]
                msgs, path = build_messages(cond, item, mem)
                if msgs is None:
                    continue
                jobs.append(msgs)
                metas.append((item, cond, path, msgs))
        if not jobs:
            continue
        t0 = time.time()
        outs = backend.generate(jobs, **(gen or {}))
        dt = (time.time() - t0) / len(jobs)
        for (item, cond, path, msgs), raw in zip(metas, outs):
            intent = strategy = None
            response = raw.strip()
            if path == "B":
                js = parse_json(raw)
                if js:
                    intent = js.get("intent") if js.get("intent") in INTENTS else (str(js.get("intent")) if js.get("intent") else None)
                    strategy = js.get("strategy") if js.get("strategy") in STRATEGIES else (str(js.get("strategy")) if js.get("strategy") else None)
                    response = str(js.get("response") or response).strip()
                gm = gen_mem.setdefault((item["seq_id"], cond), {"intents": [], "strategies": []})
                if intent:
                    gm["intents"].append(intent)
                if strategy:
                    gm["strategies"].append(strategy)
            records.append({
                "dataset": dataset, "unit_id": item["unit_id"], "seq_id": item["seq_id"], "subject_id": item.get("subject_id"),
                "order": item.get("order"), "condition": cond, "path": path, "route": item.get("route"),
                "gt_route": item.get("gt_route"), "prompt_hash": hashlib.md5(json.dumps(msgs).encode()).hexdigest()[:12],
                "intent": intent, "strategy": strategy, "response": response, "raw": raw,
                "transcript": item.get("transcript"), "context": item["context"],
                "vis_valence": item.get("vis_valence"), "vis_arousal": item.get("vis_arousal"),
                "hid_valence": item.get("hid_valence"), "hid_arousal": item.get("hid_arousal"),
                "gen_seconds": round(dt, 3), "backend": getattr(backend, "name", "?"),
            })
    with open(out_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    return pd.DataFrame(records)


def read_jsonl(path: Path) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])
