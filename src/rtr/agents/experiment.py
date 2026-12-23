"""Stage-3 experiment driver: generate -> judge -> export (configs/experiments/stage3.yaml).

Outputs per dataset: <root>/results/<exp>/<dataset>/
  responses.jsonl          one line per (item, condition)
  judgments.jsonl          pointwise rubric scores (+ pairwise outcomes when pairwise: true)
  judge_summary.csv / .md  mean ± sd, Holm-corrected Wilcoxon vs routed, automatic metrics, pairwise win rates
  human_eval/              blinded sheet + key file (step export)
Backends are loaded lazily and released between steps so a generator and a judge model never share GPU memory.
"""
from __future__ import annotations

import gc
from pathlib import Path

import pandas as pd

from .backend import make_backend
from .human_eval import export_blinded
from .judge import auto_metrics, judge_pairwise, judge_pointwise, summarize, write_jsonl
from .pipeline import generate, load_routes, read_jsonl, select_items
from .prompts import CONDITIONS


def _root(exp: dict) -> Path:
    if exp.get("_root"):
        return Path(exp["_root"])
    from ..config import work_root

    return work_root()


def _release(backend) -> None:
    del backend
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_stage3(exp: dict, step: str | None = None, limit: int | None = None) -> None:
    root = _root(exp)
    steps = [step] if step else ["generate", "judge", "export"]
    conds = exp.get("conditions", CONDITIONS)
    n_items = limit or exp.get("n_items", 300)
    out_dirs = {ds: root / "results" / exp["name"] / ds for ds in exp["datasets"]}

    if "generate" in steps:
        backend = make_backend(exp.get("backend", {"kind": "echo"}))
        for ds, od in out_dirs.items():
            R = load_routes(root, exp.get("source_exp", "router"), ds, exp.get("method", "ours"), exp.get("seed", 0))
            items = select_items(R, n_items, exp.get("seed", 0))
            df = generate(R, items, conds, backend, od / "responses.jsonl", ds, exp.get("context_turns", 6),
                          exp.get("generation", {}))
            print(f"[stage3/generate] {ds}: {items.unit_id.nunique()} items x {len(conds)} conditions -> {len(df)} responses")
        _release(backend)

    if "judge" in steps:
        judge = make_backend(exp.get("judge", {"kind": "echo"}))
        for ds, od in out_dirs.items():
            resp = read_jsonl(od / "responses.jsonl")
            point = judge_pointwise(resp, judge)
            pair = judge_pairwise(resp, judge) if exp.get("pairwise", True) and "routed" in set(resp.condition) else None
            write_jsonl(pd.concat([point, pair], ignore_index=True) if pair is not None else point, od / "judgments.jsonl")
            S, md = summarize(point, pair, auto_metrics(resp))
            S.to_csv(od / "judge_summary.csv", index=False)
            (od / "judge_summary.md").write_text(f"# Stage 3 judge summary: {ds}\n\n{md}\n", encoding="utf-8")
            print(f"[stage3/judge] {ds}\n{md}")
        _release(judge)

    if "export" in steps:
        for ds, od in out_dirs.items():
            sheet, key = export_blinded(read_jsonl(od / "responses.jsonl"), od / "human_eval", exp.get("seed", 0))
            print(f"[stage3/export] {ds}: {sheet} (key: {key})")
