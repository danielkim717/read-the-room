"""Stage-3 experiment driver: generate -> epitome -> judge -> export (configs/experiments/stage3.yaml).

Outputs per dataset: <root>/results/<exp>/<dataset>/
  responses.jsonl          one line per (item, condition)
  epitome.csv              EPITOME levels from the trained classifiers (ER / IP / EX, 0-2; total 0-6)
  epitome_llm.csv          the judge LLM's EPITOME levels (epitome.llm_check) + epitome_agreement.csv (κ)
  judgments.jsonl          pointwise rubric scores (+ pairwise outcomes when pairwise: true)
  judge_summary.csv / .md  rubric + EPITOME: mean ± sd, Holm-corrected Wilcoxon vs routed, automatic metrics,
                           pairwise win rates (rebuilt after the epitome and judge steps from whatever exists)
  human_eval/              blinded sheet + key file (step export)
Backends are loaded lazily and released between steps so a generator and a judge model never share GPU memory.
"""
from __future__ import annotations

import gc
from pathlib import Path

import pandas as pd

from .backend import make_backend
from .human_eval import export_blinded
from .judge import RUBRIC, auto_metrics, judge_pairwise, judge_pointwise, summarize, write_jsonl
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


def epitome_dir(exp: dict, root: Path) -> Path:
    d = (exp.get("epitome") or {}).get("model_dir")
    return Path(d) if d else Path(root) / "models" / "epitome"


def _seekers(resp: pd.DataFrame) -> list:
    return resp["transcript"].tolist() if "transcript" in resp else [None] * len(resp)


def write_summary(od: Path, ds: str, ours: str = "routed") -> None:
    """judge_summary.{csv,md} from the rubric judgments and EPITOME scores that exist in `od`."""
    resp = read_jsonl(od / "responses.jsonl")
    key = ["unit_id", "condition"]
    point, pair = resp[key].copy(), None
    if (od / "judgments.jsonl").exists():
        J = read_jsonl(od / "judgments.jsonl")
        P = J[J.kind == "pointwise"] if "kind" in J else J
        point = point.merge(P[key + [k for k in RUBRIC if k in P]], on=key, how="left")
        if "kind" in J and (J.kind == "pairwise").any():
            pair = J[J.kind == "pairwise"]
    for f in ("epitome.csv", "epitome_llm.csv"):
        if (od / f).exists():
            E = pd.read_csv(od / f)
            point = point.merge(E.drop(columns=[c for c in E if c in point and c not in key]), on=key, how="left")
    from .epitome import SCORE_COLS

    metrics = [k for k in RUBRIC + SCORE_COLS + [f"llm_{c}" for c in SCORE_COLS] if k in point]
    if not metrics:
        return
    S, md = summarize(point, pair, auto_metrics(resp), ours, metrics)
    S.to_csv(od / "judge_summary.csv", index=False)
    extra = ""
    if (od / "epitome_agreement.csv").exists():
        A = pd.read_csv(od / "epitome_agreement.csv")
        extra = "\n\nEPITOME classifier vs judge LLM (quadratic-weighted κ, exact agreement):\n\n" + "\n".join(
            ["| mechanism | n | κ | exact |", "|---|---|---|---|"] +
            [f"| {r.mechanism} | {r.n} | {r.kappa_quadratic:.2f} | {r.exact:.2f} |" for r in A.itertuples()])
    (od / "judge_summary.md").write_text(f"# Stage 3 judge summary: {ds}\n\n{md}{extra}\n", encoding="utf-8")
    print(f"[stage3/summary] {ds}\n{md}{extra}")


def run_stage3(exp: dict, step: str | None = None, limit: int | None = None) -> None:
    root = _root(exp)
    ecfg = exp.get("epitome") or {}
    steps = [step] if step else ["generate"] + (["epitome"] if ecfg.get("enabled") else []) + ["judge", "export"]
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

    if "epitome" in steps:
        from .epitome import score_pairs

        for ds, od in out_dirs.items():
            resp = read_jsonl(od / "responses.jsonl")
            E = score_pairs(_seekers(resp), resp["response"].tolist(), epitome_dir(exp, root),
                            ecfg.get("device", "cuda"), ecfg.get("batch_size", 64))
            E.insert(0, "condition", resp["condition"].to_numpy())
            E.insert(0, "unit_id", resp["unit_id"].to_numpy())
            E.to_csv(od / "epitome.csv", index=False)
            print(f"[stage3/epitome] {ds}: {len(E)} responses scored -> {od / 'epitome.csv'}")
            write_summary(od, ds)

    if "judge" in steps:
        judge = make_backend(exp.get("judge", {"kind": "echo"}))
        for ds, od in out_dirs.items():
            resp = read_jsonl(od / "responses.jsonl")
            point = judge_pointwise(resp, judge)
            pair = judge_pairwise(resp, judge) if exp.get("pairwise", True) and "routed" in set(resp.condition) else None
            write_jsonl(pd.concat([point, pair], ignore_index=True) if pair is not None else point, od / "judgments.jsonl")
            if ecfg.get("llm_check"):
                from .epitome import agreement, score_llm

                L = score_llm(_seekers(resp), resp["response"].tolist(), judge)
                L.insert(0, "condition", resp["condition"].to_numpy())
                L.insert(0, "unit_id", resp["unit_id"].to_numpy())
                L.to_csv(od / "epitome_llm.csv", index=False)
                if (od / "epitome.csv").exists():
                    agreement(pd.read_csv(od / "epitome.csv").merge(L, on=["unit_id", "condition"])).to_csv(
                        od / "epitome_agreement.csv", index=False)
            write_summary(od, ds)
        _release(judge)

    if "export" in steps:
        for ds, od in out_dirs.items():
            sheet, key = export_blinded(read_jsonl(od / "responses.jsonl"), od / "human_eval", exp.get("seed", 0))
            print(f"[stage3/export] {ds}: {sheet} (key: {key})")
