"""Router experiment: route Stage-1 predictions under a grid of router settings and noise conditions.

configs/experiments/router.yaml
  source_exp   Stage-1 experiment whose runs are routed (results/<source_exp>/<dataset>/main/<method>/seed<k>)
  methods      Δ̂ sources: trained runs (ours, joint, mult, ...) and derived ones (indep) — derived only for 'clean'
  grid         score x gate x tau_rule combinations evaluated on clean data
  primary      the setting whose routes feed Stage 3 (routes_clean.csv + stage2_records.jsonl)
  noise        conditions for the noise-induced-conflict study (primary setting, thresholds fitted on CLEAN val)
Outputs: results/<exp>/<dataset>/<method>/seed<k>/routes_<condition>.csv, stage2_records.jsonl,
         results/<exp>/router_long.csv, results/<exp>/summary.md
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import work_root
from ..stage1.evaluate import derive_methods
from .records import write_jsonl
from .router import RouterConfig, apply, fit, route_metrics, route_predictions

DEFAULT_GRID = {"score": ["lcb", "raw", "figure"], "gate": ["none", "reliability", "sigma"], "tau_rule": ["conformal", "f1"]}
PRIMARY = {"score": "lcb", "gate": "reliability", "tau_rule": "conformal"}


def _cfg(d: dict, exp: dict, delta: float) -> RouterConfig:
    return RouterConfig(score=d["score"], gate=d["gate"], tau_rule=d["tau_rule"], alpha=exp.get("alpha", 0.1),
                        coverage=exp.get("coverage", 0.9), k_sigma=exp.get("k_sigma", 1.0), delta_norm=delta)


def _tag(d: dict) -> str:
    return f"{d['score']}|{d['gate']}|{d['tau_rule']}"


def run_router_experiment(exp: dict) -> pd.DataFrame:
    from ..experiments.stage1_runner import _data

    root = Path(exp["_root"]) if exp.get("_root") else work_root()
    grid = exp.get("grid", DEFAULT_GRID)
    combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    primary = {**PRIMARY, **exp.get("primary", {})}
    conds = exp.get("noise", {}).get("conditions", ["clean"])
    rows = []
    for ds in exp["datasets"]:
        src = root / "results" / exp["source_exp"] / ds / "main"
        if not src.exists():
            print(f"[router skip {ds}] {src} missing")
            continue
        units, store, dcfg = _data(ds, root)
        for seed in exp.get("seeds", [0]):
            runs = {}
            for m in [p.name for p in src.iterdir() if p.is_dir()]:
                f = src / m / f"seed{seed}" / "predictions.csv"
                if f.exists():
                    runs[m] = pd.read_csv(f, low_memory=False)
            table = derive_methods(runs, None)
            for m in exp["methods"]:
                if m not in table:
                    continue
                P = table[m]
                out = root / "results" / exp["name"] / ds / m / f"seed{seed}"
                out.mkdir(parents=True, exist_ok=True)
                delta = _delta(src / m / f"seed{seed}")
                if "pred_d_valence" not in P or P.pred_d_valence.isna().all():
                    continue
                for d in combos:  # clean grid
                    R = route_predictions(P, _cfg(d, exp, delta))
                    rows.append({"dataset": ds, "method": m, "seed": seed, "setting": _tag(d), "condition": "clean",
                                 **_flat(route_metrics(R))})
                    if d == primary:
                        R.to_csv(out / "routes_clean.csv", index=False)
                        write_jsonl(R, ds, out / "stage2_records.jsonl")
                noisy = [c for c in conds if c != "clean"]
                run_dir = src / m / f"seed{seed}"
                if noisy and (run_dir / "train_log.json").exists():
                    from .noise import predict_under_noise

                    preds = predict_under_noise(run_dir, units, store, dcfg, ["clean"] + noisy,
                                                exp.get("device", "auto"), seed)
                    clean_val = preds["clean"]
                    for cond in noisy:
                        for gate in ("none", primary["gate"]):
                            d = {**primary, "gate": gate}
                            c = _cfg(d, exp, delta)
                            parts = []
                            for fold, g in preds[cond].groupby("fold"):
                                fv = fit(clean_val[(clean_val.fold == fold) & (clean_val.split == "val")], c)
                                parts.append(apply(g[g.split == "test"], fv, c))
                            R = pd.concat(parts, ignore_index=True)
                            rows.append({"dataset": ds, "method": m, "seed": seed, "setting": _tag(d), "condition": cond,
                                         **_flat(route_metrics(R))})
                            if gate == primary["gate"]:
                                R.to_csv(out / f"routes_{cond}.csv", index=False)
                print(f"[router] {ds}/{m}/seed{seed} done", flush=True)
    L = pd.DataFrame(rows)
    base = root / "results" / exp["name"]
    base.mkdir(parents=True, exist_ok=True)
    L.to_csv(base / "router_long.csv", index=False)
    if len(L):
        cols = ["accuracy", "balanced_acc", "false_B_rate", "B_recall", "F1_B", "coverage", "aurc", "ece"]
        agg = L.groupby(["dataset", "method", "setting", "condition"])[cols].agg(["mean", "std"]).round(3)
        (base / "summary.md").write_text(agg.to_markdown(), encoding="utf-8")
    return L


def _delta(run_dir: Path) -> float:
    import json

    f = run_dir / "train_log.json"
    return json.loads(f.read_text()).get("delta_norm", 0.5) if f.exists() else 0.5


def _flat(m: dict) -> dict:
    out = {k: v for k, v in m.items() if not isinstance(v, dict)}
    for k, v in (m.get("risk_at_cov") or {}).items():
        out[f"risk@{k}"] = v
    return out
