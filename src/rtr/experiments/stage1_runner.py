"""Run / evaluate a Stage-1 experiment grid (datasets x sweep x methods x seeds)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import work_root
from ..datasets import dataset_config, load_units
from ..features.store import FeatureStore
from ..stage1.evaluate import derive_methods, evaluate_method, summary_table
from ..stage1.train import run_cv
from .config import results_dir, stage1_config, sweep_points

VA = ["valence", "arousal"]


def _data(dataset: str, root: Path | None = None):
    root = root or work_root()
    if dataset == "synthetic":
        from ..datasets.synthetic import CONFIG

        return pd.read_csv(root / "synthetic" / "units.csv"), FeatureStore(root / "synthetic" / "features"), CONFIG
    return load_units(root, dataset), FeatureStore.for_dataset(root, dataset), dataset_config(dataset)


def run_grid(exp: dict, datasets=None, methods=None, seeds=None, force: bool = False, root: Path | None = None) -> None:
    for ds in datasets or exp["datasets"]:
        try:
            units, store, dcfg = _data(ds, root)
        except FileNotFoundError as e:
            print(f"[skip {ds}] {e}")
            continue
        if not (store.root / "unit_ids.txt").exists():
            print(f"[skip {ds}] no features at {store.root} (run `python -m rtr.run features --dataset {ds}`)")
            continue
        for tag, ov in sweep_points(exp):
            cfg = stage1_config(exp, ov)
            for m in exp["methods"]:
                if methods and m["name"] not in methods:
                    continue
                if m.get("mode") == "direct" and m.get("target") == "hid" and not units[["hid_valence", "hid_arousal"]].notna().any().any():
                    print(f"[skip {ds}/{m['name']}] no hidden VA labels (Werewolf-XL: hidden VA 정의 구현 필요)")
                    continue
                for seed in seeds if seeds is not None else exp["seeds"]:
                    out = results_dir(exp["name"], ds, tag, m["name"], seed)
                    if root is not None:
                        out = Path(root) / "results" / exp["name"] / ds / tag / m["name"] / f"seed{seed}"
                    if (out / "predictions.csv").exists() and not force:
                        print(f"[done] {out}")
                        continue
                    run_cv(ds, m, cfg, seed, out, units, store, dcfg)


def _ensemble(preds: list[pd.DataFrame], name: str) -> pd.DataFrame:
    """Deep ensemble over seeds: mean prediction, σ = across-seed sd of Δ̂ (combined with mean evidential σ if present)."""
    key = ["unit_id", "fold", "split"]
    base = preds[0].drop(columns=[c for c in preds[0] if c.startswith(("pred_", "sigma_", "mc_", "u_"))])
    stack = {c: np.stack([p.set_index(key).loc[base.set_index(key).index, c].to_numpy() for p in preds])
             for c in preds[0] if c.startswith(("pred_", "sigma_", "u_"))}
    out = base.copy()
    for c, a in stack.items():
        out[c] = a.mean(0)
    for c in VA:
        if f"pred_d_{c}" in stack:
            ep = stack[f"pred_d_{c}"].std(0)
            al = stack[f"sigma_d_{c}"].mean(0) if f"sigma_d_{c}" in stack else 0.0
            out[f"sigma_d_{c}"] = np.sqrt(ep ** 2 + np.asarray(al) ** 2)
    out["method"], out["seed"] = name, -1
    return out


def evaluate_grid(exp: dict, datasets=None, root: Path | None = None) -> dict:
    root = Path(root) if root else work_root()
    all_res, rows = {}, []
    for ds in datasets or exp["datasets"]:
        try:
            units = _data(ds, root)[0]
        except FileNotFoundError:
            continue
        from ..stage1.units import add_targets

        for tag, ov in sweep_points(exp):
            cfg = stage1_config(exp, ov)
            ut = add_targets(units, cfg["labels"]["delta_norm"])
            base = root / "results" / exp["name"] / ds / tag
            if not base.exists():
                continue
            seeds = exp["seeds"]
            per_seed: dict[int, dict] = {}
            for seed in seeds:
                runs = {}
                for m in exp["methods"]:
                    f = base / m["name"] / f"seed{seed}" / "predictions.csv"
                    if f.exists():
                        runs[m["name"]] = _relabel(pd.read_csv(f, low_memory=False), ut)
                if runs:
                    per_seed[seed] = derive_methods(runs, ut)
            ext = external_baselines(root, ds, exp.get("external_baselines", []), ut)
            if ext:  # trained once (no seed): scored with the first seed's group so they appear in the same tables
                per_seed.setdefault(next(iter(per_seed), seeds[0]), {}).update(ext)
            if not per_seed:
                continue
            res = {}
            names = sorted({n for d in per_seed.values() for n in d})
            for n in names:
                seed_res = {s: evaluate_method(d[n], cfg["eval"]["bootstrap"], tuple(cfg["eval"]["calib_k"]))
                            for s, d in per_seed.items() if n in d}
                res[n] = _aggregate(seed_res)
                for s, r in seed_res.items():
                    for subset, met in r.items():
                        if subset != "ci95":
                            rows.append({"dataset": ds, "tag": tag, "method": n, "seed": s, "subset": subset, **met})
            if exp.get("ensemble", True):
                for n in names:
                    preds = [d[n] for d in per_seed.values() if n in d]
                    if len(preds) > 1 and n not in ("const",):
                        res[f"{n}_ens"] = _aggregate({-1: evaluate_method(_ensemble(preds, f"{n}_ens"),
                                                                         cfg["eval"]["bootstrap"], (0,))})
            all_res[f"{ds}/{tag}"] = res
            (base / "metrics.json").write_text(json.dumps(res, indent=1, default=float))
            md = [f"# {exp['name']} / {ds} / {tag}", ""] + [summary_table(_means(res), s) + "\n"
                                                             for s in ("all", "speaking", "role_speaker", "calib5/all")]
            (base / "summary.md").write_text("\n".join(md), encoding="utf-8")
            print("\n".join(md))
    if rows:
        out = root / "results" / exp["name"] / "metrics_long.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"-> {out}")
    return all_res


def external_baselines(root: Path, ds: str, names: list[str], ut: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Predictions written outside the Stage-1 grid (results/baselines/<ds>/<name>/seed0/predictions.csv):
    ser_zeroshot / ser_linear (`baseline-ser`), llm_zeroshot (`baseline-llm`). Missing files are reported and skipped."""
    out = {}
    for n in names:
        f = Path(root) / "results" / "baselines" / ds / n / "seed0" / "predictions.csv"
        if f.exists():
            out[n] = _relabel(pd.read_csv(f, low_memory=False), ut)
        else:
            print(f"[evaluate] {ds}: baseline {n} not found ({f})")
    return out


def _relabel(P: pd.DataFrame, ut: pd.DataFrame) -> pd.DataFrame:
    """Recompute targets at the experiment's δ (so one training run can be scored at several δ)."""
    cols = ["d_valence", "d_arousal", "I_val", "I_aro"]
    P = P.drop(columns=[c for c in cols if c in P]).merge(ut[["unit_id"] + cols], on="unit_id", how="left")
    return P


def _aggregate(seed_res: dict[int, dict]) -> dict:
    """mean / sd over seeds for every subset metric; CIs from the first seed."""
    out = {}
    subsets = {k for r in seed_res.values() for k in r if k != "ci95"}
    for sub in subsets:
        mets = {k for r in seed_res.values() for k in r.get(sub, {})}
        out[sub] = {}
        for k in mets:
            v = np.array([r[sub].get(k, np.nan) for r in seed_res.values() if sub in r], dtype=float)
            out[sub][k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            out[sub][f"{k}_sd"] = float(np.nanstd(v)) if np.isfinite(v).sum() > 1 else float("nan")
    out["ci95"] = next(iter(seed_res.values())).get("ci95", {})
    out["n_seeds"] = len(seed_res)
    return out


def _means(res: dict) -> dict:
    return {m: {s: {k: v for k, v in d.items() if not k.endswith("_sd")} for s, d in r.items() if isinstance(d, dict)}
            for m, r in res.items()}
