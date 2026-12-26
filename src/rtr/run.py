"""Unified experiment CLI (all datasets). K-EmoCon audio preprocessing stays in `python -m rtr.cli`.

  python -m rtr.run paths                                   show resolved data / work paths
  python -m rtr.run prepare  --dataset kemocon|iemocap|all   (all = ACTIVE_DATASETS; werewolf/send only by name)
  python -m rtr.run inspect  --dataset send                 list raw files / label columns found
  python -m rtr.run features --dataset iemocap --modalities audio_text,face,rppg
  python -m rtr.run train    --exp stage1_main [--dataset iemocap] [--method ours] [--seed 0] [--force]
  python -m rtr.run evaluate --exp stage1_main [--dataset iemocap]
  python -m rtr.run baseline-ser --dataset iemocap          pretrained third-party SER, zero-shot
  python -m rtr.run baseline-llm --dataset iemocap          LLM zero-shot self / observer rating
  python -m rtr.run router   --exp router                   Stage 2: calibrated routing + noise robustness
  python -m rtr.run epitome-train [--method ER,IP,EX]       train the EPITOME empathy classifiers (Stage 3 metric)
  python -m rtr.run stage3   --exp stage3 [--step generate|epitome|judge|export]
  python -m rtr.run smoke                                   synthetic end-to-end check (CPU, ~1 min)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _csv(s):
    return [x for x in s.split(",") if x] if s else None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rtr.run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--exp", default=None)
    ap.add_argument("--method", default=None, help="comma list")
    ap.add_argument("--seed", default=None, help="comma list")
    ap.add_argument("--modalities", default="audio_text,face,rppg")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--step", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    from .config import ACTIVE_DATASETS, machine_paths, work_root

    dsets = ACTIVE_DATASETS if a.dataset in (None, "all") else _csv(a.dataset)
    seeds = [int(s) for s in _csv(a.seed)] if a.seed else None

    if a.command == "paths":
        print(json.dumps({k: v for k, v in machine_paths().items()}, indent=1, ensure_ascii=False, default=str))
    elif a.command == "prepare":
        from .config import REPO_ROOT
        from .datasets import label_summary, prepare

        for ds in dsets:
            try:
                df, f = prepare(ds)
            except (FileNotFoundError, NotImplementedError) as e:
                print(f"[skip {ds}] {e}")
                continue
            text = f"# 데이터 점검: {ds}\n\n- units -> `{f}`\n" + label_summary(df) + "\n"
            (REPO_ROOT / "docs" / f"data_check_{ds}.md").write_text(text, encoding="utf-8")
            print(text)
    elif a.command == "inspect":
        from .config import dataset_raw

        for ds in dsets:
            raw = dataset_raw(ds)
            print(f"== {ds}: {raw} (exists={raw.exists()})")
            if raw.exists():
                files = [p for p in raw.rglob("*") if p.is_file()]
                from collections import Counter

                print(Counter(p.suffix.lower() for p in files).most_common(10))
                for p in [p for p in files if p.suffix.lower() in (".csv", ".txt", ".json")][: a.limit or 15]:
                    print("  ", p.relative_to(raw))
    elif a.command == "features":
        from .experiments.features_runner import run_features

        for ds in dsets:
            run_features(ds, _csv(a.modalities), a.device, a.force)
    elif a.command in ("train", "evaluate"):
        from .experiments.config import load_experiment
        from .experiments.stage1_runner import evaluate_grid, run_grid

        exp = load_experiment(a.exp or "stage1_main")
        ds = None if a.dataset in (None, "all") else _csv(a.dataset)
        if a.command == "train":
            run_grid(exp, ds, _csv(a.method), seeds, a.force)
        else:
            evaluate_grid(exp, ds)
    elif a.command == "baseline-ser":
        from .baselines.pretrained_ser import run as run_ser

        for ds in dsets:
            run_ser(ds, a.device, a.limit)
    elif a.command == "baseline-llm":
        from .baselines.llm_rating import run as run_llm

        for ds in dsets:
            run_llm(ds, a.exp or "stage3", a.limit)
    elif a.command == "router":
        from .experiments.config import load_experiment
        from .router.experiment import run_router_experiment

        run_router_experiment(load_experiment(a.exp or "router"))
    elif a.command == "epitome-train":
        from .agents.epitome import train_all
        from .agents.experiment import epitome_dir
        from .experiments.config import load_experiment

        exp = load_experiment(a.exp or "stage3")
        ecfg = exp.get("epitome") or {}
        train_all(epitome_dir(exp, work_root()), work_root() / "external" / "epitome", ecfg.get("train"),
                  a.device, _csv(a.method), a.force)
    elif a.command == "stage3":
        from .agents.experiment import run_stage3
        from .experiments.config import load_experiment

        run_stage3(load_experiment(a.exp or "stage3"), a.step, a.limit)
    elif a.command == "smoke":
        from .experiments.smoke import smoke

        sys.exit(smoke())
    else:
        ap.error(f"unknown command {a.command}")


if __name__ == "__main__":
    main()
