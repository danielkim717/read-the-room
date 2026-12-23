"""End-to-end smoke test on synthetic data (CPU): Stage 1 (all methods) -> evaluation -> router -> Stage 3 (echo LLM).

Run on the server after `git pull` to confirm the environment before launching real jobs:
    python -m rtr.run smoke
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

SMOKE_EXP = {
    "name": "smoke", "datasets": ["synthetic"], "seeds": [0, 1],
    "overrides": {"device": "cpu", "train": {"epochs": 3, "patience": 2}, "eval": {"bootstrap": 20, "calib_k": [0, 3]}},
    "methods": [
        {"name": "ours", "mode": "full"},
        {"name": "direct_vis", "mode": "direct", "target": "vis"},
        {"name": "direct_hid", "mode": "direct", "target": "hid"},
        {"name": "joint", "mode": "joint"},
        {"name": "misa", "encoder": "misa", "mode": "joint"},
        {"name": "mult", "encoder": "mult", "mode": "joint"},
        {"name": "early_fusion", "encoder": "early_fusion", "mode": "joint"},
        {"name": "no_temporal", "mode": "full", "model": {"temporal": False}},
        {"name": "gauss", "mode": "full", "model": {"uncertainty": "gaussian"}},
    ],
}


def smoke() -> int:
    from ..datasets.synthetic import make
    from .stage1_runner import evaluate_grid, run_grid

    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        make(root)
        run_grid(SMOKE_EXP, root=root)
        # stand-in for an external baseline (baseline-ser / baseline-llm output): observer prediction reused as self
        import pandas as pd

        P = pd.read_csv(root / "results" / "smoke" / "synthetic" / "main" / "direct_vis" / "seed0" / "predictions.csv")
        for c in ("valence", "arousal"):
            P[f"pred_hid_{c}"], P[f"pred_d_{c}"] = P[f"pred_vis_{c}"], 0.0
        ext = root / "results" / "baselines" / "synthetic" / "ser_zeroshot" / "seed0"
        ext.mkdir(parents=True)
        P.assign(method="ser_zeroshot").to_csv(ext / "predictions.csv", index=False)
        res = evaluate_grid({**SMOKE_EXP, "external_baselines": ["ser_zeroshot", "llm_zeroshot"]}, root=root)
        assert "ser_zeroshot" in res["synthetic/main"], "external baseline not merged into the evaluation"
        ours = res["synthetic/main"]["ours"]["all"]
        print(f"[smoke] stage1 ok: ours hid_ccc_valence={ours.get('hid_ccc_valence'):.3f} "
              f"I_val_auroc={ours.get('I_val_auroc', float('nan')):.3f}")
        try:
            from ..router.experiment import run_router_experiment

            run_router_experiment({"name": "smoke_router", "source_exp": "smoke", "datasets": ["synthetic"],
                                   "methods": ["ours", "joint"], "seeds": [0, 1], "_root": str(root),
                                   "noise": {"conditions": ["clean", "drop_s2", "drop_text"]}, "device": "cpu",
                                   "alpha": 0.2})
            print("[smoke] router ok")
        except ImportError as e:
            print(f"[smoke] router skipped ({e})")
        try:
            from ..agents.experiment import run_stage3

            os.environ["RTR_STAGE3_ROOT"] = str(root)
            run_stage3({"name": "smoke_stage3", "source_exp": "smoke_router", "datasets": ["synthetic"], "method": "ours",
                        "seed": 0, "backend": {"kind": "echo"}, "judge": {"kind": "echo"}, "n_items": 6,
                        "conditions": ["vanilla", "visible_only", "direct_hidden", "routed", "oracle_routed"],
                        "_root": str(root)}, None, None)
            print("[smoke] stage3 ok")
        except ImportError as e:
            print(f"[smoke] stage3 skipped ({e})")
    print(f"[smoke] done in {time.time() - t0:.0f}s")
    return 0
