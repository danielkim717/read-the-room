"""Stage-1 training with pair-grouped cross-validation."""
from __future__ import annotations

import copy
import json
import time

import numpy as np
import pandas as pd
import torch

from ..audio.speaker_map import load_speaker_map
from ..config import EMOTIONS, VA, load_folds
from ..data.labels import build_window_table
from .dataset import QUALITY, Session, apply_norm, build_sessions, fit_prior, to_tensors
from .losses import selection_score, stage1_loss
from .model import Stage1Model

LABEL_COLS = (["pid", "pair", "win", "sec_end", "video", "I_val", "I_aro"]
              + [f"{p}_{c}" for p in ("vis", "hid", "d") for c in VA + EMOTIONS])


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def stream_dims(sessions: list[Session], cfg: dict) -> dict[str, dict[str, int]]:
    avail = sessions[0].norm
    out = {}
    for s, mods in cfg["model"]["streams"].items():
        mm = [m for m in mods if m in avail]
        if s == "s1" and cfg["model"]["use_partner_context"]:
            mm += [f"{m}_p" for m in mods if f"{m}_p" in avail]
        if mm:
            out[s] = {m: avail[m].shape[1] for m in mm}
    return out


def label_means(train: list[Session]) -> tuple[torch.Tensor, torch.Tensor]:
    L = pd.concat([s.labels for s in train])
    vis = torch.tensor(L[[f"vis_{c}" for c in VA + EMOTIONS]].mean().to_numpy(), dtype=torch.float32)
    hid = torch.tensor(L[[f"hid_{c}" for c in VA + EMOTIONS]].mean().to_numpy(), dtype=torch.float32)
    return vis, hid


def fit_model(model, train, val, cfg, mode, target, log=None):
    t = cfg["train"]
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    vb = to_tensors(val)
    best, best_state, wait = float("inf"), None, 0
    bs = t.get("batch_sessions", 8)
    for ep in range(t["epochs"]):
        model.train()
        order = np.random.permutation(len(train))
        for i in range(0, len(order), bs):
            batch = to_tensors([train[j] for j in order[i:i + bs]])
            drop = None
            if "s2" in model.streams:
                B = batch["valid"].shape[0]
                drop = {"s2": torch.rand(B) < t["modality_dropout"]}
            out = model(batch, drop)
            loss, _ = stage1_loss(out, batch, mode, t, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            score = selection_score(model(vb), vb, mode, target)
        if log is not None:
            log.append({"epoch": ep, "val": score})
        if score < best - 1e-4:
            best, best_state, wait = score, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= t["patience"]:
                break
    model.load_state_dict(best_state)
    return best


@torch.no_grad()
def predict(model, sessions: list[Session], mode: str) -> pd.DataFrame:
    model.eval()
    b = to_tensors(sessions)
    out = model(b)
    rows = []
    for i, s in enumerate(sessions):
        T = s.T
        df = s.labels[[c for c in LABEL_COLS if c in s.labels]].copy()
        df["self_speaking"] = (s.quality[:, QUALITY.index("has_audio")] > 0) | (s.quality[:, QUALITY.index("has_text")] > 0)
        if mode == "direct":
            o = out["out"][i, :T].numpy()
            for k, c in enumerate(VA + EMOTIONS):
                df[f"pred_{c}"] = o[:, k]
        else:
            for k, c in enumerate(VA):
                df[f"pred_vis_{c}"] = np.clip(out["vis_va"][i, :T, k].numpy(), 1, 5)
                df[f"pred_hid_{c}"] = np.clip(out["hid_va"][i, :T, k].numpy(), 1, 5)
                df[f"pred_d_{c}"] = out["d_va"][i, :T, k].numpy()
                if "sigma_d" in out:
                    df[f"sigma_d_{c}"] = out["sigma_d"][i, :T, k].numpy()
            for k, c in enumerate(EMOTIONS):
                df[f"pred_vis_{c}"] = np.clip(out["vis_emo"][i, :T, k].numpy(), 1, 4)
                df[f"pred_hid_{c}"] = np.clip(out["hid_emo"][i, :T, k].numpy(), 1, 4)
        for k, s_name in enumerate(model.streams):
            df[f"u_{s_name}"] = out["u"][i, :T, k].numpy()
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def run_cv(paths, cfg, mode: str = "full", target: str = "hid", tag: str | None = None) -> pd.DataFrame:
    set_seed(cfg["train"]["seed"])
    lab = cfg["labels"]
    W = build_window_table(paths, lab["visible_source"], lab["scale_habit_correction"], lab["delta_main"])
    sessions = build_sessions(paths, W, load_speaker_map(paths), cfg["model"]["use_partner_context"])
    folds = load_folds()
    tag = tag or (mode if mode != "direct" else f"direct_{target}")
    run_dir = paths.runs / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    preds, logs = [], {}
    rng = np.random.default_rng(cfg["train"]["seed"])
    for fold, pairs in folds.items():
        t0 = time.time()
        test_pids = {p for pr in pairs for p in pr}
        test = [s for s in sessions if s.pid in test_pids]
        rest = [s for s in sessions if s.pid not in test_pids]
        rest_pairs = sorted({s.pair for s in rest})
        val_pairs = set(rng.choice(rest_pairs, size=cfg["train"]["inner_val_pairs"], replace=False).tolist())
        train = [s for s in rest if s.pair not in val_pairs]
        val = [s for s in rest if s.pair in val_pairs]
        apply_norm(sessions, fit_prior(train), cfg["model"]["norm_prior_n"])
        model = Stage1Model(stream_dims(train, cfg), len(QUALITY), cfg["model"], mode, target)
        model.init_bias(*label_means(train))
        log = []
        best = fit_model(model, train, val, cfg, mode, target, log)
        pv = predict(model, val, mode)
        pt = predict(model, test, mode)
        pt["fold"], pv["fold"] = fold, fold
        pt["split"], pv["split"] = "test", "val"
        preds += [pt, pv]
        logs[fold] = {"val_pairs": sorted(val_pairs), "best_val": best, "epochs": len(log)}
        torch.save(model.state_dict(), run_dir / f"{fold}.pt")
        print(f"[{tag}] {fold}: best_val={best:.4f} epochs={len(log)} ({time.time() - t0:.0f}s)")
    P = pd.concat(preds, ignore_index=True)
    P.to_csv(run_dir / "predictions.csv", index=False)
    (run_dir / "train_log.json").write_text(json.dumps(logs, indent=1))
    return P
