"""Stage-1 training with group cross-validation on any dataset (unified unit table + feature store).

run_cv(dataset, method, cfg, seed, out_dir) writes
  out_dir/predictions.csv   one row per (unit, split in {val, test}) with labels, predictions, σ, reliabilities
  out_dir/<fold>.pt         model state per fold
  out_dir/train_log.json    per-fold validation curve, chosen groups, timing
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..datasets.splits import Fold, make_folds
from .losses import selection_score, stage1_loss
from .model import Stage1Model
from .units import VA, Seq, add_targets, apply_norm, build_seqs, fit_prior, to_tensors

KEEP_COLS = ["unit_id", "seq_id", "group_id", "subject_id", "role", "order", "start", "end",
             "vis_valence", "vis_arousal", "hid_valence", "hid_arousal", "d_valence", "d_arousal", "I_val", "I_aro",
             "vis_category", "hid_category", "hid_intensity", "vis_sd_valence", "vis_sd_arousal", "par_valence",
             "par_arousal", "video"]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_of(cfg) -> torch.device:
    want = cfg.get("device", "auto")
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


def stream_dims(seqs: list[Seq], feat_cfg: dict, model_cfg: dict) -> dict[str, dict[str, int]]:
    avail = {m: a.shape[1] for m, a in seqs[0].feats.items()}
    use = model_cfg.get("use_streams", ["s1", "s2"])
    out = {}
    for s, mods in feat_cfg["streams"].items():
        if s not in use:
            continue
        mm = [m for m in mods if m in avail and m not in model_cfg.get("drop_modalities", [])]
        if s == "s1" and model_cfg.get("use_context", True):
            mm += [m for m in feat_cfg.get("context", []) if m in avail]
        if mm:
            out[s] = {m: avail[m] for m in mm}
    if not out:
        raise RuntimeError(f"no usable modality (available: {sorted(avail)}) — run feature extraction first")
    return out


def label_means(train: list[Seq], E: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    L = pd.concat([s.labels for s in train])
    vis = [f"vis_{c}" for c in VA] + [f"vis_emo_{e}" for e in E]
    hid = [f"hid_{c}" for c in VA] + [f"hid_emo_{e}" for e in E]
    f = lambda cols: torch.tensor(np.nan_to_num(L.reindex(columns=cols).mean().to_numpy(float)), dtype=torch.float32)  # noqa: E731
    return f(vis), f(hid)


def build_model(method: dict, dims, q_dim: int, mcfg: dict, n_emo: int):
    enc = method.get("encoder", "ours")
    if enc == "ours":
        return Stage1Model(dims, q_dim, mcfg, method.get("mode", "full"), method.get("target", "hid"), n_emo)
    from ..baselines.models import build_baseline
    return build_baseline(enc, dims, q_dim, mcfg, method, n_emo)


def fit_model(model, train, val, cfg, method, E, dev, log=None):
    t, mode, target = cfg["train"], method.get("mode", "full"), method.get("target", "hid")
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    vb = to_tensors(val, E, dev)
    best, best_state, wait = float("inf"), copy.deepcopy(model.state_dict()), 0
    bs = t.get("batch_seqs", 8)
    loss_fn = getattr(model, "loss", None)
    for ep in range(t["epochs"]):
        model.train()
        order = np.random.permutation(len(train))
        for i in range(0, len(order), bs):
            batch = to_tensors([train[j] for j in order[i:i + bs]], E, dev)
            B = batch["valid"].shape[0]
            drop = {s: torch.rand(B, device=dev) < p for s, p in t.get("modality_dropout", {}).items()
                    if s in getattr(model, "streams", {})}
            out = model(batch, drop or None)
            loss, _ = loss_fn(out, batch, t) if loss_fn else stage1_loss(out, batch, mode, t, target)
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


def _forward_chunks(model, seqs, E, dev, chunk=16, mc: int = 0):
    """Returns list of (seq, out-dict of numpy arrays). mc > 0: MC-dropout mean / sd of d_va and hid_va."""
    res = []
    for i in range(0, len(seqs), chunk):
        part = seqs[i:i + chunk]
        b = to_tensors(part, E, dev)
        model.eval()
        with torch.no_grad():
            out = model(b)
            o = {k: v.detach().float().cpu().numpy() for k, v in out.items() if torch.is_tensor(v)}
            if mc:
                for m in model.modules():
                    if isinstance(m, torch.nn.Dropout):
                        m.train()
                draws = [model(b) for _ in range(mc)]
                model.eval()
                key = "d_va" if "d_va" in out else "out"
                st = torch.stack([d[key][..., :2] for d in draws]).float().cpu().numpy()
                o["mc_mean"], o["mc_sd"] = st.mean(0), st.std(0)
        res += [(s, {k: v[j] for k, v in o.items()}) for j, s in enumerate(part)]
    return res


def predict(model, seqs: list[Seq], method: dict, E: list[str], dev, stream_names, mc: int = 0) -> pd.DataFrame:
    mode = method.get("mode", "full")
    rows = []
    for s, o in _forward_chunks(model, seqs, E, dev, mc=mc):
        T = s.T
        df = s.labels[[c for c in KEEP_COLS if c in s.labels]].copy()
        for e in E:
            for side in ("vis", "hid"):
                if f"{side}_emo_{e}" in s.labels:
                    df[f"{side}_emo_{e}"] = s.labels[f"{side}_emo_{e}"].to_numpy()
        if mode == "direct":
            side = method.get("target", "hid")
            for k, c in enumerate(VA):
                df[f"pred_{side}_{c}"] = np.clip(o["out"][:T, k], -1, 1)
            for k, e in enumerate(E):
                df[f"pred_{side}_emo_{e}"] = np.clip(o["out"][:T, 2 + k], 0, 1)
        else:
            for k, c in enumerate(VA):
                df[f"pred_vis_{c}"] = np.clip(o["vis_va"][:T, k], -1, 1)
                df[f"pred_hid_{c}"] = np.clip(o["hid_va"][:T, k], -1, 1)
                df[f"pred_d_{c}"] = o["d_va"][:T, k]
                if "sigma_d" in o:
                    df[f"sigma_d_{c}"] = o["sigma_d"][:T, k]
            for k, e in enumerate(E):
                df[f"pred_vis_emo_{e}"] = np.clip(o["vis_emo"][:T, k], 0, 1)
                df[f"pred_hid_emo_{e}"] = np.clip(o["hid_emo"][:T, k], 0, 1)
        if mc and "mc_sd" in o:
            for k, c in enumerate(VA):
                df[f"mc_sd_{c}"] = o["mc_sd"][:T, k]
        if "u" in o:
            for k, sn in enumerate(stream_names):
                df[f"u_{sn}"] = o["u"][:T, k]
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def split_seqs(seqs: list[Seq], fold: Fold) -> dict[str, list[Seq]]:
    excl = set(fold.excluded_subjects)
    return {
        "train": [s for s in seqs if s.group in fold.train_groups and s.subject not in excl],
        "val": [s for s in seqs if s.group in fold.val_groups and s.subject not in excl],
        "test": [s for s in seqs if s.group in fold.test_groups],
    }


def speaking_flag(seqs: list[Seq], qnames: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for s in seqs:
        if "has_audio" in qnames or "has_text" in qnames:
            cols = [qnames.index(c) for c in ("has_audio", "has_text") if c in qnames]
            out[s.seq_id] = (s.quality[:, cols] > 0).any(1)
        else:
            out[s.seq_id] = np.ones(s.T, bool)
    return out


def run_cv(dataset: str, method: dict, cfg: dict, seed: int, out_dir: Path, units: pd.DataFrame,
           store, dcfg: dict) -> pd.DataFrame:
    """cfg = merged stage1 config (model / train / eval / labels); dcfg = dataset config."""
    set_seed(seed)
    dev = device_of(cfg)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mcfg = {**cfg["model"], **method.get("model", {})}
    tcfg = {**cfg["train"], **method.get("train", {})}
    run_cfg = {**cfg, "model": mcfg, "train": tcfg}
    E = dcfg.get("emotions", []) if mcfg.get("use_emotions", True) else []
    units = add_targets(units, cfg["labels"]["delta_norm"])
    mods = list(dict.fromkeys([m for ms in dcfg["features"]["streams"].values() for m in ms] + dcfg["features"].get("context", [])))
    seqs = build_seqs(units, store, mods)
    _, qnames = store.quality()
    speak = speaking_flag(seqs, qnames)
    folds = make_folds(units, dcfg["cv"], seed=cfg["train"].get("split_seed", 42))
    preds, logs = [], {}
    for fold in folds:
        t0 = time.time()
        sp = split_seqs(seqs, fold)
        if not sp["train"] or not sp["test"]:
            continue
        apply_norm(seqs, fit_prior(sp["train"]), mcfg["norm_prior_n"], mcfg.get("causal_norm", True))
        dims = stream_dims(sp["train"], dcfg["features"], mcfg)
        model = build_model(method, dims, seqs[0].quality.shape[1], mcfg, len(E)).to(dev)
        if hasattr(model, "init_bias"):
            vm, hm = label_means(sp["train"], E)
            model.init_bias(vm.to(dev), hm.to(dev))
        log = []
        best = fit_model(model, sp["train"], sp["val"] or sp["train"][:2], run_cfg, method, E, dev, log)
        names = list(getattr(model, "streams", {"s1": None}))
        for split in ("val", "test"):
            if not sp[split]:
                continue
            p = predict(model, sp[split], method, E, dev, names, mc=cfg.get("eval", {}).get("mc_samples", 0))
            p["speaking"] = np.concatenate([speak[s.seq_id] for s in sp[split]])
            p["fold"], p["split"] = fold.name, split
            preds.append(p)
        logs[fold.name] = {"test_groups": fold.test_groups, "val_groups": fold.val_groups, "train_groups": fold.train_groups,
                           "excluded_subjects": fold.excluded_subjects, "best_val": best, "epochs": len(log),
                           "curve": [r["val"] for r in log], "streams": {k: list(v) for k, v in dims.items()},
                           "seconds": round(time.time() - t0, 1)}
        torch.save(model.state_dict(), out_dir / f"{fold.name}.pt")
        print(f"[{dataset}/{method['name']}/seed{seed}] {fold.name}: best_val={best:.4f} epochs={len(log)} "
              f"({time.time() - t0:.0f}s, {dev})", flush=True)
    P = pd.concat(preds, ignore_index=True)
    P["dataset"], P["method"], P["seed"] = dataset, method["name"], seed
    P.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "train_log.json").write_text(json.dumps({"method": method, "delta_norm": cfg["labels"]["delta_norm"],
                                                        "model_cfg": mcfg, "train_cfg": tcfg, "n_emo": len(E),
                                                        "emotions": E, "folds": logs}, indent=1, default=str))
    return P
