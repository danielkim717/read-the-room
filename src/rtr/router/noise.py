"""Noise-induced conflict: re-run trained Stage-1 fold models on corrupted inputs (feature level).

Conditions (strings, combinable with '+'):
  clean
  drop_s1 | drop_s2                     whole stream missing (all units)
  drop_<group>                          text | audio | face | rppg (group includes partner / context variants)
  rand_<group>_<p>                      the group missing in a random fraction p of units (e.g. rand_face_0.5)
  gauss_<group>_<k>                     additive Gaussian noise, k x feature SD (prior), e.g. gauss_audio_1.0
  unit_dropout_<p>                      every modality missing in a random fraction p of units
Quality indicators `has_<group>` are set to 0 where a group is removed, as a deployed system would observe.
Corruptions are applied to raw features before causal normalization (the running baseline sees them too).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..stage1.train import build_model, device_of, predict, speaking_flag, split_seqs
from ..stage1.units import Seq, add_targets, apply_norm, build_seqs, fit_prior
from ..datasets.splits import Fold

GROUPS = {"text": ["text", "text_p", "text_ctx"], "audio": ["audio", "audio_p", "audio_ctx"], "face": ["face"], "rppg": ["rppg"]}


def _corrupt(seqs: list[Seq], cond: str, streams: dict[str, list[str]], qnames: list[str], prior, rng) -> list[Seq]:
    out = []
    for s in seqs:
        feats = {m: x.copy() for m, x in s.feats.items()}
        q = s.quality.copy()
        T = s.T

        def kill(mods, mask):
            for m in mods:
                if m in feats:
                    feats[m][mask] = np.nan
            for g, ms in GROUPS.items():
                if set(ms) & set(mods) and f"has_{g}" in qnames:
                    q[mask, qnames.index(f"has_{g}")] = 0.0

        for part in cond.split("+"):
            if part == "clean":
                continue
            tok = part.split("_")
            if tok[0] == "drop":
                mods = streams.get(tok[1]) or GROUPS.get(tok[1], [tok[1]])
                kill(mods, np.ones(T, bool))
            elif tok[0] == "rand":
                kill(GROUPS.get(tok[1], [tok[1]]), rng.random(T) < float(tok[2]))
            elif tok[0] == "unit" and tok[1] == "dropout":
                kill(list(feats), rng.random(T) < float(tok[2]))
            elif tok[0] == "gauss":
                k = float(tok[2])
                for m in GROUPS.get(tok[1], [tok[1]]):
                    if m in feats:
                        sd = np.sqrt(prior[m][1])
                        feats[m] = feats[m] + k * sd * rng.standard_normal(feats[m].shape).astype(np.float32)
            else:
                raise ValueError(f"unknown corruption '{part}'")
        out.append(Seq(s.seq_id, s.group, s.subject, feats, q, s.labels))
    return out


def predict_under_noise(run_dir: Path, units: pd.DataFrame, store, dcfg: dict, conditions: list[str],
                        device: str = "auto", seed: int = 0) -> dict[str, pd.DataFrame]:
    """Returns {condition: predictions (val + test splits, same format as Stage-1 predictions.csv)}."""
    log = json.loads((Path(run_dir) / "train_log.json").read_text())
    method, mcfg, E = log["method"], log["model_cfg"], log.get("emotions", [])
    units = add_targets(units, log["delta_norm"])
    mods = list(dict.fromkeys([m for ms in dcfg["features"]["streams"].values() for m in ms] + dcfg["features"].get("context", [])))
    seqs = build_seqs(units, store, mods)
    _, qnames = store.quality()
    speak = speaking_flag(seqs, qnames)
    dev = device_of({"device": device})
    rng = np.random.default_rng(seed)
    res: dict[str, list] = {c: [] for c in conditions}
    for fname, fl in log["folds"].items():
        fold = Fold(fname, fl["test_groups"], fl["val_groups"], fl.get("train_groups", []), fl.get("excluded_subjects", []))
        sp = split_seqs(seqs, fold)
        prior = fit_prior(sp["train"])
        dims = {s: {m: seqs[0].feats[m].shape[1] for m in ms} for s, ms in fl["streams"].items()}
        model = build_model(method, dims, seqs[0].quality.shape[1], mcfg, len(E)).to(dev)
        model.load_state_dict(torch.load(Path(run_dir) / f"{fname}.pt", map_location=dev))
        for cond in conditions:
            for split in ("val", "test"):
                cs = _corrupt(sp[split], cond, fl["streams"], qnames, prior, rng)
                apply_norm(cs, prior, mcfg["norm_prior_n"], mcfg.get("causal_norm", True))
                p = predict(model, cs, method, E, dev, list(fl["streams"]))
                p["speaking"] = np.concatenate([speak[s.seq_id] for s in cs])
                p["fold"], p["split"], p["condition"] = fname, split, cond
                res[cond].append(p)
    return {c: pd.concat(v, ignore_index=True) for c, v in res.items() if v}
