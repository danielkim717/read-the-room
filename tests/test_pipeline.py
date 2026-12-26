"""Tests for the multi-dataset pipeline: adapters, splits, generic Stage-1, baselines, router, noise."""
import numpy as np
import pandas as pd
import pytest
import torch

from rtr.config import CONFIG_DIR, load_yaml
from rtr.datasets.base import finalize, to_norm
from rtr.datasets.iemocap import parse_eval_file
from rtr.datasets.splits import make_folds
from rtr.datasets.werewolf import align_self_reports, parse_time
from rtr.router.router import RouterConfig, apply, conformal_tau, fit, gt_route, route_metrics
from rtr.stage1.dataset import causal_normalize
from rtr.stage1.losses import stage1_loss
from rtr.stage1.units import Seq, add_targets, to_tensors

S1 = load_yaml(CONFIG_DIR / "stage1.yaml")

IEMO = """% [START_TIME - END_TIME] TURN_NAME EMOTION [V, A, D]

[6.2901 - 8.2357]\tSes01F_impro01_F000\tneu\t[2.5000, 2.5000, 2.5000]
C-E2:\tNeutral;\t()
C-F1:\tNeutral; Anger;\t(curious)
A-E3:\tval 3; act 2; dom  2;\t()
A-E4:\tval 2; act 3; dom  3;\t()
A-F1:\tval 1; act 5; dom  1;\t()

[7.5 - 9.0]\tSes01F_impro01_M000\tang\t[2.0, 4.0, 3.0]
A-E1:\tval 2; act 4; dom  3;\t()
A-E2:\tval 6; act 4; dom  3;\t()
A-F1:\tval 5; act 1; dom  3;\t()
"""


def test_iemocap_self_rating_from_main_file(tmp_path):
    f = tmp_path / "Ses01F_impro01.txt"
    f.write_text(IEMO)
    u = {x["utt"]: x for x in parse_eval_file(f)}
    # own turn: A-F1 on an F turn is the self rating (main-file orientation, NOT the reversed Self-evaluation files)
    assert u["Ses01F_impro01_F000"]["self"] == (1, 5, 1)
    assert u["Ses01F_impro01_F000"]["self_cat"] == "neutral"
    assert len(u["Ses01F_impro01_F000"]["ext"]) == 2
    # the female actor rating the male's turn is NOT a self rating; out-of-scale (6) external line is skipped
    assert u["Ses01F_impro01_M000"]["self"] is None
    assert u["Ses01F_impro01_M000"]["ext"] == [(2, 4, 3)]


def test_normalization_and_validation():
    assert to_norm([1, 3, 5], 1, 5).tolist() == [-1, 0, 1]
    assert to_norm([-2, 0, 2], -2, 2).tolist() == [-1, 0, 1]
    df = pd.DataFrame({"unit_id": ["a", "b"], "seq_id": ["s", "s"], "subject_id": ["p", "p"], "group_id": ["g", "g"],
                       "order": [0, 1], "vis_valence": [0.1, 1.5], "vis_arousal": [0, 0]})
    with pytest.raises(ValueError):
        finalize(df, "x")


def test_werewolf_time_and_alignment():
    assert parse_time("00:01:51.100000") == pytest.approx(111.1)
    assert parse_time("01:51.1") == pytest.approx(111.1)
    assert np.isnan(parse_time("Null"))
    units = pd.DataFrame({"session": ["01"] * 3, "player": ["01"] * 3, "start": [10.0, 20.0, 30.0],
                          "end": [20.0, 30.0, 40.0]})
    sr = pd.DataFrame({"session": ["01", "01"], "player": ["01", "01"], "t": [5.0, 20.0],
                       "category": ["nervous", "relaxed"], "intensity": [1, 2], "game_role": ["seer", "seer"]})
    a = align_self_reports(units, sr)
    # event strictly before the clip start: the event at t=20 applies from the clip starting at 30, not at 20
    assert a.sr_category.tolist() == ["nervous", "nervous", "relaxed"]
    assert a.hid_age.tolist() == [5.0, 15.0, 10.0]  # seconds since the report in force


def _units(n_groups=6, per=2, T=10, hid=True):
    rows = []
    for g in range(n_groups):
        for s in range(per):
            for t in range(T):
                rows.append({"unit_id": f"{g}_{s}_{t}", "seq_id": f"{g}_{s}", "subject_id": f"P{(g * per + s) % 7}",
                             "group_id": f"G{g}", "order": t, "vis_valence": 0.0, "vis_arousal": 0.0,
                             "hid_valence": 0.1 if hid else np.nan, "hid_arousal": 0.0 if hid else np.nan})
    return pd.DataFrame(rows).assign(has_hid=hid)


def test_group_folds_disjoint_and_person_disjoint():
    u = _units()
    folds = make_folds(u, {"strategy": "group", "n_folds": 3, "inner_val_groups": 1, "person_disjoint": True})
    tested = [g for f in folds for g in f.test_groups]
    assert sorted(tested) == sorted(u.group_id.unique())
    for f in folds:
        m = f.masks(u)
        assert not (m["train"] & m["test"]).any() and not (m["val"] & m["test"]).any()
        assert not set(u.subject_id[m["train"]]) & set(u.subject_id[m["test"]])


def _seq(T, rng, hid_missing=1.0):
    feats = {"audio": rng.normal(size=(T, 6)).astype(np.float32), "face": rng.normal(size=(T, 4)).astype(np.float32)}
    df = pd.DataFrame({"unit_id": range(T), "order": range(T), "vis_valence": rng.uniform(-1, 1, T),
                       "vis_arousal": rng.uniform(-1, 1, T), "hid_valence": rng.uniform(-1, 1, T),
                       "hid_arousal": rng.uniform(-1, 1, T)})
    df.loc[rng.random(T) < hid_missing, ["hid_valence", "hid_arousal"]] = np.nan
    s = Seq("s", "g", "p", feats, np.ones((T, 2), np.float32), add_targets(df, 0.5))
    s.norm = {m: causal_normalize(f, np.zeros(f.shape[1]), np.ones(f.shape[1]), 3) for m, f in feats.items()}
    return s


@pytest.mark.parametrize("mode", ["full", "direct", "joint"])
def test_loss_finite_without_hidden_labels(mode):
    from rtr.stage1.model import Stage1Model

    rng = np.random.default_rng(0)
    b = to_tensors([_seq(12, rng, 1.0), _seq(9, rng, 1.0)])
    m = Stage1Model({"s1": {"audio": 6}, "s2": {"face": 4}}, 2, S1["model"], mode)
    loss, _ = stage1_loss(m(b), b, mode, S1["train"])
    assert torch.isfinite(loss)
    loss.backward()


@pytest.mark.parametrize("enc", ["early_fusion", "mult", "misa"])
def test_baselines_causal_and_trainable(enc):
    from rtr.baselines.models import build_baseline

    rng = np.random.default_rng(0)
    b = to_tensors([_seq(14, rng, 0.3), _seq(10, rng, 0.3)])
    m = build_baseline(enc, {"s1": {"audio": 6}, "s2": {"face": 4}}, 2, S1["model"], {}, 0)
    loss, _ = m.loss(m(b), b, S1["train"])
    loss.backward()
    assert torch.isfinite(loss)
    m.eval()
    with torch.no_grad():
        o1 = m(b)
        b2 = {k: v.clone() for k, v in b.items()}
        b2["x_audio"][:, 7:] += 3.0
        o2 = m(b2)
    assert torch.allclose(o1["hid_va"][:, :7], o2["hid_va"][:, :7], atol=1e-5)


def _preds(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.3
    d = np.where(y, rng.normal(0.7, 0.2, n), rng.normal(0.0, 0.2, n))
    return pd.DataFrame({"unit_id": range(n), "seq_id": np.repeat(np.arange(n // 20), 20), "order": np.tile(np.arange(20), n // 20),
                         "pred_d_valence": d, "pred_d_arousal": rng.normal(0, 0.1, n), "sigma_d_valence": 0.05,
                         "sigma_d_arousal": 0.05, "u_s1": rng.uniform(0.2, 1, n), "I_val": y.astype(float),
                         "I_aro": 0.0})


def test_conformal_controls_false_alarm():
    val, test = _preds(2000, 0), _preds(2000, 1)
    cfg = RouterConfig(alpha=0.1, gate="none")
    R = apply(test, fit(val, cfg), cfg)
    m = route_metrics(R.assign(rel=1.0))
    assert m["false_B_rate"] <= 0.13 and m["B_recall"] > 0.5
    assert conformal_tau(np.arange(100.0), 0.1) == pytest.approx(90.0, abs=1.01)


def test_noise_gate_and_cues():
    val, test = _preds(1000, 0), _preds(1000, 1)
    cfg = RouterConfig(alpha=0.1, gate="reliability", coverage=0.8)
    R = apply(test, fit(val, cfg), cfg)
    assert 0.1 < (R.route == "NOISE").mean() < 0.3
    assert set(R.cue_valence.unique()) <= {"", "hidden_more_negative", "hidden_more_positive"}
    assert ((R.route == "B") == (R.inc_type != "")).all()
    g = gt_route(pd.DataFrame({"I_val": [1, 0, np.nan], "I_aro": [0, 0, np.nan]}))
    assert g[0] == 1 and g[1] == 0 and np.isnan(g[2])


def test_noise_corruption_marks_quality():
    from rtr.router.noise import _corrupt

    rng = np.random.default_rng(0)
    s = _seq(10, rng)
    prior = {m: (np.zeros(x.shape[1]), np.ones(x.shape[1])) for m, x in s.feats.items()}
    (c,) = _corrupt([s], "drop_s2+gauss_audio_1.0", {"s1": ["audio"], "s2": ["face"]}, ["has_audio", "has_face"], prior, rng)
    assert np.isnan(c.feats["face"]).all() and (c.quality[:, 1] == 0).all()
    assert not np.allclose(c.feats["audio"], s.feats["audio"])
    assert np.isfinite(s.feats["face"]).all()  # original untouched


def test_active_datasets_and_experiment_scope():
    """Current experiments use only the same-instrument datasets; Werewolf-XL (deferred) and SENDv1 (not received)
    stay out of every experiment config and of `--dataset all`."""
    from rtr.config import ACTIVE_DATASETS, CONFIG_DIR, load_yaml

    assert ACTIVE_DATASETS == ["kemocon", "iemocap"]
    for f in sorted((CONFIG_DIR / "experiments").glob("*.yaml")):
        ds = load_yaml(f).get("datasets", [])
        assert not {"werewolf", "send"} & set(ds), f"{f.name}: {ds}"
