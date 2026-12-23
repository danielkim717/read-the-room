import numpy as np
import pandas as pd
import pytest
import torch

from rtr.audio.diarize import grid_to_turns, make_segments, segments_to_grid
from rtr.config import CONFIG_DIR, load_yaml
from rtr.stage1.dataset import causal_normalize
from rtr.stage1.losses import stage1_loss
from rtr.stage1.model import Stage1Model, ema_past, unfold_past
from rtr.stage1.units import Seq, add_targets, to_tensors
from rtr.utils.metrics import binary_scores, ccc, discretize3, macro_f1_3



def test_ccc_and_f1():
    x = np.array([1.0, 2, 3, 4, 5])
    assert ccc(x, x) == pytest.approx(1.0)
    assert ccc(x, x + 1) < 1.0
    assert list(discretize3([1, 2.4, 2.5, 3.49, 3.5, 5])) == [0, 0, 1, 1, 2, 2]
    assert macro_f1_3(x, x) == pytest.approx(1.0)
    assert binary_scores([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])["auprc"] == pytest.approx(1.0)


def test_causal_normalize_ignores_future():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 4))
    x[10] = np.nan
    z1 = causal_normalize(x, np.zeros(4), np.ones(4), 5)
    x2 = x.copy()
    x2[30:] += 100
    z2 = causal_normalize(x2, np.zeros(4), np.ones(4), 5)
    assert np.allclose(z1[:30], z2[:30])
    assert np.all(z1[10] == 0)


def test_unfold_and_ema_are_causal():
    v = torch.arange(12, dtype=torch.float32).reshape(1, 6, 2)
    u = unfold_past(v, 3)
    assert torch.equal(u[0, 0], torch.zeros(3, 2))
    assert torch.equal(u[0, 4], v[0, 1:4])
    e = ema_past(v, 0.5)
    assert torch.equal(e[0, 0], torch.zeros(2))


EMO = ["cheerful", "happy", "angry", "nervous", "sad"]
S1CFG = load_yaml(CONFIG_DIR / "stage1.yaml")


def _fake_session(pid, T, rng, hid_missing=0.0):
    feats = {"audio": rng.normal(size=(T, 8)).astype(np.float32), "text": rng.normal(size=(T, 6)).astype(np.float32),
             "face": rng.normal(size=(T, 5)).astype(np.float32)}
    feats["text"][::3] = np.nan
    lab = {"unit_id": [f"{pid}_{t}" for t in range(T)], "order": np.arange(T)}
    for p in ("vis", "hid"):
        for c in ["arousal", "valence"]:
            lab[f"{p}_{c}"] = rng.uniform(-1, 1, T)
        for e in EMO:
            lab[f"{p}_emo_{e}"] = rng.uniform(0, 1, T)
    df = pd.DataFrame(lab)
    df.loc[rng.random(T) < hid_missing, ["hid_valence", "hid_arousal"]] = np.nan
    df = add_targets(df, 0.5)
    s = Seq(str(pid), "g", str(pid), feats, rng.uniform(0, 1, (T, 7)).astype(np.float32), df)
    s.norm = {m: causal_normalize(f, np.zeros(f.shape[1]), np.ones(f.shape[1]), 5) for m, f in feats.items()}
    return s


@pytest.mark.parametrize("mode", ["full", "direct", "joint"])
def test_model_forward_backward_and_causality(mode):
    rng = np.random.default_rng(1)
    sessions = [_fake_session(1, 20, rng, 0.5), _fake_session(2, 15, rng, 0.5)]
    b = to_tensors(sessions, EMO)
    dims = {"s1": {"audio": 8, "text": 6}, "s2": {"face": 5}}
    model = Stage1Model(dims, 7, S1CFG["model"], mode, n_emo=len(EMO))
    out = model(b)
    loss, parts = stage1_loss(out, b, mode, S1CFG["train"])
    loss.backward()
    assert torch.isfinite(loss)
    # causality: changing inputs at t >= 10 must not change outputs at t < 10
    model.eval()
    with torch.no_grad():
        o1 = model(b)
        b2 = {k: v.clone() for k, v in b.items()}
        b2["x_audio"][:, 10:] += 5.0
        b2["quality"][:, 10:] += 1.0
        o2 = model(b2)
    key = "out" if mode == "direct" else "hid_va"
    assert torch.allclose(o1[key][:, :10], o2[key][:, :10], atol=1e-5)
    assert not torch.allclose(o1[key][:, 10:], o2[key][:, 10:])


def test_diarization_helpers():
    segs = make_segments([(0.0, 1.0), (2.0, 5.0), (6.0, 6.1)], 1.5, 0.75, 0.3)
    assert segs[0] == (0.0, 1.0) and all(e - s <= 1.5 + 1e-9 for s, e in segs)
    g = segments_to_grid(segs, [0] + [1] * (len(segs) - 1), 7.0, 0.1, 1)
    turns = grid_to_turns(g, 0.1)
    assert list(turns.spk) == [0, 1]
