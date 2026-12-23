"""EPITOME classifier: data processing, a tiny end-to-end train / score run (random encoder, no download) and the
Stage-3 integration (epitome step, LLM cross-check, merged summary)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from rtr.agents import epitome as ep  # noqa: E402


def _tokenizer(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    for w in ("i am so sorry you feel sad what happened are you alone that must be hard ok fine take care "
              "my dog died today work is stressful lost job help me cannot sleep").split():
        vocab.setdefault(w, len(vocab))
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)])
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", bos_token="<s>", eos_token="</s>",
                                   unk_token="<unk>")


def _encoder():
    from transformers import RobertaConfig

    return RobertaConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=32, max_position_embeddings=80, pad_token_id=0)


def _data(d):
    rng = np.random.default_rng(0)
    seek = ["my dog died today", "work is stressful", "lost job help me", "cannot sleep"]
    resp = {0: "ok take care", 1: "what happened", 2: "i am so sorry you feel sad that must be hard"}
    for f in ep.MECHS.values():
        rows = []
        for i in range(90):
            lv = i % 3
            rows.append({"sp_id": f"s{i}", "rp_id": f"r{i}", "seeker_post": seek[rng.integers(4)],
                         "response_post": resp[lv], "level": lv, "rationales": "so sorry|" if lv == 2 else ""})
        pd.DataFrame(rows).to_csv(d / f, index=False)


def test_rationale_labels():
    text = "i am so sorry for you"
    offs = [(0, 0), (0, 1), (2, 4), (5, 7), (8, 13), (14, 17), (18, 21), (0, 0)]
    assert ep.rationale_token_labels(text, "so sorry|", offs) == [0, 0, 0, 1, 1, 0, 0, 0]
    assert sum(ep.rationale_token_labels(text, "", offs)) == 0


def test_split_is_stratified_and_disjoint():
    lv = np.array([0] * 60 + [1] * 30 + [2] * 10)
    sp = ep.split_indices(lv, [0.75, 0.05, 0.20], 12)
    allidx = np.concatenate(list(sp.values()))
    assert len(allidx) == len(set(allidx)) == 100
    assert len(sp["test"]) == 20 and set(lv[sp["test"]]) == {0, 1, 2}


def test_train_score_and_stage3(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _data(data)
    tok = _tokenizer(tmp_path)
    root = tmp_path / "models"
    for m in ep.MECHS:
        met = ep.train_mechanism(m, data, root / m, {"epochs": 3, "batch_size": 16, "lr": 5e-3, "max_len": 16},
                                 "cpu", tokenizer=tok, encoder=_encoder())
        assert met["test"]["n"] == 18 and 0 <= met["test"]["accuracy"] <= 100
    S = ep.score_pairs(["my dog died today", ""], ["i am so sorry you feel sad", "ok"], root, "cpu")
    assert list(S.columns[:3]) == ["epitome_ER", "epitome_ER_expected", "epitome_IP"]
    assert S[[f"epitome_{m}" for m in ep.MECHS]].isin([0.0, 1.0, 2.0]).all().all()
    assert (S.epitome_total == S[[f"epitome_{m}" for m in ep.MECHS]].sum(1)).all()

    from rtr.agents.backend import EchoBackend

    L = ep.score_llm(["a", "b", "c"], ["x", "y", "z"], EchoBackend())
    assert not L.llm_parse_failed.any() and L.llm_epitome_total.between(0, 6).all()
    A = ep.agreement(pd.concat([S.iloc[[0, 1, 0]].reset_index(drop=True), L], axis=1))
    assert set(A.mechanism) == set(ep.MECHS)

    # Stage-3 integration (echo generator / judge + the tiny classifiers)
    from rtr.agents.experiment import run_stage3

    rows = []
    for t in range(12):
        rows.append({"unit_id": f"u{t}", "seq_id": f"s{t % 2}", "order": t // 2, "group_id": "g", "subject_id": "p",
                     "fold": "F1", "split": "test", "vis_valence": 0.0, "vis_arousal": 0.0, "hid_valence": -0.4,
                     "hid_arousal": 0.2, "pred_vis_valence": 0.1, "pred_vis_arousal": 0.0, "pred_hid_valence": -0.3,
                     "pred_hid_arousal": 0.4, "pred_d_valence": -0.4, "pred_d_arousal": 0.4, "u_s1": 0.7,
                     "score": 0.3, "route": ["A", "B", "NOISE"][t % 3], "route_prob": 0.6, "inc_type": "valence",
                     "cue_valence": "hidden_more_negative", "cue_arousal": "", "trend_valence": -0.1,
                     "gt_route": ["A", "B", None][t % 3]})
    R = pd.DataFrame(rows)
    d = tmp_path / "results" / "rx" / "toy" / "ours" / "seed0"
    d.mkdir(parents=True)
    R.to_csv(d / "routes_clean.csv", index=False)
    (tmp_path / "toy").mkdir()
    R[["unit_id", "seq_id", "order"]].assign(start=0.0, transcript="my dog died today").to_csv(
        tmp_path / "toy" / "units.csv", index=False)
    exp = {"name": "s3", "source_exp": "rx", "datasets": ["toy"], "method": "ours", "seed": 0,
           "backend": {"kind": "echo"}, "judge": {"kind": "echo"}, "n_items": 6, "pairwise": False,
           "conditions": ["vanilla", "visible_only", "routed"], "_root": str(tmp_path),
           "epitome": {"enabled": True, "model_dir": str(root), "device": "cpu", "llm_check": True}}
    run_stage3(exp, None, None)
    out = tmp_path / "results" / "s3" / "toy"
    E = pd.read_csv(out / "epitome.csv")
    assert len(E) == 18 and E.epitome_total.between(0, 6).all()
    assert (out / "epitome_agreement.csv").exists()
    summ = pd.read_csv(out / "judge_summary.csv")
    assert {"epitome_total_mean", "llm_epitome_total_mean", "empathy_mean", "epitome_ER_p_holm"} <= set(summ.columns)
    assert "EPITOME classifier vs judge LLM" in (out / "judge_summary.md").read_text(encoding="utf-8")
