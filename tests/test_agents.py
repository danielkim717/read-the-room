import json

import numpy as np
import pandas as pd
import pytest

from rtr.agents.backend import EchoBackend, parse_json
from rtr.agents.experiment import run_stage3
from rtr.agents.human_eval import krippendorff_alpha_interval
from rtr.agents.judge import ATTRIBUTION, holm
from rtr.agents.memory import new_memory, update_memory
from rtr.agents.prompts import CONDITIONS, INTENTS, MASK_RULE, STRATEGIES, build_messages


def _item(**kw):
    it = {"unit_id": "u1", "seq_id": "s1", "order": 3, "transcript": "I'm fine, really.",
          "context": [("Partner", "How did the exam go?")],
          "pred_vis_valence": 0.5, "pred_vis_arousal": -0.1, "pred_hid_valence": -0.5, "pred_hid_arousal": 0.6,
          "pred_d_valence": -1.0, "pred_d_arousal": 0.7, "sigma_d_valence": 0.2, "sigma_d_arousal": 0.1,
          "u_s1": 0.8, "u_s2": 0.4, "route": "B", "gt_route": "B", "cue_valence": "hidden_more_negative",
          "vis_valence": 0.5, "vis_arousal": 0.0, "hid_valence": -0.5, "hid_arousal": 0.5}
    it.update(kw)
    return it


@pytest.mark.parametrize("cond", CONDITIONS)
def test_prompt_builders(cond):
    msgs, path = build_messages(cond, _item(), new_memory())
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    assert "I'm fine, really." in msgs[1]["content"] and "How did the exam go?" in msgs[1]["content"]
    sys = msgs[0]["content"]
    if cond == "vanilla":
        assert "valence" not in sys
    if cond == "visible_only":
        assert path == "A" and "somewhat positive" in sys and "somewhat negative" not in sys  # no hidden info
    if path == "B":
        assert MASK_RULE in sys and "OUTPUT FORMAT: JSON" in sys
        assert all(i in sys for i in INTENTS) and all(s in sys for s in STRATEGIES)
        assert "Dual-state arbitration" in sys and "somewhat negative" in sys
        assert "Address their true inner feeling" not in sys
    if cond == "direct_hidden":
        assert "Address their true inner feeling" in sys


def test_routing_paths():
    assert build_messages("routed", _item(route="A"))[1] == "A"
    assert build_messages("routed", _item(route="NOISE"))[1] == "NOISE"
    assert "Do not assume" in build_messages("routed", _item(route="NOISE"))[0][0]["content"]
    assert build_messages("oracle_routed", _item(gt_route=np.nan)) == (None, None)
    msgs, path = build_messages("oracle_routed", _item(gt_route="A", vis_valence=-0.9))
    assert path == "A" and "very negative" in msgs[0]["content"]  # oracle uses TRUE labels


def test_memory_causal():
    m0 = new_memory()
    m1 = update_memory(m0, _item(order=1, pred_d_valence=0.4), "B", "hesitant disclosure", "safe space")
    assert m0["n_turns"] == 0 and m1["n_turns"] == 1 and m1["n_route_b"] == 1
    assert m1["baseline_d"]["valence"] == pytest.approx(0.4)
    m2 = update_memory(m1, _item(order=2, pred_d_valence=0.0), "A")
    assert m2["baseline_d"]["valence"] == pytest.approx(0.32)
    with pytest.raises(ValueError):
        update_memory(m2, _item(order=1), "A")
    json.dumps(m2)


def test_parse_json_fallbacks():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('Sure!\n```json\n{"intent": "x"}\n```') == {"intent": "x"}
    assert parse_json('<think>hmm {"no": }</think> result: {"b": 2} trailing}') == {"b": 2}
    assert parse_json("no json here") is None


def test_echo_judge_and_attribution():
    out = EchoBackend().generate([[{"role": "system", "content": "ROLE: JUDGE. ..."}, {"role": "user", "content": "x"}]])
    js = parse_json(out[0])
    assert all(1 <= js[k] <= 5 for k in ("empathy", "overall"))
    assert ATTRIBUTION.search("I think you are hiding how upset you are.")
    assert not ATTRIBUTION.search("It's okay to take your time.")


def test_krippendorff_and_holm():
    assert krippendorff_alpha_interval(np.array([[1, 2, 3], [1, 2, 3]])) == pytest.approx(1.0)
    assert krippendorff_alpha_interval(np.array([[1, 3], [2, 3]])) == pytest.approx(1 - 0.5 / (22 / 12))
    assert holm([0.01, 0.04, np.nan, 0.03]) == pytest.approx([0.03, 0.06, np.nan, 0.06], nan_ok=True)


def test_run_stage3_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for s in range(3):
        for t in range(8):
            rows.append({"unit_id": f"s{s}_{t}", "seq_id": f"s{s}", "subject_id": f"s{s}", "group_id": "g",
                         "order": t, "start": 5.0 * t, "end": 5.0 * t + 5, "role": "window", "fold": "F1",
                         "vis_valence": rng.uniform(-1, 1), "vis_arousal": 0.1, "hid_valence": rng.uniform(-1, 1),
                         "hid_arousal": 0.2, "pred_vis_valence": 0.1, "pred_vis_arousal": 0.0,
                         "pred_hid_valence": -0.3, "pred_hid_arousal": 0.4, "pred_d_valence": -0.4,
                         "pred_d_arousal": 0.4, "u_s1": 0.7, "score": 0.3, "route": ["A", "B", "NOISE"][t % 3],
                         "route_prob": 0.6, "inc_type": "valence", "cue_valence": "hidden_more_negative",
                         "cue_arousal": "", "trend_valence": -0.1, "gt_route": ["A", "B", None][t % 3]})
    R = pd.DataFrame(rows)
    d = tmp_path / "results" / "rx" / "toy" / "ours" / "seed0"
    d.mkdir(parents=True)
    R.to_csv(d / "routes_clean.csv", index=False)
    (tmp_path / "toy").mkdir()
    U = R[["unit_id", "seq_id", "order", "start"]].assign(transcript=[f"turn {i}" for i in range(len(R))])
    U.to_csv(tmp_path / "toy" / "units.csv", index=False)
    exp = {"name": "s3", "source_exp": "rx", "datasets": ["toy"], "method": "ours", "seed": 0,
           "backend": {"kind": "echo"}, "judge": {"kind": "echo"}, "n_items": 9,
           "conditions": ["vanilla", "visible_only", "direct_hidden", "routed", "oracle_routed", "always_B"],
           "_root": str(tmp_path)}
    run_stage3(exp, None, None)
    out = tmp_path / "results" / "s3" / "toy"
    resp = pd.read_json(out / "responses.jsonl", lines=True)
    assert resp.unit_id.nunique() == 9
    assert set(resp.condition) == set(exp["conditions"])
    assert resp[resp.condition == "oracle_routed"].gt_route.notna().all()
    b = resp[resp.path == "B"]
    assert len(b) and b.intent.isin(INTENTS).all() and b.strategy.isin(STRATEGIES).all()
    assert (out / "judge_summary.csv").exists() and (out / "human_eval" / "human_eval_sheet.csv").exists()
    sheet = pd.read_csv(out / "human_eval" / "human_eval_sheet.csv")
    assert "condition" not in sheet.columns
    with pytest.raises(FileNotFoundError):
        run_stage3({**exp, "source_exp": "missing"}, "generate", None)


def test_llm_rating_baseline_format():
    from rtr.baselines.llm_rating import rate_units

    U = pd.DataFrame({"unit_id": ["a", "b", "c"], "seq_id": "s", "group_id": "g", "subject_id": "s", "role": "speaker",
                      "order": [0, 1, 2], "start": [0.0, 5, 10], "end": [5.0, 10, 15], "transcript": ["hi", "ok", "well"],
                      "vis_valence": 0.0, "vis_arousal": 0.0, "hid_valence": 0.5, "hid_arousal": 0.0})
    P = rate_units(U, EchoBackend())
    assert len(P) == 3 and not P.parse_failed.any()
    assert P[["pred_vis_valence", "pred_hid_arousal"]].abs().le(1).all().all()
    assert np.allclose(P.pred_d_valence, P.pred_hid_valence - P.pred_vis_valence)
