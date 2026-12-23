"""Stage-2 output records (schema v0.2, docs/stage1_output_schema.json): one JSON object per routed unit."""
from __future__ import annotations

import json
import math

import pandas as pd

SCHEMA_VERSION = "0.2"
VA = ["valence", "arousal"]


def _f(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    try:
        return round(float(x), 4)
    except (TypeError, ValueError):
        return None


def _s(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) or x == "" else str(x)


def to_records(R: pd.DataFrame, dataset: str) -> list[dict]:
    recs = []
    for r in R.to_dict("records"):
        d = {c: _f(r.get(f"pred_d_{c}")) for c in VA}
        sig = {c: _f(r.get(f"sigma_d_{c}")) for c in VA}
        recs.append({
            "schema_version": SCHEMA_VERSION, "dataset": dataset, "unit_id": str(r["unit_id"]), "seq_id": str(r["seq_id"]),
            "subject_id": str(r.get("subject_id")), "order": int(r["order"]), "t_end_sec": _f(r.get("end")),
            "scale": "normalized [-1, 1], 0 = neutral",
            "visible": {c: _f(r.get(f"pred_vis_{c}")) for c in VA},
            "hidden": {c: _f(r.get(f"pred_hid_{c}")) for c in VA},
            "delta": d, "sigma_delta": sig,
            "d_lcb": {c: (None if d[c] is None or sig[c] is None else round(abs(d[c]) - sig[c], 4)) for c in VA},
            "reliability": {k[2:]: _f(v) for k, v in r.items() if k.startswith("u_s")},
            "quality_flags": {"speaking": bool(r.get("speaking", True)), "role": _s(r.get("role"))},
            "route": _s(r.get("route")), "route_prob": _f(r.get("route_prob")), "route_score": _f(r.get("score")),
            "incongruence_type": _s(r.get("inc_type")),
            "cues": {"valence_direction": _s(r.get("cue_valence")), "arousal_direction": _s(r.get("cue_arousal")),
                     "trend_valence": _f(r.get("trend_valence"))},
            "router_ready": True,
        })
    return recs


def write_jsonl(R: pd.DataFrame, dataset: str, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in to_records(R, dataset):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
