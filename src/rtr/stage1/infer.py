"""Convert Stage-1 predictions into the fixed Stage-2 input format (docs/stage1_output_schema.json).

Router fields (route, route_prob, incongruence type) are produced by the router (다음 단계 구현);
until then they are null and `router_ready` is false.
"""
from __future__ import annotations

import json
import math

import pandas as pd

from ..config import EMOTIONS, VA

SCHEMA_VERSION = "0.1"


def _f(x, lo=None, hi=None):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    x = float(x)
    if lo is not None:
        x = min(max(x, lo), hi)
    return round(x, 4)


def to_records(P: pd.DataFrame) -> list[dict]:
    recs = []
    for r in P.itertuples(index=False):
        r = r._asdict()
        sig = {c: _f(r.get(f"sigma_d_{c}")) for c in VA}
        d = {c: _f(r.get(f"pred_d_{c}")) for c in VA}
        lcb = {c: (None if d[c] is None or sig[c] is None else round(abs(d[c]) - sig[c], 4)) for c in VA}
        recs.append({
            "schema_version": SCHEMA_VERSION,
            "pid": int(r["pid"]), "window": int(r["win"]), "t_end_sec": _f(r["sec_end"]),
            "visible": {"arousal": _f(r["pred_vis_arousal"], 1, 5), "valence": _f(r["pred_vis_valence"], 1, 5),
                        "emotions": {e: _f(r[f"pred_vis_{e}"], 1, 4) for e in EMOTIONS}},
            "hidden": {"arousal": _f(r["pred_hid_arousal"], 1, 5), "valence": _f(r["pred_hid_valence"], 1, 5),
                       "emotions": {e: _f(r[f"pred_hid_{e}"], 1, 4) for e in EMOTIONS}},
            "delta": {"arousal": d["arousal"], "valence": d["valence"]},          # sign: + = 본인이 겉보다 더 높음
            "sigma_delta": sig,
            "d_val": None if d["valence"] is None else abs(d["valence"]),
            "d_aro": None if d["arousal"] is None else abs(d["arousal"]),
            "d_lcb": {"valence": lcb["valence"], "arousal": lcb["arousal"]},       # |Δ̂| - k·σ (k=1)
            "reliability": {k[2:]: _f(v) for k, v in r.items() if k.startswith("u_")},
            "quality_flags": {"self_speaking": bool(r["self_speaking"])},
            "route": None, "route_prob": None, "incongruence_type": None, "router_ready": False,
            "cues": None,
        })
    return recs


def export_jsonl(P: pd.DataFrame, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in to_records(P):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
