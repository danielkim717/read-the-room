"""Per-subject memory: the closed-loop personal baseline & memory update of the figure.

State (JSON-serializable), updated AFTER each processed turn, so the prompt for turn t only sees turns < t:
  n_turns, n_route_b           counts
  baseline_d                   EMA of predicted Δ (hidden - visible) per VA dimension = personal gap baseline
  recent_intents / strategies  last K Path-B interpretations (from the agent's own JSON output)
  recent_disclosures           last K user transcripts produced while on Path B (what the user opened up about)
"""
from __future__ import annotations

import copy

import numpy as np

K_RECENT = 3


def new_memory() -> dict:
    return {"n_turns": 0, "n_route_b": 0, "baseline_d": {"valence": None, "arousal": None},
            "recent_intents": [], "recent_strategies": [], "recent_disclosures": [], "last_order": None}


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def update_memory(mem: dict, item: dict, path: str | None, intent: str | None = None, strategy: str | None = None,
                  alpha: float = 0.8) -> dict:
    """Return a new memory after observing `item` (never mutates the input; enforces time order)."""
    m = copy.deepcopy(mem)
    order = _f(item.get("order"))
    if m["last_order"] is not None and order is not None and order < m["last_order"]:
        raise ValueError("memory updates must follow time order (causality)")
    m["last_order"] = order
    m["n_turns"] += 1
    for c in ("valence", "arousal"):
        d = _f(item.get(f"pred_d_{c}"))
        if d is None:
            continue
        b = m["baseline_d"][c]
        m["baseline_d"][c] = d if b is None else alpha * b + (1 - alpha) * d
    if path == "B":
        m["n_route_b"] += 1
        if intent:
            m["recent_intents"] = (m["recent_intents"] + [intent])[-K_RECENT:]
        if strategy:
            m["recent_strategies"] = (m["recent_strategies"] + [strategy])[-K_RECENT:]
        t = item.get("transcript")
        if isinstance(t, str) and t.strip():
            m["recent_disclosures"] = (m["recent_disclosures"] + [t.strip()[:160]])[-K_RECENT:]
    return m
