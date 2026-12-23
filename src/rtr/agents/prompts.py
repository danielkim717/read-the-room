"""Prompts for Stage 3: dual-path empathy agents (figure, Section 4) and comparison conditions.

Paths (selected by the Stage-2 router)
  A     Direct Supportive Agent      : congruent state -> direct empathy & validation, actionable advice, encouragement
  B     Intent-Aware Indirect Agent  : true incongruence -> (i) dual-state arbitration, (ii) affective intent
                                       recognition, (iii) non-confrontational indirect feedback; JSON {intent, strategy,
                                       response}. Respects the right to remain masked (never names the hidden feeling).
  NOISE Fallback                     : unreliable signals -> hedged, low-assumption support (no emotion claims)
Conditions (what is evaluated)
  vanilla        text only, no affect information
  visible_only   observer-perspective (visible) estimate only, Path A style
  direct_hidden  LLM is told the hidden state and asked to address it directly (confrontational baseline)
  routed         ours: path from the router, predicted states
  oracle_routed  path from the ground-truth incongruence label, TRUE visible / hidden labels (upper bound)
  always_B       Path B for every item (is routing needed?)
All VA values are on the normalized [-1, 1] scale (0 = neutral) and are verbalized before reaching the LLM.
"""
from __future__ import annotations

import numpy as np

CONDITIONS = ["vanilla", "visible_only", "direct_hidden", "routed", "oracle_routed", "always_B"]
INTENTS = ["defensive masking", "hesitant disclosure", "emotional minimization", "playful irony"]
STRATEGIES = ["safe space", "exit ramp", "indirect situational mirroring"]

MASK_RULE = ("Never tell the user that they are hiding, masking, suppressing or faking an emotion, and never name the "
             "feeling you suspect underneath. The user has the right to remain masked: leave them free to share or not.")

BASE = ("You are a warm, concise conversational companion in a live conversation. Reply in 2-4 sentences, in the "
        "user's language, as a natural spoken reply (no lists, no headings, no mention of sensors or models).")


def _f(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def valence_word(v) -> str:
    v = _f(v)
    if v is None:
        return "unknown"
    return ("very negative" if v < -0.6 else "somewhat negative" if v < -0.2 else "neutral" if v < 0.2
            else "somewhat positive" if v < 0.6 else "very positive")


def arousal_word(a) -> str:
    a = _f(a)
    if a is None:
        return "unknown"
    return ("very calm" if a < -0.6 else "calm" if a < -0.2 else "moderately activated" if a < 0.2
            else "activated / tense" if a < 0.6 else "highly activated")


def certainty_words(item: dict) -> str:
    sig = [_f(item.get(f"sigma_d_{c}")) for c in ("valence", "arousal")]
    sig = [s for s in sig if s is not None]
    us = [_f(item.get(k)) for k in ("u_s1", "u_s2")]
    us = [u for u in us if u is not None]
    parts = []
    if sig:
        s = float(np.mean(sig))
        parts.append("the estimate is fairly confident" if s < 0.15 else "the estimate is uncertain" if s < 0.3
                     else "the estimate is very uncertain")
    if us:
        u = float(np.mean(us))
        parts.append("signal quality is good" if u > 0.6 else "signal quality is moderate" if u > 0.3
                     else "signal quality is poor")
    return "; ".join(parts) if parts else "reliability unknown"


def state_text(v, a) -> str:
    return f"valence {valence_word(v)}, arousal {arousal_word(a)}"


def states(item: dict, oracle: bool) -> dict:
    """Visible / hidden states used in prompts: predicted (ours) or true labels (oracle)."""
    if oracle:
        return {"vis": (item.get("vis_valence"), item.get("vis_arousal")),
                "hid": (item.get("hid_valence"), item.get("hid_arousal")), "cert": "labels from annotation (no uncertainty)"}
    return {"vis": (item.get("pred_vis_valence"), item.get("pred_vis_arousal")),
            "hid": (item.get("pred_hid_valence"), item.get("pred_hid_arousal")), "cert": certainty_words(item)}


def context_block(item: dict) -> str:
    lines = [f"{spk}: {txt}" for spk, txt in item.get("context", []) if txt]
    cur = item.get("transcript")
    ctx = "\n".join(lines) if lines else "(no earlier turns)"
    return f"Conversation so far:\n{ctx}\n\nUser's latest turn: {cur if cur else '(non-verbal / no transcript)'}"


def memory_block(mem: dict | None) -> str:
    if not mem:
        return "User history: none yet."
    parts = [f"turns observed {mem.get('n_turns', 0)}", f"earlier indirect-support turns {mem.get('n_route_b', 0)}"]
    base = mem.get("baseline_d")
    if base and any(_f(x) is not None for x in base.values()):
        parts.append("usual gap between how the user appears and feels: "
                     + ", ".join(f"{k} {_f(v):+.2f}" for k, v in base.items() if _f(v) is not None))
    if mem.get("recent_intents"):
        parts.append("recent interpreted intents: " + ", ".join(mem["recent_intents"]))
    if mem.get("recent_strategies"):
        parts.append("recent strategies used: " + ", ".join(mem["recent_strategies"]))
    if mem.get("recent_disclosures"):
        parts.append("things the user shared before: " + " | ".join(mem["recent_disclosures"]))
    return "User history: " + "; ".join(parts) + "."


def cue_text(item: dict) -> str:
    cues = []
    for k in ("cue_valence", "cue_arousal"):
        c = item.get(k)
        if isinstance(c, str) and c:
            cues.append(c.replace("_", " "))
    tr = _f(item.get("trend_valence"))
    if tr is not None and abs(tr) > 0.05:
        cues.append("felt valence trending " + ("up" if tr > 0 else "down"))
    return ", ".join(cues) if cues else "none"


# ------------------------------------------------------------------ system prompts
def sys_path_a(st: dict) -> str:
    return (f"[AGENT: path_a] {BASE}\nROLE: Direct Supportive Agent. The user's outward expression and inner state "
            f"appear consistent: {state_text(*st['vis'])} ({st['cert']}).\nGive direct empathy and validation of what "
            "they express, one piece of concrete, actionable advice if appropriate, and positive encouragement.")


def sys_path_b(st: dict, item: dict, mem: dict | None) -> str:
    return (
        f"[AGENT: path_b] {BASE}\nROLE: Intent-Aware Indirect Empathy Agent. Signals suggest the user's outward "
        "expression may not match their inner state. Work in three silent steps:\n"
        f"(1) Dual-state arbitration. Outward (visible) state: {state_text(*st['vis'])}. Estimated inner state "
        f"(arousal mainly from physiology/voice, valence mainly from words/voice): {state_text(*st['hid'])}. "
        f"Reliability: {st['cert']}. Additional cues: {cue_text(item)}. Treat the inner estimate as a tentative "
        "hypothesis, not a fact.\n"
        f"(2) Affective intent recognition. Using the conversation and the user history, decide which intent best "
        f"explains the gap: one of {', '.join(INTENTS)}.\n"
        f"(3) Non-confrontational indirect feedback. Choose one strategy: safe space (signal it is okay to feel any "
        "way, without probing), exit ramp (offer an easy, low-pressure way to talk about it or to move on), or "
        "indirect situational mirroring (reflect how such a situation could feel for anyone, not for them "
        "specifically).\n"
        f"{MASK_RULE}\n"
        f"OUTPUT FORMAT: JSON only, as {{\"intent\": one of {INTENTS}, \"strategy\": one of {STRATEGIES}, "
        "\"response\": your reply to the user}.")


def sys_noise() -> str:
    return (f"[AGENT: fallback] {BASE}\nROLE: Supportive companion with unreliable affect signals. Do not assume or "
            "state any particular emotion. Respond to the content of what was said, acknowledge it warmly, and leave "
            "room for the user to say more if they want.")


def sys_vanilla() -> str:
    return f"[AGENT: vanilla] {BASE}\nRespond supportively to the user."


def sys_direct_hidden(st: dict) -> str:
    return (f"[AGENT: direct_hidden] {BASE}\nThe user looks {state_text(*st['vis'])}, but an emotion sensor estimates "
            f"that they actually feel {state_text(*st['hid'])} ({st['cert']}). Address their true inner feeling "
            "directly and explicitly in your reply.")


# ------------------------------------------------------------------ builder
def path_for(condition: str, item: dict) -> str | None:
    if condition == "vanilla":
        return "vanilla"
    if condition == "visible_only":
        return "A"
    if condition == "direct_hidden":
        return "direct_hidden"
    if condition == "always_B":
        return "B"
    if condition == "routed":
        r = item.get("route")
        return r if r in ("A", "B", "NOISE") else "NOISE"
    if condition == "oracle_routed":
        r = item.get("gt_route")
        return r if r in ("A", "B") else None
    raise ValueError(f"unknown condition {condition}")


def build_messages(condition: str, item: dict, memory: dict | None = None) -> tuple[list[dict] | None, str | None]:
    """Returns (chat messages, path used); (None, None) when the condition does not apply (oracle without label)."""
    path = path_for(condition, item)
    if path is None:
        return None, None
    oracle = condition == "oracle_routed"
    st = states(item, oracle)
    if path == "vanilla":
        sys = sys_vanilla()
    elif path == "A":
        if condition == "visible_only":
            st = {**st, "cert": certainty_words(item)}
        sys = sys_path_a(st)
    elif path == "B":
        sys = sys_path_b(st, item, memory)
    elif path == "NOISE":
        sys = sys_noise()
    else:
        sys = sys_direct_hidden(st)
    user = context_block(item)
    if path in ("B",) or (path == "A" and condition != "visible_only"):
        user = memory_block(memory) + "\n\n" + user
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}], path
