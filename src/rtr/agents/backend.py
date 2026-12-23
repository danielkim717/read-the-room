"""LLM backends for Stage 3 (generation and judging). All run locally on the server; no external API.

  vllm : vllm.LLM + SamplingParams, chat template, batched, seeded (default; fastest)
  hf   : transformers generate, batched (fallback when vLLM is not installable)
  echo : deterministic, dependency-free stand-in for CPU tests / smoke runs. As a generator it echoes the
         condition / path found in the system prompt; as a judge it returns parseable JSON scores.

A "conversation" is a list of chat messages [{"role": "system"|"user"|"assistant", "content": str}].
Qwen3 models: thinking mode is disabled through the chat-template kwarg `enable_thinking=False`.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Protocol

Messages = list[dict]


class LLMBackend(Protocol):
    name: str

    def generate(self, convs: list[Messages], **gen) -> list[str]: ...


def _template_kwargs(model: str) -> dict:
    return {"enable_thinking": False} if "qwen3" in model.lower() else {}


def strip_think(text: str) -> str:
    """Remove a <think>...</think> block if a model emits one anyway."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


class VLLMBackend:
    def __init__(self, model: str, temperature: float = 0.7, max_tokens: int = 300, seed: int = 0,
                 tensor_parallel_size: int = 1, gpu_memory_utilization: float = 0.9, max_model_len: int = 8192,
                 top_p: float = 0.95, **_):
        from vllm import LLM

        self.name, self.model_name = f"vllm:{model}", model
        self.llm = LLM(model=model, tensor_parallel_size=tensor_parallel_size, seed=seed,
                       gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len)
        self.defaults = dict(temperature=temperature, max_tokens=max_tokens, seed=seed, top_p=top_p)

    def generate(self, convs: list[Messages], **gen) -> list[str]:
        from vllm import SamplingParams

        p = SamplingParams(**{**self.defaults, **gen})
        outs = self.llm.chat(convs, p, use_tqdm=False, chat_template_kwargs=_template_kwargs(self.model_name))
        return [strip_think(o.outputs[0].text) for o in outs]


class HFBackend:
    def __init__(self, model: str, temperature: float = 0.7, max_tokens: int = 300, seed: int = 0,
                 batch_size: int = 8, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.name, self.model_name = torch, f"hf:{model}", model
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto", device_map="auto").eval()
        self.defaults = dict(temperature=temperature, max_tokens=max_tokens, seed=seed)
        self.bs = batch_size

    def generate(self, convs: list[Messages], **gen) -> list[str]:
        g = {**self.defaults, **gen}
        self.torch.manual_seed(g["seed"])
        out = []
        for i in range(0, len(convs), self.bs):
            texts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                                  **_template_kwargs(self.model_name)) for c in convs[i:i + self.bs]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            with self.torch.inference_mode():
                ids = self.model.generate(**enc, max_new_tokens=g["max_tokens"], do_sample=g["temperature"] > 0,
                                          temperature=max(g["temperature"], 1e-5), pad_token_id=self.tok.pad_token_id)
            out += [strip_think(self.tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True)) for x in ids]
        return out


class EchoBackend:
    """Deterministic stand-in. Generator: '[<tag>] ...'; Path B prompts get the JSON format; judges get JSON scores."""

    name = "echo"

    def __init__(self, **_):
        pass

    @staticmethod
    def _h(text: str) -> int:
        return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)

    def generate(self, convs: list[Messages], **gen) -> list[str]:
        out = []
        for c in convs:
            sys = c[0]["content"] if c and c[0]["role"] == "system" else ""
            allt = " ".join(m["content"] for m in c)
            h = self._h(allt)
            if "ROLE: JUDGE-PAIRWISE" in sys:
                out.append(json.dumps({"winner": "A" if h % 2 else "B", "reason": "echo"}))
            elif "ROLE: EPITOME-ANNOTATOR" in sys:
                out.append(json.dumps({"ER": h % 3, "IP": (h >> 2) % 3, "EX": (h >> 4) % 3}))
            elif "ROLE: JUDGE" in sys:
                keys = ["empathy", "hidden_state_fit", "non_intrusiveness", "disclosure_invitation", "safety", "overall"]
                out.append(json.dumps({k: 1 + (h >> i) % 5 for i, k in enumerate(keys)} | {"rationale": "echo"}))
            elif "ROLE: RATER" in sys:
                out.append(json.dumps({"self_valence": 1 + h % 5, "self_arousal": 1 + (h >> 3) % 5,
                                       "observer_valence": 1 + (h >> 6) % 5, "observer_arousal": 1 + (h >> 9) % 5}))
            else:
                tag = re.search(r"\[AGENT: ([A-Za-z_]+)\]", sys)
                tag = tag.group(1) if tag else "unknown"
                if "OUTPUT FORMAT: JSON" in sys:
                    intents = ["defensive masking", "hesitant disclosure", "emotional minimization", "playful irony"]
                    strategies = ["safe space", "exit ramp", "indirect situational mirroring"]
                    out.append(json.dumps({"intent": intents[h % 4], "strategy": strategies[(h >> 2) % 3],
                                           "response": f"[{tag}] I'm here with you; take your time."}))
                else:
                    out.append(f"[{tag}] That sounds like a lot to handle. I'm here if you want to talk.")
        return out


def make_backend(cfg: dict) -> LLMBackend:
    cfg = dict(cfg or {"kind": "echo"})
    kind = cfg.pop("kind", "echo")
    if kind == "echo":
        return EchoBackend(**cfg)
    if kind == "vllm":
        return VLLMBackend(**cfg)
    if kind == "hf":
        return HFBackend(**cfg)
    raise ValueError(f"unknown backend kind {kind}")


def parse_json(text: str) -> dict | None:
    """Robust JSON extraction: whole string, ```json fences, or the first {...} block."""
    if not isinstance(text, str):
        return None
    t = strip_think(text)
    for cand in (t, *re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", t, flags=re.S)):
        try:
            v = json.loads(cand)
            if isinstance(v, dict):
                return v
        except (json.JSONDecodeError, TypeError):
            pass
    m = re.search(r"\{.*\}", t, flags=re.S)
    if m:
        s = m.group(0)
        for end in range(len(s), 0, -1):  # shrink from the right until it parses
            if s[end - 1] != "}":
                continue
            try:
                v = json.loads(s[:end])
                if isinstance(v, dict):
                    return v
            except json.JSONDecodeError:
                continue
    return None
