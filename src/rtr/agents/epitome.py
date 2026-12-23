"""EPITOME empathy scoring (Sharma, Miner, Atkins, Althoff, EMNLP 2020).

Three communication mechanisms of empathy, each scored 0 = none, 1 = weak, 2 = strong:
  ER  Emotional Reactions  warmth / compassion / concern  (weak: "Everything will be fine"; strong: names the emotion)
  IP  Interpretations      understanding of the seeker's feelings (weak: "I understand"; strong: names the inferred
                           feeling or shares a similar experience)
  EX  Explorations         probing unstated feelings / experiences (weak: "What happened?"; strong: specific probe)

Classifier (primary score)
  The authors release training code and the Reddit portion of the data (3,081 seeker/response pairs, 3 csv files),
  but no trained weights. We re-train the paper's model on the server with the paper's settings:
    two RoBERTa-base encoders (seeker frozen, as in the official train.py), response-to-seeker single-head attention
    with a residual sum, 3-way empathy head on the response <s> token, per-token rationale head;
    loss = λ_EI·CE(level) + λ_RE·CE(rationale), λ_EI = 1.0, λ_RE = 0.5, lr 2e-5, batch 32, 4 epochs, max_len 64,
    dropout 0.1, AdamW (eps 1e-8), linear decay, grad clip 1.0, seed 12, stratified 75 / 5 / 20 split.
  Deviations from the official code (written to config.json): modern transformers API; the seeker padding tokens are
  masked in the attention (the official code attends to padding); no TalkLife data and no domain-adaptive
  pre-training (neither is released). Test accuracy / macro-F1 are written next to the paper's Reddit numbers.
  Scoring input in Stage 3: seeker post = the user's latest turn, response post = the agent reply.

LLM cross-check (optional, `epitome.llm_check`)
  The classifier is trained on Reddit mental-health threads, so it is applied out of domain here. The judge LLM
  annotates the same 0/1/2 levels from the paper's definitions; quadratic-weighted κ between the two is reported as a
  validity check of the classifier on this domain.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

MECHS = {"ER": "emotional-reactions-reddit.csv", "IP": "interpretations-reddit.csv", "EX": "explorations-reddit.csv"}
URL = "https://raw.githubusercontent.com/behavioral-data/Empathy-Mental-Health/master/dataset/{}"
# paper Table 3, "Our Model", Reddit (accuracy %, macro-F1 %)
PAPER_REDDIT = {"ER": (79.43, 74.46), "IP": (84.04, 62.60), "EX": (92.61, 72.58)}
LEVELS = ["none", "weak", "strong"]
DEFAULTS = {"encoder": "roberta-base", "max_len": 64, "lr": 2e-5, "batch_size": 32, "epochs": 4, "lambda_EI": 1.0,
            "lambda_RE": 0.5, "dropout": 0.1, "seed": 12, "freeze_seeker": True, "split": [0.75, 0.05, 0.20]}
SCORE_COLS = [f"epitome_{m}" for m in MECHS] + ["epitome_total"]


# ------------------------------------------------------------------ data
def download(dst: Path) -> Path:
    """Fetch the three released Reddit csv files (public GitHub) once."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in MECHS.values():
        p = dst / f
        if not p.exists():
            urllib.request.urlretrieve(URL.format(f), p)
    return dst


def load_mechanism(data_dir: Path, mech: str) -> pd.DataFrame:
    df = pd.read_csv(Path(data_dir) / MECHS[mech])
    need = {"seeker_post", "response_post", "level", "rationales"}
    if not need <= set(df.columns):
        raise ValueError(f"{MECHS[mech]}: expected columns {sorted(need)}, got {list(df.columns)}")
    df = df.dropna(subset=["seeker_post", "response_post", "level"]).reset_index(drop=True)
    df["level"] = df["level"].astype(int)
    df["rationales"] = df["rationales"].fillna("").astype(str)
    return df


def rationale_token_labels(text: str, rationales: str, offsets) -> list[int]:
    """1 for response tokens inside any '|'-separated rationale span (char overlap), else 0."""
    spans = []
    for r in rationales.split("|"):
        r = r.strip()
        if not r:
            continue
        s = text.find(r)
        while s >= 0:
            spans.append((s, s + len(r)))
            s = text.find(r, s + 1)
    out = []
    for a, b in offsets:
        out.append(int(b > a and any(a < e and b > s for s, e in spans)))
    return out


def split_indices(levels: np.ndarray, split, seed: int) -> dict[str, np.ndarray]:
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(levels))
    tr_dev, te = train_test_split(idx, test_size=split[2], stratify=levels, random_state=seed)
    dev_share = split[1] / (split[0] + split[1])
    tr, dev = train_test_split(tr_dev, test_size=dev_share, stratify=levels[tr_dev], random_state=seed)
    return {"train": np.sort(tr), "dev": np.sort(dev), "test": np.sort(te)}


# ------------------------------------------------------------------ model
def build_model(encoder, dropout: float = 0.1, freeze_seeker: bool = True):
    """`encoder`: a hub id (pretrained weights) or a transformers config object (random init, tests)."""
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    class EpitomeModel(nn.Module):
        def __init__(self):
            super().__init__()
            if isinstance(encoder, str):
                self.seeker = AutoModel.from_pretrained(encoder, add_pooling_layer=False)
                self.responder = AutoModel.from_pretrained(encoder, add_pooling_layer=False)
            else:
                self.seeker = AutoModel.from_config(encoder, add_pooling_layer=False)
                self.responder = AutoModel.from_config(encoder, add_pooling_layer=False)
            H = self.responder.config.hidden_size
            self.attn = nn.MultiheadAttention(H, 1, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Dropout(dropout), nn.Linear(H, 3))
            self.rationale = nn.Linear(H, 2)
            if freeze_seeker:
                for p in self.seeker.parameters():
                    p.requires_grad = False

        def forward(self, s_ids, s_mask, r_ids, r_mask):
            sp = self.seeker(input_ids=s_ids, attention_mask=s_mask).last_hidden_state
            rp = self.responder(input_ids=r_ids, attention_mask=r_mask).last_hidden_state
            a, _ = self.attn(rp, sp, sp, key_padding_mask=~s_mask.bool())
            rp = rp + self.drop(a)
            return self.head(rp[:, 0]), self.rationale(rp)

    return EpitomeModel()


def encode(tok, seekers, responses, max_len: int, rationales=None):
    import torch

    s = tok(list(seekers), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    r = tok(list(responses), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt",
            return_offsets_mapping=rationales is not None)
    out = {"s_ids": s["input_ids"], "s_mask": s["attention_mask"], "r_ids": r["input_ids"], "r_mask": r["attention_mask"]}
    if rationales is not None:
        out["rat"] = torch.tensor([rationale_token_labels(t, ra, off.tolist())
                                   for t, ra, off in zip(responses, rationales, r["offset_mapping"])])
    return out


# ------------------------------------------------------------------ train / evaluate
def _batches(n: int, bs: int, rng=None):
    idx = rng.permutation(n) if rng is not None else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def _evaluate(model, enc, levels, bs, dev) -> dict:
    import torch
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    model.eval()
    pred = []
    with torch.inference_mode():
        for b in _batches(len(levels), bs):
            logits, _ = model(*(enc[k][b].to(dev) for k in ("s_ids", "s_mask", "r_ids", "r_mask")))
            pred.append(logits.argmax(-1).cpu().numpy())
    p = np.concatenate(pred) if pred else np.array([], int)
    return {"n": int(len(levels)), "accuracy": float(accuracy_score(levels, p) * 100),
            "macro_f1": float(f1_score(levels, p, average="macro", labels=[0, 1, 2], zero_division=0) * 100),
            "confusion": confusion_matrix(levels, p, labels=[0, 1, 2]).tolist()}


def train_mechanism(mech: str, data_dir: Path, out_dir: Path, cfg: dict | None = None, device: str = "cuda",
                    tokenizer=None, encoder=None, limit: int | None = None) -> dict:
    """Train one mechanism classifier; writes model.pt, config.json, metrics.json, split.json to out_dir."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    cfg = {**DEFAULTS, **(cfg or {})}
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    df = load_mechanism(data_dir, mech)
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=cfg["seed"]).reset_index(drop=True)
    tok = tokenizer or AutoTokenizer.from_pretrained(cfg["encoder"])
    sp = split_indices(df.level.to_numpy(), cfg["split"], cfg["seed"])
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    model = build_model(encoder or cfg["encoder"], cfg["dropout"], cfg["freeze_seeker"]).to(dev)
    enc = {k: encode(tok, df.seeker_post.iloc[ix], df.response_post.iloc[ix], cfg["max_len"],
                     df.rationales.iloc[ix].tolist() if k == "train" else None) for k, ix in sp.items()}
    y = {k: torch.tensor(df.level.iloc[ix].to_numpy()) for k, ix in sp.items()}
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], eps=1e-8)
    n_tr = len(sp["train"])
    steps = cfg["epochs"] * int(np.ceil(n_tr / cfg["batch_size"]))
    sched = get_linear_schedule_with_warmup(opt, 0, steps)
    log = []
    for ep in range(cfg["epochs"]):
        model.train()
        tot = 0.0
        for b in _batches(n_tr, cfg["batch_size"], rng):
            E = enc["train"]
            logits, rat = model(*(E[k][b].to(dev) for k in ("s_ids", "s_mask", "r_ids", "r_mask")))
            m = E["r_mask"][b].to(dev).bool()
            loss = cfg["lambda_EI"] * F.cross_entropy(logits, y["train"][b].to(dev)) + \
                cfg["lambda_RE"] * F.cross_entropy(rat[m], E["rat"][b].to(dev)[m])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        d = _evaluate(model, enc["dev"], y["dev"].numpy(), cfg["batch_size"], dev)
        log.append({"epoch": ep + 1, "train_loss": tot / max(n_tr, 1), "dev_acc": d["accuracy"], "dev_f1": d["macro_f1"]})
        print(f"[epitome/{mech}] epoch {ep + 1}: loss {log[-1]['train_loss']:.4f} dev acc {d['accuracy']:.1f} "
              f"F1 {d['macro_f1']:.1f}")
    test = _evaluate(model, enc["test"], y["test"].numpy(), cfg["batch_size"], dev)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    tok.save_pretrained(out_dir / "tokenizer")
    conf = {**cfg, "mechanism": mech, "n_pairs": len(df), "label_names": LEVELS,
            "encoder_config": None if encoder is None or isinstance(encoder, str) else encoder.to_dict(),
            "deviations": ["transformers>=4 API", "seeker padding masked in attention",
                           "Reddit portion only (TalkLife not released)", "no domain-adaptive pre-training"]}
    (out_dir / "config.json").write_text(json.dumps(conf, indent=1))
    (out_dir / "split.json").write_text(json.dumps({k: v.tolist() for k, v in sp.items()}))
    pa, pf = PAPER_REDDIT[mech]
    metrics = {"test": test, "dev_log": log, "paper_reddit": {"accuracy": pa, "macro_f1": pf}}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"[epitome/{mech}] test acc {test['accuracy']:.1f} / macro-F1 {test['macro_f1']:.1f} "
          f"(paper Reddit {pa} / {pf}) -> {out_dir}")
    return metrics


def train_all(model_root: Path, data_dir: Path, cfg: dict | None = None, device: str = "cuda", mechs=None,
              force: bool = False) -> str:
    """Train ER / IP / EX (skips a mechanism whose model.pt exists unless force) and write test_metrics.md."""
    data_dir = download(data_dir)
    rows = []
    for m in mechs or list(MECHS):
        d = Path(model_root) / m
        if (d / "model.pt").exists() and (d / "metrics.json").exists() and not force:
            print(f"[epitome/{m}] exists: {d} (use --force to retrain)")
            r = json.loads((d / "metrics.json").read_text())["test"]
        else:
            r = train_mechanism(m, data_dir, d, cfg, device)["test"]
        rows.append(f"| {m} | {r['accuracy']:.1f} | {r['macro_f1']:.1f} | {PAPER_REDDIT[m][0]} | {PAPER_REDDIT[m][1]} |")
    md = "\n".join(["| mechanism | acc | macro-F1 | paper acc (Reddit) | paper macro-F1 (Reddit) |", "|---|---|---|---|---|"]
                   + rows)
    (Path(model_root) / "test_metrics.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return md


# ------------------------------------------------------------------ scoring
def load_scorer(model_dir: Path, device: str = "cuda", tokenizer=None, encoder=None):
    import torch
    from transformers import AutoTokenizer

    model_dir = Path(model_dir)
    if not (model_dir / "model.pt").exists():
        raise FileNotFoundError(f"{model_dir / 'model.pt'} not found: run `python -m rtr.run epitome-train` first")
    cfg = json.loads((model_dir / "config.json").read_text())
    tok = tokenizer or AutoTokenizer.from_pretrained(model_dir / "tokenizer")
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    if encoder is None and cfg.get("encoder_config"):  # randomly initialised test encoder
        from transformers import AutoConfig

        ec = dict(cfg["encoder_config"])
        encoder = AutoConfig.for_model(ec.pop("model_type"), **ec)
    model = build_model(encoder or cfg["encoder"], cfg["dropout"], True)
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
    return model.to(dev).eval(), tok, cfg, dev


def score_pairs(seekers, responses, model_root: Path, device: str = "cuda", batch_size: int = 64,
                tokenizer=None, encoder=None) -> pd.DataFrame:
    """Level (argmax, 0/1/2) per mechanism, the expected level under the softmax, and the 0-6 total of the levels."""
    import torch

    seekers = [str(s) if isinstance(s, str) and s.strip() else "" for s in seekers]
    responses = [str(r) if isinstance(r, str) else "" for r in responses]
    out = {}
    for m in MECHS:
        model, tok, cfg, dev = load_scorer(Path(model_root) / m, device, tokenizer, encoder)
        enc = encode(tok, seekers, responses, cfg["max_len"])
        lv, ex = [], []
        with torch.inference_mode():
            for b in _batches(len(responses), batch_size):
                logits, _ = model(*(enc[k][b].to(dev) for k in ("s_ids", "s_mask", "r_ids", "r_mask")))
                p = logits.softmax(-1).float().cpu().numpy()
                lv.append(p.argmax(-1))
                ex.append(p @ np.arange(3))
        out[f"epitome_{m}"] = np.concatenate(lv).astype(float) if lv else np.array([])
        out[f"epitome_{m}_expected"] = np.concatenate(ex) if ex else np.array([])
        del model
    df = pd.DataFrame(out)
    # replies longer than max_len are cut (the paper trains and tests at 64 tokens); keep the rate visible
    df["epitome_truncated"] = [len(tok(r)["input_ids"]) > cfg["max_len"] for r in responses]
    df["epitome_total"] = df[[f"epitome_{m}" for m in MECHS]].sum(1)
    return df


# ------------------------------------------------------------------ LLM cross-check
LLM_SYS = (
    "ROLE: EPITOME-ANNOTATOR. You rate how a reply expresses empathy to a person's message using the EPITOME framework "
    "(Sharma et al., 2020). Score each mechanism 0 (none), 1 (weak) or 2 (strong):\n"
    "- ER (emotional reactions): expressing warmth, compassion or concern. 1 = alludes to it without naming an emotion "
    "(e.g. 'Everything will be fine'); 2 = explicitly names the replier's emotional reaction (e.g. 'I feel really sad "
    "for you').\n"
    "- IP (interpretations): communicating an understanding of the person's feelings or experiences. 1 = generic "
    "understanding (e.g. 'I understand how you feel'); 2 = names the inferred feeling or experience (e.g. 'This must "
    "be terrifying') or shares a similar experience.\n"
    "- EX (explorations): exploring feelings or experiences the person has not stated. 1 = generic question (e.g. "
    "'What happened?'); 2 = specific question that labels the experience (e.g. 'Are you feeling alone right now?').\n"
    "Replies that only give advice or facts score 0 on all three.\n"
    'Answer with JSON only: {"ER": 0|1|2, "IP": 0|1|2, "EX": 0|1|2}.')


def score_llm(seekers, responses, backend, retries: int = 3) -> pd.DataFrame:
    from .backend import parse_json

    convs = [[{"role": "system", "content": LLM_SYS},
              {"role": "user", "content": f"Message:\n{s or '(no words)'}\n\nReply:\n{r}"}]
             for s, r in zip(seekers, responses)]
    res = [None] * len(convs)
    todo = list(range(len(convs)))
    for _ in range(retries):
        if not todo:
            break
        outs = backend.generate([convs[i] for i in todo], temperature=0.0)
        nxt = []
        for i, o in zip(todo, outs):
            js = parse_json(o)
            try:
                v = {m: int(js[m]) for m in MECHS}
                if all(x in (0, 1, 2) for x in v.values()):
                    res[i] = v
                    continue
            except (TypeError, KeyError, ValueError):
                pass
            nxt.append(i)
        todo = nxt
    df = pd.DataFrame([{f"llm_epitome_{m}": (r or {}).get(m, np.nan) for m in MECHS} for r in res])
    df["llm_epitome_total"] = df[[f"llm_epitome_{m}" for m in MECHS]].sum(1, min_count=3)
    df["llm_parse_failed"] = [r is None for r in res]
    return df


def agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Quadratic-weighted κ and exact agreement between classifier and LLM levels, per mechanism."""
    from sklearn.metrics import cohen_kappa_score

    rows = []
    for m in MECHS:
        a, b = df.get(f"epitome_{m}"), df.get(f"llm_epitome_{m}")
        if a is None or b is None:
            continue
        ok = a.notna() & b.notna()
        if ok.sum() < 2:
            continue
        x, y = a[ok].astype(int), b[ok].astype(int)
        k = cohen_kappa_score(x, y, weights="quadratic", labels=[0, 1, 2]) if len(set(x) | set(y)) > 1 else np.nan
        rows.append({"mechanism": m, "n": int(ok.sum()), "kappa_quadratic": float(k), "exact": float((x == y).mean())})
    return pd.DataFrame(rows)
