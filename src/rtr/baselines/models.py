"""Comparison encoders trained under the identical protocol (same units, features, folds, labels, metrics).

All predict Visible VA and Hidden VA directly with two heads ("joint" style); Δ̂ = hidden - visible.
  early_fusion : per-unit MLP over concatenated modalities + quality (no temporal context)
  mult         : Multimodal Transformer (Tsai et al., ACL 2019) with CAUSAL cross-modal and self attention
  misa         : MISA (Hazarika et al., ACM MM 2020): modality-invariant / -specific subspaces with similarity
                 (CMD), difference (orthogonality) and reconstruction losses; causal GRU on the fused vector so the
                 temporal context matches ours (set temporal: false for the original utterance-level form)
Interface (used by stage1.train): forward(batch, drop) -> dict with vis_va, hid_va, d_va, vis_emo, hid_emo, u;
`streams` (for modality dropout / reliability names) and loss(out, batch, train_cfg).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..stage1.losses import masked_mean, va_loss


def _mods(dims: dict[str, dict[str, int]]) -> dict[str, int]:
    return {m: d for s in dims.values() for m, d in s.items()}


def _stream_of(dims) -> dict[str, str]:
    return {m: s for s, ms in dims.items() for m in ms}


def causal_mask(T: int, device) -> torch.Tensor:
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), 1)  # True = blocked (future)


class _Base(nn.Module):
    def __init__(self, dims, q_dim, mcfg, n_emo):
        super().__init__()
        self.mods, self.E = _mods(dims), n_emo
        self.stream_of = _stream_of(dims)
        self.streams = {s: None for s in dims}  # names only (dropout / reliability bookkeeping)
        P, p = mcfg["proj_dim"], mcfg["dropout"]
        self.P = P
        self.proj = nn.ModuleDict({m: nn.Sequential(nn.Dropout(p * 0.5), nn.Linear(d, P), nn.LayerNorm(P), nn.GELU())
                                   for m, d in self.mods.items()})
        self.drop = nn.Dropout(p)

    def project(self, batch, drop):
        xs, ms = {}, {}
        for m in self.mods:
            mk = batch[f"m_{m}"].float()
            if drop is not None and self.stream_of[m] in drop:
                mk = mk * (1 - drop[self.stream_of[m]].float())[:, None]
            xs[m], ms[m] = self.proj[m](batch[f"x_{m}"]) * mk[..., None], mk
        return xs, ms

    def heads_out(self, h, ms):
        o_v, o_h = self.vis(h), self.hid(h)
        present = torch.stack([ms[m] for m in self.mods], -1)
        u = torch.stack([present[..., [i for i, m in enumerate(self.mods) if self.stream_of[m] == s]].amax(-1)
                         for s in self.streams], -1)
        return {"vis_va": o_v[..., :2], "vis_emo": o_v[..., 2:], "hid_va": o_h[..., :2], "hid_emo": o_h[..., 2:],
                "d_va": o_h[..., :2] - o_v[..., :2], "u": u + 1e-4, "streams": {}}

    def init_bias(self, vis_mean, hid_mean):
        with torch.no_grad():
            self.vis.bias.copy_(vis_mean)
            self.hid.bias.copy_(hid_mean)

    def base_loss(self, out, batch, t):
        I = batch["I"][..., 0] * batch["mk_I"][..., 0].float()
        w_pos = 1 + (t["pos_weight"] - 1) * I
        kind = t.get("va_loss", "mse")
        parts = {"vis": va_loss(out["vis_va"], batch["y_vis"], batch["mk_vis"], kind),
                 "hid": va_loss(out["hid_va"], batch["y_hid"], batch["mk_hid"], kind, w_pos),
                 "emo": masked_mean((out["vis_emo"] - batch["y_vis_emo"]) ** 2, batch["mk_vis_emo"])
                 + masked_mean((out["hid_emo"] - batch["y_hid_emo"]) ** 2, batch["mk_hid_emo"])}
        total = parts["vis"] + parts["hid"] + t["lambda_emo"] * parts["emo"]
        return total, parts

    def loss(self, out, batch, t):
        total, parts = self.base_loss(out, batch, t)
        return total, {k: float(v.detach()) for k, v in parts.items()}


class EarlyFusion(_Base):
    def __init__(self, dims, q_dim, mcfg, n_emo):
        super().__init__(dims, q_dim, mcfg, n_emo)
        H, D = mcfg["hidden_dim"], 2 + n_emo
        self.mlp = nn.Sequential(nn.Linear(self.P * len(self.mods) + len(self.mods) + q_dim, H), nn.GELU(),
                                 nn.Dropout(mcfg["dropout"]), nn.Linear(H, H), nn.GELU())
        self.vis, self.hid = nn.Linear(H, D), nn.Linear(H, D)

    def forward(self, batch, drop=None):
        xs, ms = self.project(batch, drop)
        h = self.mlp(torch.cat([xs[m] for m in self.mods] + [torch.stack([ms[m] for m in self.mods], -1), batch["quality"]], -1))
        return self.heads_out(self.drop(h), ms)


class CausalMulT(_Base):
    def __init__(self, dims, q_dim, mcfg, n_emo, heads: int = 4, layers: int = 1):
        super().__init__(dims, q_dim, mcfg, n_emo)
        P, D, p = self.P, 2 + n_emo, mcfg["dropout"]
        self.pos = nn.Parameter(torch.zeros(1, 4096, P))
        names = list(self.mods)
        self.cross = nn.ModuleDict({f"{a}__{b}": nn.MultiheadAttention(P, heads, dropout=p * 0.5, batch_first=True)
                                    for a in names for b in names if a != b})
        self.self_tf = nn.ModuleDict({m: nn.TransformerEncoder(
            nn.TransformerEncoderLayer(P, heads, 2 * P, p * 0.5, batch_first=True, norm_first=True), layers) for m in names})
        H = mcfg["hidden_dim"]
        self.out = nn.Sequential(nn.Linear(P * len(names) + q_dim, H), nn.GELU(), nn.Dropout(p))
        self.vis, self.hid = nn.Linear(H, D), nn.Linear(H, D)

    def forward(self, batch, drop=None):
        xs, ms = self.project(batch, drop)
        B, T, _ = next(iter(xs.values())).shape
        cm = causal_mask(T, batch["valid"].device)
        pad = ~batch["valid"]
        pos = self.pos[:, :T]
        reps = []
        for a in self.mods:
            q = xs[a] + pos
            acc = q
            for b in self.mods:
                if a == b:
                    continue
                kv = xs[b] + pos
                o, _ = self.cross[f"{a}__{b}"](q, kv, kv, attn_mask=cm, key_padding_mask=pad, need_weights=False)
                acc = acc + torch.nan_to_num(o)
            reps.append(self.self_tf[a](acc, mask=cm, src_key_padding_mask=pad, is_causal=True))
        h = self.out(torch.cat(reps + [batch["quality"]], -1))
        return self.heads_out(h, ms)


def cmd(x, y, K: int = 3):
    """Central moment discrepancy between two sets of vectors (rows)."""
    mx, my = x.mean(0), y.mean(0)
    loss = (mx - my).norm()
    cx, cy = x - mx, y - my
    for k in range(2, K + 1):
        loss = loss + ((cx ** k).mean(0) - (cy ** k).mean(0)).norm()
    return loss


def diff_loss(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    a = nn.functional.normalize(a, dim=1)
    b = nn.functional.normalize(b, dim=1)
    return (a.T @ b).pow(2).mean()


class MISA(_Base):
    def __init__(self, dims, q_dim, mcfg, n_emo, temporal: bool = True):
        super().__init__(dims, q_dim, mcfg, n_emo)
        P, H, D, p = self.P, mcfg["hidden_dim"], 2 + n_emo, mcfg["dropout"]
        self.shared = nn.Sequential(nn.Linear(P, P), nn.Sigmoid())
        self.private = nn.ModuleDict({m: nn.Sequential(nn.Linear(P, P), nn.Sigmoid()) for m in self.mods})
        self.recon = nn.ModuleDict({m: nn.Linear(P, P) for m in self.mods})
        nm = len(self.mods)
        self.fuse_tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(P, 2, 2 * P, p * 0.5, batch_first=True), 1)
        self.temporal = temporal
        self.gru = nn.GRU(2 * nm * P + q_dim, H, batch_first=True)
        self.lin = nn.Linear(2 * nm * P + q_dim, H)
        self.vis, self.hid = nn.Linear(H, D), nn.Linear(H, D)
        self.w = {"sim": mcfg.get("misa_sim", 1.0), "diff": mcfg.get("misa_diff", 0.3), "recon": mcfg.get("misa_recon", 1.0)}

    def forward(self, batch, drop=None):
        xs, ms = self.project(batch, drop)
        B, T, P = next(iter(xs.values())).shape
        sh = {m: self.shared(xs[m]) for m in self.mods}
        pr = {m: self.private[m](xs[m]) for m in self.mods}
        tokens = torch.stack([sh[m] for m in self.mods] + [pr[m] for m in self.mods], 2)  # (B, T, 2M, P)
        fused = self.fuse_tf(tokens.reshape(B * T, -1, P)).reshape(B, T, -1)
        z = torch.cat([fused, batch["quality"]], -1)
        if self.temporal:  # causal: GRU state at t only sees units <= t
            h, _ = self.gru(z)
        else:
            h = torch.relu(self.lin(z))
        out = self.heads_out(self.drop(h), ms)
        out["_misa"] = (xs, ms, sh, pr)
        return out

    def loss(self, out, batch, t):
        total, parts = self.base_loss(out, batch, t)
        xs, ms, sh, pr = out["_misa"]
        valid = batch["valid"]
        names = list(self.mods)
        sim, dif, rec = 0.0, 0.0, 0.0
        sel = {m: (ms[m] > 0) & valid for m in names}
        for i, a in enumerate(names):
            A = sh[a][sel[a]]
            if len(A) > 4:
                dif = dif + diff_loss(A, pr[a][sel[a]])
                rec = rec + ((self.recon[a](sh[a] + pr[a]) - xs[a].detach()) ** 2)[sel[a]].mean()
            for b in names[i + 1:]:
                both = sel[a] & sel[b]
                if both.sum() > 4:
                    sim = sim + cmd(sh[a][both], sh[b][both])
                    dif = dif + diff_loss(pr[a][both], pr[b][both])
        total = total + self.w["sim"] * sim + self.w["diff"] * dif + self.w["recon"] * rec
        parts.update(sim=torch.as_tensor(sim), diff=torch.as_tensor(dif), recon=torch.as_tensor(rec))
        return total, {k: float(torch.as_tensor(v).detach()) for k, v in parts.items()}


def build_baseline(name: str, dims, q_dim: int, mcfg: dict, method: dict, n_emo: int) -> nn.Module:
    if name == "early_fusion":
        return EarlyFusion(dims, q_dim, mcfg, n_emo)
    if name == "mult":
        return CausalMulT(dims, q_dim, mcfg, n_emo)
    if name == "misa":
        return MISA(dims, q_dim, mcfg, n_emo, temporal=mcfg.get("temporal", True))
    raise ValueError(f"unknown baseline encoder {name}")
