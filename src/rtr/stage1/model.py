"""Stage-1 model: component disentanglement into Visible / Hidden per stream + reliability-weighted fusion.

Per stream s (s1 = Text+Audio(+context), s2 = Face+rPPG):
  modality projections -> v_t ; Mid-term GRU over v_{t-K..t-1} ; cumulative EMA state e_t (from v_{<t})
  h_t = MLP([v_t, mid_t, e_t, quality_t])
  z_vis, z_hid = split(h_t)                       L_orth: z_vis ⟂ z_hid ; L_recon: [z_vis, z_hid] -> v_t
  Cross-modal residual link (optional): z_hid^s += W_s · mean_{s'≠s} h^{s'}   (hidden evidence shared across streams)
  Visible head: z_vis -> visible VA (2) [+ visible emotion intensities (E)]
  Hidden  head: z_hid -> Δ VA = hidden - visible, Normal-Inverse-Gamma (γ, ν, α, β) [+ Δ emotions (E)]
  reliability u_s = σ(MLP(quality, presence))
Fusion over available streams: w_s ∝ u_s / σ²_s (per VA dim). Hidden VA = Visible VA + Δ̂ (shared affective space).

Modes (baselines share the encoder):
  full   : ours
  direct : one head regressing one label set (target = 'vis' or 'hid')  -> 'indep' = direct_vis + direct_hid
  joint  : one encoder, two direct heads (vis, hid) trained jointly; Δ̂ = hid - vis (Zhang et al., ICMI 2016)
Ablation switches (cfg): temporal, cross_modal_residual, uncertainty in {evidential, gaussian, none}.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalityProj(nn.Module):
    def __init__(self, d_in: int, d_out: int, p: float):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(p * 0.5), nn.Linear(d_in, d_out), nn.LayerNorm(d_out), nn.GELU(), nn.Dropout(p))

    def forward(self, x):
        return self.net(x)


def unfold_past(v: torch.Tensor, k: int) -> torch.Tensor:
    """(B, T, D) -> (B, T, k, D) holding v_{t-k..t-1}; zeros before session start."""
    B, T, D = v.shape
    vp = torch.cat([v.new_zeros(B, k, D), v], dim=1)
    idx = torch.arange(T, device=v.device)[:, None] + torch.arange(k, device=v.device)[None, :]  # (T, k)
    return vp[:, idx]  # (B, T, k, D)


def ema_past(v: torch.Tensor, alpha: float) -> torch.Tensor:
    """e_t = α e_{t-1} + (1-α) v_{t-1}, e_0 = 0 (strictly causal)."""
    B, T, D = v.shape
    out, e = [], v.new_zeros(B, D)
    for t in range(T):
        out.append(e)
        e = alpha * e + (1 - alpha) * v[:, t]
    return torch.stack(out, dim=1)


class StreamEncoder(nn.Module):
    def __init__(self, dims: dict[str, int], q_dim: int, cfg: dict):
        super().__init__()
        P, H, Z, p = cfg["proj_dim"], cfg["hidden_dim"], cfg["z_dim"], cfg["dropout"]
        self.mods = list(dims)
        self.K, self.alpha = cfg["mid_windows"], cfg["ema_alpha"]
        self.temporal = cfg.get("temporal", True)
        self.proj = nn.ModuleDict({m: ModalityProj(d, P, p) for m, d in dims.items()})
        self.fuse = nn.Sequential(nn.Linear(P * len(dims) + len(dims), H), nn.GELU())
        G = H // 2
        self.mid = nn.GRU(H + 1, G, batch_first=True)
        self.ema_proj = nn.Linear(H, G)
        self.trunk = nn.Sequential(nn.Linear(H + 2 * G + q_dim, H), nn.LayerNorm(H), nn.GELU(), nn.Dropout(p))
        self.to_vis = nn.Linear(H, Z)
        self.to_hid = nn.Linear(H, Z)
        self.recon = nn.Linear(2 * Z, H)
        self.rel = nn.Sequential(nn.Linear(q_dim + len(dims), 32), nn.GELU(), nn.Linear(32, 1))
        self.G = G

    def forward(self, batch: dict, drop: torch.Tensor | None = None) -> dict:
        masks, vs = [], []
        for m in self.mods:
            mk = batch[f"m_{m}"].float()
            if drop is not None:
                mk = mk * (1 - drop.float())[:, None]
            vs.append(self.proj[m](batch[f"x_{m}"]) * mk[..., None])
            masks.append(mk)
        M = torch.stack(masks, -1)  # (B, T, nm)
        v = self.fuse(torch.cat(vs + [M], -1))
        B, T, H = v.shape
        if self.temporal:
            valid = batch["valid"].float()
            past = unfold_past(torch.cat([v, valid[..., None]], -1), self.K)  # last channel = window exists
            _, hn = self.mid(past.reshape(B * T, self.K, H + 1))
            mid = hn[-1].reshape(B, T, -1)
            ema = self.ema_proj(ema_past(v, self.alpha))
        else:
            mid = ema = v.new_zeros(B, T, self.G)
        h = self.trunk(torch.cat([v, mid, ema, batch["quality"]], -1))
        z_vis, z_hid = self.to_vis(h), self.to_hid(h)
        return {
            "v": v, "h": h, "z_vis": z_vis, "z_hid": z_hid,
            "u_logit": self.rel(torch.cat([batch["quality"], M], -1))[..., 0],
            "present": (M.sum(-1) > 0),
        }


class NIGHead(nn.Module):
    def __init__(self, z: int, k: int):
        super().__init__()
        self.lin = nn.Linear(z, 4 * k)
        self.k = k

    def forward(self, z):
        g, n, a, b = self.lin(z).chunk(4, -1)
        return g, F.softplus(n) + 1e-3, F.softplus(a) + 1.0 + 1e-3, F.softplus(b) + 1e-3


def nig_var(nu, alpha, beta):
    """Predictive (Student-t) variance of NIG."""
    return beta * (1 + nu) / (nu * (alpha - 1))


class Stage1Model(nn.Module):
    def __init__(self, stream_dims: dict[str, dict[str, int]], q_dim: int, cfg: dict, mode: str = "full",
                 target: str = "hid", n_emo: int = 0):
        super().__init__()
        self.mode, self.target, self.E = mode, target, n_emo
        self.unc = cfg.get("uncertainty", "evidential")
        self.xres = cfg.get("cross_modal_residual", False) and len(stream_dims) > 1
        Z, H, D = cfg["z_dim"], cfg["hidden_dim"], 2 + n_emo
        self.streams = nn.ModuleDict({s: StreamEncoder(d, q_dim, cfg) for s, d in stream_dims.items()})
        self.heads = nn.ModuleDict()
        for s in stream_dims:
            if mode == "full":
                hid = NIGHead(Z, 2) if self.unc == "evidential" else nn.Linear(Z, 4 if self.unc == "gaussian" else 2)
                self.heads[s] = nn.ModuleDict({"vis": nn.Linear(Z, D), "hid": hid, "hid_emo": nn.Linear(Z, max(n_emo, 1))})
                if self.xres:
                    self.heads[s]["xres"] = nn.Linear(H, Z)
            elif mode == "direct":
                self.heads[s] = nn.ModuleDict({"out": nn.Linear(2 * Z, D)})
            elif mode == "joint":
                self.heads[s] = nn.ModuleDict({"vis": nn.Linear(2 * Z, D), "hid": nn.Linear(2 * Z, D)})
            else:
                raise ValueError(mode)

    def init_bias(self, vis_mean: torch.Tensor, hid_mean: torch.Tensor):
        """vis_mean / hid_mean: tensors of D = 2 + E (training-fold label means, 0 where unknown)."""
        with torch.no_grad():
            for hd in self.heads.values():
                if self.mode == "full":
                    hd["vis"].bias.copy_(vis_mean)
                    bias = hd["hid"].lin.bias if self.unc == "evidential" else hd["hid"].bias
                    bias[:2].copy_(hid_mean[:2] - vis_mean[:2])
                    if self.E:
                        hd["hid_emo"].bias.copy_(hid_mean[2:] - vis_mean[2:])
                elif self.mode == "direct":
                    hd["out"].bias.copy_(vis_mean if self.target == "vis" else hid_mean)
                else:
                    hd["vis"].bias.copy_(vis_mean)
                    hd["hid"].bias.copy_(hid_mean)

    def _hidden(self, hd, z):
        if self.unc == "evidential":
            g, n, a, b = hd["hid"](z)
            return {"d_va": g, "nu": n, "alpha": a, "beta": b, "var_d": nig_var(n, a, b)}
        o = hd["hid"](z)
        if self.unc == "gaussian":
            g, logv = o[..., :2], o[..., 2:].clamp(-6, 4)
            return {"d_va": g, "logvar": logv, "var_d": logv.exp()}
        return {"d_va": o, "var_d": torch.ones_like(o)}

    def forward(self, batch: dict, stream_drop: dict[str, torch.Tensor] | None = None) -> dict:
        enc = {s: e(batch, None if stream_drop is None else stream_drop.get(s)) for s, e in self.streams.items()}
        if self.mode == "full" and self.xres:
            for s, e in enc.items():
                others = [o["h"] * o["present"][..., None].float() for k, o in enc.items() if k != s]
                e["z_hid"] = e["z_hid"] + self.heads[s]["xres"](torch.stack(others, 0).mean(0))
        per = {}
        for s, e in enc.items():
            e["recon"] = self.streams[s].recon(torch.cat([e["z_vis"], e["z_hid"]], -1))
            hd = self.heads[s]
            if self.mode == "full":
                o = hd["vis"](e["z_vis"])
                e.update(vis_va=o[..., :2], vis_emo=o[..., 2:], d_emo=hd["hid_emo"](e["z_hid"])[..., : self.E])
                e.update(self._hidden(hd, e["z_hid"]))
            elif self.mode == "direct":
                e["out"] = hd["out"](torch.cat([e["z_vis"], e["z_hid"]], -1))
            else:
                zz = torch.cat([e["z_vis"], e["z_hid"]], -1)
                e["vis"], e["hid"] = hd["vis"](zz), hd["hid"](zz)
            per[s] = e
        return {"streams": per, **self.fuse(per)}

    def fuse(self, per: dict) -> dict:
        names = list(per)
        u = torch.stack([torch.sigmoid(per[s]["u_logit"]) * per[s]["present"].float() + 1e-4 for s in names], 0)
        stack = lambda k: torch.stack([per[s][k] for s in names], 0)  # noqa: E731
        if self.mode == "full":
            var = stack("var_d")                                     # (S, B, T, 2)
            w = u[..., None] / var
            w = w / w.sum(0, keepdim=True)
            d_va, vis_va = (w * stack("d_va")).sum(0), (w * stack("vis_va")).sum(0)
            wm = w.mean(-1, keepdim=True)
            vis_emo, d_emo = (wm * stack("vis_emo")).sum(0), (wm * stack("d_emo")).sum(0)
            var_d = (w ** 2 * var).sum(0)  # variance of the weighted mean (independent streams)
            return {"vis_va": vis_va, "vis_emo": vis_emo, "d_va": d_va, "d_emo": d_emo, "sigma_d": var_d.sqrt(),
                    "hid_va": vis_va + d_va, "hid_emo": vis_emo + d_emo, "u": u.permute(1, 2, 0)}
        w = (u / u.sum(0, keepdim=True))[..., None]
        if self.mode == "direct":
            return {"out": (w * stack("out")).sum(0), "u": u.permute(1, 2, 0)}
        vis, hid = (w * stack("vis")).sum(0), (w * stack("hid")).sum(0)
        return {"vis_va": vis[..., :2], "vis_emo": vis[..., 2:], "hid_va": hid[..., :2], "hid_emo": hid[..., 2:],
                "d_va": hid[..., :2] - vis[..., :2], "u": u.permute(1, 2, 0)}
