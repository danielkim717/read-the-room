"""Stage-1 losses with element-wise label masks (labels may be missing per unit and per dimension)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def masked_mean(x: torch.Tensor, mask: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
    while mask.dim() < x.dim():
        mask = mask.unsqueeze(-1)
    m = mask.float().expand_as(x)
    if w is not None:
        while w.dim() < x.dim():
            w = w.unsqueeze(-1)
        m = m * w.expand_as(x)
    return (x * m).sum() / m.sum().clamp_min(1.0)


def ccc_loss(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """1 - CCC per output dimension over observed entries, averaged over dimensions with >= 2 observations."""
    losses = []
    for k in range(pred.shape[-1]):
        m = mask[..., k]
        if m.sum() < 2:
            continue
        p, t = pred[..., k][m], y[..., k][m]
        pm, tm = p.mean(), t.mean()
        cov = ((p - pm) * (t - tm)).mean()
        losses.append(1 - 2 * cov / (p.var(unbiased=False) + t.var(unbiased=False) + (pm - tm) ** 2 + 1e-8))
    return torch.stack(losses).mean() if losses else pred.new_zeros(())


def va_loss(pred, y, mask, kind: str = "mse", w=None):
    mse = masked_mean((pred - y) ** 2, mask, w)
    if kind == "mse":
        return mse
    c = ccc_loss(pred, y, mask)
    return c if kind == "ccc" else mse + c


def nig_nll(y, g, nu, a, b):
    om = 2 * b * (1 + nu)
    return (0.5 * torch.log(math.pi / nu) - a * torch.log(om) + (a + 0.5) * torch.log(nu * (y - g) ** 2 + om)
            + torch.lgamma(a) - torch.lgamma(a + 0.5))


def nig_reg(y, g, nu, a):
    return (y - g).abs() * (2 * nu + a)


def orth_loss(zv, zh, mask):
    m = mask.reshape(-1)
    zv, zh = zv.reshape(-1, zv.shape[-1])[m], zh.reshape(-1, zh.shape[-1])[m]
    if len(zv) < 4:
        return zv.new_zeros(())
    zv = (zv - zv.mean(0)) / (zv.std(0) + 1e-5)
    zh = (zh - zh.mean(0)) / (zh.std(0) + 1e-5)
    c = zv.T @ zh / len(zv)
    return (c ** 2).mean()


def _pos_weight(batch, t):
    I = batch["I"][..., 0] * batch["mk_I"][..., 0].float()
    return 1 + (t["pos_weight"] - 1) * I


def stage1_loss(out: dict, batch: dict, mode: str, t: dict, target: str = "hid") -> tuple[torch.Tensor, dict]:
    valid = batch["valid"]
    parts, total = {}, 0.0
    w_pos = _pos_weight(batch, t)
    le, kind = t["lambda_emo"], t.get("va_loss", "mse")
    thr = t.get("rel_err_thr", 0.25)
    for s, e in out["streams"].items():
        if mode == "full":
            parts[f"{s}_vis"] = va_loss(e["vis_va"], batch["y_vis"], batch["mk_vis"], kind)
            parts[f"{s}_vis_emo"] = masked_mean((e["vis_emo"] - batch["y_vis_emo"]) ** 2, batch["mk_vis_emo"])
            y, mk = batch["y_d"], batch["mk_d"]
            if "nu" in e:
                parts[f"{s}_hid"] = masked_mean(nig_nll(y, e["d_va"], e["nu"], e["alpha"], e["beta"]), mk, w_pos)
                parts[f"{s}_hid_reg"] = masked_mean(nig_reg(y, e["d_va"], e["nu"], e["alpha"]), mk, w_pos)
            elif "logvar" in e:
                nll = 0.5 * (e["logvar"] + (y - e["d_va"]) ** 2 / e["logvar"].exp())
                parts[f"{s}_hid"] = masked_mean(nll, mk, w_pos)
                parts[f"{s}_hid_reg"] = e["d_va"].new_zeros(())
            else:
                parts[f"{s}_hid"] = masked_mean((y - e["d_va"]) ** 2, mk, w_pos)
                parts[f"{s}_hid_reg"] = e["d_va"].new_zeros(())
            if kind != "mse":  # CCC on the reconstructed hidden VA
                parts[f"{s}_hid"] = parts[f"{s}_hid"] + ccc_loss(e["vis_va"].detach() + e["d_va"], batch["y_hid"], batch["mk_hid"])
            hid_emo = e["vis_emo"].detach() + e["d_emo"]
            parts[f"{s}_hid_emo"] = masked_mean((hid_emo - batch["y_hid_emo"]) ** 2, batch["mk_hid_emo"])
            parts[f"{s}_orth"] = orth_loss(e["z_vis"], e["z_hid"], valid)
            parts[f"{s}_recon"] = masked_mean((e["recon"] - e["v"].detach()) ** 2, valid)
            total = total + (parts[f"{s}_vis"] + le * parts[f"{s}_vis_emo"] + parts[f"{s}_hid"]
                             + t["lambda_evid_reg"] * parts[f"{s}_hid_reg"] + le * parts[f"{s}_hid_emo"]
                             + t["lambda_orth"] * parts[f"{s}_orth"] + t["lambda_recon"] * parts[f"{s}_recon"])
            hid_pred = e["vis_va"] + e["d_va"]
        elif mode == "direct":
            y, mk = (batch["y_vis"], batch["mk_vis"]) if target == "vis" else (batch["y_hid"], batch["mk_hid"])
            ye, mke = (batch["y_vis_emo"], batch["mk_vis_emo"]) if target == "vis" else (batch["y_hid_emo"], batch["mk_hid_emo"])
            parts[f"{s}_va"] = va_loss(e["out"][..., :2], y, mk, kind, w_pos)
            parts[f"{s}_emo"] = masked_mean((e["out"][..., 2:] - ye) ** 2, mke)
            total = total + parts[f"{s}_va"] + le * parts[f"{s}_emo"]
            hid_pred = e["out"][..., :2]
        else:  # joint
            parts[f"{s}_vis"] = va_loss(e["vis"][..., :2], batch["y_vis"], batch["mk_vis"], kind)
            parts[f"{s}_hid"] = va_loss(e["hid"][..., :2], batch["y_hid"], batch["mk_hid"], kind, w_pos)
            parts[f"{s}_emo"] = (masked_mean((e["vis"][..., 2:] - batch["y_vis_emo"]) ** 2, batch["mk_vis_emo"])
                                 + masked_mean((e["hid"][..., 2:] - batch["y_hid_emo"]) ** 2, batch["mk_hid_emo"]))
            total = total + parts[f"{s}_vis"] + parts[f"{s}_hid"] + le * parts[f"{s}_emo"]
            hid_pred = e["hid"][..., :2]
        # reliability: does this stream predict well here? (hidden error where labeled, else visible error)
        if mode == "direct" and target == "vis":
            y_ref, m_ref = batch["y_vis"], batch["mk_vis"]
        else:
            has_h = batch["mk_hid"].any(-1, keepdim=True)
            y_ref = torch.where(has_h, batch["y_hid"], batch["y_vis"])
            m_ref = torch.where(has_h, batch["mk_hid"], batch["mk_vis"])
            if mode == "full":
                hid_pred = torch.where(has_h, hid_pred, e["vis_va"])
            elif mode == "joint":
                hid_pred = torch.where(has_h, hid_pred, e["vis"][..., :2])
        err = (((hid_pred - y_ref).abs() * m_ref).sum(-1) / m_ref.sum(-1).clamp_min(1)).detach()
        rel_mask = valid & m_ref.any(-1)
        parts[f"{s}_rel"] = masked_mean(F.binary_cross_entropy_with_logits(e["u_logit"], (err < thr).float(), reduction="none"), rel_mask)
        total = total + 0.1 * parts[f"{s}_rel"]
    return total, {k: float(v.detach()) for k, v in parts.items()}


def selection_score(out: dict, batch: dict, mode: str, target: str = "hid") -> float:
    """Validation criterion for early stopping (lower is better): MSE on the VA quantities the mode predicts."""
    if mode == "direct":
        y, mk = (batch["y_vis"], batch["mk_vis"]) if target == "vis" else (batch["y_hid"], batch["mk_hid"])
        return float(masked_mean((out["out"][..., :2] - y) ** 2, mk))
    s = masked_mean((out["vis_va"] - batch["y_vis"]) ** 2, batch["mk_vis"])
    if batch["mk_hid"].any():
        s = s + masked_mean((out["hid_va"] - batch["y_hid"]) ** 2, batch["mk_hid"])
    return float(s)
