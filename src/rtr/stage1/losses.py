"""Stage-1 losses (all masked by valid windows)."""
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


def stage1_loss(out: dict, batch: dict, mode: str, cfg_t: dict, target: str = "hid") -> tuple[torch.Tensor, dict]:
    valid = batch["valid"]
    parts = {}
    yv = torch.cat([batch["y_vis_va"], batch["y_vis_emo"]], -1)
    yh = torch.cat([batch["y_hid_va"], batch["y_hid_emo"]], -1)
    w_pos = 1 + (cfg_t["pos_weight"] - 1) * batch["I_val"]
    le = cfg_t["lambda_emo"]
    total = 0.0
    for s, e in out["streams"].items():
        if mode == "full":
            parts[f"{s}_vis"] = masked_mean((e["vis_va"] - batch["y_vis_va"]) ** 2, valid)
            parts[f"{s}_vis_emo"] = masked_mean((e["vis_emo"] - batch["y_vis_emo"]) ** 2, valid)
            y = batch["y_d_va"]
            parts[f"{s}_hid"] = masked_mean(nig_nll(y, e["d_va"], e["nu"], e["alpha"], e["beta"]), valid, w_pos)
            parts[f"{s}_hid_reg"] = masked_mean(nig_reg(y, e["d_va"], e["nu"], e["alpha"]), valid, w_pos)
            hid_emo = e["vis_emo"].detach() + e["d_emo"]
            parts[f"{s}_hid_emo"] = masked_mean((hid_emo - batch["y_hid_emo"]) ** 2, valid)
            parts[f"{s}_orth"] = orth_loss(e["z_vis"], e["z_hid"], valid)
            parts[f"{s}_recon"] = masked_mean((e["recon"] - e["v"].detach()) ** 2, valid)
            err = ((e["vis_va"] + e["d_va"] - batch["y_hid_va"]).abs().mean(-1)).detach()
            total = total + (parts[f"{s}_vis"] + le * parts[f"{s}_vis_emo"] + parts[f"{s}_hid"]
                             + cfg_t["lambda_evid_reg"] * parts[f"{s}_hid_reg"] + le * parts[f"{s}_hid_emo"]
                             + cfg_t["lambda_orth"] * parts[f"{s}_orth"] + cfg_t["lambda_recon"] * parts[f"{s}_recon"])
        elif mode == "direct":
            y = yv if target == "vis" else yh
            se = (e["out"] - y) ** 2
            parts[f"{s}_va"] = masked_mean(se[..., :2], valid, w_pos)
            parts[f"{s}_emo"] = masked_mean(se[..., 2:], valid)
            err = (e["out"][..., :2] - y[..., :2]).abs().mean(-1).detach()
            total = total + parts[f"{s}_va"] + le * parts[f"{s}_emo"]
        else:  # joint
            sv, sh = (e["vis"] - yv) ** 2, (e["hid"] - yh) ** 2
            parts[f"{s}_vis"] = masked_mean(sv[..., :2], valid)
            parts[f"{s}_hid"] = masked_mean(sh[..., :2], valid, w_pos)
            parts[f"{s}_emo"] = masked_mean(torch.cat([sv[..., 2:], sh[..., 2:]], -1), valid)
            err = (e["hid"][..., :2] - yh[..., :2]).abs().mean(-1).detach()
            total = total + parts[f"{s}_vis"] + parts[f"{s}_hid"] + le * parts[f"{s}_emo"]
        # reliability: predict whether this stream's error is small (self-supervised confidence)
        rel_t = (err < 0.5).float()
        parts[f"{s}_rel"] = masked_mean(F.binary_cross_entropy_with_logits(e["u_logit"], rel_t, reduction="none"), valid)
        total = total + 0.1 * parts[f"{s}_rel"]
    return total, {k: float(v.detach()) for k, v in parts.items()}


def selection_score(out: dict, batch: dict, mode: str, target: str = "hid") -> float:
    """Validation criterion for early stopping (lower is better): MSE on the VA quantities the mode predicts."""
    valid = batch["valid"]
    if mode == "direct":
        y = batch["y_vis_va"] if target == "vis" else batch["y_hid_va"]
        return float(masked_mean((out["out"][..., :2] - y) ** 2, valid))
    return float(masked_mean((out["vis_va"] - batch["y_vis_va"]) ** 2, valid)
                 + masked_mean((out["hid_va"] - batch["y_hid_va"]) ** 2, valid))
