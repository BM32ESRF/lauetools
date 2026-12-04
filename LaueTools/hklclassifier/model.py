# -*- coding: utf-8 -*-
"""
SO(2)-equivariant polar CNN classifying the hkl class of a Laue spot from its gnomonic neighbourhood (pytorch)

Input: polar image (n_rho x n_phi) of the neighbourhood (see neighbourhood.py), channels:
    0 occupancy (bilinear splatting of the neighbours), 1 detector visibility mask, 2 rho coordinate
A rotation of the crystal around the spot direction q0 is a circular shift along phi. All convolutions are circular
along phi and the network only pools along rho, so that its phi-feature map is exactly equivariant (to shifts by an
integer number of bins). Then:

- hkl head: max + mean over phi (invariant) -> MLP -> n_classes + 1 logits (last = 'other')
- psi head: 1x1 conv on the phi-feature map -> n_phi logits (equivariant: in-plane angle of the reference vector)
- membership head: features sampled at the position of each neighbour + invariant features -> same grain logit
- conditioning (2theta, chi of the spot, Emin, Emax) by FiLM
"""
import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------- rasterization
def rasterize_torch(rho: torch.Tensor, phi: torch.Tensor, valid: torch.Tensor, n_rho: int, n_phi: int,
                    rho_max: float) -> torch.Tensor:
    """(B, n_rho, n_phi) occupancy image, bilinear splatting (circular along phi). rho, phi in deg (B, K)"""
    B, K = rho.shape
    fr = rho / rho_max * n_rho - 0.5
    fp = phi / 360. * n_phi - 0.5
    r0, p0 = torch.floor(fr), torch.floor(fp)
    dr, dp = fr - r0, fp - p0
    r0, p0 = r0.long(), p0.long()
    w = valid.to(rho.dtype)
    img = torch.zeros(B, n_rho * n_phi, device=rho.device, dtype=rho.dtype)
    for ir, wr in ((r0, 1 - dr), (r0 + 1, dr)):
        okr = ((ir >= 0) & (ir < n_rho)).to(rho.dtype)
        for ip, wp in ((p0, 1 - dp), (p0 + 1, dp)):
            flat = ir.clamp(0, n_rho - 1) * n_phi + torch.remainder(ip, n_phi)
            img.scatter_add_(1, flat, w * wr * wp * okr)
    return img.view(B, n_rho, n_phi)


def build_input(rho, phi, valid, mask, cfg) -> torch.Tensor:
    """(B, 3, n_rho, n_phi) network input from sparse neighbourhoods and visibility masks (B, n_rho, n_phi)"""
    occ = rasterize_torch(rho, phi, valid, cfg['n_rho'], cfg['n_phi'], cfg['rho_max'])
    B = occ.shape[0]
    rcoord = torch.linspace(0, 1, cfg['n_rho'], device=occ.device, dtype=occ.dtype).view(1, -1, 1)
    return torch.stack((occ, mask.to(occ.dtype), rcoord.expand(B, -1, cfg['n_phi'])), 1)


def normalize_cond(cond: torch.Tensor) -> torch.Tensor:
    """(B, 4) 2theta, chi, Emin, Emax -> centred values ~[-1, 1]"""
    scale = torch.tensor([45., 45., 4., 10.], device=cond.device, dtype=cond.dtype)
    offset = torch.tensor([90., 0., 6., 22.], device=cond.device, dtype=cond.dtype)
    return (cond - offset) / scale


# ---------------------------------------------------------------------------------------------- network
class CircConv(nn.Module):
    """conv circular along phi (last axis), zero padded along rho, dilation along phi"""

    def __init__(self, cin, cout, k=(3, 5), dphi=1):
        super().__init__()
        self.pr, self.pp = k[0] // 2, (k[1] // 2) * dphi
        self.conv = nn.Conv2d(cin, cout, k, dilation=(1, dphi), bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        x = F.pad(x, (self.pp, self.pp, 0, 0), mode='circular')
        x = F.pad(x, (0, 0, self.pr, self.pr))
        return F.gelu(self.bn(self.conv(x)))


class Block(nn.Module):
    def __init__(self, cin, cout, dphi):
        super().__init__()
        self.c1, self.c2 = CircConv(cin, cout, dphi=dphi), CircConv(cout, cout, dphi=dphi)
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x):
        return self.c2(self.c1(x)) + self.skip(x)


class PolarHKLNet(nn.Module):
    """
    :param n_out: number of hkl classes + 1 ('other')
    :param cfg: neighbourhood config dict (n_rho, n_phi, rho_max, k_max)
    :param widths: channels of the 4 blocks (rho is halved after each of the first 3 blocks)
    """

    def __init__(self, n_out: int, cfg: dict, widths=(32, 64, 128, 192), n_cond: int = 4, hidden: int = 512):
        super().__init__()
        self.cfg = dict(cfg)
        self.hparams = {'n_out': n_out, 'widths': list(widths), 'n_cond': n_cond, 'hidden': hidden}
        blocks, c = [], 3
        for i, w in enumerate(widths):
            blocks.append(Block(c, w, dphi=2 ** i))
            c = w
        self.blocks = nn.ModuleList(blocks)
        n_r = cfg['n_rho'] // 2 ** (len(widths) - 1)
        self.collapse = nn.Sequential(nn.Conv1d(c * n_r, c, 1, bias=False), nn.BatchNorm1d(c), nn.GELU())
        self.film = nn.Sequential(nn.Linear(n_cond, 64), nn.GELU(), nn.Linear(64, 2 * c))
        self.cls_head = nn.Sequential(nn.Linear(2 * c, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, n_out))
        self.psi_head = nn.Sequential(nn.Conv1d(c, c, 1), nn.GELU(), nn.Conv1d(c, 1, 1))
        self.memb_head = nn.Sequential(nn.Linear(c + 2 * c + 1, 128), nn.GELU(), nn.Linear(128, 1))
        self.c = c

    def forward(self, x: torch.Tensor, cond: torch.Tensor, nb_rho: Optional[torch.Tensor] = None,
                nb_phi: Optional[torch.Tensor] = None):
        """
        :param x: (B, 3, n_rho, n_phi) input (build_input()), cond: (B, 4) raw 2theta, chi, Emin, Emax
        :param nb_rho, nb_phi: (B, K) neighbours positions (deg) for the membership head (optional)
        :return: cls logits (B, n_out), psi logits (B, n_phi), membership logits (B, K) or None
        """
        h = x
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if i < len(self.blocks) - 1:
                h = F.avg_pool2d(h, (2, 1))
        fmap = h                                                     # (B, C, n_r, n_phi)
        B, C, n_r, n_phi = fmap.shape
        f = self.collapse(fmap.reshape(B, C * n_r, n_phi))           # (B, C, n_phi)
        g, b = self.film(normalize_cond(cond)).chunk(2, -1)
        f = f * (1 + g[..., None]) + b[..., None]
        inv = torch.cat((f.amax(-1), f.mean(-1)), -1)                # (B, 2C) invariant to rotations
        cls = self.cls_head(inv)
        psi = self.psi_head(f).squeeze(1)
        memb = None
        if nb_rho is not None:
            memb = self.membership(fmap, inv, nb_rho, nb_phi)
        return cls, psi, memb

    def membership(self, fmap, inv, nb_rho, nb_phi):
        B, C, n_r, n_phi = fmap.shape
        fm = F.pad(fmap, (1, 1, 0, 0), mode='circular')              # wrap phi for interpolation
        # normalized coordinates of grid_sample (align_corners=False) on the padded map
        xs = ((nb_phi / 360. * n_phi + 1) / (n_phi + 2)) * 2 - 1
        ys = (nb_rho / self.cfg['rho_max']) * 2 - 1
        grid = torch.stack((xs, ys), -1).unsqueeze(1).to(fm.dtype)   # (B, 1, K, 2)
        feat = F.grid_sample(fm, grid, align_corners=False, padding_mode='border').squeeze(2)  # (B, C, K)
        K = nb_rho.shape[1]
        z = torch.cat((feat.transpose(1, 2), inv[:, None, :].expand(B, K, -1),
                       (nb_rho / self.cfg['rho_max'])[..., None].to(feat.dtype)), -1)
        return self.memb_head(z).squeeze(-1)


# ---------------------------------------------------------------------------------------------- losses
def psi_target(psi: torch.Tensor, n_fold: torch.Tensor, n_phi: int, sigma_bins: float = 0.8) -> torch.Tensor:
    """(B, n_phi) target distribution with n_fold gaussian peaks at psi + k 360 / n_fold (rows of nan psi = 0)"""
    centers = (torch.arange(n_phi, device=psi.device, dtype=torch.float32) + 0.5) * 360. / n_phi
    t = torch.zeros(psi.shape[0], n_phi, device=psi.device)
    ok = torch.isfinite(psi)
    for k in range(6):
        use = ok & (n_fold > k)
        if not use.any():
            break
        p = psi + k * 360. / n_fold.clamp(min=1)
        d = torch.remainder(centers[None, :] - p[:, None] + 180., 360.) - 180.
        t = t + use[:, None] * torch.exp(-0.5 * (d / (sigma_bins * 360. / n_phi)) ** 2)
    return t / t.sum(1, keepdim=True).clamp(min=1e-12)


def losses(model_out, label, psi, n_fold, same, nb_valid, n_phi, label_smoothing=0.05, w_psi=0.5, w_memb=0.2,
           class_weights=None):
    cls, psi_logits, memb = model_out
    l_cls = F.cross_entropy(cls.float(), label, weight=class_weights, label_smoothing=label_smoothing)
    ok = torch.isfinite(psi)
    l_psi = cls.new_zeros(()).float()
    if ok.any():
        tgt = psi_target(psi[ok], n_fold[ok], n_phi)
        l_psi = -(tgt * F.log_softmax(psi_logits[ok].float(), -1)).sum(1).mean()
    l_memb = cls.new_zeros(()).float()
    if memb is not None and nb_valid.any():
        l_memb = F.binary_cross_entropy_with_logits(memb.float()[nb_valid], same[nb_valid].float())
    total = l_cls + w_psi * l_psi + w_memb * l_memb
    return total, {'cls': l_cls.item(), 'psi': l_psi.item(), 'memb': l_memb.item()}


def psi_from_logits(psi_logits: torch.Tensor, n_peaks: int = 2):
    """sub-bin (parabolic) positions (deg) and probabilities of the n_peaks highest local maxima of psi logits"""
    B, n_phi = psi_logits.shape
    p = F.softmax(psi_logits.float(), -1)
    left, right = torch.roll(p, 1, -1), torch.roll(p, -1, -1)
    is_max = (p >= left) & (p > right)
    score = torch.where(is_max, p, torch.zeros_like(p))
    val, idx = score.topk(n_peaks, -1)
    lp = torch.log(p.clamp(min=1e-12))
    l0 = lp.gather(1, idx)
    lm = lp.gather(1, (idx - 1) % n_phi)
    lq = lp.gather(1, (idx + 1) % n_phi)
    den = lm - 2 * l0 + lq
    off = torch.where(den.abs() > 1e-9, 0.5 * (lm - lq) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
    deg = ((idx.float() + 0.5 + off) * 360. / n_phi) % 360.
    # probability of the peak = mass within +-1 bin
    mass = p.gather(1, idx) + p.gather(1, (idx - 1) % n_phi) + p.gather(1, (idx + 1) % n_phi)
    return deg, mass
