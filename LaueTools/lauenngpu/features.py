# -*- coding: utf-8 -*-
"""LaueNN features on the GPU: per spot, histogram of the angular distances (deg) to the other spots of the pattern
(angle between scattering vectors, as GT.calculdist_from_thetachi on (2theta / 2, chi)), bins of `step` deg in
[0, rho_max], of the k_max nearest spots (closer than rho_min: ignored, duplicates), normalised by its maximum
(LaueNN). Same selection of neighbours as hklclassifier.neighbourhood.extract_neighbours() (training data)."""
from dataclasses import asdict, dataclass

import numpy as np
import torch


@dataclass
class FeatureConfig:
    rho_max: float = 16.     # deg (LaueNN: 20 deg; the hklclassifier datasets of the Cr/Zr map store rho <= 16 deg)
    step: float = 0.1        # deg, bin width (LaueNN: 0.1)
    k_max: int = 400         # nearest neighbours (as the training data)
    rho_min: float = 0.05    # deg

    @property
    def n_bins(self) -> int:
        return int(round(self.rho_max / self.step))

    def to_dict(self):
        return asdict(self)


def histograms(rho: torch.Tensor, valid: torch.Tensor, cfg: FeatureConfig) -> torch.Tensor:
    """(B, n_bins) float32 normalised histograms of the angular distances rho (B, K) where valid (B, K)"""
    B = rho.shape[0]
    nb = cfg.n_bins
    idx = torch.floor(rho.float() / cfg.step).long()
    ok = valid & (idx >= 0) & (idx < nb)
    flat = (torch.arange(B, device=rho.device)[:, None] * nb + idx.clamp(0, nb - 1))[ok]
    h = torch.zeros(B * nb, device=rho.device, dtype=torch.float32)
    h.index_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
    h = h.view(B, nb)
    return h / h.amax(1, keepdim=True).clamp(min=1.)


def twchi_to_q(tth, chi, device) -> torch.Tensor:
    """(N, 3) unit scattering vectors (as hklclassifier.neighbourhood.twchi_to_qunit), on device"""
    from LaueTools.hklclassifier.neighbourhood import twchi_to_qunit
    return torch.as_tensor(twchi_to_qunit(tth, chi), dtype=torch.float64, device=device)


def neighbour_distances(q: torch.Tensor, cfg: FeatureConfig, chunk: int = 4096):
    """angular distances (N, K) of the K = min(k_max, N) nearest spots within [rho_min, rho_max] of each spot, nearest
    first, and their validity (N, K)"""
    N = len(q)
    K = min(cfg.k_max, N)
    cmax, cmin = np.cos(np.radians(cfg.rho_max)), np.cos(np.radians(cfg.rho_min))
    rho = torch.zeros((N, K), device=q.device)
    valid = torch.zeros((N, K), dtype=torch.bool, device=q.device)
    for s in range(0, N, chunk):
        c = q[s:s + chunk] @ q.T                                     # (n, N) cosines
        cand = (c > cmax) & (c < cmin)
        key = torch.where(cand, c, torch.full_like(c, -2.))           # largest cosine = nearest
        val, _ = key.topk(K, dim=1)
        ok = val > -1.5
        rho[s:s + chunk] = torch.where(ok, torch.rad2deg(torch.arccos(val.clamp(-1., 1.))), 0.).float()
        valid[s:s + chunk] = ok
    return rho, valid


def features_from_twchi(tth, chi, cfg: FeatureConfig, device) -> torch.Tensor:
    """(N, n_bins) LaueNN histograms of the spots (2theta, chi in deg) of one pattern, computed on device"""
    q = twchi_to_q(tth, chi, device)
    rho, valid = neighbour_distances(q, cfg)
    return histograms(rho, valid, cfg)
