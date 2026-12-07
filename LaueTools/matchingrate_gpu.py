# -*- coding: utf-8 -*-
"""Matching rates of many orientation matrices at once, on the GPU (pytorch), as matchingrate.Angular_residues_np():

for each matrix M: Laue spots of M.B.hkl (energy band [emin, emax], kf_direction 'Z>0', on the detector disc, harmonics
kept, as lauecore.getLaueSpots(fastcompute=1) + filterLaueSpots_full_np(fastcompute=1)), then for each simulated spot
the distance to the nearest experimental spot (fastmode: euclidean distance in (theta, chi), deg, as
getProximity(fastmode=True), the default for 'Z>0'; or the angle on the sphere as fastmode=False):
nb_in_res = nb of simulated spots closer than ang_tol, nb_theo = nb of simulated spots.

The hkl are a fixed superset (|q| <= 2 / lambda_min, extinction rules applied) common to all matrices, so that one
call evaluates all the matrices of a batch. Only kf_direction 'Z>0' is implemented (BM32 top reflection)."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from LaueTools import CrystalParameters as CP
from LaueTools.dict_LaueTools import CST_ENERGYKEV, dict_Materials

DEG = np.pi / 180.

_CACHE: Dict[tuple, 'MatchingRateGPU'] = {}


def default_device() -> str:
    """'cuda' if a GPU is available to torch, else 'cpu'"""
    return 'cuda' if torch.cuda.is_available() else 'cpu'


class MatchingRateGPU:
    """matching rates of key_material matrices, for one energy band and detector:
    mr = MatchingRateGPU('Zr', emin=5, emax=22, detectorparameters=None)
    nb_close, nb_theo = mr.count(matrices (K, 3, 3), twicetheta_exp, chi_exp, ang_tol=0.5)"""

    def __init__(self, key_material: str, emin: float = 5., emax: float = 25.,
                 detectorparameters: Optional[dict] = None, dictmaterials: Optional[dict] = None,
                 device: Optional[str] = None, dtype=torch.float64, resolution_angstrom=None):
        dictmaterials = dictmaterials or dict_Materials
        grain = CP.Prepare_Grain(key_material, np.eye(3), dictmaterials=dictmaterials)
        B, extinc = np.array(grain[0], float), grain[1]
        if extinc is None or isinstance(extinc, bool):
            extinc = 'no'
        self.key_material, self.emin, self.emax = key_material, float(emin), float(emax)
        self.wlm, self.wlM = CST_ENERGYKEV / self.emax, CST_ENERGYKEV / self.emin   # lambda min, max
        if detectorparameters is None:   # defaults of Angular_residues_np
            kf, dd, diam = 'Z>0', 70.0, 165.0
        else:
            kf = detectorparameters['kf_direction']
            dd = detectorparameters['detectorparameters'][0]
            diam = detectorparameters['detectordiameter']
        if kf != 'Z>0':
            raise NotImplementedError(f"kf_direction {kf!r}: only 'Z>0' on the GPU")
        self.dd, self.half_diam2 = float(dd), (float(diam) / 2.) ** 2
        # hkl superset: |B.hkl| <= 2 / lambda_min (Bragg), |h| <= |row of inv(B)| * qmax
        qmax = 2. / self.wlm
        lim = np.ceil(np.linalg.norm(np.linalg.inv(B), axis=1) * qmax).astype(int) + 1
        g = np.mgrid[-lim[0]:lim[0] + 1, -lim[1]:lim[1] + 1, -lim[2]:lim[2] + 1].reshape(3, -1).T
        g = g[np.any(g != 0, axis=1)]
        g = CP.ApplyExtinctionrules(g, extinc)
        g = g[np.linalg.norm(g @ B.T, axis=1) <= qmax * (1 + 1e-9)]
        if resolution_angstrom:
            g = g[np.sum((g @ B.T) ** 2, axis=1) < (1. / resolution_angstrom) ** 2]
        self.hkl = g
        self.device = torch.device(device or default_device())
        self.dtype = dtype
        self.Bh = torch.tensor(g @ B.T, dtype=torch.float64, device=self.device)   # (N, 3): B.hkl

    def simulate(self, matrices) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(theta, chi, valid) of the simulated spots, shape (K, N) (deg; valid: spot on the detector)"""
        M = torch.as_tensor(np.asarray(matrices, float).reshape(-1, 3, 3), dtype=torch.float64, device=self.device)
        q = torch.einsum('kij,nj->kni', M, self.Bh)                    # (K, N, 3), float64 (as the cpu)
        X, Y, Z = q[..., 0], q[..., 1], q[..., 2]
        q2 = X * X + Y * Y + Z * Z
        valid = (X < 0) & (Z > 0) & (X * 2. / self.wlm + q2 <= 0) & (X * 2. / self.wlM + q2 > 0)
        R = q2 / 2. / X.abs().clamp_min(1e-300)
        XR = X + R
        ratiod = self.dd / torch.where(Z > 0, Z, torch.ones_like(Z))
        valid &= (ratiod * Y) ** 2 + (ratiod * XR) ** 2 <= self.half_diam2
        tth = torch.rad2deg(torch.arccos((XR / torch.sqrt(XR * XR + Y * Y + Z * Z)).clamp(-1, 1)))
        chi = torch.rad2deg(torch.arctan(Y / torch.where(Z > 0, Z, torch.ones_like(Z))))
        return tth / 2., chi, valid

    @torch.no_grad()
    def _dmin(self, th, ch, th_e, ch_e, fastmode: bool, chunk: int = 1 << 15):
        """distance (deg) of each simulated spot (th, ch: (P,)) to its nearest experimental spot"""
        out = []
        for s in range(0, len(th), chunk):
            t2, c2 = th[s:s + chunk, None], ch[s:s + chunk, None]
            if fastmode:   # euclidean in (theta, chi), as generaltools.pairwise_distances_numpy
                d2 = (t2 - th_e) ** 2 + (c2 - ch_e) ** 2
                out.append(torch.sqrt(d2.min(-1).values))
            else:   # generaltools.calculdist_from_thetachi(fastmode=False)
                arg = torch.sin(torch.deg2rad(th_e)) * torch.sin(torch.deg2rad(t2)) + \
                    torch.cos(torch.deg2rad(th_e)) * torch.cos(torch.deg2rad(t2)) * torch.cos(torch.deg2rad(ch_e - c2))
                arg = torch.round(arg * 1e9) / 1e9
                out.append(torch.rad2deg(torch.arccos(arg.max(-1).values)))
        return torch.cat(out) if out else th.new_zeros(0)

    @torch.no_grad()
    def residues(self, matrices, twicetheta_exp, chi_exp, maxnbspots: int = 10000, fastmode: bool = True,
                 batch: int = 512):
        """(k, dmin): for each simulated spot on the detector, index k of its matrix and distance (deg) to the
        nearest experimental spot (the first maxnbspots), and K"""
        th_e = torch.as_tensor(np.asarray(twicetheta_exp, float)[:maxnbspots] / 2., device=self.device, dtype=self.dtype)
        ch_e = torch.as_tensor(np.asarray(chi_exp, float)[:maxnbspots], device=self.device, dtype=self.dtype)
        mats = np.asarray(matrices, float).reshape(-1, 3, 3)
        ks, ds = [], []
        for s in range(0, len(mats), batch):
            th, ch, valid = self.simulate(mats[s:s + batch])
            k, n = torch.nonzero(valid, as_tuple=True)
            ks.append(k + s)
            if len(th_e):
                ds.append(self._dmin(th[k, n].to(self.dtype), ch[k, n].to(self.dtype), th_e, ch_e, fastmode))
            else:
                ds.append(torch.full((len(k),), np.inf, device=self.device, dtype=self.dtype))
        return torch.cat(ks), torch.cat(ds), len(mats)

    def count(self, matrices, twicetheta_exp, chi_exp, ang_tol: float = 0.5, maxnbspots: int = 10000,
              fastmode: bool = True, stats: bool = False):
        """nb_close (K,), nb_theo (K,) numpy int arrays [, mean, max and std (np.std, ddof 0) of the residues of the
        close spots (K,)] (as Angular_residues_np: nb_in_res = res[2], nb of theo spots = res[3]; a matrix without
        spot on the detector: nb_theo 0, where Angular_residues_np returns None)"""
        k, dmin, K = self.residues(matrices, twicetheta_exp, chi_exp, maxnbspots, fastmode)
        close = dmin < ang_tol
        nb_theo = torch.bincount(k, minlength=K)
        nb_close = torch.bincount(k[close], minlength=K)
        if not stats:
            return nb_close.cpu().numpy(), nb_theo.cpu().numpy()
        sm = torch.zeros(K, dtype=dmin.dtype, device=dmin.device).index_add_(0, k[close], dmin[close])
        mx = torch.zeros(K, dtype=dmin.dtype, device=dmin.device).scatter_reduce_(0, k[close], dmin[close], 'amax')
        n = nb_close.clamp_min(1).to(dmin.dtype)
        mean = sm / n
        dev2 = (dmin[close] - mean[k[close]]) ** 2
        std = torch.sqrt(torch.zeros(K, dtype=dmin.dtype, device=dmin.device).index_add_(0, k[close], dev2) / n)
        return (nb_close.cpu().numpy(), nb_theo.cpu().numpy(), mean.cpu().numpy(), mx.cpu().numpy(),
                std.cpu().numpy())


def get(key_material: str, emin: float, emax: float, detectorparameters: Optional[dict] = None,
        dictmaterials: Optional[dict] = None, device: Optional[str] = None) -> MatchingRateGPU:
    """cached MatchingRateGPU (one per material, energy band, detector and device)"""
    det = None if detectorparameters is None else (detectorparameters['kf_direction'],
                                                   float(detectorparameters['detectorparameters'][0]),
                                                   float(detectorparameters['detectordiameter']))
    key = (key_material, float(emin), float(emax), det, device, id(dictmaterials) if dictmaterials else None)
    if key not in _CACHE:
        _CACHE[key] = MatchingRateGPU(key_material, emin, emax, detectorparameters, dictmaterials, device)
    return _CACHE[key]
