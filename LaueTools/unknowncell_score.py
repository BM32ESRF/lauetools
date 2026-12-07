# -*- coding: utf-8 -*-
r"""
Intensity-aware score of the lattices of LaueTools.unknowncell (Laue pattern of an unknown cell).

A predicted node which is not seen costs almost nothing if it is expected to be weak, a lot if it is expected to be strong.
The structure is unknown: the intensity I0 of a node expected for its energy and direction (BM32 spectrum x detector,
lambda^4 / sin^2 theta, polarisation, absorption, atomic factor: LaueTools.spotintensity, harmonics summed) is multiplied by
|F|^2 of unknown value, of exponential distribution (Wilson statistics). The probability to see the node is then

    p = eff exp(-threshold / I0)            eff = EFFICIENCY: spots lost for other reasons

Score = ln of the likelihood ratio of the observed directions, lattice + uniform background against uniform background only
(Bernoulli process on the nodes, Gaussian + 10 % of uniform positions within tol, background fitted), maximised over the
energy scale k (E = k E' for a lattice of volume 1) and the threshold. A supercell adds nodes which are as strong as the
others and not seen: it is penalised. No intensity of the observed spots is used, only the fact that they are seen.

Lauetools project
"""
from typing import Optional, Sequence

import numpy as np
from numba import njit, prange

from LaueTools import grain_stacking as GS
from LaueTools import LaueGeometry as LTGeo
from LaueTools import spotintensity as SI
from LaueTools import unknowncell as UC

DEG = np.pi / 180.
ENERGIES = np.exp(np.linspace(np.log(1.), np.log(27.5), 100))       # keV, of the first harmonic
NB_CELLS = 32                    # cells of the gnomonic plane for the expected intensities
EMIN = 5.                        # keV
EFFICIENCY = 0.85                # probability to see a strong node
NMAX, NMIN = 130., 0.7           # range of the nb of nodes up to emax / nb of spots
XMIN, XMAX, XSTEP = -6., 2.3, 64.
NB_LIMIT = 12000                 # max. nb of nodes up to emax


def expected_table(detector, emax: float, element: str = 'Cu', depths: Sequence[float] = SI.DEPTHS) -> np.ndarray:
    """ln I0 (NB_CELLS, NB_CELLS, len(ENERGIES)): expected intensity against the direction and the energy of the first harmonic,
    sum of the harmonics between EMIN and emax. Largest value 0"""
    from LaueTools.Daxm.intensity_depth import CROMER_MANN
    g = (np.arange(NB_CELLS) + .5) / NB_CELLS * 2 * detector.half - detector.half
    X, Y = np.meshgrid(g, g, indexing='ij')
    v = np.stack([X.ravel(), Y.ravel(), np.ones(X.size)], 1)
    q = (v / np.linalg.norm(v, axis=1)[:, None]) @ detector.rot
    s = np.clip(np.abs(q @ UC.KI), .05, 1)
    tth, chi = [np.asarray(a, float) for a in LTGeo.from_qunit_to_twchi(q.T)]
    pol = np.clip(1 - (np.sin(tth * DEG) * np.sin(chi * DEG)) ** 2, .05, None)
    path = (1 / np.sin(SI.TILT * DEG) + 1 / np.clip(GS.exit_cosine(tth, chi, SI.TILT), .05, None))[:, None]
    z1, t = float(depths[0]), max(float(depths[1]) - float(depths[0]), 0.05)
    p = CROMER_MANN[element]
    out = np.zeros((len(q), len(ENERGIES)))
    for n in range(1, int(emax / ENERGIES[0]) + 1):
        ok = (ENERGIES * n >= EMIN) & (ENERGIES * n <= emax)
        if not ok.any():
            continue
        e = ENERGIES[ok] * n
        sl = s[:, None] * e / UC.HC
        f = sum(p[2 * k] * np.exp(-p[2 * k + 1] * sl ** 2) for k in range(4)) + p[8]
        a = path * GS.attenuation_coefficient(element, e)[None]
        out[:, ok] += np.exp(SI.log_spectrum(e) - 4 * np.log(e) + np.log(pol / s ** 2)[:, None] + 2 * np.log(f)
                             - 2 * SI.B_ISO.get(element, .5) * sl ** 2 - a * z1 + np.log(-np.expm1(-a * t)) - np.log(a))
    out = np.log(np.maximum(out, 1e-300))
    return np.maximum(out - out.max(), -40.).reshape(NB_CELLS, NB_CELLS, len(ENERGIES))


@njit(cache=True)
def _spots_of_nodes(M, n, hkl, hit, rot, half, nb, q, tol, sig, cu, cv, dens):
    """cells of the nodes, density of the position of their spot"""
    for i in range(n):
        x = M[0, 0] * hkl[i, 0] + M[0, 1] * hkl[i, 1] + M[0, 2] * hkl[i, 2]
        y = M[1, 0] * hkl[i, 0] + M[1, 1] * hkl[i, 1] + M[1, 2] * hkl[i, 2]
        z = M[2, 0] * hkl[i, 0] + M[2, 1] * hkl[i, 1] + M[2, 2] * hkl[i, 2]
        r = np.sqrt(x * x + y * y + z * z)
        c = rot[2, 0] * x + rot[2, 1] * y + rot[2, 2] * z
        u = (rot[0, 0] * x + rot[0, 1] * y + rot[0, 2] * z) / c
        v = (rot[1, 0] * x + rot[1, 1] * y + rot[1, 2] * z) / c
        cu[i] = min(nb - 1, max(0, int((u + half) / (2 * half) * nb)))
        cv[i] = min(nb - 1, max(0, int((v + half) / (2 * half) * nb)))
        dens[i] = 0.
        t = hit[i]
        if t >= 0:
            if c < 0:
                r = -r
            d2 = (x / r - q[t, 0]) ** 2 + (y / r - q[t, 1]) ** 2 + (z / r - q[t, 2]) ** 2
            if d2 < tol * tol:
                dens[i] = 0.9 * np.exp(-d2 / (2 * sig * sig)) / (2 * np.pi * sig * sig) + 0.1 / (np.pi * tol * tol)


@njit(cache=True)
def _expected(lnE, k, o, n, emax, table, cu, cv, le0, dle, w):
    """ln I0 of the nodes of energy k E <= emax (order o: increasing E, lnE = ln E); nb of nodes"""
    ne = table.shape[2]
    m = 0
    lk, lmax = np.log(k), np.log(emax)
    for i in range(n):
        j = o[i]
        e = lnE[j] + lk
        if e > lmax:
            break
        m = i + 1
        f = (e - le0) / dle
        a = min(max(int(f), 0), ne - 2)
        f = max(f - a, 0.)
        w[i] = table[cu[j], cv[j], a] * (1 - f) + table[cu[j], cv[j], a + 1] * f
    return m


@njit(cache=True)
def _background(bestd, nobs, omega):
    bg = 0.3 * nobs
    for _ in range(4):
        s = 0.
        for t in range(nobs):
            s += bg / omega / (bg / omega + bestd[t])
        bg = max(s, .5)
    return bg


@njit(parallel=True, cache=True)
def _score(Ms, ks, q, table, sinmax, rot, grid, half, step, tol, sig, nthr, eff, omega, emax, le0, dle, nmax):
    """best ln likelihood ratio over the scales ks and nthr thresholds: score, k, threshold, nb matched, nb of nodes up to
    emax, background, expected nb of spots"""
    N = len(Ms)
    nobs = len(q)
    tp = eff * np.exp(-np.exp((np.arange(int((XMAX - XMIN) * XSTEP) + 2) + .5) / XSTEP + XMIN))      # p against thr - ln I0
    tlog = np.log(1 - tp)
    out = np.zeros((N, 7))
    out[:, 0] = -1e9
    for b in prange(N):
        M = UC._reduce(Ms[b])
        E = np.empty(nmax)
        hit = np.empty(nmax, np.int32)
        hkl = np.empty((nmax, 3), np.int32)
        n = UC._nodes(M, emax / ks[0], sinmax, rot, grid, half, step, E, hit, hkl)
        if n < 4:
            continue
        o = np.argsort(E[:n])
        cu, cv = np.empty(n, np.int32), np.empty(n, np.int32)
        dens = np.empty(n)
        _spots_of_nodes(M, n, hkl, hit, rot, half, table.shape[0], q, tol, sig, cu, cv, dens)
        w = np.empty(n)
        lnE = np.log(E[:n])
        bestd, bestp = np.zeros(nobs), np.zeros(nobs)
        for a in range(len(ks)):
            m = _expected(lnE, ks[a], o, n, emax, table, cu, cv, le0, dle, w)
            if m < 4:
                continue
            srt = np.sort(w[:m])[::-1]
            last = -1
            for c in range(nthr):                   # threshold: expected intensity of the node of rank r
                r = min(int(nobs * 2 ** (6. * (c + .5) / nthr - 2.)), m - 1)
                if r == last:
                    break
                last = r
                thr = srt[r]
                ll = 0.
                expected = 0.
                bestd[:] = 0.
                for i in range(m):
                    x = thr - w[i]
                    if x >= XMAX:                   # p < 1e-4
                        continue
                    ip = max(int((x - XMIN) * XSTEP), 0)
                    p = tp[ip]
                    expected += p
                    j = o[i]
                    if dens[j] > 0:
                        t = hit[j]                  # other nodes at the position of a spot: neutral
                        if p * dens[j] > bestd[t]:
                            bestd[t], bestp[t] = p * dens[j], p
                    else:
                        ll += tlog[ip]
                bg = _background(bestd, nobs, omega)
                ll -= bg
                mt = 0
                for t in range(nobs):
                    if bestd[t] > 0:
                        ll += np.log(bg / omega * (1 - bestp[t]) + bestd[t])
                        mt += bestd[t] > bg / omega
                    else:
                        ll += np.log(bg / omega)
                ll -= nobs * np.log(nobs / omega) - nobs
                if ll > out[b, 0]:
                    out[b, 0], out[b, 1], out[b, 2], out[b, 3], out[b, 4], out[b, 5] = ll, ks[a], thr, mt, m, bg
                    out[b, 6] = expected
    return out


@njit(cache=True)
def _assign(M, k, thr, q, table, sinmax, rot, grid, half, step, tol, sig, eff, omega, emax, le0, dle, nmax):
    """hkl of the most probable node of each spot, weight (probability that the spot comes from it), p of the node"""
    nobs = len(q)
    E = np.empty(nmax)
    hit = np.empty(nmax, np.int32)
    hkl = np.empty((nmax, 3), np.int32)
    n = UC._nodes(M, emax / k, sinmax, rot, grid, half, step, E, hit, hkl)
    H, bestd = np.zeros((nobs, 3)), np.zeros(nobs)
    if n < 4:
        return H, bestd
    o = np.argsort(E[:n])
    cu, cv = np.empty(n, np.int32), np.empty(n, np.int32)
    dens, w = np.empty(n), np.empty(n)
    _spots_of_nodes(M, n, hkl, hit, rot, half, table.shape[0], q, tol, sig, cu, cv, dens)
    m = _expected(np.log(E[:n]), k, o, n, emax, table, cu, cv, le0, dle, w)
    for i in range(m):
        j = o[i]
        t = hit[j]
        if dens[j] > 0:
            d = eff * np.exp(-np.exp(min(thr - w[i], 5.))) * dens[j]
            if d > bestd[t]:
                bestd[t] = d
                for c in range(3):
                    H[t, c] = hkl[j, c]
    bg = _background(bestd, nobs, omega)
    return H, bestd / (bg / omega + bestd)


class IntensityScore:
    """score of lattices (matrices of determinant 1) of the pattern q, emax (keV): end of the pattern"""
    def __init__(self, q: np.ndarray, detector, emax: float, element: str = 'Cu', depths: Sequence[float] = SI.DEPTHS,
                 efficiency: float = EFFICIENCY, table: Optional[np.ndarray] = None):
        self.q, self.detector, self.emax = np.ascontiguousarray(q), detector, float(emax)
        self.efficiency = efficiency
        self.table = expected_table(detector, emax, element, depths) if table is None else table
        self._args = (self.emax, np.log(ENERGIES[0]), np.log(ENERGIES[1] / ENERGIES[0]))

    def scales(self, nb: int) -> np.ndarray:
        """nb scale factors of the reciprocal space, decreasing, from the numbers of expected spots (between NMAX and
        NMIN times the number of measured spots)"""
        N = len(self.q) * np.exp(np.linspace(np.log(NMAX), np.log(NMIN), nb))
        N = np.unique(np.minimum(N, NB_LIMIT))[::-1]
        return self.emax / (.5 * np.cbrt(3.606 * N / self.detector.sin3))

    def _nmax(self, k):
        return int(1.3 * self.detector.sin3 * (2 * self.emax / k) ** 3 / 3.606) + 100

    def __call__(self, Ms, grid, tol: float, sigma: float, nb_scales: int = 10, nb_thresholds: int = 8, ks=None):
        """grid: spots_map(q, tol); tol, sigma (deg): max. and typical angular distance to the spots"""
        d = self.detector
        ks = self.scales(nb_scales) if ks is None else np.asarray(ks, float)
        return _score(np.ascontiguousarray(Ms), ks, self.q, self.table, d.sinmax, d.rot, grid, d.half, d.step, tol * DEG,
                      sigma * DEG, nb_thresholds, self.efficiency, d.solid_angle, *self._args, self._nmax(ks[0]))

    def assign(self, M, k, thr, grid, tol, sigma):
        """assignment of the measured spots to the reflections of the cell M at scale k (angular tolerance tol and
        width sigma in deg, intensity threshold thr), with the detector efficiency and solid angle"""
        d = self.detector
        return _assign(M, k, thr, self.q, self.table, d.sinmax, d.rot, grid, d.half, d.step, tol * DEG, sigma * DEG,
                       self.efficiency, d.solid_angle, *self._args, self._nmax(k))

    def refine(self, M, k, thr, grid, tol, sigma, nb_iter: int = 5, sigma_min: float = 0.006, rough=None):
        """least squares on the most probable nodes, weighted by their probability, with sigma reduced to the observed one:
        M (reduced), nb of spots, sigma, rough (unrefined basis) in the reduced basis of M"""
        M0, M = M, UC._reduce(np.ascontiguousarray(M))
        rough = M0 if rough is None else rough
        rough = rough @ np.round(np.linalg.inv(M0) @ M)
        nb = 0
        for _ in range(nb_iter):
            H, w = self.assign(M, k, thr, grid, tol, sigma)
            ok = w > 0.1
            nb = int((w > .5).sum())
            if ok.sum() < 8 or w.sum() < 7:
                break
            h, v, w = H[ok], self.q[ok], w[ok]
            P = (np.eye(3) - v[:, :, None] * v[:, None, :]) * (np.sqrt(w) / np.linalg.norm(h @ M.T, axis=1))[:, None, None]
            A = np.einsum('nij,nk->nijk', P, h).reshape(len(h) * 3, 9)
            X = np.linalg.eigh(A.T @ A)[1][:, 0].reshape(3, 3)
            det = abs(np.linalg.det(X))
            if not det > 1e-12:
                break
            M = X / np.cbrt(det) * (1 if np.sum(X * M) > 0 else -1)
            u = h @ M.T
            u /= np.linalg.norm(u, axis=1)[:, None]
            rms = np.degrees(np.sqrt(np.sum(w * np.sum((u - v) ** 2, axis=1)) / max(2 * w.sum() - 8, 3)))
            sigma = float(np.clip(rms, sigma_min, sigma))
        return M, nb, sigma, rough
