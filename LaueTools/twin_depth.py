# -*- coding: utf-8 -*-
r"""
twin_depth: depth of the interface between two variants (twins, domains) seen in the same Laue pattern, from the
intensities of their own spots, and the 3D plane of the boundary from a map. PROTOTYPE, tested on simulated maps.

Differential method: each variant has the same orientation over large areas of the map, so its patterns far from the
boundary (bulk: the variant from the surface to the end of the probed depth) give a MEASURED reference intensity of each
of its spots. At a point of the boundary, the beam (inclined by tilt = 40 deg on the surface) crosses the top variant
from the surface to the depth z of the interface, then the bottom variant. Per spot k (harmonics h):

    ln I_k(top) - ln I_k(ref) = s + ln( sum_h w_kh (1 - exp(-a_kh z)) )        (w_kh: fraction of harmonic h in bulk)
    ln I_k(bottom) - ln I_k(ref) = s + ln( sum_h w_kh exp(-a_kh z) )
    a_kh = mu(E_kh) (1 / sin(tilt) + 1 / cos(exit_k))

Structure factors, spectrum, polarisation, detector efficiency and most of the extinction cancel: only the attenuation
mu(E) of the crystal and the exit geometry are needed (LaueTools.compound_intensity). s: common scale of the pattern
(flux), free. The spots not detected count through the detection probability (threshold of the peak search in ln I).
The repeatability of ln I of a spot between bulk patterns of a NiMnGa map is 0.03 - 0.10.

Interface of a planar boundary (map coordinates u along the projection of the beam on the surface, downstream; v across;
z depth, micron): variant A where z < g_u u + g_v v + c, B beyond. Seen from the point (u0, v0), the beam is at
(u0 + z / tan(tilt), v0, z).

Lauetools project
"""
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from LaueTools import compound_intensity as CI

DEG = np.pi / 180.
TILT = 40.


# --- spots of the variants ------------------------------------------------------------------------------------------
def variant_spots(UB, atoms, lattice, calib, pixelsize: float, dim, emin: float = 5., emax: float = 27.,
                  spectrum=None) -> dict:
    """spots of a grain (LaueTools simulation, prime hkl): hkl, E, tth, chi, x, y, terms of compound_intensity and
    ln I of the bulk (z from 0 to inf, arbitrary scale)"""
    from LaueTools import lauecore as LAUE
    tth, chi, hkl, x, y, E = LAUE.SimulateLaue_full_np(
        [np.eye(3), 'no', np.asarray(UB, float), 'M'], emin, emax, calib, pixelsize=pixelsize, dim=dim,
        detectordiameter=3 * max(dim) * pixelsize, removeharmonics=1, kf_direction='Z>0',
        dictmaterials={'M': ['M', list(lattice), 'no']})
    tth, chi, x, y, E = (np.asarray(v, float) for v in (tth, chi, x, y, E))
    hkl = np.asarray(hkl, float).reshape(-1, 3)
    ok = (x > 0) & (x < dim[1]) & (y > 0) & (y < dim[0])
    tth, chi, hkl, x, y, E = tth[ok], chi[ok], hkl[ok], x[ok], y[ok], E[ok]
    terms = CI.spot_terms(hkl, E, tth, chi, atoms, lattice, emax)
    bulk = CI.log_intensity(terms, 0., np.inf, spectrum)
    keep = np.isfinite(bulk)
    sub = {k: v[keep] for k, v in dict(hkl=hkl, E=E, tth=tth, chi=chi, x=x, y=y).items()}
    terms = CI.spot_terms(sub['hkl'], sub['E'], sub['tth'], sub['chi'], atoms, lattice, emax)
    return dict(sub, terms=terms, bulk=CI.log_intensity(terms, 0., np.inf, spectrum))


def exclusive(spots_a: dict, spots_b: dict, tol: float = 3.) -> Tuple[np.ndarray, np.ndarray]:
    """masks of the spots of A (of B) farther than tol (pixel) from every spot of B (of A): own spots, as in the
    exclusive refinement of multigrain"""
    from scipy.spatial import cKDTree
    pa, pb = np.c_[spots_a['x'], spots_a['y']], np.c_[spots_b['x'], spots_b['y']]
    return cKDTree(pb).query(pa)[0] > tol, cKDTree(pa).query(pb)[0] > tol


def harmonic_weights(terms: dict, spectrum=None) -> dict:
    """per harmonic: spot index, a (1/micron), weight in the bulk intensity of its spot"""
    sp = terms['spot']
    lh = terms['rest'] + CI.log_spectrum(terms['E'], spectrum) - np.log(terms['a'])     # bulk: int exp(-a z) = 1/a
    tot = np.full(terms['nb'], -np.inf)
    np.logaddexp.at(tot, sp, lh)
    return dict(spot=sp, a=terms['a'], w=np.exp(lh - tot[sp]), nb=terms['nb'])


def restrict(hw: dict, mask: np.ndarray) -> dict:
    """harmonic weights of the spots of mask only (spot indices renumbered)"""
    new = -np.ones(len(mask), int)
    new[mask] = np.arange(mask.sum())
    keep = mask[hw['spot']]
    return dict(spot=new[hw['spot'][keep]], a=hw['a'][keep], w=hw['w'][keep], nb=int(mask.sum()))


def log_ratio(hw: dict, z1, z2) -> np.ndarray:
    """ln( I(z1..z2) / I(0..inf) ) of each spot: sum_h w_h (exp(-a z1) - exp(-a z2)). z1, z2 scalars"""
    e2 = 0. if not np.isfinite(z2) else np.exp(-hw['a'] * z2)
    r = np.zeros(hw['nb'])
    np.add.at(r, hw['spot'], hw['w'] * (np.exp(-hw['a'] * z1) - e2))
    with np.errstate(divide='ignore'):
        return np.log(np.maximum(r, 1e-300))


def measured_intensities(spots: dict, cor: dict, tol: float = 2.5) -> np.ndarray:
    """ln I of the peak of the .cor (read_cor) closest to each predicted spot within tol (pixel), NaN if none"""
    from scipy.spatial import cKDTree
    d, k = cKDTree(np.c_[cor['x'], cor['y']]).query(np.c_[spots['x'], spots['y']])
    with np.errstate(divide='ignore'):
        li = np.log(np.maximum(np.asarray(cor['intensity'], float)[k], 1e-30))
    return np.where(d < tol, li, np.nan)


def hkl_keys(spots: dict) -> list:
    """hkl of the spots as tuples of integers (keys to match the spots of two grains)"""
    return [tuple(int(round(v)) for v in h) for h in spots['hkl']]


# --- planar boundary --------------------------------------------------------------------------------------------------
def interface(u, v, plane: Sequence[float], tilt: float = TILT) -> Tuple[np.ndarray, np.ndarray]:
    """depth z_i (micron) of the interface on the beam path of each map point (u, v) and the variant at the surface
    ('A' or 'B'). plane = (g_u, g_v, c): A where z < g_u u + g_v v + c. z_i = inf: one variant on the whole path"""
    gu, gv, c = plane
    t = np.tan(tilt * DEG)
    f0 = gu * np.asarray(u, float) + gv * np.asarray(v, float) + c
    k = 1 - gu / t
    top = np.where(f0 > 0, 'A', 'B')
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.where(k != 0, f0 / k, np.inf)
    z = np.where(z > 0, z, np.inf)
    return z, top


def plane_angles(plane: Sequence[float]) -> Tuple[float, float]:
    """(dip: angle of the plane to the surface, deg; strike: angle of the surface trace to the u axis, deg)"""
    gu, gv, _ = plane
    return float(np.degrees(np.arctan(np.hypot(gu, gv)))), float(np.degrees(np.arctan2(-gu, gv)) % 180.)


def plane_from_angles(dip: float, strike: float, c: float = 0.) -> Tuple[float, float, float]:
    """(g_u, g_v, c) of a plane of given dip (deg, to the surface) and strike (deg, trace to the u axis)"""
    g = np.tan(dip * DEG)
    return -g * np.sin(strike * DEG), g * np.cos(strike * DEG), c


# --- simulation -----------------------------------------------------------------------------------------------------
def simulate_pattern(hw_a: dict, hw_b: dict, ref_a: np.ndarray, ref_b: np.ndarray, z: float, top: str,
                     rng, sigma: float = 0.07, scale_sigma: float = 0.1, threshold: float = 6.2,
                     width: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
    """measured ln I (NaN: not detected) of the own spots of A and B for an interface at depth z (inf: top variant
    only). ref_a, ref_b: ln I of the bulk patterns (scale of the measurements)"""
    from scipy.special import ndtr
    s = rng.normal(0., scale_sigma)
    za = (0., z) if top == 'A' else (z, np.inf)
    zb = (z, np.inf) if top == 'A' else (0., z)
    out = []
    for hw, ref, (z1, z2) in ((hw_a, ref_a, za), (hw_b, ref_b, zb)):
        m = ref + s + (log_ratio(hw, z1, z2) if np.isfinite(z1) else np.full(len(ref), -np.inf))
        y = m + rng.normal(0., sigma, len(m))
        det = rng.random(len(m)) < ndtr((m - threshold) / width)
        out.append(np.where(det & np.isfinite(y), y, np.nan))
    return out[0], out[1]


# --- inference ------------------------------------------------------------------------------------------------------
Z_GRID = np.r_[np.arange(0.25, 10, 0.25), np.arange(10, 40, 0.5), np.arange(40, 150, 2.)]


def _loglike(obs, pred_wo_s, s, sigma, threshold, width):
    from scipy.special import log_ndtr
    det = np.isfinite(obs)
    ll = -0.5 * np.sum(((obs[det] - pred_wo_s[det] - s) / sigma) ** 2)
    p = pred_wo_s[~det] + s
    p = p[~np.isnan(p)]
    return ll + np.sum(log_ndtr(-(p - threshold) / width))


def _predictions(top, z, ref_a, ref_b, hw_a, hw_b):
    none_a, none_b = np.full(len(ref_a), -np.inf), np.full(len(ref_b), -np.inf)
    if top == 'A':
        pa = ref_a + log_ratio(hw_a, 0., z)
        pb = ref_b + (log_ratio(hw_b, z, np.inf) if np.isfinite(z) else none_b)
    else:
        pa = ref_a + (log_ratio(hw_a, z, np.inf) if np.isfinite(z) else none_a)
        pb = ref_b + log_ratio(hw_b, 0., z)
    return np.r_[pa, pb]


def _profile(obs, pred, sigma, threshold, width):
    """(ln L, s) with the scale s profiled"""
    det = np.isfinite(obs) & np.isfinite(pred)
    if np.any(np.isfinite(obs) & ~np.isfinite(pred)):
        return -np.inf, 0.
    s = float(np.median(obs[det] - pred[det])) if det.sum() >= 3 else 0.
    for _ in range(3):
        ll = [_loglike(obs, pred, x, sigma, threshold, width) for x in s + np.array([-0.05, 0., 0.05])]
        if not np.all(np.isfinite(ll)):
            break
        c2 = (ll[0] - 2 * ll[1] + ll[2]) / 0.05 ** 2
        if c2 >= 0:
            break
        s = float(s - np.clip((ll[2] - ll[0]) / 0.1 / c2, -0.3, 0.3))
    return _loglike(obs, pred, s, sigma, threshold, width), s


def infer_image(obs_a, obs_b, ref_a, ref_b, hw_a, hw_b, sigma: float = 0.1, threshold: float = 6.2,
                width: float = 0.3, z_grid: np.ndarray = Z_GRID) -> dict:
    """interface depth of one pattern: maximum likelihood over the variant at the surface (A or B), z (micron: grid
    z_grid, then continuous refinement) and the scale s (profiled); also the one-variant hypotheses (z = inf).
    obs_*: measured ln I of the own spots (NaN: not detected), ref_*: ln I of the bulk patterns of the variant.
    Returns top, z, z_lo, z_hi (68 % interval, profile likelihood), s, loglike, loglike_one_variant"""
    from scipy.optimize import minimize_scalar
    obs = np.r_[obs_a, obs_b]

    def ll_of(top, z):
        return _profile(obs, _predictions(top, z, ref_a, ref_b, hw_a, hw_b), sigma, threshold, width)

    table = {top: [(z,) + ll_of(top, z) for z in z_grid] for top in ('A', 'B')}
    one = max(ll_of(top, np.inf)[0] for top in ('A', 'B'))
    top = max(table, key=lambda t: max(r[1] for r in table[t]))
    rows = table[top]
    k = int(np.argmax([r[1] for r in rows]))
    lo, hi = z_grid[max(k - 1, 0)], z_grid[min(k + 1, len(z_grid) - 1)]
    r = minimize_scalar(lambda z: -ll_of(top, z)[0], bounds=(lo, hi), method='bounded', options={'xatol': 1e-3})
    z, (ll, s) = float(r.x), ll_of(top, float(r.x))
    if ll < rows[k][1]:
        z, ll, s = rows[k]
    # 68 % interval: ln L > max - 0.5 (bisection on each side)
    def edge(a, b):
        fa = ll_of(top, a)[0] - (ll - 0.5)
        for _ in range(30):
            m = 0.5 * (a + b)
            fm = ll_of(top, m)[0] - (ll - 0.5)
            if (fm > 0) == (fa > 0):
                a, fa = m, fm
            else:
                b = m
        return 0.5 * (a + b)
    z_lo = edge(z, max(z * 0.5, 1e-3)) if ll_of(top, max(z * 0.5, 1e-3))[0] < ll - 0.5 else max(z * 0.5, 1e-3)
    z_hi = edge(z, z * 2.) if ll_of(top, z * 2.)[0] < ll - 0.5 else z * 2.
    if one > ll:
        return dict(top=top, z=np.inf, z_lo=np.nan, z_hi=np.nan, s=s, loglike=one, loglike_one_variant=one)
    return dict(top=top, z=z, z_lo=z_lo, z_hi=z_hi, s=s, loglike=ll, loglike_one_variant=one)


F_GRID = np.logspace(-4, np.log10(0.5), 60)


def infer_mixture(obs_a, obs_b, ref_a, ref_b, sigma: float = 0.1, threshold: float = 6.2, width: float = 0.3,
                  f_grid: np.ndarray = F_GRID) -> dict:
    """alternative to an interface: the minor variant as thin lamellae through the whole probed depth, volume fraction
    f (all its spots reduced by f, independent of the energy, instead of exp(-a z) for a buried variant).
    Returns major ('A' or 'B'), f, loglike"""
    obs = np.r_[obs_a, obs_b]
    best = None
    for major in ('A', 'B'):
        for f in f_grid:
            fa, fb = (1 - f, f) if major == 'A' else (f, 1 - f)
            pred = np.r_[ref_a + np.log(fa), ref_b + np.log(fb)]
            ll, s = _profile(obs, pred, sigma, threshold, width)
            if best is None or ll > best[2]:
                best = (major, float(f), ll, s)
    return dict(major=best[0], f=best[1], loglike=best[2], s=best[3])


def fit_plane(u, v, z, top, z_max: float = 100., tilt: float = TILT, start=None) -> dict:
    """plane (g_u, g_v, c) of the boundary from the interface depths z of map points (u, v) (finite z < z_max: points
    of the band) and the variant at their surface (A: f0 > 0). Robust least squares on z"""
    from scipy.optimize import least_squares
    u, v, z = (np.asarray(x, float) for x in (u, v, z))
    top = np.asarray(top)
    m = np.isfinite(z) & (z < z_max)
    if m.sum() < 3:
        return dict(plane=None, nb=int(m.sum()))
    t = np.tan(tilt * DEG)

    def res(p):
        zi, tp = interface(u[m], v[m], p, tilt)
        zi = np.where(np.isfinite(zi), zi, 3 * z_max)
        return np.r_[zi - z[m], 20. * (tp != top[m])]

    best = None
    for dip in ((start,) if start is not None else (20., 45., 60., 75.)):
        for strike in (0., 45., 90., 135.):
            for sign in (1, -1):
                g = np.tan(dip * DEG) * sign
                p0 = np.array([-g * np.sin(strike * DEG), g * np.cos(strike * DEG), 0.])
                p0[2] = np.median(z[m] * (1 - p0[0] / t) - p0[0] * u[m] - p0[1] * v[m])
                r = least_squares(res, p0, loss='soft_l1', f_scale=2.)
                if best is None or r.cost < best.cost:
                    best = r
    p = best.x
    dip, strike = plane_angles(p)
    return dict(plane=p.tolist(), dip=dip, strike=strike, nb=int(m.sum()),
                rms=float(np.sqrt(np.mean(best.fun[:m.sum()] ** 2))))
