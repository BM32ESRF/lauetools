# -*- coding: utf-8 -*-
r"""
Intensities of the Laue spots of crystals with several elements (BM32 white beam), e.g. Ni2MnGa 5M martensite.

Same model as LaueTools.spotintensity (one element) and LaueTools.Daxm.intensity_depth, for a grain occupying the depths
[z1, z2] (micron, below the surface inclined by tilt = 40 deg on the beam):

    I = sum over the harmonics n (n hkl at n E <= emax) of
        S(E_n) |F(n hkl)|^2 lambda_n^4 / sin^2(theta) x P x exp(-a z1) (1 - exp(-a (z2 - z1))) / (a sin(tilt))
    a = mu(E_n) (1 / sin(tilt) + 1 / cos(exit))       path in (along the beam) + path out, per unit depth

S(E): BM32 spectrum x detector (EIGER 4M CdTe) x air of spotintensity.log_spectrum(). F: atoms of the cell (Cromer-Mann
form factors, isotropic Debye-Waller), no anomalous scattering (f' dips at the absorption edges neglected), kinematic
(no extinction). mu: linear attenuation of the compound from the tables of LaueTools/Daxm/material/data; elements without
table (Mn, Ga) from their neighbour (Fe, Ge) with their own K edge (power law of each side of the edge of the neighbour,
x (Z / Z_neighbour)^4 A_neighbour / A: about 10 % error, edge energies exact).

Ni2MnGa: ni2mnga_5m_atoms() builds the 40 atoms of the 5M cell of LaueTools (NiMnGa_5M_exp: a = 4.26, b = 5.6266,
c = 21.171 A, beta = 90.3 deg; a // [110] cubic, b // [001] cubic, c = 5 x [1-10] cubic / 2) from the L2_1 austenite
with a sinusoidal shuffle of the (110) planes along a (modulation 2/5 c* of the basic cell, amplitude 0.3 A by default).
The main reflections (l multiple of 5) do not depend on the modulation, the satellites do.

Lauetools project
"""
import itertools
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from LaueTools import spotintensity as SI
from LaueTools import grain_stacking as GS

DEG = np.pi / 180.
CST_ENERGYKEV = 12.398419843320026
TILT = 40.
NA = 6.02214076e23

# Cromer-Mann coefficients (a1, b1, a2, b2, a3, b3, a4, b4, c), International Tables C, Table 6.1.1.4
CROMER_MANN = {'Ni': (12.8376, 3.87850, 7.29200, 0.256500, 4.44380, 12.1763, 2.38000, 66.3421, 1.03410),
               'Mn': (11.2819, 5.34090, 7.35730, 0.343200, 3.01930, 17.8674, 2.24410, 83.7543, 1.08960),
               'Ga': (15.2354, 3.06690, 6.70060, 0.241200, 4.35910, 10.7805, 2.96230, 61.4135, 1.71890),
               'Fe': (11.7695, 4.76110, 7.35730, 0.307200, 3.52220, 15.3535, 2.30450, 76.8805, 1.03690),
               'Ge': (16.0816, 2.85090, 6.37470, 0.251600, 3.70680, 11.4468, 3.68300, 54.7625, 2.13130),
               'Cu': (13.3380, 3.58280, 7.16760, 0.247000, 5.61580, 11.3966, 1.67350, 64.8126, 1.19100)}
B_ISO = {'Ni': 0.45, 'Mn': 0.45, 'Ga': 0.55, 'Fe': 0.35, 'Ge': 0.60, 'Cu': 0.55}     # A^2
ATOMIC = {'Ni': (28, 58.693), 'Mn': (25, 54.938), 'Ga': (31, 69.723), 'Fe': (26, 55.845), 'Ge': (32, 72.630),
          'Cu': (29, 63.546)}
K_EDGE = {'Ni': 8.3328, 'Mn': 6.5390, 'Ga': 10.3671, 'Fe': 7.1120, 'Ge': 11.1031, 'Cu': 8.9789}   # keV
PROXY = {'Mn': 'Fe', 'Ga': 'Ge'}


# --- absorption -----------------------------------------------------------------------------------------------------
def _table(element: str) -> Tuple[np.ndarray, np.ndarray]:
    """energy (keV), mass attenuation (cm2/g) of LaueTools/Daxm/material/data/<element>.txt"""
    import os
    import LaueTools.Daxm.material.absorption as ABS
    d = np.loadtxt(os.path.join(ABS.__path__, 'data', element + '.txt'))
    return d[:, 0], d[:, 1]


def _side_law(E, mu, lo, hi):
    """power law (log-log linear fit) of the table between lo and hi keV"""
    s = (E > lo) & (E < hi)
    p = np.polyfit(np.log(E[s]), np.log(mu[s]), 1)
    return lambda e: np.exp(np.polyval(p, np.log(e)))


def mass_attenuation(element: str, energy) -> np.ndarray:
    """mass attenuation coefficient (cm2/g) of an element at energy (keV, 5 - 30 keV)"""
    energy = np.atleast_1d(np.asarray(energy, float))
    if element not in PROXY:
        E, mu = _table(element)
        return np.exp(np.interp(np.log(energy), np.log(E), np.log(mu)))
    p = PROXY[element]
    E, mu = _table(p)
    ep, et = K_EDGE[p], K_EDGE[element]
    below = _side_law(E, mu, 0.55 * ep, 0.99 * ep)
    above = _side_law(E, mu, 1.01 * ep, 2.5 * ep)
    (zt, at), (zp, ap) = ATOMIC[element], ATOMIC[p]
    scale = (zt / zp) ** 4 * ap / at
    return scale * np.where(energy < et, below(energy), above(energy))


def density(atoms: Sequence[Tuple[str, np.ndarray]], lattice: Sequence[float]) -> float:
    """g/cm3 of the cell"""
    return sum(ATOMIC[el][1] for el, _ in atoms) / NA / (cell_volume(lattice) * 1e-24)


def cell_volume(lattice: Sequence[float]) -> float:
    """volume of the cell of lattice parameters (a, b, c in Angstrom, alpha, beta, gamma in deg), Angstrom**3"""
    a, b, c = lattice[:3]
    ca, cb, cg = np.cos(np.asarray(lattice[3:], float) * DEG)
    return float(a * b * c * np.sqrt(1 - ca ** 2 - cb ** 2 - cg ** 2 + 2 * ca * cb * cg))


def attenuation(atoms: Sequence[Tuple[str, np.ndarray]], lattice: Sequence[float], energy) -> np.ndarray:
    """linear attenuation coefficient (1/micron) of the crystal (atoms of the cell) at energy (keV)"""
    els = [el for el, _ in atoms]
    mass = sum(ATOMIC[el][1] for el in els)
    mu_rho = sum(els.count(el) * ATOMIC[el][1] / mass * mass_attenuation(el, energy) for el in set(els))
    return mu_rho * density(atoms, lattice) * 1e-4


# --- structures -----------------------------------------------------------------------------------------------------
def ni2mnga_5m_atoms(lattice: Sequence[float] = (4.26, 5.6266, 21.171, 90, 90.3, 90), amplitude: float = 0.30,
                     periods: int = 2) -> List[Tuple[str, np.ndarray]]:
    """40 atoms (element, fractional position) of the 5M cell from L2_1 Ni2MnGa (Mn 000, Ga 1/2 1/2 1/2, Ni 1/4 1/4 1/4
    and 3/4 3/4 3/4 of the cubic cell). Cell vectors in cubic units: a = [1/2 1/2 0], b = [0 0 1], c = 5 [1/2 -1/2 0].
    Shuffle: dx = amplitude (A) / a x sin(2 pi periods z) along a (z: fractional coordinate along c)"""
    cub = [('Mn', (0, 0, 0)), ('Ga', (.5, .5, .5)), ('Ni', (.25, .25, .25)), ('Ni', (.75, .75, .75))]
    fcc = [(0, 0, 0), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)]
    M = np.array([[.5, .5, 0], [0, 0, 1], [2.5, -2.5, 0]]).T          # columns: a, b, c in cubic units
    Minv = np.linalg.inv(M)
    atoms = {}
    for el, p in cub:
        for t in fcc:
            for n in itertools.product(range(-3, 4), repeat=3):
                f = np.round(Minv @ (np.add(p, t) + n), 6) % 1.
                atoms[tuple(np.round(f, 5) % 1.)] = el
    out = []
    for f, el in sorted(atoms.items()):
        f = np.array(f)
        f[0] = (f[0] + amplitude / lattice[0] * np.sin(2 * np.pi * periods * f[2])) % 1.
        out.append((el, f))
    if len(out) != 40:
        raise RuntimeError('%d atoms in the 5M cell (40 expected)' % len(out))
    return out


def structure_factor2(hkl: np.ndarray, s: np.ndarray, atoms: Sequence[Tuple[str, np.ndarray]]) -> np.ndarray:
    """|F|^2 (electrons^2, Debye-Waller included) of reflections hkl (n, 3); s = sin(theta) / lambda (n,)"""
    hkl = np.asarray(hkl, float)
    s2 = np.asarray(s, float) ** 2
    F = np.zeros(len(hkl), complex)
    for el in sorted(set(el for el, _ in atoms)):
        p = CROMER_MANN[el]
        f = (sum(p[2 * k] * np.exp(-p[2 * k + 1] * s2) for k in range(4)) + p[8]) * np.exp(-B_ISO[el] * s2)
        pos = np.array([x for e, x in atoms if e == el])
        F += f * np.exp(2j * np.pi * (hkl @ pos.T)).sum(axis=1)
    return np.abs(F) ** 2


# --- intensities ----------------------------------------------------------------------------------------------------
def log_absorbed(a, z1, z2, tilt: float = TILT):
    """ln of int_{z1}^{z2} exp(-a z) dz / sin(tilt) (z2 = inf allowed)"""
    a = np.asarray(a, float)
    t = np.maximum(np.asarray(z2, float) - np.asarray(z1, float), 1e-6)
    return -a * z1 + np.log(-np.expm1(-a * t)) - np.log(a * np.sin(tilt * DEG))


def log_spectrum(energy, spectrum: Optional[Tuple[Sequence[float], Sequence[float]]] = None) -> np.ndarray:
    """ln S(E): spectrum = (knots keV, ln S at the knots), piecewise linear; None: spotintensity.log_spectrum (BM32,
    calibrated on Zr grains)"""
    if spectrum is None:
        return SI.log_spectrum(energy)
    return np.interp(energy, spectrum[0], spectrum[1])


def spot_terms(hkl, energy, twotheta, chi, atoms, lattice, emax: float = 27., tilt: float = TILT) -> dict:
    """terms of the intensities of the spots (prime hkl at energy keV, angles deg) which depend neither on the depth nor
    on the spectrum: per harmonic h (n hkl, n E <= emax): spot index, energy, ln(|F|^2 lambda^4 / sin^2 theta P),
    a (1/micron)"""
    hkl, energy = np.asarray(hkl, float), np.asarray(energy, float)
    theta = np.asarray(twotheta, float) / 2 * DEG
    pol = np.clip(1 - (np.sin(2 * theta) * np.sin(np.asarray(chi, float) * DEG)) ** 2, 1e-3, None)
    cosout = GS.exit_cosine(twotheta, chi, tilt)
    G = 1 / np.sin(tilt * DEG) + 1 / np.clip(cosout, 0.05, None)
    spot, rest, a, En = [], [], [], []
    for n in range(1, int(emax / max(energy.min(), 1e-3)) + 2):
        E = n * energy
        ok = E <= emax
        if not ok.any():
            break
        lam = CST_ENERGYKEV / E[ok]
        f2 = structure_factor2(n * hkl[ok], np.sin(theta[ok]) / lam, atoms)
        with np.errstate(divide='ignore'):
            b = np.log(f2) + 4 * np.log(lam) - 2 * np.log(np.sin(theta[ok])) + np.log(pol[ok])
        keep = np.isfinite(b) & (f2 > 1e-6 * max(f2.max(), 1e-30))
        spot.append(np.nonzero(ok)[0][keep])
        rest.append(b[keep])
        En.append(E[ok][keep])
        a.append((G[ok] * attenuation(atoms, lattice, E[ok]))[keep])
    return dict(spot=np.concatenate(spot), rest=np.concatenate(rest), E=np.concatenate(En), a=np.concatenate(a),
                nb=len(energy), visible=cosout > 0.02)


def log_intensity(terms: dict, z1, z2, spectrum=None, tilt: float = TILT) -> np.ndarray:
    """ln I of each spot (arbitrary common scale) for a grain from depth z1 to z2 (micron; scalars or per spot).
    -inf: no harmonic with F != 0, or exit below the surface"""
    sp = terms['spot']
    z1 = np.broadcast_to(np.asarray(z1, float), (terms['nb'],))[sp]
    z2 = np.broadcast_to(np.asarray(z2, float), (terms['nb'],))[sp]
    lh = terms['rest'] + log_spectrum(terms['E'], spectrum) + log_absorbed(terms['a'], z1, z2, tilt)
    out = np.full(terms['nb'], -np.inf)
    np.logaddexp.at(out, sp, lh)
    return np.where(terms['visible'], out, -np.inf)


KNOTS = (5., 6., 7., 8., 8.3, 8.4, 9., 10., 10.3, 10.4, 11., 12., 13., 14., 15., 16., 17., 18., 19., 20., 21., 22.,
         23., 24., 25., 26., 27.)   # denser at the Ni (8.33) and Ga (10.37) K edges: anomalous dips of |F|^2


def calibrate_spectrum(terms_list: Sequence[dict], observed: Sequence[np.ndarray], z1=0., z2=np.inf,
                       knots: Sequence[float] = KNOTS, smooth: float = 1., huber: float = 0.5) -> dict:
    """ln S at knots (piecewise linear) fitted to the measured ln I of patterns of known depths (e.g. bulk single
    crystal: z1 = 0, z2 = inf), each pattern with its own free scale. The fitted S(E) also absorbs the mean anomalous
    dips at the edges and errors of the detector efficiency. smooth: weight of the second differences.
    Returns {'spectrum': (knots, ln S), 'residual_std', 'cost'}"""
    from scipy.optimize import least_squares
    knots = np.asarray(knots, float)
    x0 = log_spectrum(knots)

    def resid(x):
        out = []
        sp = (knots, x)
        for t, y in zip(terms_list, observed):
            m = log_intensity(t, z1, z2, sp)
            ok = np.isfinite(m) & np.isfinite(y)
            r = y[ok] - m[ok]
            out.append(r - np.median(r))
        d2 = np.diff(x, 2) * smooth
        return np.concatenate(out + [d2])

    r = least_squares(resid, x0, loss='huber', f_scale=huber)
    x = r.x - r.x.max()
    res = resid(r.x)[:-(len(knots) - 2)]
    return dict(spectrum=(knots.tolist(), x.tolist()), residual_std=float(1.4826 * np.median(np.abs(res))),
                cost=float(r.cost))
