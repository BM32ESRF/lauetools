# -*- coding: utf-8 -*-
r"""
Intensities of the spots of a simulated Laue pattern (BM32 white beam), for any unit cell.

Same model as LaueTools.Daxm.intensity_depth (notebook notebooks/x_daxm/5_intensity_depth), for a grain from z1 to z2
(micron, depths below the surface inclined by 40 deg on the beam):

    I = sum over the harmonics of S(E) |F|^2 lambda^4 / sin^2(theta) x P x int_{z1}^{z2} exp(-G mu(E) z) dz / sin(tilt)

S(E): BM32 spectrum x detector x air, as calibrated there on 73580 spots of 1293 Zr grains (a Zr/Cr sample, EIGER 4M;
ln I reproduced within 0.30), without the anomalous dip of the Zr K edge.

The atoms of an unknown cell are not known: random_structure() puts atoms of one element at random in the cell, at the
density of the element, with the symmetry of the lattice (one atom per primitive cell for small cells: fcc and bcc metals,
diamond structure are then exact). |F|^2 of large cells is statistically right, not spot by spot.

Check on 60 measured Cu patterns (another sample and beamtime, about 43 spots each): Spearman correlation of the measured
and model intensities 0.98, ln I within 0.45 (robust std, depths 0 to 5 micron); same detection limit function.

Lauetools project
"""
import itertools
from typing import Sequence

import numpy as np

from LaueTools import grain_stacking as GS

DEG = np.pi / 180.
CST_ENERGYKEV = 12.398419843320026
TILT = 40.
# ln S(E) (arbitrary origin) of Daxm.intensity_depth.calibrate(), knots of the Zr K edge (17.6 to 18.4 keV) left out
SPECTRUM_E = (5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16., 17., 19., 20., 21., 22., 23., 24., 25., 27.)
SPECTRUM_LN = (-7.663, -6.125, -4.587, -3.062, -1.570, -0.160, 0.808, 1.365, 1.671, 1.889, 2.107, 2.239, 2.319, 3.062,
               3.243, 3.319, 3.313, 3.193, 3.066, 2.711, 1.839)
DEPTHS = (0., 5.)                       # micron. Best of a few depths on Cu patterns (measured ln I within 0.45)
RESIDUAL_STD = 0.45                     # std of ln I measured - ln I model (Cu, 60 patterns; 0.30 for the Zr grains)
DETECTION_LIMIT = 0.002                 # detection limit / brightest spot (same Cu patterns)
DETECTION_WIDTH = 0.5                   # width (ln I) of the detection threshold
B_ISO = {'Zr': 0.55, 'Ti': 0.50, 'Cr': 0.25, 'Fe': 0.35, 'Ni': 0.37, 'Cu': 0.55, 'Al': 0.85, 'Si': 0.50, 'Ge': 0.60}
ELEMENTS = ('Cu', 'Ni', 'Fe', 'Cr', 'Al', 'Si', 'Ge', 'Zr')
VOLUME = {'Cu': 11.8, 'Ni': 10.9, 'Fe': 11.8, 'Cr': 12.0, 'Al': 16.6, 'Si': 20.0, 'Ge': 22.6, 'Zr': 23.3}   # A^3 per atom


def log_spectrum(energy) -> np.ndarray:
    """ln S(E) of BM32 (spectrum x detector x air), E in keV"""
    return np.interp(energy, SPECTRUM_E, SPECTRUM_LN)


def lattice_symmetry(lattice: Sequence[float], tol: float = 1e-3) -> np.ndarray:
    """integer matrices (n, 3, 3) of the point group of the lattice [a, b, c, alpha, beta, gamma] (coefficients -1, 0, 1)"""
    a = np.asarray(lattice[:3], float)
    ca, cb, cg = np.cos(np.asarray(lattice[3:], float) * DEG)
    G = np.outer(a, a) * np.array([[1, cg, cb], [cg, 1, ca], [cb, ca, 1]])
    W = np.array(list(itertools.product((-1, 0, 1), repeat=9))).reshape(-1, 3, 3)
    W = W[np.abs(np.abs(np.linalg.det(W)) - 1) < 1e-6]
    d = np.abs(np.einsum('nki,kl,nlj->nij', W, G, W) - G).max(axis=(1, 2))
    return W[d < tol * G.max()]


def random_structure(lattice: Sequence[float], volume: float, element: str = 'Cu', extinction: str = 'no',
                     seed: int = 0) -> np.ndarray:
    """fractional positions (n, 3) in the conventional cell of the atoms of a primitive cell of this volume (A^3), random,
    with the symmetry of the lattice. One atom: at the origin. extinction 'dia': second atom at 1/4 1/4 1/4"""
    nb = max(1, int(round(volume / VOLUME[element] / (2 if extinction == 'dia' else 1))))
    pos = np.zeros((1, 3))
    if nb > 1:
        rng = np.random.default_rng(seed)
        W = lattice_symmetry(lattice)
        while len(pos) < nb:
            x = rng.random(3)
            if len(pos) + len(W) > 1.3 * nb + 2:            # general position too large: special position of 2 atoms
                orbit = np.array([x, -x])
            else:
                orbit = np.unique(np.round((W @ x) % 1., 6), axis=0)
            pos = np.concatenate([pos, orbit])
    if extinction == 'dia':
        pos = np.concatenate([pos, pos + 0.25])
    return pos


def structure_factor2(hkl: np.ndarray, s: np.ndarray, positions: np.ndarray, element: str) -> np.ndarray:
    """|F|^2 (electrons^2, Debye-Waller factor included) of identical atoms; s = sin(theta) / lambda"""
    from LaueTools.Daxm.intensity_depth import CROMER_MANN
    p = CROMER_MANN[element]
    f = sum(p[2 * k] * np.exp(-p[2 * k + 1] * s ** 2) for k in range(4)) + p[8]
    phase = np.zeros(len(hkl), complex)
    for k in range(0, len(hkl), 2000):
        phase[k:k + 2000] = np.exp(2j * np.pi * (hkl[k:k + 2000] @ positions.T)).sum(axis=1)
    return np.abs(phase) ** 2 * (f * np.exp(-B_ISO.get(element, 0.5) * s ** 2)) ** 2


def log_intensity(hkl: np.ndarray, energy: np.ndarray, twotheta: np.ndarray, chi: np.ndarray, positions: np.ndarray,
                  element: str, depths: Sequence[float] = DEPTHS, tilt: float = TILT, block: float = 0.,
                  volume: float = 0.) -> np.ndarray:
    """ln of the intensity (arbitrary scale) of reflections hkl (with their harmonic order) at energy (keV), angles in deg.
    -inf: extinct, or hidden by the surface of the sample
    block (micron), volume (A^3) of the cell of positions: primary extinction tanh(A) / A, A = r_e lambda |F| block /
    (volume sin(theta)). No extinction was seen on the Cu patterns (scatter the same for 0 to 1 micron, larger above)"""
    theta = np.asarray(twotheta, float) / 2 * DEG
    energy = np.asarray(energy, float)
    lam = CST_ENERGYKEV / energy
    f2 = structure_factor2(np.asarray(hkl, float), np.sin(theta) / lam, positions, element)
    pol = np.clip(1 - (np.sin(2 * theta) * np.sin(np.asarray(chi, float) * DEG)) ** 2, 1e-3, None)
    cosout = GS.exit_cosine(twotheta, chi, tilt)
    sa = np.sin(tilt * DEG)
    a = (1 / sa + 1 / np.clip(cosout, 0.05, None)) * GS.attenuation_coefficient(element, energy)
    z1, t = float(depths[0]), max(float(depths[1]) - float(depths[0]), 0.05)
    absorbed = -a * z1 + np.log(-np.expm1(-a * t)) - np.log(a * sa)
    with np.errstate(divide='ignore'):
        out = log_spectrum(energy) + np.log(f2) + 4 * np.log(lam) - 2 * np.log(np.sin(theta)) + np.log(pol) + absorbed
    if block > 0 and volume > 0:
        a = np.maximum(2.818e-5 * lam * np.sqrt(f2) * block * 1e4 / (volume * np.sin(theta)), 1e-9)
        out = out + np.log(np.tanh(a) / a)
    return np.where(cosout > 0.02, out, -np.inf) if len(out) else out


def detection_probability(logi: np.ndarray, log_threshold: float, width: float = DETECTION_WIDTH) -> np.ndarray:
    """probability that spots of ln intensity logi are found by the peak search (as Daxm.intensity_depth)"""
    from scipy.special import ndtr
    return ndtr((np.asarray(logi) - log_threshold) / width)
