# -*- coding: utf-8 -*-
"""
Training data for the hkl neighbourhood classifier: randomized multi-grain Laue patterns (numpy only, multiprocessing)

Each simulated pattern (n grains of uniformly random orientations + spurious spots) is perturbed as an experiment:
true detector calibration != nominal calibration used for the analysis, pixel noise, lattice strain, missing spots,
random energy band. Every (or a random subset of the) spot(s) of the pattern gives a training sample:

- sparse neighbourhood (rho, phi of the K nearest spots), detector visibility mask (bit-packed)
- conditioning: 2theta, chi of the spot, Emin, Emax
- labels: hkl class (families.other for spurious / unknown spots), in-plane angle psi, and for each neighbour
  whether it belongs to the same grain as the query spot

Command line::

    python -m LaueTools.hklclassifier.simulation --material Zr --out Zr_train.h5 --npatterns 20000 --workers 32 \
        --calib 100,1076,1178,0.4,0.4 --detector EIGER_4MCdTe
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from LaueTools import CrystalParameters as CP
from LaueTools import LaueGeometry as LTGeo
from LaueTools import dict_LaueTools as DictLT
from LaueTools import lauecore as LT

from .neighbourhood import (DEFAULT_CALIB, DEFAULT_CCDLABEL, DetectorGeometry, NeighbourhoodConfig, encode_pattern,
                            parse_calib, select_queries)
from .symmetry import HKLFamilies, count_classes, primitive


@dataclass
class DetectionConfig:
    """spot detection model 'intensity': a Laue spot of primitive direction p collects the harmonics n p in the band,
    I = sum_n |F(n p)|^2 exp(-b |n G_p|^2) S(E_n),  S(E) = sigmoid((E - e_low) / w_low) * (abs_factor if E > abs_edge)
    and is detected with probability 1 - exp(-I * scale), scale = exp(log_scale) * grain factor * spot factor.
    Default ranges: fit on a Zr (+ Cr) map (sCMOS, 5-27 keV): log_scale 0.27, b 0.30 A^2,
    abs_factor 0.41 above the Zr K edge, e_low 11.8 keV, w_low 0.75 keV"""
    log_scale: Tuple[float, float] = (-0.7, 1.3)    # per pattern
    grain_sigma: float = 0.8                        # lognormal sigma of the per-grain scale (grain volume)
    spot_sigma: float = 0.3                         # lognormal sigma of the per-spot scale
    b: Tuple[float, float] = (0.2, 0.4)             # A^2, Debye-Waller-like attenuation with 1/d
    abs_edge: Optional[float] = None                # keV, absorption edge of the sample (default: table ABS_EDGES)
    abs_factor: Tuple[float, float] = (0.3, 0.55)   # intensity factor above the edge
    e_low: Tuple[float, float] = (9., 13.)          # keV, soft low energy cut-off of the effective spectrum
    w_low: Tuple[float, float] = (0.5, 1.2)

    def to_dict(self):
        return asdict(self)


# K absorption edges (keV) and atomic positions (fractional) for the structure factor of single element structures
ABS_EDGES = {'Zr': 17.998, 'Nb': 18.986, 'Mo': 20.000, 'Ag': 25.514, 'Ge': 11.103, 'Cu': 8.979, 'Ni': 8.333,
             'Fe': 7.112, 'Cr': 5.989, 'Ti': 4.966, 'Ta': 9.881, 'W': 10.207}     # (Ta, W: L3 edges)
_HCP = ((1 / 3., 2 / 3., 0.25), (2 / 3., 1 / 3., 0.75))
ATOMS = {'Zr': _HCP, 'Ti': _HCP, 'Mg': _HCP, 'Zn': _HCP, 'Co_hcp': _HCP, 'Hf': _HCP}


def structure_factor2(key_material: str, hkl: np.ndarray, extinction=None) -> np.ndarray:
    """|F|^2 (single element, atomic form factor = 1) of hkl (..., 3): from ATOMS if the material is tabulated,
    else 1 for the reflections allowed by the LaueTools extinction rule of the material"""
    hkl = np.asarray(hkl)
    if key_material in ATOMS:
        pos = np.array(ATOMS[key_material])
        ph = 2 * np.pi * hkl @ pos.T
        return np.abs(np.exp(1j * ph).sum(-1)) ** 2
    if extinction in (None, 'no', 'None', 'none', False):
        return np.ones(hkl.shape[:-1])
    flat = hkl.reshape(-1, 3)
    allowed = CP.ApplyExtinctionrules(flat, extinction)
    keys = set(map(tuple, np.asarray(allowed).reshape(-1, 3).tolist()))
    return np.array([tuple(h) in keys for h in flat.tolist()], float).reshape(hkl.shape[:-1])


def spot_intensity(key_material, hkl, energy, B0, emin, emax, extinction=None, b=0.3, abs_edge=None,
                   abs_factor=0.41, e_low=11.8, w_low=0.75, n_max=30) -> np.ndarray:
    """relative intensity of Laue spots (hkl, energy of a harmonic in the band, B0 reciprocal lattice in 1/A):
    sum over the harmonics in [emin, emax] (see DetectionConfig)"""
    hkl = np.asarray(hkl, np.int64)
    if len(hkl) == 0:
        return np.zeros(0)
    g = np.gcd.reduce(np.abs(hkl), axis=1).clip(min=1)
    p = hkl // g[:, None]
    e1 = np.asarray(energy, float) / g
    q1 = np.linalg.norm(np.asarray(B0) @ p.T, axis=0)
    n = np.arange(1, n_max + 1)
    en = e1[:, None] * n
    inband = (en >= emin) & (en <= emax)
    f2 = structure_factor2(key_material, p[:, None, :] * n[None, :, None], extinction)
    s = 1. / (1. + np.exp(-np.clip((en - e_low) / w_low, -50, 50)))
    if abs_edge is not None:
        s = s * np.where(en > abs_edge, abs_factor, 1.)
    return (f2 * np.exp(-b * (q1[:, None] * n) ** 2) * s * inband).sum(1)


@dataclass
class SimulationConfig:
    """randomization of the simulated training patterns (uniform sampling in the [min, max] ranges)"""
    key_material: str = 'Zr'
    n_grains: Tuple[int, int] = (1, 8)
    emin: Tuple[float, float] = (4., 8.)            # keV
    emax: Tuple[float, float] = (21., 27.)          # keV (21: weak, 27: strong signal)
    calib_sigma: Sequence[float] = (0.3, 3., 3., 0.05, 0.05)    # gaussian errors on dd, xcen, ycen, xbet, xgam
    pixel_noise: Tuple[float, float] = (0.1, 0.6)   # pixel, gaussian sigma of spot positions
    strain: float = 3e-3                            # gaussian sigma of relative change of a, b, c
    # None: lattice parameters of the material, else 6 (min, max) of a, b, c (A), alpha, beta, gamma (deg), uniform
    # random per pattern (+ strain); parameters equal in the material with equal ranges keep equal (symmetry)
    lattice_range: Optional[Sequence[Sequence[float]]] = None
    dropout: Tuple[float, float] = (0.0, 0.3)       # fraction of missing spots (in addition to the detection model)
    spurious: Tuple[float, float] = (0.0, 0.1)      # number of spurious spots / number of spots
    max_queries: int = 256                          # max number of query spots per pattern (random subset)
    clutter_material: Optional[str] = None          # second phase (e.g. 'Cr'): its spots are labelled 'other'
    clutter_grains: Tuple[int, int] = (0, 0)        # number of grains of the second phase
    detection: Optional[DetectionConfig] = None     # None: all spots (only random dropout), else intensity model

    def to_dict(self):
        return asdict(self)


def _material_dict(key_material: str, dictmaterials=None) -> dict:
    dm = dictmaterials if dictmaterials is not None else DictLT.dict_Materials
    return {key_material: list(dm[key_material])}


def random_lattice(rng: np.random.Generator, lattice, lattice_range=None) -> np.ndarray:
    """lattice parameters [a, b, c, alpha, beta, gamma] drawn uniformly in lattice_range (6 (min, max), None: the
    nominal lattice). Parameters equal in the nominal lattice (a = b, alpha = beta = gamma...) with the same range
    get the same random value: the symmetry of the material is kept"""
    lat = np.array(lattice, float)
    if lattice_range is None:
        return lat
    rg = np.asarray(lattice_range, float).reshape(6, 2)
    out = lat.copy()
    drawn = {}
    for k in range(6):
        lo, hi = sorted(rg[k])
        if hi - lo <= 0:
            out[k] = lo
            continue
        key = (k // 3, round(lat[k], 6), round(lo, 6), round(hi, 6))   # lengths and angles separately
        if key not in drawn:
            drawn[key] = rng.uniform(lo, hi)
        out[k] = drawn[key]
    return out


def simulate_grain(key_material, U, emin, emax, geometry: DetectorGeometry, calib=None, dictmaterials=None,
                   return_energy=False):
    """2theta, chi, hkl, posx, posy (, energy) of the spots of one grain falling on the detector frame"""
    calib = geometry.calib if calib is None else calib
    dm = dictmaterials if dictmaterials is not None else DictLT.dict_Materials
    grain = CP.Prepare_Grain(key_material, U, dictmaterials=dm)
    tth, chi, hkl, x, y, en = LT.SimulateLaue_full_np(grain, emin, emax, list(calib), pixelsize=geometry.pixelsize,
                                                      dim=geometry.framedim, detectordiameter=10 * geometry.pixelsize * max(geometry.framedim),
                                                      removeharmonics=1, kf_direction=geometry.kf_direction,
                                                      dictmaterials=dm)
    ok = geometry.on_detector_xy(x, y)
    out = (tth[ok], chi[ok], np.asarray(hkl)[ok].astype(np.int64), x[ok], y[ok])
    return out + (np.asarray(en)[ok],) if return_energy else out


def _detected(rng, key, dm, hkl, energy, emin, emax, det: DetectionConfig, par: dict) -> np.ndarray:
    """random detection of the spots of one grain with the intensity model (par: per-pattern parameters)"""
    lat = dm[key][1]
    B0 = CP.calc_B_RR(lat)
    I = spot_intensity(key, hkl, energy, B0, emin, emax, dm[key][2], par['b'], par['abs_edge'], par['abs_factor'],
                       par['e_low'], par['w_low'])
    scale = np.exp(par['log_scale'] + det.grain_sigma * rng.normal() + det.spot_sigma * rng.normal(size=len(I)))
    return rng.random(len(I)) < 1. - np.exp(-I * scale)


def simulate_pattern(rng: np.random.Generator, scfg: SimulationConfig, geometry: DetectorGeometry,
                     dictmaterials=None) -> dict:
    """one randomized multi-grain pattern as it would be measured and analysed with the nominal geometry

    :return: dict 'tth', 'chi' (analysed with nominal calibration), 'hkl' (primitive, 0 0 0 for spurious and
             second phase spots), 'grain' (-1 for spurious, >= n_grains for second phase grains),
             'U' (n_grains, 3, 3) of the main phase only, 'emin', 'emax'
    """
    key = scfg.key_material
    dm = _material_dict(key, dictmaterials)
    lat = random_lattice(rng, dm[key][1], scfg.lattice_range)
    lat[:3] *= 1 + rng.normal(0, scfg.strain, 3)
    dm_strained = {key: [key, lat.tolist(), dm[key][2]]}

    calib_true = np.array(geometry.calib, float) + rng.normal(0, 1, 5) * np.array(scfg.calib_sigma)
    emin, emax = rng.uniform(*scfg.emin), rng.uniform(*scfg.emax)
    n_grains = int(rng.integers(scfg.n_grains[0], scfg.n_grains[1] + 1))
    Us = Rotation.random(n_grains, random_state=int(rng.integers(2 ** 31))).as_matrix()

    det = scfg.detection
    if det is not None:
        par = {k: rng.uniform(*getattr(det, k)) for k in ('log_scale', 'b', 'abs_factor', 'e_low', 'w_low')}
        par['abs_edge'] = det.abs_edge if det.abs_edge is not None else ABS_EDGES.get(key)

    def keep_mask(mat, dmat, hkl, en):
        keep = rng.random(len(hkl)) >= rng.uniform(*scfg.dropout)
        if det is not None:
            keep &= _detected(rng, mat, dmat, hkl, en, emin, emax, det, par)
        return keep

    xs, ys, hkls, grains = [], [], [], []
    for g, U in enumerate(Us):
        _, _, hkl, x, y, en = simulate_grain(key, U, emin, emax, geometry, calib_true, dm_strained, return_energy=True)
        keep = keep_mask(key, dm_strained, hkl, en)
        xs.append(x[keep]); ys.append(y[keep]); hkls.append(primitive(hkl[keep])); grains.append(np.full(keep.sum(), g))
    if scfg.clutter_material:
        n_clut = int(rng.integers(scfg.clutter_grains[0], scfg.clutter_grains[1] + 1))
        dmc = _material_dict(scfg.clutter_material, dictmaterials)
        for c, U in enumerate(Rotation.random(max(n_clut, 1), random_state=int(rng.integers(2 ** 31))).as_matrix()[:n_clut]):
            _, _, hkl, x, y, en = simulate_grain(scfg.clutter_material, U, emin, emax, geometry, calib_true, dmc,
                                                 return_energy=True)
            keep = keep_mask(scfg.clutter_material, dmc, hkl, en)
            xs.append(x[keep]); ys.append(y[keep]); hkls.append(np.zeros((keep.sum(), 3), np.int64))
            grains.append(np.full(keep.sum(), n_grains + c))
    n = sum(len(x) for x in xs)
    n_spur = int(round(rng.uniform(*scfg.spurious) * n))
    nx, ny = geometry.size_xy
    xs.append(rng.uniform(0, nx, n_spur)); ys.append(rng.uniform(0, ny, n_spur))
    hkls.append(np.zeros((n_spur, 3), np.int64)); grains.append(np.full(n_spur, -1))

    x, y = np.concatenate(xs), np.concatenate(ys)
    sig = rng.uniform(*scfg.pixel_noise)
    x, y = x + rng.normal(0, sig, len(x)), y + rng.normal(0, sig, len(y))
    tth, chi = LTGeo.calc_uflab(x, y, list(geometry.calib), pixelsize=geometry.pixelsize,
                                kf_direction=geometry.kf_direction)[:2]
    return {'tth': np.asarray(tth, float), 'chi': np.asarray(chi, float), 'hkl': np.concatenate(hkls),
            'grain': np.concatenate(grains), 'U': Us, 'emin': emin, 'emax': emax, 'posx': x, 'posy': y}


def pattern_to_samples(pat: dict, families: HKLFamilies, ncfg: NeighbourhoodConfig, geometry: DetectorGeometry,
                       rng: np.random.Generator, max_queries: Optional[int] = None) -> dict:
    """training samples (sparse, compact) of the query spots of a simulated pattern"""
    qidx = select_queries(pat['tth'], pat['chi'], ncfg, geometry)     # neighbourhood (almost) fully on the detector
    if max_queries is not None and len(qidx) > max_queries:
        qidx = np.sort(rng.choice(qidx, max_queries, replace=False))
    if len(qidx) == 0:
        return None
    enc = encode_pattern(pat['tth'], pat['chi'], ncfg, geometry, qidx)
    grain_q = pat['grain'][qidx]
    label = np.full(len(qidx), families.other, np.int64)
    psi = np.full(len(qidx), np.nan, np.float32)
    for g, U in enumerate(pat['U']):
        sel = np.where(grain_q == g)[0]
        if len(sel):
            label[sel], psi[sel] = families.psi_labels(U, pat['hkl'][qidx[sel]], enc['e1'][sel], enc['e2'][sel])
    nb = enc['nb_idx']
    same = (nb >= 0) & (pat['grain'][np.clip(nb, 0, None)] == grain_q[:, None]) & (grain_q[:, None] >= 0)
    n_nb = (nb >= 0).sum(1)
    nq = len(qidx)
    return {'rho': enc['rho'].astype(np.float16), 'phi': enc['phi'].astype(np.float16),
            'n_nb': n_nb.astype(np.int16), 'same': np.packbits(same, axis=1),
            'mask': np.packbits(enc['mask'].reshape(nq, -1), axis=1),
            'cond': np.column_stack((enc['tth0'], enc['chi0'], np.full(nq, pat['emin']),
                                     np.full(nq, pat['emax']))).astype(np.float32),
            'label': label.astype(np.int16), 'psi': psi.astype(np.float32)}


# ---------------------------------------------------------------------------------------------- class table
def build_families(scfg: SimulationConfig, geometry: DetectorGeometry, n_patterns: int = 3000,
                   coverage: float = 0.97, max_classes: int = 400, laue_group: Optional[str] = None,
                   seed: int = 0, dictmaterials=None) -> Tuple[HKLFamilies, float]:
    """table of the most frequent hkl classes from single-grain simulations with random orientation and energy band"""
    rng = np.random.default_rng(seed)
    fam = HKLFamilies(scfg.key_material, laue_group, dictmaterials=_material_dict(scfg.key_material, dictmaterials))
    hkls = []
    for _ in range(n_patterns):
        U = Rotation.random(random_state=int(rng.integers(2 ** 31))).as_matrix()
        emin, emax = rng.uniform(*scfg.emin), rng.uniform(*scfg.emax)
        hkl, en = simulate_grain(scfg.key_material, U, emin, emax, geometry, dictmaterials=dictmaterials,
                                 return_energy=True)[2::3]
        if scfg.detection is not None:          # remove the extinct spots (all harmonics forbidden)
            hkl = hkl[spot_intensity(scfg.key_material, hkl, en, fam.B0, emin, emax, fam.extinction) > 0]
        hkls.append(hkl)
    cov = fam.build_from_counts(count_classes(fam, hkls), coverage, max_classes)
    return fam, cov


# ---------------------------------------------------------------------------------------------- dataset
_KEYS = ('rho', 'phi', 'n_nb', 'same', 'mask', 'cond', 'label', 'psi')


def _worker(args):
    seed, n_patterns, scfg, ncfg, geometry, families = args
    rng = np.random.default_rng(seed)
    out = {k: [] for k in _KEYS}
    for _ in range(n_patterns):
        pat = simulate_pattern(rng, scfg, geometry)
        if len(pat['tth']) < 3:
            continue
        s = pattern_to_samples(pat, families, ncfg, geometry, rng, scfg.max_queries)
        if s is None:
            continue
        for k in _KEYS:
            out[k].append(s[k])
    return {k: np.concatenate(v) for k, v in out.items()} if out['label'] else None


def _polled(results, timeout: float = 1.):
    """results of Pool.imap*, waiting with a timeout: the main thread wakes up regularly, so that its signal
    handlers (e.g. SIGTERM to stop a training job) run even if the signal was delivered to a pool thread"""
    while True:
        try:
            yield results.next(timeout)
        except mp.TimeoutError:
            continue
        except StopIteration:
            return


def generate_dataset(outfile: str, n_patterns: int, scfg: SimulationConfig, ncfg: NeighbourhoodConfig,
                     geometry: DetectorGeometry, families: HKLFamilies, n_workers: int = 8, seed: int = 1,
                     patterns_per_task: int = 50, verbose: int = 1) -> int:
    """simulate n_patterns patterns and write their samples in an HDF5 file. Returns the number of samples"""
    import h5py
    tasks = [(seed * 1_000_003 + i, min(patterns_per_task, n_patterns - i * patterns_per_task), scfg, ncfg,
              geometry, families) for i in range((n_patterns + patterns_per_task - 1) // patterns_per_task)]
    n_written, t0 = 0, time.time()
    with h5py.File(outfile, 'w') as f:
        f.attrs['families'] = json.dumps(families.to_dict())
        f.attrs['neighbourhood'] = json.dumps(ncfg.to_dict())
        f.attrs['simulation'] = json.dumps(scfg.to_dict())
        f.attrs['geometry'] = json.dumps(geometry.to_dict())
        dsets = {}
        ctx = mp.get_context('fork') if hasattr(os, 'fork') else mp.get_context()
        with ctx.Pool(n_workers) as pool:
            for it, res in enumerate(_polled(pool.imap_unordered(_worker, tasks))):
                if res is None:
                    continue
                n = len(res['label'])
                for k in _KEYS:
                    a = res[k]
                    if k not in dsets:
                        dsets[k] = f.create_dataset(k, shape=(0,) + a.shape[1:], maxshape=(None,) + a.shape[1:],
                                                    dtype=a.dtype, chunks=(min(4096, max(n, 1)),) + a.shape[1:])
                    dsets[k].resize(n_written + n, axis=0)
                    dsets[k][n_written:] = a
                n_written += n
                if verbose and (it + 1) % max(1, len(tasks) // 20) == 0:
                    print(f'{it + 1}/{len(tasks)} tasks, {n_written} samples, {time.time() - t0:.0f} s', flush=True)
    return n_written


def main(argv=None):
    p = argparse.ArgumentParser(description='simulate training data for the hkl neighbourhood classifier')
    p.add_argument('--material', default='Zr')
    p.add_argument('--laue-group', default=None, help="ipfmap.LAUE_GROUPS key (default: guessed, use '-3m1' for trigonal)")
    p.add_argument('--out', required=True, help='output .h5 file')
    p.add_argument('--npatterns', type=int, default=20000)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--families', default=None, help='existing class table (.json) to reuse (e.g. for a validation set)')
    p.add_argument('--family-patterns', type=int, default=3000, help='patterns to build the class table')
    p.add_argument('--coverage', type=float, default=0.97)
    p.add_argument('--max-classes', type=int, default=400)
    p.add_argument('--calib', nargs='+', default=list(DEFAULT_CALIB),
                   help='nominal calibration dd xcen ycen xbet xgam: 5 numbers, or a list "100,1076,1178,0.4,0.4" '
                        f'(default {",".join(str(v) for v in DEFAULT_CALIB)})')
    p.add_argument('--detector', default=DEFAULT_CCDLABEL,
                   help=f'CCDLabel of dict_LaueTools.dict_CCD giving pixel size and frame dimensions (default {DEFAULT_CCDLABEL})')
    p.add_argument('--grains', type=int, nargs=2, default=[1, 8])
    p.add_argument('--emin', type=float, nargs=2, default=[4., 8.])
    p.add_argument('--emax', type=float, nargs=2, default=[21., 27.], help='range of Emax (keV): 21 weak, 27 strong signal')
    p.add_argument('--calib-sigma', type=float, nargs=5, default=[0.3, 3., 3., 0.05, 0.05],
                   help='gaussian errors of the true calibration around the nominal one: dd (mm), xcen, ycen (pixel), xbet, xgam (deg)')
    p.add_argument('--lattice-range', type=float, nargs=12, default=None,
                   help='random lattice per pattern: amin amax bmin bmax cmin cmax (A) alphamin alphamax betamin '
                        'betamax gammamin gammamax (deg) (default: lattice of the material)')
    p.add_argument('--min-visible', type=float, default=0.9,
                   help='query spots need this fraction of their neighbourhood on the detector (0: all spots)')
    p.add_argument('--max-queries', type=int, default=256)
    p.add_argument('--clutter-material', default=None, help="second phase (e.g. Cr) whose spots are labelled 'other'")
    p.add_argument('--clutter-grains', type=int, nargs=2, default=[0, 0], help='min max number of second phase grains')
    p.add_argument('--detection', choices=('intensity', 'uniform'), default='intensity',
                   help='intensity: spots detected according to their intensity (structure factor, harmonics, '
                        'absorption edge, see DetectionConfig); uniform: all spots (only random dropout)')
    p.add_argument('--dropout', type=float, nargs=2, default=None,
                   help='min max fraction of randomly removed spots (default 0 0.1 with --detection intensity, else 0 0.3)')
    p.add_argument('--abs-edge', type=float, default=None, help='absorption edge (keV) of the sample (default: table)')
    p.add_argument('--rho-max', type=float, default=16.)
    p.add_argument('--k-max', type=int, default=96)
    a = p.parse_args(argv)

    geometry = DetectorGeometry(calib=parse_calib(a.calib), ccdlabel=a.detector)
    print(f'detector {geometry.ccdlabel}: framedim {geometry.framedim}, pixelsize {geometry.pixelsize} mm, '
          f'calib {geometry.calib}')
    scfg = SimulationConfig(key_material=a.material, n_grains=tuple(a.grains), emin=tuple(a.emin),
                            emax=tuple(a.emax), calib_sigma=tuple(a.calib_sigma), max_queries=a.max_queries,
                            clutter_material=a.clutter_material, clutter_grains=tuple(a.clutter_grains),
                            lattice_range=([a.lattice_range[2 * k:2 * k + 2] for k in range(6)]
                                           if a.lattice_range else None),
                            detection=DetectionConfig(abs_edge=a.abs_edge) if a.detection == 'intensity' else None)
    scfg.dropout = tuple(a.dropout) if a.dropout else ((0., 0.1) if a.detection == 'intensity' else (0., 0.3))
    ncfg = NeighbourhoodConfig(rho_max=a.rho_max, k_max=a.k_max, min_visible=a.min_visible)
    if a.families:
        families = HKLFamilies.load(a.families)
    else:
        t0 = time.time()
        families, cov = build_families(scfg, geometry, a.family_patterns, a.coverage, a.max_classes, a.laue_group)
        famfile = os.path.splitext(a.out)[0] + '_families.json'
        families.save(famfile)
        print(f'{families.n_classes} hkl classes ({families.laue_group}) covering {100 * cov:.1f} % of the spots, '
              f'{time.time() - t0:.0f} s -> {famfile}')
    n = generate_dataset(a.out, a.npatterns, scfg, ncfg, geometry, families, a.workers, a.seed)
    print(f'{n} samples written in {a.out}')


if __name__ == '__main__':
    main()
