# -*- coding: utf-8 -*-
r"""
Indexing of a single Laue pattern of an unknown unit cell (four-spot method).

No lattice parameter and no symmetry are assumed. Directions of q = kf - ki only are used, so that the cell is found up
to a scale factor. The scale comes from the width of the clear gaps of the zone lines = energy of the end of the pattern
(gaps_end_energy()), taken equal to emax: accurate if some spots are observed up to emax, too small otherwise.

Method (index_unknown()):

1. the spots are ranked by their probability to have low Miller indices (rank_spots()): number and size of the zone lines
   through the spot (alignments in the gnomonic plane) and depleted neighbourhood within 5 deg around it (the angular
   distance to the closest spots is the larger, the lower the indices). Small neural networks (numpy only, weights in
   unknowncell_ranker.npz, trained by scripts/train_unknowncell_ranker.py). Spots closer than 5 deg to the border of the
   detector, whose neighbourhood is not complete, are ranked with the zone lines only
2. quadruplets A, B, C, D of the best ranked spots: A, B, C are taken as a provisional basis (100, 010, 001) of the
   reciprocal lattice and D as (alpha beta gamma), with |alpha|, |beta|, |gamma| = 1..3: lengths of A, B, C follow
   (4 directions x 2 = 8 equations, 3 unknowns of orientation and 5 of cell shape). True indices of A..D are not needed:
   the provisional lattice only has to be commensurate with the true one. Sub- and superlattices of index <= 4 are added
3. each lattice is scored by the Jaccard index matched / (predicted + observed - matched), maximised over the energy
   cutoff (the matching rate alone favours cells with few predicted spots), best ones are refined and scored again
4. symmetry and conventional cell of the best lattice: 2-fold axes (Le Page) (conventional_cell())

Frame: q of LaueGeometry.from_twchi_to_qunit() (x along the incoming beam). Geometry kf_direction = 'Z>0' only.
Spots must be sorted by decreasing intensity. One grain, accurate detector calibration. See
notebooks/3_indexing/x12_unknown_cell_four_spots.ipynb

Lauetools project
"""
import itertools
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numba import njit, prange, set_num_threads, get_num_threads
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree
from scipy.stats import poisson

from LaueTools import CrystalParameters as CP
from LaueTools import LaueGeometry as LTGeo
from LaueTools import lauecore as LAUE

DEG = np.pi / 180.
HC = LAUE.CST_ENERGYKEV          # keV.Angstrom
KI = np.array([1., 0., 0.])
KF_DIRECTION = 'Z>0'
EMAX_LIMIT = 27.                # keV, max. energy of the BM32 beam: never simulate or index above
EMAX_DEFAULT = 20.              # keV, for indexing (weak high-energy spots are usually not detected)

# BM32 EIGER_4MCdTe at 100 mm: framedim = (nb of rows, nb of columns)
EIGER4M = dict(calib=[100., 1076.45, 1178.5, 0.408, 0.425], pixelsize=0.075, framedim=(2162, 2068))

NEIGHBOURHOOD = 5.               # deg, radius of the neighbourhood of rank_spots()
NB_RANKED, NB_LINES = 300, 300   # nb of (most intense) spots ranked, and used to find the zone lines
TOL_LINE = 0.05                  # deg, max. distance of a spot to a zone line
# networks which rank the spots: 'random cells' (first one: random cells, crude intensities, no detector gaps) and 'materials'
# (cells of dict_Materials, intensity model, gaps), see scripts/train_unknowncell_ranker*.py
RANKERS = {'random cells': Path(__file__).with_name('unknowncell_ranker.npz'),
           'materials': Path(__file__).with_name('unknowncell_ranker_materials.npz'),          # emax 20 to 27 keV
           'materials 27 keV': Path(__file__).with_name('unknowncell_ranker_materials_27keV.npz'),
           'materials 20 keV': Path(__file__).with_name('unknowncell_ranker_materials_20keV.npz')}
RANKER = 'random cells'          # default one

# pixels without signal of the EIGER_4MCdTe (first, last): gaps between modules, and between the sensors of a module (2 pixels)
EIGER_GAPS = dict(x=((513, 514), (1028, 1039), (1553, 1554)), y=((512, 549), (1062, 1099), (1612, 1649)))
GAP_MARGIN, BORDER_MARGIN = 5, 10     # pixels: measured spots are lost closer to a gap, or to the border of the detector


# --- detector -------------------------------------------------------------------------------------------------------
class DetectorMap:
    """directions q seen by the detector, on a grid of the gnomonic plane of its centre

    calib: 5 calibration parameters; pixelsize (mm); framedim: (nb of rows, nb of columns); step (deg) of the grid
    gaps: 'auto' (EIGER_GAPS for an EIGER_4MCdTe), None, or dict(x=, y=) of pixel intervals: no spot closer than GAP_MARGIN to
    a gap or BORDER_MARGIN to the border
    """
    def __init__(self, calib: Sequence[float], pixelsize: float, framedim: Tuple[int, int], step: float = 0.04,
                 gaps='auto'):
        self.calib, self.pixelsize = [float(v) for v in calib[:5]], float(pixelsize)
        self.framedim = tuple(int(v) for v in framedim)
        self.nx, self.ny = self.framedim[1], self.framedim[0]
        self.gaps = (EIGER_GAPS if self.framedim == (2162, 2068) else None) if isinstance(gaps, str) else gaps
        center = self.q_from_xy([self.nx / 2.], [self.ny / 2.])[0]
        e1 = np.cross(center, [0., 1., 0.])
        e1 /= np.linalg.norm(e1)
        self.rot = np.array([e1, np.cross(center, e1), center])
        b = np.linspace(0, 1, 50)
        bx = np.concatenate([b * self.nx, b * self.nx, 0 * b, 0 * b + self.nx])
        by = np.concatenate([0 * b, 0 * b + self.ny, b * self.ny, b * self.ny])
        gx, gy = self.gnomonic(self.q_from_xy(bx, by))
        self.step = step * DEG
        self.half = 1.05 * max(np.abs(gx).max(), np.abs(gy).max()) + 3 * self.step
        self.ngrid = int(2 * self.half / self.step)
        g = (np.arange(self.ngrid) + .5) * self.step - self.half
        X, Y = np.meshgrid(g, g, indexing='ij')
        v = np.stack([X.ravel(), Y.ravel(), np.ones(X.size)], 1)
        nv = np.linalg.norm(v, axis=1)
        self.gridq = (v / nv[:, None]) @ self.rot
        x, y, inside = self.xy_from_q(self.gridq, gaps=False)
        ok = inside & self.visible(x, y)
        self.seen = ok
        seen2d = inside.reshape(self.ngrid, self.ngrid)             # border of the detector, gaps ignored
        self._edge = cKDTree(self.gridq[(binary_dilation(seen2d) & ~seen2d).ravel()])
        domega = self.step ** 2 / nv ** 3
        self.solid_angle = float((domega * ok).sum())                                   # sr (q space)
        self.sinmax = float(np.abs(self.gridq[ok] @ KI).max())
        self.sin3 = float((domega * ok * np.abs(self.gridq @ KI) ** 3).sum())
        self.sin3_full = float((domega * inside * np.abs(self.gridq @ KI) ** 3).sum())      # gaps ignored

    def visible(self, x, y) -> np.ndarray:
        """boolean: pixel positions out of the gaps of the detector"""
        x, y = np.asarray(x, float), np.asarray(y, float)
        ok = np.ones(x.shape, bool)
        if self.gaps:
            for v, name, n in ((x, 'x', self.nx), (y, 'y', self.ny)):
                ok &= (v >= BORDER_MARGIN) & (v <= n - BORDER_MARGIN)
                for a, b in self.gaps[name]:
                    ok &= (v < a - GAP_MARGIN) | (v > b + 1 + GAP_MARGIN)
        return ok

    def q_from_xy(self, x, y) -> np.ndarray:
        """unit scattering vectors (n, 3) of pixel positions x, y (detector calibration of the map)"""
        tth, chi = LTGeo.calc_uflab(np.asarray(x, float), np.asarray(y, float), self.calib, pixelsize=self.pixelsize,
                                    kf_direction=KF_DIRECTION)
        return np.asarray(LTGeo.from_twchi_to_qunit([tth, chi]), float).T

    def xy_from_q(self, q: np.ndarray, gaps: bool = True):
        """pixel positions x, y and boolean: on the detector (gaps: and out of the gaps)"""
        uf = -2 * (q @ KI)[:, None] * q + KI
        tth, chi = LTGeo.from_qunit_to_twchi(q.T)
        x, y = LTGeo.calc_xycam_from2thetachi(tth, chi, self.calib, pixelsize=self.pixelsize,
                                              kf_direction=KF_DIRECTION)[:2]
        x, y = np.asarray(x, float), np.asarray(y, float)
        ok = np.isfinite(x + y) & (q @ KI < 0) & (uf[:, 2] > 0.02)
        ok &= (x > 0) & (x < self.nx) & (y > 0) & (y < self.ny)
        return x, y, (ok & self.visible(x, y) if gaps else ok)

    def gnomonic(self, q: np.ndarray):
        """coordinates in the gnomonic plane tangent at the direction q of the centre of the detector"""
        p = q @ self.rot.T
        return p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]

    def border_distance(self, q: np.ndarray) -> np.ndarray:
        """angular distance (deg) to the border of the detector"""
        return np.degrees(2 * np.arcsin(self._edge.query(q)[0] / 2))

    def spots_map(self, q: np.ndarray, tol: float):
        """grid of the index of the closest spot (-1: none within tol deg, -2: out of the detector), chance level"""
        ii = np.where(self.seen)[0]
        d, j = cKDTree(q).query(self.gridq[ii], distance_upper_bound=2 * np.sin(tol * DEG / 2))
        grid = np.full(self.ngrid ** 2, -2, np.int32)
        grid[ii] = np.where(np.isfinite(d), j, -1)
        return grid.reshape(self.ngrid, self.ngrid), float(np.isfinite(d).mean())


# --- simulation -----------------------------------------------------------------------------------------------------
CENTRING = {'bcc': .5 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1.]]),        # rows: primitive direct vectors
            'fcc': .5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.]])}
CENTRING['dia'] = CENTRING['fcc']


def primitive_hkl(extinction: str) -> np.ndarray:
    """basis (rows, hkl) of the lattice of the reflections allowed by a rule of extinctions of LaueTools (dict_Extinc):
    reciprocal lattice which can be seen. ValueError for rules with satellites (not a lattice)"""
    H = np.array(list(itertools.product(range(-6, 7), repeat=3)))
    H = np.asarray(CP.ApplyExtinctionrules(H, extinction), float)
    if np.abs(H - np.round(H)).max() > 1e-6:
        raise ValueError('extinctions %s: not a lattice' % extinction)
    H = H.astype(int)
    basis = []
    for j in range(3):                                     # Hermite form: gcd of the column j of the rows 0 ... 0 x . .
        H = H[H.any(axis=1)]
        while True:
            c = H[H[:, j] != 0]
            if not len(c):
                raise ValueError('extinctions %s: not a 3D lattice' % extinction)
            pivot = c[np.abs(c[:, j]).argmin()]
            rest = H - np.outer(np.floor_divide(H[:, j], pivot[j]), pivot)
            if not rest[:, j].any():
                basis.append(pivot)
                H = np.unique(rest, axis=0)
                break
            H = np.unique(np.concatenate([rest, pivot[None]]), axis=0)
    return np.array(basis)


_PRIMITIVE = {}


def primitive_reciprocal(M: np.ndarray, extinction: str) -> np.ndarray:
    """primitive reciprocal basis (columns) of a conventional one, for a rule of extinctions of LaueTools"""
    if extinction in CENTRING:
        return np.linalg.inv(CENTRING[extinction] @ np.linalg.inv(M))
    if extinction not in _PRIMITIVE:
        _PRIMITIVE[extinction] = primitive_hkl(extinction)
    return M @ _PRIMITIVE[extinction].T


def check_cell(lattice: Sequence[float]) -> Optional[str]:
    """None, or the reason why [a, b, c, alpha, beta, gamma] is not a unit cell"""
    lat = np.asarray(lattice, float)
    if np.any(lat[:3] <= 0):
        return 'a, b, c must be > 0'
    c = np.cos(lat[3:] * DEG)
    if np.any(lat[3:] <= 0) or np.any(lat[3:] >= 180) or 1 - c @ c + 2 * c.prod() <= 1e-3:
        return 'alpha, beta, gamma are not those of a unit cell'
    return None


def check_emax(emax: float):
    """ValueError if emax (keV) is not in ]5, EMAX_LIMIT] (maximum energy of the beam)"""
    if not 5. < emax <= EMAX_LIMIT:
        raise ValueError('emax = %s keV: must be > 5 and <= %.0f keV (max. energy of the BM32 beam)' % (emax, EMAX_LIMIT))


def simulate(lattice: Sequence[float], orientation: np.ndarray, detector: DetectorMap, emax: float = EMAX_DEFAULT, emin: float = 5.,
             extinction: str = 'no', noise: float = 0.3, nb_strongest: int = 0, missing: float = 0., nb_false: int = 0,
             protect_important: bool = True, rng=None, intensity_model: Optional[Dict] = {}) -> Dict:
    """Laue pattern (lauecore.SimulateLaue_full_np), one spot per direction, sorted by a crude intensity (random |F|^2,
    bell-shaped spectrum, Lorentz factor, Debye-Waller)

    orientation: rotation matrix; noise: std (pixel) of the positions; nb_strongest: spots kept (0: all), then fraction
    `missing` of them removed and `nb_false` random spots added (hkl = 0)
    protect_important: never remove the important spots: max. index <= 2, or low indices probable in the complete pattern
    (rank_spots(): intersections of zone lines, empty neighbourhood). Real patterns may miss some of them (extinctions,
    weak structure factors): False is the harder test
    extinction: any rule of LaueTools (dict_Extinc: no, fcc, bcc, dia, h+k+l=2n, wurtzite ...). Spots in the gaps of the
    detector are removed
    intensity_model: dict of options of the model of LaueTools.spotintensity (BM32 spectrum, |F|^2, lambda^4 / sin^2 theta,
    polarisation, absorption): element ('Cu'), depths (micron), block (micron, primary extinction, 0: none), limit (detection
    limit / brightest spot, 0: all the spots), scatter (std of ln I), seed (of the random atoms); None: crude intensities. Spots below the detection limit are
    removed (except the important ones if protect_important)
    Returns dict: x, y, q, hkl (smallest indices of the direction), energy (lowest harmonic), M (UB B0), Mprim
    (primitive reciprocal basis), V (volume of the primitive cell), nb_all, x_all, y_all (complete pattern, no noise),
    x_removed, y_removed (spots of the complete pattern which were removed),
    logi (ln I of the spots / brightest one; nan for crude intensities), nb_undetected, nb_gaps
    """
    check_emax(emax)
    reason = check_cell(lattice)
    if reason:
        raise ValueError(reason)
    rng = np.random.default_rng() if rng is None else rng
    lat = [float(v) for v in lattice]
    tth, chi, hkl, x, y, en = LAUE.SimulateLaue_full_np(
        [np.eye(3), extinction, orientation, 'unknown'], emin, emax, detector.calib, pixelsize=detector.pixelsize,
        dim=detector.framedim, detectordiameter=3 * max(detector.framedim) * detector.pixelsize, removeharmonics=0,
        kf_direction=KF_DIRECTION, dictmaterials={'unknown': ['unknown', lat, extinction]})
    tth, chi, x, y, en = [np.asarray(v, float) for v in (tth, chi, x, y, en)]
    hkl = np.rint(np.asarray(hkl, float)).astype(int).reshape(-1, 3)
    k = (x > 0) & (x < detector.nx) & (y > 0) & (y < detector.ny)
    tth, chi, hkl, x, y, en = tth[k], chi[k], hkl[k], x[k], y[k], en[k]
    prim = hkl // np.maximum(np.gcd.reduce(np.abs(hkl), axis=1), 1)[:, None]
    o = np.lexsort((en, prim[:, 2], prim[:, 1], prim[:, 0]))
    tth, prim, x, y, en, order = tth[o], prim[o], x[o], y[o], en[o], o
    M = np.asarray(orientation) @ np.asarray(CP.calc_B_RR(lat), float)
    Mprim = primitive_reciprocal(M, extinction)
    out = dict(M=M, Mprim=Mprim, V=1. / abs(np.linalg.det(Mprim)), nb_all=0, x_all=x[:0], y_all=y[:0], logi=x[:0],
               nb_undetected=0, nb_important=0, nb_gaps=0)
    first = np.ones(len(prim), bool)
    first[1:] = np.any(prim[1:] != prim[:-1], axis=1)
    if len(prim) == 0:
        return dict(out, x=x, y=y, q=np.zeros((0, 3)), hkl=prim, energy=en)
    group = np.cumsum(first) - 1
    s = np.sin(tth / 2 * DEG)
    weight = np.exp(-((en - 11.) / 6.) ** 2) / en ** 2 / s ** 2 * np.exp(-2. * (s * en / HC) ** 2)
    intensity = np.bincount(group, weight * rng.exponential(1., len(en)))
    logi = np.full(len(intensity), np.nan)
    if intensity_model is not None:
        from LaueTools import spotintensity as SI
        opt = dict(dict(element='Cu', depths=SI.DEPTHS, limit=SI.DETECTION_LIMIT, scatter=SI.RESIDUAL_STD, seed=0, block=0.),
                   **intensity_model)
        atoms = SI.random_structure(lat, out['V'], opt['element'], extinction, opt['seed'])
        li = SI.log_intensity(hkl[order], en, tth, chi[order], atoms, opt['element'], opt['depths'], block=opt['block'],
                              volume=out['V'])
        lin = np.bincount(group, np.exp(li - li.max()))         # sum over the harmonics
        logi = np.log(np.maximum(lin, 1e-30)) + rng.normal(0, 1, len(lin)) * opt['scatter']
        logi -= logi.max()
        intensity = np.exp(logi)
    x, y, prim, en = x[first], y[first], prim[first], en[first]
    o = np.argsort(-intensity)
    out.update(nb_all=len(o), x_all=x, y_all=y)
    visible = detector.visible(x, y)
    out['nb_gaps'] = int((~visible).sum())
    o = o[visible[o]]
    important = np.zeros(len(x), bool)
    if protect_important and (nb_strongest or missing or intensity_model is not None):
        important = np.abs(prim).max(axis=1) <= 2
        if len(o) >= 8:
            proba = rank_spots(detector.q_from_xy(x[o], y[o]), detector)[1]
            important[o[:len(proba)][proba > 0.5]] = True
        important &= visible
    out['nb_important'] = int(important.sum())
    if intensity_model is not None and opt['limit'] > 0:
        seen = rng.random(len(x)) < SI.detection_probability(logi, np.log(opt['limit']))
        out['nb_undetected'] = int((~seen & ~important & visible).sum())
        o = o[seen[o] | important[o]]
    if nb_strongest:
        o = o[(np.arange(len(o)) < int(nb_strongest)) | important[o]]
    if missing:
        o = o[(rng.random(len(o)) >= missing) | important[o]]
    removed = np.setdiff1d(np.arange(len(x)), o)
    out.update(x_removed=x[removed], y_removed=y[removed])
    x, y, prim, en = x[o] + rng.normal(0, 1, len(o)) * noise, y[o] + rng.normal(0, 1, len(o)) * noise, prim[o], en[o]
    logi = logi[o]
    if nb_false:
        p = rng.integers(0, len(x) + 1, int(nb_false))
        x = np.insert(x, p, rng.uniform(0, detector.nx, len(p)))
        y = np.insert(y, p, rng.uniform(0, detector.ny, len(p)))
        en, prim = np.insert(en, p, np.nan), np.insert(prim, p, 0, axis=0)
        logi = np.insert(logi, p, logi.min() if len(logi) else 0.)
    return dict(out, logi=logi, x=x, y=y, q=detector.q_from_xy(x, y), hkl=prim, energy=en)


# --- ranking of the spots: zone lines + neighbourhood -----------------------------------------------------------------
NB_LINE_FEATURES, NB_NEIGHBOUR_FEATURES = 12, 43


@njit(cache=True)
def _line_counts(gx, gy, gz, nrank, tol):
    """nb of spots of the 15 largest zone lines through each of the nrank first spots (unit vectors)"""
    n = len(gx)
    out = np.zeros((nrank, 15))
    for i in range(nrank):          # serial: called in forked workers (propose_spots_setA), numba threads are not fork-safe
        ux, uy, uz = gx[i], gy[i], gz[i]
        nx, ny, nz = np.empty(n), np.empty(n), np.empty(n)       # normals of the planes (spot i, spot j)
        ok = np.zeros(n, np.bool_)
        for j in range(n):
            a, b, c = uy * gz[j] - uz * gy[j], uz * gx[j] - ux * gz[j], ux * gy[j] - uy * gx[j]
            d = np.sqrt(a * a + b * b + c * c)
            if d > 0.004:
                nx[j], ny[j], nz[j], ok[j] = a / d, b / d, c / d, True
        counts = np.zeros(n, np.int64)
        for j in range(n):
            if not ok[j]:
                continue
            for k in range(n):
                if ok[k] and abs(nx[j] * gx[k] + ny[j] * gy[k] + nz[j] * gz[k]) < tol:
                    counts[j] += 1
        done = np.zeros(n, np.bool_)
        for m in range(15):
            best, bj = 3, -1
            for j in range(n):
                if ok[j] and not done[j] and counts[j] > best:
                    best, bj = counts[j], j
            if bj < 0:
                break
            out[i, m] = best
            for k in range(n):
                if ok[k] and abs(nx[bj] * gx[k] + ny[bj] * gy[k] + nz[bj] * gz[k]) < tol:
                    done[k] = True
    return out


def spot_features(q: np.ndarray, detector: DetectorMap):
    """features of the NB_RANKED first spots: zone lines, neighbourhood; distance (deg) to the border of the detector"""
    n = len(q)
    nrank, nline = min(n, NB_RANKED), min(n, NB_LINES)
    ql = q[:max(nline, nrank)]
    lc = _line_counts(ql[:, 0].copy(), ql[:, 1].copy(), ql[:, 2].copy(), nrank, np.sin(TOL_LINE * DEG))
    nl = float(len(ql))
    lines = np.column_stack([(lc >= 5).sum(1), (lc >= 8).sum(1), (lc >= 12).sum(1), lc[:, :5] / np.sqrt(nl),
                             lc.sum(1) / nl, lc[:, 0], np.full(nrank, np.log(nl)), np.full(nrank, np.log(n))])
    sins = np.abs(q[:nrank] @ KI)
    rho = n * sins ** 3 / detector.sin3_full * DEG ** 2              # expected nb of spots per deg^2 around the spot
    neigh = np.zeros((nrank, NB_NEIGHBOUR_FEATURES))
    edges = np.linspace(0, NEIGHBOURHOOD, 11)
    edges2 = np.linspace(0, 6, 13)
    tree = cKDTree(q)
    lists = tree.query_ball_point(q[:nrank], 2 * np.sin(NEIGHBOURHOOD * DEG / 2))
    for i in range(nrank):
        j = np.array([v for v in lists[i] if v != i], int)
        r = np.sort(np.degrees(2 * np.arcsin(np.linalg.norm(q[j] - q[i], axis=1) / 2))) if len(j) else np.zeros(0)
        sc = np.sqrt(np.pi * rho[i])
        s = r * sc                                              # s^2 = expected nb of neighbours closer than r
        smax = NEIGHBOURHOOD * sc
        k = np.full(12, smax)
        k[:min(12, len(s))] = s[:12]
        cum = [(s < t).sum() / t ** 2 for t in (1., 1.5, 2., 2.5, 3., 3.5, 4., 5.)]
        raw = np.histogram(r, edges)[0] / (np.pi * (edges[1:] ** 2 - edges[:-1] ** 2) * rho[i])
        scaled = np.histogram(s, edges2)[0] / (edges2[1:] ** 2 - edges2[:-1] ** 2)
        neigh[i] = np.r_[k, cum, raw, scaled, len(r) / max(smax ** 2, 1e-6)]
    return lines, neigh, detector.border_distance(q[:nrank])


_RANKER = {}


def _mlp(name: str, X: np.ndarray, ranker: Optional[str] = None) -> np.ndarray:
    path = str(RANKERS.get(ranker or RANKER, ranker))
    if path not in _RANKER:
        with np.load(path) as f:
            _RANKER[path] = {k: f[k] for k in f.files}
    net = _RANKER[path]
    h = np.clip((X - net[name + '_mean']) / net[name + '_std'], -6, 6)
    for i in range(3):
        h = h @ net['%s_w%d' % (name, i)] + net['%s_b%d' % (name, i)]
        if i < 2:
            h = np.maximum(h, 0)
    return 1. / (1. + np.exp(-h[:, 0]))


def rank_spots(q: np.ndarray, detector: DetectorMap, ranker: Optional[str] = None):
    """spots by decreasing probability to have low Miller indices (max. index <= 2): order, probabilities

    ranker: key of RANKERS, or .npz file (default RANKER)"""
    lines, neigh, border = spot_features(q, detector)
    proba = _mlp('lines', lines, ranker)
    full = border >= NEIGHBOURHOOD
    if full.any():
        proba[full] = _mlp('both', np.hstack([lines, neigh])[full], ranker)
    return np.argsort(-proba, kind='stable'), proba


def choose_spots(q: np.ndarray, order: Sequence[int], nb: int = 10, max_per_zone: int = 5) -> List[int]:
    """nb first spots of order, with at most max_per_zone of them on the same zone line: the spots of a dense zone
    (short cell edge) may all be well ranked, and 3 spots of a same zone are useless in a quadruplet"""
    chosen = []
    for s in order:
        u = q[chosen]
        full = False
        for i in range(len(chosen)):
            normal = np.cross(u[i], q[s])
            norm = np.linalg.norm(normal)
            if norm > 0.02 and (np.abs(u @ normal) < 3 * np.sin(TOL_LINE * DEG) * norm).sum() >= max_per_zone:
                full = True
                break
        if not full:
            chosen.append(int(s))
        if len(chosen) >= nb:
            break
    return chosen


# --- lattices: reduction, score, refinement -----------------------------------------------------------------------------
def prime_hkls(nmax: int) -> np.ndarray:
    """directions (one of h, -h) of relatively prime indices up to nmax, lowest indices first"""
    r = np.arange(-nmax, nmax + 1)
    H = np.array(np.meshgrid(r, r, r, indexing='ij')).reshape(3, -1).T
    H = H[np.any(H != 0, axis=1)]
    H = H[np.gcd.reduce(np.abs(H), axis=1) == 1]
    lead = np.where(H[:, 0] != 0, H[:, 0], np.where(H[:, 1] != 0, H[:, 1], H[:, 2]))
    H = H[lead > 0]
    return H[np.lexsort((np.abs(H).sum(1), np.abs(H).max(1)))].astype(float)


_HKLS = {}


def _hkls(nmax: int) -> np.ndarray:
    if nmax not in _HKLS:
        _HKLS[nmax] = prime_hkls(nmax)
    return _HKLS[nmax]


@njit(cache=True)
def _reduce(M):
    M = M.copy()
    for _ in range(60):
        change = False
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                nj = 0.
                d = 0.
                for k in range(3):
                    nj += M[k, j] ** 2
                    d += M[k, i] * M[k, j]
                if not nj > 0:
                    return M
                r = np.round(d / nj)
                if r != 0:
                    ni = 0.
                    nn = 0.
                    for k in range(3):
                        ni += M[k, i] ** 2
                        nn += (M[k, i] - r * M[k, j]) ** 2
                    if nn < ni * (1 - 1e-9):
                        for k in range(3):
                            M[k, i] -= r * M[k, j]
                        change = True
        if not change:
            break
    return M


@njit(cache=True)
def _predicted(M, H, rot, grid, half, step, E, hit):
    n = 0
    for a in range(H.shape[0]):
        x = M[0, 0] * H[a, 0] + M[0, 1] * H[a, 1] + M[0, 2] * H[a, 2]
        y = M[1, 0] * H[a, 0] + M[1, 1] * H[a, 1] + M[1, 2] * H[a, 2]
        z = M[2, 0] * H[a, 0] + M[2, 1] * H[a, 1] + M[2, 2] * H[a, 2]
        c = rot[2, 0] * x + rot[2, 1] * y + rot[2, 2] * z
        if c == 0 or x == 0:
            continue
        u = (rot[0, 0] * x + rot[0, 1] * y + rot[0, 2] * z) / c
        v = (rot[1, 0] * x + rot[1, 1] * y + rot[1, 2] * z) / c
        if not (abs(u) < half - 2 * step and abs(v) < half - 2 * step):
            continue
        t = grid[int((u + half) / step), int((v + half) / step)]
        if t == -2:
            continue
        E[n] = (x * x + y * y + z * z) / abs(x) / 2       # |G| / (2 sin theta): energy / HC for the scale of M
        hit[n] = t
        n += 1
    return n


@njit(cache=True)
def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


@njit(cache=True)
def _box(M, ecut, sinmax):
    """largest indices of the nodes of energy <= ecut (M reduced)"""
    A = np.linalg.inv(M)
    out = np.empty(3, np.int64)
    for i in range(3):
        out[i] = int(2 * ecut * sinmax * np.sqrt(A[i, 0] ** 2 + A[i, 1] ** 2 + A[i, 2] ** 2)) + 1
        out[i] = min(out[i], 120)
    return out


@njit(cache=True)
def _nodes(M, ecut, sinmax, rot, grid, half, step, E, hit, hkl):
    """nodes (relatively prime indices) of energy <= ecut seen by the detector (at most len(E))"""
    b = _box(M, ecut, sinmax)
    n = 0
    for h in range(0, b[0] + 1):
        for k in range(-b[1] if h > 0 else 0, b[1] + 1):
            x0 = M[0, 0] * h + M[0, 1] * k
            y0 = M[1, 0] * h + M[1, 1] * k
            z0 = M[2, 0] * h + M[2, 1] * k
            g = _gcd(h, abs(k))
            for l in range(-b[2] if (h > 0 or k > 0) else 1, b[2] + 1):
                x = x0 + M[0, 2] * l
                y = y0 + M[1, 2] * l
                z = z0 + M[2, 2] * l
                g2 = x * x + y * y + z * z
                if g2 > 2 * ecut * abs(x):
                    continue
                c = rot[2, 0] * x + rot[2, 1] * y + rot[2, 2] * z
                if c * c < 0.4 * g2:
                    continue
                if _gcd(g, abs(l)) != 1:
                    continue
                u = (rot[0, 0] * x + rot[0, 1] * y + rot[0, 2] * z) / c
                v = (rot[1, 0] * x + rot[1, 1] * y + rot[1, 2] * z) / c
                if not (abs(u) < half - 2 * step and abs(v) < half - 2 * step):
                    continue
                t = grid[int((u + half) / step), int((v + half) / step)]
                if t == -2:
                    continue
                E[n] = g2 / abs(x) / 2
                hit[n] = t
                s = 1 if x < 0 else -1
                hkl[n, 0], hkl[n, 1], hkl[n, 2] = s * h, s * k, s * l
                n += 1
                if n >= len(E):
                    return n
    return n


@njit(parallel=True, cache=True)
def _score_nodes(Ms, ecut, sinmax, rot, grid, half, step, nobs, chance, nmax):
    """score of lattices (matrices of determinant 1) on their nodes of energy <= ecut, whatever their indices (cells of
    very different edges): best Jaccard index over the energy cutoff, cutoff, nb matched, nb predicted, and log likelihood
    ratio of the matches against chance"""
    N = len(Ms)
    out = np.zeros((N, 5))
    for b in prange(N):
        E = np.empty(nmax)
        hit = np.empty(nmax, np.int32)
        hkl = np.empty((nmax, 3), np.int32)
        n = _nodes(_reduce(Ms[b]), ecut, sinmax, rot, grid, half, step, E, hit, hkl)
        if n < 4:
            continue
        o = np.argsort(E[:n])
        seen = np.zeros(nobs, np.uint8)
        m = 0
        mp = 0
        for k in range(n):
            t = hit[o[k]]
            if t >= 0:
                mp += 1
                if seen[t] == 0:
                    seen[t] = 1
                    m += 1
            j = m / (k + 1 + nobs - m)
            if j > out[b, 0]:
                out[b, 0], out[b, 1], out[b, 2], out[b, 3] = j, E[o[k]], m, k + 1
        f = mp / n
        if f > chance:
            out[b, 4] = mp * np.log(f / chance) + ((n - mp) * np.log((1 - f) / (1 - chance)) if mp < n else 0.)
    return out


def _nodes_hkl(M, ecut, detector, grid, nmax):
    """hkl of the nodes of energy <= ecut seen by the detector (basis of M, reduced here)"""
    E, hit, hkl = np.empty(nmax), np.empty(nmax, np.int32), np.empty((nmax, 3), np.int32)
    n = _nodes(M, ecut, detector.sinmax, detector.rot, grid, detector.half, detector.step, E, hit, hkl)
    return hkl[:n].astype(float)


def _cell_keys(Ms):
    """keys of reduced lattices: lengths and |cos| of the angles, sorted"""
    out = []
    for M in Ms:
        R = _reduce(M)
        ln = np.linalg.norm(R, axis=0)
        G = np.abs((R / ln).T @ (R / ln))[np.triu_indices(3, 1)]
        out.append(tuple(np.round(np.log(np.sort(ln)) * 25).astype(int)) + tuple(np.round(np.sort(G) * 12).astype(int)))
    return out


def _normalised(Ms: np.ndarray):
    """matrices of determinant +-1, indices of the valid (not flat) ones"""
    idx = np.arange(len(Ms))
    ok = np.isfinite(Ms).all((1, 2))
    Ms, idx = Ms[ok], idx[ok]
    det = np.abs(np.linalg.det(Ms))
    ok = (det > 0) & (det > 0.02 * np.linalg.norm(Ms, axis=1).prod(1))
    return Ms[ok] / np.cbrt(det[ok])[:, None, None], idx[ok]


def _assign(M, q, tol, H, center):
    """hkl of the lowest energy direction of the lattice M within tol (deg) of each spot: hkl (m, 3), boolean (n,)"""
    G = H @ M.T
    n = np.linalg.norm(G, axis=1)
    x = G @ KI
    u = G / n[:, None] * np.where(x < 0, 1, -1)[:, None]
    k = (u @ center > 0.7) & (x != 0)
    Hk, uk = H[k] * np.where(x[k] < 0, 1, -1)[:, None], u[k]
    if len(uk) < 8:
        return np.zeros((0, 3)), np.zeros(len(q), bool)
    en = n[k] ** 2 / np.abs(x[k])
    d, j = cKDTree(uk).query(q, k=6, distance_upper_bound=2 * np.sin(tol * DEG / 2))
    e = np.where(np.isfinite(d), np.append(en, 1e30)[np.minimum(j, len(en))], 1e30)
    ok = e.min(1) < 1e29
    return Hk[j[np.arange(len(q)), e.argmin(1)][ok]], ok


def _refine(M, q, tol, H, nb_iter, center, rough=None):
    """least squares refinement of the 8 parameters on the spots matched within tol (deg): M, nb of spots

    rough: unrefined matrix of the same lattice, returned (third value) in the reduced basis of M"""
    M0, M = M, _reduce(M)
    if rough is not None:
        rough = rough @ np.round(np.linalg.inv(M0) @ M)
    nb = 0
    for _ in range(nb_iter):
        h, ok = _assign(M, q, tol, H, center)
        nb = int(ok.sum())
        if nb < 8:
            break
        v = q[ok]
        w = 1. / np.linalg.norm(h @ M.T, axis=1)
        P = (np.eye(3) - v[:, :, None] * v[:, None, :]) * w[:, None, None]
        A = np.einsum('nij,nk->nijk', P, h).reshape(nb * 3, 9)
        X = np.linalg.eigh(A.T @ A)[1][:, 0].reshape(3, 3)
        det = abs(np.linalg.det(X))
        if not det > 1e-12:
            break
        if np.sum(X * M) < 0:
            X = -X
        M = X / np.cbrt(det)
    return (M, nb) if rough is None else (M, nb, rough)


def _rms_deg(M, h, v):
    """rms angle (deg) between the directions M h and the spots v"""
    u = h @ M.T
    u /= np.linalg.norm(u, axis=1)[:, None]
    return float(np.degrees(np.sqrt(np.mean(np.sum((u - v) ** 2, axis=1)))))


# --- four spots -------------------------------------------------------------------------------------------------------
def _hnf(nmax: int) -> np.ndarray:
    out = []
    for a in range(1, nmax + 1):
        for b in range(1, nmax // a + 1):
            for c in range(1, nmax // (a * b) + 1):
                out += [[[a, 0, 0], [x, b, 0], [y, z, c]] for x in range(b) for y in range(c) for z in range(c)]
    return np.array(out, float)


NB1 = 80                         # max. nb of nodes of the first score of all the lattices of the quadruplets
_SUB = _hnf(4)
SUPERCELLS = np.concatenate([_SUB, np.linalg.inv(_SUB[1:])])
COMPLETENESS = 0.6               # intensity-aware score: size from the clear gaps if this fraction of the spots is seen
MIN_DET = 0.002                  # min. |det| of 3 unit vectors: below, the 3 spots are (nearly) of the same zone


def _coefficients(nmax: int) -> np.ndarray:
    return np.array([v for v in itertools.product(range(1, nmax + 1), repeat=3) if np.gcd.reduce(v) == 1], float)


def four_spots_lattices(q: np.ndarray, spots: Sequence[int], max_coef: int = 3):
    """lattices of all the quadruplets of spots: matrices (n, 3, 3), quadruplets (m, 4) of spots, index of the quadruplet
    of each lattice. max_coef: largest coefficient of D = alpha A + beta B + gamma C"""
    coefs = _coefficients(max_coef)
    Ms, quads, of = [], [], []
    for quad in itertools.combinations([int(s) for s in spots], 4):
        dets = [abs(np.linalg.det(q[[quad[i] for i in range(4) if i != k]])) for k in range(4)]
        if min(dets) < MIN_DET:                            # three spots of the same zone
            continue
        U = q[list(quad[:3])].T
        lam = np.linalg.solve(U, q[quad[3]])             # D = sum lam_i u_i = sum alpha_i g_i, alpha_i = +-1, 2, 3
        X = ((U * lam)[None] / coefs[:, None, :])[:, None] @ SUPERCELLS[None]
        Ms.append(X.reshape(-1, 3, 3))
        of.append(np.full(len(Ms[-1]), len(quads)))
        quads.append(quad)
    if not Ms:
        return np.zeros((0, 3, 3)), np.zeros((0, 4), int), np.zeros(0, int)
    return np.concatenate(Ms), np.array(quads, int), np.concatenate(of)


def gaps_end_energy(M: np.ndarray, q: np.ndarray, detector: DetectorMap, cutoff: float, tol: float = 0.1,
                    grid: Optional[np.ndarray] = None):
    """end of the energy range of the spots of a lattice: edge of the clear gaps

    A spot of the first layer beside a zone axis [uvw] (direct length P), at the angle d from the zone line, has the energy
    HC / (2 P sin d sin theta) >= HC / (2 P w), w = largest clear gap of the zone: the width of the clear gaps gives the
    largest energy (Cruickshank, Helliwell & Moffat 1991; Carr, Cruickshank & Harding 1992). All the zones are used
    together: the edge of the gaps is the largest energy of the matched spots, where false spots are rejected by requiring
    a significant excess of matches over chance in the next 25 % of energy. More stable than the gap of one zone.

    M: reciprocal basis (columns, any scale); cutoff: energy / HC of the best score in the scale of M; grid: spots_map() already
    computed
    Returns (end energy / HC in the scale of M (cutoff if it can not be found), matched / predicted up to it)
    """
    s = np.cbrt(abs(np.linalg.det(M)))
    M1, cut = _reduce(np.ascontiguousarray(M / s)), cutoff / s
    nbcut = detector.sin3 * (2 * cut) ** 3 / 3.606             # nb of nodes up to the cutoff (volume 1)
    emax = cut * float(np.clip(np.cbrt(40000. / max(nbcut, 1.)), 1.1, 3.2))
    grid = detector.spots_map(q, tol)[0] if grid is None else grid
    G = _nodes_hkl(M1, emax, detector, grid, 60000) @ M1.T
    n = np.linalg.norm(G, axis=1)
    E = n ** 2 / (2 * np.abs(G[:, 0]))
    o = np.argsort(E)
    E, u = E[o], (G / n[:, None] * np.where(G[:, :1] < 0, 1, -1))[o]
    d, j = cKDTree(q).query(u)
    d = np.degrees(2 * np.arcsin(np.clip(d / 2, 0, 1)))
    low = (d < tol) & (E <= cut)
    if low.sum() < 5:
        return cutoff, 0.
    tol = float(np.clip(3 * np.median(d[low]), 0.015, tol))
    matched = np.zeros(len(E), bool)                            # one node per spot: the lowest energy one
    cand = np.where(d < tol)[0]
    matched[cand[np.unique(j[cand], return_index=True)[1]]] = True
    if matched.sum() < 5:
        return cutoff, 0.
    cm = np.cumsum(matched)
    area = np.pi * (tol * DEG) ** 2 / detector.solid_angle
    end = None
    full = matched[E <= cut].mean() > 0.9                       # complete pattern: the last matches are chance matches
    rate = 0.03 * matched[E <= cut].mean()                      # min. rate of matches beyond the cutoff of the score
    alpha = 0.01 / max(1., matched.sum() / 10.)                 # many tests for dense patterns
    for k in np.where(matched)[0]:
        if end is not None and E[k] > max(1.25 * end, cut):     # no continuous excess of matches up to there
            break
        last = int(np.searchsorted(E, 1.25 * E[k], side='right'))
        nb = cm[last - 1] - cm[k] + 1
        if E[k] > cut and nb < rate * (last - k):
            continue
        if nb >= 3 and poisson.sf(nb - 1, (last - k) * max(len(q) - cm[k] + 1, 1) * area) < alpha:
            end = E[k:last][matched[k:last]][min(nb - 2, 2) if full else nb - 2]
    if end is None:
        return cutoff, 0.
    nb = int(np.searchsorted(E, end, side='right'))
    return float(end * s), float(matched[:nb].mean())


def _search_jaccard(q, detector, X, J, quads, of, tol, tol_final, grid, grid2, ecut, score, nfull, chance2, nb_refined, say):
    """best lattices among X (scores J on the first nodes), refined, by the Jaccard index: list of dict"""
    center = detector.rot[2]
    order = np.argsort(-J[:, 4], kind='stable')[:20 * nb_refined]
    R, src, rough, done = [], [], [], set()
    for i, key in zip(order, _cell_keys(X[order])):
        if key in done:
            continue
        done.add(key)
        M, ro = _reduce(X[i]), None
        ro = X[i] @ np.round(np.linalg.inv(X[i]) @ M)
        for t in (1.5 * tol, 0.6 * tol):
            M, _, ro = _refine(M, q, t, _nodes_hkl(M, ecut(min(400, 1.5 * len(q))), detector, grid, 1500), 2, center, ro)
        R.append(M)
        src.append(i)
        rough.append(ro)
        if len(R) >= nb_refined:
            break
    R, k = _normalised(np.array(R))
    src, rough = np.array(src)[k], np.array(rough)[k]
    if not len(R):
        return []
    J = score(R, min(nfull, 400), grid2, chance2)
    first = np.argsort(-J[:, 4], kind='stable')[:60]
    Jf = score(R[first], nfull, grid2, chance2)
    best = list(first[np.argsort(-Jf[:, 0], kind='stable')[:6]])
    best += [i for i in first if i not in best][:4]
    say('sub- and superlattices')
    Y, k = _normalised((R[best][:, None] @ SUPERCELLS[None]).reshape(-1, 3, 3))
    srcY = np.repeat(src[best], len(SUPERCELLS))[k]
    roughY = (rough[best][:, None] @ SUPERCELLS[None]).reshape(-1, 3, 3)[k]

    def prescreen(Z):
        """lattices sorted by score. All the nodes are needed: a lattice ties with its sublattices on the first ones"""
        J = score(Z, 1.3 * len(q), grid2, chance2)
        top = np.argsort(-J[:, 0], kind='stable')[:40]
        Jf = score(Z[top], nfull, grid2, chance2)
        return top[np.argsort(-Jf[:, 0], kind='stable')]

    def final(Z, ro):
        M = _reduce(Z)
        ro = ro @ np.round(np.linalg.inv(Z) @ M)
        for _ in range(2):
            M, nb, ro = _refine(M, q, tol_final, _nodes_hkl(M, ecut(nfull), detector, grid2, 2 * nfull + 50), 2, center, ro)
        return M, nb, ro, score(M[None], nfull, grid2, chance2)[0]
    solutions = []
    for i in prescreen(Y)[:12]:
        M, nb, ro, j = final(Y[i], roughY[i])
        solutions.append(dict(score=float(j[0]), cutoff=float(j[1]), nb_matched=int(j[2]), nb_predicted=int(j[3]), M=M,
                              M_rough=ro, nb_refined=nb, quad=[int(v) for v in quads[of[srcY[i]]]]))
    solutions.sort(key=lambda s: -s['score'])
    # second pass: a provisional cell of large index may still be a sub- or superlattice of the true one
    Z, k = _normalised((np.array([s['M'] for s in solutions[:3]])[:, None] @ SUPERCELLS[None]).reshape(-1, 3, 3))
    Zr = (np.array([s['M_rough'] for s in solutions[:3]])[:, None] @ SUPERCELLS[None]).reshape(-1, 3, 3)[k]
    of3 = np.repeat(np.arange(min(3, len(solutions))), len(SUPERCELLS))[k]
    for i in prescreen(Z)[:5]:
        M, nb, ro, j = final(Z[i], Zr[i])
        if j[0] > solutions[0]['score'] + 1e-6:
            solutions.insert(0, dict(score=float(j[0]), cutoff=float(j[1]), nb_matched=int(j[2]),
                                     nb_predicted=int(j[3]), M=M, M_rough=ro, nb_refined=nb,
                                     quad=solutions[of3[i]]['quad']))
            break
    return solutions


def _search_intensity(q, detector, emax, X, J, quads, of, tol, tol_final, grid, grid2, ecut, score, nfull, chance2,
                      nb_refined, say):
    """same as _search_jaccard(), with the intensity-aware score (unknowncell_score)"""
    from LaueTools.unknowncell_score import IntensityScore
    S, center = IntensityScore(q, detector, emax), detector.rot[2]
    order = np.argsort(-J[:, 4], kind='stable')[:20 * nb_refined]
    cand, done = [], set()
    for i, key in zip(order, _cell_keys(X[order])):
        if key not in done:
            done.add(key)
            cand.append(i)
    cand = cand[:nb_refined]
    say('intensity-aware score')
    R, src, rough = [], [], []
    for i in cand:
        M = _reduce(X[i])
        ro = X[i] @ np.round(np.linalg.inv(X[i]) @ M)
        for t in (1.5 * tol, 0.6 * tol):
            M, _, ro = _refine(M, q, t, _nodes_hkl(M, ecut(min(400, 1.5 * len(q))), detector, grid, 1500), 2, center, ro)
        R.append(M)
        src.append(i)
        rough.append(ro)
    R, k = _normalised(np.array(R))
    src, rough = np.array(src)[k], np.array(rough)[k]
    if not len(R):
        return []

    def polish(Ms, srcs, ros, L):
        """refinement on the most probable nodes"""
        out = []
        for M, i, ro, l in zip(Ms, srcs, ros, L):
            out.append((*S.refine(M, l[1], l[2], grid2, tol_final, 0.4 * tol_final, rough=ro), i))
        Mn, k = _normalised(np.array([v[0] for v in out]))
        return Mn, np.array([v[4] for v in out])[k], np.array([v[3] for v in out])[k], np.array([v[2] for v in out])[k], \
            np.array([v[1] for v in out])[k]
    L = S(R, grid2, tol_final, 0.4 * tol_final)
    b = np.argsort(-L[:, 0], kind='stable')[:60]
    R, src, rough, _, _ = polish(R[b], src[b], rough[b], L[b])
    solutions = []
    for nb in (12, 3):
        say('sub- and superlattices')
        L = S(R, grid2, tol_final, 0.25 * tol_final)
        b = np.argsort(-L[:, 0], kind='stable')[:nb]
        Y, k = _normalised((R[b][:, None] @ SUPERCELLS[None]).reshape(-1, 3, 3))
        src = np.repeat(src[b], len(SUPERCELLS))[k]
        rough = (rough[b][:, None] @ SUPERCELLS[None]).reshape(-1, 3, 3)[k]
        L = S(Y, grid2, tol_final, 0.25 * tol_final)
        keep, done = [], set()
        order = np.argsort(-L[:, 0], kind='stable')[:200]
        for i, key in zip(order, _cell_keys(Y[order])):
            if key not in done:
                done.add(key)
                keep.append(i)
        b = np.array(keep[:24])
        R, src, rough, sig, _ = polish(Y[b], src[b], rough[b], L[b])
    solutions = []
    for M, i, ro, s in zip(R, src, rough, sig):
        l = S(M[None], grid2, tol_final, s, 16, 16)[0]
        M, nb, s, ro = S.refine(M, l[1], l[2], grid2, tol_final, s, rough=ro)
        l = S(M[None], grid2, tol_final, s, ks=l[1] * np.exp(np.linspace(-.15, .15, 61)), nb_thresholds=24)[0]
        M, nb, s, ro = S.refine(M, l[1], l[2], grid2, tol_final, s, rough=ro)
        H, w = S.assign(M, l[1], l[2], grid2, tol_final, s)
        j = score(M[None], nfull, grid2, chance2)[0]
        solutions.append(dict(hkl=H, weight=w, score=float(l[0] / len(q)), llr=float(l[0]), cutoff=float(j[1]), jaccard=float(j[0]), nb_matched=int(l[3]),
                              nb_predicted=int(round(l[6])), M=M, M_rough=ro, nb_refined=nb, sigma=s, scale=float(l[1]) / HC,
                              threshold=float(l[2]), background=float(l[5]), quad=[int(v) for v in quads[of[i]]]))
    solutions.sort(key=lambda s: -s['llr'])
    return solutions[:12]


def _trust(result, scoring):
    """'reliable', 'doubtful' or 'not reliable' (440 degraded simulated patterns with the intensity-aware score: 97 %, 77 % and
    13 % of correct lattices). Jaccard: simple limit on the score"""
    if scoring != 'intensity':
        return 'reliable' if result['score'] >= 0.4 else 'doubtful' if result['score'] >= 0.25 else 'not reliable'
    result['margin'] = next((result['llr'] - s['llr'] for s in result['solutions'][1:]
                             if not compare_lattices(s['M'], result['M'])['same']), np.inf)
    perspot = result['llr'] / max(result['nb_matched'], 1)
    if perspot > 6 and result['margin'] > 10 and result['nb_matched'] >= 15:
        return 'reliable'
    return 'doubtful' if perspot > 5 and result['margin'] > 3 else 'not reliable'


def index_unknown(q: np.ndarray, detector: DetectorMap, emax: float = EMAX_DEFAULT, nb_top: int = 10, nb_refined: int = 600,
                  nb_threads: int = 8, spots: Optional[Sequence[int]] = None,
                  progress: Optional[Callable[[str], None]] = None, ranker: Optional[str] = None,
                  scoring: str = 'jaccard') -> Dict:
    """lattice of unknown cell of a Laue pattern

    q: unit vectors of the spots (DetectorMap.q_from_xy()), sorted by decreasing intensity
    emax (keV): energy of the end of the pattern, used only for the absolute scale: clear gaps (gaps_end_energy()).
        Measured on well exposed patterns of Ge and Cu (BM32): 24 to 27 keV
    nb_top: nb of spots of the quadruplets; spots: these spots (default: the best ranked ones, rank_spots(),
    with the network `ranker`);
    with 4 spots only, coefficients of D up to 6 are tested instead of 3
    The nodes of each lattice are chosen by energy, not by indices (<= 120): a = b = 21, c = 4 needs indices up to 60
    scoring: 'jaccard' (default), or 'intensity' (unknowncell_score: a missing node costs the more, the stronger it is expected;
    positions weighted by their precision): about 3 times slower, much better for sparse patterns of large cells. The size then
    comes from the intensity model when less than COMPLETENESS of the spots are seen, from the clear gaps otherwise
    Returns dict: M (refined reciprocal basis, columns, primitive, Angstrom^-1), M_rough (same basis before refinement: exact
    solution of the 4 spots, same volume), nb_refined, rms_rough, rms_refined (deg, same nb_refined spots), score, trust
    ('reliable', 'doubtful', 'not reliable'), nb_matched, nb_predicted, quad (the 4 spots which gave the lattice), top (spots of the
    quadruplets), proba, cutoff, completeness (matched / predicted up to the end of the pattern), size_from ('clear gaps': lower
    limit if completeness is small, or 'intensity model'), size_other (ratio of the other estimate), size_cutoff (size from the
    energy cutoff of the score / size of the gaps), tolerance (deg), chance, cell (dict of conventional_cell()), solutions (best
    lattices), or M = None if no lattice is found. Intensity-aware: score = llr / nb of spots, llr, margin (to the best other
    lattice), sigma (deg), hkl, weight (per spot, basis M), jaccard, background (nb of spots out of the lattice)
    """
    check_emax(emax)
    say = progress if progress is not None else (lambda text: None)
    old = get_num_threads()
    try:
        set_num_threads(max(1, min(int(nb_threads), old)))
        out = dict(M=None, score=0., quad=None, top=[], solutions=[])
        if len(q) < 8:
            return dict(out, message='less than 8 spots')
        # tolerance reduced for dense patterns: at most ~6 % of the detector within tol of a spot
        tol = float(min(0.2, np.sqrt(0.06 * detector.solid_angle / DEG ** 2 / (np.pi * len(q)))))
        tol_final = min(0.1, 0.5 * tol + 0.02)
        say('ranking of the spots')
        order, proba = rank_spots(q, detector, ranker)
        top = choose_spots(q, order, nb_top) if spots is None else [int(s) for s in spots]
        say('lattices of the quadruplets')
        X, quads, of = four_spots_lattices(q, top, max_coef=3 if len(top) > 4 else 6)
        X, idx = _normalised(X) if len(X) else (X, np.zeros(0, int))
        of = of[idx] if len(X) else of
        out.update(top=top, proba=proba, tolerance=tol_final, nb_lattices=len(X))
        if not len(X):
            return dict(out, message='no quadruplet of spots out of common zones')
        grid, chance = detector.spots_map(q, tol)
        grid2, _ = detector.spots_map(q, tol_final)
        say('score of %d lattices' % len(X))
        center = detector.rot[2]

        def ecut(nb):
            """energy (/ HC) below which a lattice of volume 1 gives nb spots on the detector"""
            return 0.5 * np.cbrt(3.606 * nb / detector.sin3)

        def score(Ms, nb, g, p=chance):
            return _score_nodes(np.ascontiguousarray(Ms), ecut(nb), detector.sinmax, detector.rot, g, detector.half,
                                detector.step, len(q), p, int(2 * nb) + 50)
        nfull = int(min(2.5 * len(q), len(q) + 3000))
        n1 = int(np.clip(len(q), 30, NB1))
        chance2 = max(chance * (tol_final / tol) ** 2, 1e-3)
        J = score(X, n1, grid)
        if scoring == 'intensity':
            solutions = _search_intensity(q, detector, emax, X, J, quads, of, tol, tol_final, grid, grid2, ecut, score, nfull,
                                          chance2, nb_refined, say)
        else:
            solutions = _search_jaccard(q, detector, X, J, quads, of, tol, tol_final, grid, grid2, ecut, score, nfull, chance2,
                                        nb_refined, say)
        if not solutions:
            return dict(out, message='no lattice could be refined')
        for s in solutions:
            # size: the end of the pattern (edge of the clear gaps) has the energy emax. Direct lengths are multiplied by
            # HC end / emax (size_cutoff: ratio of the size given by the cutoff of the score to this size)
            end, s['completeness'] = gaps_end_energy(s['M'], q, detector, s['cutoff'], tol_final, grid2)
            s['size_cutoff'] = s['cutoff'] / end if end > 0 else 1.
            factor = HC * end / emax if end > 0 else 1.
            s['size_from'] = 'clear gaps'
            if 'scale' in s:                                # size of the intensity model: better if many spots are missing
                s['size_intensity'] = 1. / (s['scale'] * factor)
                if s['completeness'] < COMPLETENESS or end <= 0:
                    s['size_from'], s['size_other'] = 'intensity model', 1. / s['size_intensity']
                    factor = 1. / s['scale']
                else:
                    s['size_other'] = s['size_intensity']
            s['M'] = s['M'] / factor
            # 4-spot lattice: same volume as the refined one (the 4 directions give no size)
            s['M_rough'] = s['M_rough'] * np.cbrt(abs(np.linalg.det(s['M']) / np.linalg.det(s['M_rough'])))
        out.update(solutions[0], solutions=solutions, chance=chance)
        out['trust'] = _trust(out, scoring)
        if scoring == 'intensity':
            ok = out['weight'] > 0.5
            h = out['hkl'][ok]
        else:
            Mn = out['M'] / np.cbrt(abs(np.linalg.det(out['M'])))
            h, ok = _assign(out['M'], q, tol_final, _nodes_hkl(Mn, ecut(nfull), detector, grid2, 2 * nfull + 50), center)
        out['nb_refined'] = int(ok.sum())
        out['rms_rough'], out['rms_refined'] = [_rms_deg(m, h, q[ok]) if ok.any() else np.nan
                                                for m in (out['M_rough'], out['M'])]
        out['cell'] = conventional_cell(out['M'])
        return out
    finally:
        set_num_threads(old)


# --- results --------------------------------------------------------------------------------------------------------
def cell_of(A: np.ndarray) -> np.ndarray:
    """[a, b, c, alpha, beta, gamma] of direct vectors (rows)"""
    n = np.linalg.norm(A, axis=1)
    ang = [np.degrees(np.arccos(np.clip(A[i] @ A[j] / n[i] / n[j], -1, 1))) for i, j in ((1, 2), (0, 2), (0, 1))]
    return np.r_[n, ang]


def conventional_cell(M: np.ndarray, tol: float = 0.3) -> Dict:
    """crystal system, centring and conventional cell of a reciprocal basis M (columns), from its 2-fold axes (direct and
    reciprocal directions parallel within tol deg)

    Returns dict: system, centring, cell [a, b, c, alpha, beta, gamma], A (direct vectors, rows), primitive (reduced cell)
    """
    A = _reduce(np.linalg.inv(M).T.copy()).T               # rows: reduced direct vectors
    R = np.linalg.inv(A)                                   # columns: reciprocal vectors
    r = np.arange(-2, 3)
    I = np.array(np.meshgrid(r, r, r, indexing='ij')).reshape(3, -1).T
    I = I[np.any(I != 0, axis=1)]
    I = I[np.gcd.reduce(np.abs(I), axis=1) == 1]
    lead = np.where(I[:, 0] != 0, I[:, 0], np.where(I[:, 1] != 0, I[:, 1], I[:, 2]))
    half = I[lead > 0]
    T, G = half @ A, I @ R.T
    Tn, Gn = T / np.linalg.norm(T, axis=1)[:, None], G / np.linalg.norm(G, axis=1)[:, None]
    dot = half @ I.T
    ii, jj = np.where((Tn @ Gn.T > np.cos(tol * DEG)) & ((dot == 1) | (dot == 2)))
    axes = []
    for i in np.unique(ii):
        if not any(abs(Tn[i] @ a / np.linalg.norm(a)) > np.cos(2 * DEG) for a in axes):
            axes.append(T[i])
    n = len(axes)
    ax = np.array(axes) if n else np.zeros((0, 3))
    ln = np.linalg.norm(ax, axis=1) if n else np.zeros(0)
    u = ax / ln[:, None] if n else ax
    r = np.arange(-4, 5)
    W = np.array(np.meshgrid(r, r, r, indexing='ij')).reshape(3, -1).T
    W = W[np.any(W != 0, axis=1)]
    L = W @ A
    Ln = np.linalg.norm(L, axis=1)
    tolp = np.sin(1.5 * tol * DEG)
    perp = np.abs(u @ u.T) < tolp if n else np.zeros((0, 0), bool)
    system, conv = 'triclinic', A

    def right_handed(B):
        return B if np.linalg.det(B) > 0 else B * np.array([[1], [1], [-1]])
    if n == 9 and (perp.sum(1) == 4).sum() == 3:
        system, conv = 'cubic', ax[perp.sum(1) == 4]
    elif n == 7 and (perp.sum(1) == 6).sum() == 1:
        c = int(np.where(perp.sum(1) == 6)[0][0])
        o = sorted(np.where(perp[c])[0], key=lambda k: ln[k])
        a1 = ax[o[0]]
        b1 = min((s * ax[k] for k in o[1:] for s in (1, -1)), key=lambda v: abs(v @ a1 / np.linalg.norm(v) / ln[o[0]] + .5)
                 + abs(np.linalg.norm(v) / ln[o[0]] - 1))
        system, conv = 'hexagonal', np.array([a1, b1, ax[c]])
    elif n == 5 and (perp.sum(1) == 4).sum() == 1:
        c = int(np.where(perp.sum(1) == 4)[0][0])
        o = sorted(np.where(perp[c])[0], key=lambda k: ln[k])
        b1 = min((k for k in o if perp[o[0], k]), key=lambda k: ln[k], default=o[1])
        system, conv = 'tetragonal', np.array([ax[o[0]], ax[b1], ax[c]])
    elif n == 3 and perp.sum() == 6:
        system, conv = 'orthorhombic', ax[np.argsort(ln)]
    elif n == 3 and np.all(np.abs(np.abs(u @ u.T)[np.triu_indices(3, 1)] - .5) < 0.03):
        cdir = np.cross(u[0], u[1])
        cdir /= np.linalg.norm(cdir)
        k = np.where(np.abs(L @ cdir) / Ln > np.cos(1.5 * tol * DEG))[0]
        if len(k):
            b1 = min((s * ax[1] for s in (1, -1)), key=lambda v: abs(v @ ax[0] / np.linalg.norm(v) / ln[0] + .5))
            system, conv = 'rhombohedral', np.array([ax[0], b1, L[k[Ln[k].argmin()]]])
    elif n == 1:
        k = np.where(np.abs(L @ u[0]) / Ln < tolp)[0]
        k = k[np.argsort(Ln[k])]
        a1 = L[k[0]]
        rest = [L[j] for j in k[1:] if np.linalg.norm(np.cross(a1, L[j])) > 0.05 * Ln[k[0]] * Ln[j]]
        if rest:
            c1 = rest[0] if rest[0] @ a1 <= 0 else -rest[0]
            system, conv = 'monoclinic', np.array([a1, ax[0], c1])
    if system == 'triclinic':
        conv = conv if np.linalg.det(conv) > 0 else -conv
    elif system == 'monoclinic':                            # b reversed: beta kept
        conv = conv if np.linalg.det(conv) > 0 else conv * np.array([[1], [-1], [1]])
    else:
        conv = right_handed(np.array(conv))
    ratio = abs(np.linalg.det(conv) / np.linalg.det(A))
    body = conv.sum(0) / 2 @ np.linalg.inv(A)
    name = {1: 'P', 2: 'I' if np.abs(body - np.round(body)).max() < 0.1 else 'C/A/B', 3: 'R', 4: 'F'}.get(int(round(ratio)), '?')
    return dict(system=system, centring=name, cell=cell_of(conv), A=conv, primitive=cell_of(A), nb_axes=n)


def orientation_matrices(Mconv: np.ndarray):
    """UB (pure rotation), B0 (material matrix, CrystalParameters.calc_B_RR()) and cell of a right-handed reciprocal
    basis Mconv (columns a*, b*, c*): q = UB B0 hkl as in LaueTools, Mconv = UB B0"""
    cell = cell_of(np.linalg.inv(Mconv))
    B0 = np.asarray(CP.calc_B_RR(cell), float)
    return Mconv @ np.linalg.inv(B0), B0, cell


def matrix_text(m: np.ndarray, digits: int = 8) -> str:
    """matrix as a python list, to be copied in another software or in the LaueTools GUI: [[a, b, c], [d, e, f], [g, h, i]]"""
    return str((np.round(np.asarray(m, float), digits) + 0.).tolist())


def result_matrices(result: Dict, Mconv: Optional[np.ndarray] = None) -> Dict:
    """UB, B0, cell of a result of index_unknown(): in the conventional cell found (or for the reciprocal basis Mconv),
    to be used in LaueTools: grain = [np.eye(3), extinction, UB, material] with the lattice parameters `cell`"""
    Mc = np.linalg.inv(result['cell']['A']) if Mconv is None else Mconv
    UB, B0, cell = orientation_matrices(Mc)
    return dict(UB=UB, B0=B0, cell=cell, system=result['cell']['system'], centring=result['cell']['centring'])


def compare_lattices(M: np.ndarray, Mtrue: np.ndarray, tol: float = 0.03) -> Dict:
    """relation between the found lattice M and the true primitive one (both reciprocal bases, scale ignored)

    Returns dict: same (bool), relation (text), X (integer matrix: M X ~ Mtrue, if same), scale (found / true lengths)
    """
    R, Rt = _reduce(np.array(M, float, order='C')), _reduce(np.array(Mtrue, float, order='C'))
    Ua, Ub = np.round(np.linalg.inv(M) @ R), np.round(np.linalg.inv(Mtrue) @ Rt)
    X = np.linalg.inv(R) @ Rt                              # reduced bases: errors not amplified by large indices
    det = abs(np.linalg.det(X))
    scale = float(np.cbrt(det))                            # found direct lengths / true ones
    Xs = X / np.cbrt(det)
    if np.abs(Xs - np.round(Xs)).max() < tol:
        return dict(same=True, relation='same lattice', X=np.round(Ua @ np.round(Xs) @ np.linalg.inv(Ub)), scale=scale)
    for n in range(2, 9):
        for Z, text in ((Xs * np.cbrt(n), 'the found direct cell is %d times too large (true reciprocal lattice: '
                         'one node out of %d of the found one)'), (np.linalg.inv(Xs) * np.cbrt(n),
                        'the found direct cell is %d times too small (%d times too few reciprocal nodes)')):
            if np.abs(Z - np.round(Z)).max() < 2 * tol and int(round(abs(np.linalg.det(np.round(Z))))) == n:
                return dict(same=False, relation=text % (n, n), X=None, scale=None)
    return dict(same=False, relation='unrelated lattice', X=None, scale=None)


def rough_conventional_cell(M: np.ndarray, M_rough: np.ndarray, A: np.ndarray) -> np.ndarray:
    """cell of M_rough with the same integer combinations as the conventional cell A (rows) of M (conventional_cell())"""
    return cell_of(np.round(A @ M) @ np.linalg.inv(M_rough))


def basis_in_setting(M: np.ndarray, X: np.ndarray, Mprim: np.ndarray, Mconv: np.ndarray) -> np.ndarray:
    """reciprocal basis of the found lattice M in the setting of the true conventional basis Mconv (X, Mprim:
    compare_lattices())"""
    T = np.round(np.linalg.inv(Mprim) @ Mconv * 24) / 24     # conventional reciprocal vectors on the primitive ones
    return M @ X @ T


def cell_in_setting(M: np.ndarray, X: np.ndarray, Mprim: np.ndarray, Mconv: np.ndarray) -> np.ndarray:
    """cell [a, b, c, alpha, beta, gamma] of basis_in_setting()"""
    return cell_of(np.linalg.inv(basis_in_setting(M, X, Mprim, Mconv)))


def predicted_spots(M: np.ndarray, detector: DetectorMap, emax: float, nmax: int = 36) -> Dict:
    """spots of the lattice M (true scale) up to emax: x, y, q, hkl, energy"""
    Mr = _reduce(np.asarray(M, float))
    H = _hkls(nmax)
    G = H @ Mr.T
    n = np.linalg.norm(G, axis=1)
    ok = np.abs(G @ KI) > 1e-9
    H, G, n = H[ok], G[ok], n[ok]
    s = np.where(G @ KI < 0, 1, -1)[:, None]
    q, en = G / n[:, None] * s, HC * n ** 2 / (2 * np.abs(G @ KI))
    k = en <= emax * (1 + 1e-6)
    q, en, H = q[k], en[k], (H * s)[k]
    x, y, on = detector.xy_from_q(q)
    return dict(x=x[on], y=y[on], q=q[on], hkl=H[on].astype(int), energy=en[on], basis=Mr)
