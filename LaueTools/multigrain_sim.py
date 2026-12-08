# -*- coding: utf-8 -*-
r"""
Test of the indexing of a Laue pattern made of SEVERAL grains of a KNOWN cell (twins, variants of a martensite,
random grains) on simulated patterns: notebooks/3_indexing/x15_multigrain_indexing_test.ipynb (GUI: multigrain_gui)

1. simulate_grains(): grains of one material, orientations related by laws (twin: rotation about a direct [uvw] or
   reciprocal (hkl) axis; variants of a cubic parent: parent_variants(); pseudo-symmetric settings) or random, volume
   fractions; intensities of LaueTools.spotintensity (BM32 spectrum, |F|^2 of random atoms of one element, absorption),
   detection limit, spots closer than `merge` pixels unresolved (one spot), noise, missing and false spots
2. index_lauetools(): the usual LaueTools indexing (indexing_batch.index_refine, nbGrainstoFind grains): the spots of
   each grain found are removed before searching the next one
3. index_without_removal(): multigrain.detect_grains() on ALL the spots, candidates = grains of 2. and their images by
   the laws (generic_laws(): low-index 2-, 3-, 4-fold rotations; parent variants; settings), then refinement of each
   grain on its own spots (multigrain.refine_exclusive())
4. compare(): each simulated grain found or not (misorientation < tol), false grains, spots, pixdev, strain error
   (no strain simulated: the von Mises strain of a refined grain is its error)

Lauetools project
"""
import itertools
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from LaueTools import unknowncell as UC

DEG = np.pi / 180.


# --- orientation relations ------------------------------------------------------------------------------------------
def B_matrix(lattice) -> np.ndarray:
    """B0 matrix (3x3, reciprocal basis vectors) of the lattice parameters (a, b, c, alpha, beta, gamma)"""
    from LaueTools.CrystalParameters import calc_B_RR
    return np.asarray(calc_B_RR([float(v) for v in lattice]), float)


def axis_rotation(B, indices, angle: float, kind: str = 'direct') -> np.ndarray:
    """rotation (crystal cartesian frame) of angle (deg) about a direct [uvw] or reciprocal (hkl) axis"""
    v = np.linalg.inv(B).T @ np.asarray(indices, float) if kind == 'direct' else B @ np.asarray(indices, float)
    return Rotation.from_rotvec(np.radians(angle) * v / np.linalg.norm(v)).as_matrix()


def lattice_rotations(lattice) -> List[np.ndarray]:
    """proper rotations of the lattice (crystal cartesian frame)"""
    from LaueTools import multigrain as MG
    B = B_matrix(lattice)
    return [B @ X @ np.linalg.inv(B) for X in MG.lattice_operations(lattice) if np.linalg.det(X) > 0]


def _angle(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def distinct_rotations(rotations: Sequence[np.ndarray], lattice, tol: float = 0.5,
                       include_identity: bool = False) -> List[np.ndarray]:
    """rotations G (orientation U G of a grain of orientation U) giving distinct orientations (lattice symmetry).
    include_identity: G equivalent to the identity kept (in its order), else left out"""
    ops = lattice_rotations(lattice)
    out = [] if include_identity else [np.eye(3)]
    for G in rotations:
        if all(min(_angle(H.T @ G @ O) for O in ops) > tol for H in out):
            out.append(np.asarray(G, float))
    return out if include_identity else out[1:]


def describe_rotation(G, lattice) -> str:
    """smallest rotation equivalent to G (lattice symmetry): angle (deg) and direct axis [uvw] of the crystal"""
    ops = lattice_rotations(lattice)
    R = min((O @ G for O in ops), key=_angle)
    a = _angle(R)
    if a < 1e-3:
        return '0 deg'
    rv = Rotation.from_matrix(R).as_rotvec()
    uvw = np.linalg.solve(np.linalg.inv(B_matrix(lattice)).T, rv / np.linalg.norm(rv))
    uvw = uvw / np.abs(uvw).max()
    return '%.1f deg about [%s]' % (a, ' '.join('%.2f' % v for v in uvw))


def parent_variants(lattice, parent_basis) -> List[np.ndarray]:
    """orientation variants of a product phase from ONE cubic parent crystal: rotations G_k (crystal cartesian frame of
    variant 0) of the distinct variants, k = 0 ... n-1, in the order of the 24 cubic rotations (entries -1, 0, 1,
    itertools.product order); the variant equivalent to the identity is the reference variant

    parent_basis: rows = direct vectors a, b, c of the product cell in units of the cubic parent cell, e.g. NiMnGa 5M
    of LaueTools (a // [110]/2, b // [001], c // 5 [1-10]/2): [[.5, .5, 0], [0, 0, 1], [2.5, -2.5, 0]]. The cubic axes
    in the product frame: nearest rotation to the given correspondence (the product lattice is slightly distorted)"""
    from scipy.linalg import polar
    B = B_matrix(lattice)
    A = np.linalg.inv(B).T                              # direct vectors (columns) in the crystal cartesian frame
    P = np.asarray(parent_basis, float).T               # same vectors (columns) in cubic units
    C = polar(A @ np.linalg.inv(P))[0]                  # cubic axes (columns) in the product frame
    cubic = [R for R in (np.reshape(v, (3, 3)).astype(float) for v in itertools.product((-1, 0, 1), repeat=9))
             if abs(np.linalg.det(R) - 1) < 1e-6 and np.allclose(R @ R.T, np.eye(3))]   # 24, fixed order
    return distinct_rotations([C @ R @ C.T for R in cubic], lattice, tol=1., include_identity=True)


def pseudo_settings(lattice, tol: float = 0.03) -> List[np.ndarray]:
    """rotations of the nearly equivalent settings of a pseudo-symmetric cell (multigrain.pseudo_operations()):
    orientations hard to tell apart from the first one (e.g. NiMnGa 5M with beta = 90.3 deg)"""
    from LaueTools import multigrain as MG
    from scipy.linalg import polar
    B = B_matrix(lattice)
    rots = [polar(B @ X @ np.linalg.inv(B))[0] for X in MG.pseudo_operations(lattice, tol)]
    return distinct_rotations(rots, lattice)


def generic_laws(lattice, max_index: int = 2) -> List[np.ndarray]:
    """candidate twin / variant laws which do not use the truth: rotations of 180 deg about the direct and reciprocal
    axes of indices <= max_index, of +-90, +-60 and +-120 deg about those of indices <= 1, distinct orientations"""
    B = B_matrix(lattice)
    r = range(-max_index, max_index + 1)
    out = []
    for v in itertools.product(r, repeat=3):
        v = np.array(v)
        if not v.any() or np.gcd.reduce(np.abs(v)) != 1:
            continue
        angles = (180,) if np.abs(v).max() > 1 else (180, 90, -90, 60, -60, 120, -120)
        for kind in ('direct', 'reciprocal'):
            out.extend(axis_rotation(B, v, a, kind) for a in angles)
    return distinct_rotations(out, lattice)


def relation(text: str, lattice, rng=None, variants: Optional[Sequence[np.ndarray]] = None) -> np.ndarray:
    """rotation G (crystal frame of grain 0, orientation U0 G) from a text: 'random', '60 [1 1 1]' (direct axis),
    '180 (1 1 2)' (reciprocal axis), 'variant 3' (parent_variants() given in `variants`), 'setting 1'
    (pseudo_settings())"""
    t = text.strip().lower()
    rng = np.random.default_rng() if rng is None else rng
    if t in ('', 'random'):
        return None
    if t.startswith('variant'):
        if not variants:
            raise ValueError('variant: give the parent basis (cubic parent) first')
        k = int(t.split()[1])
        if not 0 <= k < len(variants):
            raise ValueError('variant %d: %d variants (0 to %d)' % (k, len(variants), len(variants) - 1))
        return variants[k]
    if t.startswith('setting'):
        s = pseudo_settings(lattice)
        k = int(t.split()[1])
        if not 1 <= k <= len(s):
            raise ValueError('setting %d: %d pseudo-symmetric settings (1 to %d)' % (k, len(s), len(s)))
        return s[k - 1]
    for o, c, kind in (('[', ']', 'direct'), ('(', ')', 'reciprocal')):
        if o in t:
            angle = float(t.split(o)[0])
            idx = [float(v) for v in t.split(o)[1].split(c)[0].replace(',', ' ').split()]
            if len(idx) != 3:
                raise ValueError('3 indices expected in %s' % text)
            return axis_rotation(B_matrix(lattice), idx, angle, kind)
    raise ValueError("relation not understood: %s (random, '60 [1 1 1]', '180 (1 1 2)', 'variant 3', 'setting 1')" % text)


# --- simulation -----------------------------------------------------------------------------------------------------
def simulate_grains(lattice, extinction: str, rotations: Sequence[np.ndarray], fractions: Sequence[float],
                    detector: UC.DetectorMap, emax: float = 20., emin: float = 5., noise: float = 0.3,
                    nb_strongest: int = 0, missing: float = 0., nb_false: int = 0, merge: float = 1.5,
                    intensity_model: Optional[Dict] = None, shared_tol: float = 3., rng=None,
                    atoms: Optional[Sequence] = None) -> Dict:
    """Laue pattern of several grains (orientation matrices `rotations`, volume fractions `fractions`)

    intensity_model: options of spotintensity (element, depths, limit: detection limit / brightest spot of the
    pattern, block, scatter); None: {'element': 'Cu'}. atoms: [(element, fractional position), ...] of the cell (e.g.
    compound_intensity.ni2mnga_5m_atoms()): intensities of compound_intensity (kinematic, thick crystal, harmonics)
    instead of random atoms of one element: needed for modulated or large cells, whose weak satellites would
    otherwise be as strong as the main reflections. Spots of all the grains closer than `merge` pixels: one spot
    (the brightest). Returns dict x, y, q, tth, chi, logi (ln I / brightest), owner (grain of the spot, -1: false
    spot), shared (another grain has a spot within shared_tol pixels), grains: list of dict U, M (UB B0), x_all,
    y_all (all its spots before detection), nb (spots given to the indexer), nb_own (spots farther than shared_tol
    from the other grains)"""
    from LaueTools import LaueGeometry as LG
    from LaueTools import spotintensity as SI
    from scipy.spatial import cKDTree
    rng = np.random.default_rng() if rng is None else rng
    im = dict(dict(element='Cu'), **(intensity_model or {}))
    limit = im.pop('limit', SI.DETECTION_LIMIT)
    seed = int(rng.integers(1 << 30))
    xs, ys, ls, own, grains = [], [], [], [], []
    for k, (U, f) in enumerate(zip(rotations, fractions)):
        p = UC.simulate(lattice, U, detector, emax=emax, emin=emin, extinction=extinction, noise=0.,
                        protect_important=False, rng=np.random.default_rng(seed + k),
                        intensity_model=None if atoms is not None else dict(im, limit=0., seed=seed))
        if atoms is not None:                         # intensities of the real structure (several elements)
            from LaueTools import compound_intensity as CI
            from LaueTools import LaueGeometry as LG2
            tth, chi = LG2.calc_uflab(p['x'], p['y'], list(detector.calib), returnAngles=1,
                                      pixelsize=detector.pixelsize)[:2]
            terms = CI.spot_terms(p['hkl'], p['energy'], tth, chi, atoms, lattice, emax)
            li = CI.log_intensity(terms, 0., np.inf) + rng.normal(0, 1, len(p['x'])) * im.get('scatter', SI.RESIDUAL_STD)
            ok = np.isfinite(li)
            for key in ('x', 'y'):
                p[key] = p[key][ok]
            p['logi'] = li[ok] - li[ok].max()
        grains.append(dict(U=np.asarray(U, float), M=p['M'], x_all=p['x'], y_all=p['y'], fraction=float(f)))
        xs.append(p['x'])
        ys.append(p['y'])
        ls.append(p['logi'] + np.log(max(float(f), 1e-9)))
        own.append(np.full(len(p['x']), k))
    x, y, li, owner = (np.concatenate(v) for v in (xs, ys, ls, own))
    o = np.argsort(-li)
    x, y, li, owner = x[o], y[o], li[o], owner[o]
    keep = np.ones(len(x), bool)                     # unresolved spots: the brightest one is kept
    if len(x) > 1 and merge > 0:
        tree = cKDTree(np.c_[x, y])
        for i, j in sorted(tree.query_pairs(merge)):
            if keep[i]:
                keep[j] = False
    x, y, li, owner = x[keep], y[keep], li[keep], owner[keep]
    li = li - li.max() if len(li) else li
    if limit > 0:                                     # detection limit relative to the brightest spot of the pattern
        seen = rng.random(len(x)) < SI.detection_probability(li, np.log(limit))
        x, y, li, owner = x[seen], y[seen], li[seen], owner[seen]
    if nb_strongest:
        x, y, li, owner = x[:nb_strongest], y[:nb_strongest], li[:nb_strongest], owner[:nb_strongest]
    if missing:
        k = rng.random(len(x)) >= missing
        x, y, li, owner = x[k], y[k], li[k], owner[k]
    x = x + rng.normal(0, 1, len(x)) * noise
    y = y + rng.normal(0, 1, len(y)) * noise
    if nb_false:
        x = np.r_[x, rng.uniform(0, detector.nx, nb_false)]
        y = np.r_[y, rng.uniform(0, detector.ny, nb_false)]
        li = np.r_[li, rng.uniform(li.min() if len(li) else -5., (li.min() if len(li) else -5.) + 2., nb_false)]
        owner = np.r_[owner, np.full(nb_false, -1)]
        vis = detector.visible(x, y)
        vis[:len(vis) - nb_false] = True
        x, y, li, owner = x[vis], y[vis], li[vis], owner[vis]
    shared = np.zeros(len(x), bool)
    for k, g in enumerate(grains):
        others = [np.c_[h['x_all'], h['y_all']] for j, h in enumerate(grains) if j != k and len(h['x_all'])]
        if not others:
            continue
        d = cKDTree(np.concatenate(others)).query(np.c_[x, y])[0]
        shared |= (owner == k) & (d < shared_tol)
        g['nb'] = int((owner == k).sum())
        g['nb_own'] = int(((owner == k) & (d >= shared_tol)).sum())
    if len(grains) == 1:
        grains[0]['nb'] = grains[0]['nb_own'] = int((owner == 0).sum())
    tth, chi = LG.calc_uflab(x, y, list(detector.calib), returnAngles=1, pixelsize=detector.pixelsize)[:2]
    return dict(x=x, y=y, q=detector.q_from_xy(x, y), tth=np.asarray(tth, float), chi=np.asarray(chi, float),
                logi=li, owner=owner, shared=shared, grains=grains, lattice=[float(v) for v in lattice],
                extinction=extinction, emax=float(emax))


def write_cor(pattern: Dict, detector: UC.DetectorMap, folder, stem: str = 'img_0000') -> Path:
    """.cor file of a simulated pattern (EIGER_4MCdTe calibration of the detector), intensities 1e6 I / brightest"""
    from LaueTools import IOLaueTools as IOLT
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    c = detector.calib
    param = dict(dd=c[0], xcen=c[1], ycen=c[2], xbet=c[3], xgam=c[4], pixelsize=detector.pixelsize,
                 xpixelsize=detector.pixelsize, ypixelsize=detector.pixelsize, CCDLabel='EIGER_4MCdTe',
                 framedim=detector.framedim, detectordiameter=3 * max(detector.framedim) * detector.pixelsize,
                 kf_direction='Z>0')
    IOLT.writefile_cor(stem, pattern['tth'], pattern['chi'], pattern['x'], pattern['y'],
                       1e6 * np.exp(pattern['logi']), param=param, dirname_output=str(folder), overwrite=1)
    return folder / (stem + '.cor')


# --- indexing -------------------------------------------------------------------------------------------------------
_PARAMS = {}


def indexing_params(lattice, extinction: str, nb_grains: int, emax: float, emax_MR: Optional[float] = None,
                    folder=None, indexing: Optional[dict] = None):
    """IndexRefineParams of LaueTools for the test cell (LUT built once per cell, extinction, emax_MR and options).
    indexing: keys of the section 'indexing' of a configuration (e.g. that of a measured map: dict_indexrefine,
    refinement_steps, stop_Nb_Matches ...)"""
    import dataclasses
    from LaueTools import indexing_batch as IB
    emax_MR = min(float(emax), 20.) if emax_MR is None else float(emax_MR)
    key = (tuple(float(v) for v in lattice), extinction, emax_MR, repr(indexing))
    if key not in _PARAMS:
        cfg = IB.load_config(IB.TEMPLATE_CONFIG, overrides={
            'scan': {'cor_folder': str(folder or '.'), 'prefix': 'img_', 'CCDLabel': 'EIGER_4MCdTe', 'mapdims': None},
            'output': {'fit_folder': str(folder or '.')},
            'material': {'key_material': 'TESTCELL', 'mymaterials': {'TESTCELL': ['TESTCELL', [float(v) for v in lattice], extinction]}},
            'indexing': dict(dict(indexing or {}), nbGrainstoFind=1, e_max=float(emax), e_max_MR=emax_MR),
            'run': {'nb_cpus': 1, 'usepreviousUB': False}})
        _PARAMS[key] = IB.params_from_config(cfg, verboselevel=0)
    return dataclasses.replace(_PARAMS[key], nbGrainstoFind=int(nb_grains), e_max=float(emax),
                               fit_folder=str(folder) if folder else _PARAMS[key].fit_folder)


def index_lauetools(corfile, params) -> List[dict]:
    """LaueTools indexing (spots of each grain found removed before the next one): grains UB, nb, pixdev, path"""
    from LaueTools import indexing_batch as IB
    try:
        IB.index_refine(str(corfile), params)
    except Exception as err:                    # no grain: index_refine may raise
        print('LaueTools indexing: %s' % err)
    return IB.fitfile_grains(params.fit_folder, Path(corfile).stem)


def index_without_removal(corfile, params, first: Sequence[np.ndarray], laws: Sequence[np.ndarray],
                          max_grains: int, options: Optional[dict] = None) -> List[dict]:
    """grains found on ALL the spots among `first` (UB, e.g. index_lauetools()) and their images by the laws, refined
    on their own spots: grains UB, nb, pixdev, path"""
    from LaueTools import indexing_batch as IB
    from LaueTools import multigrain as MG
    o = dict(dict(max_grains=int(max_grains)), **(options or {}))
    cor = MG.read_cor(corfile)
    lattice, extinction = MG.material(params)
    grains = MG.detect_grains(cor, list(first), lattice, extinction, params.e_min, params.e_max_MR, laws, o)
    if not grains:
        return []
    if o.get('check_settings', True):            # pseudo-symmetric cell: setting of smallest deviatoric strain
        pops = MG.pseudo_operations(lattice, o.get('pseudo_tol', 0.03))
        for g in grains:
            if pops:
                g['UB'] = MG.best_setting(g['UB'], lattice, pops)[0]
    MG.refine_exclusive(corfile, grains, params, params.fit_folder, list(range(len(grains))), cor, o)
    return IB.fitfile_grains(params.fit_folder, Path(corfile).stem)


def compare(found: Sequence[dict], pattern: Dict, tol: float = 0.3) -> Dict:
    """simulated grains found (misorientation < tol deg) and false grains. Returns dict grains (per simulated grain:
    found, misorientation deg, nb, pixdev, von_mises 1e-3 = strain error), false (nb of grains matching none),
    found_all. A grain within tol of a simulated one only through a pseudo-symmetric setting of the cell
    (multigrain.pseudo_operations()) counts as 'wrong setting' (same lattice, wrong orientation: false strain)"""
    from LaueTools import multigrain as MG
    lattice = pattern['lattice']
    B = B_matrix(lattice)
    ops = MG.lattice_operations(lattice)
    pops = ops + [X for P in MG.pseudo_operations(lattice) for X in (P, -P)]
    rows, used = [], set()
    for g in pattern['grains']:
        best = (180., None)
        for i, f in enumerate(found):
            m = MG.misorientation(np.asarray(f['UB'], float), g['U'], B, ops)
            if m < best[0]:
                best = (m, i)
        row = dict(found=bool(best[0] < tol), misorientation=round(best[0], 3), nb=np.nan, pixdev=np.nan,
                   von_mises=np.nan, wrong_setting=False)
        if best[0] >= tol and pops is not ops and found:
            mp = [MG.misorientation(np.asarray(f['UB'], float), g['U'], B, pops) for f in found]
            row['wrong_setting'] = bool(min(mp) < tol)
        if best[0] < tol:
            used.add(best[1])
            f = found[best[1]]
            s = MG.read_fit_strain(f['path']) if f.get('path') else {'von_mises': np.nan}
            row.update(nb=f['nb'], pixdev=round(float(f['pixdev']), 3), von_mises=round(float(s['von_mises']), 3))
        rows.append(row)
    false = sum(1 for i in range(len(found)) if i not in used)
    return dict(grains=rows, false=false, found_all=all(r['found'] for r in rows))


def run_test(pattern: Dict, detector: UC.DetectorMap, methods=('lauetools', 'no removal'), laws=None,
             emax_MR: Optional[float] = None, folder=None, nb_grains: Optional[int] = None,
             indexing: Optional[dict] = None, options: Optional[dict] = None, keep: bool = False) -> Dict:
    """write the pattern as a .cor file, index it with the methods, compare with the truth.
    laws: candidate laws of 'no removal' (None: generic_laws()). nb_grains: grains searched (None: simulated ones).
    indexing: options of LaueTools (see indexing_params()); options: of multigrain (DEFAULTS).
    Returns {method: dict(grains=found, comparison=compare(), time=s)}"""
    n = len(pattern['grains']) if nb_grains is None else int(nb_grains)
    root = Path(folder) if folder else Path(tempfile.mkdtemp(prefix='multigrain_test_'))
    out = {}
    try:
        cor = write_cor(pattern, detector, root / 'cor')
        if laws is None:
            laws = generic_laws(pattern['lattice'])
        first = None
        for method in methods:
            fit = root / ('fit_' + method.replace(' ', '_'))
            shutil.rmtree(fit, ignore_errors=True)
            fit.mkdir(parents=True)
            t0 = time.time()
            p = indexing_params(pattern['lattice'], pattern['extinction'], n, pattern['emax'], emax_MR, fit, indexing)
            if method == 'lauetools':
                found = index_lauetools(cor, p)
                first = [g['UB'] for g in found]
            elif method == 'no removal':
                if first is None:                # grains of LaueTools as first candidates
                    tmp = root / 'fit_first'
                    shutil.rmtree(tmp, ignore_errors=True)
                    tmp.mkdir(parents=True)
                    import dataclasses
                    first = [g['UB'] for g in index_lauetools(cor, dataclasses.replace(p, fit_folder=str(tmp)))]
                found = index_without_removal(cor, p, first, laws, n, options) if first else []
            else:
                raise ValueError('method: lauetools or no removal')
            out[method] = dict(grains=found, comparison=compare(found, pattern), time=time.time() - t0)
    finally:
        if not keep and folder is None:
            shutil.rmtree(root, ignore_errors=True)
    return out
