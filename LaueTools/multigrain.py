# -*- coding: utf-8 -*-
"""
Several grains of a known material in each Laue pattern of a map (twins, variants, grains sharing spots), found
WITHOUT removing the spots of the grains already found, and refined on their own spots only.

For each image:

1. candidates: reference orientations (UB; on maps the grain-clusters screened at the image), and laws (rotations in
   the crystal frame: twins, variants) applied to the grains found
2. detection on ALL the spots: the candidate which explains the most spots not yet explained is kept, while this nb is
   >= min_new and above the chance level (random orientations, + nsigma std)
3. refinement of each grain with LaueTools (IB.index_refine from its UB, no indexing from scratch: strain, .fit file)
   on its own spots: the spots closer than tol_exclusive (pixel) to a predicted spot of another grain of the image
   are removed before (blacklist). Spots common or close to two grains never enter a refinement
4. labels consistent over the map: grain-cluster of the orientation segmentation; clusters closer than label_merge
   (deg, e.g. clusters splitting one domain along its orientation gradient) share one label (label_groups())

Maps: the workflow of the maps is cluster_strain_refinement.refine_clusters_map(..., multigrain={options}): orientation
segmentation of a previous indexation (pairs_refine_report.cluster_material()), screening of every grain-cluster on
every image, then at each image steps 2 - 3 above among the screened clusters (refine_grains_multigrain()). This module
gives the steps of one image (detect_grains(), best_setting(), refine_exclusive()), the references of the clusters
(references_from_clusters()), labels merged by orientation (label_groups()), maps from the grain table of the
refinement (cluster_maps()) and the comparison with the previous indexation (compare_previous_fits()).
Notebook: notebooks/3_indexing/x14_multigrain_map.ipynb. Test on simulated patterns: multigrain_sim.py (notebook 15).

    cfg = IB.load_config('configs/indexing.yaml')
    refs = MG.references_from_clusters(previous_fit_folder, cfg['material']['key_material'], cfg['scan']['mapdims'],
                                       cfg['scan']['prefix'])
    CSR.refine_clusters_map('configs/indexing.yaml', fit_folders={key_material: previous_fit_folder},
                            root=new_folder, multigrain={'min_new': 15})
    table = pd.read_csv(new_folder / 'grain_refinement' / f'grains_{key_material}.csv')
    maps = MG.cluster_maps(table, refs, nb_images, lattice)

Results of former versions (run_map(), .fit files <prefix><image>_g<label>.fit and multigrain_results.pickle) are read
by load_results() and grain_maps().
"""
import dataclasses
import multiprocessing as mp
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

DEFAULTS = dict(
    tol_match=2.5,        # pixel, observed spot explained by a predicted one
    tol_exclusive=3.,     # pixel, spots this close to a predicted spot of another grain are not refined
    emax_match=None,      # keV, energy max. of the predicted spots for detection (None: params.e_max_MR)
    min_new=15,           # min. nb of spots explained by a new grain only
    nsigma=6.,            # chance level: mean + nsigma std of random orientations
    nb_chance=8,          # nb of random orientations of the chance level
    max_grains=3,         # max. nb of grains per image
    min_matching_rate=1.,  # %, MinimumMatchingRate of the refinement of a detected grain (already checked vs chance)
    same_candidate=0.1,   # deg, candidates closer than this are tested once
    refinement_steps=None,  # None: those of params, or [[e_max keV, tolerance deg, min nb of matches], ...]
    check_settings=True,  # pseudo-symmetric lattice: setting of each grain with the smallest deviatoric strain
    pseudo_tol=0.03,      # relative tolerance on the metric of the pseudo-symmetric settings
    merge_angle=1.,       # deg, candidates closer than this to a grain already kept are ignored
    label_angle=5.,       # deg, max. misorientation to a reference to get its label
    neighbours=1,         # maps: refined UBs of the image and of its neighbours within this distance (map points) in
                          # the previous .fit files are candidates too (cluster means are too coarse to detect a grain)
    label_merge=1.,       # deg, references closer than this (single linkage) share one label (0: one label each)
)


# --- material, spots, prediction ---------------------------------------------------------------------------------
def material(params) -> tuple:
    """(lattice parameters, extinction) of params.key_material (params.mymaterials or LaueTools materials)"""
    key = params.key_material
    mine = params.mymaterials or {}
    if key in mine:
        v = mine[key]
        return [float(x) for x in v[1]], v[2]
    from LaueTools import dict_LaueTools as DictLT
    v = DictLT.dict_Materials[key]
    return [float(x) for x in v[1]], v[2]


def read_cor(path: Union[str, Path]) -> Dict:
    """spots and geometry of a .cor file: x, y, intensity, calib, pixelsize, dim"""
    from LaueTools import IOLaueTools as IOLT
    r = IOLT.readfile_cor(str(path), output_CCDparamsdict=True)
    if r is None:
        raise ValueError('no spot in %s' % path)
    ccd = r[7]
    return dict(x=np.asarray(r[3], float), y=np.asarray(r[4], float), intensity=np.asarray(r[5], float),
                calib=[float(v) for v in np.asarray(r[6], float)[:5]], pixelsize=float(IOLT.get_pixelsize(ccd)),
                dim=[int(v) for v in ccd.get('framedim')])


def predicted_xy(UB, lattice, extinction, cor: Dict, emin: float = 5., emax: float = 18.) -> np.ndarray:
    """pixel positions (n, 2) of the spots of a grain (q = UB B0 G*, LaueTools simulation, no harmonics)"""
    from LaueTools import lauecore as LAUE
    _, _, _, x, y, _ = LAUE.SimulateLaue_full_np(
        [np.eye(3), extinction, np.asarray(UB, float), 'M'], emin, emax, cor['calib'], pixelsize=cor['pixelsize'],
        dim=cor['dim'], detectordiameter=3 * max(cor['dim']) * cor['pixelsize'], removeharmonics=1,
        kf_direction='Z>0', dictmaterials={'M': ['M', list(lattice), extinction]})
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & (x < cor['dim'][1]) & (y > 0) & (y < cor['dim'][0])
    return np.c_[x[ok], y[ok]]


def distances(UB, lattice, extinction, cor: Dict, emin: float, emax: float) -> np.ndarray:
    """pixel, distance of each observed spot to the nearest predicted spot of the grain (inf: none predicted)"""
    from scipy.spatial import cKDTree
    p = predicted_xy(UB, lattice, extinction, cor, emin, emax)
    if len(p) == 0:
        return np.full(len(cor['x']), np.inf)
    return cKDTree(p).query(np.c_[cor['x'], cor['y']])[0]


def explained(UB, lattice, extinction, cor: Dict, tol: float, emin: float, emax: float) -> np.ndarray:
    """boolean per observed spot: closer than tol (pixel) to a predicted spot of the grain"""
    return distances(UB, lattice, extinction, cor, emin, emax) < tol


def chance_level(UB, lattice, extinction, cor: Dict, tol: float, emin: float, emax: float, nb: int = 8,
                 seed: int = 0) -> tuple:
    """mean, std of the nb of spots explained by random orientations (same lattice and spots)"""
    from scipy.spatial.transform import Rotation
    U = np.asarray(UB, float)
    n = [explained(U @ Rotation.random(random_state=seed + k).as_matrix(), lattice, extinction, cor, tol, emin,
                   emax).sum() for k in range(nb)]
    return float(np.mean(n)), float(np.std(n))


# --- orientations -------------------------------------------------------------------------------------------------
def lattice_operations(lattice) -> List[np.ndarray]:
    """integer matrices (on hkl) of the point group of the lattice (proper and improper)"""
    from LaueTools.CrystalParameters import calc_B_RR
    B = np.asarray(calc_B_RR(lattice), float)
    G = B.T @ B
    out = []
    for X in np.array(np.meshgrid(*[(-1, 0, 1)] * 9)).reshape(9, -1).T.reshape(-1, 3, 3):
        if abs(abs(np.linalg.det(X)) - 1) < .1 and np.allclose(X.T @ G @ X, G, rtol=1e-6, atol=1e-9):
            out.append(X.astype(float))
    return out


def misorientation(UBa, UBb, B, ops) -> float:
    """deg, smallest rotation between two orientations (UB: q = UB B G*) over the point group of the lattice"""
    Ma, Mb = np.asarray(UBa, float) @ B, np.linalg.inv(np.asarray(UBb, float) @ B)
    best = 180.
    for X in ops:
        D = Ma @ X @ Mb
        d = np.linalg.det(D)
        if d <= 0:
            continue
        D /= np.cbrt(d)
        best = min(best, float(np.degrees(np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1)))))
    return best


def pseudo_operations(lattice, tol: float = 0.03) -> List[np.ndarray]:
    """integer matrices X (on hkl, entries -1..1) with X^T G X equal to the metric G within tol (relative) but not
    exactly: settings of a pseudo-symmetric lattice (e.g. variants of a nearly cubic martensite)"""
    from LaueTools.CrystalParameters import calc_B_RR
    B = np.asarray(calc_B_RR(lattice), float)
    G = B.T @ B
    scale = np.sqrt(np.outer(np.diag(G), np.diag(G)))
    out = []
    for X in np.array(np.meshgrid(*[(-1, 0, 1)] * 9)).reshape(9, -1).T.reshape(-1, 3, 3):
        if abs(np.linalg.det(X) - 1) > .1:
            continue
        D = np.abs(X.T @ G @ X - G) / scale
        if D.max() < tol and not np.allclose(X.T @ G @ X, G, rtol=1e-6, atol=1e-9):
            out.append(X.astype(float))
    return out


def deviatoric_of(UB) -> np.ndarray:
    """deviatoric part of the stretch S of UB = R S (polar decomposition): ~ deviatoric strain (crystal frame)"""
    from scipy.linalg import polar
    _, S = polar(np.asarray(UB, float), side='left')
    S = S / np.cbrt(np.linalg.det(S))
    return S - np.eye(3)


def best_setting(UB, lattice, ops: Optional[Sequence[np.ndarray]] = None, tol: float = 0.03) -> tuple:
    """setting of a grain with the smallest deviatoric strain among UB and its pseudo-symmetric settings
    (UB' = UB B0 X B0^-1, same lattice): (UB', strain norm of UB', strain norm of UB). A refinement with a free
    deviatoric strain can converge to a wrong setting (wrong variant), the strain then absorbing the difference"""
    from LaueTools.CrystalParameters import calc_B_RR
    B = np.asarray(calc_B_RR(lattice), float)
    ops = pseudo_operations(lattice, tol) if ops is None else ops
    UB = np.asarray(UB, float)
    n0 = float(np.linalg.norm(deviatoric_of(UB)))
    best = (UB, n0)
    for X in ops:
        U2 = UB @ B @ X @ np.linalg.inv(B)
        n = float(np.linalg.norm(deviatoric_of(U2)))
        if n < best[1]:
            best = (U2, n)
    return best[0], best[1], n0


def law_rotation(axis, angle: float, B, kind: str = 'direct') -> np.ndarray:
    """rotation (crystal cartesian frame) of angle (deg) about a direct [uvw] or reciprocal (hkl) axis: twin or variant
    law, applied as UB @ law"""
    from scipy.spatial.transform import Rotation
    a = np.linalg.inv(B).T @ np.asarray(axis, float) if kind == 'direct' else B @ np.asarray(axis, float)
    return Rotation.from_rotvec(np.radians(angle) * a / np.linalg.norm(a)).as_matrix()


# --- previous indexation ------------------------------------------------------------------------------------------
_FIT_RE = re.compile(r'(\d+)_g(\d+)\.fit$')


def fit_ubs(folder: Union[str, Path], prefix: str, image: int, nbdigits: int = 4) -> List[dict]:
    """grains (UB, nb, pixdev) of the .fit files of an image in a folder (read only)"""
    from LaueTools import indexing_batch as IB
    folder = Path(folder)
    if not folder.exists():
        return []
    return IB.fitfile_grains(folder, '%s%0*d' % (prefix, nbdigits, image))


def neighbour_images(image: int, mapdims, distance: int) -> List[int]:
    """images within distance (map points) of image, itself first (mapdims: nb of points along fast, slow motors)"""
    nfast, nslow = int(mapdims[0]), int(mapdims[1])
    i, j = image % nfast, image // nfast
    out = [image]
    for dj in range(-distance, distance + 1):
        for di in range(-distance, distance + 1):
            if (di or dj) and 0 <= i + di < nfast and 0 <= j + dj < nslow:
                out.append((j + dj) * nfast + i + di)
    return out


def references_from_fitfiles(folder, prefix: str, images: Sequence[int], nbdigits: int = 4) -> List[np.ndarray]:
    """reference UBs: first grain of each given image (e.g. one image in each domain / variant)"""
    out = []
    for n in images:
        g = fit_ubs(folder, prefix, n, nbdigits)
        if not g:
            raise ValueError('no .fit file for image %d in %s' % (n, folder))
        out.append(np.asarray(g[0]['UB'], float))
    return out


def references_from_clusters(fit_folder, material: str, mapdims, prefix: str, threshold: float = 0.8,
                             min_cluster_size: int = 15, max_pixdev: Optional[float] = None, check_settings: bool = True,
                             pseudo_tol: float = 0.03, nbfiles_per_folder=None) -> List[dict]:
    """grain-clusters of a previous indexation (.fit files, read only) by the orientation segmentation of
    cluster_strain_refinement (pairs_refine_report.cluster_material(): spatially connected, misorientation <
    threshold deg, lattice symmetry; clusters >= min_cluster_size matrices), largest first: [{'cluster' (id of the
    segmentation, as in cluster_strain_refinement), 'UB' (mean orientation, in its setting of smallest deviatoric
    strain if check_settings), 'points', 'size', 'std_deg'}]. mapdims: (nb fast, nb slow)"""
    from LaueTools import pairs_refine_report as PRR
    from LaueTools import cluster_strain_refinement as CSR
    from LaueTools import dict_LaueTools as DictLT
    kw = {} if max_pixdev is None else {'max_pixdev': max_pixdev}
    res, an = PRR.cluster_material(fit_folder, material, (int(mapdims[1]), int(mapdims[0])), prefix, threshold,
                                   min_cluster_size, nbfiles_per_folder=nbfiles_per_folder, **kw)
    if res is None:
        return []
    reps = CSR.representative_matrices(res, an, min_cluster_size)
    lattice = DictLT.dict_Materials[material][1]
    pops = pseudo_operations(lattice, pseudo_tol) if check_settings else []
    out = []
    for cid, r in sorted(reps.items(), key=lambda kv: -kv[1]['points']):
        UB = np.asarray(r['mean'], float)
        if pops:
            UB = best_setting(UB, lattice, pops)[0]
        out.append(dict(cluster=int(cid), UB=UB, points=r['points'], size=r['size'], std_deg=r['std_deg']))
    return out


def B_of(lattice) -> np.ndarray:
    """B0 matrix (3x3, reciprocal basis vectors) of the lattice parameters (a, b, c, alpha, beta, gamma)"""
    from LaueTools.CrystalParameters import calc_B_RR
    return np.asarray(calc_B_RR([float(v) for v in lattice]), float)


def cluster_maps(table, references: Sequence[dict], nb_images: int, lattice, merge_angle: float = 1.,
                 min_spots: int = 20) -> Dict[int, dict]:
    """maps (1D over the images) per label from the grain table of cluster_strain_refinement (grains_<material>.csv:
    cluster, image, nb_indexed, pixdev, exx ... eyz (sample frame), UB, valid, duplicate): the clusters of references
    (references_from_clusters()) closer than merge_angle share one label (label_groups(): index of the first one).
    Valid, not duplicate grains with >= min_spots. Per label: nb, pixdev, dev (deviatoric strain, sample frame,
    1e-3), von_mises (1e-3), misorientation (deg, to the reference of the label), cluster (cluster at each image;
    one image with several clusters of a label: the grain with the most spots)"""
    import json
    B = B_of(lattice)
    ops = lattice_operations(lattice)
    groups = label_groups([r['UB'] for r in references], lattice, merge_angle)
    index = {int(r['cluster']): k for k, r in enumerate(references)}
    t = _valid_rows(table, min_spots)
    t = t[t['cluster'].isin(list(index))]
    out = {}
    for row in t.sort_values('nb_indexed').itertuples(index=False):   # most spots last: kept
        img = int(row.image)
        if img >= nb_images:
            continue
        label = groups[index[int(row.cluster)]]
        if label not in out:
            out[label] = dict(nb=np.zeros(nb_images), pixdev=np.full(nb_images, np.nan),
                              dev=np.full((nb_images, 3, 3), np.nan), von_mises=np.full(nb_images, np.nan),
                              misorientation=np.full(nb_images, np.nan), cluster=np.full(nb_images, -1))
        d = out[label]
        d['nb'][img], d['pixdev'][img], d['cluster'][img] = row.nb_indexed, row.pixdev, row.cluster
        if hasattr(row, 'exx') and np.isfinite(row.exx):
            e = np.array([[row.exx, row.exy, row.exz], [row.exy, row.eyy, row.eyz], [row.exz, row.eyz, row.ezz]])
            dev = 1e3 * (e - np.trace(e) / 3 * np.eye(3))
            d['dev'][img] = dev
            d['von_mises'][img] = float(np.sqrt(2. / 3. * np.sum(dev * dev)))
        d['misorientation'][img] = misorientation(np.asarray(json.loads(row.UB), float), references[label]['UB'], B, ops)
    return out


def _valid_rows(table, min_spots: int = 20):
    t = table
    if 'valid' in t:
        t = t[t['valid'].astype(bool)]
    if 'duplicate' in t:
        t = t[~t['duplicate'].astype(bool)]
    return t[t['nb_indexed'] >= min_spots]


def nb_grains_table(table, nb_images: int, min_spots: int = 20) -> np.ndarray:
    """nb of valid, not duplicate grains (>= min_spots) per image of a grain table of cluster_strain_refinement"""
    t = _valid_rows(table, min_spots)
    out = np.zeros(nb_images)
    img = t['image'].to_numpy(int)
    np.add.at(out, img[img < nb_images], 1)
    return out


def compare_previous_fits(pairs: Sequence[tuple], previous_fit_folder, prefix: str, nbdigits: int = 4, lattice=None,
                          threshold: float = 3., pseudo_tol: float = 0.03) -> dict:
    """images with one grain now: pairs (image, new .fit file) compared with the first grain of the previous .fit
    file: von Mises strain (10-3) before and now, nb of images above threshold (10-3), nb of previous grains in a wrong
    setting (lattice given: deviatoric norm divided by 2 or more in the best setting)"""
    pops = pseudo_operations(lattice, pseudo_tol) if lattice is not None else []
    before, now, corrected = [], [], 0
    for image, path in pairs:
        old = fit_ubs(previous_fit_folder, prefix, image, nbdigits)
        if not old:
            continue
        a, b = read_fit_strain(old[0]['path'])['von_mises'], read_fit_strain(path)['von_mises']
        if a is None or b is None:
            continue
        before.append(a)
        now.append(b)
        if pops:
            _, n1, n0 = best_setting(old[0]['UB'], lattice, pops)
            corrected += n0 > 2 * n1
    before, now = np.array(before), np.array(now)
    if not len(now):
        return dict(images=0)
    return dict(images=len(now), before=before, now=now, median_before=float(np.median(before)),
                median_now=float(np.median(now)), p90_before=float(np.percentile(before, 90)),
                p90_now=float(np.percentile(now, 90)), above_before=int((before > threshold).sum()),
                above_now=int((now > threshold).sum()), settings_corrected=int(corrected))


def roi_images(mapdims, fast: Optional[Sequence[int]] = None, slow: Optional[Sequence[int]] = None) -> List[int]:
    """images of a rectangle of the map: fast = (first, last + 1) point indices along the fast motor, slow the same
    along the slow motor (None: all). image = slow index * nb of fast points + fast index"""
    nfast, nslow = int(mapdims[0]), int(mapdims[1])
    i0, i1 = fast if fast is not None else (0, nfast)
    j0, j1 = slow if slow is not None else (0, nslow)
    return [j * nfast + i for j in range(max(0, j0), min(nslow, j1)) for i in range(max(0, i0), min(nfast, i1))]


# --- one image ----------------------------------------------------------------------------------------------------
def detect_grains(cor: Dict, candidates: Sequence[np.ndarray], lattice, extinction, emin: float, emax: float,
                  laws: Sequence[np.ndarray] = (), options: Optional[dict] = None) -> List[dict]:
    """grains of a pattern among candidate UBs, scored on ALL the spots (no spot removed): list of dict UB, nb (spots
    explained, within tol_match), nb_new (spots explained by this grain and farther than tol_exclusive from the
    predicted spots of the grains kept before: its own spots, those of its refinement), threshold"""
    from LaueTools.CrystalParameters import calc_B_RR
    o = dict(DEFAULTS, **(options or {}))
    if not len(candidates) or not len(cor['x']):
        return []
    B = np.asarray(calc_B_RR(lattice), float)
    ops = lattice_operations(lattice)
    cand = []
    for c in candidates:                       # duplicates (e.g. neighbour images of the same grain) tested once
        c = np.asarray(c, float)
        if all(misorientation(c, d, B, ops) > o['same_candidate'] for d in cand):
            cand.append(c)
    dist = [distances(c, lattice, extinction, cor, emin, emax) for c in cand]
    mean, std = chance_level(cand[0], lattice, extinction, cor, o['tol_match'], emin, emax, o['nb_chance'])
    thr = max(o['min_new'], mean + o['nsigma'] * std)
    grains, done = [], np.zeros(len(cor['x']), bool)
    while len(grains) < o['max_grains']:
        best = None
        for c, d in zip(cand, dist):
            new = int(((d < o['tol_match']) & ~done).sum())
            if new >= thr and (best is None or new > best[1]) and \
                    all(misorientation(c, g['UB'], B, ops) > o['merge_angle'] for g in grains):
                best = (c, new, d)
        if best is None:
            break
        grains.append(dict(UB=best[0], nb=int((best[2] < o['tol_match']).sum()), nb_new=best[1], threshold=round(thr, 1)))
        done |= best[2] < max(o['tol_match'], o['tol_exclusive'])   # spots near this grain: not new for the next ones
        for law in laws:                         # twins / variants of the grain kept
            c = best[0] @ law
            cand.append(c)
            dist.append(distances(c, lattice, extinction, cor, emin, emax))
    return grains


def label_groups(references: Sequence[np.ndarray], lattice, angle: float = 1.) -> List[int]:
    """label of each reference when references closer than angle (deg, single linkage) share one label: the smallest
    index of their group. angle <= 0: one label per reference"""
    from LaueTools.CrystalParameters import calc_B_RR
    n = len(references)
    out = list(range(n))
    if angle <= 0 or n < 2:
        return out
    B = np.asarray(calc_B_RR(lattice), float)
    ops = lattice_operations(lattice)
    for i in range(n):
        for j in range(i + 1, n):
            if out[i] != out[j] and misorientation(references[i], references[j], B, ops) <= angle:
                a, b = sorted((out[i], out[j]))
                out = [a if x == b else x for x in out]
    return out


def merge_maps(maps: Dict[int, dict], groups: Sequence[int]) -> Dict[int, dict]:
    """maps of grain_maps() merged per group of labels (groups: label_groups(), labels without reference kept
    apart). One image with several labels of a group: the grain with the most spots. Key 'label': original label.
    misorientation: to the reference given to grain_maps() for each label; for the reference of the group, call
    grain_maps(..., references=[references[g] for g in groups]) before"""
    out = {}
    for label in sorted(maps):
        key = groups[label] if label < len(groups) else label
        m = maps[label]
        if key not in out:
            out[key] = {k: np.array(v, copy=True) for k, v in m.items()}
            out[key]['label'] = np.where(m['nb'] > 0, label, -1)
            continue
        d = out[key]
        take = m['nb'] > d['nb']
        for k, v in m.items():
            d[k][take] = v[take]
        d['label'][take] = label
    return out


def label_of(UB, references: Sequence[np.ndarray], B, ops, max_angle: float) -> tuple:
    """(index of the nearest reference within max_angle or -1, misorientation deg)"""
    if not len(references):
        return -1, np.nan
    m = [misorientation(UB, r, B, ops) for r in references]
    k = int(np.argmin(m))
    return (k if m[k] <= max_angle else -1), m[k]


def refine_exclusive(corfile: Union[str, Path], grains: List[dict], params, fit_folder: Union[str, Path],
                     labels: Sequence[int], cor: Optional[Dict] = None, options: Optional[dict] = None,
                     destinations: Optional[Dict[int, Union[str, Path]]] = None) -> List[dict]:
    """refine each grain (IB.index_refine from its UB, no indexing) without the spots closer than tol_exclusive (pixel)
    to a predicted spot (up to params.e_max) of another grain. .fit file <stem>_g<label>.fit in fit_folder, or
    destinations[label] (full path, e.g. the layout grain_###/<stem>_g0.fit of cluster_strain_refinement).
    Returns per grain: label, nb, pixdev, path (None if the refinement failed), nb_removed (spots removed)"""
    from scipy.spatial import cKDTree
    from LaueTools import indexing_batch as IB
    o = dict(DEFAULTS, **(options or {}))
    cor = cor or read_cor(corfile)
    lattice, extinction = material(params)
    if o['refinement_steps'] is not None:
        params = dataclasses.replace(params, refinement_steps=o['refinement_steps'])
    steps = [float(st[0]) for st in (params.refinement_steps or []) if st]
    emax = max([params.e_max, params.e_max_MR] + steps)          # highest energy used in the refinement
    pred = [predicted_xy(g['UB'], lattice, extinction, cor, params.e_min, emax) for g in grains]
    stem = Path(corfile).stem
    out = []
    for k, (g, label) in enumerate(zip(grains, labels)):
        others = [p for i, p in enumerate(pred) if i != k and len(p)]
        black = np.concatenate(others) if others else None
        removed = 0
        if black is not None:
            d, _ = cKDTree(black).query(np.c_[cor['x'], cor['y']])
            removed = int((d < o['tol_exclusive']).sum())
        tmp = Path(fit_folder) / 'tmp_refine' / ('%s_%d' % (stem, os.getpid()))
        p = dataclasses.replace(params, usepreviousUB=[np.asarray(g['UB'], float)], skipindexing=True, nbGrainstoFind=1,
                                blacklist=black, blacklist_tolerance=o['tol_exclusive'], fit_folder=str(tmp),
                                fit_nbfiles_per_folder=None, starting_grainindex=int(label), ignorefitfileresults=True,
                                writefitfile=True, sequence=None, neighbours=None,
                                dict_indexrefine=dict(params.dict_indexrefine, MinimumMatchingRate=o['min_matching_rate']))
        try:
            info = IB.index_refine(corfile, p)[3]
        except Exception as err:                  # failed refinement: grain reported without .fit file
            out.append(dict(label=int(label), nb=0, pixdev=np.inf, path=None, nb_removed=removed, error=str(err)))
            continue
        written = sorted(tmp.glob('%s_g*.fit' % stem))
        res = dict(label=int(label), nb=0, pixdev=np.inf, path=None, nb_removed=removed, info=str(info))
        if written:
            dest = Path(destinations[label]) if destinations and label in destinations else \
                Path(fit_folder) / ('%s_g%d.fit' % (stem, label))
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(written[0], dest)
            gg = IB.fitfile_grains(dest.parent, dest.name.rsplit('_g', 1)[0])
            gg = [x for x in gg if x['path'] is not None and Path(x['path']).name == dest.name]
            if gg:
                res.update(nb=gg[0]['nb'], pixdev=gg[0]['pixdev'], path=str(dest))
        for f in tmp.glob('**/*'):
            if f.is_file():
                f.unlink()
        out.append(res)
    return out


# --- map ----------------------------------------------------------------------------------------------------------
def load_results(fit_folder) -> dict:
    """content of <fit_folder>/multigrain_results.pickle: results (list per image), references, options, key_material"""
    import pickle
    with open(Path(fit_folder) / 'multigrain_results.pickle', 'rb') as f:
        d = pickle.load(f)
    d['references'] = [np.asarray(r, float) for r in d['references']]
    return d


def nb_grains_map(results: Sequence[dict], nb_images: int) -> np.ndarray:
    """nb of grains refined (with a .fit file) per image, NaN for the images not done"""
    out = np.full(nb_images, np.nan)
    for r in results:
        if r['image'] < nb_images:
            out[r['image']] = sum(1 for g in r['grains'] if g.get('path'))
    return out


def summary(maps: Dict[int, dict], results):
    """pandas table per label: nb of images, then medians (nb of spots, pixdev, von Mises 10-3, misorientation deg)
    on the images where the grain is alone and where it is with other grain(s). results: list of results of former
    versions, or array of the nb of grains per image (nb_grains_table())"""
    import pandas as pd
    nmax = max(len(m['nb']) for m in maps.values()) if maps else 0
    ng = np.asarray(results, float)[:nmax] if isinstance(results, np.ndarray) else nb_grains_map(results, nmax)
    rows = []
    for label, m in sorted(maps.items()):
        ok = m['nb'] > 0
        for name, sel in (('all', ok), ('alone', ok & (ng == 1)), ('with other grain(s)', ok & (ng >= 2))):
            if not sel.any():
                continue
            rows.append({'label': label, 'images': name, 'nb of images': int(sel.sum()),
                         'spots': float(np.median(m['nb'][sel])), 'pixdev (px)': float(np.nanmedian(m['pixdev'][sel])),
                         'von Mises (1e-3)': float(np.nanmedian(m['von_mises'][sel])),
                         'von Mises p90': float(np.nanpercentile(m['von_mises'][sel], 90)),
                         'misorientation (deg)': float(np.nanmedian(m['misorientation'][sel]))})
    return pd.DataFrame(rows)


def compare_previous(results: Sequence[dict], previous_fit_folder, prefix: str, nbdigits: int = 4,
                     threshold: float = 3.) -> dict:
    """images with one grain here and a grain in the previous .fit files: von Mises strain (10-3) before and now,
    nb of images above threshold (10-3), nb of settings corrected (deviatoric norm divided by 2 or more)"""
    before, now, corrected = [], [], 0
    for r in results:
        g = [x for x in r['grains'] if x.get('path')]
        if len(g) != 1:
            continue
        old = fit_ubs(previous_fit_folder, prefix, r['image'], nbdigits)
        if not old:
            continue
        a, b = read_fit_strain(old[0]['path'])['von_mises'], read_fit_strain(g[0]['path'])['von_mises']
        if a is None or b is None:
            continue
        before.append(a)
        now.append(b)
        corrected += g[0].get('strain_before_setting', 0) > 2 * g[0].get('strain_setting', np.inf)
    before, now = np.array(before), np.array(now)
    if not len(now):
        return dict(images=0)
    return dict(images=len(now), before=before, now=now, median_before=float(np.median(before)),
                median_now=float(np.median(now)), p90_before=float(np.percentile(before, 90)),
                p90_now=float(np.percentile(now, 90)), above_before=int((before > threshold).sum()),
                above_now=int((now > threshold).sum()), settings_corrected=int(corrected))


def _fit_block(lines, title, nb_lines):
    for k, line in enumerate(lines):
        if line.startswith('#' + title):
            vals = ' '.join(lines[k + 1:k + 1 + nb_lines]).replace('#', ' ').replace('[', ' ').replace(']', ' ')
            return np.array([float(v) for v in vals.split()])
    return None


def read_fit_strain(path: Union[str, Path]) -> dict:
    """UB, deviatoric strain in the sample2 frame (10-3, 3x3), von Mises strain (10-3) of a .fit file"""
    lines = Path(path).read_text(errors='replace').splitlines()
    UB = _fit_block(lines, 'UB matrix in q= (UB) B0 G*', 3)
    dev = _fit_block(lines, 'deviatoric strain in sample2 frame', 3)
    vm = _fit_block(lines, 'equivalent (von Mises) strain', 1)
    return dict(UB=None if UB is None else UB.reshape(3, 3), dev=None if dev is None else dev.reshape(3, 3),
                von_mises=None if vm is None else float(vm[0]))


def grain_maps(fit_folder, params, nb_images: int, references: Sequence[np.ndarray] = (),
               labels: Optional[Sequence[int]] = None) -> Dict[int, dict]:
    """maps (1D arrays over the images, reshape with params.mapdims) per label: nb (indexed spots), pixdev, dev (n, 3,
    3, sample2 frame, 10-3), von_mises, misorientation (deg, to the reference of the label, or to its mean orientation)
    """
    from LaueTools.CrystalParameters import calc_B_RR
    from LaueTools import indexing_batch as IB
    lattice, _ = material(params)
    B = np.asarray(calc_B_RR(lattice), float)
    ops = lattice_operations(lattice)
    found = {}
    for f in Path(fit_folder).glob('*_g*.fit'):
        m = _FIT_RE.search(f.name)
        if m:
            found.setdefault(int(m.group(2)), []).append((int(m.group(1)), f))
    out = {}
    for label, files in sorted(found.items()):
        if labels is not None and label not in labels:
            continue
        d = dict(nb=np.zeros(nb_images), pixdev=np.full(nb_images, np.nan), dev=np.full((nb_images, 3, 3), np.nan),
                 von_mises=np.full(nb_images, np.nan), misorientation=np.full(nb_images, np.nan))
        UBs = {}
        for image, f in files:
            if image >= nb_images:
                continue
            g = [x for x in IB.fitfile_grains(f.parent, f.name.rsplit('_g', 1)[0]) if x['grain'] == label]
            s = read_fit_strain(f)
            if g:
                d['nb'][image], d['pixdev'][image] = g[0]['nb'], g[0]['pixdev']
            if s['dev'] is not None:
                d['dev'][image], d['von_mises'][image] = s['dev'], s['von_mises']
            if s['UB'] is not None:
                UBs[image] = s['UB']
        ref = np.asarray(references[label], float) if label < len(references) else None
        if ref is None and UBs:                 # mean orientation: polar part of the mean UB in one setting
            first = next(iter(UBs.values()))
            ref = first
        for image, UB in UBs.items():
            d['misorientation'][image] = misorientation(UB, ref, B, ops)
        out[label] = d
    return out


def plot_array(values, cfg: dict, ax=None, title: str = '', roi: Optional[Sequence] = None,
               steps: Optional[Sequence[float]] = None, colorbar: bool = True, **kwargs):
    """map of one value per image (1D, image order), y motor vertical. roi = (fast range, slow range) as in
    roi_images() (None: whole map). Axes in map point indices, or in um with steps = (fast step, slow step) in um
    (the stepsizes of the config may be wrong: check them against the scan command)"""
    import matplotlib.pyplot as plt
    from LaueTools import generaltools as GT
    nfast, nslow = int(cfg['scan']['mapdims'][0]), int(cfg['scan']['mapdims'][1])
    (i0, i1), (j0, j1) = roi if roi is not None else ((0, nfast), (0, nslow))
    img = np.asarray(values, float)[:nfast * nslow]
    img = np.r_[img, np.full(nfast * nslow - len(img), np.nan)].reshape(nslow, nfast)[j0:j1, i0:i1]
    fast, slow = cfg['scan'].get('fast_motor'), cfg['scan'].get('slow_motor')
    transposed = GT.map_transposed(fast, slow)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    sf, ss = (float(steps[0]), float(steps[1])) if steps is not None else (1., 1.)
    ef, es = [sf * (i0 - .5), sf * (i1 - .5)], [ss * (j0 - .5), ss * (j1 - .5)]
    ext = es + ef if transposed else ef + es
    im = ax.imshow(img.T if transposed else img, origin='lower', interpolation='nearest', extent=ext, **kwargs)
    unit = 'um' if steps is not None else 'point'
    ax.set_xlabel('%s (%s)' % (slow if transposed else fast, unit))
    ax.set_ylabel('%s (%s)' % (fast if transposed else slow, unit))
    ax.set_title(title, fontsize=9)
    if colorbar:
        plt.colorbar(im, ax=ax, shrink=.8)
    return ax


def plot_maps(maps: Dict[int, dict], cfg: dict, quantity: str = 'nb', component=None, ax=None,
              roi: Optional[Sequence] = None, **kwargs):
    """one map per label of a quantity of grain_maps() (component (i, j) for 'dev'). y motor vertical."""
    import matplotlib.pyplot as plt
    labels = sorted(maps)
    if ax is None:
        _, ax = plt.subplots(1, len(labels), figsize=(4 * len(labels), 4), squeeze=False)
        ax = ax[0]
    for a, label in zip(np.atleast_1d(ax), labels):
        v = maps[label][quantity]
        v = np.asarray(v[:, component[0], component[1]] if component is not None else v, float)
        v = np.where(maps[label]['nb'] > 0, v, np.nan)
        plot_array(v, cfg, a, 'label %d: %s%s' % (label, quantity, '' if component is None else str(component)),
                   roi, **kwargs)
    return ax
