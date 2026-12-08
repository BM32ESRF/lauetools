# -*- coding: utf-8 -*-
"""
Unknown cell of a measured Laue pattern (list of spots .cor): LaueTools.unknowncell on experimental data, notebook
notebooks/3_indexing/x13_unknown_cell_cor.ipynb

The positions X, Y and the intensities of the .cor file are used, with the detector geometry written in the file or another
one. The indexer works on directions: any calibrated geometry (kf_direction 'Z>0') is accepted.

Lauetools project
"""
import itertools
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
from scipy.spatial import cKDTree

from LaueTools import CrystalParameters as CP
from LaueTools import IOLaueTools as IOLT
from LaueTools import dict_LaueTools as DictLT
from LaueTools import unknowncell as UC

_SMALL = np.array([v for v in itertools.product(range(-3, 4), repeat=3) if any(v)], float)


def load_cor(path: Union[str, Path], calib: Optional[Sequence[float]] = None, pixelsize: Optional[float] = None,
             framedim: Optional[Sequence[int]] = None, max_spots: Optional[int] = None, reject: Sequence[int] = ()) -> Dict:
    """spots of a .cor file sorted by decreasing intensity

    calib: [dd, xcen, ycen, xbet, xgam] (default: of the file); pixelsize, framedim (nb of rows, nb of columns): default of the
    file, or of its CCDLabel. max_spots: most intense ones only; reject: rows of the file (0 first) not used
    Returns dict: path, x, y, intensity, row (in the file), q, detector (DetectorMap), label
    """
    data = IOLT.readfile_cor(str(path), output_CCDparamsdict=True)
    if data is None:
        raise ValueError('no spot in %s' % path)
    x, y, inten, filecalib, ccd = np.asarray(data[3], float), np.asarray(data[4], float), np.asarray(data[5], float), *data[6:8]
    kf = str(ccd.get('kf_direction') or 'Z>0').strip()
    if kf != UC.KF_DIRECTION:
        raise ValueError('kf_direction %s: only %s is possible' % (kf, UC.KF_DIRECTION))
    if not (np.any(x) and np.any(y)):
        raise ValueError('no pixel positions X, Y in %s' % path)
    label = str(ccd.get('CCDLabel') or '').strip()
    known = DictLT.dict_CCD.get(label)
    size = pixelsize or IOLT.get_pixelsize(ccd) or (known[1] if known else None)
    dim = framedim if framedim is not None else ccd.get('framedim')
    if dim is None or np.size(dim) != 2:
        dim = known[0] if known else None
    if dim is None or not size:
        raise ValueError('pixelsize or framedim not in %s: give them (calib in the file: %s)' % (path, filecalib))
    detector = UC.DetectorMap(filecalib[:5] if calib is None else calib, size, [int(v) for v in dim])
    row = np.setdiff1d(np.arange(len(x)), list(reject))
    row = row[np.argsort(-inten[row], kind='stable')][:max_spots]
    return dict(path=str(path), x=x[row], y=y[row], intensity=inten[row], row=row, detector=detector, label=label,
                q=detector.q_from_xy(x[row], y[row]))


def subset(pattern: Dict, keep) -> Dict:
    """pattern with the chosen spots only (indices in increasing order, or boolean)"""
    return dict(pattern, **{k: pattern[k][keep] for k in ('x', 'y', 'intensity', 'row', 'q')})


def index_cor(pattern: Dict, emax: float = 25.5, nb_grains: int = 1, min_spots: int = 12, **options) -> List[Dict]:
    """index_unknown() on a pattern of load_cor(): list of results, one per grain. Grains after the first one are searched
    among the spots not explained by the previous ones. options: those of index_unknown()

    Each result has also: spots (dict of spot_table()), left (pattern of the remaining spots)"""
    out, left = [], pattern
    for _ in range(nb_grains):
        if len(left['q']) < min_spots:
            break
        r = UC.index_unknown(left['q'], left['detector'], emax=emax, **options)
        if r['M'] is None:
            out.append(r)
            break
        r['spots'] = spot_table(left, r, emax)
        explained = np.zeros(len(left['q']), bool)
        explained[r['spots']['spot']] = True
        r.update(left=subset(left, ~explained), emax=emax, pattern=left)
        out.append(r)
        left = r['left']
    return out


def spot_table(pattern: Dict, result: Dict, emax: float, tol: Optional[float] = None) -> Dict:
    """spots explained by the lattice: those of the intensity-aware score, otherwise (or if tol is given) those within tol
    (deg, default 3 rms) of a node up to emax. Dict of arrays spot, row, hkl (conventional cell found, lowest harmonic), energy
    (keV), dpix (pixel)"""
    M, q, d = result['M'], pattern['q'], pattern['detector']
    if tol is None and 'weight' in result:
        spot = np.where(result['weight'] > 0.5)[0]
        G = result['hkl'][spot] @ M.T
        n = np.linalg.norm(G, axis=1)
        u, energy, node = G / n[:, None], UC.HC * n ** 2 / (2 * np.abs(G[:, 0])), np.arange(len(spot))
    else:
        tol = float(np.clip(3 * result['rms_refined'], 0.02, 0.1)) if tol is None else tol
        R = UC._reduce(np.ascontiguousarray(M))
        ecut = 1.02 * emax / UC.HC
        nmax = int(d.sin3 * (2 * ecut) ** 3 / abs(np.linalg.det(M)) / 3.606 * 1.3) + 100
        grid, _ = d.spots_map(q, 0.2)
        H = UC._nodes_hkl(R, ecut, d, grid, nmax)
        G = H @ R.T
        n = np.linalg.norm(G, axis=1)
        u, energy = G / n[:, None], UC.HC * n ** 2 / (2 * np.abs(G[:, 0]))
        near = cKDTree(u).query_ball_point(q, 2 * np.sin(tol * UC.DEG / 2))
        spot = np.array([i for i, v in enumerate(near) if v], int)
        node = np.array([min(near[i], key=lambda k: energy[k]) for i in spot], int)      # lowest energy: lowest indices
    px, py, _ = d.xy_from_q(u[node]) if len(node) else (np.zeros(0),) * 3
    hkl = np.round(result['cell']['A'] @ G[node].T).T.astype(int)           # h = A q
    return dict(spot=spot, row=pattern['row'][spot], hkl=hkl, energy=energy[node],
                dpix=np.hypot(px - pattern['x'][spot], py - pattern['y'][spot]))


def same_shape(M: np.ndarray, lattice: Sequence[float], extinction: str = 'no', tol: float = 0.02, tol_angle: float = 1.0,
               tol_size: Optional[float] = None) -> Optional[Dict]:
    """compare the lattice M (primitive reciprocal basis, any orientation) with a cell: None if the shapes differ (edges
    within tol, angles within tol_angle deg) or the sizes (within tol_size), otherwise dict: dev (largest relative deviation of
    edges and angles), size (found / cell)"""
    Mp = UC.primitive_reciprocal(np.asarray(CP.calc_B_RR([float(v) for v in lattice]), float), extinction)
    A, B = [UC._reduce(np.ascontiguousarray(np.linalg.inv(m).T.copy())).T for m in (M, Mp)]       # rows: direct vectors
    V = abs(np.linalg.det(A))
    size = float(np.cbrt(V / abs(np.linalg.det(B))))
    if tol_size is not None and not 1 - tol_size < size < 1 + tol_size:
        return None
    B = B * size
    lb = np.linalg.norm(B, axis=1)
    L = _SMALL @ A
    ln = np.linalg.norm(L, axis=1)
    cand = [np.where(np.abs(ln / lb[i] - 1) < tol)[0] for i in range(3)]
    best = None

    def angle(u, v):
        return np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
    for i in cand[0]:
        for j in cand[1]:
            if abs(angle(L[i], L[j]) - angle(B[0], B[1])) > tol_angle:
                continue
            for k in cand[2]:
                T = L[[i, j, k]]
                ang = np.abs(UC.cell_of(T)[3:] - UC.cell_of(B)[3:]).max()
                if ang > tol_angle or abs(abs(np.linalg.det(T)) / V - 1) > 0.1:
                    continue
                dev = max(np.abs(ln[[i, j, k]] / lb - 1).max(), ang * UC.DEG)
                best = dev if best is None else min(best, dev)
    return None if best is None else dict(dev=float(best), size=size)


def materials_like(M: np.ndarray, tol: float = 0.02, tol_angle: float = 1.0, tol_size: float = 0.25) -> List[Dict]:
    """materials of LaueTools (dict_Materials) with the lattice of M (same_shape()), sorted by deviation: list of dict name,
    lattice, extinction, dev, size (found / material)"""
    out = []
    for name, v in DictLT.dict_Materials.items():
        try:
            lat = [float(t) for t in v[1]]
            if UC.check_cell(lat) is None:
                s = same_shape(M, lat, v[2], tol, tol_angle, tol_size)
                if s is not None:
                    out.append(dict(s, name=name, lattice=lat, extinction=v[2]))
        except (ValueError, IndexError, TypeError):             # no cell, or extinctions with satellites
            continue
    return sorted(out, key=lambda m: (round(m['dev'], 3), abs(m['size'] - 1)))


def stability(pattern: Dict, result: Dict, nb: int = 4, fraction: float = 0.8, seed: int = 0, **options) -> int:
    """nb of runs, on random subsets of the spots, which give the lattice of result"""
    rng, same = np.random.default_rng(seed), 0
    for _ in range(nb):
        k = np.sort(rng.permutation(len(pattern['q']))[:int(round(fraction * len(pattern['q'])))])
        r = UC.index_unknown(pattern['q'][k], pattern['detector'], emax=result['emax'], **options)
        same += r['M'] is not None and UC.compare_lattices(r['M'], result['M'])['same']
    return same


def plot(pattern: Dict, result: Dict, emax: Optional[float] = None, hkl_max: int = 25):
    """observed spots, spots explained by the lattice (hkl of the hkl_max most intense ones) and predicted lattice, in the
    detector frame and in the gnomonic plane"""
    import matplotlib.pyplot as plt
    d, t = pattern['detector'], result['spots']
    fig, (ax, axg) = plt.subplots(1, 2, figsize=(14, 7), layout='constrained')
    gx, gy = d.gnomonic(pattern['q'])
    n = len(gx)
    size = np.clip(60 - 50 * np.arange(n) / max(n, 60), 8, None)
    p = UC.predicted_spots(result['M'], d, emax or result['emax'])
    if d.gaps:
        for lo, hi in d.gaps['x']:
            ax.axvspan(lo, hi + 1, color='0.92', lw=0, zorder=0)
        for lo, hi in d.gaps['y']:
            ax.axhspan(lo, hi + 1, color='0.92', lw=0, zorder=0)
    ok = np.zeros(n, bool)
    ok[t['spot']] = True
    for a, x, y, u, v in ((ax, pattern['x'], pattern['y'], p['x'], p['y']), (axg, gx, gy, *d.gnomonic(p['q']))):
        a.scatter(u, v, s=26, marker='+', color='#1f6fb4', lw=.7, label='predicted lattice (all nodes)', alpha=.6)
        a.scatter(x[ok], y[ok], s=size[ok], color='#2ca02c', label='observed, explained')
        a.scatter(x[~ok], y[~ok], s=size[~ok], color='#8a8a8a', label='observed, not explained')
        a.scatter(x[result['quad']], y[result['quad']], s=200, marker='*', color='#d62728', edgecolors='k', lw=.6,
                  label='4 spots of the solution', zorder=4)
        for i, h in zip(t['spot'][:hkl_max], t['hkl'][:hkl_max]):
            a.annotate('%d %d %d' % tuple(h), (x[i], y[i]), xytext=(5, 4), textcoords='offset points', fontsize=7)
    ax.set(xlim=(0, d.nx), ylim=(d.ny, 0), xlabel='X (pixel)', ylabel='Y (pixel)', aspect='equal', title=Path(pattern['path']).name)
    axg.set(xlabel='gnomonic X', ylabel='gnomonic Y', aspect='equal', title='gnomonic plane')
    fig.legend(*ax.get_legend_handles_labels(), loc='outside lower center', ncol=4, frameon=False)
    return fig
