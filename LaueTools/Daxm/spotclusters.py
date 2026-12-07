"""3D microstructure of a grid of wire scans (DAXM) without indexation: grain-clusters of Laue spots

A Laue spot is diffracted by one crystal (grain, variant ...) along the part of the incident beam that crosses it.
The wire scan gives for each spot the depth range of its source(s) (spot_depth_profiles(): the edges of the shadows
of the wires on the spot, mapped to positions along the beam with the wires calibration). The detector does not move
during a grid of wire scans and the scans are a few microns apart: a crystal gives its spots at the same pixels in
all the scans where the beam crosses it. So, without any indexation:

1. spot_segments(): per scan, the depth segments (ybeam_min, ybeam_max, ybeam, weight) of each spot;
2. match_reflections(): the spots of all the scans of the grid at the same pixel (closer than a tolerance) are one
   reflection, seen in several scans at several depths;
3. cluster_reflections(): the reflections whose 3D supports (voxels: scan x depth bin) coincide come from the same
   crystal: hierarchical clustering of their co-occurrence (similarity jaccard, cosine or overlap) gives the
   grain-clusters (one Laue pattern each, not indexed);
4. cluster_voxels(): each voxel (scan x depth bin) takes the grain-cluster with the largest fraction of its
   reflections present there; the runs of voxels of a cluster along the beam are the observations of the cluster
   in this scan, in the format of Daxm/grains3d (columns x_um, y_um, ybeam_min, ybeam_max, depth..., grain3d,
   grain_name, material = 'spots'): grains3d.voxelize(), SectionBrowser, VolumeBrowser3D, plot_cores_3d work on them;
5. write_cluster_cor(): a .cor file per grain-cluster with its reflections (a clean pattern of a single crystal,
   to be indexed later).

grid_microstructure() runs all the steps for a grid of daxm_workflow (settings of 3_quick_daxm_grid).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from LaueTools.Daxm import quickdaxm as QD
from LaueTools.Daxm import grains3d as G3

MATERIAL = 'spots'     # material of the observations of the grain-clusters (no indexation)
SEGMENT_COLUMNS = ('spot', 'X', 'Y', 'intensity', 'segment', 'nb_segments', 'ybeam', 'ybeam_min', 'ybeam_max',
                   'ybeam_peak', 'weight', 'fraction', 'nb_edges')


# --------------------------------------------------------------------------------------
#  1. DEPTH PROFILE OF EACH SPOT OF A WIRE SCAN
# --------------------------------------------------------------------------------------
def _edge_samples(geometry, signal: np.ndarray, dip: Dict[str, float], kind: str, curve: np.ndarray,
                  grid: np.ndarray, margin: float = 2., subdivisions: int = 8):
    """positions along the beam (microns) and weights of the intensity masked (entry) or unmasked (exit) by a wire
    between consecutive images at an edge of a dip: each step of the profile, mapped to the interval of ybeam
    between the two images, spread over subdivisions points"""
    lo, hi, center, width = (dip.get(kind + '_lo', np.nan), dip.get(kind + '_hi', np.nan), dip[kind],
                             dip.get(kind + '_width', np.nan))
    if not np.isfinite(center):
        return None
    if np.isfinite(lo) and np.isfinite(hi):
        a, b = min(lo, hi) - margin, max(lo, hi) + margin
    else:
        half = 3. * (width if np.isfinite(width) else 2.) + margin
        a, b = center - half, center + half
    a, b = int(max(0, np.floor(a))), int(min(len(signal) - 1, np.ceil(b)))
    if b - a < 1:
        return None
    steps = np.diff(signal[a:b + 1])
    weights = np.clip(-steps if kind == 'entry' else steps, 0., None)
    if not np.any(weights > 0):
        return None
    order = np.argsort(curve)
    position = geometry.index_to_position(np.arange(a, b + 1, dtype=float))
    ybeam = np.interp(position, curve[order], grid[order], left=np.nan, right=np.nan)
    t = (np.arange(subdivisions) + 0.5) / subdivisions
    y = ybeam[:-1, None] + (ybeam[1:] - ybeam[:-1])[:, None] * t[None, :]
    w = np.repeat(weights[:, None] / subdivisions, subdivisions, axis=1)
    ok = np.isfinite(y)
    return y[ok], w[ok]


def spot_depth_profiles(results: Dict[str, Any], bin_um: float = 1., ybeam_range: Optional[Sequence[float]] = None,
                        smooth: float = 1., spots: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """intensity of each spot of a wire scan as a function of the position of its source along the beam: the steps of
    its intensity profile at the edges of the shadows of the wires (dips of quickdaxm.analyse() assigned to a wire),
    mapped to ybeam with the wires calibration (entry edge: intensity masked by the wire, exit edge: unmasked), mean
    of the edges. The DAXM depth profile of the spot, without reconstruction of the images.

    :param results: quick daxm results (quickdaxm.load_results(), with 'signal' and the dips)
    :param bin_um: bin of ybeam (microns)
    :param ybeam_range: range of ybeam (default: params ybeam_range of the quick daxm)
    :param smooth: sigma (bins) of a gaussian smoothing of the profiles (0: none)
    :param spots: indices of the spots (default: all)
    :return: dict 'ybeam' (centres of the bins, microns), 'profiles' (nb spots, nb bins: intensity per bin),
        'nb_edges' (nb spots), 'spots' (indices), 'depth' (centres of the bins below the surface)
    """
    from scipy.ndimage import gaussian_filter1d
    geometry = QD.geometry_of_results(results)
    if geometry is None:
        raise ValueError('no wires calibration in the results: no depth')
    params = QD.full_params(results.get('params'))
    low, high = ybeam_range if ybeam_range is not None else params['ybeam_range']
    edges = np.arange(float(low), float(high) + bin_um / 2, bin_um)
    centres = 0.5 * (edges[1:] + edges[:-1])
    margin = 2. * float(params['max_mismatch'])
    grid = np.arange(float(low) - margin, float(high) + margin + 1., 1.)
    signal = np.asarray(results['signal'], dtype=float)
    dips = results['dips']
    spots_xy = results['spots']
    indices = np.arange(len(spots_xy['X'])) if spots is None else np.asarray(spots, dtype=int)
    position_of = {int(s): k for k, s in enumerate(indices)}
    profiles = np.zeros((len(indices), len(centres)))
    nb_edges = np.zeros(len(indices), int)
    dip_spot = dips['spot'].astype(int) if len(dips['spot']) else np.zeros(0, int)
    usable = (dips['wire'] >= 0) & np.isfinite(dips['ybeam']) if len(dip_spot) else np.zeros(0, bool)
    for ispot in np.unique(dip_spot[usable]):
        if int(ispot) not in position_of:
            continue
        k = position_of[int(ispot)]
        x, y = spots_xy['X'][ispot], spots_xy['Y'][ispot]
        profile = signal[ispot]
        if not np.all(np.isfinite(profile)):
            finite = np.isfinite(profile)
            if finite.sum() < 10:
                continue
            profile = np.interp(np.arange(len(profile)), np.flatnonzero(finite), profile[finite])
        tangents = geometry.tangent_positions(x, y, grid)
        for idip in np.flatnonzero(usable & (dip_spot == ispot)):
            dip = {key: float(dips[key][idip]) for key in dips}
            iw = int(dip['wire'])
            for kind, curve in (('entry', tangents[0][iw]), ('exit', tangents[2][iw])):
                samples = _edge_samples(geometry, profile, dip, kind, curve, grid)
                if samples is None or not len(samples[0]):
                    continue
                hist, _ = np.histogram(samples[0], bins=edges, weights=samples[1])
                profiles[k] += hist
                nb_edges[k] += 1
    has = nb_edges > 0
    profiles[has] /= nb_edges[has, None]
    if smooth and smooth > 0:
        profiles = gaussian_filter1d(profiles, smooth, axis=1, mode='constant')
    return {'ybeam': centres, 'bin': float(bin_um), 'profiles': profiles, 'nb_edges': nb_edges, 'spots': indices,
            'depth': geometry.depth(centres)}


def profile_segments(ybeam: np.ndarray, profile: np.ndarray, fraction: float = 0.25,
                     min_weight: float = 0.1) -> list:
    """depth segments of one spot profile: the ranges of ybeam where it is higher than fraction x its maximum,
    keeping those with at least min_weight of the total intensity. List of dict ybeam_min, ybeam_max (limits of the
    bins), ybeam (weighted mean), ybeam_peak, weight (intensity in the segment), fraction (of the total)"""
    from scipy import ndimage
    total = float(profile.sum())
    if not total > 0:
        return []
    step = float(ybeam[1] - ybeam[0]) if len(ybeam) > 1 else 1.
    labels, nb = ndimage.label(profile >= fraction * profile.max())
    out = []
    for lab in range(1, nb + 1):
        where = np.flatnonzero(labels == lab)
        w = profile[where]
        weight = float(w.sum())
        if weight < min_weight * total:
            continue
        out.append({'ybeam_min': float(ybeam[where[0]] - step / 2), 'ybeam_max': float(ybeam[where[-1]] + step / 2),
                    'ybeam': float(np.sum(w * ybeam[where]) / weight),
                    'ybeam_peak': float(ybeam[where[np.argmax(w)]]), 'weight': weight, 'fraction': weight / total})
    return out


def spot_segments(results: Dict[str, Any], profiles: Optional[Dict[str, Any]] = None, fraction: float = 0.25,
                  min_weight: float = 0.1, **kwargs):
    """depth segments of all the spots of a wire scan (pandas DataFrame, one line per segment, columns
    SEGMENT_COLUMNS and depth, depth_min, depth_max below the surface): profile_segments() of
    spot_depth_profiles() (kwargs: its parameters)"""
    import pandas as pd
    profiles = profiles if profiles is not None else spot_depth_profiles(results, **kwargs)
    spots = results['spots']
    sin = np.sin(np.radians(float(results.get('sample_tilt', 40.))))
    rows = []
    for k, ispot in enumerate(profiles['spots']):
        if not profiles['nb_edges'][k]:
            continue
        segments = profile_segments(profiles['ybeam'], profiles['profiles'][k], fraction, min_weight)
        for j, seg in enumerate(segments):
            rows.append({'spot': int(ispot), 'X': float(spots['X'][ispot]), 'Y': float(spots['Y'][ispot]),
                         'intensity': float(spots['intensity'][ispot]), 'segment': j, 'nb_segments': len(segments),
                         **seg, 'nb_edges': int(profiles['nb_edges'][k])})
    table = pd.DataFrame(rows, columns=list(SEGMENT_COLUMNS))
    for name in ('', '_min', '_max'):
        table[f'depth{name}'] = table[f'ybeam{name}'] * sin
    return table


def plot_spot_profile(results: Dict[str, Any], ispot: int, profiles: Optional[Dict[str, Any]] = None,
                      fraction: float = 0.25, axes=None):
    """intensity profile of a spot along the wire scan (left, dips found by the quick daxm in grey) and its depth
    profile (right: intensity vs depth below the surface, segments of profile_segments() shaded)"""
    import matplotlib.pyplot as plt
    if profiles is None or ispot not in set(profiles['spots'].tolist()):
        profiles = spot_depth_profiles(results, spots=[ispot])
    k = int(np.flatnonzero(profiles['spots'] == ispot)[0])
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    signal = results['signal'][ispot]
    axes[0].plot(signal, lw=0.8)
    dips = results['dips']
    for idip in np.flatnonzero(dips['spot'].astype(int) == ispot):
        a, b = dips['entry'][idip], dips['exit'][idip]
        a = 0 if not np.isfinite(a) else a
        b = len(signal) - 1 if not np.isfinite(b) else b
        axes[0].axvspan(a, b, color='0.85', zorder=0)
        if dips['wire'][idip] >= 0:
            axes[0].text((a + b) / 2, axes[0].get_ylim()[1], f"w{int(dips['wire'][idip])}", ha='center', va='top')
    axes[0].set(xlabel='image', ylabel='intensity',
                title=f"spot {ispot}: X {results['spots']['X'][ispot]:.0f}, Y {results['spots']['Y'][ispot]:.0f}")
    depth = profiles['depth']
    axes[1].plot(depth, profiles['profiles'][k], lw=1)
    sin = np.sin(np.radians(float(results.get('sample_tilt', 40.))))
    for seg in profile_segments(profiles['ybeam'], profiles['profiles'][k], fraction):
        axes[1].axvspan(seg['ybeam_min'] * sin, seg['ybeam_max'] * sin, color='C1', alpha=0.25)
    axes[1].set(xlabel='depth (µm)', ylabel='intensity / bin', title=f"{profiles['nb_edges'][k]} edges")
    return axes


# --------------------------------------------------------------------------------------
#  2. SPOTS OF ALL THE SCANS OF A GRID -> REFLECTIONS
# --------------------------------------------------------------------------------------
def scan_results(settings: dict, dataset: str) -> Dict[str, Any]:
    """quick daxm results (quickdaxm.load_results()) of a scan of a grid (dataset name)"""
    from LaueTools import daxm_workflow as DW
    table, _ = DW._grid_table({**DW.GRID_SETTINGS, **settings})
    rows = table[table['dataset'] == dataset]
    if not len(rows):
        raise ValueError(f'{dataset}: not a scan of the grid')
    return QD.load_results(str(Path(rows['workdir'].iloc[0]) / 'quickdaxm.h5'))


def _scan_segments(args):
    path, kwargs = args
    try:
        results = QD.load_results(path)
        return spot_segments(results, **kwargs)
    except Exception as error:   # pylint: disable=broad-except
        return f'{path}: {error}'


def grid_segments(settings: dict, fraction: float = 0.25, min_weight: float = 0.1, bin_um: float = 1.,
                  smooth: float = 1., nb_cpus: Optional[int] = None, cache: bool = True, verbose: bool = True):
    """depth segments of the spots of all the scans of a grid (spot_segments() of each quickdaxm.h5, read in
    PROCESSED_DATA: no image read again), with dataset, position, row, col, x_um, y_um of the scan
    (daxm_workflow.grid_positions()). Saved as <grid folder>/spot_clusters/segments.csv (read again if cache and
    the parameters are the same)"""
    import json
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    from LaueTools import daxm_workflow as DW
    settings = {**DW.GRID_SETTINGS, **settings}
    folder = Path(settings['grid_folder']) / 'spot_clusters'
    path, params_path = folder / 'segments.csv', folder / 'segments_params.json'
    params = {'fraction': fraction, 'min_weight': min_weight, 'bin_um': bin_um, 'smooth': smooth}
    if cache and path.exists() and params_path.exists() and json.loads(params_path.read_text()) == params:
        table = pd.read_csv(path)
        if verbose:
            print(f'{path}: {len(table)} segments of {table.groupby("dataset")["spot"].nunique().sum()} spots '
                  f'of {table["dataset"].nunique()} scans (cache)')
        return table
    positions = DW.grid_positions(settings).set_index('dataset')
    table, _ = DW._grid_table(settings)
    tasks = []
    for i in table.index:
        name = table.at[i, 'dataset']
        h5 = Path(table.at[i, 'workdir']) / 'quickdaxm.h5'
        if name in positions.index and h5.exists():
            tasks.append((name, str(h5)))
    kwargs = {'fraction': fraction, 'min_weight': min_weight, 'bin_um': bin_um, 'smooth': smooth}
    nb_cpus = nb_cpus or min(32, os.cpu_count() or 1, max(1, len(tasks)))
    with ProcessPoolExecutor(nb_cpus) as pool:
        parts = list(pool.map(_scan_segments, [(p, kwargs) for _, p in tasks]))
    out = []
    for (name, _), part in zip(tasks, parts):
        if isinstance(part, str):
            print('skipped', part)
            continue
        place = positions.loc[name]
        part.insert(0, 'dataset', name)
        for k, column in enumerate(('position', 'row', 'col', 'x_um', 'y_um')):
            part.insert(1 + k, column, place[column])
        out.append(part)
    segments = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    folder.mkdir(parents=True, exist_ok=True)
    segments.to_csv(path, index=False)
    params_path.write_text(json.dumps(params))
    if verbose:
        print(f'{path}: {len(segments)} segments of {segments.groupby("dataset")["spot"].nunique().sum()} spots '
              f'of {len(out)} scans')
    return segments


def match_reflections(segments, tolerance: float = 2.5):
    """reflections: the spots of all the scans at the same pixel. The spots of all the scans are counted on a map of
    the detector smoothed by a gaussian (sigma tolerance / 2 pixels); its local maxima (in windows of 2 x tolerance + 1
    pixels) are the reflections, each spot goes to the closest one (within 2 x tolerance; else a reflection of its
    own). Close sub-spots (split spots) farther apart than ~ tolerance stay distinct reflections; the cost is linear in
    the nb of spots (grids of hundreds of scans x thousands of spots).
    Adds the column 'reflection' to segments (in place) and returns the table of the reflections (pandas DataFrame):
    reflection, X, Y (mean), intensity (max), nb_scans, nb_segments, spread (pixels: max distance of its spots to the
    mean)"""
    import pandas as pd
    from scipy import ndimage
    from scipy.spatial import cKDTree
    spots = segments.drop_duplicates(['dataset', 'spot'])[['dataset', 'spot', 'X', 'Y', 'intensity']]
    spots = spots.reset_index(drop=True)
    xy = spots[['X', 'Y']].to_numpy(float)
    n = len(spots)
    margin = int(np.ceil(3 * tolerance)) + 2
    low = np.floor(xy.min(axis=0)).astype(int) - margin
    shape = (int(np.ceil(xy[:, 1].max())) - low[1] + margin + 1, int(np.ceil(xy[:, 0].max())) - low[0] + margin + 1)
    density = np.zeros(shape, np.float32)
    ix, iy = np.rint(xy[:, 0]).astype(int) - low[0], np.rint(xy[:, 1]).astype(int) - low[1]
    np.add.at(density, (iy, ix), 1.)
    density = ndimage.gaussian_filter(density, max(0.5, tolerance / 2.))
    size = 2 * int(np.ceil(tolerance)) + 1
    peaks = (density == ndimage.maximum_filter(density, size=size)) & (density > 1e-3)
    lab, nb = ndimage.label(peaks)       # plateaus: one peak
    centres = np.array(ndimage.center_of_mass(density, lab, np.arange(1, nb + 1)))[:, ::-1] + low   # X, Y
    _, nearest = cKDTree(centres).query(xy, distance_upper_bound=2 * tolerance, workers=-1)
    labels = np.asarray(nearest, int)
    alone = labels >= len(centres)
    labels[alone] = len(centres) + np.arange(int(alone.sum()))
    _, labels = np.unique(labels, return_inverse=True)
    # numbered by decreasing number of scans
    spots['reflection'] = labels
    counts = spots.groupby('reflection')['dataset'].nunique().sort_values(ascending=False, kind='stable')
    renumber = {old: new for new, old in enumerate(counts.index)}
    spots['reflection'] = spots['reflection'].map(renumber)
    key = spots.set_index(['dataset', 'spot'])['reflection']
    segments['reflection'] = key.reindex(pd.MultiIndex.from_frame(segments[['dataset', 'spot']])).to_numpy()
    grouped = spots.groupby('reflection')
    table = pd.DataFrame({'X': grouped['X'].mean(), 'Y': grouped['Y'].mean(), 'intensity': grouped['intensity'].max(),
                          'nb_scans': grouped['dataset'].nunique(),
                          'nb_segments': segments.groupby('reflection').size()})
    centre = table.loc[spots['reflection'], ['X', 'Y']].to_numpy()
    spots['distance'] = np.hypot(*(xy - centre).T)
    table['spread'] = spots.groupby('reflection')['distance'].max()
    return table.reset_index()


# --------------------------------------------------------------------------------------
#  3. REFLECTIONS SEEN AT THE SAME PLACES -> GRAIN-CLUSTERS
# --------------------------------------------------------------------------------------
def _voxel_keys(segments, bin_um: float):
    """(segment row, voxel key) of each depth bin covered by each segment: voxel key = position x 100000 + bin"""
    first = np.floor(segments['ybeam_min'].to_numpy(float) / bin_um).astype(int)
    last = np.maximum(first, np.ceil(segments['ybeam_max'].to_numpy(float) / bin_um).astype(int) - 1)
    counts = last - first + 1
    rows = np.repeat(np.arange(len(segments)), counts)
    bins = np.repeat(first, counts) + (np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts))
    keys = np.repeat(segments['position'].to_numpy(int), counts).astype(np.int64) * 100000 + (bins + 50000)
    return rows, keys


def _key_position_bin(keys):
    keys = np.asarray(keys, np.int64)
    return keys // 100000, keys % 100000 - 50000


def occupancy(segments, bin_um: float = 2., reflections: Optional[Sequence[int]] = None):
    """sparse binary matrix (nb reflections, nb voxels): voxels (scan position x depth bin of bin_um microns along
    the beam) where each reflection is seen. Returns the matrix, the reflections (rows) and the voxel keys (columns)"""
    from scipy.sparse import csr_matrix
    seg = segments[segments['reflection'].notna()]
    if reflections is not None:
        seg = seg[seg['reflection'].isin(reflections)]
    rows, keys = _voxel_keys(seg, bin_um)
    refl = seg['reflection'].to_numpy(int)[rows]
    pairs = np.unique(np.column_stack([refl, keys]), axis=0)
    rlist, rind = np.unique(pairs[:, 0], return_inverse=True)
    vlist, vind = np.unique(pairs[:, 1], return_inverse=True)
    matrix = csr_matrix((np.ones(len(pairs), np.float32), (rind.ravel(), vind.ravel())),
                        shape=(len(rlist), len(vlist)))
    return matrix, rlist, vlist


def _similarity_values(common, ni, nj, kind: str):
    if kind == 'jaccard':
        return common / np.maximum(ni + nj - common, 1e-9)
    if kind == 'overlap':
        return common / np.maximum(np.minimum(ni, nj), 1e-9)
    if kind == 'cosine':
        return common / np.maximum(np.sqrt(ni * nj), 1e-9)
    raise ValueError(f'similarity {kind}: jaccard, cosine or overlap')


def similarity(matrix, kind: str = 'cosine') -> np.ndarray:
    """similarity (nb rows, nb rows, dense) of the supports (rows of a binary sparse matrix) of the reflections:
    'jaccard' (common / union), 'cosine' (common / sqrt(n1 n2)), 'overlap' (common / min(n1, n2): a reflection seen in
    a part of the grain only, weak, is still close to it)"""
    common = (matrix @ matrix.T).toarray().astype(float)
    n = np.diag(common).copy()
    return _similarity_values(common, n[:, None], n[None, :], kind)


def sparse_similarity(matrix, kind: str = 'cosine', min_value: float = 0.):
    """similarity of similarity() as a sparse matrix: only the pairs of reflections seen in a common voxel (and with
    a similarity >= min_value), diagonal excluded"""
    from scipy.sparse import coo_matrix
    n = np.asarray(matrix.sum(axis=1)).ravel()
    common = (matrix @ matrix.T).tocoo()
    off = common.row != common.col
    i, j, c = common.row[off], common.col[off], common.data[off].astype(float)
    values = _similarity_values(c, n[i], n[j], kind)
    keep = values >= min_value
    return coo_matrix((values[keep], (i[keep], j[keep])), shape=common.shape).tocsr()


def _average_clusters(sim_sparse, members: np.ndarray, threshold: float, method: str) -> list:
    """average (method) linkage of the reflections members (a connected component of the pairs with a similarity
    >= threshold), cut at 1 - threshold: list of arrays of members"""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    if len(members) == 1:
        return [members]
    sub = sim_sparse[members][:, members].toarray()
    distance = np.clip(1. - sub, 0., 1.)
    np.fill_diagonal(distance, 0.)
    labels = fcluster(linkage(squareform(distance, checks=False), method=method), t=1. - threshold,
                      criterion='distance')
    return [members[labels == lab] for lab in np.unique(labels)]


def cluster_reflections(segments, reflections, bin_um: float = 2., min_scans: int = 2, min_voxels: int = 3,
                        kind: str = 'jaccard', threshold: float = 0.5, method: str = 'average',
                        min_reflections: int = 4, max_component: int = 15000, verbose: bool = True):
    """grain-clusters: reflections seen in the same voxels (occupancy()), grouped by a hierarchical clustering
    (scipy linkage method, default 'average') of 1 - similarity, cut at 1 - threshold: inside a cluster, the
    reflections have on average a similarity higher than threshold. Only the reflections seen in min_scans scans and
    min_voxels voxels are clustered; clusters of less than min_reflections reflections are dropped (noise, spots of
    crystals too small).

    Large grids (tens of thousands of reflections): the similarity is computed only for the pairs of reflections
    seen in a common voxel (sparse), and the linkage is made in each connected component of the pairs with a
    similarity >= threshold: with the average (or single) linkage, a cluster never spans two such components, so the
    result is the same as the linkage of all the reflections. A component larger than max_component reflections is
    split again with a threshold higher by 0.05 (message).

    Adds the column 'cluster' to reflections (in place, 0: none; 1, 2 ...: by decreasing number of voxels) and
    returns the table of the clusters (pandas DataFrame): cluster, nb_reflections, nb_voxels (where at least half of
    its reflections are seen), nb_scans, similarity (mean inside the cluster)"""
    import pandas as pd
    from scipy.sparse.csgraph import connected_components
    candidates = reflections.loc[reflections['nb_scans'] >= min_scans, 'reflection'].to_numpy()
    matrix, rlist, vlist = occupancy(segments, bin_um, candidates)
    size = np.asarray(matrix.sum(axis=1)).ravel()
    keep = np.flatnonzero(size >= min_voxels)
    matrix, rlist = matrix[keep], rlist[keep]
    reflections['cluster'] = 0
    columns = ['cluster', 'nb_reflections', 'nb_voxels', 'nb_scans', 'similarity']
    if len(rlist) < 2:
        return pd.DataFrame(columns=columns)
    sim = sparse_similarity(matrix, kind)

    def split(members, level):
        graph = sim[members][:, members]
        graph = graph.multiply(graph >= level)
        nb, labels = connected_components(graph, directed=False)
        groups = []
        for lab in range(nb):
            part = members[labels == lab]
            if len(part) < min_reflections:
                continue
            if len(part) > max_component and level < 0.95:
                if verbose:
                    print(f'component of {len(part)} reflections: split with a similarity >= {level + 0.05:.2f}')
                groups.extend(split(part, level + 0.05))
            else:
                groups.extend(_average_clusters(sim, part, threshold, method))
        return groups

    groups = [g for g in split(np.arange(len(rlist)), threshold) if len(g) >= min_reflections]
    rows = []
    for members in groups:
        seen = np.asarray(matrix[members].sum(axis=0)).ravel()
        voxels = np.flatnonzero(seen >= 0.5 * len(members))
        inside = sim[members][:, members]
        rows.append({'members': rlist[members], 'nb_reflections': len(members), 'nb_voxels': len(voxels),
                     'nb_scans': len(np.unique(_key_position_bin(vlist[voxels])[0])) if len(voxels) else 0,
                     'similarity': float(inside.sum() / max(1, len(members) ** 2 - len(members)))})
    rows.sort(key=lambda r: (-r['nb_voxels'], -r['nb_reflections']))
    index = reflections.set_index('reflection').index
    cluster = np.zeros(len(reflections), int)
    for k, row in enumerate(rows, start=1):
        cluster[index.get_indexer(row['members'])] = k
        row['cluster'] = k
    reflections['cluster'] = cluster
    table = pd.DataFrame([{key: r[key] for key in columns} for r in rows], columns=columns)
    if verbose:
        print(f'{len(rlist)} reflections clustered ({kind} similarity > {threshold}): {len(rows)} grain-clusters of '
              f'{min_reflections} reflections or more, {int((cluster > 0).sum())} reflections in them')
    return table


# --------------------------------------------------------------------------------------
#  4. VOXELS (SCAN x DEPTH BIN) -> CLUSTER -> OBSERVATIONS OF Daxm/grains3d
# --------------------------------------------------------------------------------------
def cluster_voxels(segments, reflections, clusters, bin_um: float = 2., min_fraction: float = 0.3,
                   min_spots: int = 2, tilt: float = 40.):
    """cluster of each voxel (scan position x depth bin): the grain-cluster with the largest fraction of its
    reflections seen in the voxel (completeness), if at least min_fraction and min_spots reflections.

    :return: voxels (pandas DataFrame: position, bin, ybeam_min, ybeam_max, cluster, nb_spots, completeness,
        second: the second cluster, second_completeness, nb_reflections: all the reflections seen in the voxel) and the
        observations (one line per run of consecutive voxels of a cluster in a scan) in the format of Daxm/grains3d:
        material ('spots'), dataset, position, row, col, x_um, y_um, ybeam, ybeam_min, ybeam_max, depth, depth_min,
        depth_max, thickness, grain3d (cluster), grain_name ('cluster k'), nb_spots (mean), completeness (mean),
        nb_reflections (mean), second_completeness (mean), nb_voxels"""
    import pandas as pd
    seg = segments[segments['reflection'].notna()]
    rows, keys = _voxel_keys(seg, bin_um)
    refl = seg['reflection'].to_numpy(int)[rows]
    pairs = np.unique(np.column_stack([refl, keys]), axis=0)
    cluster_of = reflections.set_index('reflection')['cluster']
    cl = cluster_of.reindex(pairs[:, 0]).fillna(0).to_numpy(int)
    nb_refl = clusters.set_index('cluster')['nb_reflections'] if len(clusters) else pd.Series(dtype=float)
    all_counts = pd.Series(pairs[:, 1]).value_counts()
    sel = cl > 0
    counts = pd.DataFrame({'key': pairs[sel, 1], 'cluster': cl[sel]}).value_counts().rename('nb_spots').reset_index()
    columns = ['position', 'bin', 'ybeam_min', 'ybeam_max', 'cluster', 'nb_spots', 'completeness', 'second',
               'second_completeness', 'nb_reflections']
    if not len(counts):
        return pd.DataFrame(columns=columns), pd.DataFrame()
    counts['completeness'] = counts['nb_spots'] / nb_refl.reindex(counts['cluster']).to_numpy()
    counts = counts.sort_values(['key', 'completeness', 'nb_spots'], ascending=[True, False, False])
    best = counts.groupby('key').head(1).set_index('key')
    second = counts.groupby('key').nth(1).set_index('key')
    voxels = best.copy()
    voxels['second'] = second['cluster'].reindex(voxels.index).fillna(0).astype(int)
    voxels['second_completeness'] = second['completeness'].reindex(voxels.index).fillna(0.)
    voxels['nb_reflections'] = all_counts.reindex(voxels.index).to_numpy()
    voxels = voxels[(voxels['completeness'] >= min_fraction) & (voxels['nb_spots'] >= min_spots)]
    position, bins = _key_position_bin(voxels.index.to_numpy())
    voxels = voxels.reset_index(drop=True)
    voxels.insert(0, 'position', position)
    voxels.insert(1, 'bin', bins)
    voxels.insert(2, 'ybeam_min', bins * bin_um)
    voxels.insert(3, 'ybeam_max', (bins + 1) * bin_um)
    voxels = voxels[columns].sort_values(['position', 'bin']).reset_index(drop=True)
    # runs of consecutive bins of the same cluster in a scan -> observations
    places = segments.drop_duplicates('position').set_index('position')[['dataset', 'row', 'col', 'x_um', 'y_um']]
    new_run = ((voxels['position'].diff() != 0) | (voxels['bin'].diff() != 1)
               | (voxels['cluster'].diff() != 0)).cumsum()
    grouped = voxels.groupby(new_run)
    obs = pd.DataFrame({'position': grouped['position'].first(), 'grain3d': grouped['cluster'].first(),
                        'ybeam_min': grouped['ybeam_min'].min(), 'ybeam_max': grouped['ybeam_max'].max(),
                        'nb_spots': grouped['nb_spots'].mean(), 'completeness': grouped['completeness'].mean(),
                        'nb_reflections': grouped['nb_reflections'].mean(),
                        'second_completeness': grouped['second_completeness'].mean(),
                        'nb_voxels': grouped.size()}).reset_index(drop=True)
    obs['ybeam'] = 0.5 * (obs['ybeam_min'] + obs['ybeam_max'])
    obs = obs.join(places, on='position')
    sin = np.sin(np.radians(tilt))
    for name in ('', '_min', '_max'):
        obs[f'depth{name}'] = obs[f'ybeam{name}'] * sin
    obs['thickness'] = obs['depth_max'] - obs['depth_min']
    obs['material'] = MATERIAL
    obs['grain_name'] = 'cluster ' + obs['grain3d'].astype(str)
    first = ['material', 'dataset', 'position', 'row', 'col', 'grain3d', 'grain_name', 'nb_spots', 'completeness',
             'ybeam', 'ybeam_min', 'ybeam_max', 'depth', 'depth_min', 'depth_max', 'thickness', 'x_um', 'y_um']
    obs = obs[first + [c for c in obs if c not in first]]
    return voxels, obs


def cluster_statistics(obs, clusters, voxels=None, bin_um: float = 2., tilt: float = 40.):
    """table of the grain-clusters: nb_reflections, nb_scans where it is found, depth range (depth_min, depth_max,
    median depth), volume (µm3: nb voxels x bin along the beam x grid cell), completeness (mean)"""
    import pandas as pd
    if not len(obs):
        return clusters
    cell = 1.
    for column in ('x_um', 'y_um'):
        values = np.unique(np.round(obs[column].to_numpy(float), 3))
        if len(values) > 1:
            cell *= float(np.median(np.diff(values)))
    w = obs['nb_voxels']
    g = obs.assign(w_depth=obs['depth'] * w, w_comp=obs['completeness'] * w).groupby('grain3d')
    stats = pd.DataFrame({'nb_scans_found': g['position'].nunique(), 'depth_min': g['depth_min'].min(),
                          'depth_max': g['depth_max'].max(), 'depth_mean': g['w_depth'].sum() / g['nb_voxels'].sum(),
                          'volume_um3': g['nb_voxels'].sum() * bin_um * np.sin(np.radians(tilt)) * cell,
                          'completeness': g['w_comp'].sum() / g['nb_voxels'].sum()})
    out = clusters.merge(stats, left_on='cluster', right_index=True, how='left')
    return out.sort_values('cluster').reset_index(drop=True)


# --------------------------------------------------------------------------------------
#  5. PLOTS AND .cor FILES OF THE GRAIN-CLUSTERS
# --------------------------------------------------------------------------------------
def _scan_lines(segments):
    """grid lines along the scan order: the slow index of the grid (row or col, the one changing least often with the
    position) and the positions where it changes. Returns name ('row' or 'col'), table position -> row, col"""
    grid = segments.groupby('position')[['row', 'col']].first().sort_index()
    changes = {name: int((grid[name].diff().fillna(0) != 0).sum()) for name in ('row', 'col')}
    slow = min(changes, key=changes.get)
    return slow, grid


def plot_reflection_depths(segments, reflections, cluster: int, ax=None, max_reflections: int = 40, obs=None,
                           zoom: bool = True, margin: int = 3):
    """depth segments of the reflections of a grain-cluster in the scans: x: scan position (the reflections of a
    scan side by side within its slot, one colour per reflection), y: depth. A crystal = segments at the same depths
    in neighbouring scans. Dotted vertical lines: start of a new line of the grid (new row or column, the slow index
    of the scan order); grey bands (obs: grain-cluster observations, cluster_voxels()): depth range given to the
    cluster in each scan. Bottom panel (ax None or a pair of axes): number of reflections of the cluster seen in each
    scan (below 0, grey: out of the depths of the cluster). zoom: x limited to the scans where the cluster is (obs),
    or where its reflections are seen (+- margin)"""
    import matplotlib.pyplot as plt
    members = reflections.loc[reflections['cluster'] == cluster].sort_values('nb_segments', ascending=False)
    nb_members = len(members)
    members = members['reflection'].to_numpy()[:max_reflections]
    if ax is None:
        _, ax = plt.subplots(2, 1, figsize=(14, 6), sharex=True, height_ratios=[3, 1], layout='constrained')
    ax_depth, ax_count = (ax[0], ax[1]) if np.ndim(ax) else (ax, None)
    seg = segments[segments['reflection'].isin(members)]
    order = {r: k for k, r in enumerate(members)}
    width = 0.8 / max(1, len(members))
    colors = plt.cm.viridis(np.linspace(0, 1, max(1, len(members))))
    inside = np.ones(len(seg), bool)
    mine = None
    if obs is not None:
        mine = obs[obs['grain3d'] == cluster]
        for p, lo, hi in mine[['position', 'depth_min', 'depth_max']].itertuples(index=False):
            ax_depth.add_patch(plt.Rectangle((p - 0.5, lo), 1., hi - lo, color='orange', alpha=0.3, lw=0, zorder=0))
        # segments in the depth range of the cluster in their scan (the others: the same reflection from another
        # crystal or a spot of another crystal at the same pixel)
        span = mine.groupby('position').agg(lo=('depth_min', 'min'), hi=('depth_max', 'max'))
        lo = seg['position'].map(span['lo']).to_numpy(float)
        hi = seg['position'].map(span['hi']).to_numpy(float)
        inside = (seg['depth_max'].to_numpy(float) >= lo) & (seg['depth_min'].to_numpy(float) <= hi)
    rank = seg['reflection'].map(order).to_numpy(int)
    xs = seg['position'].to_numpy(float) - 0.4 + width * rank
    ax_depth.vlines(xs[inside], seg['depth_min'].to_numpy()[inside], seg['depth_max'].to_numpy()[inside], lw=1.2,
                    colors=colors[rank[inside]], zorder=2)
    if (~inside).any():
        ax_depth.vlines(xs[~inside], seg['depth_min'].to_numpy()[~inside], seg['depth_max'].to_numpy()[~inside],
                        lw=0.8, colors='0.6', zorder=1)
    slow, grid = _scan_lines(segments)
    starts = grid.index[grid[slow].diff().fillna(1) != 0]
    shown = mine['position'] if mine is not None and len(mine) else seg['position']
    if zoom and len(shown):
        low, high = shown.min() - margin - 0.5, shown.max() + margin + 0.5
    else:
        low, high = grid.index.min() - 0.5, grid.index.max() + 0.5
    for a in (ax_depth, ax_count):
        if a is not None:
            for p in starts:
                a.axvline(p - 0.5, color='k', ls=':', lw=0.8)
    for p in starts:
        if low <= p <= high:
            ax_depth.text(p - 0.4, 1.01, f'{slow} {int(grid.loc[p, slow])}', transform=ax_depth.get_xaxis_transform(),
                          fontsize=7, ha='left', va='bottom')
    ax_depth.set_xlim(low, high)
    ax_depth.invert_yaxis()
    ax_depth.set_ylabel(G3.AXIS_LABELS['z'])
    ax_depth.set_title(f'cluster {cluster}: depth segments of {len(members)} of its {nb_members} reflections in each '
                       f'scan (dotted lines: new {slow} of the grid' + (', orange: depths given to the cluster, '
                                                                         'grey: segments out of them'
                                                                         if obs is not None else '') + ')',
                       fontsize=9, pad=14)
    if ax_count is not None:
        counts = seg[inside].groupby('position')['reflection'].nunique()
        ax_count.bar(counts.index, counts.to_numpy(), width=0.8, color='C0')
        if (~inside).any():
            out = seg[~inside].groupby('position')['reflection'].nunique()
            ax_count.bar(out.index, -out.to_numpy(), width=0.8, color='0.6')
            ax_count.axhline(0, color='k', lw=0.5)
        ax_count.set_ylabel('nb reflections' + ('\n(grey: out)' if (~inside).any() else ''))
        ax_count.set_xlabel('scan position (scan order of the grid)')
    else:
        ax_depth.set_xlabel('scan position (scan order of the grid)')
    return ax


class ClusterDepthBrowser(G3._Browser):
    """plot_reflection_depths() of a grain-cluster chosen with a slider (or typed): depth segments of its reflections
    scan by scan, number of reflections per scan, and its statistics (cluster_statistics())"""

    def __init__(self, segments, reflections, clusters, obs=None, cluster: int = 1, max_reflections: int = 40,
                 figsize=(14, 6)):
        import ipywidgets as widgets
        self.segments, self.reflections, self.clusters, self.obs = segments, reflections, clusters, obs
        nb = int(clusters['cluster'].max()) if len(clusters) else 1
        self.cluster = widgets.IntSlider(value=int(np.clip(cluster, 1, nb)), min=1, max=nb, description='cluster',
                                         continuous_update=False, layout=widgets.Layout(width='45%'))
        self.typed = widgets.BoundedIntText(value=self.cluster.value, min=1, max=nb, layout=widgets.Layout(width='90px'))
        widgets.jslink((self.cluster, 'value'), (self.typed, 'value'))
        self.max_reflections = widgets.IntText(value=max_reflections, description='max refl.',
                                               layout=widgets.Layout(width='160px'))
        self.zoom = widgets.Checkbox(value=True, description='zoom on its scans', indent=False)
        controls = [self.cluster, self.typed, self.max_reflections, self.zoom]
        self._setup(controls, figsize, 1, watched=[self.cluster, self.max_reflections, self.zoom])

    def draw(self, fig):
        """draw in fig the depth segments of the reflections of the selected cluster and its statistics text"""
        k = int(self.cluster.value)
        axes = fig.subplots(2, 1, sharex=True, height_ratios=[3, 1])
        plot_reflection_depths(self.segments, self.reflections, k, ax=axes, max_reflections=self.max_reflections.value,
                               obs=self.obs, zoom=self.zoom.value)
        fig.tight_layout()
        row = self.clusters[self.clusters['cluster'] == k]
        self.text.value = _cluster_text(row.iloc[0]) if len(row) else f'cluster {k}: not in the table'


def _cluster_text(c) -> str:
    parts = [f"<b>cluster {int(c['cluster'])}</b>: {int(c['nb_reflections'])} reflections"]
    if 'nb_scans_found' in c and np.isfinite(c['nb_scans_found']):
        parts.append(f"in {int(c['nb_scans_found'])} scans, depth {c['depth_min']:.1f} - {c['depth_max']:.1f} µm "
                     f"(mean {c['depth_mean']:.1f}), volume {c['volume_um3']:.0f} µm³, completeness "
                     f"{c['completeness']:.2f}")
    return ' '.join(parts)


def cluster_extents(volume: Dict[str, Any], obs, segments=None, margin: Optional[float] = None):
    """geometry of each grain-cluster of a voxel map (grains3d.voxelize()): nb_voxels, volume_um3, depth_min,
    depth_max, depth_mean (voxel centres), x_min .. x_max, y_min .. y_max (µm, voxel edges), size_x, size_y,
    eq_diameter_um, and whether it is fully inside the probed volume: inside_xy (no observation in the first or last
    row or column of the grid), inside_depth (deeper than the top and above the bottom of the probed depths, minus
    margin, default 2 voxels), inside (both). Probed depths: the depth segments of all the scans (segments) or the
    observations"""
    import pandas as pd
    from scipy import ndimage
    labels = volume['labels']
    v = volume['voxel']
    x, y, z = G3.volume_axes(volume)
    nb = int(labels.max())
    counts = np.bincount(labels.ravel(), minlength=nb + 1)
    zsum = np.bincount(labels.ravel(), weights=np.broadcast_to(z[:, None, None], labels.shape).ravel(),
                       minlength=nb + 1)
    rows = []
    for k, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        rows.append({'cluster': k, 'nb_voxels': int(counts[k]), 'volume_um3': counts[k] * v ** 3,
                     'depth_min': z[box[0].start] - v / 2, 'depth_max': z[box[0].stop - 1] + v / 2,
                     'depth_mean': zsum[k] / counts[k],
                     'y_min': y[box[1].start] - v / 2, 'y_max': y[box[1].stop - 1] + v / 2,
                     'x_min': x[box[2].start] - v / 2, 'x_max': x[box[2].stop - 1] + v / 2})
    table = pd.DataFrame(rows)
    if not len(table):
        return table
    table['size_x'] = table['x_max'] - table['x_min']
    table['size_y'] = table['y_max'] - table['y_min']
    table['eq_diameter_um'] = (6 * table['volume_um3'] / np.pi) ** (1 / 3)
    source = segments if segments is not None else obs
    top = float(np.nanpercentile(source['depth_min'], 0.1))
    bottom = float(np.nanpercentile(source['depth_max'], 99.9))
    margin = 2 * v if margin is None else margin
    row_lim = (obs['row'].min(), obs['row'].max()) if segments is None else (segments['row'].min(),
                                                                              segments['row'].max())
    col_lim = (obs['col'].min(), obs['col'].max()) if segments is None else (segments['col'].min(),
                                                                              segments['col'].max())
    g = obs.groupby('grain3d')
    edge = ((g['row'].min() <= row_lim[0]) | (g['row'].max() >= row_lim[1]) | (g['col'].min() <= col_lim[0])
            | (g['col'].max() >= col_lim[1]))
    if row_lim[0] == row_lim[1]:            # a single line of scans: only the columns count
        edge = (g['col'].min() <= col_lim[0]) | (g['col'].max() >= col_lim[1])
    table['inside_xy'] = ~table['cluster'].map(edge).fillna(True).astype(bool)
    table['inside_depth'] = (table['depth_min'] > top + margin) & (table['depth_max'] < bottom - margin)
    table['inside'] = table['inside_xy'] & table['inside_depth']
    table.attrs.update(top=top, bottom=bottom, rows=row_lim, cols=col_lim)
    return table


class ClusterSectionBrowser(G3.SectionBrowser):
    """grains3d.SectionBrowser of the grain-cluster voxel map with a cluster chosen with a slider (or typed; 0: all
    the clusters, none highlighted): its outline drawn in red in the section, the other clusters dimmed, and its
    depth range, mean depth, lateral size, volume and whether it is fully inside the probed volume
    (cluster_extents()). 'go to cluster': the section moves to the cluster (its mean depth, or its centre for a
    vertical section)"""

    def __init__(self, volume: Dict[str, Any], obs, clusters=None, segments=None, cluster: int = 0, figsize=(15, 5)):
        import ipywidgets as widgets
        self.extents = cluster_extents(volume, obs, segments)
        self.cluster_table = clusters
        nb = int(volume['labels'].max())
        self.cluster = widgets.IntSlider(value=int(np.clip(cluster, 0, nb)), min=0, max=nb,
                                         description='cluster (0: all)', continuous_update=False,
                                         style={'description_width': 'initial'}, layout=widgets.Layout(width='40%'))
        self.typed = widgets.BoundedIntText(value=self.cluster.value, min=0, max=nb, layout=widgets.Layout(width='90px'))
        widgets.jslink((self.cluster, 'value'), (self.typed, 'value'))
        self.goto = widgets.Checkbox(value=True, description='go to cluster', indent=False)
        self.dim = widgets.Checkbox(value=True, description='dim the others', indent=False)
        super().__init__(volume, obs, figsize=figsize)
        self.cluster.observe(self._goto, names='value')
        self.goto.observe(self._goto, names='value')
        self.dim.observe(lambda change: self.update(), names='value')
        if self.cluster.value:
            self._goto(None)

    def _setup(self, controls, figsize, ncols, subplot_kw=None, watched=None):
        import ipywidgets as widgets
        # rows of 4: section controls, then cluster, its number, the check boxes
        controls = list(controls[:4]) + [self.cluster, self.typed,
                                         widgets.HBox([self.goto, self.dim] + list(controls[4:]))]
        super()._setup(controls, figsize, ncols, subplot_kw, watched)

    def _goto(self, change):
        k = int(self.cluster.value)
        row = self.extents[self.extents['cluster'] == k] if len(self.extents) else []
        if self.goto.value and k > 0 and len(row):
            r = row.iloc[0]
            plane = self.plane.value
            target = {'z': r['depth_mean'], 'y': (r['y_min'] + r['y_max']) / 2,
                      'x': (r['x_min'] + r['x_max']) / 2}[plane]
            values = self.axes_values[plane]
            if plane == 'z':        # a depth where the cluster is (its mean depth may fall in a hole)
                labels = self.volume['labels']
                present = np.flatnonzero((labels == k).any(axis=(1, 2)))
                target = values[present[np.argmin(np.abs(values[present] - target))]]
            target = float(values[np.argmin(np.abs(values - target))])
            if abs(target - self.position.value) > 1e-6:
                self._busy = True
                self.position.value = target
                self._busy = False
        self.update()

    def draw(self, fig):
        """draw the section (grains3d.SectionBrowser.draw) with the outline of the selected cluster in red and the
        others dimmed"""
        super().draw(fig)
        ax, ax_hist = fig.axes[0], fig.axes[1]
        k = int(self.cluster.value)
        section_text = self.text.value
        ext = self.extents
        if k == 0 or not len(ext):
            if len(ext):
                section_text += '; ' + _summary_html(ext)
            self.text.value = section_text
            return
        _, labels, extent, _ = G3.section(self.volume, self.obs, 'grain3d', self.plane.value, self.position.value)
        mine = labels == k
        limits = ax.get_xlim(), ax.get_ylim()       # (the vertical sections: depth downwards)
        if self.dim.value:
            others = (labels > 0) & ~mine
            ax.imshow(np.ma.masked_where(~others, others.astype(float)), origin='lower', extent=extent, cmap='gray',
                      vmin=0, vmax=1, alpha=0.6, interpolation='nearest', aspect='equal')
        if mine.any():
            ny, nx = labels.shape
            xc = np.linspace(extent[0], extent[1], nx + 1)[:-1] + (extent[1] - extent[0]) / nx / 2
            yc = np.linspace(extent[2], extent[3], ny + 1)[:-1] + (extent[3] - extent[2]) / ny / 2
            ax.contour(xc, yc, mine.astype(float), levels=[0.5], colors='red', linewidths=2)
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
        names = self.obs.groupby('grain3d')['grain_name'].first()
        name = names.get(k, str(k))
        for t in ax_hist.get_yticklabels():
            if t.get_text() == name:
                t.set_color('red')
                t.set_fontweight('bold')
        info = _extent_html(ext, k, self.volume['voxel'], self.cluster_table)
        self.text.value = info + ('' if mine.any() else ' — <i>not in this section</i>') + f'<br>{section_text}'


def _extent_html(ext, k: int, voxel: float, cluster_table=None) -> str:
    """text of a grain-cluster from cluster_extents(): depth range and mean, lateral size, volume, nb of reflections
    and of scans, fully inside the probed volume or why not"""
    row = ext[ext['cluster'] == k] if len(ext) else ext
    if not len(row):
        return f'<b>cluster {k}</b>: no voxel'
    r = row.iloc[0]
    where = [] if r['inside_xy'] else ['at the edge of the grid']
    if r['depth_min'] <= ext.attrs['top'] + 2 * voxel:
        where.append('at the top of the probed depths')
    if r['depth_max'] >= ext.attrs['bottom'] - 2 * voxel:
        where.append('at the bottom of the probed depths')
    inside = ('<b style="color:green">fully inside the probed volume</b>' if r['inside'] else
              '<b style="color:red">not fully inside the probed volume</b> (' + ', '.join(where) + ')')
    extra = ''
    if cluster_table is not None:
        c = cluster_table[cluster_table['cluster'] == k]
        if len(c):
            extra = f", {int(c['nb_reflections'].iloc[0])} reflections"
            if 'nb_scans_found' in c and np.isfinite(c['nb_scans_found'].iloc[0]):
                extra += f" in {int(c['nb_scans_found'].iloc[0])} scans"
    return (f"<b>cluster {k}</b>{extra}: depth {r['depth_min']:.1f} - {r['depth_max']:.1f} µm "
            f"(mean {r['depth_mean']:.1f}), X {r['x_min']:.1f} - {r['x_max']:.1f} µm ({r['size_x']:.1f}), "
            f"Y {r['y_min']:.1f} - {r['y_max']:.1f} µm ({r['size_y']:.1f}), volume {r['volume_um3']:.0f} µm³ "
            f"(eq. diameter {r['eq_diameter_um']:.1f} µm); {inside}")


def _summary_html(ext) -> str:
    if not len(ext):
        return 'no grain-cluster'
    return (f'{len(ext)} clusters, {int(ext["inside"].sum())} fully inside the probed volume (not at the edge of the '
            f'grid nor at the top or bottom of the probed depths {ext.attrs["top"]:.1f} - '
            f'{ext.attrs["bottom"]:.1f} µm)')


class ClusterEnvelopeBrowser(G3._Browser):
    """grains3d.plot_envelopes() of the grain-cluster voxel map (seen from the top, colour: mean depth) with a
    cluster chosen with a slider (or typed; 0: all the clusters, none highlighted): its outline drawn in red, the
    others dimmed, and its depth range, mean depth, lateral size, volume and whether it is fully inside the probed
    volume (cluster_extents()). Right: its area vs depth (0: number of clusters and measured area vs depth).
    depth range: only the voxels within it are projected"""

    def __init__(self, volume: Dict[str, Any], obs, clusters=None, segments=None, cluster: int = 0,
                 names: bool = True, figsize=None, color_by: str = 'depth'):
        import ipywidgets as widgets
        self.volume, self.obs, self.cluster_table = volume, obs, clusters
        self.color_by = widgets.Dropdown(options=[('colour: mean depth', 'depth'), ('colour: cluster', 'grain')],
                                         value=color_by, layout=widgets.Layout(width='190px'))
        self.extents = cluster_extents(volume, obs, segments)
        x, y, z = G3.volume_axes(volume)
        self.coords = x, y, z
        nb = int(volume['labels'].max())
        self.cluster = widgets.IntSlider(value=int(np.clip(cluster, 0, nb)), min=0, max=nb,
                                         description='cluster (0: all)', continuous_update=False,
                                         style={'description_width': 'initial'}, layout=widgets.Layout(width='40%'))
        self.typed = widgets.BoundedIntText(value=self.cluster.value, min=0, max=nb, layout=widgets.Layout(width='90px'))
        widgets.jslink((self.cluster, 'value'), (self.typed, 'value'))
        self.dim = widgets.Checkbox(value=True, description='dim the others', indent=False)
        self.names = widgets.Checkbox(value=bool(names), description='names', indent=False)
        self.depth = widgets.FloatRangeSlider(value=(float(z[0]), float(z[-1])), min=float(z[0]), max=float(z[-1]),
                                              step=volume['voxel'], description='depth range', continuous_update=False,
                                              readout_format='.0f', layout=widgets.Layout(width='40%'))
        if figsize is None:
            width, height = G3._figsize(np.ptp(x), np.ptp(y))
            figsize = (width, height)
        controls = [self.cluster, self.typed, widgets.HBox([self.dim, self.names, self.color_by]), self.depth]
        self._setup(controls, figsize, 2, watched=[self.cluster, self.dim, self.names, self.depth, self.color_by])

    def draw(self, fig):
        """draw in fig the grain envelopes seen from the top with the selected cluster outlined in red, and its depth extent"""
        import matplotlib.pyplot as plt
        k = int(self.cluster.value)
        x, y, z = self.coords
        v = self.volume['voxel']
        ax, ax_depth = fig.subplots(1, 2, gridspec_kw={'width_ratios': [3, 1]})
        depth_range = self.depth.value
        full = depth_range[0] <= z[0] + 1e-6 and depth_range[1] >= z[-1] - 1e-6
        G3.plot_envelopes(self.volume, self.obs, ax=ax, names=self.names.value and not (k and self.dim.value),
                          depth_range=None if full else depth_range, color_by=self.color_by.value)
        zsel = (z >= depth_range[0] - 1e-6) & (z <= depth_range[1] + 1e-6)
        labels = self.volume['labels'][zsel]
        zs = z[zsel]
        if k:
            limits = ax.get_xlim(), ax.get_ylim()
            mine3d = labels == k
            mine = mine3d.any(axis=0)
            if self.dim.value:
                ax.add_patch(plt.Rectangle((limits[0][0], limits[1][0]), np.diff(limits[0])[0],
                                           np.diff(limits[1])[0], color='white', alpha=0.65, lw=0, zorder=5))
            if mine.any():
                ax.contourf(x, y, mine.astype(float), levels=[0.5, 1.5], colors=['red'], alpha=0.25, zorder=6)
                ax.contour(x, y, mine.astype(float), levels=[0.5], colors='red', linewidths=2.5, zorder=7)
                yy, xx = np.nonzero(mine)
                ax.text(x[int(np.median(xx))], y[int(np.median(yy))], f'cluster {k}', fontsize=8, color='darkred',
                        ha='center', va='center', zorder=8, fontweight='bold')
            ax.set_xlim(limits[0])
            ax.set_ylim(limits[1])
            area = mine3d.sum(axis=(1, 2)) * v * v
            ax_depth.fill_betweenx(zs, 0, area, color='red', alpha=0.3, step='mid', edgecolor='red')
            ax_depth.set_xlabel(f'area of cluster {k} (µm²)')
            info = _extent_html(self.extents, k, v, self.cluster_table)
            self.text.value = info + ('' if mine.any() else ' — <i>not in this depth range</i>')
        else:
            measured = (labels > 0).sum(axis=(1, 2)) * v * v
            counts = [len(np.unique(plane[plane > 0])) for plane in labels]
            ax_depth.step(counts, zs, where='mid', color='k', label='nb of clusters')
            ax_depth.set_xlabel('nb of clusters in the plane')
            twin = ax_depth.twiny()
            twin.step(measured, zs, where='mid', color='C0', alpha=0.7)
            twin.set_xlabel('measured area (µm², blue)', color='C0', fontsize=8)
            self.text.value = _summary_html(self.extents)
        ax_depth.set_ylim(zs[-1] + v / 2 if len(zs) else 1, zs[0] - v / 2 if len(zs) else 0)    # depth downwards
        ax_depth.set_ylabel(G3.AXIS_LABELS['z'])
        fig.tight_layout()


def write_cluster_cor(settings: dict, segments, reflections, cluster: int, folder: Optional[Union[str, Path]] = None,
                      verbose: bool = True) -> Optional[str]:
    """.cor file of a grain-cluster: its reflections (mean X, Y over the scans, max intensity), 2theta and chi
    computed with the wires calibration of the scan where it has the most reflections, for a source at the median
    depth of the cluster in this scan (quickdaxm.write_cor()). Default folder: <grid folder>/spot_clusters/cor"""
    from LaueTools import daxm_workflow as DW
    settings = {**DW.GRID_SETTINGS, **settings}
    members = reflections[reflections['cluster'] == cluster]
    if not len(members):
        return None
    seg = segments[segments['reflection'].isin(members['reflection'])]
    best = seg.groupby('dataset')['reflection'].nunique().idxmax()
    table, _ = DW._grid_table(settings)
    workdir = Path(table.loc[table['dataset'] == best, 'workdir'].iloc[0])
    results = QD.load_results(str(workdir / 'quickdaxm.h5'))
    ybeam = float(seg.loc[seg['dataset'] == best, 'ybeam'].median())
    n = len(members)
    spots = {'X': members['X'].to_numpy(float), 'Y': members['Y'].to_numpy(float),
             'intensity': members['intensity'].to_numpy(float), 'ybeam': np.full(n, ybeam),
             'depth': np.full(n, ybeam * np.sin(np.radians(float(results.get('sample_tilt', 40.))))),
             'extent': np.full(n, np.nan), 'wire': np.full(n, -1.), 'nb_dips': members['nb_scans'].to_numpy(float)}
    order = np.argsort(-spots['intensity'])
    spots = {key: value[order] for key, value in spots.items()}
    folder = Path(folder) if folder is not None else Path(settings['grid_folder']) / 'spot_clusters' / 'cor'
    pseudo = dict(results, spots=spots)
    path = QD.write_cor(pseudo, f'cluster_{cluster:04d}', str(folder), indices=np.arange(n), ybeam_for_angles=ybeam,
                        detector_offset='auto')
    if verbose:
        print(f'{path}: {n} reflections of cluster {cluster} (angles of scan {best}, ybeam {ybeam:.1f} µm)')
    return path


# --------------------------------------------------------------------------------------
#  ALL THE STEPS FOR A GRID
# --------------------------------------------------------------------------------------
def grid_microstructure(settings: dict, tolerance: float = 2.5, bin_um: float = 2., fraction: float = 0.25,
                        min_weight: float = 0.1, min_scans: int = 2, min_voxels: int = 3, kind: str = 'jaccard',
                        threshold: float = 0.5, min_reflections: int = 4, min_fraction: float = 0.3,
                        min_spots: int = 2, voxel: float = 1., along_beam: float = 0.4, smooth: float = 1.,
                        tilt: float = 40., beam_sign: int = 1, nb_cpus: Optional[int] = None, save: bool = True,
                        verbose: bool = True) -> Dict[str, Any]:
    """3D microstructure of a grid without indexation: grid_segments(), match_reflections(), cluster_reflections(),
    cluster_voxels(), grains3d.voxelize(). Saved in <grid folder>/spot_clusters: segments.csv, reflections.csv,
    clusters.csv, voxels.csv, grains3d_spots.h5 (grains3d.save_volume(): load_volume() reads it again)

    :return: dict segments, reflections, clusters (with cluster_statistics()), voxels, obs, volume, folder
    """
    segments = grid_segments(settings, fraction, min_weight, nb_cpus=nb_cpus, verbose=verbose)
    return microstructure_from_segments(segments, Path({**settings}['grid_folder']) / 'spot_clusters', tolerance,
                                        bin_um, min_scans, min_voxels, kind, threshold, min_reflections,
                                        min_fraction, min_spots, voxel, along_beam, smooth, tilt, beam_sign, save,
                                        verbose)


def microstructure_from_segments(segments, folder: Union[str, Path], tolerance: float = 2.5, bin_um: float = 2.,
                                 min_scans: int = 2, min_voxels: int = 3, kind: str = 'jaccard',
                                 threshold: float = 0.5, min_reflections: int = 4, min_fraction: float = 0.3,
                                 min_spots: int = 2, voxel: float = 1., along_beam: float = 0.4, smooth: float = 1.,
                                 tilt: float = 40., beam_sign: int = 1, save: bool = True,
                                 verbose: bool = True) -> Dict[str, Any]:
    """3D microstructure without indexation from the depth segments of the spots of a set of wire scans (columns of
    grid_segments(): dataset, position, row, col, x_um, y_um and SEGMENT_COLUMNS): match_reflections(),
    cluster_reflections(), cluster_voxels(), grains3d.voxelize(); saved in folder (reflections.csv, clusters.csv,
    voxels.csv, grains3d_spots.h5)"""
    from LaueTools.Daxm import grains3d as G3
    reflections = match_reflections(segments, tolerance)
    if verbose:
        print(f'{len(reflections)} reflections (spots within {tolerance} px in the scans), '
              f'{int((reflections["nb_scans"] >= min_scans).sum())} seen in {min_scans} scans or more')
    clusters = cluster_reflections(segments, reflections, bin_um, min_scans, min_voxels, kind, threshold,
                                   min_reflections=min_reflections, verbose=verbose)
    voxels, obs = cluster_voxels(segments, reflections, clusters, bin_um, min_fraction, min_spots, tilt)
    clusters = cluster_statistics(obs, clusters, voxels, bin_um, tilt)
    volume = None
    if len(obs):
        volume = G3.voxelize(obs, voxel=voxel, tilt=tilt, beam_sign=beam_sign, along_beam=along_beam,
                             smooth=smooth, verbose=verbose)
    folder = Path(folder)
    if save:
        folder.mkdir(parents=True, exist_ok=True)
        reflections.to_csv(folder / 'reflections.csv', index=False)
        clusters.to_csv(folder / 'clusters.csv', index=False)
        voxels.to_csv(folder / 'voxels.csv', index=False)
        if volume is not None:
            G3.save_volume(volume, obs, folder / 'grains3d_spots.h5')
        if verbose:
            print(f'saved in {folder}: reflections.csv, clusters.csv, voxels.csv'
                  + (', grains3d_spots.h5' if volume is not None else ''))
    return {'segments': segments, 'reflections': reflections, 'clusters': clusters, 'voxels': voxels, 'obs': obs,
            'volume': volume, 'folder': str(folder)}


def points_segments(summary, reference: Tuple[float, float], folder: Union[str, Path], tilt: float = 40.,
                    signs: Tuple[float, float] = (-1., -1.), fraction: float = 0.25, min_weight: float = 0.1,
                    bin_um: float = 1., smooth: float = 1., nb_cpus: Optional[int] = None, cache: bool = True,
                    verbose: bool = True):
    """depth segments of the spots of all the sample points of maps of wire scans (fscan2d ... zf ...: summary of
    daxm_workflow.run_quickdaxm_points(), columns dataset, line, point, xps, yps, workdir), as grid_segments(): row =
    index of the line (sorted by yps), col = point, x_um, y_um = position of the point in the sample frame
    (daxm_workflow.sample_coordinates() at ybeam = 0: grains3d frame X = x_um, Y = y_um + ybeam cos(tilt), depth =
    ybeam sin(tilt), beam_sign 1). Saved as folder/segments.csv (read again if cache and the same parameters)"""
    import json
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    from LaueTools import daxm_workflow as DW
    folder = Path(folder)
    path, params_path = folder / 'segments.csv', folder / 'segments_params.json'
    table = summary[summary['xps'].notna()] if 'xps' in summary else summary
    if 'error' in table:
        table = table[table['error'].isna()]
    table = table.reset_index(drop=True)
    params = {'fraction': fraction, 'min_weight': min_weight, 'bin_um': bin_um, 'smooth': smooth,
              'datasets': sorted(table['dataset'].tolist()), 'reference': list(map(float, reference)),
              'tilt': float(tilt), 'signs': list(map(float, signs)), 'order': 'line, point'}
    if cache and path.exists() and params_path.exists() and json.loads(params_path.read_text()) == params:
        segments = pd.read_csv(path)
        if verbose:
            print(f'{path}: {len(segments)} segments of {segments["dataset"].nunique()} points (cache)')
        return segments
    lines = table.groupby('line')['yps'].mean().sort_values().index.tolist()
    # positions in the scan order: line after line (sorted by yps), point after point along xps
    table = table.assign(_row=[lines.index(v) for v in table['line']]).sort_values(['_row', 'point']) \
        .drop(columns='_row').reset_index(drop=True)
    x, y, _ = DW.sample_coordinates(table['xps'].to_numpy(float), table['yps'].to_numpy(float),
                                    np.zeros(len(table)), reference, tilt, signs)
    places = pd.DataFrame({'dataset': table['dataset'], 'position': np.arange(len(table)),
                           'row': [lines.index(v) for v in table['line']], 'col': table['point'].astype(int),
                           'x_um': x, 'y_um': y}).set_index('dataset')
    tasks = [(name, str(Path(w) / 'quickdaxm.h5')) for name, w in zip(table['dataset'], table['workdir'])
             if (Path(w) / 'quickdaxm.h5').exists()]
    kwargs = {'fraction': fraction, 'min_weight': min_weight, 'bin_um': bin_um, 'smooth': smooth}
    nb_cpus = nb_cpus or min(32, os.cpu_count() or 1, max(1, len(tasks)))
    with ProcessPoolExecutor(nb_cpus) as pool:
        parts = list(pool.map(_scan_segments, [(p, kwargs) for _, p in tasks]))
    out = []
    for (name, _), part in zip(tasks, parts):
        if isinstance(part, str):
            print('skipped', part)
            continue
        place = places.loc[name]
        part.insert(0, 'dataset', name)
        for k, column in enumerate(('position', 'row', 'col', 'x_um', 'y_um')):
            part.insert(1 + k, column, place[column])
        out.append(part)
    segments = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    folder.mkdir(parents=True, exist_ok=True)
    segments.to_csv(path, index=False)
    params_path.write_text(json.dumps(params))
    if verbose:
        print(f'{path}: {len(segments)} segments of {len(out)} points')
    return segments


def points_microstructure(summary, reference: Tuple[float, float], folder: Union[str, Path], tilt: float = 40.,
                          signs: Tuple[float, float] = (-1., -1.), tolerance: float = 2.5, bin_um: float = 2.,
                          fraction: float = 0.25, min_weight: float = 0.1, min_scans: int = 2, min_voxels: int = 3,
                          kind: str = 'jaccard', threshold: float = 0.5, min_reflections: int = 4,
                          min_fraction: float = 0.3, min_spots: int = 2, voxel: float = 1., along_beam: float = 0.4,
                          smooth: float = 1., nb_cpus: Optional[int] = None, save: bool = True,
                          verbose: bool = True) -> Dict[str, Any]:
    """grid_microstructure() (3D microstructure without indexation: grain-clusters of Laue spots) for the sample
    points of maps of wire scans (points_segments()); results in folder (e.g. <points_folder()>/spot_clusters)"""
    segments = points_segments(summary, reference, folder, tilt, signs, fraction, min_weight, nb_cpus=nb_cpus,
                               verbose=verbose)
    return microstructure_from_segments(segments, folder, tolerance, bin_um, min_scans, min_voxels, kind, threshold,
                                        min_reflections, min_fraction, min_spots, voxel, along_beam, smooth, tilt, 1,
                                        save, verbose)


# --------------------------------------------------------------------------------------
#  6. COMPARISON WITH THE 3D GRAINS OF THE INDEXATION (Daxm/grains3d)
# --------------------------------------------------------------------------------------
def _fit_spots_xy(fitfile: str) -> np.ndarray:
    """Xexp, Yexp (pixels) of the indexed spots of the first grain of a .fit file"""
    try:
        lines = Path(fitfile).read_text(errors='replace').splitlines()
    except OSError:
        return np.zeros((0, 2))
    for i, line in enumerate(lines):
        if line.startswith('##spot_index'):
            names = line[2:].split()
            ix, iy = names.index('Xexp'), names.index('Yexp')
            rows = []
            for row in lines[i + 1:]:
                if row.startswith('#'):
                    break
                values = row.split()
                rows.append((float(values[ix]), float(values[iy])))
            return np.array(rows).reshape(-1, 2)
    return np.zeros((0, 2))


def indexed_reflections(reflections, obs, tolerance: float = 2.5, nb_threads: int = 32):
    """reflections indexed in the 3D grains of the indexation: the spots of the .fit file of each observation (obs of
    Daxm/grains3d, column 'file', with grain3d, grain_name, material) matched to the closest reflection (within
    tolerance pixels). Returns a pandas DataFrame: reflection, grain3d, grain_name, material, nb_obs (nb of
    observations of the grain where this reflection is indexed)"""
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    from scipy.spatial import cKDTree
    files = obs['file'].to_numpy()
    with ThreadPoolExecutor(nb_threads) as pool:
        spots = list(pool.map(_fit_spots_xy, files))
    tree = cKDTree(reflections[['X', 'Y']].to_numpy(float))
    ids = reflections['reflection'].to_numpy()
    rows = []
    for k, xy in enumerate(spots):
        if not len(xy):
            continue
        dist, nearest = tree.query(xy, distance_upper_bound=tolerance)
        found = np.isfinite(dist)
        for r in np.unique(ids[nearest[found]]):
            rows.append((int(r), int(obs['grain3d'].iloc[k])))
    table = pd.DataFrame(rows, columns=['reflection', 'grain3d'])
    table = table.value_counts().rename('nb_obs').reset_index()
    names = obs.groupby('grain3d')[['grain_name', 'material']].first()
    return table.join(names, on='grain3d')


def compare_spots(reflections, indexed):
    """grain-clusters vs indexed 3D grains, by their reflections (indexed_reflections()). One line per cluster:
    nb_reflections, nb_indexed (its reflections indexed in some grain), grain3d, grain_name, material of its best
    grain (sharing the most reflections), shared (nb of reflections in common), purity (shared / nb_indexed: 1 = all
    its indexed reflections belong to one grain), recall (shared / nb of reflections of this grain), second_grain"""
    import pandas as pd
    clustered = reflections.loc[reflections['cluster'] > 0, ['reflection', 'cluster']]
    # each reflection: the grain where it is indexed the most often
    main = indexed.sort_values('nb_obs', ascending=False).drop_duplicates('reflection')
    merged = clustered.merge(main[['reflection', 'grain3d']], on='reflection', how='left')
    grain_size = main.groupby('grain3d').size()
    rows = []
    for cluster, part in merged.groupby('cluster'):
        counts = part['grain3d'].dropna().astype(int).value_counts()
        row = {'cluster': int(cluster), 'nb_reflections': len(part), 'nb_indexed': int(counts.sum())}
        if len(counts):
            g = int(counts.index[0])
            row.update(grain3d=g, shared=int(counts.iloc[0]), purity=counts.iloc[0] / counts.sum(),
                       recall=counts.iloc[0] / grain_size.get(g, np.nan),
                       second_grain=int(counts.index[1]) if len(counts) > 1 else 0)
        rows.append(row)
    table = pd.DataFrame(rows)
    names = indexed.groupby('grain3d')[['grain_name', 'material']].first()
    if 'grain3d' in table:
        table = table.join(names, on='grain3d')
    return table


def _resample_labels(volume, points: np.ndarray) -> np.ndarray:
    """labels of a volume (voxelize()) at points (n, 3: x, y, z), 0 outside"""
    labels = volume['labels']
    index = np.rint((points - np.asarray(volume['origin'], float)) / volume['voxel']).astype(int)[:, ::-1]   # z, y, x
    inside = np.all((index >= 0) & (index < np.array(labels.shape)), axis=1)
    out = np.zeros(len(points), labels.dtype)
    out[inside] = labels[tuple(index[inside].T)]
    return out


def compare_volumes(spots_volume, volume, spot_match=None):
    """voxel by voxel comparison of the grain-clusters (spots_volume) with the indexed 3D grains (volume, resampled at
    the voxels of spots_volume). Returns a dict:
        'clusters': per cluster, nb_voxels, nb_both (also measured by the indexation), grain3d (indexed grain with
            the most of its voxels), overlap (fraction of nb_both in this grain), spot_grain (best grain of
            compare_spots(), if spot_match), agree (fraction of nb_both in spot_grain)
        'summary': voxels measured by each method and both, fraction of the common voxels where the cluster's grain
            (spot_grain, else its best voxel grain) is the indexed grain, adjusted Rand index of the two partitions on
            the common voxels"""
    import pandas as pd
    from scipy.special import comb
    from LaueTools.Daxm import grains3d as G3
    x, y, z = G3.volume_axes(spots_volume)
    zz, yy, xx = np.meshgrid(z, y, x, indexing='ij')
    points = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    a = spots_volume['labels'].ravel()
    b = _resample_labels(volume, points)
    both = (a > 0) & (b > 0)
    table = pd.DataFrame({'cluster': a[both], 'grain3d': b[both]})
    counts = table.value_counts().rename('n').reset_index()
    nb_voxels = pd.Series(a[a > 0]).value_counts().rename('nb_voxels')
    best = counts.sort_values('n', ascending=False).drop_duplicates('cluster').set_index('cluster')
    out = pd.DataFrame(nb_voxels).rename_axis('cluster')
    out['nb_both'] = counts.groupby('cluster')['n'].sum()
    out['grain3d'] = best['grain3d']
    out['overlap'] = best['n'] / out['nb_both']
    reference = out['grain3d'].copy()
    if spot_match is not None and 'grain3d' in spot_match:
        out['spot_grain'] = spot_match.set_index('cluster')['grain3d'].reindex(out.index)
        n_agree = counts.merge(out['spot_grain'].dropna().astype(int).rename('grain3d').reset_index(),
                               on=['cluster', 'grain3d']).set_index('cluster')['n']
        out['agree'] = n_agree.reindex(out.index).fillna(0) / out['nb_both']
        reference = out['spot_grain'].fillna(out['grain3d'])
    out = out.reset_index().sort_values('cluster')
    # agreement on the common voxels
    ref = reference.reindex(table['cluster']).to_numpy()
    agree = float(np.mean(ref == table['grain3d'].to_numpy())) if len(table) else np.nan
    n = counts['n'].to_numpy()
    sum_comb = comb(n, 2).sum()
    rows_comb = comb(counts.groupby('cluster')['n'].sum().to_numpy(), 2).sum()
    cols_comb = comb(counts.groupby('grain3d')['n'].sum().to_numpy(), 2).sum()
    total = comb(len(table), 2)
    expected = rows_comb * cols_comb / total if total else 0.
    ari = float((sum_comb - expected) / (0.5 * (rows_comb + cols_comb) - expected)) if total else np.nan
    summary = {'voxels_clusters': int((a > 0).sum()), 'voxels_indexed': int((volume['labels'] > 0).sum()),
               'voxels_indexed_in_box': int((b > 0).sum()), 'voxels_both': int(both.sum()),
               'agreement': agree, 'adjusted_rand_index': ari,
               'nb_clusters': int(len(out)), 'nb_grains_in_common_voxels': int(table['grain3d'].nunique())}
    return {'clusters': out, 'summary': summary}


def plot_compare_sections(spots_volume, spots_obs, volume, obs, plane: str = 'z', position: float = 10.,
                          match=None, axes=None):
    """the same section of the indexed 3D grains (left), of the grain-clusters (middle: coloured as the indexed grain
    they match, match: compare_volumes()['clusters'] with spot_grain or grain3d; white: no match) and the agreement
    (right: green same crystal, red different, grey measured by one method only)"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from LaueTools.Daxm import grains3d as G3
    x, y, z = G3.volume_axes(spots_volume)
    coords = {'x': x, 'y': y, 'z': z}
    k = int(np.argmin(np.abs(coords[plane] - position)))
    if plane == 'z':
        yy, xx = np.meshgrid(y, x, indexing='ij')
        points = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, z[k])])
        a, shape, extent, labels_xy = spots_volume['labels'][k], xx.shape, (x[0], x[-1], y[-1], y[0]), ('X', 'Y')
    elif plane == 'y':
        zz, xx = np.meshgrid(z, x, indexing='ij')
        points = np.column_stack([xx.ravel(), np.full(xx.size, y[k]), zz.ravel()])
        a, shape, extent, labels_xy = spots_volume['labels'][:, k], xx.shape, (x[0], x[-1], z[-1], z[0]), ('X', 'depth')
    else:
        zz, yy = np.meshgrid(z, y, indexing='ij')
        points = np.column_stack([np.full(yy.size, x[k]), yy.ravel(), zz.ravel()])
        a, shape, extent, labels_xy = spots_volume['labels'][:, :, k], yy.shape, (y[0], y[-1], z[-1], z[0]), \
            ('Y', 'depth')
    b = _resample_labels(volume, points).reshape(shape)
    mapping = {}
    if match is not None:
        column = 'spot_grain' if 'spot_grain' in match else 'grain3d'
        ref = match[column].fillna(match['grain3d']) if column == 'spot_grain' else match[column]
        mapping = dict(zip(match['cluster'], ref))
    mapped = np.vectorize(lambda c: int(mapping.get(c, 0)) if c > 0 and np.isfinite(mapping.get(c, np.nan)) else 0,
                          otypes=[int])(a)
    nb = int(max(volume['labels'].max(), 1))
    cmap = G3.label_colormap(nb)
    if axes is None:
        _, axes = plt.subplots(1, 3, figsize=(18, 5), layout='constrained')
    for ax, img, title in ((axes[0], b, 'indexation: 3D grains'),
                           (axes[1], mapped, 'grain-clusters (colour of the matched indexed grain)')):
        shown = np.ma.masked_equal(img, 0)
        ax.imshow(shown, cmap=cmap, vmin=0.5, vmax=nb + 0.5, extent=extent, interpolation='nearest', aspect='equal')
        ax.set_title(title, fontsize=10)
    unmatched = (a > 0) & (mapped == 0)
    axes[1].imshow(np.ma.masked_where(~unmatched, unmatched), cmap=ListedColormap(['0.6']), extent=extent,
                   interpolation='nearest', aspect='equal')
    state = np.zeros(shape, int)
    state[(a > 0) ^ (b > 0)] = 1
    state[(a > 0) & (b > 0) & (mapped == b)] = 2
    state[(a > 0) & (b > 0) & (mapped != b)] = 3
    axes[2].imshow(np.ma.masked_equal(state, 0), cmap=ListedColormap(['0.75', 'tab:green', 'tab:red']), vmin=0.5,
                   vmax=3.5, extent=extent, interpolation='nearest', aspect='equal')
    both = state >= 2
    axes[2].set_title(f'same crystal: {np.mean(state[both] == 2):.0%} of the voxels measured by both'
                      if both.any() else 'no common voxel', fontsize=10)
    for ax in axes:
        ax.set(xlabel=f'{labels_xy[0]} (µm)', ylabel=f'{labels_xy[1]} (µm)')
    axes[0].figure.suptitle(f'section {plane} = {coords[plane][k]:.1f} µm')
    return axes


# --------------------------------------------------------------------------------------
#  LAUE PATTERNS OF THE GRAIN-CLUSTERS: detector and gnomonic plane, browser
# --------------------------------------------------------------------------------------
CLUSTER_MARKERS = ('o', 's', '^', 'D', 'v', 'P', 'X', '*', '<', '>', 'p', 'h')


def cluster_style(k: int, nb: int) -> Dict[str, Any]:
    """marker and colour of grain-cluster k (1 ... nb; colours of grains3d.label_colormap(), as the 3D views)"""
    from LaueTools.Daxm import grains3d as G3
    return {'marker': CLUSTER_MARKERS[(k - 1) % len(CLUSTER_MARKERS)], 'color': G3.label_colormap(max(nb, 1))(k - 1)}


def reflections_gnomonic(reflections, detfile) -> np.ndarray:
    """gnomonic coordinates (nb reflections, 2) of the reflections (X, Y pixels) with the detector calibration of a
    .det file (or of the header of a .cor file); source at the depth zero (the spots of a crystal lie on lines of the
    gnomonic plane: zone axes)"""
    from LaueTools import grainimaging as GI
    return GI.gnomonic_coordinates(reflections[['X', 'Y']].to_numpy(float), detfile)


def plot_cluster_patterns(reflections, clusters: Optional[Sequence[int]] = None, ax=None, framedim=(2162, 2068),
                          size: float = 30., background: Optional[np.ndarray] = None, gnomonic: Optional[np.ndarray] = None,
                          highlight: Optional[int] = None, only: bool = False, size_by_intensity: bool = True,
                          legend: bool = True, vmin=None, vmax=None):
    """Laue pattern of each grain-cluster: its reflections with the marker and colour of the cluster (cluster_style(),
    black edges, size growing with the intensity if size_by_intensity), reflections in no cluster: small grey dots.
    ax: detector (X, Y pixels, background: an image, e.g. the max projection of a point) if gnomonic is None, else
    the gnomonic plane (gnomonic: coordinates of the reflections, reflections_gnomonic()). clusters: those drawn
    (default: all); highlight k: cluster k large on top, the others small and pale; only: cluster k alone"""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    if gnomonic is None:
        xs, ys = reflections['X'].to_numpy(float), reflections['Y'].to_numpy(float)
        if background is not None:
            framedim = background.shape
            image = np.log10(np.clip(background, 1, None))
            if vmin is None or vmax is None:
                lo, hi = np.percentile(image[image > 0], (50, 99.9)) if np.any(image > 0) else (0., 1.)
                vmin, vmax = (lo if vmin is None else vmin), (max(hi, lo + 1.) if vmax is None else vmax)
            ax.imshow(image, cmap='gray_r', origin='upper', vmin=vmin, vmax=vmax)
    else:
        xs, ys = np.asarray(gnomonic, float)[:, 0], np.asarray(gnomonic, float)[:, 1]
    cl = reflections['cluster'].to_numpy(int)
    nb = int(cl.max()) if len(cl) else 0
    chosen = sorted(set(cl) - {0}) if clusters is None else [int(k) for k in clusters]
    if only and highlight:
        chosen = [int(highlight)]
    inten = reflections['intensity'].to_numpy(float)
    scale = np.sqrt(inten / max(np.nanmax(inten), 1e-12)) if size_by_intensity else np.ones(len(inten))
    if not (only and highlight):
        free = cl == 0
        ax.scatter(xs[free], ys[free], s=6, c='0.6', lw=0, label=f'in no cluster ({int(free.sum())})', zorder=2)
    for k in chosen:
        sel = cl == k
        style = cluster_style(k, nb)
        dim = highlight is not None and highlight > 0 and k != highlight
        sizes = (0.25 if dim else 1.) * size * (0.3 + 1.7 * scale[sel])
        ax.scatter(xs[sel], ys[sel], s=sizes, marker=style['marker'],
                   color=(0.75, 0.75, 0.75, 0.5) if dim else style['color'], edgecolors='none' if dim else 'k',
                   linewidths=0.6, zorder=3 if dim else 5, label=None if dim else f'cluster {k} ({int(sel.sum())})')
    if gnomonic is None:
        ax.set(xlim=(0, framedim[1]), ylim=(framedim[0], 0), xlabel='X (pixel)', ylabel='Y (pixel)', aspect='equal')
    else:
        ax.set(xlabel='gnomonic X', ylabel='gnomonic Y', aspect='equal')
    if legend and (len(chosen) <= 15 or (highlight and highlight > 0)):
        ax.legend(fontsize=7, markerscale=1.0, loc='upper right', framealpha=0.85)
    return ax


class ClusterPatternBrowser(G3._Browser):
    """Laue patterns of the grain-clusters (plot_cluster_patterns()), detector (left, over the max image of a point)
    and gnomonic plane (right, detector calibration detfile: the spots of one crystal lie on lines, zone axes):
    menu 'cluster' (all, or one: highlighted over the others, or alone with 'only this cluster'), marker size,
    background image (contrast log10). Checkbox LIVE: interactive (zoom), else static image"""

    def __init__(self, reflections, clusters=None, background: Optional[np.ndarray] = None, detfile=None,
                 cluster: int = 0, figsize=(17, 8), live: Optional[bool] = None):
        import ipywidgets as widgets
        self.reflections, self.background = reflections, background
        self.gnomonic = None
        if detfile is not None:
            try:
                self.gnomonic = reflections_gnomonic(reflections, detfile)
            except Exception as err:   # pylint: disable=broad-except
                print(f'no gnomonic projection ({detfile}): {err}')
        counts = reflections[reflections['cluster'] > 0].groupby('cluster').size()
        depth = clusters.set_index('cluster')['depth_mean'] if clusters is not None and 'depth_mean' in clusters else {}
        options = [('all the clusters', 0)] + [
            (f"cluster {int(k)}: {int(n)} reflections" + (f", mean depth {depth[k]:.1f} µm" if k in depth else ''), int(k))
            for k, n in counts.items()]
        self.cluster = widgets.Dropdown(options=options, value=int(cluster) if int(cluster) in counts.index else 0,
                                        description='cluster', layout=widgets.Layout(width='380px'))
        self.only = widgets.Checkbox(value=False, description='only this cluster', indent=False)
        self.size = widgets.FloatSlider(value=40., min=5., max=200., step=5., description='marker size',
                                        continuous_update=False)
        self.show_image = widgets.Checkbox(value=background is not None, description='image', indent=False,
                                           disabled=background is None)
        controls = [self.cluster, self.only, self.size, self.show_image]
        self._setup(controls, figsize, 2, live=live)

    def draw(self, fig):
        """draw in fig the Laue patterns of the clusters on the detector (and in the gnomonic plane if a calibration is
        given)"""
        k = int(self.cluster.value)
        axes = fig.subplots(1, 2 if self.gnomonic is not None else 1, squeeze=False)[0]
        kwargs = dict(size=self.size.value, highlight=k if k else None, only=bool(self.only.value and k))
        plot_cluster_patterns(self.reflections, ax=axes[0], background=self.background if self.show_image.value
                              else None, **kwargs)
        axes[0].set_title('detector' + (f': cluster {k}' if k else ''), fontsize=9)
        if self.gnomonic is not None:
            plot_cluster_patterns(self.reflections, ax=axes[1], gnomonic=self.gnomonic, legend=False, **kwargs)
            axes[1].set_title('gnomonic plane (spots of one crystal on lines: zone axes)', fontsize=9)
        n = int((self.reflections['cluster'] == k).sum()) if k else int((self.reflections['cluster'] > 0).sum())
        self.text.value = (f'cluster {k}: {n} reflections' if k else
                           f'{n} reflections in {self.reflections["cluster"].max()} clusters, '
                           f'{int((self.reflections["cluster"] == 0).sum())} in none')
        fig.tight_layout()
