"""3D grains of a grid of quick DAXM scans (core sampling)

Each wire scan of the grid probes a core of the sample along the incident beam (inclined by the sample tilt,
40 degrees at BM32). Its depth layers are indexed (daxm_workflow.index_layers()): each indexed grain of a layer is an
*observation*: a segment of the core (the depths of its indexed spots) with an orientation (UB), a strain, lattice
parameters... This module:

- reads the observations from the .fit files (observations_from_fitfiles()), with their own depths (the depths of
  the indexed spots, not of the whole layer, which may mix several grains and materials) and cleans them
  (clean_observations(): too few spots, the same spots indexed with two materials);
- groups them into 3D grains (segment_grains()): same material, misorientation below a threshold (crystal symmetry)
  and segments of neighbouring cores close in space;
- builds a voxel map (voxelize(), 1 micron voxels by default): each voxel takes the grain of the closest observed
  segment (within max_distance), then the grain boundaries are smoothed. The lateral resolution is the step of the
  grid (the cores do not cross: no tomographic redundancy), the resolution along the beam that of the depths
  (~1-2 microns); the 1 micron voxels interpolate between the cores;
- shows them: envelopes of the grains seen from the top coloured by depth (plot_envelopes()), sections
  (plot_section(), SectionBrowser), the voxels in 3D cut by planes (VolumeBrowser3D, plotly), grain by grain
  (GrainBrowser), depth slices of the grid without voxels (DepthBrowser), segments in 3D (plot_cores_3d());
- statistics and distributions: over the grains (grain_statistics()), the grains of a layer at any depth
  (layer_statistics()), the voxels of a grain (voxel_table()), with describe() and plot_distributions().

Sample frame (microns): X across the beam, horizontal (axis of the grid columns: motor xech, xps or sx; col index
of grid_daxm_row_<r>_col_<c>), Y along the projection of the beam on the surface (axis of the grid rows: yech, yps or
sy; row index), Z depth below the depth zero of the wires calibration (> 0 inside the sample). The beam lies in the
Y-Z plane (BEAM_AXIS = 'Y'): a source at ybeam (microns along the beam) of the scan at (x, y) is at X = x,
Y = y + beam_sign * ybeam * cos(tilt), Z = ybeam * sin(tilt). beam_sign (+1 or -1) depends on the direction of the
motor: compare_beam_sign() tells which one connects the grains of neighbouring cores best.
(Before 2026-11: the beam was taken in the X-Z plane, BEAM_AXIS = 'X': segment the grains and voxelize again.)

Strains in 10-3 as in the .fit files, stresses in MPa, lattice parameters in Angstrom and degrees.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

TILT = 40.
BEAM_AXIS = 'Y'   # sample axis of the projection of the beam on the surface ('X' before 2026-11)
VOIGT = ('xx', 'yy', 'zz', 'yz', 'xz', 'xy')
_VOIGT_INDEX = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))

#: numeric quantities of an observation (columns of observations_from_fitfiles()) shown by default
QUANTITIES = (['depth', 'thickness', 'nb_spots', 'pixdev', 'misorientation', 'von_mises', 'eps_hydro']
              + [f'eps_sample_{k}' for k in VOIGT] + [f'eps_{k}' for k in VOIGT]
              + [f'eps_full_{k}' for k in VOIGT] + [f'stress_{k}' for k in VOIGT]
              + ['a', 'b', 'c', 'alpha', 'beta', 'gamma', 'a_full', 'b_full', 'c_full'])

_LABELS = {'depth': 'depth (µm)', 'thickness': 'thickness (µm)', 'misorientation': 'misorientation to grain (deg)',
           'von_mises': 'von Mises strain (1e-3)', 'eps_hydro': 'hydrostatic strain (1e-3)',
           'nb_spots': 'nb of indexed spots', 'pixdev': 'pixel deviation', 'grain3d': 'grain',
           'Z': 'depth (µm)'}


# names of the axes of the plots (sample frame: X, Y in the surface, depth Z below it, the beam in the plane Y-Z);
# set_axis_labels() to name them after the motors of an experiment (e.g. a pillar: x = xps, y = yps)
AXIS_LABELS = {'x': 'X (µm)', 'y': 'Y (µm)', 'z': 'depth (µm)'}


def set_axis_labels(x: Optional[str] = None, y: Optional[str] = None, z: Optional[str] = None) -> Dict[str, str]:
    """names of the axes X, Y and depth in all the plots of this module (and of spotclusters)"""
    for key, value in (('x', x), ('y', y), ('z', z)):
        if value:
            AXIS_LABELS[key] = value
    return AXIS_LABELS


def label(quantity: str) -> str:
    """axis label of a quantity (with its unit)"""
    if quantity in _LABELS:
        return _LABELS[quantity]
    if quantity.startswith('eps_'):
        return f'{quantity} (1e-3)'
    if quantity.startswith('stress_'):
        return f'{quantity} (MPa)'
    if quantity.split('_')[0] in ('a', 'b', 'c'):
        return f'{quantity} (Å)'
    if quantity.split('_')[0] in ('alpha', 'beta', 'gamma'):
        return f'{quantity} (deg)'
    return quantity


def _diverging(quantity: str) -> bool:
    return quantity.startswith(('eps_', 'stress_'))


# --------------------------------------------------------------------------------------
#  OBSERVATIONS: the indexed grains of the layers
# --------------------------------------------------------------------------------------
def _matrix(lines: List[str], i: int) -> np.ndarray:
    rows = [lines[i + j].replace('#', '').replace('[', '').replace(']', '').split()[:3] for j in (1, 2, 3)]
    return np.array(rows, dtype=float)


def _vector(lines: List[str], i: int) -> np.ndarray:
    text = ''
    for j in range(i + 1, min(i + 4, len(lines))):
        text += ' ' + lines[j].replace('#', '')
        if ']' in lines[j] or '[' not in text:
            break
    return np.array(text.replace('[', '').replace(']', '').replace(',', ' ').split(), dtype=float)


_BLOCKS = (('#UB matrix', 'UB', _matrix),
           ('#deviatoric strain in direct crystal frame', 'eps', _matrix),
           ('#deviatoric strain in crystal frame', 'eps', _matrix),
           ('#deviatoric strain in sample2 frame', 'eps_sample', _matrix),
           ('#full strain in sample2 frame', 'eps_full', _matrix),
           ('#stress in sample2 frame', 'stress', _matrix),
           ('#equivalent (von Mises) strain', 'von_mises', _vector),
           ('#hydrostatic strain', 'eps_hydro', _vector),
           ('#lattice parameters from full strain', 'lattice_full', _vector),
           ('#new lattice parameters', 'lattice', _vector))


def read_fit_observation(fitfile: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """first grain of a .fit file of a layer: material, nb of spots, pixel deviation, UB, strains (10-3: deviatoric
    in the crystal and sample frames, full strain with stress_zz = 0, hydrostatic, von Mises), stress (MPa), lattice
    parameters (deviatoric refinement, and from the full strain: a_full ...), and the depths of the indexed spots
    (ybeam: median, ybeam_min, ybeam_max: quantiles 10 and 90 %; depth: the same below the surface), the spot
    indices (spots) and their total intensity. None if the file has no grain"""
    lines = Path(fitfile).read_text(errors='replace').splitlines()
    out: Dict[str, Any] = {'material': '', 'nb_spots': 0, 'pixdev': np.nan}
    spots = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith('#Number of indexed spots') or line.startswith('# Number of indexed spots'):
            if 'UB' in out:     # second grain: not read
                break
            out['nb_spots'] = int(line.split(':')[-1])
        elif line.startswith('#Element') and i + 1 < len(lines):
            out['material'] = lines[i + 1].lstrip('#').strip()
        elif line.startswith(('#Mean Deviation', '# Mean Pixel Deviation', '#Mean Pixel Deviation')):
            out['pixdev'] = float(line.split(':')[-1])
        elif line.startswith('##spot_index') and spots is None:
            names = line[2:].split()
            rows = []
            for j in range(i + 1, len(lines)):
                if lines[j].startswith('#'):
                    break
                rows.append(lines[j].split())
            spots = dict(zip(names, np.array(rows, dtype=float).T)) if rows else {}
        else:
            for header, key, reader in _BLOCKS:
                if line.startswith(header) and key not in out:
                    try:
                        out[key] = reader(lines, i)
                    except (ValueError, IndexError):
                        pass
                    break
        i += 1
    if 'UB' not in out:
        return None
    for key in ('eps', 'eps_sample', 'eps_full', 'stress'):
        matrix = out.pop(key, None)
        for name, (k, m) in zip(VOIGT, _VOIGT_INDEX):
            out[f'{key}_{name}'] = float(matrix[k, m]) if matrix is not None else np.nan
    for key in ('von_mises', 'eps_hydro'):
        value = out.get(key)
        out[key] = float(value[0]) if value is not None and len(value) else np.nan
    for key, suffix in (('lattice', ''), ('lattice_full', '_full')):
        values = out.pop(key, None)
        for k, name in enumerate(('a', 'b', 'c', 'alpha', 'beta', 'gamma')):
            out[name + suffix] = float(values[k]) if values is not None and len(values) > k else np.nan
    spots = spots or {}
    ybeam = spots.get('ybeam')
    if ybeam is not None and len(ybeam):
        q10, q50, q90 = np.quantile(ybeam, [0.1, 0.5, 0.9])
        out.update(ybeam=float(q50), ybeam_min=float(q10), ybeam_max=float(q90))
    else:
        out.update(ybeam=np.nan, ybeam_min=np.nan, ybeam_max=np.nan)
    out['intensity'] = float(np.sum(spots['Intensity'])) if 'Intensity' in spots else np.nan
    out['spots'] = tuple(int(k) for k in spots.get('spot_index', ()))
    return out


def _read_one(path: str):
    try:
        return read_fit_observation(path)
    except Exception:       # unreadable file
        return None


def observations_from_fitfiles(layers, fit_folders: Dict[str, Union[str, Path]], nb_grains: int = 2,
                               positions=None, tilt: float = TILT, nb_threads: int = 16):
    """table (pandas DataFrame) of the observations of a grid: one line per grain indexed in a layer (.fit files
    <fit folder of the material>/<layer file name>_g<k>.fit), with the columns of read_fit_observation(), the layer
    (dataset, position, row, col, layer, layer_ybeam: median depth of all the spots of the layer), the grain index g
    in the .fit files, the position of the scan x_um, y_um (positions: table with columns position, x_um, y_um, e.g.
    daxm_workflow.grid_positions(); default: row and col) and the depths below the surface (depth, depth_min,
    depth_max = ybeam * sin(tilt), thickness = depth_max - depth_min)

    :param layers: table of the layers (daxm_workflow.load_grid_layers())
    :param fit_folders: {material: folder of its .fit files}
    """
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    tasks = []
    for k in range(len(layers)):
        stem = Path(layers['file'].iloc[k]).stem
        for material, folder in fit_folders.items():
            for g in range(nb_grains):
                path = Path(folder) / f'{stem}_g{g}.fit'
                if path.exists():
                    tasks.append((k, material, g, str(path)))
    with ThreadPoolExecutor(max(1, nb_threads)) as pool:
        values = list(pool.map(_read_one, [t[3] for t in tasks]))
    rows = []
    keys = [c for c in ('dataset', 'position', 'row', 'col', 'layer', 'workdir') if c in layers]
    for (k, material, g, path), value in zip(tasks, values):
        if value is None:
            continue
        info = {c: layers[c].iloc[k] for c in keys}
        info.update(layer_ybeam=float(layers['ybeam'].iloc[k]) if 'ybeam' in layers else np.nan,
                    layer_nb_spots=int(layers['nb_spots'].iloc[k]) if 'nb_spots' in layers else 0)
        value['material_key'] = material
        value['g'] = g
        value['file'] = path
        rows.append({**info, **value})
    obs = pd.DataFrame(rows)
    if not len(obs):
        return obs
    if positions is not None and len(positions):
        obs = obs.merge(positions[['position', 'x_um', 'y_um']], on='position', how='left')
    else:
        obs['x_um'], obs['y_um'] = obs['col'].astype(float), obs['row'].astype(float)
    sin = np.sin(np.radians(tilt))
    for name in ('', '_min', '_max'):
        obs[f'depth{name}'] = obs[f'ybeam{name}'] * sin
    obs['thickness'] = obs['depth_max'] - obs['depth_min']
    first = ['material', 'position', 'row', 'col', 'layer', 'g', 'nb_spots', 'pixdev', 'ybeam', 'ybeam_min',
             'ybeam_max', 'depth', 'depth_min', 'depth_max', 'thickness', 'x_um', 'y_um']
    return obs[[c for c in first if c in obs] + [c for c in obs if c not in first]]


def clean_observations(obs, min_spots: int = 20, max_pixdev: float = 1., overlap: float = 0.5,
                       verbose: bool = True):
    """observations kept for the grains: at least min_spots indexed spots, pixel deviation <= max_pixdev, and when
    two grains of the same layer share more than overlap of the spots of the smaller one (the same spots indexed
    with two materials, e.g. a few Cr spots indexed as Zr, or twice with one material), only the grain with more
    spots (then the smaller pixel deviation). Column 'rejected': reason, '' if kept. Returns the table of the kept
    observations (obs[obs['rejected'] == ''] of the whole table, which is returned as second value)"""
    obs = obs.copy()
    obs['rejected'] = ''
    obs.loc[obs['nb_spots'] < min_spots, 'rejected'] = f'< {min_spots} spots'
    obs.loc[(obs['rejected'] == '') & ~(obs['pixdev'] <= max_pixdev), 'rejected'] = f'pixdev > {max_pixdev}'
    for _, group in obs[obs['rejected'] == ''].groupby(['position', 'layer']):
        if len(group) < 2:
            continue
        order = group.sort_values(['nb_spots', 'pixdev'], ascending=[False, True]).index
        kept: List[int] = []
        for i in order:
            spots_i = set(obs.at[i, 'spots'])
            for j in kept:
                common = len(spots_i & set(obs.at[j, 'spots']))
                if common > overlap * max(1, min(len(spots_i), len(obs.at[j, 'spots']))):
                    obs.at[i, 'rejected'] = f"spots of {obs.at[j, 'material']} g{obs.at[j, 'g']}"
                    break
            else:
                kept.append(i)
    if verbose:
        counts = obs.groupby('material')['rejected'].apply(lambda r: f'{(r == "").sum()} kept / {len(r)}')
        print('observations: ' + ', '.join(f'{m} {c}' for m, c in counts.items()))
        reasons = obs.loc[obs['rejected'] != '', 'rejected']
        if len(reasons):
            print('  rejected: ' + ', '.join(f'{k}: {v}' for k, v in
                                             reasons.str.replace(r' g\d', '', regex=True).value_counts().items()))
    return obs[obs['rejected'] == ''].reset_index(drop=True), obs


# --------------------------------------------------------------------------------------
#  GEOMETRY OF THE CORES
# --------------------------------------------------------------------------------------
def beam_direction(tilt: float = TILT, beam_sign: int = 1, axis: Optional[str] = None) -> np.ndarray:
    """unit vector of the incident beam in the sample frame (X, Y, Z = depth): in the plane of axis (default
    BEAM_AXIS: 'Y') and Z"""
    t = np.radians(tilt)
    along = beam_sign * np.cos(t)
    if (axis or BEAM_AXIS).upper() == 'X':
        return np.array([along, 0., np.sin(t)])
    return np.array([0., along, np.sin(t)])


def across_beam(y, depth, tilt: float = TILT, beam_sign: int = 1):
    """coordinate (microns) along the direction perpendicular to the beam in the Y-Z plane, pointing up (towards the
    surface): Y axis rotated by 90 - tilt (50 deg at BM32). Constant along a segment of a core: y sin(tilt) for a
    core at y"""
    t = np.radians(tilt)
    return beam_sign * np.asarray(y, float) * np.sin(t) - np.asarray(depth, float) * np.cos(t)


def _segments(obs, tilt: float, beam_sign: int, min_length: float = 1.):
    """origin (n, 3) of the cores, direction (3,) and interval along the beam (t0, t1) of each observation (at
    least min_length microns long)"""
    origin = np.column_stack([obs['x_um'], obs['y_um'], np.zeros(len(obs))]).astype(float)
    t0, t1 = obs['ybeam_min'].to_numpy(float), obs['ybeam_max'].to_numpy(float)
    pad = np.maximum(0., min_length - (t1 - t0)) / 2
    return origin, beam_direction(tilt, beam_sign), t0 - pad, t1 + pad


def segment_distances(obs, tilt: float = TILT, beam_sign: int = 1, max_distance: float = 4.):
    """pairs (i, j), i < j, of observations whose segments are closer than max_distance (microns) and their distance.
    All the segments are parallel (the beam): distance between the lines, and gap along the beam"""
    origin, u, t0, t1 = _segments(obs, tilt, beam_sign)
    n = len(obs)
    pi, pj, dist = [], [], []
    for i in range(n - 1):
        d = origin[i + 1:] - origin[i]
        s = d @ u                                 # shift of the origin of j along the beam
        perp = np.linalg.norm(d - s[:, None] * u, axis=1)
        gap = np.maximum(0., np.maximum(t0[i + 1:] + s - t1[i], t0[i] - (t1[i + 1:] + s)))
        distance = np.hypot(perp, gap)
        close = np.flatnonzero(distance <= max_distance)
        pi.append(np.full(len(close), i))
        pj.append(close + i + 1)
        dist.append(distance[close])
    if not pi:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    return np.concatenate(pi), np.concatenate(pj), np.concatenate(dist)


def _rotations(obs) -> np.ndarray:
    from LaueTools import orientationclustering as OC
    return OC.orthonormalize(np.array([np.asarray(m, dtype=float) for m in obs['UB']]))


def _grid_step(obs) -> float:
    steps = []
    for column in ('x_um', 'y_um'):
        values = np.unique(np.round(obs[column].to_numpy(float), 3))
        if len(values) > 1:
            steps.append(np.median(np.diff(values)))
    return float(max(steps)) if steps else 1.


def segment_grains(obs, threshold: float = 1.0, max_distance: Optional[float] = None, tilt: float = TILT,
                   beam_sign: int = 1, verbose: bool = True):
    """3D grains: observations of the same material, misoriented by less than threshold (deg, with the symmetry of
    the material) and whose segments are closer than max_distance (microns, default 1.6 x the grid step: the
    neighbouring cores, diagonals included) are connected; a grain is a connected group. Adds the columns grain3d
    (1, 2 ... by decreasing nb of observations), grain_name ('Zr 1' ...: numbered per material), misorientation (deg,
    to the mean orientation of the grain) and X, Y, Z (centre of the segment in the sample frame). With a grid of
    one line, the grains are found along it."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from LaueTools import orientationclustering as OC
    from LaueTools.daxm_workflow import _proper_rotations
    obs = obs.reset_index(drop=True).copy()
    if max_distance is None:
        max_distance = 1.6 * _grid_step(obs)
    rot = _rotations(obs)
    pi, pj, _ = segment_distances(obs, tilt, beam_sign, max_distance)
    materials = obs['material'].to_numpy()
    same = materials[pi] == materials[pj]
    pi, pj = pi[same], pj[same]
    keep = np.zeros(len(pi), bool)
    ops_of = {m: _proper_rotations(m) for m in np.unique(materials)}
    for material, ops in ops_of.items():
        sel = materials[pi] == material
        if sel.any():
            keep[sel] = OC.misorientation(rot[pi[sel]], rot[pj[sel]], ops)[0] < threshold
    n = len(obs)
    graph = coo_matrix((np.ones(keep.sum()), (pi[keep], pj[keep])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    order = np.argsort(-sizes, kind='stable')
    rank = np.empty_like(order)
    rank[order] = np.arange(1, len(order) + 1)
    obs['grain3d'] = rank[labels]
    # mean orientation of each grain (symmetry variants aligned to its observation with most spots)
    obs['misorientation'] = 0.
    for grain, rows in obs.groupby('grain3d').groups.items():
        rows = np.asarray(rows)
        if len(rows) < 2:
            continue
        ops = ops_of[materials[rows[0]]]
        ref = rot[rows[np.argmax(obs['nb_spots'].to_numpy()[rows])]]
        _, best = OC.misorientation(np.repeat(ref[None], len(rows), 0), rot[rows], ops)
        mean = OC.orthonormalize((rot[rows] @ ops[best]).mean(axis=0))
        obs.loc[rows, 'misorientation'] = OC.misorientation(np.repeat(mean[None], len(rows), 0), rot[rows], ops)[0]
    names = {}
    for material, group in obs.groupby('material'):
        for k, grain in enumerate(sorted(group['grain3d'].unique()), 1):
            names[grain] = f'{material} {k}'
    obs['grain_name'] = obs['grain3d'].map(names)
    origin, u, _, _ = _segments(obs, tilt, beam_sign)
    centre = origin + obs['ybeam'].to_numpy(float)[:, None] * u
    obs['X'], obs['Y'], obs['Z'] = centre[:, 0], centre[:, 1], centre[:, 2]
    obs.attrs.update(tilt=float(tilt), beam_sign=int(beam_sign), beam_axis=BEAM_AXIS)
    if verbose:
        counts = obs.groupby('material')['grain3d'].nunique()
        multi = obs.groupby('grain3d').size()
        print(f'{obs["grain3d"].nunique()} grains ({", ".join(f"{m}: {c}" for m, c in counts.items())}), '
              f'{(multi > 1).sum()} seen in several layers or cores; threshold {threshold} deg, '
              f'max distance {max_distance:.1f} µm, beam_sign {beam_sign}')
    return obs


def compare_beam_sign(obs, threshold: float = 1.0, max_distance: Optional[float] = None, tilt: float = TILT):
    """nb of grains found with beam_sign +1 and -1: the right sign (direction of the beam along the row axis Y of
    the grid) connects more observations of neighbouring cores, so gives fewer grains"""
    out = {}
    for sign in (1, -1):
        grains = segment_grains(obs, threshold, max_distance, tilt, sign, verbose=False)
        sizes = grains.groupby('grain3d').size()
        out[sign] = {'nb_grains': int(len(sizes)), 'grains_with_several_observations': int((sizes > 1).sum()),
                     'observations_in_them': int(sizes[sizes > 1].sum())}
    return out


# --------------------------------------------------------------------------------------
#  VOXELS
# --------------------------------------------------------------------------------------
def voxelize(obs, voxel: float = 1., tilt: float = TILT, beam_sign: int = 1, max_distance: Optional[float] = None,
             along_beam: float = 0.4, smooth: float = 1., min_thickness: float = 1.,
             depth_range: Optional[Tuple[float, float]] = None, verbose: bool = True) -> Dict[str, Any]:
    """voxel map of the grains (observations with grain3d, segment_grains()): each voxel (side voxel, microns) takes
    the grain of the closest point of the observed segments if closer than max_distance (default: 0.6 x the grid
    step: between two cores, the closer one), else 0 (not measured). Distances along the beam count along_beam
    times (< 1: the gaps between the segments of a core, depths where no grain was indexed, are filled up to
    max_distance / along_beam from them). Then the boundaries are smoothed (smooth: sigma in voxels of a gaussian of
    the indicator of each grain, the highest wins; 0: none). Each voxel also gets the observation of its grain
    closest to it (obs_index), which gives the fields (volume_field()).

    :return: dict labels (nz, ny, nx) int32 (grain3d, 0: not measured), obs_index (int32, -1), origin (x, y, z of
        the centre of voxel [0, 0, 0]), voxel, tilt, beam_sign; axes: Z (depth), Y, X
    """
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter
    obs = obs.reset_index(drop=True)
    if max_distance is None:
        max_distance = 0.6 * _grid_step(obs) + voxel / 2
    origin, u, t0, t1 = _segments(obs, tilt, beam_sign, min_thickness / np.sin(np.radians(tilt)))
    points, owner = [], []
    for i in range(len(obs)):
        t = np.arange(t0[i], t1[i] + voxel / 4, voxel / 2)
        points.append(origin[i] + t[:, None] * u)
        owner.append(np.full(len(t), i))
    points, owner = np.concatenate(points), np.concatenate(owner)
    if depth_range is not None:
        sel = (points[:, 2] >= depth_range[0]) & (points[:, 2] <= depth_range[1])
        points, owner = points[sel], owner[sel]
    low = np.floor(points.min(axis=0) / voxel) * voxel
    high = np.ceil(points.max(axis=0) / voxel) * voxel
    axes = [np.arange(low[k], high[k] + voxel / 2, voxel) for k in range(3)]       # X, Y, Z
    zz, yy, xx = np.meshgrid(axes[2], axes[1], axes[0], indexing='ij')
    centres = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    def scaled(p):          # distances along the beam x along_beam
        return p + (along_beam - 1.) * (p @ u)[:, None] * u
    points_s, centres_s = scaled(points), scaled(centres)
    tree = cKDTree(points_s)
    distance, nearest = tree.query(centres_s, distance_upper_bound=max_distance, workers=-1)
    found = np.isfinite(distance)
    grain_of_obs = obs['grain3d'].to_numpy(int)
    labels = np.zeros(len(centres), np.int32)
    labels[found] = grain_of_obs[owner[nearest[found]]]
    labels = labels.reshape(zz.shape)
    if smooth and smooth > 0:
        best = np.zeros(labels.shape, np.float32)
        smoothed = np.zeros_like(labels)
        margin = int(np.ceil(3 * smooth))
        for grain in np.unique(labels[labels > 0]):
            where = np.nonzero(labels == grain)
            box = tuple(slice(max(0, w.min() - margin), w.max() + margin + 1) for w in where)
            value = gaussian_filter((labels[box] == grain).astype(np.float32), smooth)
            better = value > best[box]
            best[box][better] = value[better]
            smoothed[box][better] = grain
        smoothed[labels == 0] = 0
        labels = smoothed
    obs_index = np.full(labels.shape, -1, np.int32)
    flat_labels = labels.ravel()
    flat_index = obs_index.ravel()
    for grain in np.unique(flat_labels[flat_labels > 0]):
        mine = grain_of_obs[owner] == grain
        voxels = np.flatnonzero(flat_labels == grain)
        _, k = cKDTree(points_s[mine]).query(centres_s[voxels], workers=-1)
        flat_index[voxels] = owner[mine][k]
    volume = {'labels': labels, 'obs_index': obs_index, 'origin': (float(axes[0][0]), float(axes[1][0]),
              float(axes[2][0])), 'voxel': float(voxel), 'tilt': float(tilt), 'beam_sign': int(beam_sign),
              'beam_axis': BEAM_AXIS,
              'nb_grains': int(obs['grain3d'].max())}
    if verbose:
        measured = int((labels > 0).sum())
        print(f'voxels: {labels.shape[2]} x {labels.shape[1]} x {labels.shape[0]} (X, Y, Z) of {voxel} µm, '
              f'{measured} in {len(np.unique(labels[labels > 0]))} grains ({measured / labels.size:.0%} of the box)')
    return volume


def volume_axes(volume: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """X, Y, Z (microns) of the voxel centres along each axis"""
    nz, ny, nx = volume['labels'].shape
    x0, y0, z0 = volume['origin']
    v = volume['voxel']
    return x0 + v * np.arange(nx), y0 + v * np.arange(ny), z0 + v * np.arange(nz)


def volume_field(volume: Dict[str, Any], obs, quantity: str) -> np.ndarray:
    """3D array (Z, Y, X) of a quantity: a column of the observations (value of the observation of each voxel),
    'grain3d', 'material' (index in sorted materials), or 'Z' (depth of the voxel). nan where not measured"""
    labels, index = volume['labels'], volume['obs_index']
    out = np.full(labels.shape, np.nan, np.float32)
    measured = index >= 0
    if quantity == 'Z':
        z = volume_axes(volume)[2]
        out[measured] = np.broadcast_to(z[:, None, None], labels.shape)[measured]
    elif quantity == 'material':
        codes = np.unique(obs['material'], return_inverse=True)[1]
        out[measured] = codes[index[measured]]
    else:
        out[measured] = obs[quantity].to_numpy(float)[index[measured]]
    return out


def save_volume(volume: Dict[str, Any], obs, path: Union[str, Path]) -> str:
    """volume (voxelize()) and its observations in one hdf5 file (observations in the table 'obs', without UB and
    spots: in the columns UB_0 ... UB_8)"""
    import h5py
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = obs.drop(columns=[c for c in ('UB', 'spots') if c in obs]).copy()
    ub = np.array([np.asarray(m, float).ravel() for m in obs['UB']]) if 'UB' in obs else np.zeros((len(obs), 0))
    for k in range(ub.shape[1]):
        table[f'UB_{k}'] = ub[:, k]
    with h5py.File(path, 'w') as h:
        for key in ('labels', 'obs_index'):
            h.create_dataset(key, data=volume[key], compression='gzip')
        for key in ('origin', 'voxel', 'tilt', 'beam_sign'):
            h.attrs[key] = volume[key]
    table.to_hdf(path, key='obs', mode='a')
    return str(path)


def load_volume(path: Union[str, Path]):
    """volume and observations of save_volume()"""
    import h5py
    import pandas as pd
    with h5py.File(path, 'r') as h:
        volume = {key: h[key][()] for key in ('labels', 'obs_index')}
        volume.update({key: (tuple(h.attrs[key]) if key == 'origin' else h.attrs[key].item())
                       for key in ('origin', 'voxel', 'tilt', 'beam_sign')})
    obs = pd.read_hdf(path, key='obs')
    columns = [f'UB_{k}' for k in range(9)]
    if all(c in obs for c in columns):
        obs['UB'] = list(obs[columns].to_numpy().reshape(-1, 3, 3))
        obs = obs.drop(columns=columns)
    return volume, obs


# --------------------------------------------------------------------------------------
#  PLOTS
# --------------------------------------------------------------------------------------
def _range(values: np.ndarray, quantity: str) -> Tuple[Optional[float], Optional[float]]:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None, None
    low, high = np.percentile(values, [2, 98])
    if _diverging(quantity):
        m = max(abs(low), abs(high)) or 1.
        return -m, m
    return (low, high) if high > low else (low - 0.5, high + 0.5)


def label_colormap(nb: int, seed: int = 3):
    """one colour per grain label 1 ... nb, for vmin=0.5, vmax=nb+0.5: the distinct colours of tab10 (nb <= 10) or
    tab20 (nb <= 20), else random colours (neighbouring grains distinct)"""
    from matplotlib.colors import ListedColormap
    import matplotlib
    if nb <= 20:
        base = matplotlib.colormaps['tab10' if nb <= 10 else 'tab20']
        return ListedColormap([base(i) for i in range(max(nb, 1))])
    rng = np.random.default_rng(seed)
    import colorsys
    colors = [colorsys.hsv_to_rgb(h, s, v) for h, s, v in zip(rng.random(nb), 0.45 + 0.55 * rng.random(nb),
                                                               0.55 + 0.45 * rng.random(nb))]
    return ListedColormap(colors)


def _cmap(quantity: str, nb_labels: int = 20):
    if _diverging(quantity):
        return 'RdBu_r'
    if quantity == 'grain3d':
        return label_colormap(max(1, nb_labels))
    if quantity in ('depth', 'Z', 'depth_min', 'depth_max'):
        return 'viridis_r'
    return 'viridis'


def _figsize(width: float, height: float, max_width: float = 14., min_height: float = 3.) -> Tuple[float, float]:
    ratio = height / max(width, 1e-9)
    return max_width, float(np.clip(max_width * ratio * 0.85 + 1., min_height, 12.))


def plot_envelopes(volume: Dict[str, Any], obs, ax=None, material: Optional[str] = None,
                   depth_range: Optional[Tuple[float, float]] = None, cmap: str = 'viridis_r', fill: float = 0.25,
                   linewidth: float = 1., names: bool = False, min_name_area: float = 60., min_voxels: int = 1,
                   colorbar: bool = True, color_by: str = 'depth'):
    """grains seen from the top (sample surface): the outline of each grain (projection of its voxels along Z,
    within depth_range) filled and coloured with its mean depth, the deepest drawn first (the shallow grains on top);
    names: grain names written on the grains seen on more than min_name_area µm².
    color_by 'depth': fill and outline coloured with the mean depth of the grain (colorbar; the fill is transparent,
    fill alpha, and overlapping grains mix their colours: the outline has the exact colour); 'grain': one colour per
    grain (as plot_cores_3d()), legend with the mean depth of each grain.
    The grid of the cores is shifted along Y with the depth (tilted beam): the outlines are in the sample frame"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib import cm
    labels = volume['labels']
    x, y, z = volume_axes(volume)
    if ax is None:
        _, ax = plt.subplots(figsize=_figsize(np.ptp(x), np.ptp(y)))
    zsel = np.ones(len(z), bool) if depth_range is None else (z >= depth_range[0]) & (z <= depth_range[1])
    sub = labels[zsel]
    zs = z[zsel]
    material_of = obs.groupby('grain3d')['material'].first()
    names_of = obs.groupby('grain3d')['grain_name'].first() if 'grain_name' in obs else None
    grains = [g for g in np.unique(sub[sub > 0]) if material is None or material_of.get(g) == material]
    depths = {}
    for g in grains:
        where = sub == g
        if where.sum() >= min_voxels:
            depths[g] = float((zs[:, None, None] * where).sum() / where.sum())
    if not depths:
        ax.set_title('no grain')
        return ax
    norm = Normalize(*np.percentile(list(depths.values()), [2, 98]))
    colormap = plt.get_cmap(cmap)
    by_grain = color_by == 'grain'
    if by_grain:
        nb_labels = int(labels.max())
        grain_cmap = label_colormap(max(1, nb_labels))   # the colours of plot_cores_3d()
        grain_norm = Normalize(0.5, nb_labels + 0.5)
    v = volume['voxel']
    extent = (x[0] - v / 2, x[-1] + v / 2, y[0] - v / 2, y[-1] + v / 2)
    for g in sorted(depths, key=depths.get, reverse=True):
        mask = (sub == g).any(axis=0).astype(float)
        color = grain_cmap(grain_norm(g)) if by_grain else colormap(norm(depths[g]))
        if by_grain:
            ax.plot([], [], color=color, lw=4, label=f"{names_of.get(g, g) if names_of is not None else g}: "
                                                      f"mean depth {depths[g]:.1f} µm")
        if fill:
            ax.contourf(x, y, mask, levels=[0.5, 1.5], colors=[color], alpha=fill)
        ax.contour(x, y, mask, levels=[0.5], colors=[color], linewidths=linewidth)
        if names and names_of is not None and mask.sum() * v * v >= min_name_area:
            yy, xx = np.nonzero(mask)
            ax.text(x[int(np.median(xx))], y[int(np.median(yy))], names_of.get(g, str(g)), fontsize=6,
                    ha='center', va='center')
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_aspect('equal')
    ax.set_xlabel(AXIS_LABELS['x'])
    ax.set_ylabel(AXIS_LABELS['y'])
    title = f'{material or "all"} grains' + ('' if by_grain else ', colour: mean depth') + \
        (f' in {depth_range} µm' if depth_range else '')
    ax.set_title(title, fontsize=9)
    if by_grain:
        ax.legend(fontsize=7, loc='upper right', framealpha=0.8)
    elif colorbar:
        ax.figure.colorbar(cm.ScalarMappable(norm=norm, cmap=colormap), ax=ax, label='mean depth (µm)', shrink=0.8)
    return ax


def section(volume: Dict[str, Any], obs, quantity: str, plane: str = 'z', position: float = 0.,
            material: Optional[str] = None):
    """2D section of a quantity (volume_field()) and of the grain labels: plane 'z' (depth = position), 'y' or 'x'.
    Returns values, labels, extent (for imshow, origin='lower'), axis labels"""
    labels = volume['labels']
    x, y, z = volume_axes(volume)
    v = volume['voxel']
    field = volume_field(volume, obs, quantity)
    if material is not None:
        material_of = obs.groupby('grain3d')['material'].first()
        keep = np.isin(labels, [g for g, m in material_of.items() if m == material])
        field = np.where(keep, field, np.nan)
    if plane == 'z':
        k = int(np.clip(round((position - z[0]) / v), 0, len(z) - 1))
        return (field[k], labels[k], (x[0] - v / 2, x[-1] + v / 2, y[0] - v / 2, y[-1] + v / 2),
                (AXIS_LABELS['x'], AXIS_LABELS['y']))
    if plane == 'y':
        k = int(np.clip(round((position - y[0]) / v), 0, len(y) - 1))
        return (field[:, k], labels[:, k], (x[0] - v / 2, x[-1] + v / 2, z[0] - v / 2, z[-1] + v / 2),
                (AXIS_LABELS['x'], AXIS_LABELS['z']))
    k = int(np.clip(round((position - x[0]) / v), 0, len(x) - 1))
    return (field[:, :, k], labels[:, :, k], (y[0] - v / 2, y[-1] + v / 2, z[0] - v / 2, z[-1] + v / 2),
            (AXIS_LABELS['y'], AXIS_LABELS['z']))


def _boundaries(labels: np.ndarray) -> np.ndarray:
    edge = np.zeros(labels.shape, bool)
    edge[1:] |= labels[1:] != labels[:-1]
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    return edge & (labels > 0)


def plot_section(volume: Dict[str, Any], obs, quantity: str = 'grain3d', plane: str = 'z', position: float = 0.,
                 material: Optional[str] = None, ax=None, boundaries: bool = True, vrange=None, colorbar: bool = True):
    """section of the voxel map (plane 'z': at depth position, 'y' or 'x': vertical) coloured with a quantity,
    grain boundaries in black. Hover: grain and value"""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(14, 5))
    values, labels, extent, (xlabel, ylabel) = section(volume, obs, quantity, plane, position, material)
    nb = int(volume.get('nb_grains') or obs['grain3d'].max())
    vmin, vmax = vrange or ((0.5, nb + 0.5) if quantity == 'grain3d' else _range(values, quantity))
    im = ax.imshow(values, origin='lower', extent=extent, cmap=_cmap(quantity, nb), vmin=vmin, vmax=vmax,
                   interpolation='nearest', aspect='equal')
    if boundaries:
        edge = _boundaries(labels)
        ax.imshow(np.ma.masked_where(~edge, edge), origin='lower', extent=extent, cmap='gray_r', vmin=0, vmax=1,
                  interpolation='nearest', aspect='equal')
    if plane != 'z':
        ax.invert_yaxis()       # depth downwards
    names = obs.groupby('grain3d')['grain_name'].first().to_dict() if 'grain_name' in obs else {}
    ny, nx = labels.shape

    def format_coord(px, py):
        j = int((px - extent[0]) / (extent[1] - extent[0]) * nx)
        i = int((py - extent[2]) / (extent[3] - extent[2]) * ny)
        if 0 <= i < ny and 0 <= j < nx and labels[i, j] > 0:
            return f'{xlabel[0]}={px:.1f} {ylabel[0]}={py:.1f}  {names.get(labels[i, j], labels[i, j])}  ' \
                   f'{quantity}={values[i, j]:.4g}'
        return f'{xlabel[0]}={px:.1f} {ylabel[0]}={py:.1f}'
    ax.format_coord = format_coord
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    where = {'z': f'depth {position:.1f} µm', 'y': f'Y = {position:.1f} µm', 'x': f'X = {position:.1f} µm'}[plane]
    ax.set_title(f'{quantity} ({material or "all"}), {where}', fontsize=9)
    if colorbar and quantity != 'grain3d':
        ax.figure.colorbar(im, ax=ax, label=label(quantity), shrink=0.8)
    return ax


def plot_cores_3d(obs, quantity: str = 'grain3d', material: Optional[str] = None, ax=None, tilt: float = TILT,
                  beam_sign: int = 1, linewidth: float = 3., vrange=None):
    """segments of the observations in 3D (sample frame), coloured with a quantity: a fast 3D view of the grid
    (the 1 micron voxels are shown in sections, SectionBrowser)"""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    if material is not None:
        obs = obs[obs['material'] == material]
    obs = obs.reset_index(drop=True)
    if ax is None:
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(projection='3d')
    origin, u, t0, t1 = _segments(obs, tilt, beam_sign)
    segments = np.stack([origin + t0[:, None] * u, origin + t1[:, None] * u], axis=1)
    values = obs[quantity].to_numpy(float)
    nb = int(obs['grain3d'].max()) if 'grain3d' in obs else 20
    vmin, vmax = (0.5, nb + 0.5) if quantity == 'grain3d' else (vrange or _range(values, quantity))
    lines = Line3DCollection(segments, cmap=_cmap(quantity, nb), linewidths=linewidth)
    lines.set_array(values)
    lines.set_clim(vmin, vmax)
    ax.add_collection3d(lines)
    low, high = segments.reshape(-1, 3).min(axis=0), segments.reshape(-1, 3).max(axis=0)
    flat = high - low < 1.          # one core (or one line of cores): 1 µm wide along that axis
    low, high = np.where(flat, low - 0.5, low), np.where(flat, high + 0.5, high)
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_zlim(high[2], low[2])        # depth downwards
    ax.set_xlabel(AXIS_LABELS['x'])
    ax.set_ylabel(AXIS_LABELS['y'])
    ax.set_zlabel(AXIS_LABELS['z'])
    try:
        ax.set_box_aspect(high - low)
    except Exception:
        pass
    if quantity != 'grain3d':
        ax.figure.colorbar(lines, ax=ax, label=label(quantity), shrink=0.6)
    ax.set_title(f'{quantity} ({material or "all"})', fontsize=9)
    return ax


def depth_map(obs, quantity: str, depth: float, thickness: float = 2., material: Optional[str] = None,
              nb_rows: Optional[int] = None, nb_cols: Optional[int] = None) -> np.ndarray:
    """map (rows x cols of the grid) of a quantity of the observations crossing the slab [depth - thickness / 2,
    depth + thickness / 2] (several: the one with most spots); nan elsewhere. All the cores are shifted by the same
    amount along Y at a given depth, so the map is a section of the sample parallel to the surface"""
    sel = obs[(obs['depth_max'] >= depth - thickness / 2) & (obs['depth_min'] <= depth + thickness / 2)]
    if material is not None:
        sel = sel[sel['material'] == material]
    rows = int(nb_rows or obs['row'].max() + 1)
    cols = int(nb_cols or obs['col'].max() + 1)
    out = np.full((rows, cols), np.nan)
    if len(sel):
        sel = sel.sort_values('nb_spots')
        out[sel['row'].astype(int), sel['col'].astype(int)] = sel[quantity].astype(float)
    return out


def _numeric_columns(obs, quantities=None) -> List[str]:
    quantities = QUANTITIES if quantities is None else quantities
    return [q for q in quantities if q in obs and np.isfinite(obs[q].to_numpy(float)).any()]


# browsers (_Browser) at the start: True interactive figure (ipympl: zoom, mouse hovering, clicks), False static
# image (always displayed by the frontend; a checkbox LIVE in each browser switches)
BROWSER_LIVE = False


class _Browser:
    """figure inside a widget box, with a checkbox LIVE: interactive ipympl canvas (zoom, mouse hovering, clicks), or
    static image (drawn with Agg: always displayed, lighter for the frontend); start: live (argument of _setup) or
    BROWSER_LIVE. Without ipympl: static image only"""

    def _setup(self, controls, figsize, ncols, subplot_kw=None, watched=None, live: Optional[bool] = None):
        import matplotlib.pyplot as plt
        import ipywidgets as widgets
        from IPython.display import display
        self.figsize, self.ncols, self.subplot_kw = figsize, ncols, subplot_kw
        self.text = widgets.HTML()
        from LaueTools.Daxm.pillarbrowsers import can_be_live
        self.can_be_live = can_be_live()   # own ipympl canvas: works with %matplotlib inline too
        live = BROWSER_LIVE if live is None else bool(live)
        self.w_live = widgets.Checkbox(value=live and self.can_be_live, description='LIVE (zoom, hovering, clicks)',
                                       indent=False, disabled=not self.can_be_live,
                                       layout=widgets.Layout(width='230px'))
        self.static_out = widgets.Output()
        self.fig = None
        self.box = widgets.VBox([])
        for w in (controls if watched is None else watched):
            w.observe(lambda change: self.update(), names='value')
        self.w_live.observe(lambda change: self._switch(), names='value')
        rows = [widgets.HBox(controls[k:k + 4]) for k in range(0, len(controls), 4)]
        self._rows = rows
        display(self.box)
        self._switch()

    @property
    def widget_canvas(self) -> bool:
        """True if the figure is shown as a live ipympl canvas (ipympl available and LIVE checked)"""
        return bool(self.can_be_live and self.w_live.value)

    def _switch(self):
        """live canvas or static image (checkbox LIVE)"""
        if self.widget_canvas:
            if self.fig is None or not hasattr(self.fig.canvas, 'header_visible'):
                # own interactive canvas, not registered in pyplot: plt.close('all') of the next cells does not close it
                from matplotlib.figure import Figure
                from ipympl.backend_nbagg import Canvas, FigureManager
                self.fig = Figure(figsize=self.figsize, facecolor='white')
                FigureManager(Canvas(self.fig), 0)
                self.fig.canvas.header_visible = False
            self.out = self.fig.canvas
        else:
            self.out = self.static_out
        self.box.children = tuple(self._rows) + (self.w_live, self.text, self.out)
        self.update()

    def update(self):
        """redraw: on the live canvas, or as a static png image drawn with Agg"""
        if self.widget_canvas:
            self.fig.clf()
            self.draw(self.fig)
            self.fig.canvas.draw_idle()
            return
        import io
        from IPython.display import Image, display
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        fig = Figure(figsize=self.figsize)
        FigureCanvasAgg(fig)
        self.draw(fig)
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=100)
        self.static_out.clear_output(wait=True)
        with self.static_out:
            display(Image(data=buffer.getvalue()))

    def draw(self, fig):
        """draw the content in the matplotlib Figure fig; implemented by the subclasses"""
        raise NotImplementedError


class DepthBrowser(_Browser):
    """depth slices of the grid without voxels: map (rows x columns) of a quantity of the observations crossing the
    slab at the chosen depth (depth_map()), and its distribution per material (all the observations of the slab).
    Sliders: depth, thickness; menus: quantity, material"""

    def __init__(self, obs, quantities=None, depth: Optional[float] = None, thickness: float = 2.,
                 figsize=(14, 4.8)):
        import ipywidgets as widgets
        self.obs = obs
        self.quantities = (['grain3d'] if 'grain3d' in obs else []) + _numeric_columns(obs, quantities)
        low, high = float(np.floor(obs['depth_min'].min())), float(np.ceil(obs['depth_max'].max()))
        self.depth = widgets.FloatSlider(value=depth if depth is not None else (low + high) / 2, min=low, max=high,
                                         step=0.5, description='depth (µm)', continuous_update=False,
                                         layout=widgets.Layout(width='45%'))
        self.thickness = widgets.FloatSlider(value=thickness, min=0.5, max=20., step=0.5, description='thickness',
                                             continuous_update=False)
        self.quantity = widgets.Dropdown(options=self.quantities, value=self.quantities[0] if 'depth' not in
                                         self.quantities else 'depth', description='quantity')
        self.material = widgets.Dropdown(options=['all'] + sorted(obs['material'].unique()), description='material')
        # colour range of the map: auto (2 - 98 % of the values of the current slab) or absolute vmin, vmax (slider)
        self.auto_range = widgets.Checkbox(value=True, description='auto contrast (slab)', indent=False,
                                           layout=widgets.Layout(width='170px'))
        self.color_range = widgets.FloatRangeSlider(description='vmin, vmax', continuous_update=False,
                                                    readout_format='.4g', layout=widgets.Layout(width='55%'))
        self._range_key = None   # (quantity, material) of the bounds of the slider
        self._syncing = False
        main = [self.depth, self.thickness, self.quantity, self.material]
        self.color_range.observe(self._on_color_range, names='value')
        self.auto_range.observe(lambda change: self.update(), names='value')
        self._setup(main + [self.auto_range, self.color_range], figsize, 2, watched=main)

    def _on_color_range(self, change):
        if self._syncing:
            return
        self._syncing = True
        self.auto_range.value = False   # values chosen by hand: kept when the depth changes
        self._syncing = False
        self.update()

    def _set_color_range(self, low, high, vmin, vmax):
        """bounds and value of the colour range slider, without redrawing"""
        self._syncing = True
        try:
            with self.color_range.hold_trait_notifications():
                if low is not None:
                    self.color_range.max = max(high, self.color_range.min)
                    self.color_range.min = low
                    self.color_range.max = high
                    self.color_range.step = (high - low) / 5000 or 1e-6
                self.color_range.value = (max(vmin, self.color_range.min), min(vmax, self.color_range.max))
        finally:
            self._syncing = False

    def _color_limits(self, values, quantity, material):
        """vmin, vmax of the map: auto (current slab) or the slider (absolute values)"""
        data = self.obs[quantity] if material is None else self.obs.loc[self.obs['material'] == material, quantity]
        data = np.asarray(data, float)
        data = data[np.isfinite(data)]
        if not len(data):
            return None, None
        key = (quantity, material)
        low, high = (float(v) for v in np.percentile(data, [0.1, 99.9]))   # bounds of the slider (outliers out)
        if _diverging(quantity):
            low, high = -max(abs(low), abs(high)), max(abs(low), abs(high))
        if high <= low:
            low, high = low - 0.5, high + 0.5
        if self.auto_range.value or key != self._range_key:
            vmin, vmax = _range(values, quantity)
            if vmin is None:   # empty slab: range of all the depths
                vmin, vmax = _range(data, quantity)
            self._set_color_range(low if key != self._range_key else None, high, vmin, vmax)
            self._range_key = key
            if self.auto_range.value:
                return vmin, vmax
        return self.color_range.value

    def draw(self, fig):
        """draw in fig the map of the quantity at the chosen depth and its distribution per material"""
        quantity, depth, thickness = self.quantity.value, self.depth.value, self.thickness.value
        material = None if self.material.value == 'all' else self.material.value
        ax_map, ax_hist = fig.subplots(1, 2, gridspec_kw={'width_ratios': [2.2, 1]})
        values = depth_map(self.obs, quantity, depth, thickness, material)
        nb = int(self.obs['grain3d'].max()) if 'grain3d' in self.obs else 1
        self.color_range.disabled = self.auto_range.disabled = quantity == 'grain3d'
        vmin, vmax = (self._color_limits(values, quantity, material) if quantity != 'grain3d' else (0.5, nb + 0.5))
        im = ax_map.imshow(values, origin='lower', cmap=_cmap(quantity, nb), vmin=vmin, vmax=vmax,
                           interpolation='nearest')
        if quantity != 'grain3d':
            fig.colorbar(im, ax=ax_map, label=label(quantity), shrink=0.85)
        ax_map.set_xlabel('column')
        ax_map.set_ylabel('row')
        ax_map.set_title(f'{quantity} ({material or "all"}), depth {depth - thickness / 2:.1f} - '
                         f'{depth + thickness / 2:.1f} µm', fontsize=9)
        slab = self.obs[(self.obs['depth_max'] >= depth - thickness / 2) &
                        (self.obs['depth_min'] <= depth + thickness / 2)]
        for m, group in slab.groupby('material'):
            if material is None or m == material:
                v = group[quantity].to_numpy(float)
                v = v[np.isfinite(v)]
                if len(v):
                    ax_hist.hist(v, bins=30, alpha=0.6, label=f'{m} ({len(v)})')
        if quantity != 'grain3d' and vmin is not None:   # colour range of the map
            for v in (vmin, vmax):
                ax_hist.axvline(v, color='k', ls='--', lw=0.8)
        ax_hist.set_xlabel(label(quantity))
        ax_hist.set_ylabel('nb of observations')
        if ax_hist.get_legend_handles_labels()[0]:
            ax_hist.legend(fontsize=8)
        fig.tight_layout()
        counts = slab.groupby('material').agg(observations=('material', 'size'), grains=(
            'grain3d' if 'grain3d' in slab else 'material', 'nunique'))
        self.text.value = ' &nbsp; '.join(f'<b>{m}</b>: {r.observations} observations, {r.grains} grains'
                                          for m, r in counts.iterrows()) or 'no observation in this slab'


class GrainBrowser(_Browser):
    """grain by grain (segment_grains()): top view of its cores (grid positions x_um: columns, y_um: rows, coloured
    with the quantity, with its envelope if a volume is given), side view of its observations (segments of the cores:
    depth, horizontal, increasing to the left; vertical: direction perpendicular to the beam in the Y-Z plane, one
    level per row of the grid, its columns slightly shifted; X behind the plot), and the quantity vs depth (one dot
    per observation, mean per depth_bin), with the statistics of the grain. Menus: grain (by decreasing size),
    quantity"""

    def __init__(self, obs, volume: Optional[Dict[str, Any]] = None, quantities=None, material: Optional[str] = None,
                 min_observations: int = 1, figsize=(11, 8.5), beam_sign: Optional[int] = None,
                 tilt: Optional[float] = None, depth_bin: float = 2.):
        import ipywidgets as widgets
        self.obs = obs if material is None else obs[obs['material'] == material]
        self.volume = volume
        self.beam_sign, self.tilt = beam_sign, tilt   # None: of the volume, or of segment_grains() (obs.attrs)
        self.depth_bin = float(depth_bin)   # microns: bins of the mean of the quantity vs depth
        self.quantities = _numeric_columns(self.obs, quantities)
        sizes = self.obs.groupby('grain3d').agg(n=('grain3d', 'size'), name=('grain_name', 'first'),
                                               scans=('position', 'nunique'), spots=('nb_spots', 'sum'))
        sizes = sizes[sizes['n'] >= min_observations].sort_values(['n', 'spots'], ascending=False)
        voxels = (np.bincount(volume['labels'].ravel()) * volume['voxel'] ** 3 if volume is not None else None)
        options = []
        for grain, row in sizes.iterrows():
            extra = f', {voxels[grain]:.0f} µm³' if voxels is not None and grain < len(voxels) else ''
            options.append((f'{row["name"]} ({row["n"]} obs, {row["scans"]} cores{extra})', int(grain)))
        if not options:
            raise ValueError('no grain')
        self.grain = widgets.Dropdown(options=options, description='grain', layout=widgets.Layout(width='40%'))
        self.quantity = widgets.Dropdown(options=self.quantities, value='eps_sample_zz' if 'eps_sample_zz' in
                                         self.quantities else self.quantities[0], description='quantity')
        self._setup([self.grain, self.quantity], figsize, 3)

    def _geometry(self):
        """tilt, beam_sign: given, else of the volume, else of segment_grains() (obs.attrs), else TILT, 1"""
        source = self.volume if self.volume is not None else self.obs.attrs
        tilt = self.tilt if self.tilt is not None else source.get('tilt', TILT)
        sign = self.beam_sign if self.beam_sign is not None else source.get('beam_sign', 1)
        return float(tilt), int(sign)

    def draw(self, fig):
        """draw in fig the top view, side view and depth profile of the chosen grain"""
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
        grain, quantity = self.grain.value, self.quantity.value
        g = self.obs[self.obs['grain3d'] == grain]
        fig.set_layout_engine('constrained')
        width, height = fig.get_size_inches()
        if width / height >= 2.2:   # wide figure: 3 plots side by side
            axes = fig.subplots(1, 3, gridspec_kw={'width_ratios': [1.1, 1.3, 1.3]})
        else:                       # top view and side view, quantity vs depth below over the whole width
            grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.6], height_ratios=[1, 0.9])
            axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
        vmin, vmax = _range(g[quantity], quantity)
        cmap = plt.get_cmap(_cmap(quantity))
        norm = Normalize(vmin, vmax)
        tilt, beam_sign = self._geometry()
        values = g[quantity].to_numpy(float)
        # 1. top view of the cores: grid positions (x_um: columns, y_um: rows) of the scans where the grain is seen
        if self.volume is not None:   # outline of the voxels of the grain, brought back to the grid frame at the
            labels = self.volume['labels']   # mean depth of the grain (the cores are shifted along Y with the depth)
            x, y, _ = volume_axes(self.volume)
            mask = (labels == grain).any(axis=0)
            if mask.any():
                shift = beam_sign * float(g['depth'].mean()) / np.tan(np.radians(tilt))
                axes[0].contourf(x, y - shift, mask.astype(float), levels=[0.5, 1.5], colors=['0.85'])
                axes[0].contour(x, y - shift, mask.astype(float), levels=[0.5], colors=['0.4'], linewidths=1)
        cores = g.groupby(['x_um', 'y_um'])[quantity].mean()   # one dot per core (mean if several observations)
        sc = axes[0].scatter(cores.index.get_level_values(0), cores.index.get_level_values(1), c=cores.values,
                             cmap=cmap, norm=norm, s=40, marker='s', edgecolors='k', linewidths=0.3)
        step = _grid_step(self.obs)
        axes[0].set_xlim(g['x_um'].min() - 2 * step, g['x_um'].max() + 2 * step)
        axes[0].set_ylim(g['y_um'].min() - 2 * step, g['y_um'].max() + 2 * step)
        axes[0].set_aspect('equal')
        axes[0].set_xlabel('x (µm): columns of the grid', fontsize=8)
        axes[0].set_ylabel('y (µm): rows of the grid', fontsize=8)
        axes[0].set_title(f'top view: {len(cores)} cores', fontsize=9)
        # 2. side view in the Y-Z plane, X pointing behind the plot, true scale: horizontal = along the beam
        # (increasing to the left, deeper), vertical = perpendicular to the beam (y rotated by 90 - tilt). A segment
        # of a core is horizontal; the sample surface (depth 0) is a line inclined by the tilt. The cores of one row
        # (same y, columns behind each other) are spread slightly in height
        t = np.radians(tilt)
        y_core = g['y_um'].to_numpy(float)
        a_core = beam_sign * y_core * np.cos(t)            # along the beam: entry point of the core (surface)
        w_row = across_beam(y_core, 0., tilt, beam_sign)    # perpendicular to the beam
        row_spacing = step * np.sin(t)
        cols = g['col'].to_numpy(float)
        span = max(np.ptp(cols), 1.)
        ws = w_row + (cols - (cols.min() + cols.max()) / 2) / span * 0.6 * row_spacing
        a0, a1 = a_core + g['ybeam_min'].to_numpy(float), a_core + g['ybeam_max'].to_numpy(float)
        for k in range(len(g)):
            axes[1].plot([a0[k], a1[k]], [ws[k], ws[k]], '-', lw=3, solid_capstyle='butt',
                         color=cmap(norm(values[k])))
        # sample surface (depth 0, points of the cores at ybeam = 0): the line w = a tan(tilt), whatever beam_sign
        lo, hi = min(a0.min(), a_core.min()) - 3, max(a1.max(), a_core.max()) + 3
        a_line = np.array([lo, hi])
        w_line = a_line * np.tan(t)
        axes[1].plot(a_line, w_line, '-', color='0.3', lw=1.5, label='sample surface (depth 0)')
        # distances to the surface of the observation of median depth: along the beam (ybeam) and along the normal
        # (depth)
        k = int(np.argsort(g['depth'].to_numpy(float))[len(g) // 2])
        ybeam_k, depth_k = float(g['ybeam'].iloc[k]), float(g['depth'].iloc[k])
        p = np.array([a_core[k] + ybeam_k, ws[k]])
        entry = np.array([a_core[k], ws[k]])                # along the beam back to the surface
        normal = np.array([-np.sin(t), np.cos(t)])          # outward normal of the surface in this view
        foot = p + depth_k * normal                          # along the normal to the surface
        arrow = dict(arrowstyle='->', lw=1.2)
        axes[1].annotate('', entry, p, arrowprops=dict(arrow, color='tab:blue'))
        axes[1].annotate('', foot, p, arrowprops=dict(arrow, color='tab:green'))
        axes[1].plot(*p, 'ko', ms=3)
        axes[1].text(*((p + entry) / 2), f'{ybeam_k:.1f} µm along the beam', color='tab:blue', fontsize=7,
                     ha='center', va='bottom')
        axes[1].text(*((p + foot) / 2), f'  depth {depth_k:.1f} µm', color='tab:green', fontsize=7, ha='left',
                     va='center')
        axes[1].legend(fontsize=7, loc='best')
        rows = g.groupby('row')['y_um'].first()
        twin = axes[1].secondary_yaxis('right')
        twin.set_yticks(across_beam(rows.to_numpy(float), 0., tilt, beam_sign))
        twin.set_yticklabels([f'row {r}' for r in rows.index], fontsize=6)
        # limits fitted to the observations and the arrows (the surface line is clipped), same scale on both axes:
        # the box of the plot takes the shape of the data
        xs_ = np.concatenate([a0, a1, [entry[0], foot[0]]])
        ys_ = np.concatenate([ws, [foot[1]]])
        pad = 0.08 * max(np.ptp(xs_), np.ptp(ys_), 4.)
        axes[1].set_xlim(xs_.max() + pad, xs_.min() - pad)   # deeper to the left
        axes[1].set_ylim(ys_.min() - pad, ys_.max() + pad)
        axes[1].set_aspect('equal', adjustable='box')
        axes[1].set_xlabel('along the beam, laboratory horizontal (µm)  ← deeper', fontsize=8)
        axes[1].set_ylabel('laboratory vertical (µm)', fontsize=8)
        axes[1].set_title(f'side view, X behind the plot (true scale, {row_spacing:.2f} µm per row): '
                          f'{len(g)} observations', fontsize=9)
        fig.colorbar(sc, ax=axes[0], label=label(quantity), shrink=0.9, location='bottom', pad=0.02)
        # 3. quantity vs depth: each observation as in the side view (bar: its depth range), its mean depth and
        # mean quantity (dot), mean per depth bin
        for k in range(len(g)):
            axes[2].plot([g['depth_min'].iloc[k], g['depth_max'].iloc[k]], [values[k], values[k]], '-', lw=2.5,
                         solid_capstyle='butt', alpha=0.6, color=cmap(norm(values[k])),
                         label='depth range of an observation' if k == 0 else None)
        axes[2].scatter(g['depth'], values, c=values, cmap=cmap, norm=norm, s=18, edgecolors='k', linewidths=0.4,
                        zorder=3, label='mean depth and mean quantity over depth')
        finite = np.isfinite(values)
        if finite.any():
            bins = np.arange(np.floor(g['depth'].min() / self.depth_bin) * self.depth_bin,
                             g['depth'].max() + self.depth_bin, self.depth_bin)
            which = np.digitize(g['depth'].to_numpy(float), bins) - 1
            centres, means, stds, counts = [], [], [], []
            for b in np.unique(which[finite]):
                v = values[finite & (which == b)]
                centres.append((bins[b] + bins[b + 1]) / 2)
                means.append(v.mean())
                stds.append(v.std(ddof=1) if len(v) > 1 else np.nan)   # spread: undefined for one observation
                counts.append(len(v))
            centres, means, stds, counts = map(np.asarray, (centres, means, stds, counts))
            # grey band: spread (std) of the observations of the bin around their mean, bins of >= 2 observations
            axes[2].fill_between(centres, means - stds, means + stds, color='k', alpha=0.12, lw=0,
                                 label='std of the observations of the bin')
            axes[2].plot(centres, means, 'k-', lw=1.2)
            several = counts > 1
            axes[2].plot(centres[several], means[several], 'ko', ms=3.5, label=f'mean per {self.depth_bin:g} µm')
            if (~several).any():
                axes[2].plot(centres[~several], means[~several], 'o', ms=5, mfc='white', mec='k',
                             label='bin of one observation (no spread)')
            for c, m, n_ in zip(centres, means, counts):
                axes[2].annotate(f'{n_}', (c, m), xytext=(0, 4), textcoords='offset points', fontsize=6,
                                 ha='center', va='bottom')
            axes[2].axhline(np.nanmean(values), color='k', ls='--', lw=0.8, label='mean of the grain')
        axes[2].set_xlim(g['depth_max'].max() + 1, g['depth_min'].min() - 1)   # deeper to the left
        axes[2].set_xlabel('depth (µm)  ←')
        axes[2].set_ylabel(label(quantity))
        axes[2].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.), borderaxespad=0.)
        axes[2].set_title(f'{quantity} vs depth', fontsize=9)
        stats = grain_statistics(g, self.volume, quantities=[quantity]).iloc[0]
        values = g[quantity].to_numpy(float)
        self.text.value = (f"<b>{stats['grain_name']}</b>: {int(stats['nb_obs'])} observations in "
                           f"{int(stats['nb_cores'])} cores, depth {stats['depth_min']:.1f} - {stats['depth_max']:.1f}"
                           f" µm" + (f", volume {stats['volume_um3']:.0f} µm³ (eq. diameter "
                                     f"{stats['eq_diameter_um']:.1f} µm)" if 'volume_um3' in stats else '')
                           + f", orientation spread (mean misorientation) {stats['gos']:.2f} deg; "
                           f"{quantity}: mean {np.nanmean(values):.4g}, std {np.nanstd(values):.2g}, "
                           f"min {np.nanmin(values):.4g}, max {np.nanmax(values):.4g}")


class SectionBrowser(_Browser):
    """sections of the voxel map (voxelize()): plane (depth, or vertical along X or Y), position, quantity (grain,
    strains, lattice parameters, misorientation ...), material; grain boundaries in black; right: distribution of
    the quantity in the section (voxels) per material"""

    def __init__(self, volume: Dict[str, Any], obs, quantities=None, figsize=(15, 5)):
        import ipywidgets as widgets
        self.volume, self.obs = volume, obs
        self.axes_values = dict(zip('xyz', volume_axes(volume)))
        self.quantities = ['grain3d'] + _numeric_columns(obs, quantities)
        self.plane = widgets.Dropdown(options=[('depth (top view)', 'z'), ('vertical X-Z', 'y'),
                                               ('vertical Y-Z', 'x')], value='z', description='section')
        z = self.axes_values['z']
        self.position = widgets.FloatSlider(value=float(z[len(z) // 2]), min=float(z[0]), max=float(z[-1]),
                                            step=volume['voxel'], description='position', continuous_update=False,
                                            layout=widgets.Layout(width='40%'))
        self.quantity = widgets.Dropdown(options=self.quantities, value='grain3d', description='quantity')
        self.material = widgets.Dropdown(options=['all'] + sorted(obs['material'].unique()), description='material')
        self.boundaries = widgets.Checkbox(value=True, description='boundaries', indent=False)
        self._busy = False
        self.plane.observe(self._set_range, names='value')
        controls = [self.plane, self.position, self.quantity, self.material, self.boundaries]
        self._setup(controls, figsize, 2, watched=controls[1:])

    def _set_range(self, change):
        values = self.axes_values[self.plane.value]
        self._busy = True           # one redraw for the new plane, not one per change of the slider
        self.position.min, self.position.max = -1e9, 1e9
        self.position.value = float(values[len(values) // 2])
        self.position.min, self.position.max = float(values[0]), float(values[-1])
        self._busy = False
        self.update()

    def update(self):
        """redraw the section after a change of the widgets"""
        if not self._busy:
            super().update()

    def draw(self, fig):
        """draw in fig the chosen section of the voxel map (grain boundaries in black) and the distribution of the quantity"""
        quantity = self.quantity.value
        material = None if self.material.value == 'all' else self.material.value
        ax, ax_hist = fig.subplots(1, 2, gridspec_kw={'width_ratios': [2.6, 1]})
        field = volume_field(self.volume, self.obs, quantity)
        vrange = _range(field[np.isfinite(field)][::7], quantity) if quantity != 'grain3d' else None
        plot_section(self.volume, self.obs, quantity, self.plane.value, self.position.value, material, ax,
                     self.boundaries.value, vrange)
        values, labels, _, _ = section(self.volume, self.obs, quantity, self.plane.value, self.position.value,
                                       material)
        material_of = self.obs.groupby('grain3d')['material'].first()
        for m in sorted(self.obs['material'].unique()):
            if material is not None and m != material:
                continue
            sel = np.isin(labels, [g for g, mm in material_of.items() if mm == m]) & np.isfinite(values)
            if sel.any() and quantity != 'grain3d':
                ax_hist.hist(values[sel], bins=30, alpha=0.6, label=f'{m} ({sel.sum()} voxels)')
        if quantity == 'grain3d':
            counts = np.bincount(labels[labels > 0])
            grains = np.flatnonzero(counts)
            ax_hist.barh(range(len(grains)), counts[grains] * self.volume['voxel'] ** 2)
            names = self.obs.groupby('grain3d')['grain_name'].first()
            ax_hist.set_yticks(range(len(grains)), [names.get(g, str(g)) for g in grains], fontsize=6)
            ax_hist.set_xlabel('area in the section (µm²)')
        else:
            ax_hist.set_xlabel(label(quantity))
            ax_hist.set_ylabel('nb of voxels')
            if ax_hist.get_legend_handles_labels()[0]:
                ax_hist.legend(fontsize=8)
        fig.tight_layout()
        nb = len(np.unique(labels[labels > 0]))
        self.text.value = f'{nb} grains in the section, {(labels > 0).mean():.0%} of it measured'


def voxel_surface(mask: np.ndarray, coords: Sequence[np.ndarray], voxel: float):
    """faces of the voxels of mask (Z, Y, X) exposed to a voxel outside mask (or outside the array): vertices
    (4 n, 3) x, y, z, triangles (2 n, 3) and the flat index (in mask) of the voxel of each face (n,).
    coords: z, y, x of the voxel centres"""
    z, y, x = coords
    h = voxel / 2.
    padded = np.pad(mask, 1)
    verts, owners = [], []
    for axis in range(3):
        for step in (-1, 1):
            neighbour = np.roll(padded, -step, axis=axis)[1:-1, 1:-1, 1:-1]
            k, j, i = np.nonzero(mask & ~neighbour)
            if not len(k):
                continue
            centre = np.column_stack([x[i], y[j], z[k]])            # x, y, z
            normal = 2 - axis                                        # index in (x, y, z) of the axis of the face
            u, w = [a for a in range(3) if a != normal]
            corners = np.zeros((4, 3))
            corners[:, normal] = step * h
            corners[:, u] = [-h, h, h, -h]
            corners[:, w] = [-h, -h, h, h]
            verts.append((centre[:, None, :] + corners[None]).reshape(-1, 3))
            owners.append(np.ravel_multi_index((k, j, i), mask.shape))
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0, int)
    verts = np.concatenate(verts)
    owners = np.concatenate(owners)
    base = 4 * np.arange(len(owners))
    triangles = np.concatenate([np.column_stack([base, base + 1, base + 2]),
                                np.column_stack([base, base + 2, base + 3])])
    return verts, triangles, owners


class VolumeBrowser3D:
    """3D view of the voxel map (voxelize()) with plotly (WebGL: rotation, zoom, hover with the grain and the value),
    cut by planes: the block of voxels kept between the X, Y and depth limits of the sliders, drawn by its outer faces
    (the faces of the measured voxels next to a not measured voxel or to a cut), coloured with a quantity (grain,
    strains, lattice parameters, misorientation ...). Moving a limit cuts the block and shows the inside; the view is
    kept. Menus: quantity, material; stride: 1 voxel of stride along each axis (2, 3: lighter for large volumes).

    Cuts (single sliders, combined with the limits): 'depth cut' removes the voxels deeper than it, 'X cut' those of
    X larger than it, 'Y cut' those of Y smaller than it (depth_cut, x_cut, y_cut: initial values, default: no cut).
    The play button next to each cut animates it (moves it voxel after voxel into the volume; play again: from the
    start; loop button: repeat; 'frame (ms)':
    time between two frames, raise it if the drawing does not follow: with widget=False each frame is a new HTML).
    'fixed view' (fixed_view, default True): the axes keep the extent of the whole volume, so the zoom and the
    perspective do not change when a cut or a limit moves (the camera turned with the mouse is kept with
    widget=True); unchecked: the axes fit the block drawn

    widget: True: plotly FigureWidget (needs anywidget and its JupyterLab extension loaded by the browser page: after
    installing it, restart JupyterLab or reload the page); False: the figure drawn as HTML (plotly.js from plotlyjs:
    'cdn' or True: included) in an output, redrawn at each change (the view of the mouse is not kept)"""

    def __init__(self, volume: Dict[str, Any], obs, quantities=None, stride: int = 1, height: int = 700,
                 widget: bool = True, plotlyjs='cdn', depth_cut: Optional[float] = None,
                 x_cut: Optional[float] = None, y_cut: Optional[float] = None, frame_ms: int = 800,
                 fixed_view: bool = True):
        import ipywidgets as widgets
        from IPython.display import display
        import plotly.graph_objects as go
        self.volume, self.obs = volume, obs
        self.coords = volume_axes(volume)   # x, y, z
        self.quantities = ['grain3d'] + _numeric_columns(obs, quantities)
        self._fields = {}
        self.names = obs.groupby('grain3d')['grain_name'].first() if 'grain_name' in obs else None
        self.material_of = obs.groupby('grain3d')['material'].first()
        v = volume['voxel']

        def limits(values, name):
            return widgets.FloatRangeSlider(value=(float(values[0]), float(values[-1])), min=float(values[0]),
                                            max=float(values[-1]), step=v, description=name,
                                            continuous_update=False, readout_format='.0f',
                                            layout=widgets.Layout(width='32%'))
        x, y, z = self.coords
        self.xlim, self.ylim, self.zlim = limits(x, AXIS_LABELS['x']), limits(y, AXIS_LABELS['y']), limits(z, AXIS_LABELS['z'])
        self.quantity = widgets.Dropdown(options=self.quantities, value='grain3d', description='quantity')
        self.material = widgets.Dropdown(options=['all'] + sorted(obs['material'].unique()), description='material')
        self.stride = widgets.Dropdown(options=[1, 2, 3, 4], value=int(stride), description='stride',
                                       layout=widgets.Layout(width='150px'))

        def cut(values, name, initial, keep_above):
            start = float(values[0] if keep_above else values[-1])     # no cut
            value = start if initial is None else float(values[np.argmin(np.abs(values - initial))])
            slider = widgets.FloatSlider(value=value, min=float(values[0]), max=float(values[-1]), step=v,
                                         description=name, continuous_update=False, readout_format='.0f',
                                         style={'description_width': 'initial'}, layout=widgets.Layout(width='24%'))
            # frames: from the side of no cut to the other side (the cut moves into the volume)
            frames = values[::-1] if not keep_above else values
            play = widgets.Play(value=int(np.argmin(np.abs(frames - value))), min=0, max=len(frames) - 1, step=1,
                                interval=int(frame_ms), repeat=False, description=f'animate {name}',
                                layout=widgets.Layout(width='110px'))
            state = {'busy': False}

            def from_play(change):
                if not state['busy']:
                    state['busy'] = True
                    slider.value = float(frames[change['new']])
                    state['busy'] = False

            def to_play(change):
                if not state['busy']:
                    state['busy'] = True
                    play.value = int(np.argmin(np.abs(frames - change['new'])))
                    state['busy'] = False
            play.observe(from_play, names='value')
            slider.observe(to_play, names='value')
            return slider, play
        self.zcut, self.zplay = cut(z, 'depth cut (µm) ≤', depth_cut, False)
        self.xcut, self.xplay = cut(x, 'X cut (µm) ≤', x_cut, False)
        self.ycut, self.yplay = cut(y, 'Y cut (µm) ≥', y_cut, True)
        self.frame_ms = widgets.BoundedIntText(value=int(frame_ms), min=50, max=10000, step=100,
                                               description='frame (ms)', layout=widgets.Layout(width='170px'))
        for play in (self.zplay, self.xplay, self.yplay):
            widgets.jslink((self.frame_ms, 'value'), (play, 'interval'))
        self.fixed_view = widgets.Checkbox(value=bool(fixed_view), description='fixed view', indent=False,
                                           layout=widgets.Layout(width='110px'))
        self.text = widgets.HTML()
        layout = go.Layout(height=height, margin=dict(l=0, r=0, t=30, b=0), uirevision='keep',
                           scene=dict(xaxis_title=AXIS_LABELS['x'], yaxis_title=AXIS_LABELS['y'], zaxis_title=AXIS_LABELS['z'],
                                      zaxis=dict(autorange='reversed'), aspectmode='data'))
        self.plotlyjs = plotlyjs
        self.out = None
        if widget:
            try:
                self.fig = go.FigureWidget(layout=layout)
            except Exception:   # no anywidget
                widget = False
        if not widget:   # figure drawn as HTML in an Output, redrawn at each change
            self.fig = go.Figure(layout=layout)
            self.out = widgets.Output()
        self.fig.add_trace(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], flatshading=True, hoverinfo='text',
                                     lighting=dict(ambient=0.75, diffuse=0.5, specular=0.05),
                                     name='voxels'))
        self.fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode='markers', showlegend=False,
                                        hoverinfo='skip', marker=dict(size=0.1, opacity=0)))   # colour bar
        controls = [self.quantity, self.material, self.stride, self.xlim, self.ylim, self.zlim, self.zcut, self.xcut,
                    self.ycut, self.fixed_view]
        for w in controls:
            w.observe(lambda change: self.update(), names='value')
        cuts = widgets.HBox([self.zcut, self.zplay, self.xcut, self.xplay, self.ycut, self.yplay, self.frame_ms,
                             self.fixed_view])
        display(widgets.VBox([widgets.HBox(controls[:3]), widgets.HBox(controls[3:6]), cuts, self.text,
                              self.fig if self.out is None else self.out]))
        self.update()

    def _field(self, quantity):
        if quantity not in self._fields:
            self._fields[quantity] = volume_field(self.volume, self.obs, quantity)
        return self._fields[quantity]

    def update(self):
        """redraw the 3D block of voxels between the slider limits, coloured with the chosen quantity"""
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize, to_hex
        quantity = self.quantity.value
        material = None if self.material.value == 'all' else self.material.value
        st = int(self.stride.value)
        x, y, z = self.coords
        zlim, ylim, xlim = self._limits()
        sel = [np.flatnonzero((values >= lo - 1e-6) & (values <= hi + 1e-6))[::st]
               for values, (lo, hi) in zip((z, y, x), (zlim, ylim, xlim))]
        if not all(len(s_) for s_ in sel):      # empty block: nothing drawn
            sel = [s_[:0] for s_ in sel]
        box = np.ix_(*sel)
        lab = self.volume['labels'][box]
        field = self._field(quantity)[box]
        mask = (self.volume['obs_index'][box] >= 0) & (lab > 0)
        if material is not None:
            mask &= np.isin(lab, [g for g, m in self.material_of.items() if m == material])
        verts, triangles, owners = voxel_surface(mask, (z[sel[0]], y[sel[1]], x[sel[2]]),
                                                 self.volume['voxel'] * st)
        nb = int(self.volume.get('nb_grains') or self.obs['grain3d'].max())
        values = field.ravel()[owners]
        grains = lab.ravel()[owners]
        if quantity == 'grain3d':
            vmin, vmax = 0.5, nb + 0.5
        else:
            vmin, vmax = _range(values, quantity)
            vmin, vmax = (0., 1.) if vmin is None else (vmin, vmax)
        cmap = plt.get_cmap(_cmap(quantity, nb))
        norm = Normalize(vmin, vmax)
        colors = np.array([to_hex(c) for c in cmap(norm(np.nan_to_num(values, nan=vmin)))])
        names = (self.names.reindex(grains).fillna('').to_numpy() if self.names is not None
                 else grains.astype(str))
        hover = np.array([f'{n}<br>{quantity} {val:.4g}' if quantity != 'grain3d' else str(n)
                          for n, val in zip(names, values)])
        ticks = np.linspace(vmin, vmax, 256)
        colorscale = [[t, to_hex(c)] for t, c in zip(np.linspace(0, 1, 256), cmap(norm(ticks)))]
        mesh, bar = self.fig.data
        with self.fig.batch_update():
            mesh.x, mesh.y, mesh.z = verts[:, 0], verts[:, 1], verts[:, 2]
            mesh.i, mesh.j, mesh.k = triangles[:, 0], triangles[:, 1], triangles[:, 2]
            mesh.facecolor = np.concatenate([colors, colors])
            mesh.hovertext = np.repeat(hover, 4)
            bar.marker = dict(size=0.1, opacity=0, color=[vmin], cmin=vmin, cmax=vmax, colorscale=colorscale,
                              showscale=quantity != 'grain3d', colorbar=dict(title=label(quantity), len=0.6))
            self.fig.layout.title = dict(text=f'{quantity} ({material or "all"})', font=dict(size=12))
            self._set_view()
        if self.out is not None:
            self.out.clear_output(wait=True)
            from IPython.display import HTML, display
            with self.out:
                display(HTML(self.fig.to_html(include_plotlyjs=self.plotlyjs, full_html=False)))
        nb_grains = len(np.unique(lab[mask]))
        self.text.value = (f'{nb_grains} grains in the block X {xlim[0]:.0f} - {xlim[1]:.0f}, '
                           f'Y {ylim[0]:.0f} - {ylim[1]:.0f}, depth {zlim[0]:.0f} - '
                           f'{zlim[1]:.0f} µm: {int(mask.sum())} voxels of {self.volume["voxel"] * st:g} '
                           f'µm, {len(owners)} faces drawn')

    def _set_view(self):
        """fixed view: the axes span the whole volume whatever the cuts and limits (zoom and perspective kept during
        the animations: the box does not shrink with the cut); else the axes fit the block drawn"""
        v = self.volume['voxel']
        scene = self.fig.layout.scene
        if self.fixed_view.value:
            x, y, z = self.coords
            ranges = [(float(a[0]) - v, float(a[-1]) + v) for a in (x, y, z)]
            spans = np.array([hi - lo for lo, hi in ranges])
            ratio = spans / spans.max()
            scene.xaxis.range, scene.yaxis.range = ranges[0], ranges[1]
            scene.zaxis.range = ranges[2][::-1]                     # depth downwards
            scene.xaxis.autorange = scene.yaxis.autorange = False
            scene.zaxis.autorange = False
            scene.aspectmode = 'manual'
            scene.aspectratio = dict(x=ratio[0], y=ratio[1], z=ratio[2])
        else:
            scene.xaxis.range = scene.yaxis.range = scene.zaxis.range = None
            scene.xaxis.autorange = scene.yaxis.autorange = True
            scene.zaxis.autorange = 'reversed'
            scene.aspectmode = 'data'
            scene.aspectratio = None

    def _limits(self):
        """depth, Y, X limits of the block: the range sliders and the cuts (depth <= depth cut, X <= X cut,
        Y >= Y cut)"""
        z0, z1 = self.zlim.value
        y0, y1 = self.ylim.value
        x0, x1 = self.xlim.value
        return (z0, min(z1, self.zcut.value)), (max(y0, self.ycut.value), y1), (x0, min(x1, self.xcut.value))


# --------------------------------------------------------------------------------------
#  STATISTICS
# --------------------------------------------------------------------------------------
def _weighted(values: np.ndarray, weights: np.ndarray) -> Tuple[float, float]:
    good = np.isfinite(values) & (weights > 0)
    if not good.any():
        return np.nan, np.nan
    mean = np.average(values[good], weights=weights[good])
    return float(mean), float(np.sqrt(np.average((values[good] - mean) ** 2, weights=weights[good])))


def grain_statistics(obs, volume: Optional[Dict[str, Any]] = None, quantities=None):
    """one line per 3D grain: material, nb of observations and of cores, nb of spots, depth range and mean depth,
    centre X, Y, extents, orientation spread (gos: mean misorientation to the mean orientation, max_misorientation),
    on_border (a core at the edge of the grid: size underestimated), and the mean and std of each quantity
    (mean_<q>, std_<q>), weighted by the thickness of the observations, or by their nb of voxels with a volume
    (then also volume_um3 and eq_diameter_um, diameter of the sphere of the same volume)"""
    import pandas as pd
    quantities = [q for q in _numeric_columns(obs, quantities) if q not in ('misorientation',)]
    # voxels of each observation: obs is the table given to voxelize() (or a selection of its lines)
    voxels_of_obs = voxels_of_grain = None
    if volume is not None:
        index = volume['obs_index']
        voxels_of_obs = np.bincount(index[index >= 0], minlength=int(obs.index.max()) + 1)
        voxels_of_grain = np.bincount(volume['labels'].ravel())
    rmax, cmax = obs['row'].max(), obs['col'].max()
    rows = []
    for grain, g in obs.groupby('grain3d'):
        w = np.maximum(g['thickness'].to_numpy(float), 0.1)
        if voxels_of_obs is not None and voxels_of_obs[g.index].sum() > 0:
            w = voxels_of_obs[g.index].astype(float)
        row = {'grain3d': grain, 'grain_name': g['grain_name'].iloc[0] if 'grain_name' in g else str(grain),
               'material': g['material'].iloc[0], 'nb_obs': len(g), 'nb_cores': g['position'].nunique(),
               'nb_spots': int(g['nb_spots'].sum()), 'depth_min': g['depth_min'].min(),
               'depth_max': g['depth_max'].max(), 'depth': _weighted(g['depth'].to_numpy(float), w)[0],
               'X': _weighted(g['X'].to_numpy(float), w)[0] if 'X' in g else np.nan,
               'Y': _weighted(g['Y'].to_numpy(float), w)[0] if 'Y' in g else np.nan,
               'x_extent': np.ptp(g['X']) if 'X' in g else np.nan, 'y_extent': np.ptp(g['Y']) if 'Y' in g else np.nan,
               'gos': float(g['misorientation'].mean()) if 'misorientation' in g else np.nan,
               'max_misorientation': float(g['misorientation'].max()) if 'misorientation' in g else np.nan,
               'on_border': bool(((g['row'] == 0) | (g['row'] == rmax) | (g['col'] == 0) | (g['col'] == cmax)).any())}
        if volume is not None:
            vol = float((voxels_of_grain[grain] if grain < len(voxels_of_grain) else 0) * volume['voxel'] ** 3)
            row.update(volume_um3=vol, eq_diameter_um=(6 * vol / np.pi) ** (1 / 3))
        for q in quantities:
            row[f'mean_{q}'], row[f'std_{q}'] = _weighted(g[q].to_numpy(float), w)
        rows.append(row)
    return pd.DataFrame(rows)


def voxel_table(volume: Dict[str, Any], obs, grain: Optional[Union[int, Sequence[int]]] = None, quantities=None,
                depth_range: Optional[Tuple[float, float]] = None):
    """one line per measured voxel (of a grain or a list of grains; all with None, within depth_range): X, Y, Z,
    grain3d, grain_name, material and the quantities (values of the observation of the voxel). The basis of the
    distributions over the voxels of a grain, or of a layer weighted by volume"""
    import pandas as pd
    labels, index = volume['labels'], volume['obs_index']
    x, y, z = volume_axes(volume)
    select = labels > 0
    if grain is not None:
        select &= np.isin(labels, np.atleast_1d(grain))
    if depth_range is not None:
        select &= ((z >= depth_range[0]) & (z <= depth_range[1]))[:, None, None]
    kz, ky, kx = np.nonzero(select)
    k = index[kz, ky, kx]
    table = pd.DataFrame({'X': x[kx], 'Y': y[ky], 'Z': z[kz], 'grain3d': labels[kz, ky, kx], 'obs': k})
    columns = ['material'] + (['grain_name'] if 'grain_name' in obs else []) + _numeric_columns(obs, quantities)
    values = obs[columns].reset_index(drop=True).iloc[k].reset_index(drop=True)
    return pd.concat([table, values], axis=1)


def layer_statistics(volume: Dict[str, Any], obs, depth_min: float, depth_max: float, quantities=None):
    """grains of the layer depth_min <= Z <= depth_max of the voxel map: one line per grain with its area (mean
    over the planes of the layer, µm²), its fraction of the measured area, and the mean and std of the quantities
    over its voxels in the layer"""
    import pandas as pd
    voxels = voxel_table(volume, obs, depth_range=(depth_min, depth_max), quantities=quantities)
    if not len(voxels):
        return pd.DataFrame()
    nb_planes = voxels['Z'].nunique()
    area = volume['voxel'] ** 2 / nb_planes
    quantities = [q for q in _numeric_columns(obs, quantities) if q in voxels]
    agg = {'material': ('material', 'first'), 'nb_voxels': ('X', 'size')}
    if 'grain_name' in voxels:
        agg['grain_name'] = ('grain_name', 'first')
    for q in quantities:
        agg[f'mean_{q}'] = (q, 'mean')
        agg[f'std_{q}'] = (q, 'std')
    table = voxels.groupby('grain3d').agg(**agg).reset_index()
    table['area_um2'] = table['nb_voxels'] * area
    table['area_fraction'] = table['nb_voxels'] / table['nb_voxels'].sum()
    table['depth_min'], table['depth_max'] = depth_min, depth_max
    return table.sort_values('area_um2', ascending=False).reset_index(drop=True)


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, q: Sequence[float]) -> np.ndarray:
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights) - weights / 2
    return np.interp(np.asarray(q) * weights.sum(), cumulative, values)


def describe(table, quantities: Sequence[str], by: Optional[str] = 'material', weights: Optional[str] = None):
    """distribution of quantities of a table (observations, grain_statistics(), layer_statistics(), voxel_table()),
    per group of the column by (e.g. material; None: all): n, mean, std, quantiles 5, 25, 50, 75, 95 %, weighted by
    the column weights if given (e.g. 'volume_um3' for grains, 'area_um2' in a layer)"""
    import pandas as pd
    rows = []
    groups = table.groupby(by) if by else [('all', table)]
    for key, group in groups:
        for q in quantities:
            if q not in group:
                continue
            values = group[q].to_numpy(float)
            w = group[weights].to_numpy(float) if weights else np.ones(len(values))
            good = np.isfinite(values) & np.isfinite(w) & (w > 0)
            if not good.any():
                continue
            v, w = values[good], w[good]
            mean = np.average(v, weights=w)
            quantiles = _weighted_quantiles(v, w, [0.05, 0.25, 0.5, 0.75, 0.95])
            rows.append({by or 'group': key, 'quantity': q, 'n': int(good.sum()), 'mean': mean,
                         'std': float(np.sqrt(np.average((v - mean) ** 2, weights=w))),
                         **dict(zip(('q05', 'q25', 'median', 'q75', 'q95'), quantiles))})
    return pd.DataFrame(rows)


def plot_distributions(table, quantities: Sequence[str], by: Optional[str] = 'material',
                       weights: Optional[str] = None, bins: int = 40, ncols: int = 4, title: str = ''):
    """histograms of quantities of a table (one colour per group of the column by), weighted by the column weights
    (e.g. volume_um3: volume fractions)"""
    import matplotlib.pyplot as plt
    quantities = [q for q in quantities if q in table]
    if not quantities:
        return None
    nrows = int(np.ceil(len(quantities) / ncols))
    fig, axes = plt.subplots(nrows, min(ncols, len(quantities)), figsize=(4 * min(ncols, len(quantities)),
                                                                           3 * nrows), squeeze=False)
    for ax in axes.ravel()[len(quantities):]:
        ax.set_visible(False)
    groups = list(table.groupby(by)) if by else [('all', table)]
    for ax, q in zip(axes.ravel(), quantities):
        values_all = table[q].to_numpy(float)
        finite = values_all[np.isfinite(values_all)]
        if not len(finite):
            continue
        edges = np.histogram_bin_edges(np.clip(finite, *np.percentile(finite, [1, 99])), bins)
        for key, group in groups:
            v = group[q].to_numpy(float)
            w = group[weights].to_numpy(float) if weights else None
            good = np.isfinite(v) if w is None else np.isfinite(v) & np.isfinite(w)
            if good.any():
                ax.hist(v[good], bins=edges, weights=None if w is None else w[good], alpha=0.55, label=str(key))
        ax.set_xlabel(label(q.replace('mean_', '').replace('std_', '')) if q.startswith(('mean_', 'std_'))
                      else label(q), fontsize=8)
        if q.startswith('std_'):
            ax.set_title('std within the grains', fontsize=8)
        ax.set_ylabel(weights or 'count', fontsize=8)
    axes.ravel()[0].legend(fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
