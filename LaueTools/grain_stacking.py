r"""grain_stacking: grains of a 2D Laue map completed over the whole map, and their 3D stacking along the depth

A 2D map of Laue patterns (beam inclined on the sample surface, 40 deg at BM32) sees at each map point all the
grains crossed by the beam along its path in the sample: a map of grains is the projection, along the beam, of a
3D microstructure. This module:

1. **completes each grain over the whole map** (``complete_grains()``): the orientation of each grain (cluster of
   UB matrices of a segmentation, ``orientationclustering.analyze_ub_matrices()``) is tested and refined on every
   image of the map (check orientation and refine only, no indexing from scratch: ``indexing_batch.refine_grains()``
   with ``region='map'``). The grain is then found at the points where it was missed by the indexation (not among
   the nbGrainstoFind first grains, weak because buried under other grains ...).
2. **reads the completed grains** (``load_map_grains()`` -> ``MapGrains``): accepted matrices (nb of spots, pixel
   deviation, misorientation to the grain reference, duplicates between grains removed), a ``ClusterResult`` and
   ``UBMatrixAnalyzer`` usable by all the plots of ``orientationclustering`` (maps of clusters, envelopes, GROD,
   KAM, properties), statistics of each grain (``grain_statistics()``) and the indexed spots of all grains.
3. **depth metrics** of each grain at each point (``depth_metrics()``): fraction of the expected spots found
   (completeness, also at low and high energy: low energy spots are absorbed first), intensity of the spots
   corrected for the structure factor, Lorentz and polarisation factors, and **spectral (absorption) depth**:
   the attenuation of the spots of a grain at depth z is exp(-mu(E) z (1/sin(tilt) + 1/cos(exit angle))), different
   for each spot (energy, exit direction): fitted on all spots of all grains with an unknown common spectrum
   (``fit_spectral_depth()``).
4. **3D stacking** (``fit_stacking()`` -> ``Stacking3D``): convex grains = cells of a capped Laguerre (power)
   tessellation (intersection of a power cell and a ball, always convex) whose projections along the inclined beam
   are fitted to the 2D footprints of the grains, the mean depths being pulled toward the spectral depths.
   A grain at depth z is seen at map points shifted upstream by z / tan(tilt): stacked grains are sorted along the
   depth by their footprints and their spectral depths. Results: depth interval of each grain at each map point
   (ordered stack along the beam), sections, 3D view.

Geometry (``StackingGeometry``): map axes (rows: slow motor, cols: fast motor), steps (micron), ``beam_axis``: map
axis along the projection of the beam on the sample surface ('slow' or 'fast'), ``beam_sign``: +1 if the beam goes
toward increasing indices of this axis. ``estimate_beam_sign()`` checks it on the data (deeper grains are seen
upstream). Depth voxel size dz = step along the beam axis x tan(tilt): a voxel 1 dz deeper is seen 1 map step
upstream (exact shear on the grid).

All depths are approximate: they depend on the model of the intensities (kinematic, no extinction), on the
attenuation coefficients (``attenuation_coefficient()``) and on the convexity of the grains.

Author: J.-S. Micha (LaueTools, BM32 ESRF), Nov 2026
"""
from __future__ import annotations

import dataclasses
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from LaueTools import orientationclustering as OC

DEG = np.pi / 180.
CST_ENERGYKEV = 12.398419843320026   # keV.Angstrom

__all__ = ['map_refinement_tasks', 'complete_grains', 'load_map_grains', 'MapGrains', 'grain_statistics',
           'completion_table', 'plot_completion', 'plot_dominant_grain_map', 'plot_stack_count',
           'attenuation_coefficient', 'expected_spots', 'depth_metrics', 'survival_depth', 'strong_reflections', 'fit_spectral_depth',
           'StackingGeometry', 'estimate_beam_sign', 'pairs_depth_table', 'fit_stacking', 'Stacking3D',
           'synthetic_stacking', 'plot_depth_ranking', 'plot_point_depth_maps', 'save_stacking']


# =====================================================================================================================
# 1. COMPLETE EACH GRAIN OVER THE WHOLE MAP (refinement only, starting from its own UB matrices)
# =====================================================================================================================
def map_refinement_tasks(result, analyzer, cluster_ids: Optional[List[int]] = None, min_size: int = 100,
                         start: str = 'local', verbose: bool = True) -> Dict[int, Dict[int, list]]:
    """{cluster_id: {image index: [starting UB matrices]}} for ALL the images of the map (see
    indexing_batch.grain_refinement_tasks(region='map')): at each image, the UB matrix of the grain at this point or
    at the nearest point of the grain (start='local'), then the reference matrix of the grain"""
    from LaueTools import indexing_batch as IB
    return IB.grain_refinement_tasks(result, analyzer, cluster_ids=cluster_ids, min_size=min_size, region='map',
                                     start=start, align=True, verbose=verbose)


def _completion_info(result, analyzer, tasks, source_folder=None) -> dict:
    """information on the grains before completion, written in grain_refinement.yaml (key 'map_completion')"""
    stats = result.get_cluster_stats_dict(analyzer)
    grains = {}
    for cid in tasks:
        s = stats[cid]
        grains[int(cid)] = {'reference_matrix': np.asarray(s.reference_matrix, dtype=float).round(9).tolist(),
                            'reference_image': int(s.reference_image_index),
                            'size_before': int(s.size), 'nb_points_before': int(s.nb_pixels),
                            'max_misorientation_before': round(float(s.max_angular_deviation), 4),
                            'images_before': sorted(int(i) for i in set(s.image_indices))}
    return {'map_completion': {'source_fit_folder': None if source_folder is None else str(source_folder),
                               'threshold': float(result.threshold), 'grains': grains}}


def completion_done(output_folder: Union[str, Path], cluster_ids=None) -> bool:
    """True if output_folder/grain_refinement.yaml of a map completion (or of the grain-cluster refinement of
    cluster_strain_refinement, <results>/<material>) exists with the folders of cluster_ids"""
    import yaml
    info_file = Path(output_folder) / 'grain_refinement.yaml'
    if not info_file.is_file():
        return False
    info = yaml.safe_load(info_file.read_text())
    grains = (info.get('map_completion') or {}).get('grains') or {}
    if not grains and info.get('representative'):   # grain-cluster refinement (cluster_strain_refinement)
        grains = info.get('grains') or {}
    if not grains:
        return False
    ids = list(grains) if cluster_ids is None else cluster_ids
    return all(int(c) in {int(k) for k in grains} and (Path(output_folder) / f'grain_{int(c):03d}').is_dir()
               for c in ids)


def complete_grains(cfg: dict, result, analyzer, params, output_folder: Union[str, Path],
                    cluster_ids: Optional[List[int]] = None, min_size: int = 100, start: str = 'local',
                    execution: str = 'local', nb_cpus: Optional[int] = None, slurm: Optional[dict] = None,
                    submit: bool = True, redo: bool = False, source_folder=None):
    """refine each grain of a segmentation on ALL the images of the map, starting from its own UB matrices
    (check orientation and refine only: usepreviousUB + skipindexing, image-dependent matrices). Each grain is
    refined independently of the other grains: .fit files <output_folder>/grain_###/<prefix>####_g0.fit

    params: refinement parameters (indexing_batch.params_from_config(cfg) changed: e_max, tolerance angles,
            MinimumMatchingRate, MatchingRate_List ...)
    execution: 'local' (this python session, nb_cpus) or 'slurm' (job on the ESRF cluster, slurm = dict(machine,
            nb_cpus, time, mem_per_cpu, nchunks); submit: sbatch now)
    redo: False: nothing is computed if the results of these grains exist (grain_refinement.yaml)

    Returns (results {cluster_id: [results of index_refine()]} or None, slurm job or None)
    """
    from LaueTools import indexing_batch as IB
    output_folder = Path(output_folder)
    tasks = map_refinement_tasks(result, analyzer, cluster_ids, min_size, start, verbose=False)
    ntasks = sum(len(t) for t in tasks.values())
    print(f'{len(tasks)} grains x {analyzer.check_mapdimension(result.mapdimension)} map: {ntasks} refinements '
          f'-> {output_folder}')
    if not redo and completion_done(output_folder, list(tasks)):
        print('already done (redo=True to compute again): read the results with load_map_grains()')
        return None, None
    extra = _completion_info(result, analyzer, tasks, source_folder)
    if execution == 'local':
        return IB.refine_grains(cfg, tasks, params, output_folder, nb_cpus=nb_cpus, result=result, extra=extra), None
    if execution == 'slurm':
        job = IB.prepare_slurm_grain_job(cfg, tasks, params, output_folder, result=result, extra=extra,
                                         job_name=f'mapgrains_{params.key_material}', **(slurm or {}))
        if submit:
            IB.submit_slurm_job(job)
        return None, job
    raise ValueError("execution must be 'local' or 'slurm'")


# =====================================================================================================================
# 2. READ THE COMPLETED GRAINS
# =====================================================================================================================
_SPOT_COLUMNS = ('spot_index', 'Intensity', 'h', 'k', 'l', 'pixDev', 'energy(keV)', 'Xexp', 'Yexp',
                 '2theta_exp', 'chi_exp', 'peak_fwaxmaj', 'peak_fwaxmin')
_SPOT_NAMES = ('spot_index', 'I', 'h', 'k', 'l', 'pixdev', 'E', 'X', 'Y', 'tth', 'chi', 'fw1', 'fw2')


def _read_fit_spots(lines: List[str]) -> np.ndarray:
    """indexed spots of a 1-grain .fit file (lines): array (nb spots, len(_SPOT_COLUMNS)), NaN if column missing"""
    try:
        header = next(i for i, line in enumerate(lines) if line.startswith('##spot_index'))
    except StopIteration:
        return np.zeros((0, len(_SPOT_COLUMNS)))
    columns = lines[header].lstrip('#').split()
    rows = []
    for line in lines[header + 1:]:
        if line.startswith('#') or not line.strip():
            break
        rows.append([float(v) for v in line.split()])
    if not rows:
        return np.zeros((0, len(_SPOT_COLUMNS)))
    data = np.array(rows, dtype=float)
    out = np.full((len(data), len(_SPOT_COLUMNS)), np.nan)
    for k, name in enumerate(_SPOT_COLUMNS):
        if name in columns and columns.index(name) < data.shape[1]:
            out[:, k] = data[:, columns.index(name)]
    return out


def _read_detector(lines: List[str]) -> Optional[dict]:
    """detector parameters written at the end of a .fit file"""
    det = {}
    for i, line in enumerate(lines):
        nxt = lines[i + 1].lstrip('#').strip() if i + 1 < len(lines) else ''
        try:
            if line.startswith('#DetectorParameters'):
                det['detparams'] = [float(v) for v in nxt.strip('[]').replace(',', ' ').split()]
            elif line.startswith('#pixelsize'):
                det['pixelsize'] = float(nxt)
            elif line.startswith('#Frame dimensions'):
                det['framedim'] = [float(v) for v in nxt.strip('[]').replace(',', ' ').split()]
            elif line.startswith('#CCDLabel'):
                det['CCDLabel'] = nxt
        except ValueError:
            pass
    return det if 'detparams' in det else None


def _read_grain_folder(task):
    """(cluster_id, [matrices info], spots array (image + _SPOT_NAMES), detector) of a grain_### folder"""
    cid, folder, prefix = task
    pattern = re.compile(rf"{re.escape(prefix)}(\d+)_g(\d+)\.fit$")
    infos, spots, det = [], [], None
    for filepath in sorted(Path(folder).glob(f'{prefix}*_g0.fit')):
        match = pattern.search(filepath.name)
        if match is None:
            continue
        try:
            with open(filepath) as f:
                lines = [line.rstrip() for line in f]
            grains = OC.read_fitfile_grains(filepath)
        except (OSError, ValueError, IndexError):
            continue
        if not grains:
            continue
        image = int(match.group(1))
        g = grains[0]
        infos.append({'image': image, 'UB': g['UB'], 'material': g['material'], 'pixdev': g['pixdev'],
                      'nb_indexed': g['nb_indexed'], 'props': g['props'],
                      'filename': f'{Path(folder).name}/{filepath.name}'})
        sp = _read_fit_spots(lines)
        if len(sp):
            spots.append(np.column_stack([np.full(len(sp), image), sp]))
        if det is None:
            det = _read_detector(lines)
    spots = np.concatenate(spots) if spots else np.zeros((0, 1 + len(_SPOT_NAMES)))
    return cid, infos, spots.astype(np.float32), det


@dataclass
class MapGrains:
    """grains completed over the whole map (see load_map_grains())

    result, analyzer: ClusterResult and UBMatrixAnalyzer of the accepted matrices (one per grain and image):
        all the functions of orientationclustering apply (plot_cluster_map, plot_cluster_envelopes,
        plot_clusters_gallery, plot_cluster_property, compute_grod_map, compute_kam ...). Cluster ids are those of the
        segmentation (grain_### folders) when they are 0..n-1, otherwise renumbered: see grain_ids
    grain_ids: original cluster id (segmentation) of each cluster id of result
    table: one row per .fit file read: grain (cluster id of result), cluster (original id), image, row, col,
        nb_indexed, pixdev, misorientation (deg, to the grain reference), accepted, reason, matrix (index in
        analyzer.matrices, -1 if not accepted), before (True: point of the grain before completion)
    spots: indexed spots of the accepted matrices: grain, image, spot_index, I, h, k, l, pixdev, E (keV), X, Y, tth,
        chi, fw1, fw2
    info: content of grain_refinement.yaml; detector: detector parameters (from the .fit files)
    """
    folder: Path
    mapdimension: Tuple[int, int]
    result: Any
    analyzer: Any
    grain_ids: List[int]
    table: Any
    spots: Any
    info: dict
    detector: Optional[dict] = None
    references: Dict[int, np.ndarray] = field(default_factory=dict)
    images_before: Dict[int, List[int]] = field(default_factory=dict)
    key_material: str = ''

    @property
    def nb_grains(self) -> int:
        """number of grains of the map"""
        return len(self.grain_ids)

    def mask(self, grain: int) -> np.ndarray:
        """2D boolean map of the points of grain (cluster id of result)"""
        return OC.cluster_mask(self.result, self.analyzer, grain, self.mapdimension)

    def masks(self) -> np.ndarray:
        """(nb grains, nrows, ncols) boolean maps"""
        return np.array([self.mask(g) for g in range(self.nb_grains)])

    def mask_before(self, grain: int) -> np.ndarray:
        """boolean map (nrows, ncols) of the images where grain was found before the completion over the map"""
        nrows, ncols = self.mapdimension
        m = np.zeros(nrows * ncols, dtype=bool)
        m[np.asarray(self.images_before.get(grain, []), dtype=int)] = True
        return m.reshape(nrows, ncols)

    def value_map(self, grain: int, column: str = 'nb_indexed') -> np.ndarray:
        """2D map of a column of table (accepted matrices of grain), NaN elsewhere"""
        nrows, ncols = self.mapdimension
        out = np.full(nrows * ncols, np.nan)
        sel = self.table[(self.table['grain'] == grain) & self.table['accepted']]
        out[sel['image'].to_numpy(int)] = sel[column].to_numpy(float)
        return out.reshape(nrows, ncols)


def _misorientations(rotations: np.ndarray, reference: np.ndarray, symmetry, material=None) -> np.ndarray:
    """misorientation (deg) of each rotation to the reference, with the symmetry of the material
    (OC.misorientation_sym(): symmetry 'auto', a material name, {material: operators} or operators)"""
    rotations = np.asarray(rotations, dtype=float).reshape(-1, 3, 3)
    if not len(rotations):
        return np.zeros(0)
    ref = OC.orthonormalize(np.asarray(reference, dtype=float))
    return OC.misorientation_sym(ref, rotations, symmetry, material)[0]


def load_map_grains(output_folder: Union[str, Path], mapdimension: Tuple[int, int], prefix: str,
                    cluster_ids: Optional[List[int]] = None, min_nb_indexed: int = 10,
                    max_pixdev: Optional[float] = 2.5, max_misorientation: Union[None, float, str] = 'auto',
                    duplicate_angle: float = 0.25, symmetry='auto', nb_cpus: Optional[int] = None,
                    use_cache: bool = True, verbose: bool = True) -> MapGrains:
    """read the grains completed over the map by complete_grains() (folders <output_folder>/grain_###)

    mapdimension: (nb rows = slow axis, nb cols = fast axis) (invmapdims of the notebooks)
    acceptance of the matrix of a grain at an image: nb of indexed spots >= min_nb_indexed, mean pixel deviation
        <= max_pixdev (None: not checked), misorientation to the reference matrix of the grain <= max_misorientation
        (deg; 'auto': max misorientation of the grain before completion + 0.5 deg; None: not checked: larger values
        mean that the refinement went to another grain of close orientation)
    duplicate_angle: two grains whose refined matrices at the same image are closer than this (deg) are the same
        crystal (sub-grains of the segmentation, twins of the same matrix): only the matrix closest to its own
        reference is kept (reason 'duplicate of N')
    symmetry: 'auto' (default: exact rotations of the lattice of each material, any crystal structure), 'cubic', a
        material name, {material: operators} or operators (orientationclustering.get_symmetry_operators())
    use_cache: results read once are saved in <output_folder>/map_grains_cache.pickle (read again if the .yaml of
        the refinement is newer)
    """
    import pickle
    import yaml
    import pandas as pd
    from LaueTools import indexing_batch as IB

    output_folder = Path(output_folder)
    info_file = output_folder / 'grain_refinement.yaml'
    if not info_file.is_file():
        raise FileNotFoundError(f'{info_file} not found: run complete_grains() first')
    info = yaml.safe_load(info_file.read_text())
    completion = (info.get('map_completion') or {}).get('grains') or {}
    folders = {int(cid): output_folder / g['folder'] for cid, g in (info.get('grains') or {}).items()}
    if cluster_ids is not None:
        folders = {c: folders[c] for c in cluster_ids}
    folders = {c: f for c, f in sorted(folders.items()) if f.is_dir()}
    if not folders:
        raise FileNotFoundError(f'no grain folder in {output_folder}')

    # ---- read all .fit files (one process per grain folder), cache
    cache = output_folder / 'map_grains_cache.pickle'
    raw = None
    if use_cache and cache.is_file() and cache.stat().st_mtime > info_file.stat().st_mtime:
        with open(cache, 'rb') as f:
            raw = pickle.load(f)
        if set(raw) < set(folders):
            raw = None
    if raw is None:
        t0 = time.time()
        tasks = [(c, str(f), prefix) for c, f in folders.items()]
        nb = min(len(tasks), nb_cpus or IB.available_cpus())
        with IB.mp_context().Pool(processes=nb) as pool:
            raw = {cid: (infos, spots, det) for cid, infos, spots, det in pool.imap_unordered(_read_grain_folder, tasks)}
        if verbose:
            print(f'{sum(len(v[0]) for v in raw.values())} .fit files of {len(raw)} grains read in '
                  f'{time.time() - t0:.0f} s')
        if use_cache:
            try:
                with open(cache, 'wb') as f:
                    pickle.dump(raw, f)
            except OSError:
                pass

    nrows, ncols = int(mapdimension[0]), int(mapdimension[1])
    orig_ids = sorted(folders)
    new_id = {c: (c if orig_ids == list(range(len(orig_ids))) else k) for k, c in enumerate(orig_ids)}

    rows, matrices, spot_tables = [], [], []
    references, images_before = {}, {}
    detector = None
    for c in orig_ids:
        infos, spots, det = raw[c]
        detector = detector or det
        g = new_id[c]
        comp = completion.get(c) or completion.get(str(c)) or {}
        before = set(comp.get('images_before', []))
        images_before[g] = sorted(before)
        if comp.get('reference_matrix') is not None:
            ref = np.asarray(comp['reference_matrix'], dtype=float)
        else:   # no information: the matrix with most spots
            ref = infos[int(np.argmax([i['nb_indexed'] for i in infos]))]['UB'] if infos else np.eye(3)
        references[g] = ref
        mis = _misorientations(np.array([OC.orthonormalize(i['UB']) for i in infos]).reshape(-1, 3, 3), ref, symmetry,
                               np.array([i['material'] for i in infos]) if infos else None)
        if max_misorientation == 'auto':
            maxmis = comp.get('max_misorientation_before', 1.0) + 0.5
        else:
            maxmis = max_misorientation
        for k, i in enumerate(infos):
            reason = ''
            if i['nb_indexed'] < min_nb_indexed:
                reason = f"{i['nb_indexed']} spots"
            elif max_pixdev is not None and (i['pixdev'] is None or i['pixdev'] > max_pixdev):
                reason = f"pixdev {i['pixdev']}"
            elif maxmis is not None and mis[k] > maxmis:
                reason = f'misorientation {mis[k]:.2f}'
            rows.append({'grain': g, 'cluster': c, 'image': i['image'], 'row': i['image'] // ncols,
                         'col': i['image'] % ncols, 'nb_indexed': i['nb_indexed'], 'pixdev': i['pixdev'],
                         'misorientation': float(mis[k]), 'accepted': not reason, 'reason': reason,
                         'before': i['image'] in before, '_k': k})
        if len(spots):
            spot_tables.append(np.column_stack([np.full(len(spots), g, dtype=np.float32), spots]))
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError(f'no .fit file in the grain folders of {output_folder}')

    # ---- duplicates: same crystal found by two grains at the same image
    if duplicate_angle and duplicate_angle > 0:
        acc = table[table['accepted']]
        rot, mat = {}, {}
        for c in orig_ids:
            for k, i in enumerate(raw[c][0]):
                rot[(new_id[c], i['image'])] = OC.orthonormalize(i['UB'])
                mat[(new_id[c], i['image'])] = i.get('material', '')
        for image, sel in acc.groupby('image'):
            if len(sel) < 2:
                continue
            idx = sel.index.to_numpy()
            gr = sel['grain'].to_numpy()
            R = np.array([rot[(g, image)] for g in gr])
            M = np.array([mat[(g, image)] for g in gr])
            ii, jj = np.triu_indices(len(gr), 1)
            ang = OC.misorientation_sym(R[ii], R[jj], symmetry, M[jj])[0]
            ang[M[ii] != M[jj]] = np.inf   # grains of different materials are never the same crystal
            for a, b, angle in zip(ii, jj, ang):
                if angle < duplicate_angle and table.at[idx[a], 'accepted'] and table.at[idx[b], 'accepted']:
                    # keep the one closest to its own reference (then most spots)
                    ka = (table.at[idx[a], 'misorientation'], -table.at[idx[a], 'nb_indexed'])
                    kb = (table.at[idx[b], 'misorientation'], -table.at[idx[b], 'nb_indexed'])
                    lose, win = (idx[b], idx[a]) if ka <= kb else (idx[a], idx[b])
                    table.at[lose, 'accepted'] = False
                    table.at[lose, 'reason'] = f"duplicate of {table.at[win, 'grain']}"

    # ---- analyzer + ClusterResult of the accepted matrices
    analyzer = OC.UBMatrixAnalyzer(input_dir=output_folder, prefix=prefix, mapdimension=(nrows, ncols))
    table['matrix'] = -1
    clusters_members = {g: [] for g in new_id.values()}
    for ridx, r in table[table['accepted']].iterrows():
        i = raw[r['cluster']][0][r['_k']]
        table.at[ridx, 'matrix'] = len(analyzer.matrices)
        clusters_members[r['grain']].append(len(analyzer.matrices))
        analyzer.matrices.append(OC.UBMatrix(matrix=i['UB'], image_index=int(i['image']), grain_index=0,
                                             filename=i['filename'], material=i['material'], source_grain=0,
                                             pixdev=i['pixdev'], nb_indexed=i['nb_indexed'], props=i['props']))
    analyzer._build_arrays()
    assignment = np.full(len(analyzer.matrices), -1, dtype=int)
    clusters = []
    for g in sorted(clusters_members):
        members = clusters_members[g]
        assignment[members] = g
        clusters.append(OC.Cluster(cluster_id=g, matrix_indices=list(members),
                                   image_indices=analyzer.image_indices[members].tolist() if members else [],
                                   grain_indices=[0] * len(members)))
    seg = (info.get('map_completion') or {})
    result = OC.ClusterResult(clusters=clusters, cluster_assignment=assignment,
                              threshold=float(seg.get('threshold') or 0.), mode='map_completion', symmetry=symmetry,
                              mapdimension=(nrows, ncols))
    table = table.drop(columns='_k')

    # ---- spots of the accepted matrices
    names = ['grain', 'image'] + list(_SPOT_NAMES)
    spots = (pd.DataFrame(np.concatenate(spot_tables), columns=names) if spot_tables
             else pd.DataFrame(columns=names))
    keep = table.loc[table['accepted'], ['grain', 'image']]
    spots = spots.merge(keep.astype({'grain': np.float32, 'image': np.float32}), on=['grain', 'image'])
    for col in ('grain', 'image', 'spot_index', 'h', 'k', 'l'):
        spots[col] = spots[col].round().astype(int)
    # fraction of the spots of a grain at an image also indexed by another grain (ambiguous spots)
    if len(spots):
        nshare = spots.groupby(['image', 'spot_index'])['grain'].transform('nunique')
        shared = (nshare > 1).groupby([spots['grain'], spots['image']]).mean().rename('shared_spots').reset_index()
        table = table.merge(shared, on=['grain', 'image'], how='left')

    mg = MapGrains(folder=output_folder, mapdimension=(nrows, ncols), result=result, analyzer=analyzer,
                   grain_ids=orig_ids, table=table, spots=spots, info=info, detector=detector,
                   references=references, images_before=images_before,
                   key_material=(info.get('parameters') or {}).get('key_material', ''))
    if verbose:
        print(completion_table(mg).to_string())
    return mg


def completion_table(mg: MapGrains):
    """per grain: nb of points before completion, after (accepted), gained, lost (points of the grain before
    completion not accepted after), rejected matrices by reason"""
    import pandas as pd
    out = []
    for g, c in enumerate(mg.grain_ids):
        sel = mg.table[mg.table['grain'] == g]
        acc = sel[sel['accepted']]
        before = set(mg.images_before.get(g, []))
        after = set(acc['image'])
        reasons = sel.loc[~sel['accepted'], 'reason'].str.split(' ').str[0].value_counts().to_dict()
        out.append({'grain': g, 'cluster': c, 'points before': len(before), 'points after': len(after),
                    'gained': len(after - before), 'lost': len(before - after),
                    'mean nb spots': round(acc['nb_indexed'].mean(), 1) if len(acc) else np.nan,
                    'mean pixdev': round(acc['pixdev'].mean(), 3) if len(acc) else np.nan,
                    'shared spots %': round(100 * acc['shared_spots'].mean(), 1)
                    if 'shared_spots' in acc and len(acc) else np.nan,
                    'rejected: spots': reasons.get('', 0) + sum(v for k, v in reasons.items() if k.isdigit()),
                    'pixdev': reasons.get('pixdev', 0), 'misorientation': reasons.get('misorientation', 0),
                    'duplicate': reasons.get('duplicate', 0)})
    return pd.DataFrame(out).set_index('grain')


def grain_statistics(mg: MapGrains, strain_multiplier: float = 1e4):
    """statistics of each completed grain: nb of points, nb of spots, pixel deviation, misorientation to the
    reference (GROD: mean, max), deviatoric strain (sample frame, x strain_multiplier: mean and std of each
    component), lattice parameters (mean, std), Euler angles of the reference, mean spot intensity, barycenter
    (row, col) and extent of the grain"""
    import pandas as pd
    names = ['xx', 'yy', 'zz', 'xy', 'xz', 'yz']
    ij = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    out = []
    I_by = mg.spots.groupby(['grain', 'image'])['I'].median() if len(mg.spots) else None
    for g, c in enumerate(mg.grain_ids):
        sel = mg.table[(mg.table['grain'] == g) & mg.table['accepted']]
        d = {'grain': g, 'cluster': c, 'nb points': len(sel)}
        if not len(sel):
            out.append(d)
            continue
        d.update({'row': round(sel['row'].mean(), 1), 'col': round(sel['col'].mean(), 1),
                  'rows': f"{sel['row'].min()}-{sel['row'].max()}", 'cols': f"{sel['col'].min()}-{sel['col'].max()}",
                  'nb spots mean': round(sel['nb_indexed'].mean(), 1), 'nb spots max': int(sel['nb_indexed'].max()),
                  'pixdev mean': round(sel['pixdev'].mean(), 3),
                  'GROD mean': round(sel['misorientation'].mean(), 3),
                  'GROD max': round(sel['misorientation'].max(), 3)})
        strains = np.array([mg.analyzer.matrices[m].props.get('strain_sample', np.full((3, 3), np.nan))
                            for m in sel['matrix']], dtype=float).reshape(-1, 3, 3) * strain_multiplier
        for n, (i, j) in zip(names, ij):
            d[f'e{n} mean'] = round(float(np.nanmean(strains[:, i, j])), 2)
            d[f'e{n} std'] = round(float(np.nanstd(strains[:, i, j])), 2)
        lat = np.array([mg.analyzer.matrices[m].props.get('latticeparams', np.full(6, np.nan))[:6]
                        for m in sel['matrix']], dtype=float).reshape(-1, 6)
        for k, n in enumerate(('a', 'b', 'c', 'alpha', 'beta', 'gamma')):
            d[f'{n} mean'] = round(float(np.nanmean(lat[:, k])), 5)
            d[f'{n} std'] = round(float(np.nanstd(lat[:, k])), 5)
        ref = mg.analyzer.matrices[int(sel.loc[sel['misorientation'].idxmin(), 'matrix'])]
        eul = ref.props.get('euler')
        d['euler ref'] = None if eul is None else np.round(eul, 2).tolist()
        if I_by is not None and g in I_by.index.get_level_values(0):
            d['median spot intensity'] = round(float(I_by.loc[g].median()), 1)
        out.append(d)
    return pd.DataFrame(out).set_index('grain')


# ---------------------------------------------------------------------------------------------------------------------
#  plots of the completed grains
# ---------------------------------------------------------------------------------------------------------------------
def _grain_colors(nb: int):
    return OC._cluster_colormap(nb).colors


def plot_completion(mg: MapGrains, grains: Optional[List[int]] = None, nb_cols: int = 5, figsize_panel=2.6,
                    origin='lower'):
    """each grain: points before completion (dark) and points added by the completion (light), lost points (red)"""
    grains = list(range(mg.nb_grains)) if grains is None else grains
    nrows_fig = int(np.ceil(len(grains) / nb_cols))
    fig, axes = plt.subplots(nrows_fig, nb_cols, figsize=(figsize_panel * nb_cols, figsize_panel * nrows_fig),
                             squeeze=False)
    cmap = ListedColormap(['white', '0.35', '#5fb0ff', '#e0402a'])
    for ax, g in zip(axes.flat, grains):
        after, before = mg.mask(g), mg.mask_before(g)
        img = np.zeros(after.shape, dtype=int)
        img[after & before] = 1
        img[after & ~before] = 2
        img[before & ~after] = 3
        ax.imshow(img, cmap=cmap, vmin=-0.5, vmax=3.5, origin=origin, interpolation='nearest')
        ax.set_title(f'grain {g}: {before.sum()} -> {after.sum()} pts', fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[len(grains):]:
        ax.axis('off')
    fig.suptitle('completion over the map: gray = before, blue = added, red = lost', fontsize=10)
    fig.tight_layout()
    return fig, axes


def dominant_grain_map(mg: MapGrains, by: str = 'nb_indexed', depths=None) -> Tuple[np.ndarray, np.ndarray]:
    """(map of the dominant grain at each point (-1: none), its value)

    by: 'nb_indexed' (most indexed spots), 'intensity' (largest summed intensity of the indexed spots),
        'completeness' (largest fraction of expected spots: needs depths = depth_metrics() table),
        'shallowest' (smallest spectral depth: depths table, column 'z_point'), 'misorientation' (closest to its
        reference, i.e. smallest GROD)
    """
    nrows, ncols = mg.mapdimension
    acc = mg.table[mg.table['accepted']][['grain', 'image', 'nb_indexed', 'misorientation']].copy()
    if by == 'intensity':
        s = mg.spots.groupby(['grain', 'image'])['I'].sum().rename('value').reset_index()
        acc = acc.merge(s, on=['grain', 'image'])
        largest = True
    elif by in ('completeness', 'shallowest'):
        if depths is None:
            raise ValueError(f"by='{by}' needs depths=depth_metrics(...)")
        col = 'completeness' if by == 'completeness' else 'z_point'
        acc = acc.merge(depths[['grain', 'image', col]].rename(columns={col: 'value'}), on=['grain', 'image'])
        acc = acc[np.isfinite(acc['value'])]
        largest = by == 'completeness'
    elif by == 'misorientation':
        acc['value'] = acc['misorientation']
        largest = False
    else:
        acc['value'] = acc['nb_indexed']
        largest = True
    acc = acc.sort_values('value', ascending=not largest).drop_duplicates('image')
    labels = np.full(nrows * ncols, -1)
    values = np.full(nrows * ncols, np.nan)
    labels[acc['image'].to_numpy(int)] = acc['grain'].to_numpy(int)
    values[acc['image'].to_numpy(int)] = acc['value'].to_numpy(float)
    return labels.reshape(nrows, ncols), values.reshape(nrows, ncols)


def plot_dominant_grain_map(mg: MapGrains, by: str = 'nb_indexed', depths=None, ax=None, figsize=(8, 7),
                            origin='lower', show_ids: bool = True, title: Optional[str] = None):
    """map of the dominant grain at each point (see dominant_grain_map()), black lines: boundaries"""
    from matplotlib.collections import LineCollection
    labels, values = dominant_grain_map(mg, by, depths)
    nb = mg.nb_grains
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    cmap = OC._cluster_colormap(nb)
    cmap.set_bad('white')
    ax.imshow(np.ma.masked_less(labels, 0), cmap=cmap, vmin=-0.5, vmax=nb - 0.5, origin=origin,
              interpolation='nearest')
    ax.add_collection(LineCollection(OC._boundary_segments(labels), colors='k', linewidths=0.8))
    if show_ids:
        for g in np.unique(labels[labels >= 0]):
            rr, cc = np.nonzero(labels == g)
            k = np.argmin((rr - rr.mean()) ** 2 + (cc - cc.mean()) ** 2)
            ax.text(cc[k], rr[k], str(g), ha='center', va='center', fontsize=7, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.1', fc='white', alpha=0.6, lw=0))
    ax.set_title(title or f'dominant grain ({by}) of the completed grains')
    ax.set_xlabel('fast axis (col)')
    ax.set_ylabel('slow axis (row)')
    ax.format_coord = OC._format_coord(labels, values, by)
    return fig, ax


def plot_stack_count(mg: MapGrains, ax=None, figsize=(7, 6), origin='lower'):
    """nb of completed grains found at each map point (grains stacked along the beam)"""
    masks = mg.masks()
    count = masks.sum(axis=0)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    im = ax.imshow(count, cmap='viridis', origin=origin, interpolation='nearest')
    fig.colorbar(im, ax=ax, label='nb of grains')
    ax.set_title(f'nb of grains stacked at each point (mean {count.mean():.2f})')
    ax.set_xlabel('fast axis (col)')
    ax.set_ylabel('slow axis (row)')
    return fig, ax


# =====================================================================================================================
# 3. DEPTH METRICS: completeness, intensities, spectral (absorption) depth
# =====================================================================================================================
# mass fractions and density (g/cm3) of compounds; elements: LaueTools/Daxm/material tables
COMPOUNDS = {'MgO': ({'Mg': 0.6030, 'O': 0.3970}, 3.58),
             'MgFe2O4': ({'Mg': 0.1216, 'Fe': 0.5585, 'O': 0.3200}, 4.52),
             'Al2O3': ({'Al': 0.5293, 'O': 0.4707}, 3.99),
             'ZrO2': ({'Zr': 0.7403, 'O': 0.2597}, 5.68),
             'UO2': ({'U': 0.8815, 'O': 0.1185}, 10.97)}
# elements missing in the tables: (element of the tables, factor on its mass attenuation coefficient)
# photoabsorption per gram ~ Z^4 / A:  Mg ~ 0.80 x Al (12^4/24.3 vs 13^4/27.0)
_ELEMENT_PROXIES = {'Mg': ('Al', 0.80), 'Na': ('Al', 0.60), 'C': ('O', 0.36), 'N': ('O', 0.62)}
_DENSITIES = {'Mg': 1.74, 'Al': 2.70, 'Si': 2.33, 'Ti': 4.51, 'Cr': 7.19, 'Fe': 7.87, 'Ni': 8.91, 'Cu': 8.96,
              'Ge': 5.32, 'Zr': 6.51, 'Mo': 10.2, 'W': 19.3, 'Au': 19.3, 'Y': 4.47}


def _mass_attenuation(element: str, energy) -> np.ndarray:
    """mass photoabsorption coefficient (cm2/g) of an element (LaueTools/Daxm/material/data tables)"""
    import LaueTools.Daxm.material.absorption as ABS
    factor = 1.
    if not ABS.is_available_absorption(element):
        if element not in _ELEMENT_PROXIES:
            raise ValueError(f'no absorption data for {element}: give mu=function(energy keV) -> 1/micron')
        element, factor = _ELEMENT_PROXIES[element]
    mu, _ = ABS.load_absorption_coeff(element, np.atleast_1d(energy), absolute=False)
    return factor * mu * 10.   # the function divides by 10 (1/cm -> 1/mm conversion of absolute values)


def attenuation_coefficient(material: str, energy) -> np.ndarray:
    """linear attenuation coefficient (1/micron) of a material at energy (keV): compound of COMPOUNDS or element.
    Mg is not in the tables: 0.80 x Al (error ~ 5 %)"""
    if material in COMPOUNDS:
        fractions, density = COMPOUNDS[material]
    else:
        fractions, density = {material: 1.}, _DENSITIES.get(material)
        if density is None:
            raise ValueError(f'unknown material {material}: add it to grain_stacking.COMPOUNDS or give mu=function')
    mu_rho = sum(w * _mass_attenuation(el, energy) for el, w in fractions.items())
    return mu_rho * density * 1e-4   # 1/cm -> 1/micron


# Cromer-Mann coefficients (a1, b1, a2, b2, a3, b3, a4, b4, c) of neutral atoms (International Tables C)
_CROMER_MANN = {'O': (3.04850, 13.2771, 2.28680, 5.70110, 1.54630, 0.323900, 0.867000, 32.9089, 0.250800),
                'Mg': (5.42040, 2.82750, 2.17350, 79.2611, 1.22690, 0.380800, 2.30730, 7.19370, 0.858400),
                'Al': (6.42020, 3.03870, 1.90020, 0.742600, 1.59360, 31.5472, 1.96460, 85.0886, 1.11510),
                'Si': (6.29150, 2.43860, 3.03530, 32.3337, 1.98910, 0.678500, 1.54100, 81.6937, 1.14070),
                'Ni': (12.8376, 3.87850, 7.29200, 0.256500, 4.44380, 12.1763, 2.38000, 66.3421, 1.03410),
                'Cu': (13.3380, 3.58280, 7.16760, 0.247000, 5.61580, 11.3966, 1.67350, 64.8126, 1.19100),
                'Fe': (11.7695, 4.76110, 7.35730, 0.307200, 3.52220, 15.3535, 2.30450, 76.8805, 1.03690),
                'Ge': (16.0816, 2.85090, 6.37470, 0.251600, 3.70680, 11.4468, 3.68300, 54.7625, 2.13130)}
# structure factor models: rock salt (A on 000, B on 1/2 1/2 1/2), fcc / bcc / diamond of one element
_STRUCTURES = {'MgO': ('rocksalt', 'Mg', 'O'), 'Al': ('fcc', 'Al'), 'Ni': ('fcc', 'Ni'), 'Cu': ('fcc', 'Cu'),
               'Fe': ('bcc', 'Fe'), 'Si': ('diamond', 'Si'), 'Ge': ('diamond', 'Ge')}


def _form_factor(element: str, s: np.ndarray) -> np.ndarray:
    """atomic form factor at s = sin(theta)/lambda (1/Angstrom)"""
    p = _CROMER_MANN[element]
    return sum(p[2 * k] * np.exp(-p[2 * k + 1] * s ** 2) for k in range(4)) + p[8]


def structure_factor2(material: str, h, k, l, s) -> np.ndarray:
    """|F_hkl|^2 (electrons^2) for the structures of _STRUCTURES (s = sin(theta)/lambda), 1 for other materials"""
    h, k, l, s = (np.asarray(v, dtype=float) for v in (h, k, l, s))
    model = _STRUCTURES.get(material)
    if model is None:
        return np.ones(np.broadcast(h, k, l, s).shape)
    kind = model[0]
    if kind == 'rocksalt':
        sign = np.where((np.round(h).astype(int) % 2) == 0, 1., -1.)   # all even: fA + fB, all odd: fA - fB
        return (4 * (_form_factor(model[1], s) + sign * _form_factor(model[2], s))) ** 2
    f = _form_factor(model[1], s)
    if kind == 'fcc':
        return (4 * f) ** 2
    if kind == 'bcc':
        return (2 * f) ** 2
    if kind == 'diamond':   # 4 f (1 + exp(i pi/2 (h+k+l)))
        hkl = np.round(h + k + l).astype(int)
        return (4 * f) ** 2 * np.where(hkl % 2 == 1, 2., np.where(hkl % 4 == 0, 4., 0.))
    return np.ones_like(s)


def strong_reflections(material: str, h, k, l) -> np.ndarray:
    """True for the reflections whose intensity is not dominated by their harmonics: rock salt (MgO): all even
    hkl (an all odd reflection, F = 4(fA - fB), overlaps its all even 2nd harmonic, F = 4(fA + fB), |F|^2 ~ 25 x
    larger: the measured intensity is mostly the harmonic, at twice the energy); other structures: all"""
    h, k, l = (np.round(np.asarray(v)).astype(int) for v in (h, k, l))
    model = _STRUCTURES.get(material)
    if model is not None and model[0] == 'rocksalt':
        return (h % 2 == 0) & (k % 2 == 0) & (l % 2 == 0)
    return np.ones(np.broadcast(h, k, l).shape, dtype=bool)


def exit_cosine(tth, chi, tilt: float = 40.) -> np.ndarray:
    """cosine of the angle between the scattered beam (2theta, chi in deg, LaueTools frame: beam along y, z up) and
    the outward normal of the sample surface inclined by tilt (deg) on the incident beam (top reflection)"""
    tth, chi = np.asarray(tth) * DEG, np.asarray(chi) * DEG
    return -np.sin(tilt * DEG) * np.cos(tth) + np.cos(tilt * DEG) * np.sin(tth) * np.cos(chi)


def expected_spots(UB, key_material: str, emin: float, emax: float, detector: dict,
                   dictmaterials=None):
    """spots simulated for the orientation UB, energies [emin, emax] (keV), harmonics removed, on the detector
    frame: DataFrame h, k, l, E, tth, chi, X, Y. detector: dict of a .fit file (MapGrains.detector)"""
    import pandas as pd
    from LaueTools import lauecore as LAUE
    from LaueTools import dict_LaueTools as DictLT
    dictmaterials = dictmaterials or DictLT.dict_Materials
    pixelsize = detector.get('pixelsize', 0.0795)
    framedim = detector.get('framedim', (2048, 2048))
    tth, chi, miller, X, Y, E = LAUE.SimulateLaue_full_np([np.eye(3), 'no', np.asarray(UB, dtype=float), key_material],
                                                         emin, emax, detector['detparams'][:5], removeharmonics=1,
                                                         pixelsize=pixelsize, dim=framedim,
                                                         detectordiameter=pixelsize * max(framedim) * 2.,
                                                         dictmaterials=dictmaterials)
    miller = np.asarray(miller).reshape(-1, 3)
    out = pd.DataFrame({'h': miller[:, 0], 'k': miller[:, 1], 'l': miller[:, 2], 'E': np.asarray(E),
                        'tth': np.asarray(tth), 'chi': np.asarray(chi), 'X': np.asarray(X), 'Y': np.asarray(Y)})
    inside = (out['X'] >= 0) & (out['X'] < framedim[1]) & (out['Y'] >= 0) & (out['Y'] < framedim[0])
    return out[inside].reset_index(drop=True)


def _intensity_model(material, h, k, l, E, tth, chi):
    """ln of the kinematic Laue intensity factor of a spot: |F|^2 lambda^4 / sin^2(theta) x polarisation
    (horizontal linear polarisation of the synchrotron beam: 1 - (uf.x)^2, LaueTools frame x horizontal)"""
    lam = CST_ENERGYKEV / np.asarray(E, dtype=float)
    theta = np.asarray(tth, dtype=float) / 2 * DEG
    s = np.sin(theta) / lam
    F2 = structure_factor2(material, h, k, l, s)
    ufx = -np.sin(2 * theta) * np.sin(np.asarray(chi, dtype=float) * DEG)
    pol = np.clip(1 - ufx ** 2, 1e-3, None)
    return np.log(np.clip(F2, 1e-6, None)) + 4 * np.log(lam) - 2 * np.log(np.sin(theta)) + np.log(pol)


def spot_intensity(spots, kind: str = 'integrated') -> np.ndarray:
    """intensity of the spots: 'integrated' (peak amplitude x the two widths, ~ integrated intensity of a 2D
    gaussian) or 'peak' (column Intensity)"""
    I = spots['I'].to_numpy(float)
    if kind == 'integrated' and {'fw1', 'fw2'} <= set(spots.columns):
        fw = np.abs(spots['fw1'].to_numpy(float) * spots['fw2'].to_numpy(float))
        ok = np.isfinite(fw) & (fw > 0.05)
        I = np.where(ok, I * np.clip(fw, 0.1, 100.), I * np.nanmedian(fw[ok]) if ok.any() else I)
    return I


def fit_spectral_depth(spots, material: str, tilt: float = 40., mu: Optional[Callable] = None,
                       intensity: str = 'integrated', knots: Optional[Sequence[float]] = None, min_spots: int = 8,
                       n_iter: int = 5, huber: float = 1.0, reflections: str = 'strong', verbose: bool = True) -> dict:
    """spectral (absorption) depth of each grain, and of each grain at each map point

    Model of the intensity of spot k of grain g at map point p (kinematic, thin grain at mean depth z):
        ln I = ln(|F|^2 lambda^4 P / sin^2 theta) + s(E) + b_gp - G_k z ,  G_k = mu(E_k) (1/sin(tilt) + 1/cos(exit_k))
    s(E): unknown spectrum x detector efficiency (piecewise linear on knots, common to all grains), b_gp: volume
    of grain g seen at p (free), z: mean depth (micron) of the diffracting volume
    1. per grain depth z_g (all points of the grain), robust fit (Huber weights, n_iter iterations) of s, b, z_g
    2. per point depth z_gp: s fixed, fit of b_gp and z_gp on the spots of grain g at point p (>= min_spots)
    Absolute depths are poorly determined (s(E) can partly absorb a common shift of all the depths): depths are also
    given relative to the shallowest grain (z_rel). mu: function(E keV) -> 1/micron (default:
    attenuation_coefficient(material)). reflections: 'strong' (see strong_reflections(): spots whose intensity is not
    dominated by harmonics, recommended) or 'all'

    Returns {'grains': DataFrame per grain (z, z_rel, z_point median, z_point q25, q75, nb points, nb spots),
             'points': DataFrame per grain and image (z_point, z_point_err, b, nb_spots), 'spectrum': (knots, s),
             'residual_std': robust std of the residuals of ln I}
    """
    import pandas as pd
    from scipy import sparse
    from scipy.sparse.linalg import lsqr

    mu = mu or (lambda E: attenuation_coefficient(material, E))
    sp = spots[np.isfinite(spots['E']) & np.isfinite(spots['tth']) & np.isfinite(spots['chi']) & (spots['I'] > 0)]
    if reflections == 'strong':
        sp = sp[strong_reflections(material, sp['h'], sp['k'], sp['l'])]
    I = spot_intensity(sp, intensity)
    good = np.isfinite(I) & (I > 0)
    sp, I = sp[good], I[good]
    E = sp['E'].to_numpy(float)
    cosout = exit_cosine(sp['tth'], sp['chi'], tilt)
    keep = cosout > 0.05
    sp, I, E, cosout = sp[keep], I[keep], E[keep], cosout[keep]
    y = np.log(I) - _intensity_model(material, sp['h'], sp['k'], sp['l'], E, sp['tth'], sp['chi'])
    G = mu(E) * (1 / np.sin(tilt * DEG) + 1 / cosout)

    # grain-points with enough spots
    gp = sp['grain'].to_numpy(int) * 10 ** 7 + sp['image'].to_numpy(int)
    ugp, gp_idx, gp_count = np.unique(gp, return_inverse=True, return_counts=True)
    ok = gp_count[gp_idx] >= min_spots
    sp, y, G, E, gp_idx = sp[ok], y[ok], G[ok], E[ok], gp_idx[ok]
    ugp_kept, gp_idx = np.unique(gp_idx, return_inverse=True)
    ugp = ugp[ugp_kept]
    grains = sp['grain'].to_numpy(int)
    ugrains, g_idx = np.unique(grains, return_inverse=True)
    n, M, NG = len(y), len(ugp), len(ugrains)
    if n == 0:
        raise ValueError('no spots with energy, 2theta, chi: cannot fit the spectral depth')

    knots = np.asarray(knots if knots is not None else np.linspace(np.floor(E.min()), np.ceil(E.max()), 9), float)
    K = len(knots)
    # piecewise linear hat basis
    pos = np.clip(np.interp(E, knots, np.arange(K)), 0, K - 1 - 1e-9)
    k0 = np.floor(pos).astype(int)
    frac = pos - k0
    rows = np.arange(n)
    A_s = sparse.csr_matrix((np.concatenate([1 - frac, frac]), (np.concatenate([rows, rows]),
                                                                np.concatenate([k0, k0 + 1]))), shape=(n, K))
    A_b = sparse.csr_matrix((np.ones(n), (rows, gp_idx)), shape=(n, M))
    A_z = sparse.csr_matrix((-G, (rows, g_idx)), shape=(n, NG))
    A = sparse.hstack([A_s, A_b, A_z]).tocsr()

    w = np.ones(n)
    for it in range(n_iter):
        W = sparse.diags(np.sqrt(w))
        sol = lsqr(W @ A, np.sqrt(w) * y, damp=1e-4, atol=1e-10, btol=1e-10, iter_lim=20000)[0]
        r = y - A @ sol
        scale = 1.4826 * np.median(np.abs(r - np.median(r)))
        u = np.abs(r) / max(scale * huber, 1e-9)
        w = np.where(u <= 1, 1., 1. / u)
    s_coef = sol[:K]
    z_g = sol[K + M:]

    # per point: s fixed, weighted LS of r = b - G z
    r1 = y - A_s @ s_coef
    df = pd.DataFrame({'gp': gp_idx, 'w': w, 'G': G, 'r': r1})
    df['wG'] = df['w'] * df['G']
    df['wGG'] = df['wG'] * df['G']
    df['wr'] = df['w'] * df['r']
    df['wGr'] = df['wG'] * df['r']
    agg = df.groupby('gp').agg(sw=('w', 'sum'), sG=('wG', 'sum'), sGG=('wGG', 'sum'), sr=('wr', 'sum'),
                               sGr=('wGr', 'sum'), nb=('w', 'size'))
    det = agg['sw'] * agg['sGG'] - agg['sG'] ** 2
    slope = (agg['sw'] * agg['sGr'] - agg['sG'] * agg['sr']) / det.where(det > 1e-12)
    z_point = -slope
    b_point = (agg['sr'] + z_point * agg['sG']) / agg['sw']
    z_err = scale * np.sqrt(agg['sw'] / det.where(det > 1e-12))
    points = pd.DataFrame({'grain': (ugp // 10 ** 7).astype(int), 'image': (ugp % 10 ** 7).astype(int),
                           'z_point': z_point.to_numpy(), 'z_point_err': z_err.to_numpy(),
                           'b': b_point.to_numpy(), 'nb_spots': agg['nb'].to_numpy()})
    by_grain = points.groupby('grain')['z_point']
    gtab = pd.DataFrame({'grain': ugrains, 'z': z_g})
    gtab['z_rel'] = gtab['z'] - gtab['z'].min()
    gtab = gtab.merge(by_grain.median().rename('z_point_median').reset_index(), on='grain', how='left')
    gtab = gtab.merge(by_grain.quantile(0.25).rename('z_point_q25').reset_index(), on='grain', how='left')
    gtab = gtab.merge(by_grain.quantile(0.75).rename('z_point_q75').reset_index(), on='grain', how='left')
    gtab = gtab.merge(points.groupby('grain').size().rename('nb_points').reset_index(), on='grain', how='left')
    gtab = gtab.merge(sp.groupby('grain').size().rename('nb_spots').reset_index(), on='grain', how='left')
    if verbose:
        print(f'spectral depth: {n} spots, {M} grain-points, {NG} grains, residual robust std of ln I {scale:.2f}')
    return {'grains': gtab.set_index('grain'), 'points': points, 'spectrum': (knots, s_coef),
            'residual_std': float(scale)}


def survival_depth(mg: MapGrains, material: Optional[str] = None, emin: float = 5., emax: float = 18.,
                   bins: Sequence[float] = (5., 6.5, 8., 10., 13., 18.), tilt: float = 40., mu: Optional[Callable] = None,
                   reflections: str = 'strong', dictmaterials=None, verbose: bool = True):
    """depth of each grain from the SURVIVAL of its expected spots versus energy (presence of the spots, not their
    intensities: insensitive to extinction, structure factors and harmonics)

    For each grain g and energy bin b: r_gb = nb of spots observed at all the points of the grain / (nb of spots
    expected for its orientation in the bin x nb of points), the observed spots being matched to the expected ones by
    their hkl (column hkl_matched: fraction of the observed spots matched). Model: r_gb = c_b exp(-G_gb z_g), G_gb = mean over the
    expected spots of the bin of mu(E) (1/sin(tilt) + 1/cos(exit)), c_b: detection probability at depth 0 (common
    to all grains). Weighted least squares on ln r (weights ~ expected counts); depths relative to the shallowest
    grain (z_survival = 0) because c_b absorbs a common depth. A grain without any spot in the low energy bins
    where some are expected is deep.

    Returns DataFrame per grain: z_survival, z_survival_err, nb_points, and r_<bin> (observed / expected fraction)
    """
    import pandas as pd
    material = material or mg.key_material
    mu = mu or (lambda E: attenuation_coefficient(material, E))
    bins = np.asarray(bins, dtype=float)
    nb_b = len(bins) - 1
    sp = mg.spots[(mg.spots['E'] >= emin) & (mg.spots['E'] <= emax)]
    if reflections == 'strong':
        sp = sp[strong_reflections(material, sp['h'], sp['k'], sp['l'])]
    npts = mg.table[mg.table['accepted']].groupby('grain').size()
    grains = [g for g in range(mg.nb_grains) if npts.get(g, 0) > 0]
    n_obs = np.zeros((len(grains), nb_b))
    n_exp = np.zeros((len(grains), nb_b))
    Gb = np.full((len(grains), nb_b), np.nan)
    matched = {}
    for i, g in enumerate(grains):
        ex = expected_spots(mg.references[g], material, emin, emax, mg.detector, dictmaterials)
        if reflections == 'strong':
            ex = ex[strong_reflections(material, ex['h'], ex['k'], ex['l'])]
        G = mu(ex['E'].to_numpy(float)) * (1 / np.sin(tilt * DEG) + 1 / np.clip(exit_cosine(ex['tth'], ex['chi'], tilt),
                                                                               0.05, None))
        # observed spots matched to the expected reflections by hkl (same symmetry variant: aligned UB matrices)
        key_exp = ex['h'].to_numpy(int) * 10 ** 6 + ex['k'].to_numpy(int) * 10 ** 3 + ex['l'].to_numpy(int)
        so = sp[sp['grain'] == g]
        key_obs = so['h'].to_numpy(int) * 10 ** 6 + so['k'].to_numpy(int) * 10 ** 3 + so['l'].to_numpy(int)
        found = pd.Series(key_obs).value_counts()
        nk = np.array([min(found.get(k, 0), npts[g]) for k in key_exp], dtype=float)
        matched[g] = (np.isin(key_obs, key_exp).mean() if len(key_obs) else np.nan)
        be = np.digitize(ex['E'], bins) - 1
        for b in range(nb_b):
            n_exp[i, b] = np.sum(be == b) * npts[g]
            n_obs[i, b] = nk[be == b].sum()
            if np.any(be == b):
                Gb[i, b] = G[be == b].mean()
    r = (n_obs + 0.5) / (n_exp + 1.)
    y = np.log(r)
    w = np.where(n_exp > 0, n_exp * r / (1 + r), 0.)   # ~ 1 / variance of ln r (Poisson counts)
    # unknowns: ln c_b (nb_b), z_g (nb grains): y_gb = lnc_b - G_gb z_g
    ng = len(grains)
    rows_A, rhs, wts = [], [], []
    for i in range(ng):
        for b in range(nb_b):
            if w[i, b] > 0 and np.isfinite(Gb[i, b]):
                row = np.zeros(nb_b + ng)
                row[b] = 1.
                row[nb_b + i] = -Gb[i, b]
                rows_A.append(row)
                rhs.append(y[i, b])
                wts.append(w[i, b])
    A, rhs, wts = np.array(rows_A), np.array(rhs), np.sqrt(np.array(wts))
    # gauge: mean depth 0 (then shifted to min 0)
    A = np.vstack([A * wts[:, None], np.r_[np.zeros(nb_b), np.ones(ng)] * 1e3])
    rhs = np.r_[rhs * wts, 0.]
    sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    resid = rhs[:-1] - A[:-1] @ sol
    dof = max(len(resid) - nb_b - ng + 1, 1)
    s2 = float(np.sum(resid ** 2) / dof)
    cov = np.linalg.pinv(A.T @ A) * max(s2, 1.)
    z = sol[nb_b:]
    out = pd.DataFrame({'grain': grains, 'z_survival': z - z.min(), 'z_survival_err': np.sqrt(np.diag(cov)[nb_b:]),
                        'nb_points': [int(npts[g]) for g in grains],
                        'hkl_matched': [round(float(matched[g]), 3) for g in grains]}).set_index('grain')
    for b in range(nb_b):
        out[f'r_{bins[b]:g}-{bins[b + 1]:g}keV'] = (n_obs[:, b] / np.maximum(n_exp[:, b], 1)).round(3)
    if verbose:
        print(f'survival depth: {ng} grains, {nb_b} energy bins, reduced chi2 {s2:.2f}, detection at depth 0 '
              f'c_b = {np.round(np.exp(sol[:nb_b]), 2).tolist()}')
    return out


def depth_metrics(mg: MapGrains, material: Optional[str] = None, emin: float = 5., emax: float = 22.,
                  e_split: float = 10., tilt: float = 40., mu: Optional[Callable] = None,
                  intensity: str = 'integrated', min_spots: int = 6, reflections: str = 'strong', dictmaterials=None,
                  verbose: bool = True):
    """depth metrics of each grain at each map point, and per grain

    - completeness: nb of indexed spots / nb of spots expected for the orientation of the grain (reference matrix)
      in [emin, emax] on the detector; completeness_low / _high: spots below / above e_split (keV). Spots of a deep
      grain are absorbed, the low energy ones first: completeness_low / completeness_high decreases with the depth
      (low_energy_ratio), as the mean energy of the indexed spots (E_mean, hardening = E_mean - mean energy of the
      expected spots)
    - intensity: median of ln(I / kinematic factor) of the spots (spectral fit: b), ~ ln of the volume seen
    - spectral depth: fit_spectral_depth(): z (per grain), z_point (per grain and point)
    reflections: 'strong' (rock salt: all even hkl, see strong_reflections()) or 'all': spots used for the
    completeness (observed and expected) and the spectral depth

    Returns (points DataFrame per grain and image, grains DataFrame per grain, spectral fit dict)
    """
    import pandas as pd
    material = material or mg.key_material
    if mg.detector is None:
        raise ValueError('no detector parameters in the .fit files')
    # expected spots of each grain (reference orientation)
    expected = {}
    for g in range(mg.nb_grains):
        ex = expected_spots(mg.references[g], material, emin, emax, mg.detector, dictmaterials)
        if reflections == 'strong':
            ex = ex[strong_reflections(material, ex['h'], ex['k'], ex['l'])]
        expected[g] = (len(ex), int((ex['E'] < e_split).sum()), int((ex['E'] >= e_split).sum()),
                       float(ex['E'].mean()) if len(ex) else np.nan)
    sp = mg.spots[(mg.spots['E'] >= emin) & (mg.spots['E'] <= emax)]
    if reflections == 'strong':
        sp = sp[strong_reflections(material, sp['h'], sp['k'], sp['l'])]
    grp = sp.groupby(['grain', 'image'])
    pts = pd.DataFrame({'nb': grp.size(), 'nb_low': grp['E'].apply(lambda e: int((e < e_split).sum())),
                        'E_mean': grp['E'].mean()}).reset_index()
    pts['nb_high'] = pts['nb'] - pts['nb_low']
    ex = pd.DataFrame([(g, *v) for g, v in expected.items()],
                      columns=['grain', 'nb_expected', 'nb_expected_low', 'nb_expected_high', 'E_mean_expected'])
    pts = pts.merge(ex, on='grain')
    pts['completeness'] = pts['nb'] / pts['nb_expected'].clip(lower=1)
    pts['completeness_low'] = pts['nb_low'] / pts['nb_expected_low'].clip(lower=1)
    pts['completeness_high'] = pts['nb_high'] / pts['nb_expected_high'].clip(lower=1)
    pts['low_energy_ratio'] = pts['completeness_low'] / pts['completeness_high'].where(pts['completeness_high'] > 0)
    pts['hardening'] = pts['E_mean'] - pts['E_mean_expected']
    nrows, ncols = mg.mapdimension
    pts['row'], pts['col'] = pts['image'] // ncols, pts['image'] % ncols

    spectral = fit_spectral_depth(sp, material, tilt=tilt, mu=mu, intensity=intensity, min_spots=min_spots,
                                  reflections=reflections, verbose=verbose)
    pts = pts.merge(spectral['points'], on=['grain', 'image'], how='left')

    gr = pts.groupby('grain').agg(nb_points=('image', 'size'), completeness=('completeness', 'median'),
                                  completeness_low=('completeness_low', 'median'),
                                  completeness_high=('completeness_high', 'median'),
                                  low_energy_ratio=('low_energy_ratio', 'median'), hardening=('hardening', 'median'),
                                  intensity=('b', 'median'), nb_expected=('nb_expected', 'first'))
    gr = gr.join(spectral['grains'][['z', 'z_rel', 'z_point_median', 'z_point_q25', 'z_point_q75']])
    surv = survival_depth(mg, material, emin=emin, emax=emax, tilt=tilt, mu=mu, reflections=reflections,
                          dictmaterials=dictmaterials, verbose=verbose)
    gr = gr.join(surv.drop(columns=['nb_points']))
    spectral['survival'] = surv
    gr['cluster'] = [mg.grain_ids[g] for g in gr.index]
    gr = gr.sort_values('z_survival')
    gr['depth_rank'] = np.arange(len(gr))
    if verbose:
        cols = ['cluster', 'nb_points', 'z_survival', 'z_survival_err', 'z_rel', 'completeness', 'low_energy_ratio',
                'hardening', 'intensity']
        print(gr[cols].round(3).to_string())
    return pts, gr, spectral


def plot_depth_ranking(grains_table, figsize=(12, 4.5)):
    """left: grains sorted by survival depth (z_survival +- error, from the presence of the expected spots versus
    energy) and spectral depth (z_rel, from the intensities, relative); right: agreement of the two estimators
    (Spearman correlation in the title)"""
    from scipy.stats import spearmanr
    t = grains_table.sort_values('z_survival')
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    x = np.arange(len(t))
    ax0 = axes[0]
    ax0.errorbar(x, t['z_survival'], yerr=t['z_survival_err'], fmt='o', ms=4, color='C0',
                 label='survival depth (spots presence)')
    ax1 = ax0.twinx()
    ax1.plot(x, t['z_rel'], 's', ms=4, color='C3', alpha=0.7, label='spectral depth z_rel (intensities)')
    ax1.set_ylabel('spectral depth z_rel (micron)', color='C3')
    ax0.set_xticks(x)
    ax0.set_xticklabels([str(g) for g in t.index], fontsize=7)
    ax0.set_xlabel('grain (sorted by survival depth)')
    ax0.set_ylabel('survival depth (micron, rel.)', color='C0')
    ax0.invert_yaxis()
    ax1.invert_yaxis()
    ax0.legend(loc='lower left', fontsize=8)
    ax1.legend(loc='lower right', fontsize=8)
    ax0.set_title('grains sorted by depth (top: shallow)')
    a = axes[1]
    sc = a.scatter(t['z_survival'], t['z_rel'], c=t['hardening'] if 'hardening' in t else None, cmap='plasma',
                   s=15 + 0.05 * t['nb_points'])
    for g, r in t.iterrows():
        a.annotate(str(g), (r['z_survival'], r['z_rel']), fontsize=7)
    if 'hardening' in t:
        fig.colorbar(sc, ax=a, label='hardening (keV)')
    rho = spearmanr(t['z_survival'], t['z_rel'], nan_policy='omit')[0]
    a.set_xlabel('survival depth (micron)')
    a.set_ylabel('spectral depth z_rel (micron)')
    a.set_title(f'agreement of the two estimators: Spearman {rho:+.2f}')
    fig.tight_layout()
    return fig, axes


def plot_point_depth_maps(mg: MapGrains, points, grains: Optional[List[int]] = None, column: str = 'z_point',
                          nb_cols: int = 5, vmin=None, vmax=None, figsize_panel=2.8, origin='lower', cmap='viridis_r'):
    """maps of a depth metric (column of the points table of depth_metrics()) of each grain"""
    nrows, ncols = mg.mapdimension
    grains = list(range(mg.nb_grains)) if grains is None else grains
    vals = points[column].to_numpy(float)
    vmin = np.nanpercentile(vals, 3) if vmin is None else vmin
    vmax = np.nanpercentile(vals, 97) if vmax is None else vmax
    nfig = int(np.ceil(len(grains) / nb_cols))
    fig, axes = plt.subplots(nfig, nb_cols, figsize=(figsize_panel * nb_cols, figsize_panel * nfig), squeeze=False)
    im = None
    for ax, g in zip(axes.flat, grains):
        m = np.full(nrows * ncols, np.nan)
        sel = points[points['grain'] == g]
        m[sel['image'].to_numpy(int)] = sel[column].to_numpy(float)
        im = ax.imshow(m.reshape(nrows, ncols), cmap=cmap, vmin=vmin, vmax=vmax, origin=origin,
                       interpolation='nearest')
        ax.set_title(f'grain {g}: median {np.nanmedian(sel[column]):.3g}', fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[len(grains):]:
        ax.axis('off')
    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label=column)
    return fig, axes


# =====================================================================================================================
# 4. 3D STACKING: capped Laguerre tessellation fitted to the oblique projections (footprints) of the grains
# =====================================================================================================================
@dataclass
class StackingGeometry:
    """geometry of the map and of the beam

    nrows, ncols: map dimensions (slow axis, fast axis); step_slow, step_fast: steps (micron)
    tilt: angle (deg) between the incident beam and the sample surface (BM32: 40)
    beam_axis: map axis along the projection of the beam on the surface: 'slow' (rows) or 'fast' (cols)
    beam_sign: +1 if the beam goes toward increasing indices of this axis (downstream), else -1
    depth_max: depth (micron, normal to the surface) of the reconstructed volume (beyond: grains not seen)
    In the volume, u is along the projection of the beam (downstream > 0), v the other map axis, z the depth:
    a point (u, v, z) is crossed by the beam entering the surface at u - z / tan(tilt)
    """
    nrows: int
    ncols: int
    step_slow: float = 1.
    step_fast: float = 1.
    tilt: float = 40.
    beam_axis: str = 'slow'
    beam_sign: int = 1
    depth_max: float = 60.

    @property
    def nu(self) -> int:
        """number of map points along u, the projection of the beam on the surface"""
        return self.nrows if self.beam_axis == 'slow' else self.ncols

    @property
    def nv(self) -> int:
        """number of map points along v, the map axis normal to the beam projection"""
        return self.ncols if self.beam_axis == 'slow' else self.nrows

    @property
    def step_u(self) -> float:
        """map step (micron) along u, the projection of the beam on the surface"""
        return self.step_slow if self.beam_axis == 'slow' else self.step_fast

    @property
    def step_v(self) -> float:
        """map step (micron) along v, the map axis normal to the beam projection"""
        return self.step_fast if self.beam_axis == 'slow' else self.step_slow

    @property
    def dz(self) -> float:
        """voxel size along the depth: 1 voxel deeper = seen 1 map step upstream"""
        return self.step_u * np.tan(self.tilt * DEG)

    @property
    def nz(self) -> int:
        """number of depth layers of the volume: depth_max / dz, at least 1"""
        return max(1, int(np.ceil(self.depth_max / self.dz)))

    def to_uv(self, a: np.ndarray) -> np.ndarray:
        """map array (nrows, ncols, ...) -> (nu, nv, ...) with u downstream"""
        a = np.asarray(a)
        if self.beam_axis == 'fast':
            a = np.swapaxes(a, 0, 1)
        return a[::-1] if self.beam_sign < 0 else a

    def to_map(self, a: np.ndarray) -> np.ndarray:
        """(nu, nv, ...) -> map array (nrows, ncols, ...)"""
        a = np.asarray(a)
        if self.beam_sign < 0:
            a = a[::-1]
        return np.swapaxes(a, 0, 1) if self.beam_axis == 'fast' else a

    def map_uv(self, row, col) -> Tuple[np.ndarray, np.ndarray]:
        """map indices -> (u, v) in micron (u along the beam projection, downstream > 0)"""
        row, col = np.asarray(row, dtype=float), np.asarray(col, dtype=float)
        iu, iv = (row, col) if self.beam_axis == 'slow' else (col, row)
        if self.beam_sign < 0:
            iu = self.nu - 1 - iu
        return iu * self.step_u, iv * self.step_v


def estimate_beam_sign(mg: MapGrains, grains_depth, min_overlap: int = 10, verbose: bool = True) -> dict:
    """check of the beam direction on the map: for pairs of grains seen at the same points (stacked along the beam),
    the deeper grain is seen upstream: the shift of the centroids of the two footprints along the beam axis should
    be correlated with the difference of their spectral depths (slope -1 / tan(tilt) in micron/micron).
    Correlations for the 2 map axes: the beam axis has the largest |correlation|, its sign gives beam_sign
    grains_depth: grains table of depth_metrics() (column z)"""
    masks = mg.masks()
    nrows, ncols = mg.mapdimension
    rr, cc = np.mgrid[0:nrows, 0:ncols]
    z = grains_depth['z']
    rows = []
    for a in range(len(masks)):
        for b in range(a + 1, len(masks)):
            if a not in z.index or b not in z.index:
                continue
            both = masks[a] & masks[b]
            if both.sum() < min_overlap:
                continue
            # centroids on the lines crossing the overlap only (same lateral range)
            ca_r, cb_r = rr[masks[a] & np.isin(cc, cc[both])].mean(), rr[masks[b] & np.isin(cc, cc[both])].mean()
            ca_c, cb_c = cc[masks[a] & np.isin(rr, rr[both])].mean(), cc[masks[b] & np.isin(rr, rr[both])].mean()
            rows.append((a, b, z[b] - z[a], cb_r - ca_r, cb_c - ca_c, both.sum()))
    if not rows:
        return {'pairs': 0}
    arr = np.array(rows, dtype=float)
    w = np.sqrt(arr[:, 5])

    def wcorr(x, y):
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        return np.sum(w * (x - mx) * (y - my)) / np.sqrt(np.sum(w * (x - mx) ** 2) * np.sum(w * (y - my) ** 2))
    corr_slow, corr_fast = wcorr(arr[:, 2], arr[:, 3]), wcorr(arr[:, 2], arr[:, 4])
    axis = 'slow' if abs(corr_slow) >= abs(corr_fast) else 'fast'
    corr = corr_slow if axis == 'slow' else corr_fast
    # deeper (dz > 0) -> upstream (smaller u): negative correlation with the index if beam_sign = +1
    sign = 1 if corr < 0 else -1
    out = {'pairs': len(arr), 'corr_slow': float(corr_slow), 'corr_fast': float(corr_fast), 'beam_axis': axis,
           'beam_sign': sign, 'table': arr}
    if verbose:
        print(f'{len(arr)} pairs of stacked grains: correlation (depth difference, footprint shift) slow axis '
              f'{corr_slow:+.2f}, fast axis {corr_fast:+.2f} -> suggested beam_axis={axis!r}, beam_sign={sign:+d} '
              f'(|correlation| < 0.3: not significant, keep the known geometry)')
    return out


def pairs_depth_table(mg: MapGrains, grains_depth=None, points=None, min_overlap: int = 5):
    """pairs of grains seen at the same map points (stacked along the beam): nb of common points, and which one is
    above: from the per grain spectral depths (z), and the fraction of the common points where its point depth
    (z_point) is the smallest"""
    import pandas as pd
    masks = mg.masks()
    out = []
    zp = None
    if points is not None:
        zp = points.pivot_table(index='image', columns='grain', values='z_point')
    for a in range(len(masks)):
        for b in range(a + 1, len(masks)):
            both = masks[a] & masks[b]
            n = int(both.sum())
            if n < min_overlap:
                continue
            d = {'A': a, 'B': b, 'common points': n}
            if grains_depth is not None and a in grains_depth.index and b in grains_depth.index:
                d['zB - zA'] = round(float(grains_depth.at[b, 'z'] - grains_depth.at[a, 'z']), 2)
            if zp is not None and a in zp.columns and b in zp.columns:
                imgs = np.flatnonzero(both.ravel())
                sub = zp.reindex(imgs)[[a, b]].dropna()
                if len(sub):
                    d['A above B (points)'] = round(float((sub[a] < sub[b]).mean()), 2)
            out.append(d)
    return pd.DataFrame(out)


@dataclass
class Stacking3D:
    """3D reconstruction (see fit_stacking())

    geometry: StackingGeometry; labels: (nu + nz, nv, nz) grain of each voxel (-1: unknown, i.e. grain not indexed,
    other phase, or beyond the volume of a grain); seeds: DataFrame per grain (u, v, z, w, R: center (micron), power
    weight, cap radius) with the results (z_top, z_bottom, z_mean, thickness, volume, IoU of the projection);
    observed: (nb grains, nu, nv) footprints used for the fit; predicted: projections of the 3D grains
    """
    geometry: StackingGeometry
    labels: np.ndarray
    seeds: Any
    observed: np.ndarray
    predicted: np.ndarray
    loss_history: List[float] = field(default_factory=list)

    def voxel_coordinates(self):
        """(u, v, z) of the voxels centers (micron): u index of a voxel = map u index of its beam entry + iz"""
        g = self.geometry
        iu, iv, iz = np.meshgrid(np.arange(g.nu + g.nz), np.arange(g.nv), np.arange(g.nz), indexing='ij')
        return iu * g.step_u, iv * g.step_v, (iz + 0.5) * g.dz

    def stack_at(self, row: int, col: int):
        """grains crossed by the beam entering the surface at map point (row, col), ordered along the depth:
        list of (grain, z_in, z_out) (micron, normal to the surface)"""
        g = self.geometry
        iu, iv = g.map_uv(row, col)
        iu, iv = int(round(iu / g.step_u)), int(round(iv / g.step_v))
        out = []
        current, z_in = None, 0.
        for iz in range(g.nz):
            lab = int(self.labels[iu + iz, iv, iz])
            if lab != current:
                if current is not None and current >= 0:
                    out.append((current, z_in, iz * g.dz))
                current, z_in = lab, iz * g.dz
        if current is not None and current >= 0:
            out.append((current, z_in, g.nz * g.dz))
        return out

    def stacking_table(self):
        """DataFrame: for each map point and each grain crossed by the beam, its order along the depth and its
        depth interval (z_in, z_out, micron)"""
        import pandas as pd
        g = self.geometry
        rows = []
        for r in range(g.nrows):
            for c in range(g.ncols):
                for k, (grain, z_in, z_out) in enumerate(self.stack_at(r, c)):
                    rows.append({'image': r * g.ncols + c, 'row': r, 'col': c, 'order': k, 'grain': grain,
                                 'z_in': z_in, 'z_out': z_out})
        return pd.DataFrame(rows)

    def top_grain_map(self) -> np.ndarray:
        """grain at the surface (first grain crossed by the beam) at each map point (-1: unknown)"""
        g = self.geometry
        top = self.labels[np.arange(g.nu), :, 0]   # iz = 0: voxel u index = map u index
        return g.to_map(top)

    def depth_slice(self, z: float) -> np.ndarray:
        """grains at depth z (micron): array (nu + nz, nv), u index of the voxels (0: map u = -nz)"""
        g = self.geometry
        iz = int(np.clip(z / g.dz, 0, g.nz - 1))
        return self.labels[:, :, iz]


def _project(labels: np.ndarray, nb: int, nu: int, nv: int, nz: int) -> Tuple[np.ndarray, np.ndarray]:
    """projections along the beam: presence (nb, nu, nv) and nb of voxels (path length) of each grain"""
    iu = np.arange(nu)[:, None, None]
    iz = np.arange(nz)[None, None, :]
    iv = np.arange(nv)[None, :, None]
    lab = labels[iu + iz, iv, iz]                    # (nu, nv, nz): voxels crossed by the beam entering at iu, iv
    flat = lab.reshape(nu * nv, nz)
    counts = np.zeros((nb + 1, nu * nv), dtype=np.int32)
    idx = np.where(flat >= 0, flat, nb)
    np.add.at(counts, (idx.ravel(), np.repeat(np.arange(nu * nv), nz)), 1)
    counts = counts[:nb].reshape(nb, nu, nv)
    return counts > 0, counts


class _Model:
    """forward model of the capped Laguerre tessellation"""

    def __init__(self, geometry: StackingGeometry, observed: np.ndarray, weights=None):
        g = self.g = geometry
        self.observed = observed.astype(bool)
        self.nb = len(observed)
        iu, iv, iz = np.meshgrid(np.arange(g.nu + g.nz), np.arange(g.nv), np.arange(g.nz), indexing='ij')
        # physical coordinates of the voxels: u of a voxel = u of its beam entry + z / tan(tilt)
        self.U = ((iu - 0.) * g.step_u).astype(np.float32).ravel()
        self.V = (iv * g.step_v).astype(np.float32).ravel()
        self.Z = ((iz + 0.5) * g.dz).astype(np.float32).ravel()
        self.shape = iu.shape
        self.weights = np.ones(self.nb) if weights is None else np.asarray(weights, float)
        self.D = np.empty((self.nb, self.U.size), dtype=np.float32)

    def cell_distance(self, p) -> np.ndarray:
        u, v, z, w, R = p
        d2 = (self.U - u) ** 2 + (self.V - v) ** 2 + (self.Z - z) ** 2
        return np.where(d2 <= R * R, d2 - w, np.inf).astype(np.float32)

    def set_all(self, params):
        for k, p in enumerate(params):
            self.D[k] = self.cell_distance(p)

    def labels(self, D=None) -> np.ndarray:
        D = self.D if D is None else D
        lab = np.argmin(D, axis=0)
        lab = np.where(np.isfinite(D[lab, np.arange(D.shape[1])]), lab, -1)
        return lab.reshape(self.shape)

    def loss(self, labels, params, z_target=None, z_sigma=None, lam_depth=1.):
        g = self.g
        pred, counts = _project(labels, self.nb, g.nu, g.nv, g.nz)
        inter = (pred & self.observed).sum(axis=(1, 2))
        union = (pred | self.observed).sum(axis=(1, 2))
        iou = inter / np.maximum(union, 1)
        loss = float(np.sum(self.weights * (1 - iou)) / np.sum(self.weights))
        zmean = None
        if z_target is not None:
            lab = labels.ravel()
            cnt = np.bincount(lab[lab >= 0], minlength=self.nb)
            zsum = np.bincount(lab[lab >= 0], weights=self.Z[lab >= 0], minlength=self.nb)
            zmean = np.where(cnt > 0, zsum / np.maximum(cnt, 1), np.nan)
            ok = np.isfinite(zmean) & np.isfinite(z_target)
            if ok.sum() > 1:
                d = zmean[ok] - z_target[ok]
                d = d - np.average(d, weights=self.weights[ok])   # free common offset (relative depths)
                sig = z_sigma[ok] if z_sigma is not None else np.ones(ok.sum())
                loss += lam_depth * float(np.sum(self.weights[ok] * (d / sig) ** 2) / np.sum(self.weights[ok])) * 0.01
            loss += 0.5 * float(np.sum(cnt[self.weights > 0] == 0)) / self.nb   # grain lost
        return loss, iou, pred, zmean


def _initial_seeds(geometry: StackingGeometry, observed: np.ndarray, z_init: np.ndarray):
    """seed of each grain from its footprint: v = centroid, u = centroid + z / tan(tilt), radius from the width of
    the footprint across the beam, power weight = radius^2"""
    g = geometry
    params = []
    for k, F in enumerate(observed):
        iu, iv = np.nonzero(F)
        if not len(iu):
            params.append([0., 0., 0., 0., 0.])
            continue
        width_v = (np.ptp(iv) + 1) * g.step_v
        width_u = (np.ptp(iu) + 1) * g.step_u * np.sin(g.tilt * DEG)   # footprint along u ~ D / sin(tilt)
        R = 0.5 * max(np.sqrt(width_v * width_u), g.step_v)
        z = float(np.clip(z_init[k] if np.isfinite(z_init[k]) else R, 0.5 * g.dz, g.depth_max))
        u = iu.mean() * g.step_u + z / np.tan(g.tilt * DEG)
        params.append([u, iv.mean() * g.step_v, z, R * R, 1.3 * R])
    return np.array(params, dtype=float)


def fit_stacking(observed_masks: np.ndarray, geometry: StackingGeometry, z_rel: Optional[np.ndarray] = None,
                 z_sigma: Optional[np.ndarray] = None, lam_depth: float = 1., n_sweeps: int = 25,
                 steps: Optional[Sequence[float]] = None, weights=None, seed: int = 0, verbose: bool = True,
                 init: Optional[np.ndarray] = None) -> Stacking3D:
    """3D grains (convex) whose projections along the inclined beam fit the 2D footprints

    observed_masks: (nb grains, nrows, ncols) footprints (MapGrains.masks(), or envelopes of the grains)
    geometry: StackingGeometry (beam axis and direction, tilt, steps, depth of the volume)
    z_rel: relative depths (micron) of the grains (spectral depth z of depth_metrics(), NaN: unknown) and z_sigma
        their uncertainties (micron, default 5): the mean depths of the 3D grains are pulled toward them (common
        offset free), weight lam_depth. None: footprints only (depth order from the shifts of the footprints only)
    Each grain = cell of a power (Laguerre) diagram (center u, v, z, weight w) intersected with a ball of radius R:
    convex. Coordinate descent on (u, v, z, w, R) of each grain, with decreasing steps (micron), n_sweeps sweeps,
    loss = mean (1 - IoU) of the projections and footprints (weights: default sqrt(area)) + depth term

    Returns Stacking3D
    """
    import pandas as pd
    g = geometry
    obs = np.array([g.to_uv(m) for m in observed_masks], dtype=bool)
    nb = len(obs)
    weights = np.sqrt(obs.sum(axis=(1, 2))) if weights is None else np.asarray(weights, float)
    model = _Model(g, obs, weights)
    zt = None if z_rel is None else np.asarray(z_rel, dtype=float)
    zs = None if zt is None else (np.full(nb, 5.) if z_sigma is None else np.asarray(z_sigma, dtype=float))
    z_init = np.full(nb, np.nan) if zt is None else zt - np.nanmin(zt) + 0.5 * g.depth_max / 4
    params = _initial_seeds(g, obs, z_init) if init is None else np.array(init, dtype=float)
    model.set_all(params)
    labels = model.labels()
    loss, iou, pred, _ = model.loss(labels, params, zt, zs, lam_depth)
    history = [loss]
    base = max(g.step_u, g.step_v)
    steps = list(steps) if steps is not None else [4 * base, 2 * base, base, 0.5 * base]
    rng = np.random.default_rng(seed)
    t0 = time.time()
    sweep = 0
    for step in steps:
        for _ in range(max(1, n_sweeps // len(steps))):
            sweep += 1
            improved = 0
            for k in rng.permutation(nb):
                if weights[k] <= 0:
                    continue
                for j in rng.permutation(5):
                    for sgn in (1, -1):
                        trial = params[k].copy()
                        if j == 3:   # power weight: step in R^2 units
                            trial[3] += sgn * 2 * step * max(np.sqrt(max(trial[3], 1.)), step)
                        else:
                            trial[j] += sgn * step
                        trial[2] = np.clip(trial[2], 0., g.depth_max * 1.2)
                        trial[4] = max(trial[4], 0.5 * g.step_v)
                        old = model.D[k].copy()
                        model.D[k] = model.cell_distance(trial)
                        lab_t = model.labels()
                        loss_t, iou_t, pred_t, _ = model.loss(lab_t, trial, zt, zs, lam_depth)
                        if loss_t < loss - 1e-6:
                            params[k], loss, labels, iou, pred = trial, loss_t, lab_t, iou_t, pred_t
                            improved += 1
                            break
                        model.D[k] = old
            history.append(loss)
            if verbose:
                print(f'sweep {sweep:3d} step {step:5.2f} um: loss {loss:.4f}, mean IoU {np.mean(iou):.3f}, '
                      f'{improved} moves, {time.time() - t0:.0f} s', flush=True)
            if not improved:
                break

    # results per grain
    lab = labels
    _, counts = _project(lab, nb, g.nu, g.nv, g.nz)
    rows = []
    flat = lab.ravel()
    for k in range(nb):
        sel = flat == k
        zz = model.Z[sel]
        nvox = int(sel.sum())
        vol = nvox * g.step_u * g.step_v * g.dz
        rows.append({'grain': k, 'u': params[k, 0], 'v': params[k, 1], 'z': params[k, 2], 'w': params[k, 3],
                     'R': params[k, 4], 'z_top': float(zz.min() - g.dz / 2) if nvox else np.nan,
                     'z_bottom': float(zz.max() + g.dz / 2) if nvox else np.nan,
                     'z_mean': float(zz.mean()) if nvox else np.nan,
                     'thickness': float(zz.max() - zz.min() + g.dz) if nvox else 0.,
                     'volume': vol, 'equivalent_diameter': (6 * vol / np.pi) ** (1 / 3),
                     'IoU': float(iou[k]), 'footprint': int(obs[k].sum()), 'projection': int(pred[k].sum()),
                     'z_target': np.nan if zt is None else zt[k]})
    seeds = pd.DataFrame(rows).set_index('grain')
    seeds['depth_rank'] = seeds['z_mean'].rank(method='first').astype('Int64') - 1
    pred_map = np.array([g.to_map(p) for p in pred])
    st = Stacking3D(geometry=g, labels=lab, seeds=seeds, observed=np.asarray(observed_masks, bool),
                    predicted=pred_map, loss_history=history)
    if verbose:
        print(seeds[['z_top', 'z_mean', 'z_bottom', 'thickness', 'equivalent_diameter', 'IoU', 'depth_rank']]
              .round(2).to_string())
    return st


def synthetic_stacking(geometry: StackingGeometry, nb_grains: int = 12, seed: int = 1, radius=(8., 20.),
                       fill: float = 0.85):
    """synthetic microstructure (capped Laguerre cells with random seeds) to test fit_stacking(): returns
    (true Stacking3D-like dict: params, labels, masks (nb, nrows, ncols), z_mean)"""
    g = geometry
    rng = np.random.default_rng(seed)
    obs_dummy = np.zeros((nb_grains, g.nu, g.nv), dtype=bool)
    model = _Model(g, obs_dummy)
    L_u = (g.nu + g.nz) * g.step_u
    params = []
    for _ in range(nb_grains):
        R = rng.uniform(*radius)
        params.append([rng.uniform(0, L_u), rng.uniform(0, g.nv * g.step_v), rng.uniform(0.2, 1.) * g.depth_max,
                       R * R, R / fill])
    params = np.array(params)
    model.set_all(params)
    labels = model.labels()
    pred, _ = _project(labels, nb_grains, g.nu, g.nv, g.nz)
    flat = labels.ravel()
    zmean = np.array([model.Z[flat == k].mean() if np.any(flat == k) else np.nan for k in range(nb_grains)])
    masks = np.array([g.to_map(p) for p in pred])
    return {'params': params, 'labels': labels, 'masks': masks, 'z_mean': zmean}


# ---------------------------------------------------------------------------------------------------------------------
#  plots of the 3D stacking
# ---------------------------------------------------------------------------------------------------------------------
def plot_footprints_fit(st: Stacking3D, grains: Optional[List[int]] = None, nb_cols: int = 5, figsize_panel=2.6,
                        origin='lower'):
    """each grain: observed footprint (gray) and projection of the 3D grain (outline), IoU"""
    nb = len(st.observed)
    grains = list(range(nb)) if grains is None else grains
    colors = _grain_colors(nb)
    nfig = int(np.ceil(len(grains) / nb_cols))
    fig, axes = plt.subplots(nfig, nb_cols, figsize=(figsize_panel * nb_cols, figsize_panel * nfig), squeeze=False)
    for ax, k in zip(axes.flat, grains):
        ax.imshow(st.observed[k], cmap=ListedColormap(['white', '0.75']), origin=origin, interpolation='nearest')
        if st.predicted[k].any():
            OC._draw_envelope(ax, st.predicted[k], colors[k], linewidth=1.5)
        r = st.seeds.loc[k]
        ax.set_title(f"{k}: IoU {r['IoU']:.2f}, z {r['z_top']:.0f}-{r['z_bottom']:.0f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[len(grains):]:
        ax.axis('off')
    fig.suptitle('footprints (gray) and projections of the 3D grains (lines)', fontsize=10)
    fig.tight_layout()
    return fig, axes


def plot_depth_slices(st: Stacking3D, depths: Optional[Sequence[float]] = None, nb_cols: int = 4,
                      figsize_panel=3.2, show_map_frame: bool = True):
    """horizontal sections of the 3D grains at several depths (u: along the beam, downstream to the right; the
    dashed frame is the region whose beam entries are in the map)"""
    g = st.geometry
    depths = list(depths) if depths is not None else list(np.linspace(0, g.nz * g.dz * 0.9, 8))
    nb = len(st.observed)
    cmap = OC._cluster_colormap(nb)
    cmap.set_bad('white')
    nfig = int(np.ceil(len(depths) / nb_cols))
    fig, axes = plt.subplots(nfig, nb_cols, figsize=(figsize_panel * nb_cols * 1.2, figsize_panel * nfig),
                             squeeze=False)
    for ax, z in zip(axes.flat, depths):
        sl = st.depth_slice(z)
        iz = int(np.clip(z / g.dz, 0, g.nz - 1))
        extent = (-0.5 * g.step_v, (g.nv - 0.5) * g.step_v, -0.5 * g.step_u, (g.nu + g.nz - 0.5) * g.step_u)
        ax.imshow(np.ma.masked_less(sl, 0), cmap=cmap, vmin=-0.5, vmax=nb - 0.5, origin='lower',
                  interpolation='nearest', extent=extent, aspect='equal')
        if show_map_frame:   # voxels at this depth crossed by beams entering inside the map
            ax.add_patch(plt.Rectangle((-0.5 * g.step_v, (iz - 0.5) * g.step_u), g.nv * g.step_v, g.nu * g.step_u,
                                       fill=False, ls='--', color='k', lw=0.8))
        ax.set_title(f'depth {iz * g.dz:.1f}-{(iz + 1) * g.dz:.1f} um', fontsize=8)
        ax.set_xlabel('v (um)', fontsize=7)
        ax.set_ylabel('u (um, along beam)', fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(depths):]:
        ax.axis('off')
    fig.tight_layout()
    return fig, axes


def plot_vertical_section(st: Stacking3D, v_index: Optional[int] = None, ax=None, figsize=(11, 4),
                          beam_every: int = 5):
    """section of the 3D grains in the plane of incidence (u, depth) at the map line v_index (index along the
    map axis perpendicular to the beam), with some beam paths (gray lines, entry points every beam_every steps)"""
    g = st.geometry
    v_index = g.nv // 2 if v_index is None else v_index
    sec = st.labels[:, v_index, :].T     # (nz, nu + nz)
    nb = len(st.observed)
    cmap = OC._cluster_colormap(nb)
    cmap.set_bad('white')
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    extent = (-0.5 * g.step_u, (g.nu + g.nz - 0.5) * g.step_u, g.nz * g.dz, 0)
    ax.imshow(np.ma.masked_less(sec, 0), cmap=cmap, vmin=-0.5, vmax=nb - 0.5, extent=extent, aspect='equal',
              interpolation='nearest')
    for k in np.unique(sec[sec >= 0]):
        zz, uu = np.nonzero(sec == k)
        ax.text(uu.mean() * g.step_u, (zz.mean() + 0.5) * g.dz, str(k), fontsize=8, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.1', fc='white', alpha=0.6, lw=0))
    zmax = g.nz * g.dz
    for iu in range(0, g.nu, beam_every):
        u0 = iu * g.step_u
        ax.plot([u0, u0 + zmax / np.tan(g.tilt * DEG)], [0, zmax], color='0.3', lw=0.6, alpha=0.6)
    ax.axhline(0, color='k', lw=1)
    ax.set_xlabel('u (micron, along the projection of the beam, downstream ->)')
    ax.set_ylabel('depth (micron)')
    ax.set_title(f'section in the plane of incidence at map line v = {v_index} (gray: beam paths)')
    return fig, ax


def plot_3d(st: Stacking3D, grains: Optional[List[int]] = None, ax=None, figsize=(9, 8), alpha: float = 0.35,
            elev: float = 25, azim: float = -60):
    """3D view of the grains (convex hulls of their voxels), depth downward"""
    from scipy.spatial import ConvexHull, QhullError
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    g = st.geometry
    nb = len(st.observed)
    grains = list(range(nb)) if grains is None else grains
    colors = _grain_colors(nb)
    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
    else:
        fig = ax.figure
    iu, iv, iz = np.nonzero(st.labels >= 0)
    lab = st.labels[iu, iv, iz]
    for k in grains:
        sel = lab == k
        if sel.sum() < 4:
            continue
        pts = np.column_stack([iu[sel] * g.step_u, iv[sel] * g.step_v, -(iz[sel] + 0.5) * g.dz])
        try:
            hull = ConvexHull(pts)
        except QhullError:
            continue
        ax.add_collection3d(Poly3DCollection(pts[hull.simplices], facecolor=colors[k], edgecolor='none', alpha=alpha))
        c = pts.mean(axis=0)
        ax.text(*c, str(k), fontsize=8)
    ax.set_xlim(0, (g.nu + g.nz) * g.step_u)
    ax.set_ylim(0, g.nv * g.step_v)
    ax.set_zlim(-g.nz * g.dz, 0)
    ax.set_xlabel('u (um, beam)')
    ax.set_ylabel('v (um)')
    ax.set_zlabel('-depth (um)')
    ax.view_init(elev=elev, azim=azim)
    try:
        ax.set_box_aspect(((g.nu + g.nz) * g.step_u, g.nv * g.step_v, g.nz * g.dz))
    except AttributeError:
        pass
    ax.set_title('3D grains (convex hulls)')
    return fig, ax


def save_stacking(st: Stacking3D, folder: Union[str, Path]) -> Path:
    """save a Stacking3D in folder: voxels (labels.npz with the geometry), grains (seeds.csv), stacking along the beam
    at each map point (stacking_table.csv)"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / 'labels.npz', labels=st.labels, observed=st.observed, predicted=st.predicted,
                        geometry=np.array([dataclasses.asdict(st.geometry)], dtype=object))
    st.seeds.to_csv(folder / 'seeds.csv')
    st.stacking_table().to_csv(folder / 'stacking_table.csv', index=False)
    print(f'3D stacking saved in {folder}')
    return folder
