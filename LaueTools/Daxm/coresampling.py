"""Core samplings and 2D maps of the same sample: DAXM wire scans at chosen points (series of single wire scans on
the apparent centre of grains of a 2D map, or a grid of wire scans) and the 2D maps of Laue patterns that cover them.

Same frame for everything: the sample motors xech, yech (microns). xps, yps (piezo motors of the BM32 sample stage)
move with xech, yech: xech - xps and yech - yps are constant, read in the positioners of each scan.

A map pixel and a DAXM wire scan at the same (xech, yech) see the same core of the sample along the inclined beam: the
Laue pattern of the pixel is the sum over the depth of the patterns of the DAXM layers of the core (each attenuated by
the material above it). So:

- the grains of a map pixel are found at some depth of the core (match_cores_to_map(), map_grain_depths());
- the orientations of the map grains around a point are good starting UB matrices for the depth layers (or the voxel
  slices of a reconstruction) of the core: cores_from_map() (weak deep layers indexed with few spots);
- the orientations of the DAXM grains of a core are good starting UB matrices for the map pixels around the point:
  map_from_cores() gives the footprint of each buried grain in the map (pixels whose pattern contains it).

Representations of core samplings: plot_core_logs() (drill-core log: one column per point, depth downwards, a bar per
grain observation coloured by orientation or by a quantity), plot_cores_on_map() (points on the map, coloured by the
orientation of their dominant grain, trace of the core along the beam), plot_core_profiles() (quantities vs depth at a
point, with the values of the map pixel), plot_footprints() (map pixels containing each DAXM grain of a point),
core_summary() (one line per point: Cr coating, Zr grains, match with the map).

Tables (pandas DataFrame):
- points: one line per core (dataset, position, label, xech_um, yech_um), see point_table()
- obs: one line per grain observed in a depth layer of a core (Daxm/grains3d.observations_from_fitfiles(), with
  material, depth, depth_min, depth_max, nb_spots, pixdev, UB, strains, lattice parameters ...), see add_positions()
- map_grains: one line per grain of a map pixel (image, material, g, nb_spots, pixdev, UB ...), see read_map_grains()
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

TILT = 40.              # deg, angle between the incident beam and the sample surface
MOTOR_PAIRS = (('xech', 'xps'), ('yech', 'yps'))   # (reference motor, alias moving with it) for the X and Y axes
POINT_LABEL_PATTERNS = ((r'daxm_(\d+)_grain_(\d+)', 's{0}g{1}'), (r'grain_(\d+)', 'g{0}'),
                        (r'row_col_(\d+)_(\d+)', 'r{0}c{1}'))


def check_output(path: Union[str, Path]) -> Path:
    """results are never written in RAW_DATA (beamline archive: images only read): error if path is in RAW_DATA;
    write in the mirrored PROCESSED_DATA folder"""
    path = Path(path)
    if 'RAW_DATA' in path.resolve().parts or 'RAW_DATA' in path.parts:
        raise PermissionError(f'{path}: results are written in PROCESSED_DATA, never in RAW_DATA')
    return path


# --------------------------------------------------------------------------------------
#  POSITIONS (xech, yech in microns)
# --------------------------------------------------------------------------------------
def scan_key(image_folder: Union[str, Path]) -> str:
    """name of the scan in the BLISS hdf5 file of a dataset from its image folder: .../scan0006 -> '6.1'"""
    match = re.search(r'scan(\d+)$', Path(str(image_folder).rstrip('/')).name)
    if not match:
        raise ValueError(f'no scanXXXX in the image folder {image_folder}')
    return f'{int(match.group(1))}.1'


def _value(dataset) -> float:
    return float(np.ravel(dataset[()])[0])


def frame_positions(hdf5_file: Union[str, Path], key: str):
    """position (microns) of the sample motors xech, yech at each frame of a scan (pandas DataFrame: frame, xech_um,
    yech_um): measured channels xech / yech of the scan (amesh), else xps / yps + (xech - xps) of the positioners at
    the start of the scan (fscan2d), else the start position (motor not scanned)"""
    import h5py
    import pandas as pd
    with h5py.File(hdf5_file, 'r', locking=False) as h:
        group = h[key]
        measurement = group['measurement']
        instrument = group['instrument']
        start = instrument['positioners_start'] if 'positioners_start' in instrument else instrument['positioners']
        columns = {}
        for ref, alias in MOTOR_PAIRS:
            if ref in measurement:
                columns[ref] = np.asarray(measurement[ref][()], dtype=float)
            elif alias in measurement:
                columns[ref] = np.asarray(measurement[alias][()], dtype=float) + _value(start[ref]) - _value(start[alias])
            else:
                columns[ref] = None
        n = max((len(v) for v in columns.values() if v is not None), default=1)
        for ref, _ in MOTOR_PAIRS:
            if columns[ref] is None:
                columns[ref] = np.full(n, _value(start[ref]))
        n = min(len(v) for v in columns.values())
    return pd.DataFrame({'frame': np.arange(n), 'xech_um': columns['xech'][:n] * 1000.,
                         'yech_um': columns['yech'][:n] * 1000.})


def start_position(hdf5_file: Union[str, Path], key: Optional[str] = None) -> Tuple[float, float]:
    """(xech, yech) in microns at the start of a scan (key None: the first scan of the file)"""
    import h5py
    with h5py.File(hdf5_file, 'r', locking=False) as h:
        if key is None:
            key = sorted(h.keys(), key=lambda k: float(k) if re.match(r'^\d+(\.\d+)?$', k) else 1e9)[0]
        instrument = h[key]['instrument']
        start = instrument['positioners_start'] if 'positioners_start' in instrument else instrument['positioners']
        return _value(start['xech']) * 1000., _value(start['yech']) * 1000.


class MapGrid:
    """positions (xech, yech, microns) of the images of a 2D map and their arrangement in a 2D array for plots

    images: index i = slow * nfast + fast (BLISS order); position of each image recorded in the hdf5 file
    (frame_positions()); array of the plots: rows along yech, columns along xech (origin lower: yech upwards)
    """

    def __init__(self, positions, mapdims: Sequence[int], name: str = ''):
        from scipy.spatial import cKDTree
        nfast, nslow = int(mapdims[0]), int(mapdims[1])
        n = min(len(positions), nfast * nslow)
        self.name = name
        self.nfast, self.nslow, self.nb_images = nfast, nslow, n
        self.x = np.asarray(positions['xech_um'], dtype=float)[:n]
        self.y = np.asarray(positions['yech_um'], dtype=float)[:n]
        fast, slow = np.arange(n) % nfast, np.arange(n) // nfast
        line = slice(0, min(nfast, n))
        x_fast = np.ptp(self.x[line]) >= np.ptp(self.y[line])   # fast motor along xech?
        ix, iy = (fast, slow) if x_fast else (slow, fast)
        nx, ny = (nfast, nslow) if x_fast else (nslow, nfast)
        dx = np.ptp(self.x) / max(nx - 1, 1)
        dy = np.ptp(self.y) / max(ny - 1, 1)
        if nx > 1 and np.polyfit(ix, self.x, 1)[0] < 0:   # motor moving towards negative values
            ix = nx - 1 - ix
        if ny > 1 and np.polyfit(iy, self.y, 1)[0] < 0:
            iy = ny - 1 - iy
        dx, dy = (dx or dy or 1.), (dy or dx or 1.)
        self.ix, self.iy, self.nx, self.ny, self.dx, self.dy = ix, iy, nx, ny, float(dx), float(dy)
        self.extent = [self.x.min() - dx / 2, self.x.max() + dx / 2, self.y.min() - dy / 2, self.y.max() + dy / 2]
        self._tree = cKDTree(np.column_stack([self.x, self.y]))

    @classmethod
    def from_scan(cls, hdf5_file, image_folder, mapdims, name: str = ''):
        """grid of the map whose images are in image_folder (.../scanXXXX), positions read in hdf5_file"""
        return cls(frame_positions(hdf5_file, scan_key(image_folder)), mapdims, name or Path(image_folder).parent.name)

    @classmethod
    def from_info(cls, info: dict):
        """grid of a map of map_workflow.scan_info()"""
        return cls.from_scan(info['hdf5_file'], info['image_folder'], info['mapdims'], info.get('name', ''))

    @classmethod
    def from_config(cls, cfg: dict):
        """grid of the map of a peak search or indexing configuration (scan: hdf5_logfile, image_folder, mapdims)"""
        scan = cfg['scan']
        if not scan.get('hdf5_logfile') or not scan.get('image_folder'):
            raise ValueError("the configuration needs scan: hdf5_logfile and image_folder (positions of the images)")
        return cls.from_scan(scan['hdf5_logfile'], scan['image_folder'], scan['mapdims'], cfg.get('name', ''))

    @property
    def step(self) -> float:
        """grid step (float, microns): the larger of dx and dy"""
        return max(self.dx, self.dy)

    def nearest(self, x_um: float, y_um: float) -> Tuple[int, float]:
        """(image index, distance in microns) of the image closest to (x_um, y_um)"""
        distance, index = self._tree.query([x_um, y_um])
        return int(index), float(distance)

    def within(self, x_um: float, y_um: float, radius_um: float) -> np.ndarray:
        """indices of the images closer than radius_um to (x_um, y_um) (at least the nearest one), by distance"""
        found = self._tree.query_ball_point([x_um, y_um], radius_um)
        if not found:
            return np.array([self.nearest(x_um, y_um)[0]])
        found = np.asarray(found)
        return found[np.argsort(np.hypot(self.x[found] - x_um, self.y[found] - y_um))]

    def contains(self, x_um: float, y_um: float, margin_um: Optional[float] = None) -> bool:
        """True if (x_um, y_um) is inside the map (or closer than margin_um to an image; default: one step)"""
        return self.nearest(x_um, y_um)[1] <= (self.step if margin_um is None else margin_um)

    def image(self, values, images=None) -> np.ndarray:
        """2D array (ny, nx) or (ny, nx, 3) for imshow of values per image (values (nb images,) or (nb images, 3);
        or values of the images `images` only); NaN where there is no value"""
        values = np.asarray(values, dtype=float)
        images = np.arange(self.nb_images) if images is None else np.asarray(images, dtype=int)
        out = np.full((self.ny, self.nx) + values.shape[1:], np.nan)
        keep = images < self.nb_images
        out[self.iy[images[keep]], self.ix[images[keep]]] = values[:len(images)][keep]
        return out

    def show(self, values, ax=None, images=None, rgb: Optional[bool] = None, **kwargs):
        """imshow of values per image in the frame xech, yech (microns); kwargs of imshow (cmap, vmin, vmax ...)"""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 5.5))
        data = self.image(values, images)
        rgb = data.ndim == 3 if rgb is None else rgb
        if rgb:   # missing values transparent
            rgba = np.ones(data.shape[:2] + (4,))
            rgba[..., :3] = np.clip(np.nan_to_num(data), 0, 1)
            rgba[..., 3] = np.all(np.isfinite(data), axis=2)
            data = rgba
        im = ax.imshow(data, origin='lower', extent=self.extent, interpolation='nearest', **kwargs)
        ax.set_xlabel('xech (µm)')
        ax.set_ylabel('yech (µm)')
        ax.set_aspect('equal')
        return im

    def __repr__(self):
        return (f'MapGrid({self.name!r}: {self.nfast} x {self.nslow} images, steps {self.dx:.2f} x {self.dy:.2f} µm, '
                f'xech {self.extent[0]:.1f}..{self.extent[1]:.1f} µm, yech {self.extent[2]:.1f}..{self.extent[3]:.1f} µm)')


def map_image_status(cfg: dict, nb_examples: int = 10) -> Dict[str, Any]:
    """image files of a map (peak search configuration: scan image_folder, prefix, suffix, mapdims) vs its points:
    expected (nb of points), found (image files with an index), missing (indices without file: aborted scan; the
    batch skips them), extra (files of index beyond the map: images added by mistake, left out with
    selection: image_range), stacked (a few files holding many frames each: not readable image by image by the
    peak search reads them frame by frame: found = frames recorded), ok (images can be processed, maybe partly).
    examples: first missing / extra indices"""
    scan = cfg['scan']
    expected = int(scan['mapdims'][0]) * int(scan['mapdims'][1])
    folder, prefix, suffix = Path(scan['image_folder']), scan['prefix'], scan['suffix']
    indices = []
    if folder.is_dir():
        with os.scandir(folder) as entries:
            for e in entries:
                core = e.name[len(prefix):len(e.name) - len(suffix)] if e.name.startswith(prefix) and \
                    e.name.endswith(suffix) else ''
                if core.isdigit():
                    indices.append(int(core))
    indices = np.unique(indices)
    stacked, nb_frames = False, None
    if 0 < len(indices) <= 2 < expected and suffix == '.h5':   # one file per scan (LIMA saving: frames stacked)
        import h5py
        try:
            with h5py.File(folder / f"{prefix}{indices[0]:0{scan['nbdigits']}d}{suffix}", 'r', locking=False) as h:
                shapes = []
                h.visititems(lambda n, o: shapes.append(o.shape) if isinstance(o, h5py.Dataset) and o.ndim == 3 else None)
                nb_frames = max((sh[0] for sh in shapes), default=None)
                stacked = bool(nb_frames and nb_frames > 1)
        except OSError:
            pass
    if stacked:   # frames recorded in the stacked files (peak search: peaksearch_batch, CCDLabel EIGER_4MCdTestack)
        from LaueTools import IOimagefile as IOimage
        first = folder / f"{prefix}{0:0{scan['nbdigits']}d}{suffix}"
        recorded = IOimage.get_stack_nbimages_in_folder(str(first), int(scan.get('nbframes_per_file') or nb_frames)) or 0
        indices = np.arange(recorded)
    inside = indices[indices < expected]
    missing = np.setdiff1d(np.arange(expected), inside)
    extra = indices[indices >= expected]
    status = {'expected': expected, 'found': int(len(indices)), 'missing': int(len(missing)), 'extra': int(len(extra)),
              'stacked': stacked, 'nb_frames': nb_frames, 'ok': bool(len(inside)),
              'examples_missing': missing[:nb_examples].tolist(), 'examples_extra': extra[:nb_examples].tolist(),
              'existing': inside}
    return status


def print_image_status(status: Dict[str, Any], name: str = ''):
    """report of map_image_status()"""
    from LaueTools import generaltools as GT
    head = f"{name}: {status['found']} image files for {status['expected']} map points"
    if status['stacked']:
        head = f"{name}: {status['found']} frames recorded in stacked .h5 file(s) for {status['expected']} map points"
    if not status['found']:
        GT.printred(f'{head}: no image, the map is skipped')
        return
    (GT.printyellow if status['missing'] or status['extra'] else GT.printgreen)(head)
    if status['missing']:
        print(f"  {status['missing']} images missing (aborted scan?), skipped: e.g. {status['examples_missing']}")
    if status['extra']:
        print(f"  {status['extra']} images beyond the map (added by mistake?), left out: e.g. {status['examples_extra']}")


def nearest_existing(index: int, existing) -> Optional[int]:
    """index of an existing image (or .cor file) closest to index (None if none)"""
    existing = np.asarray(existing, dtype=int)
    return int(existing[np.argmin(np.abs(existing - int(index)))]) if len(existing) else None


def point_label(dataset: str, position: Optional[int] = None) -> str:
    """short name of a core from its dataset name: ..._daxm_5_grain_12_... -> 's5g12', ..._grain_12_... -> 'g12',
    ..._row_col_3_4 -> 'r3c4', else the position"""
    for pattern, fmt in POINT_LABEL_PATTERNS:
        match = re.search(pattern, dataset)
        if match:
            return fmt.format(*match.groups())
    return str(position if position is not None else dataset)


def point_table(settings: dict, redo: bool = False):
    """table of the cores of a grid or of a series of single wire scans (settings of daxm_workflow
    run_quickdaxm_grid()): dataset, position, row, col, label (point_label(), unique), xech_um, yech_um (absolute
    positions in microns at the start of each wire scan), workdir, start"""
    from LaueTools import daxm_workflow as DW
    positions = DW.grid_positions(settings, motors=('xech', 'yech'), redo=redo)
    if 'xech_mm' not in positions:   # former file with other motors
        positions = DW.grid_positions(settings, motors=('xech', 'yech'), redo=True)
    table, _ = DW._grid_table({**DW.GRID_SETTINGS, **settings})
    info = table.set_index('dataset')
    out = positions[['position', 'dataset', 'row', 'col']].copy()
    out['label'] = [point_label(d, p) for d, p in zip(out['dataset'], out['position'])]
    duplicated = out['label'].duplicated(keep=False)
    out.loc[duplicated, 'label'] = [f'{lab}_{k}' for lab, k in zip(out.loc[duplicated, 'label'],
                                                                   out.loc[duplicated].groupby('label').cumcount())]
    out['xech_um'] = positions['xech_mm'].to_numpy(float) * 1000.
    out['yech_um'] = positions['yech_mm'].to_numpy(float) * 1000.
    out['workdir'] = [info.at[d, 'workdir'] if d in info.index else None for d in out['dataset']]
    out['start'] = [info.at[d, 'start'] if d in info.index else None for d in out['dataset']]
    return out.reset_index(drop=True)


def add_positions(obs, points):
    """observations with the label and the absolute position (xech_um, yech_um) of their core (merge on position)"""
    obs = obs.drop(columns=[c for c in ('label', 'xech_um', 'yech_um') if c in obs])
    return obs.merge(points[['position', 'label', 'xech_um', 'yech_um']], on='position', how='left')


def points_in_maps(points, grids: Dict[str, MapGrid], margin_um: Optional[float] = None):
    """which maps cover each core: table points x maps of the nearest image and its distance (microns), inside: the
    point is in the map (closer than margin_um, default one step of the map, to an image)"""
    import pandas as pd
    rows = []
    for p in points.itertuples():
        for name, grid in grids.items():
            image, distance = grid.nearest(p.xech_um, p.yech_um)
            rows.append({'label': p.label, 'position': p.position, 'map': name, 'image': image,
                         'distance_um': round(distance, 3),
                         'inside': distance <= (grid.step if margin_um is None else margin_um)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
#  GRAINS OF THE MAP
# --------------------------------------------------------------------------------------
def map_fit_folders(icfg: dict) -> Dict[str, Path]:
    """{material: folder of its .fit files} of a map indexation (indexing.yaml of the map): the folders of the steps
    of a sequence (several materials, e.g. Cr then Zr), else fit_folder"""
    if icfg.get('sequence'):
        from LaueTools import indexing_sequence as IS
        seq = IS.normalize_sequence(icfg)
        folders = {}
        for step in seq['steps']:
            folders.setdefault(step['key_material'], Path(step['folder_path']))
        return folders
    return {icfg['material']['key_material']: Path(icfg['output']['fit_folder'])}


def read_map_grains(fit_folders: Dict[str, Union[str, Path]], prefix: str, nbdigits: int = 4, images=None,
                    nb_threads: int = 16):
    """grains of the map pixels (all the _g<k>.fit files of the images, every material): one line per grain with
    image, material, g, nb_spots, pixdev, UB, strains (10-3), stress, lattice parameters (Daxm/grains3d
    read_fit_observation()), file. images: indices of the images to read (None: all the .fit files)"""
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    from LaueTools.Daxm import grains3d as G3
    pattern = re.compile(rf'^{re.escape(prefix)}(\d{{{nbdigits},}})_g(\d+)\.fit$')
    wanted = None if images is None else set(int(i) for i in np.ravel(images))
    tasks = []
    for material, folder in fit_folders.items():
        if not Path(folder).is_dir():
            continue
        with os.scandir(folder) as entries:
            for entry in entries:
                match = pattern.match(entry.name)
                if match and (wanted is None or int(match.group(1)) in wanted):
                    tasks.append((material, int(match.group(1)), int(match.group(2)), entry.path))
    with ThreadPoolExecutor(max(1, nb_threads)) as pool:
        values = list(pool.map(_read_fit, [t[3] for t in tasks]))
    rows = [{'image': image, 'material': material, 'g': g, **value, 'file': path}
            for (material, image, g, path), value in zip(tasks, values) if value is not None]
    table = pd.DataFrame(rows)
    if len(table):
        table = table.sort_values(['image', 'material', 'g']).reset_index(drop=True)
    return table


def _read_fit(path: str):
    from LaueTools.Daxm import grains3d as G3
    try:
        value = G3.read_fit_observation(path)
    except Exception:
        return None
    if value is not None:
        value.pop('spots', None)
        for key in ('ybeam', 'ybeam_min', 'ybeam_max'):
            value.pop(key, None)
    return value


def map_grains_from_config(icfg: dict, images=None, nb_threads: int = 16):
    """read_map_grains() of a map indexation (indexing.yaml of the map, one material or a sequence)"""
    return read_map_grains(map_fit_folders(icfg), icfg['scan']['prefix'], icfg['scan']['nbdigits'], images,
                           nb_threads)


def best_map_grains(map_grains, grid: Optional[MapGrid] = None, min_spots: int = 0):
    """at each image and for each material, the grain with the most indexed spots (at least min_spots), with its
    position (xech_um, yech_um) if grid"""
    if not len(map_grains):   # map not indexed
        import pandas as pd
        return pd.DataFrame(columns=['image', 'material', 'g', 'nb_spots', 'pixdev', 'UB', 'xech_um', 'yech_um'])
    table = map_grains[map_grains['nb_spots'] >= min_spots]
    best = table.loc[table.groupby(['image', 'material'])['nb_spots'].idxmax()].reset_index(drop=True)
    if grid is not None:
        best['xech_um'], best['yech_um'] = grid.x[best['image']], grid.y[best['image']]
    return best


def map_values(table, grid: MapGrid, column: str, material: Optional[str] = None) -> np.ndarray:
    """values per image (nb images,) of a column of best_map_grains() (one material; NaN where no grain)"""
    sel = table if material is None else table[table['material'] == material]
    values = np.full(grid.nb_images, np.nan)
    sel = sel[sel['image'] < grid.nb_images]
    values[sel['image'].to_numpy(int)] = sel[column].to_numpy(float)
    return values


# --------------------------------------------------------------------------------------
#  ORIENTATIONS
# --------------------------------------------------------------------------------------
def rotations(UBs) -> np.ndarray:
    """orthonormal matrices (n, 3, 3) of UB matrices"""
    from LaueTools import orientationclustering as OC
    return OC.orthonormalize(np.array([np.asarray(m, dtype=float) for m in UBs]).reshape(-1, 3, 3))


def symmetry(material: str) -> np.ndarray:
    """proper rotations of the point group of the material (cubic: 24, hexagonal: 12)"""
    from LaueTools.daxm_workflow import _proper_rotations
    return _proper_rotations(material)


def misorientation_matrix(UBs_a, UBs_b, material: str) -> np.ndarray:
    """misorientation angles (deg, with the symmetry of the material) between each UB of UBs_a and each of UBs_b:
    array (len(UBs_a), len(UBs_b))"""
    from LaueTools import orientationclustering as OC
    ra, rb = rotations(UBs_a), rotations(UBs_b)
    if not len(ra) or not len(rb):
        return np.zeros((len(ra), len(rb)))
    ia, ib = np.meshgrid(np.arange(len(ra)), np.arange(len(rb)), indexing='ij')
    angles = OC.misorientation(ra[ia.ravel()], rb[ib.ravel()], symmetry(material))[0]
    return angles.reshape(len(ra), len(rb))


def unique_orientations(table, threshold: float = 0.5, weight: str = 'nb_spots', max_number: Optional[int] = None):
    """distinct orientations of a table of grains of one material (UB column): greedy clustering, the grain of most
    `weight` first, a grain within threshold (deg) of a kept orientation joins it. Returns the list of kept rows
    (pandas Series, with 'members': nb of grains of the orientation)"""
    if not len(table):
        return []
    material = table['material'].iloc[0]
    order = table.sort_values(weight, ascending=False)
    kept, members = [], []
    for _, row in order.iterrows():
        if kept:
            angles = misorientation_matrix([row['UB']], [k['UB'] for k in kept], material)[0]
            k = int(np.argmin(angles))
            if angles[k] < threshold:
                members[k] += 1
                continue
        if max_number is None or len(kept) < max_number:
            kept.append(row)
            members.append(1)
    for row, nb in zip(kept, members):
        row['members'] = nb
    return kept


_LAUE_GROUPS: Dict[str, str] = {}


def ipf_colors(table, axis: str = 'z', tilt: float = TILT) -> np.ndarray:
    """RGB colours (n, 3) of the inverse pole figure of each grain of a table (UB, material) along the sample axis"""
    from LaueTools import ipfmap as IPF
    colors = np.full((len(table), 3), np.nan)
    if not len(table):
        return colors
    materials = table['material'].to_numpy()
    for material in np.unique(materials):
        sel = materials == material
        try:
            if material not in _LAUE_GROUPS:   # (notice printed once)
                _LAUE_GROUPS[material] = IPF.laue_group_of_material(material)
            group = _LAUE_GROUPS[material]
        except Exception:
            continue
        UB = np.array([np.asarray(m, dtype=float) for m in table['UB'][sel]])
        colors[sel] = IPF.ipf_colors(IPF.sample_directions_in_crystal(UB, axis, tilt), group)
    return colors


# --------------------------------------------------------------------------------------
#  CORES <-> MAP
# --------------------------------------------------------------------------------------
def match_cores_to_map(obs, grid: MapGrid, map_grains, radius_um: Optional[float] = None, threshold: float = 1.,
                       quantities: Sequence[str] = ('eps_sample_xx', 'eps_sample_yy', 'eps_sample_zz', 'von_mises',
                                                    'c', 'a')):
    """for each grain observed in a core (obs with xech_um, yech_um, see add_positions()), the closest orientation
    among the grains of the same material of the map pixels within radius_um of the core (default: 0.75 step of the
    map: the pixel of the core) and its misorientation. Columns added: map_image, map_g, map_nb_spots, map_pixdev,
    map_distance_um, map_misorientation (deg), seen_in_map (misorientation < threshold), map_<quantity> (values of the
    matched map grain: the same grain averaged over the core, attenuated with depth)"""
    obs = obs.copy()
    if not len(map_grains):   # map not indexed: no match
        for c in ('map_image', 'map_g', 'map_nb_spots', 'map_pixdev', 'map_distance_um', 'map_misorientation'):
            obs[c] = np.nan
        obs['seen_in_map'] = False
        return obs
    radius = 0.75 * grid.step if radius_um is None else radius_um
    columns = {c: np.full(len(obs), np.nan) for c in ('map_image', 'map_g', 'map_nb_spots', 'map_pixdev',
                                                       'map_distance_um', 'map_misorientation')}
    columns.update({f'map_{q}': np.full(len(obs), np.nan) for q in quantities})
    by_image = map_grains.groupby('image') if len(map_grains) else None
    for (x, y), rows in obs.groupby(['xech_um', 'yech_um']).groups.items():
        if not grid.contains(x, y, radius + grid.step):
            continue
        images = [i for i in grid.within(x, y, radius) if by_image is not None and i in by_image.groups]
        if not images:
            continue
        candidates = map_grains.loc[np.concatenate([by_image.groups[i] for i in images])]
        for material, sub in obs.loc[rows].groupby('material'):
            cand = candidates[candidates['material'] == material]
            if not len(cand):
                continue
            angles = misorientation_matrix(list(sub['UB']), list(cand['UB']), material)
            best = np.argmin(angles, axis=1)
            idx = obs.index.get_indexer(sub.index)
            chosen = cand.iloc[best]
            columns['map_image'][idx] = chosen['image'].to_numpy(float)
            columns['map_g'][idx] = chosen['g'].to_numpy(float)
            columns['map_nb_spots'][idx] = chosen['nb_spots'].to_numpy(float)
            columns['map_pixdev'][idx] = chosen['pixdev'].to_numpy(float)
            columns['map_distance_um'][idx] = np.hypot(grid.x[chosen['image']] - x, grid.y[chosen['image']] - y)
            columns['map_misorientation'][idx] = angles[np.arange(len(sub)), best]
            for q in quantities:
                if q in chosen:
                    columns[f'map_{q}'][idx] = chosen[q].to_numpy(float)
    for name, values in columns.items():
        obs[name] = values
    obs['seen_in_map'] = obs['map_misorientation'] < threshold
    return obs


def map_grain_depths(points, obs, grid: MapGrid, map_grains, min_spots: int = 10, threshold: float = 1.):
    """for each core, the grains of its map pixel (nearest image) and where they are along the core: the
    observation of the core of the same material closest in orientation, its depth range and misorientation. One line
    per grain of the pixel: label, image, material, g, nb_spots (map), core_grain (grain_name of the observation if
    any), depth, depth_min, depth_max, core_nb_spots, misorientation, found (misorientation < threshold)"""
    import pandas as pd
    rows = []
    if not len(map_grains):
        return pd.DataFrame()
    for p in points.itertuples():
        if not grid.contains(p.xech_um, p.yech_um):
            continue
        image, distance = grid.nearest(p.xech_um, p.yech_um)
        pixel = map_grains[(map_grains['image'] == image) & (map_grains['nb_spots'] >= min_spots)]
        core = obs[obs['position'] == p.position]
        for m in pixel.itertuples():
            row = {'label': p.label, 'position': p.position, 'image': image, 'distance_um': distance,
                   'material': m.material, 'g': m.g, 'nb_spots': m.nb_spots, 'pixdev': m.pixdev,
                   'core_grain': None, 'depth': np.nan, 'depth_min': np.nan, 'depth_max': np.nan,
                   'core_nb_spots': np.nan, 'misorientation': np.nan}
            same = core[core['material'] == m.material]
            if len(same):
                angles = misorientation_matrix([m.UB], list(same['UB']), m.material)[0]
                k = int(np.argmin(angles))
                best = same.iloc[k]
                row.update(core_grain=best.get('grain_name'), depth=best['depth'], depth_min=best['depth_min'],
                           depth_max=best['depth_max'], core_nb_spots=best['nb_spots'], misorientation=angles[k])
            rows.append(row)
    table = pd.DataFrame(rows)
    if len(table):
        table['found'] = table['misorientation'] < threshold
    return table


def map_seeds(map_grains, grid: MapGrid, x_um: float, y_um: float, material: str, radius_um: Optional[float] = None,
              min_spots: int = 15, threshold: float = 0.5, max_seeds: int = 8, prefix: str = 'map') -> Dict[str, list]:
    """starting UB matrices of a core from the map: distinct orientations (unique_orientations()) of the grains of
    the material with at least min_spots spots in the map pixels within radius_um (default 1.5 step) of the core.
    {name: UB} with names '<prefix>_<material>_<image>g<k>'"""
    if not len(map_grains):
        return {}
    radius = 1.5 * grid.step if radius_um is None else radius_um
    images = grid.within(x_um, y_um, radius)
    sel = map_grains[map_grains['image'].isin(images) & (map_grains['material'] == material)
                     & (map_grains['nb_spots'] >= min_spots)]
    kept = unique_orientations(sel, threshold, max_number=max_seeds)
    return {f"{prefix}_{material}_{int(r['image'])}g{int(r['g'])}": np.asarray(r['UB'], float).tolist() for r in kept}


def core_seeds(obs, position: int, material: str, min_spots: int = 15, threshold: float = 0.5,
               max_seeds: int = 8) -> Dict[str, list]:
    """starting UB matrices of the map from a core: distinct orientations of the grains of the material observed in
    the core `position` (at least min_spots spots). {name: UB}, name: grain_name (if the observations are segmented)
    or '<material>@<depth>um'"""
    sel = obs[(obs['position'] == position) & (obs['material'] == material) & (obs['nb_spots'] >= min_spots)]
    seeds = {}
    for r in unique_orientations(sel, threshold, max_number=max_seeds):
        name = str(r['grain_name']) if 'grain_name' in r and isinstance(r['grain_name'], str) \
            else f"{material}@{r['depth']:.0f}um"
        while name in seeds:
            name += "'"
        seeds[name] = np.asarray(r['UB'], float).tolist()
    return seeds


# --------------------------------------------------------------------------------------
#  INDEXATION WITH STARTING UB MATRICES (cross-indexing)
# --------------------------------------------------------------------------------------
_SEED_PARAMS = None
SEEDS_FILE = 'seeds.json'


def _init_seed_worker(params):
    global _SEED_PARAMS
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    _SEED_PARAMS = params


def _seed_worker(task):
    from LaueTools import indexing_batch as IB
    corfile, ubs, fit_folder, extra = task
    if ubs:   # starting matrices (+ extra grains from scratch)
        params = dataclasses.replace(_SEED_PARAMS, usepreviousUB=[np.asarray(u, dtype=float) for u in ubs],
                                     fit_folder=str(fit_folder), nbGrainstoFind=len(ubs) + int(extra),
                                     fit_nbfiles_per_folder=None)
    else:     # from scratch, extra grains
        params = dataclasses.replace(_SEED_PARAMS, usepreviousUB=False, skipindexing=False, fit_folder=str(fit_folder),
                                     nbGrainstoFind=int(extra), fit_nbfiles_per_folder=None)
    try:
        return corfile, IB.index_refine(corfile, params)
    except Exception as exc:   # one bad file does not stop the others
        return corfile, [None, [], [], f'{type(exc).__name__}: {exc}']


def index_with_seeds(tasks: Sequence[Tuple[str, Dict[str, list], Union[str, Path]]], cfg: dict,
                     mode: str = 'matrices', extra_grains: int = 1, nb_cpus: Optional[int] = None,
                     verbose: bool = True) -> list:
    """indexation of .cor files starting from given UB matrices (LaueTools indexing_batch.index_refine() with
    usepreviousUB, the other parameters of the configuration cfg: one material, no sequence)

    :param tasks: [(.cor file, {name: UB}, folder of its .fit files), ...]: each file with its own matrices
    :param mode: 'matrices': the matrices are only checked and refined (no indexing from scratch; a matrix found in the
        pattern gives a grain); 'matrices_or_scratch': then indexing from scratch of extra_grains grains more;
        'scratch': no starting matrix (those of tasks ignored), indexing from scratch of extra_grains grains
    :return: [(.cor file, result of index_refine()), ...]. The matrices of each file are kept in
        <fit folder>/seeds.json ({.cor stem: {name: UB}}, see seed_names()). Former .fit files of the same .cor files
        in these folders are removed first
    """
    from tqdm.auto import tqdm
    from LaueTools import indexing_batch as IB
    if mode not in ('matrices', 'matrices_or_scratch', 'scratch'):
        raise ValueError("mode: 'matrices', 'matrices_or_scratch' or 'scratch'")
    if cfg.get('sequence'):
        raise ValueError('cfg: configuration of one material (no sequence: indexing_sequence.folder_config())')
    tasks = [(str(f), {} if mode == 'scratch' else dict(s), Path(folder)) for f, s, folder in tasks
             if s or mode == 'scratch']
    if not tasks:
        return []
    seeds_of = {}
    for corfile, seeds, folder in tasks:
        check_output(folder).mkdir(parents=True, exist_ok=True)
        stem = Path(corfile).stem
        for old in folder.glob(f'{stem}_g*.fit'):
            old.unlink()
        seeds_of.setdefault(folder, {})[stem] = seeds
    for folder, seeds in seeds_of.items():
        path = folder / SEEDS_FILE
        saved = json.loads(path.read_text()) if path.exists() else {}
        saved.update(seeds)
        path.write_text(json.dumps(saved))
    params = IB.params_from_config(cfg, skipindexing=mode == 'matrices', ignorefitfileresults=True,
                                   writefitfile=True, verbosefilename=False, useinternalmultiprocessing=False)
    extra = int(extra_grains) if mode != 'matrices' else 0
    jobs = [(f, list(s.values()), folder, extra) for f, s, folder in tasks]
    nproc = max(1, min(nb_cpus or IB.available_cpus(), len(jobs)))
    results = []
    with IB.mp_context().Pool(processes=nproc, initializer=_init_seed_worker, initargs=(params,)) as pool:
        for res in tqdm(pool.imap_unordered(_seed_worker, jobs, chunksize=1), total=len(jobs), disable=not verbose):
            results.append(res)
    if verbose:
        nb = sum(len([g for g, ub in r[1] if ub is not None]) for _, r in results if r and r[1])
        print(f'{len(jobs)} files indexed ({mode}): {nb} grains found')
    return results


def seed_names(obs, threshold: float = 1.):
    """name of the starting matrix of each observation indexed by index_with_seeds() (seeds.json of the folder of its
    .fit file): columns seed (None: indexed from scratch, mode 'matrices_or_scratch') and seed_misorientation (deg)"""
    obs = obs.copy()
    obs['seed'], obs['seed_misorientation'] = None, np.nan
    cache = {}
    for k, (path, material, ub) in enumerate(zip(obs['file'], obs['material'], obs['UB'])):
        folder = Path(path).parent
        if folder not in cache:
            f = folder / SEEDS_FILE
            cache[folder] = json.loads(f.read_text()) if f.exists() else {}
        stem = Path(path).name.rsplit('_g', 1)[0]
        seeds = cache[folder].get(stem) or {}
        if seeds:
            angles = misorientation_matrix([ub], list(seeds.values()), material)[0]
            j = int(np.argmin(angles))
            obs.iat[k, obs.columns.get_loc('seed_misorientation')] = angles[j]
            if angles[j] < threshold:
                obs.iat[k, obs.columns.get_loc('seed')] = list(seeds)[j]
    return obs


def layers_of_rec(configs: Dict[str, dict], points) -> 'pd.DataFrame':
    """table of the depth slices of the reconstructions (as the layers of a grid, daxm_workflow
    load_grid_layers()): dataset, position, row, col, layer, file, ybeam, nb_spots, workdir, fit_root (folder of
    the .fit files: <results folder of the scan>/reconstruction/indexing)"""
    import pandas as pd
    from LaueTools import daxm_workflow as DW
    position_of = dict(zip(points['dataset'], points['position']))
    tables = []
    for name, cfg in configs.items():
        files = DW.rec_files(cfg)
        _, info = DW.slice_files(cfg, files['slices'])
        slices = [s for s in info.get('slices', []) if s.get('file')]
        if not slices:
            continue
        row, col = DW.grid_position(name)
        tables.append(pd.DataFrame({
            'dataset': name, 'position': position_of.get(name, -1), 'row': row, 'col': col,
            'layer': [s['index'] for s in slices], 'file': [s['file'] for s in slices],
            'ybeam': [s['ybeam'] for s in slices], 'nb_spots': [s['nb_spots'] for s in slices],
            'workdir': cfg['output']['folder'], 'thickness_beam': float(info.get('thickness') or info.get('step') or 2.),
            'fit_root': str(Path(cfg['output']['folder']) / files['indexing'])}))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def layer_depths(layers, tilt: float = TILT) -> np.ndarray:
    """depth (µm below the depth zero) of the layers or slices of a table (ybeam: median position along the beam)"""
    return layers['ybeam'].to_numpy(float) * np.sin(np.radians(tilt))


def in_depth_range(layers, material: str, depth_ranges: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]],
                   tilt: float = TILT) -> np.ndarray:
    """mask of the layers whose depth is in the range of the material (depth_ranges {material: (min, max)}, None:
    no limit; material not in depth_ranges: all the layers), e.g. {'Cr': (None, 5.)}: no Cr grain searched deeper
    than 5 µm (in the Zr substrate below the Cr coating)"""
    low, high = (depth_ranges or {}).get(material, (None, None))
    depth = layer_depths(layers, tilt)
    mask = np.ones(len(layers), bool)
    if low is not None:
        mask &= depth >= low
    if high is not None:
        mask &= depth <= high
    return mask


def obs_in_depth_ranges(obs, depth_ranges: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]],
                        tilt: float = TILT):
    """observations of layers in the depth range of their material (in_depth_range() with the depth of the layer,
    column layer_ybeam; e.g. Cr grains of deep layers indexed before the depth rule left out)"""
    if not len(obs) or not depth_ranges:
        return obs
    layers = obs.assign(ybeam=obs['layer_ybeam'] if 'layer_ybeam' in obs else obs['ybeam'])
    keep = np.ones(len(obs), bool)
    for material in obs['material'].unique():
        sel = (obs['material'] == material).to_numpy()
        keep[sel] = in_depth_range(layers[sel], material, depth_ranges, tilt)
    return obs[keep].reset_index(drop=True)


def fit_folder_name(material: str, suffix: str = '') -> str:
    """name of the folder of the .fit files of a material: 'fitfiles_{material}' or 'fitfiles_{material}_{suffix}'"""
    return f'fitfiles_{material}' + (f'_{suffix}' if suffix else '')


def index_cores(layers, cfgs: Dict[str, dict], nb_grains: Union[int, Dict[str, int]] = 2,
                depth_ranges: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
                grid_folder: Optional[Union[str, Path]] = None, nb_cpus: Optional[int] = None,
                tilt: float = TILT) -> list:
    """indexation from scratch of the layers or voxel slices of the cores (e.g. layers_of_rec()), each material with
    its configuration cfgs[material], nb_grains grains (int or {material: n}), only the layers in the depth range of
    the material (in_depth_range()). .fit files in <fit root>/fitfiles_<material> (fit root: column fit_root of
    layers, else grid_folder), former .fit files of the same .cor files removed. All the files of a material in one
    pool of processes (this kernel)"""
    results = []
    for material, cfg in cfgs.items():
        n = nb_grains.get(material, 1) if isinstance(nb_grains, dict) else int(nb_grains)
        sel = layers[in_depth_range(layers, material, depth_ranges, tilt)]
        roots = sel['fit_root'] if 'fit_root' in sel else [grid_folder] * len(sel)
        tasks = [(f, {}, Path(root) / fit_folder_name(material)) for f, root in zip(sel['file'], roots)]
        print(f'{material}: {len(tasks)} of {len(layers)} layers in its depth range, {n} grains from scratch')
        results += index_with_seeds(tasks, cfg, 'scratch', n, nb_cpus)
    return results


def rec_slices_as_grid(configs: Dict[str, dict], points, folder: Union[str, Path]):
    """the depth slices of the reconstructions of several scans (layers_of_rec()) as the layers of one grid, so that
    daxm_workflow.index_layers() indexes them all in one job (SLURM): symbolic links <folder>/layers/layer_<k>.cor
    (k = 000000 ...) to the .cor files of the slices. Returns (settings of the pseudo grid: grid_folder = folder,
    layers table with file = the links, fit_root = folder, ybeam and thickness_beam of the slices); the table is
    also saved in <folder>/rec_layers.csv. Observations: seeded_observations(layers, points, materials,
    suffix='', grid_folder=folder)"""
    folder = check_output(folder)
    layers = layers_of_rec(configs, points)
    links = folder / 'layers'
    links.mkdir(parents=True, exist_ok=True)
    for old in links.glob('layer_*.cor'):
        old.unlink()
    layers = layers.reset_index(drop=True)
    names = []
    for k, f in enumerate(layers['file']):
        link = links / f'layer_{k:06d}.cor'
        link.symlink_to(Path(f).resolve())
        names.append(str(link))
    layers['source'] = layers['file']
    layers['file'] = names
    layers['fit_root'] = str(folder)
    layers.to_csv(folder / 'rec_layers.csv', index=False)
    return {'grid_folder': str(folder)}, layers


def cores_from_map(layers, points, grid: MapGrid, map_grains, cfgs: Dict[str, dict], radius_um: Optional[float] = None,
                   min_spots: int = 15, threshold: float = 0.5, max_seeds: int = 8, mode: str = 'matrices',
                   extra_grains: int = 1, suffix: str = 'mapseeds', grid_folder: Optional[Union[str, Path]] = None,
                   nb_cpus: Optional[int] = None,
                   depth_ranges: Optional[Dict[str, Tuple[Optional[float], Optional[float]]]] = None,
                   tilt: float = TILT) -> list:
    """indexation of the depth layers (or reconstructed slices) of the cores with the orientations of the map grains
    around each core as starting UB matrices (map_seeds()), each material with its configuration cfgs[material]
    (e.g. <grid folder>/configs/indexing_<material>.yaml). .fit files in <fit root>/fitfiles_<material>_<suffix>,
    fit root: column fit_root of layers (reconstructions, layers_of_rec()), else grid_folder (layers of a grid).
    Cores outside the map are skipped; layers out of the depth range of the material (in_depth_range()) too. Then
    seeded_observations()"""
    pos = points.set_index('position')
    results = []
    for material, cfg in cfgs.items():
        seeds_of, tasks = {}, []
        for layer in layers[in_depth_range(layers, material, depth_ranges, tilt)].itertuples():
            if layer.position not in pos.index:
                continue
            p = pos.loc[layer.position]
            if layer.position not in seeds_of:
                seeds_of[layer.position] = (map_seeds(map_grains, grid, p['xech_um'], p['yech_um'], material, radius_um,
                                                      min_spots, threshold, max_seeds)
                                            if grid.contains(p['xech_um'], p['yech_um']) else {})
            root = Path(getattr(layer, 'fit_root', None) or grid_folder)
            tasks.append((layer.file, seeds_of[layer.position], root / fit_folder_name(material, suffix)))
        nb_seeds = [len(s) for s in seeds_of.values()]
        print(f'{material}: {sum(1 for t in tasks if t[1])} layers of {sum(1 for n in nb_seeds if n)} cores with '
              f'starting matrices from the map ({min(nb_seeds, default=0)}-{max(nb_seeds, default=0)} per core)')
        results += index_with_seeds(tasks, cfg, mode, extra_grains, nb_cpus)
    return results


def seeded_observations(layers, points, materials: Sequence[str], suffix: str = 'mapseeds',
                        grid_folder: Optional[Union[str, Path]] = None, nb_grains: int = 10, tilt: float = TILT,
                        threshold: float = 1.):
    """observations (Daxm/grains3d.observations_from_fitfiles()) of the layers indexed by cores_from_map() (folders
    fitfiles_<material>_<suffix>) or by index_cores() (suffix ''), with the positions of the cores (add_positions())
    and the starting matrix of each grain (seed_names(); None from scratch); slices of a reconstruction (layers with
    thickness_beam): depth range of the slice"""
    import pandas as pd
    from LaueTools.Daxm import grains3d as G3
    roots = layers['fit_root'] if 'fit_root' in layers else pd.Series([str(grid_folder)] * len(layers), index=layers.index)
    tables = []
    for root, sub in layers.groupby(roots):
        folders = {m: Path(root) / fit_folder_name(m, suffix) for m in materials
                   if (Path(root) / fit_folder_name(m, suffix)).is_dir()}
        if not folders:
            continue
        obs = G3.observations_from_fitfiles(sub, folders, nb_grains, tilt=tilt)
        if not len(obs):
            continue
        if 'thickness_beam' in sub:   # reconstructed slices: the depth is the slice (no depth per spot)
            half = float(sub['thickness_beam'].iloc[0]) / 2
            obs['ybeam'] = obs['layer_ybeam']
            obs['ybeam_min'], obs['ybeam_max'] = obs['ybeam'] - half, obs['ybeam'] + half
            sin = np.sin(np.radians(tilt))
            for s in ('', '_min', '_max'):
                obs[f'depth{s}'] = obs[f'ybeam{s}'] * sin
            obs['thickness'] = obs['depth_max'] - obs['depth_min']
        tables.append(obs)
    if not tables:
        return pd.DataFrame()
    obs = add_positions(pd.concat(tables, ignore_index=True), points)
    obs['material'] = obs['material_key']
    return seed_names(obs, threshold)


def map_from_cores(icfgs: Dict[str, dict], grid: MapGrid, points, obs, radius_um: float = 6.,
                   min_spots: int = 15, threshold: float = 0.5, max_seeds: int = 8, mode: str = 'matrices',
                   output_folder: Optional[Union[str, Path]] = None, labels: Optional[Sequence[str]] = None,
                   nb_cpus: Optional[int] = None) -> list:
    """indexation of the map pixels within radius_um of each core with the orientations of its DAXM grains as
    starting UB matrices (core_seeds()), each material with the configuration icfgs[material] of the map (one
    material, e.g. indexation_sequence.folder_config()). .fit files in
    <output_folder>/<label of the core>/fitfiles_<material> (default output_folder: <parent of the map .fit files>/
    daxm_seeds). labels: only these cores. Then footprints()"""
    from LaueTools import indexing_batch as IB
    results = []
    for material, icfg in icfgs.items():
        root = Path(output_folder or Path(icfg['output']['fit_folder']).parent / 'daxm_seeds')
        tasks = []
        for p in points.itertuples():
            if (labels is not None and p.label not in labels) or not grid.contains(p.xech_um, p.yech_um):
                continue
            seeds = core_seeds(obs, p.position, material, min_spots, threshold, max_seeds)
            if not seeds:
                continue
            folder = root / p.label / f'fitfiles_{material}'
            for image in grid.within(p.xech_um, p.yech_um, radius_um):
                corfile = IB.corfile_path(icfg, int(image))
                if Path(corfile).exists():
                    tasks.append((str(corfile), seeds, folder))
        print(f'{material}: {len(tasks)} map pixels around {len({str(t[2]) for t in tasks})} cores')
        results += index_with_seeds(tasks, icfg, mode, 0, nb_cpus)
    return results


def footprints(icfgs: Dict[str, dict], grid: MapGrid, points, output_folder: Optional[Union[str, Path]] = None,
               threshold: float = 1.):
    """grains found by map_from_cores() in the map pixels around each core: one line per (core, pixel, grain): label,
    position, image, xech_um, yech_um, material, g, nb_spots, pixdev, UB, seed (DAXM grain of the core: its starting
    matrix), seed_misorientation, distance_um (pixel - core)"""
    import pandas as pd
    tables = []
    for material, icfg in icfgs.items():
        root = Path(output_folder or Path(icfg['output']['fit_folder']).parent / 'daxm_seeds')
        for p in points.itertuples():
            folder = root / p.label / f'fitfiles_{material}'
            if not folder.is_dir():
                continue
            t = read_map_grains({material: folder}, icfg['scan']['prefix'], icfg['scan']['nbdigits'])
            if not len(t):
                continue
            t = t[t['image'] < grid.nb_images]
            t.insert(0, 'label', p.label)
            t.insert(1, 'position', p.position)
            t['xech_um'], t['yech_um'] = grid.x[t['image']], grid.y[t['image']]
            t['distance_um'] = np.hypot(t['xech_um'] - p.xech_um, t['yech_um'] - p.yech_um)
            tables.append(seed_names(t, threshold))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


# --------------------------------------------------------------------------------------
#  SUMMARY
# --------------------------------------------------------------------------------------
def core_summary(obs, points, coating: str = 'Cr', substrate: str = 'Zr'):
    """one line per core: label, xech_um, yech_um, nb of observations, coating (Cr) observations and their depth range
    (coating_top, coating_bottom: depth_min / depth_max quantiles, coating_thickness), substrate (Zr) observations,
    first depth of the substrate grains, nb of distinct substrate grains (grain_name if segmented), dominant substrate
    grain (most spots): name, depth, nb_spots, and its misorientation with the map pixel (match_cores_to_map())"""
    import pandas as pd
    rows = []
    for p in points.itertuples():
        core = obs[obs['position'] == p.position]
        row = {'label': p.label, 'position': p.position, 'xech_um': p.xech_um, 'yech_um': p.yech_um,
               'nb_obs': len(core)}
        top = core[core['material'] == coating]
        sub = core[core['material'] == substrate]
        row.update({f'nb_{coating}': len(top), f'nb_{substrate}': len(sub)})
        row['coating_top'] = float(top['depth_min'].min()) if len(top) else np.nan
        row['coating_bottom'] = float(top['depth_max'].max()) if len(top) else np.nan
        row['coating_thickness'] = row['coating_bottom'] - row['coating_top']
        row[f'{substrate}_first_depth'] = float(sub['depth_min'].min()) if len(sub) else np.nan
        names = sub['grain_name'].dropna() if 'grain_name' in sub else []
        row[f'nb_{substrate}_grains'] = int(names.nunique()) if len(names) else len(sub)
        if len(sub):
            best = sub.loc[sub['nb_spots'].idxmax()]
            row.update(dominant=best.get('grain_name', None), dominant_depth=best['depth'],
                       dominant_nb_spots=best['nb_spots'], dominant_map_misorientation=best.get('map_misorientation',
                                                                                              np.nan))
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
#  PLOTS
# --------------------------------------------------------------------------------------
def _lanes(starts, ends) -> Tuple[np.ndarray, int]:
    """lane of each interval so that intervals of the same lane do not overlap (greedy), and the nb of lanes"""
    order = np.argsort(starts, kind='stable')
    lane_end, lanes = [], np.zeros(len(starts), int)
    for k in order:
        for j, end in enumerate(lane_end):
            if end <= starts[k]:
                lanes[k], lane_end[j] = j, ends[k]
                break
        else:
            lanes[k] = len(lane_end)
            lane_end.append(ends[k])
    return lanes, max(len(lane_end), 1)


def _order_points(points, order) -> List[str]:
    if order is None:
        return list(points.sort_values('position')['label'])
    if isinstance(order, str):
        return list(points.sort_values([order, 'position'])['label'])
    return list(order)


def plot_core_logs(obs, points, color: str = 'ipf', quantity: Optional[str] = None, ax=None, order=None,
                   materials: Optional[Sequence[str]] = None, depth_range: Optional[Tuple[float, float]] = None,
                   min_height: float = 0.8, width: float = 0.8, names: bool = True, match: bool = True,
                   cmap: str = 'coolwarm', vmin: Optional[float] = None, vmax: Optional[float] = None,
                   axis: str = 'z', hatch: Optional[Dict[str, str]] = None, title: str = ''):
    """drill-core log of the core samplings: one column per core (order: None = acquisition order, a column of points
    such as 'xech_um', or a list of labels), depth downwards; each grain observed in a core is a bar from depth_min to
    depth_max (quantiles 10-90 % of the depths of its spots), grains at the same depth side by side

    :param color: 'ipf' (inverse pole figure colour along the sample axis `axis`, same colour = same orientation),
        'grain' (one colour per grain_name, grains segmented) or 'quantity' (values of quantity, e.g. 'eps_sample_zz')
    :param match: thick green edge: grains also found in the map pixel of the core (column seen_in_map of
        match_cores_to_map())
    :param hatch: {material: hatch} (default Cr hatched '///')
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    from matplotlib import cm, colors as mcolors
    hatch = {'Cr': '///'} if hatch is None else hatch
    labels = _order_points(points, order)
    pos_of_label = dict(zip(points['label'], points['position']))
    table = obs[obs['position'].isin([pos_of_label[l] for l in labels if l in pos_of_label])]
    if materials is not None:
        table = table[table['material'].isin(materials)]
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6., 0.35 * len(labels) + 2), 6.5), layout='constrained')
    if color == 'ipf':
        rgb = ipf_colors(table, axis)
        facecolors = [tuple(np.nan_to_num(c, nan=0.6)) for c in rgb]
    elif color == 'grain':
        from LaueTools.Daxm import grains3d as G3
        ids = table['grain3d'].to_numpy(int) if 'grain3d' in table else np.arange(len(table)) + 1
        cmap_g = G3.label_colormap(int(max(ids.max(), 1)) if len(ids) else 1)
        facecolors = [cmap_g(int(i)) for i in ids]
    elif color == 'quantity':
        if quantity is None:
            raise ValueError("color 'quantity': give quantity, e.g. 'eps_sample_zz'")
        values = table[quantity].to_numpy(float)
        lo, hi = np.nanpercentile(values, [2, 98]) if np.isfinite(values).any() else (0., 1.)
        if quantity.startswith(('eps', 'stress')) and vmin is None and vmax is None:
            lo, hi = -max(abs(lo), abs(hi)), max(abs(lo), abs(hi))
        norm = mcolors.Normalize(vmin if vmin is not None else lo, vmax if vmax is not None else hi)
        mapper = cm.ScalarMappable(norm, plt.get_cmap(cmap))
        facecolors = [mapper.to_rgba(v) if np.isfinite(v) else (0.8, 0.8, 0.8, 1.) for v in values]
    else:
        raise ValueError("color: 'ipf', 'grain' or 'quantity'")
    facecolors = dict(zip(table.index, facecolors))
    for x, label in enumerate(labels):
        if label not in pos_of_label:
            continue
        core = table[table['position'] == pos_of_label[label]]
        if not len(core):
            continue
        top = core['depth_min'].to_numpy(float).copy()
        bottom = np.maximum(core['depth_max'].to_numpy(float), top + min_height)
        centre = core['depth'].to_numpy(float).copy()
        small = core['depth_max'].to_numpy(float) - top < min_height
        top[small], bottom[small] = centre[small] - min_height / 2, centre[small] + min_height / 2
        lanes, nb = _lanes(top, bottom)
        w = width / nb
        for k, (index, row) in enumerate(core.iterrows()):
            x0 = x - width / 2 + lanes[k] * w
            seen = match and bool(row.get('seen_in_map', False))
            ax.add_patch(Rectangle((x0, top[k]), w, bottom[k] - top[k], facecolor=facecolors[index],
                                   edgecolor='limegreen' if seen else 'k', lw=2. if seen else 0.4,
                                   hatch=hatch.get(row['material']), zorder=2 + seen))
            if names and isinstance(row.get('grain_name'), str) and bottom[k] - top[k] > 2.5 and nb <= 3:
                ax.text(x0 + w / 2, (top[k] + bottom[k]) / 2, row['grain_name'].split()[-1], fontsize=6,
                        ha='center', va='center', rotation=90, zorder=4)
    depth_min = np.nanmin(table['depth_min']) if len(table) else 0.
    depth_max = np.nanmax(table['depth_max']) if len(table) else 1.
    lo, hi = depth_range if depth_range is not None else (depth_min - 2, depth_max + 2)
    ax.set_ylim(hi, lo)
    ax.set_xlim(-0.7, len(labels) - 0.3)
    ax.axhline(0., color='0.4', lw=0.8, ls='--', zorder=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel('depth below the depth zero of the wires calibration (µm)')
    ax.set_xlabel('core (point)')
    handles = [Patch(facecolor='w', edgecolor='k', hatch=h, label=m) for m, h in hatch.items()
               if m in set(table['material'])]
    handles += [Patch(facecolor='w', edgecolor='k', label=m) for m in sorted(set(table['material']) - set(hatch))]
    if match and 'seen_in_map' in table and table['seen_in_map'].any():
        handles.append(Patch(facecolor='w', edgecolor='limegreen', lw=2, label='also in the map pixel'))
    ax.legend(handles=handles, fontsize=7, loc='lower right')
    if color == 'quantity':
        from LaueTools.Daxm import grains3d as G3
        ax.figure.colorbar(mapper, ax=ax, shrink=0.8, label=G3.label(quantity))
    ax.set_title(title or ({'ipf': f'core logs, colour: IPF-{axis.upper()} of each grain', 'grain': 'core logs, colour: grain',
                            'quantity': f'core logs, colour: {quantity}'}[color]), fontsize=9)
    return ax


def plot_cores_on_map(grid: MapGrid, values, points, obs=None, ax=None, material: str = 'Zr', labels: bool = True,
                      trace_depth: Optional[float] = 30., beam_sign: int = 1, tilt: float = TILT, axis: str = 'z',
                      markersize: float = 70, zoom: bool = False, **imshow):
    """the map (values per image: scalar, or RGB colours (nb images, 3) e.g. IPF of the best grain) with the cores:
    marker filled with the IPF colour (axis) of the dominant grain of the material in the core (most spots; white:
    none), edge green if this grain is also found in the map pixel (seen_in_map), red if not, black if unknown;
    dashed line: trace of the core in the sample frame from the depth zero to trace_depth (µm): a source at depth z is
    at Y + beam_sign z / tan(tilt) from the point (beam in the Y-Z plane, as Daxm/grains3d)"""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 7), layout='constrained')
    im = grid.show(values, ax=ax, **imshow)
    if np.asarray(values).ndim == 1:
        ax.figure.colorbar(im, ax=ax, shrink=0.7)
    inside = [grid.contains(x, y, 3 * grid.step) for x, y in zip(points['xech_um'], points['yech_um'])]
    shown = points[inside]
    for p in shown.itertuples():
        face, edge = 'w', 'k'
        if obs is not None:
            core = obs[(obs['position'] == p.position) & (obs['material'] == material)]
            if len(core):
                best = core.loc[[core['nb_spots'].idxmax()]]
                face = tuple(np.nan_to_num(ipf_colors(best, axis)[0], nan=0.6))
                if 'seen_in_map' in best and best['map_misorientation'].notna().iloc[0]:
                    edge = 'limegreen' if bool(best['seen_in_map'].iloc[0]) else 'red'
        if trace_depth:
            dy = beam_sign * trace_depth / np.tan(np.radians(tilt))
            ax.plot([p.xech_um, p.xech_um], [p.yech_um, p.yech_um + dy], ls='--', color='w', lw=0.7, alpha=0.8)
        ax.scatter([p.xech_um], [p.yech_um], s=markersize, c=[face], edgecolors=edge, linewidths=1.8, zorder=5)
        if labels:
            ax.annotate(p.label, (p.xech_um, p.yech_um), xytext=(4, 4), textcoords='offset points', fontsize=7,
                        color='w', zorder=6, bbox=dict(boxstyle='round,pad=0.1', fc='k', alpha=0.4, lw=0))
    if zoom and len(shown):
        margin = 3 * grid.step + (trace_depth or 0) / np.tan(np.radians(tilt))
        ax.set_xlim(shown['xech_um'].min() - margin, shown['xech_um'].max() + margin)
        ax.set_ylim(shown['yech_um'].min() - margin, shown['yech_um'].max() + margin)
    ax.set_title(f'{grid.name}: {len(shown)} cores\nmarker: IPF-{axis.upper()} of the dominant {material} grain; '
                 f'edge green / red: found / not found in the map pixel', fontsize=8)
    return ax


def plot_core_profiles(obs, label: str, quantities: Sequence[str] = ('eps_sample_xx', 'eps_sample_yy', 'eps_sample_zz',
                                                                     'von_mises', 'c'),
                       materials: Optional[Sequence[str]] = None, map_values: bool = True, figsize=None):
    """quantities vs depth along one core (label): each observation a vertical segment depth_min - depth_max at its
    value, one colour per grain (grain_name, else per observation); map_values: values of the matched grain of the map
    pixel (match_cores_to_map(): columns map_<quantity>) as a dashed vertical line of the same colour"""
    import matplotlib.pyplot as plt
    from LaueTools.Daxm import grains3d as G3
    core = obs[obs['label'] == label]
    if materials is not None:
        core = core[core['material'].isin(materials)]
    quantities = [q for q in quantities if q in core]
    fig, axes = plt.subplots(1, max(len(quantities), 1), figsize=figsize or (2.4 * max(len(quantities), 1), 4.5),
                             sharey=True, squeeze=False, layout='constrained')
    names = core['grain_name'] if 'grain_name' in core else core['material'] + ' ' + core.index.astype(str)
    palette = plt.get_cmap('tab10')
    colour_of = {n: palette(k % 10) for k, n in enumerate(dict.fromkeys(names))}
    for ax, q in zip(axes[0], quantities):
        for (index, row), name in zip(core.iterrows(), names):
            c = colour_of[name]
            ax.plot([row[q], row[q]], [row['depth_min'], row['depth_max']], color=c, lw=3, solid_capstyle='butt')
            ax.plot(row[q], row['depth'], 'o', color=c, ms=3)
            if map_values and f'map_{q}' in row and np.isfinite(row[f'map_{q}']) and row.get('seen_in_map', False):
                ax.axvline(row[f'map_{q}'], color=c, ls='--', lw=0.8)
        ax.set_xlabel(G3.label(q), fontsize=8)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_ylabel('depth (µm)')
    handles = [plt.Line2D([], [], color=c, lw=3, label=n) for n, c in colour_of.items()]
    if handles:
        axes[0, -1].legend(handles=handles, fontsize=7, loc='best')
    fig.suptitle(f'core {label}: quantities vs depth (dashed: same grain in the map pixel)', fontsize=9)
    return fig


def plot_footprints(foot, grid: MapGrid, points, label: str, background=None, min_spots: int = 10,
                    max_panels: int = 8, trace_depth: Optional[float] = None, beam_sign: int = 1, tilt: float = TILT):
    """map pixels around the core `label` where each of its DAXM grains is found (map_from_cores(), footprints()):
    one panel per grain (seed), colour: nb of indexed spots of the grain in the pixel (at least min_spots); background:
    values per image drawn in grey (e.g. nb of indexed spots of the map); cross: the core; dashed: its trace in depth"""
    import matplotlib.pyplot as plt
    p = points.set_index('label').loc[label]
    sub = foot[(foot['label'] == label) & foot['seed'].notna() & (foot['nb_spots'] >= min_spots)]
    seeds = list(sub.groupby('seed')['nb_spots'].sum().sort_values(ascending=False).index)[:max_panels]
    ncols = min(4, max(len(seeds), 1))
    nrows = int(np.ceil(max(len(seeds), 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.4 * nrows), squeeze=False, layout='constrained')
    radius = float(foot.loc[foot['label'] == label, 'distance_um'].max()) if (foot['label'] == label).any() else 5.
    vmax = float(sub['nb_spots'].max()) if len(sub) else 1.
    for ax, seed in zip(axes.flat, seeds):
        if background is not None:
            grid.show(background, ax=ax, cmap='Greys', alpha=0.35)
        s = sub[sub['seed'] == seed]
        sc = ax.scatter(s['xech_um'], s['yech_um'], c=s['nb_spots'], cmap='viridis', vmin=min_spots, vmax=vmax,
                        marker='s', s=(72. * grid.step / (2.2 * radius) * 3.4) ** 2 * 0.9, edgecolors='none')
        ax.plot(p['xech_um'], p['yech_um'], 'r+', ms=12, mew=1.5)
        if trace_depth:
            ax.plot([p['xech_um']] * 2, [p['yech_um'], p['yech_um'] + beam_sign * trace_depth / np.tan(np.radians(tilt))],
                    'r--', lw=0.8)
        ax.set_xlim(p['xech_um'] - radius - grid.step, p['xech_um'] + radius + grid.step)
        ax.set_ylim(p['yech_um'] - radius - grid.step, p['yech_um'] + radius + grid.step)
        ax.set_aspect('equal')
        ax.set_title(f'{seed}: {len(s)} pixels', fontsize=8)
        ax.set_xlabel('xech (µm)', fontsize=8)
        ax.set_ylabel('yech (µm)', fontsize=8)
        fig.colorbar(sc, ax=ax, shrink=0.75, label='nb of spots')
    for ax in axes.flat[len(seeds):]:
        ax.axis('off')
    fig.suptitle(f'core {label}: footprints in the map of its DAXM grains', fontsize=9)
    return fig
