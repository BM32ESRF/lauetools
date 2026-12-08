"""Orientation clustering + strain refinement of every grain (cluster) on ALL the images of a map

After an indexation of a polycrystal map (e.g. indexing_pairs_refine.index_map(), results in <map>/<name>):

1. orientation clustering of the valid grains of each material (pairs_refine_report.cluster_material(): spatially
   connected, misorientation < threshold, lattice symmetry), clusters >= min_cluster_size matrices
2. representative matrix of each grain-cluster: mean orientation of its symmetry-aligned matrices
3. screening: matching rate of the representative matrices of all the clusters on every image of the map, at once
   (matchingrate_gpu, GPU or cpu torch): (cluster, image) pairs with >= min_matches simulated spots closer than
   ang_tol and >= min_rate of its simulated spots matched are kept (calibrated on a Cr/Zr map: valid
   refined grains have rates >= 0.37 (Zr) / 0.63 (Cr), failed ones ~0.2; default min_rate DEFAULT_MIN_RATE
   = Cr 0.6 (2026-11-26: with 0.35 only 8.6 % of the Cr refinements gave a valid grain), Zr 0.40 (2026-11-27:
   0.35-0.40 gave 2 % of valid grains, 40 % of the Zr refinements, 1.8 % of the distinct Zr grains lost)) (testing every cluster on every image with a full refinement would be clusters x images fits)
4. strain refinement (indexing_batch.refine_grains(): check orientation, then refinement of the deviatoric strain
   with the refinement steps of the configuration) of each kept pair, starting from the local matrix of the grain at
   this image if it is a point of the cluster, else from the representative matrix
   multigrain (option of refine_clusters_map(), maps of twins / variants / grains sharing spots, see multigrain.py):
   at each image the screened grain-clusters are only candidates, kept while they explain enough spots not explained by
   the clusters kept before (all the spots, chance level of random orientations: a nearly equivalent orientation of
   a kept cluster, e.g. a 180 deg pseudo-symmetric one, is rejected), pseudo-symmetric settings corrected, and each
   kept grain is refined without the spots close (tol_exclusive pixels) to the predicted spots of the other ones
   (refine_grains_multigrain(), same layout of the results)
5. table of the refined grains (valid: >= MIN_SPOTS indexed spots, pixdev <= MAX_PIXDEV) with the deviatoric strain
   in the sample frame, maps and report (PNG + PDF), maps drawn with the y motor vertical (generaltools.map_transposed)

    from LaueTools import cluster_strain_refinement as CSR
    CSR.refine_clusters_map('<map>/configs/indexing.yaml', name='pairs_refine_v2')

Results in <map>/<name>/grain_refinement/: <material>/grain_###/*.fit, grains_<material>.csv, screening_<material>.npz,
report/*.png + report_*.pdf, summary.json. Only .cor files and results folders (PROCESSED_DATA) are read.

6. write_refined_fitfiles(): the refined grains as usual .fit files per image in <map>/<name>/fitfiles_<material>_refined
   (same layout as the indexing .fit files, see indexing_batch.fitfile_path()): at each image the distinct valid
   grains sorted by nb of indexed spots, g0 = dominant grain, plus the valid grains of the indexing that belong to no
   grain-cluster (not refined again, kept as they are); refined_index.csv: origin of each file. These folders are
   the default .fit folders of the notebooks (indexing_batch.default_fit_folder()). The .fit files of the indexing
   are never modified.

7. optional final step (spot_rejection='lmeds+rls' (recommended: LMedS + reclassification) / 'lmeds' / 'lmeds+loo' / 'loo'): rejection of the suspicious spots of every
   refined grain (spot_selection.reject_spots(): least median of squares on analytic 4-spot solutions and/or
   leave-one-out residuals), .cor file of the grain restricted to the kept spots (<material>_corfiles) and LaueTools
   refit (all-spots refinement kept in <material>_allspots). Strain noise between neighbouring points of a Cr/Zr map: Zr
   4.2 -> 2.2e-4, Cr 2.6 -> 2.2e-4 ('lmeds'; leave-one-out after it adds nothing significant); whole map scan0006:
   'lmeds+rls' Zr 2.23e-4, Cr 2.48e-4 (LMedS alone 2.33 / 2.60) and reproducible (LMedS alone: 30 % of the Zr
   grain-images change with the random draw of quadruplets). Results already computed: reject_spots_results() (new folder
   <out_name>_<method>), reject_spots_indexed_map() for the maps of the notebooks 1 ... 1d / quickstart.

Maps indexed outside indexing_pairs_refine (notebooks 1 ... 1d, quickstart): fit_folders={material: folder}, e.g.
    CSR.refine_clusters_map(configfile, fit_folders={'MgO': cfg['output']['fit_folder']})
results in <parent of the fit folder>/grain_refinement and fitfiles_<material>_refined.
"""
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np

from LaueTools.pairs_refine_report import MIN_SPOTS, MAX_PIXDEV, cluster_material, map_frame

# screening: min matching rate of a representative matrix on an image to refine it there (other materials: 0.35)
DEFAULT_MIN_RATE = {'Cr': 0.6, 'Zr': 0.40}
# min nb of map points of a grain-cluster, for a map step of 1 x 1 micron (see min_cluster_size_for_steps)
DEFAULT_MIN_CLUSTER_SIZE = {'Cr': 3, 'Zr': 15}
MIN_CLUSTER_SIZE_FLOOR = 3


def min_cluster_size_for_steps(size_1um: int, stepsizes) -> int:
    """min nb of points of a grain-cluster for a map of steps stepsizes (micron): the size tuned for 1 x 1 micron
    steps scaled by the area of a map point (a grain covers fewer points on a coarser map), at least
    MIN_CLUSTER_SIZE_FLOOR. E.g. Zr 15 at 1 x 1 micron, 3 at 2.75 x 5 micron"""
    try:
        area = abs(float(stepsizes[0]) * float(stepsizes[1]))
    except (TypeError, ValueError, IndexError):
        return int(size_1um)
    if not area > 0:
        return int(size_1um)
    return int(max(min(size_1um, MIN_CLUSTER_SIZE_FLOOR), round(size_1um / max(area, 1.))))


def reliability_index(nb_indexed, pixdev, n_ref: float, pixdev_ref: float = 0., pixdev_max: float = MAX_PIXDEV):
    """reliability of the strain / lattice parameters of a refined grain, in [0, 1]:
    RI = min(1, nb_indexed / n_ref) x clip((pixdev_max - pixdev) / (pixdev_max - pixdev_ref), 0, 1)
    (more indexed spots and a smaller pixel deviation: better determined deviatoric strain). n_ref, pixdev_ref:
    nb of indexed spots and pixel deviation of a well-determined grain of the material in this map (e.g. 90th
    percentile of the nb of spots and 10th percentile of the pixel deviation of the valid grains): such grains have
    RI = 1, RI = 0 at pixdev_max (validity limit)"""
    nb, pd_ = np.asarray(nb_indexed, float), np.asarray(pixdev, float)
    span = max(pixdev_max - pixdev_ref, 1e-6)
    return np.clip(nb / max(n_ref, 1.), 0, 1) * np.clip((pixdev_max - pd_) / span, 0, 1)


def reliability_map(ax, values, reliability, frame: dict, cmap='inferno', vmin=None, vmax=None, title='',
                    label='', grey: float = 0.82, threshold: Optional[float] = None):
    """map of a structural quantity (values, (npoints,) in image order) combined with the reliability index
    (same shape, 0..1). threshold None: color faded to grey where RI is low, rgb = RI x color(value) + (1 - RI) x
    grey; threshold t: full color where RI >= t, uniform grey where RI < t (filtered out), the fraction of the
    points kept is added to the title. White: no value. frame: pairs_refine_report.map_frame() (y motor vertical).
    A colorbar of the values is added. Returns the fraction of the points with a value kept"""
    import matplotlib.pyplot as plt
    from matplotlib import colors, cm
    nslow_nfast = frame['shape'] if 'shape' in frame else None
    v = np.asarray(values, float)
    r = np.nan_to_num(np.asarray(reliability, float), nan=0.)
    norm = colors.Normalize(vmin=np.nanmin(v) if vmin is None else vmin, vmax=np.nanmax(v) if vmax is None else vmax)
    cm_ = plt.get_cmap(cmap)
    rgb = cm_(norm(np.nan_to_num(v, nan=norm.vmin)))[:, :3]
    kept = 1.
    if threshold is None:
        rgb = r[:, None] * rgb + (1 - r[:, None]) * grey
    else:
        low = np.isfinite(v) & (r < threshold)
        rgb[low] = grey
        kept = float(1 - low.sum() / max(np.isfinite(v).sum(), 1))
        title = f'{title} (RI >= {threshold:g}: {100 * kept:.0f}% of the points)'
    rgb[~np.isfinite(v)] = 1.
    img = rgb.reshape(*nslow_nfast, 3)
    ax.imshow(frame['view'](img), origin='lower', extent=frame['extent'], interpolation='nearest', aspect='equal')
    ax.set_title(title, fontsize=8)
    frame['labels'](ax)
    sm = cm.ScalarMappable(norm=norm, cmap=cm_)
    cb = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.03, label=label)
    cb.ax.tick_params(labelsize=7)
    cb.formatter.set_useOffset(False)
    cb.update_ticks()
    return kept


def representative_matrices(result, analyzer, min_size: int = 1) -> Dict[int, dict]:
    """{cluster id: {'mean': mean orientation (3x3 rotation, symmetry-aligned average), 'points', 'size',
    'std_deg', 'local': {image: UB of the cluster at this image (most indexed spots), aligned to the cluster
    reference}}} of the clusters with >= min_size matrices"""
    from LaueTools import orientationclustering as OC
    aligned = OC.align_to_cluster_reference(result, analyzer)
    out = {}
    for s in result.get_cluster_stats(analyzer):
        if s.size < min_size:
            continue
        local = {}
        for i in s.matrix_indices:
            img = int(analyzer.image_indices[i])
            if img not in local or analyzer.nb_indexed[i] > analyzer.nb_indexed[local[img]]:
                local[img] = i
        out[s.cluster_id] = {'mean': np.asarray(s.mean_orientation, float), 'points': int(s.nb_pixels),
                             'size': int(s.size), 'std_deg': float(s.std_orientation),
                             'local': {img: np.asarray(aligned[i], float) for img, i in local.items()}}
    return out


def detector_dict(corfile: Union[str, Path]) -> dict:
    """detector parameters of matchingrate_gpu (kf_direction, detectorparameters, detectordiameter) from a .cor file"""
    from LaueTools import IOLaueTools as IOLT
    d = IOLT.readfile_cor(str(corfile), output_CCDparamsdict=True)
    ccd = d[-1] if isinstance(d[-1], dict) else {}
    calib = (ccd.get('CCDCalibParameters') or ccd.get('detectorparameters')
             or [ccd[k] for k in ('dd', 'xcen', 'ycen', 'xbet', 'xgam')])
    dim = ccd.get('framedim') or (2048, 2048)
    pix = float(ccd.get('pixelsize') or 0.0734)
    return {'kf_direction': ccd.get('kf_direction', 'Z>0'), 'detectorparameters': [float(v) for v in calib],
            'detectordiameter': float(ccd.get('detectordiameter') or max(dim) * pix)}


def image_index(corfile: Union[str, Path], prefix: str) -> int:
    m = re.search(rf'{re.escape(prefix)}(\d+)\.cor$', Path(corfile).name)
    if m is None:
        raise ValueError(f'{corfile}: no image index after prefix {prefix}')
    return int(m.group(1))


def screen_clusters(corfiles: Sequence[str], prefix: str, material: str, matrices: np.ndarray, emax: float,
                    ang_tol: float = 0.5, nspots: Optional[int] = None, device: Optional[str] = None,
                    batch: int = 2000, verbose: bool = True):
    """(images (n,), nb_close (n, K) int16, nb_theo (n, K) int16) of the K matrices on each .cor file (matching rates
    on the GPU if any, else cpu torch); nspots: only the nspots most intense spots of each image (None: all)"""
    from LaueTools import IOLaueTools as IOLT
    from LaueTools import matchingrate_gpu as MRG
    device = device or MRG.default_device()
    det = detector_dict(corfiles[0])
    g = MRG.get(material, 5., float(emax), det, None, device)
    K = len(matrices)
    nc = np.zeros((len(corfiles), K), np.int16)
    nt = np.zeros((len(corfiles), K), np.int16)
    imgs = np.zeros(len(corfiles), int)
    t0 = time.time()
    for n, f in enumerate(corfiles):
        imgs[n] = image_index(f, prefix)
        d = IOLT.readfile_cor(str(f))
        k = len(d[1]) if nspots is None else min(nspots, len(d[1]))
        tth, chi = 2 * np.asarray(d[1][:k], float), np.asarray(d[2][:k], float)
        for a in range(0, K, batch):
            c, t = g.count(matrices[a:a + batch], tth, chi, ang_tol=ang_tol)
            nc[n, a:a + batch], nt[n, a:a + batch] = c, t
        if verbose and (n + 1) % 2000 == 0:
            print(f'   screening {material}: {n + 1}/{len(corfiles)} images, {time.time() - t0:.0f} s', flush=True)
    return imgs, nc, nt


def _screen_chunk(args):
    corfiles, prefix, material, matrices, emax, ang_tol, device, threads = args
    import torch
    if threads:
        torch.set_num_threads(threads)
    if device.startswith('cuda'):
        torch.cuda.set_device(torch.device(device))
    return screen_clusters(corfiles, prefix, material, matrices, emax, ang_tol, device=device, verbose=False)


def screen_clusters_parallel(corfiles: Sequence[str], prefix: str, material: str, matrices: np.ndarray, emax: float,
                             ang_tol: float = 0.5, device: Optional[str] = None, nb_cpus: Optional[int] = None,
                             threads_per_process: int = 4):
    """screen_clusters() on all the GPUs (one process per GPU) or, without GPU (device 'cpu'), on nb_cpus cpus
    (nb_cpus // threads_per_process processes of threads_per_process torch threads)"""
    import multiprocessing as mp
    from LaueTools import matchingrate_gpu as MRG
    device = device or MRG.default_device()
    if device.startswith('cuda'):
        import torch
        ndev = torch.cuda.device_count() if device == 'cuda' else 1
        devices = [f'cuda:{k}' for k in range(ndev)] if device == 'cuda' else [device]
        threads = 0
    else:
        nproc = max(1, (nb_cpus or mp.cpu_count()) // threads_per_process)
        devices, threads = ['cpu'] * nproc, threads_per_process
    n = len(devices)
    if n == 1:
        return screen_clusters(corfiles, prefix, material, matrices, emax, ang_tol, device=devices[0])
    chunks = [list(corfiles[k::n]) for k in range(n)]
    with mp.get_context('spawn').Pool(n) as pool:
        res = pool.map(_screen_chunk, [(c, prefix, material, matrices, emax, ang_tol, d, threads)
                                       for c, d in zip(chunks, devices) if c])
    imgs = np.concatenate([r[0] for r in res])
    order = np.argsort(imgs)
    return (imgs[order], np.concatenate([r[1] for r in res])[order], np.concatenate([r[2] for r in res])[order])


LATTICE_KEYS = ('a', 'b', 'c', 'alpha', 'beta', 'gamma')


def _lattice_row(grain: dict) -> dict:
    """lattice parameters a b c (Angstrom) alpha beta gamma (deg) of a grain read by OC.read_fitfile_grains
    ('#new lattice parameters' of the .fit file: deviatoric strain fit, a fixed to the reference value)"""
    lp = grain['props'].get('latticeparams')
    if lp is None or len(lp) < 6:
        return {}
    return dict(zip(LATTICE_KEYS, (float(x) for x in np.asarray(lp, float)[:6])))


def _lattice_task(task):
    from LaueTools import orientationclustering as OC
    folder, prefix, images = task
    found = {}
    for fp in Path(folder).glob('*_g0.fit'):
        mm = re.search(rf'{re.escape(prefix)}(\d+)_g0\.fit$', fp.name)
        if mm is None or int(mm.group(1)) not in images:
            continue
        try:
            grains = OC.read_fitfile_grains(fp)
        except (OSError, ValueError, IndexError):
            continue
        if grains:
            found[int(mm.group(1))] = _lattice_row(grains[0])
    return folder, found


def add_lattice_parameters(rows, gfold: Union[str, Path], prefix: str, nb_cpus: int = 16):
    """add the lattice parameters columns (LATTICE_KEYS) to a grain table (pandas, columns cluster, image) by
    reading the .fit files gfold/grain_###/ (grain tables written before the lattice columns existed)"""
    from multiprocessing import get_context
    rows = rows.copy()
    tasks = [(str(Path(gfold) / f'grain_{int(cid):03d}'), prefix, set(int(i) for i in g['image']))
             for cid, g in rows.groupby('cluster')]
    with get_context('spawn').Pool(max(1, min(nb_cpus, len(tasks)))) as pool:
        res = dict(pool.map(_lattice_task, tasks, chunksize=max(1, len(tasks) // (4 * nb_cpus))))
    for k in LATTICE_KEYS:
        rows[k] = [res[str(Path(gfold) / f'grain_{int(c):03d}')].get(int(i), {}).get(k, np.nan)
                   for c, i in zip(rows['cluster'], rows['image'])]
    return rows


DUPLICATE_ANGLE = 0.5


def pseudo_symmetry_operators(material: str) -> np.ndarray:
    """rotations of the lattice of the material (orientationclustering.lattice_rotations(): exact for every crystal
    system). NB: the '30 deg about c' twins of Zr found on 2026-11-26 (24 % of the refined grains, all spots shared,
    same pixdev) were not a Laue pseudo-symmetry but the same crystal in two settings related by a 2-fold axis
    perpendicular to c, missed by the former hexagonal operators"""
    from LaueTools import orientationclustering as OC
    return OC.lattice_rotations(reference_lattice(material, [[1, 1, 1, 90, 90, 90]]))


def add_screening_rate(rows, results: Union[str, Path], material: str):
    """column 'rate' (matching rate of the screening of the cluster at the image, screening_<material>.npz of the
    results folder) of a grain table (cluster, image); NaN if unknown"""
    rows = rows.copy()
    f = Path(results) / f'screening_{material}.npz'
    rows['rate'] = np.nan
    if f.is_file() and len(rows):
        z = np.load(f)
        rate = z['nb_close'] / np.maximum(z['nb_theo'], 1)
        ri = {int(i): k for k, i in enumerate(z['images'])}
        ci = {int(c): k for k, c in enumerate(z['clusters'])}
        rows['rate'] = [rate[ri[int(i)], ci[int(c)]] if int(i) in ri and int(c) in ci else np.nan
                        for c, i in zip(rows['cluster'], rows['image'])]
    return rows


def flag_duplicates(rows, material: str, max_angle: float = DUPLICATE_ANGLE) -> np.ndarray:
    """bool array (len(rows)): valid refined grain whose orientation is within max_angle (deg) of another valid
    grain of the same image, with the exact rotations of the lattice (pseudo_symmetry_operators()): the same crystal
    reached from two grain-clusters (e.g. two settings of a hexagonal grain). The grain kept: most indexed spots,
    then highest screening matching rate (column 'rate' if present), then smallest pixdev. Columns used: image, nb_indexed, valid, UB
    [, rate, pixdev]"""
    from LaueTools import orientationclustering as OC
    rows = rows.reset_index(drop=True)
    dup = np.zeros(len(rows), bool)
    if not len(rows):
        return dup
    ops = pseudo_symmetry_operators(material)
    keys = ['image', 'nb_indexed'] + [k for k in ('rate', 'pixdev') if k in rows]
    order = [True, False] + [False if k == 'rate' else True for k in keys[2:]]
    v = rows[rows['valid'].astype(bool)].sort_values(keys, ascending=order)
    rot = OC.orthonormalize(np.array([json.loads(u) for u in v['UB']], float).reshape(-1, 3, 3))
    pos = {k: n for n, k in enumerate(v.index)}
    for _, g in v.groupby('image', sort=False):
        if len(g) < 2:
            continue
        ids = [pos[k] for k in g.index]
        kept = [ids[0]]
        for k, i in zip(g.index[1:], ids[1:]):
            ang, _ = OC.misorientation(np.repeat(rot[i][None], len(kept), 0), rot[kept], ops)
            if ang.min() <= max_angle:
                dup[k] = True
            else:
                kept.append(i)
    return dup


def reference_lattice(material: str, values=None) -> np.ndarray:
    """reference lattice parameters of the material (dict_LaueTools), else the median of values (n, 6)"""
    from LaueTools import dict_LaueTools as DL
    ref = DL.dict_Materials.get(material)
    if ref is not None:
        return np.asarray(ref[1], float)
    return np.nanmedian(np.asarray(values, float), axis=0)


# error bars (1 sigma, random part: noise of the spot positions) of the grain tables, from the jacobian of the strain
# refinement (strain_uncertainty.py): columns <key>_err; LAUETOOLS_GRAIN_ERROR_BARS=0 to skip them (~20 ms per .fit file)
GRAIN_ERROR_BARS = os.environ.get('LAUETOOLS_GRAIN_ERROR_BARS', '1') == '1'
_ERR_VOIGT = {'exx': 0, 'eyy': 1, 'ezz': 2, 'eyz': 3, 'exz': 4, 'exy': 5}


def grain_error_bars(fitfile: Union[str, Path], key_material: Optional[str] = None) -> dict:
    """error bars of the columns of a grain table for one .fit file: exx_err ... eyz_err, eq_vm_err (deviatoric strain
    in the sample frame, absolute unit as the columns exx ...), b_err, c_err (Angstrom, a fixed), alpha_err, beta_err,
    gamma_err (deg), rot_err (deg, rms of the 3 rotation components), s_px (rms of the residues). {} if it fails"""
    from LaueTools import strain_uncertainty as SU
    try:
        r = SU.fitfile_uncertainty(fitfile, key_material=key_material)
    except Exception:
        return {}
    e = r['random']
    out = {f'{k}_err': 1e-3 * float(e['devstrain_sample'][i]) for k, i in _ERR_VOIGT.items()}
    out['eq_vm_err'] = 1e-3 * float(e['equivalent'][0])
    a = float(r['latticeparams'][0])   # reference length a (Angstrom), fixed in the deviatoric fit
    out.update({'b_err': a * float(e['lattice'][0]), 'c_err': a * float(e['lattice'][1]),
                'alpha_err': float(e['lattice'][2]), 'beta_err': float(e['lattice'][3]),
                'gamma_err': float(e['lattice'][4]), 'rot_err': float(np.sqrt(np.sum(e['rotation'] ** 2))),
                's_px': float(r['s_px'])})
    return out


def _read_grain_fits(task):
    from LaueTools import orientationclustering as OC
    cid, folder, prefix = task[:3]
    error_bars = task[3] if len(task) > 3 else GRAIN_ERROR_BARS
    rows = []
    for fp in sorted(Path(folder).glob('*_g0.fit')):
        m = re.search(rf'{re.escape(prefix)}(\d+)_g0\.fit$', fp.name)
        if m is None:
            continue
        try:
            grains = OC.read_fitfile_grains(fp)
        except (OSError, ValueError, IndexError):
            continue
        if not grains:
            continue
        g = grains[0]
        e = g['props'].get('strain_sample')
        row = {'cluster': cid, 'image': int(m.group(1)), 'nb_indexed': int(g['nb_indexed']),
               'pixdev': float(g['pixdev']) if g['pixdev'] is not None else np.nan}
        if e is not None:
            e = np.asarray(e, float)
            dev = e - np.trace(e) / 3 * np.eye(3)
            row.update({'exx': e[0, 0], 'eyy': e[1, 1], 'ezz': e[2, 2], 'exy': e[0, 1], 'exz': e[0, 2],
                        'eyz': e[1, 2], 'eq_vm': float(np.sqrt(2. / 3. * np.sum(dev * dev)))})
        row.update(_lattice_row(g))
        if error_bars:
            row.update(grain_error_bars(fp))
        row['UB'] = json.dumps(np.round(np.asarray(g['UB'], float), 7).tolist())
        rows.append(row)
    return rows


# acceptance of grain_stacking.load_map_grains() for the grains of the grain-cluster refinement (<results>/<material>):
# the same criteria as the grain tables (valid grains), no misorientation check (done by the screening)
MAP_GRAINS_ACCEPTANCE = dict(min_nb_indexed=MIN_SPOTS, max_pixdev=MAX_PIXDEV, max_misorientation=None,
                             duplicate_angle=DUPLICATE_ANGLE)


def refined_grains_folder(fit_folder: Union[str, Path]) -> Optional[Path]:
    """<results>/<material> (grain_###/ folders: each grain refined on all the images where it is found) of a
    folder written by write_refined_fitfiles() (refined_info.json), else None. Readable with
    grain_stacking.load_map_grains(folder, invmapdims, prefix, **MAP_GRAINS_ACCEPTANCE)"""
    info = Path(fit_folder) / 'refined_info.json'
    if not info.is_file():
        return None
    d = json.loads(info.read_text())
    folder = Path(d['results']) / d['material']
    return folder if folder.is_dir() else None


def refined_fit_folder(root: Union[str, Path], material: str, suffix: str = '') -> Path:
    """<root>/fitfiles_<material>_refined<suffix>: .fit files per image of the refined grains
    (write_refined_fitfiles()); suffix e.g. '_v3' for a new folder next to the previous ones"""
    return Path(root) / f'fitfiles_{material}_refined{suffix}'


def _write_refined_task(task):
    """copy of a .fit file as grain k of its image: '#grainIndex' block set to G_k, origin line after the header"""
    dest, src, k, origin = task
    txt = Path(src).read_text()
    txt = re.sub(r'#grainIndex\n#G_\d+', f'#grainIndex\n#G_{k}', txt, count=1)
    head = txt.split('\n', 2)
    txt = '\n'.join(head[:2] + [origin] + head[2:]) if len(head) == 3 else origin + '\n' + txt
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    Path(dest).write_text(txt)
    return 1


def write_refined_fitfiles(config: Union[str, Path], name: str = 'pairs_refine_v2',
                           out_name: str = 'grain_refinement', materials: Optional[Sequence[str]] = None,
                           root: Optional[Union[str, Path]] = None, include_unclustered: bool = True,
                           max_angle: float = DUPLICATE_ANGLE, nb_cpus: int = 16,
                           verbose: bool = True, suffix: str = '') -> Dict[str, Path]:
    """.fit files per image of the grains refined by refine_clusters_map(), in <root>/fitfiles_<material>_refined
    (root default <map>/<name>), with the layout of the .fit files of the configuration (IB.fitfile_path()), so that
    every reader of .fit folders (notebooks 2, 3, 4, quickstart, map_workflow) uses them as usual.

    At each image: the distinct valid refined grains (not 'duplicate'), plus (include_unclustered) the valid grains of
    the indexing that are in no grain-cluster and farther than max_angle (deg, lattice symmetry) from all the refined
    grains of the image (copied as they are). Sorted by nb of indexed spots (then pixdev): g0 = DOMINANT grain.
    Each file is a copy of its source with '#grainIndex' set to G_<k> and an '#Origin: ...' line (line 3).
    refined_index.csv: image, grain, origin, cluster, nb_indexed, pixdev, source of each file. An existing folder
    is renamed <folder>_previous_<date> (never deleted). The .fit files of the indexing are never modified.
    suffix: folder fitfiles_<material>_refined<suffix> (e.g. '_v3': new folder, the previous ones untouched).
    Returns {material: folder}"""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    from LaueTools import indexing_batch as IB
    from LaueTools import indexing_pairs_refine as PR
    from LaueTools import orientationclustering as OC
    cfg = IB.load_config(config)
    folder = Path(root) if root else PR.map_folder(config) / name
    if 'RAW_DATA' in folder.parts:
        raise PermissionError('results are written in PROCESSED_DATA, never in RAW_DATA')
    out = folder / out_name
    summary = json.loads((out / 'summary.json').read_text())
    scan = cfg['scan']
    prefix, nd = scan['prefix'], scan['nbdigits']
    npts = int(scan['mapdims'][0]) * int(scan['mapdims'][1])
    lay = IB.fitfiles_layout(cfg)
    sources = summary.get('fit_folders') or {}
    done = {}
    for m in list(materials or summary.get('materials', {})):
        t0 = time.time()
        csv = out / f'grains_{m}.csv'
        if not csv.exists():
            continue
        df = pd.read_csv(csv)
        if not len(df):
            continue
        df = add_screening_rate(df, out, m)
        df['duplicate'] = flag_duplicates(df, m)   # lattice symmetry + pseudo-symmetry, best screening rate kept
        v = df[df['valid'].astype(bool) & ~df['duplicate'].astype(bool)]
        tab = pd.DataFrame({'image': v['image'].astype(int), 'cluster': v['cluster'].astype(int),
                            'nb_indexed': v['nb_indexed'].astype(int), 'pixdev': v['pixdev'].astype(float),
                            'rate': v['rate'].astype(float), 'origin': 'refined grain-cluster',
                            'source': [str(out / m / f'grain_{int(c):03d}' / f'{prefix}{int(i):0{nd}d}_g0.fit')
                                       for c, i in zip(v['cluster'], v['image'])]})
        n_extra = n_multi = 0
        src_folder = Path(sources.get(m) or folder / f'fitfiles_{m}')
        if include_unclustered and src_folder.is_dir():
            an = OC.UBMatrixAnalyzer(input_dir=src_folder, prefix=prefix, nbfiles_per_folder=lay['fit_nbfiles_per_folder'],
                                     subfolder_prefix=lay['subfolder_prefix'])
            an.load_matrices()
            ops = pseudo_symmetry_operators(m)
            ref_rot = {int(img): OC.orthonormalize(np.array([json.loads(u) for u in g['UB']], float).reshape(-1, 3, 3))
                       for img, g in v.groupby('image')}
            per_file = {}
            for mt in an.matrices:
                per_file[mt.filename] = per_file.get(mt.filename, 0) + 1
            extra = []
            for mt in an.matrices:
                if (mt.material != m or mt.nb_indexed < MIN_SPOTS or (mt.pixdev is not None and mt.pixdev > MAX_PIXDEV)
                        or not 0 <= mt.image_index < npts):
                    continue
                if per_file[mt.filename] > 1:   # several grains in one file: not copied (a file = a grain here)
                    n_multi += 1
                    continue
                r = ref_rot.get(int(mt.image_index))
                if r is not None:
                    ang, _ = OC.misorientation(np.repeat(mt.rotation[None], len(r), 0), r, ops)
                    if np.min(ang) <= max_angle:
                        continue
                extra.append({'image': int(mt.image_index), 'cluster': -1, 'nb_indexed': int(mt.nb_indexed),
                              'pixdev': float(mt.pixdev) if mt.pixdev is not None else np.nan,
                              'origin': 'indexing, in no grain-cluster (not refined again)',
                              'source': str(src_folder / mt.filename)})
            n_extra = len(extra)
            if extra:
                tab = pd.concat([tab, pd.DataFrame(extra)], ignore_index=True)
        if 'rate' not in tab:
            tab['rate'] = np.nan
        tab = tab.sort_values(['image', 'nb_indexed', 'rate', 'pixdev'],
                              ascending=[True, False, False, True]).reset_index(drop=True)
        tab['grain'] = tab.groupby('image').cumcount()
        dest = refined_fit_folder(folder, m, suffix)
        if dest.exists() and any(dest.iterdir()):   # never deleted
            dest.rename(dest.parent / f"{dest.name}_previous_{time.strftime('%Y%m%d_%H%M%S')}")
        dest.mkdir(parents=True, exist_ok=True)
        tab['file'] = [str(IB.fitfile_path(cfg, int(i), int(g), fit_folder=dest)) for i, g in zip(tab['image'], tab['grain'])]
        tasks = [(f, s, int(g), f"#Origin: {o}{'' if c < 0 else f' {c:03d}'}, source {s} "
                                f"(cluster_strain_refinement.write_refined_fitfiles; g0 = dominant grain: most indexed spots)")
                 for f, s, g, o, c in zip(tab['file'], tab['source'], tab['grain'], tab['origin'], tab['cluster'])]
        with ProcessPoolExecutor(max(1, min(nb_cpus, len(tasks)))) as ex:
            n = sum(ex.map(_write_refined_task, tasks, chunksize=max(1, len(tasks) // (8 * max(1, nb_cpus)))))
        tab[['image', 'grain', 'origin', 'cluster', 'nb_indexed', 'pixdev', 'rate', 'source']].to_csv(
            dest / 'refined_index.csv', index=False)
        info = {'material': m, 'results': str(out), 'source_fit_folder': str(src_folder), 'files': n,
                'images': int(tab['image'].nunique()), 'refined': int(len(v)), 'unclustered_indexing': n_extra,
                'multi_grain_files_skipped': n_multi, 'dominant': 'g0 = most indexed spots (then smallest pixdev)',
                'valid': f'>= {MIN_SPOTS} indexed spots, pixdev <= {MAX_PIXDEV}', 'duplicate_angle_deg': max_angle,
                'duplicates': 'lattice rotations (orientationclustering.lattice_rotations()), kept: most indexed '
                              'spots, then highest screening matching rate, then smallest pixdev',
                'duplicates_removed': int((df['valid'].astype(bool) & df['duplicate'].astype(bool)).sum()),
                'written': time.strftime('%Y-%m-%d %H:%M:%S')}
        (dest / 'refined_info.json').write_text(json.dumps(info, indent=1))
        done[m] = dest
        if verbose:
            print(f"{m}: {n} .fit files in {dest} ({len(v)} refined grains + {n_extra} grains of the indexing in no "
                  f"grain-cluster, {info['images']} images, {time.time() - t0:.0f} s)", flush=True)
    return done


def timing_summary(summary: dict) -> dict:
    """the two times of a grain-cluster refinement (summary.json of refine_clusters_map()): orientation segmentation
    (reading the .fit files + clustering) and refinement of all the images with the representative UB of each
    grain-cluster (screening + refinement), per material and in total (s)"""
    mats = summary.get('materials', {})
    per = {m: {'segmentation_s': d.get('time_segmentation_s', d.get('time_clustering_s')),
               'refine_all_images_s': d.get('time_refine_all_images_s',
                                            (d.get('time_screening_s') or 0) + (d.get('time_refinement_s') or 0)),
               'screening_s': d.get('time_screening_s'), 'refinement_s': d.get('time_refinement_s'),
               'spot_rejection_s': d.get('time_spot_rejection_s'),
               'refinements': d.get('refinements'), 'clusters': d.get('clusters')}
           for m, d in mats.items() if d.get('clusters')}
    return {'per_material': per,
            'segmentation_s': round(sum(v['segmentation_s'] or 0 for v in per.values()), 1),
            'refine_all_images_s': round(sum(v['refine_all_images_s'] or 0 for v in per.values()), 1),
            'images': summary.get('images'), 'wall_min': summary.get('wall_min')}


def timing_lines(summary: dict) -> list:
    """text lines of timing_summary()"""
    t = summary.get('timing') or timing_summary(summary)
    out = [f"orientation segmentation (grain-clusters): {t['segmentation_s'] / 60:.1f} min; refinement of all "
           f"{t['images']} images with the representative UB of each grain-cluster: {t['refine_all_images_s'] / 60:.1f} min"
           f" (total {t.get('wall_min')} min)"]
    for m, v in t['per_material'].items():
        out.append(f"  {m}: segmentation {(v['segmentation_s'] or 0) / 60:.1f} min ({v['clusters']} grain-clusters); "
                   f"all images {(v['refine_all_images_s'] or 0) / 60:.1f} min = screening "
                   f"{(v['screening_s'] or 0) / 60:.1f} + refinement {(v['refinement_s'] or 0) / 60:.1f} min"
                   + (f" + spot rejection and refit {v['spot_rejection_s'] / 60:.1f} min"
                      if v.get('spot_rejection_s') else '')
                   + f" ({v['refinements']} refinements)")
    return out


def print_timing(summary: dict):
    print('\n'.join(timing_lines(summary)), flush=True)


# ----------------------------------------------------------------------------------------------------------------------
#  OPTIONAL FINAL STEP: rejection of the suspicious spots (spot_selection.reject_spots(): 'loo' leave-one-out,
#  'lmeds' least median of squares on analytic 4-spot solutions, 'lmeds+rls' LMedS + reclassification from the
#  least-squares fit (default), 'lmeds+loo') and LaueTools refit
# ----------------------------------------------------------------------------------------------------------------------
# test of 2026-11-26 (6 Zr grains of a Cr/Zr map, 5569 refinements): strain noise between neighbouring points
# 4.20 -> 2.62e-4, median pixdev 0.57 -> 0.40 px, 2.4 spots removed on average
LOO_DEFAULTS = dict(k=3.0, min_spots=15, max_removed=0.5, max_solid_angle_loss=0.2)
SPOT_REJECTION_DEFAULTS = LOO_DEFAULTS


def _loo_task(task):
    """spot rejection on one refined .fit file; .cor file restricted to the kept spots if spots are rejected.
    task: (cluster, image, fitfile, corfile, cor_dir, kw, CCDLabel, method[, gpu, candidates]): with gpu True, the
    LMedS step uses the candidates (quadruplet indices) ranked on the GPU (lmeds_gpu.lmeds_candidates())"""
    from LaueTools import spot_selection as SP
    from LaueTools import indexing_batch as IB
    cid, img, fitfile, corfile, cor_dir, kw, ccd, method = task[:8]
    gpu, cand = (task[8], task[9]) if len(task) > 9 else (False, None)
    row = {'cluster': cid, 'image': img, 'fitfile': fitfile, 'action': 'copy', 'n_removed': 0}
    try:
        g = SP.read_grain(fitfile)
    except Exception as e:   # noqa: BLE001
        row['error'] = f'read: {e}'
        return row
    n = len(g['hkl'])
    row.update({'n_before': n, 'pixdev_before': g['pixdev_file']})
    if n <= kw['min_spots']:
        return row
    try:
        lmr = None
        if gpu and 'lmeds' in method:
            from LaueTools import lmeds_gpu as LG
            lmr = LG.lmeds_finish(g, LG.lmeds_prepare(g), cand, **{**LG.LMEDS_DEFAULTS, **kw})
        lo = SP.reject_spots(g, method, lmeds_result=lmr, **kw)
    except Exception as e:   # noqa: BLE001
        row['error'] = f'{method}: {e}'
        return row
    if lo['final'] is None or not lo['removed']:
        return row
    idx = g['props']['spot_index'].to_numpy().astype(int)
    keep = np.setdiff1d(np.arange(n), lo['removed'])
    Path(cor_dir).mkdir(parents=True, exist_ok=True)
    IB._write_selected_corfile(Path(corfile), idx[keep], Path(cor_dir), CCDLabel=ccd)
    row.update({'action': 'refit', 'n_removed': len(lo['removed']),
                'removed_spot_index': json.dumps(sorted(idx[lo['removed']].tolist())),
                'pixdev_loo_fit': lo['final']['pixdev'], 'UB': json.dumps(np.asarray(g['UB'], float).tolist())})
    return row


def _lmeds_prep_task(task):
    """directions of the spots of one .fit file for the GPU ranking (lmeds_gpu.lmeds_prepare()), None if not used"""
    from LaueTools import spot_selection as SP
    from LaueTools import lmeds_gpu as LG
    try:
        g = SP.read_grain(task[2])
    except Exception:   # noqa: BLE001
        return None
    return LG.lmeds_prepare(g) if len(g['hkl']) > task[5]['min_spots'] else None


def _copy_read_task(task):
    """.fit file of the result: copy of the source if absent (no rejected spot, or refit without result), then
    (copied, nb_indexed, pixdev) of the result"""
    import shutil
    from LaueTools import orientationclustering as OC
    fitfile, target = Path(task[0]), Path(task[1])
    copied = False
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fitfile, target)
        copied = True
    try:
        g = OC.read_fitfile_grains(target)[0]
        return copied, g['nb_indexed'], g['pixdev']
    except Exception:   # noqa: BLE001
        return copied, np.nan, np.nan


def _rejection_device(method: str, device) -> list:
    """GPUs used for the LMedS ranking: [] (numpy on the cpus) for 'loo', device 'cpu' or without GPU"""
    if 'lmeds' not in method or device == 'cpu':
        return []
    from LaueTools import lmeds_gpu as LG
    gpus = LG.gpu_devices()
    if device in (None, 'auto'):
        return gpus
    return [device] if isinstance(device, str) else list(device)


def reject_spots_refine_grains(cfg: dict, params, source: Union[str, Path], dest: Union[str, Path],
                               nb_cpus: Optional[int] = None, cor_root: Optional[Union[str, Path]] = None,
                               verbose: bool = True, method: str = 'lmeds+rls', device='auto',
                               chunk: int = 8192, **loo_kw):
    """final step of the grain-cluster refinement: rejection of the suspicious spots (method of
    spot_selection.reject_spots(): 'lmeds+rls' (default), 'lmeds', 'loo' leave-one-out, 'lmeds+loo') of every .fit file
    of source (<results>/<material>/grain_###/*_g0.fit), then LaueTools refinement (indexing_batch.refine_grains(),
    same parameters params) on the .cor file restricted to the kept spots (<cor_root>/grain_###/, default
    <dest>_corfiles), .fit files in dest/grain_###/ (files without rejected spot: copied as they are). source is
    only read; an existing dest is renamed <dest>_previous_<date> (never deleted). loo_kw: of
    spot_selection.reject_spots() (default LOO_DEFAULTS).
    device (LMedS): 'auto' (default: ranking of the quadruplets on all the visible GPUs, lmeds_gpu, by chunks of
    `chunk` .fit files; numpy on the cpus without GPU), 'cpu', or a device / list of devices. Same results on GPU and
    cpu. Returns the table of the spot rejection
    (dest/spot_rejection.csv: cluster, image, action copy / refit, n_before, n_removed, pixdev_before (.fit of
    source), pixdev_after (.fit of dest), removed_spot_index)"""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    from LaueTools import indexing_batch as IB
    source, dest = Path(source), Path(dest)
    if 'RAW_DATA' in dest.parts:
        raise PermissionError('results are written in PROCESSED_DATA, never in RAW_DATA')
    kw = {**LOO_DEFAULTS, **loo_kw}
    t0 = time.time()
    if dest.exists() and any(dest.iterdir()):
        dest.rename(dest.parent / f"{dest.name}_previous_{time.strftime('%Y%m%d_%H%M%S')}")
    cor_root = Path(cor_root) if cor_root else dest.parent / f'{dest.name}_corfiles'
    if cor_root.exists() and any(cor_root.iterdir()):
        cor_root.rename(cor_root.parent / f"{cor_root.name}_previous_{time.strftime('%Y%m%d_%H%M%S')}")
    prefix = cfg['scan']['prefix']
    ccd = cfg['scan'].get('CCDLabel', 'sCMOS')
    tasks = []
    for gd in sorted(p for p in source.glob('grain_[0-9]*') if p.is_dir()):
        cid = int(gd.name.split('_')[1])
        for fp in sorted(gd.glob('*_g0.fit')):
            mm = re.search(rf'{re.escape(prefix)}(\d+)_g0\.fit$', fp.name)
            if mm:
                img = int(mm.group(1))
                tasks.append((cid, img, str(fp), str(IB.corfile_path(cfg, img)), str(cor_root / gd.name), kw, ccd,
                              method))
    nb_cpus = nb_cpus or IB.available_cpus()
    gpus = _rejection_device(method, device)
    t_gpu = 0.
    nw = max(1, min(nb_cpus, len(tasks) or 1))
    with ProcessPoolExecutor(nw) as ex:
        if gpus:
            from LaueTools import lmeds_gpu as LG
            lk = {**LG.LMEDS_DEFAULTS, **kw}
            rows = []
            for c0 in range(0, len(tasks), chunk):
                ch = tasks[c0:c0 + chunk]
                cs = max(1, len(ch) // (8 * nw))
                preps = list(ex.map(_lmeds_prep_task, ch, chunksize=cs))
                valid = [i for i, p in enumerate(preps) if p is not None]
                t1 = time.time()
                cands = LG.lmeds_candidates([preps[i] for i in valid], lk['nb_quads'], lk['nb_lmeds'], lk['seed'],
                                            device=gpus)
                t_gpu += time.time() - t1
                cmap = dict(zip(valid, cands))
                del preps
                rows += list(ex.map(_loo_task, [t + (True, cmap.get(i)) for i, t in enumerate(ch)], chunksize=cs))
        else:
            rows = list(ex.map(_loo_task, tasks, chunksize=max(1, len(tasks) // (16 * nb_cpus))))
    t_loo = time.time() - t0
    df = pd.DataFrame(rows)
    refit = {}
    for r in rows:
        if r['action'] == 'refit':
            refit.setdefault(r['cluster'], {})[r['image']] = [np.array(json.loads(r['UB']))]
    t1 = time.time()
    if refit:
        IB.refine_grains(cfg, refit, params, dest, nb_cpus=nb_cpus, progress_interval=30,
                         cor_folders={c: cor_root / f'grain_{c:03d}' for c in refit},
                         extra={'spot_rejection': {'method': method, **kw},
                                'source': str(source)})
    t_refit = time.time() - t1
    # files without rejection, and refits without result: copy of the source .fit file; result read (parallel)
    t2 = time.time()
    targets = [(r['fitfile'], str(dest / Path(r['fitfile']).parent.name / Path(r['fitfile']).name)) for r in rows]
    with ProcessPoolExecutor(nw) as ex:
        after = list(ex.map(_copy_read_task, targets, chunksize=max(1, len(targets) // (16 * nw))))
    for k, (copied, _, _) in enumerate(after):
        if copied and df.at[k, 'action'] == 'refit':
            df.at[k, 'action'] = 'refit_failed_copied'
    df['n_after'] = [a[1] for a in after]
    df['pixdev_after'] = [a[2] for a in after]
    t_copy = time.time() - t2
    df = df.drop(columns=[c for c in ('UB',) if c in df])
    dest.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest / 'spot_rejection.csv', index=False)
    stats = spot_rejection_stats(df)
    stats.update({'method': method, 'time_rejection_s': round(t_loo, 1), 'time_refit_s': round(t_refit, 1),
                  'time_copy_read_s': round(t_copy, 1), 'time_lmeds_gpu_s': round(t_gpu, 1),
                  'device': ','.join(gpus) if gpus else 'cpu', 'nb_cpus': nb_cpus, 'parameters': kw,
                  'cor_folder': str(cor_root), 'source': str(source)})
    (dest / 'spot_rejection.json').write_text(json.dumps(stats, indent=1, default=str))
    if verbose:
        print(f"spot rejection ({method}, {stats['device']}) {source.name}: {stats['refits']} of {stats['files']} "
              f".fit files with rejected spots ({stats['mean_removed']:.1f} spots on average), median pixdev "
              f"{stats['median_pixdev_before']:.3f} -> {stats['median_pixdev_after']:.3f} px; rejection "
              f"{t_loo / 60:.1f} min (GPU {t_gpu / 60:.1f}) + LaueTools refit {t_refit / 60:.1f} min + copy / read "
              f"{t_copy / 60:.1f} min ({nb_cpus} cpus)", flush=True)
    return df


loo_refine_grains = reject_spots_refine_grains


def spot_rejection_stats(df) -> dict:
    """summary of a spot_rejection.csv table (loo_refine_grains())"""
    r = df[df['action'] == 'refit']
    return {'files': int(len(df)), 'refits': int(len(r)),
            'refit_failed': int((df['action'] == 'refit_failed_copied').sum()),
            'mean_removed': float(df['n_removed'].fillna(0).mean()),
            'removed_fraction': float(df['n_removed'].fillna(0).sum() / max(1, df['n_before'].fillna(0).sum())),
            'median_pixdev_before': float(df['pixdev_before'].median()),
            'median_pixdev_after': float(df['pixdev_after'].median()),
            'mean_nb_indexed_after': float(df['n_after'].mean())}


def _grain_table(out: Path, gfold: Path, m: str, cids, before, prefix: str, nb_cpus: int):
    """table grains_<material>.csv of the refined grains of gfold (grain_###/): valid, before (point of the
    cluster: set of (cluster, image)), screening rate, duplicates; columns of the spot rejection if any"""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(cid, str(gfold / f'grain_{cid:03d}'), prefix) for cid in cids]
    rows = []
    with ProcessPoolExecutor(min(32, nb_cpus)) as ex:
        for r in ex.map(_read_grain_fits, jobs, chunksize=4):
            rows += r
    df = pd.DataFrame(rows)
    if len(df):
        df['valid'] = (df['nb_indexed'] >= MIN_SPOTS) & (df['pixdev'] <= MAX_PIXDEV)
        df['before'] = [(c, img) in before for c, img in zip(df['cluster'], df['image'])]
        df = add_screening_rate(df, out, m)
        df['duplicate'] = flag_duplicates(df, m)
        rej = gfold / 'spot_rejection.csv'
        if rej.is_file():
            r = pd.read_csv(rej)[['cluster', 'image', 'n_removed', 'pixdev_before', 'n_before']]
            r = r.rename(columns={'pixdev_before': 'pixdev_allspots', 'n_before': 'nb_indexed_allspots'})
            df = df.merge(r, on=['cluster', 'image'], how='left')
    return df


def reject_spots_results(config: Union[str, Path], name: str = 'pairs_refine_v2', out_name: str = 'grain_refinement',
                         materials: Optional[Sequence[str]] = None, new_out_name: Optional[str] = None,
                         root: Optional[Union[str, Path]] = None,
                         fit_folders: Optional[Dict[str, Union[str, Path]]] = None, nb_cpus: Optional[int] = None,
                         report: bool = True, write_fitfiles: bool = False, verbose: bool = True,
                         method: str = 'lmeds+rls', fitfiles_suffix: str = '', **loo_kw) -> dict:
    """spot rejection (reject_spots_refine_grains(), method 'lmeds+rls' (default), 'lmeds', 'loo' or 'lmeds+loo') and refit on a
    grain-cluster refinement ALREADY DONE (old results of
    refine_clusters_map() in <root>/<out_name>, root as in refine_clusters_map(): <map>/<name>, or the common parent
    of fit_folders). The old results are only read; new results in <root>/<new_out_name> (default
    <out_name>_<method>): <material>/grain_###/*.fit, grains_<material>.csv (+ n_removed, pixdev_allspots), screening
    copied, summary.json, report. write_fitfiles: write <root>/fitfiles_<material>_refined from the new results (the
    existing folder is renamed _previous_<date>, never deleted). Returns the new summary"""
    import shutil
    import pandas as pd
    from LaueTools import indexing_batch as IB
    from LaueTools import indexing_pairs_refine as PR
    cfg = IB.load_config(config)
    if fit_folders:
        folder = Path(root) if root else Path(os.path.commonpath([str(Path(f).parent) for f in fit_folders.values()]))
    else:
        folder = Path(root) if root else PR.map_folder(config) / name
    if 'RAW_DATA' in folder.parts:
        raise PermissionError('results are written in PROCESSED_DATA, never in RAW_DATA')
    src = folder / out_name
    new_out_name = new_out_name or f"{out_name}_{method.replace('+', '_')}"
    new = folder / new_out_name
    new.mkdir(parents=True, exist_ok=True)
    IB.protect_fit_files(new)
    summary = json.loads((src / 'summary.json').read_text())
    summary.update({'results': str(new), 'source_results': str(src)})
    nb_cpus = nb_cpus or IB.available_cpus()
    kw = {**LOO_DEFAULTS, **loo_kw}
    materials = [m for m in (materials or summary.get('materials', {}))
                 if (src / m).is_dir() and (src / f'grains_{m}.csv').is_file()]
    for m in materials:
        t0 = time.time()
        for f in (f'screening_{m}.npz',):
            if (src / f).is_file():
                shutil.copy2(src / f, new / f)
        params = IB.params_from_config(cfg, key_material=m)
        reject_spots_refine_grains(cfg, params, src / m, new / m, nb_cpus=nb_cpus, verbose=verbose, method=method,
                                   **kw)
        old = pd.read_csv(src / f'grains_{m}.csv')
        before = set(zip(old.loc[old['before'].astype(bool), 'cluster'], old.loc[old['before'].astype(bool), 'image']))
        df = _grain_table(new, new / m, m, sorted(old['cluster'].unique()), before, cfg['scan']['prefix'], nb_cpus)
        df.to_csv(new / f'grains_{m}.csv', index=False)
        v = df[df['valid']] if len(df) else df
        st = json.loads((new / m / 'spot_rejection.json').read_text())
        d = dict(summary['materials'].get(m, {}))
        d.update({'valid_refined': int(len(v)), 'valid_per_image': float(len(v) / max(1, summary.get('images') or 1)),
                  'distinct_per_image': float((~v['duplicate']).sum() / max(1, summary.get('images') or 1))
                  if len(v) else 0., 'points_after': int(len(v)),
                  'new_points': int((~v['before']).sum()) if len(v) else 0,
                  'median_eq_strain_1e-3': float(1e3 * v['eq_vm'].median()) if len(v) and 'eq_vm' in v else None,
                  'spot_rejection': {k: st[k] for k in st if k not in ('parameters',)},
                  'time_spot_rejection_s': round(time.time() - t0, 1)})
        base = d.get('time_refine_all_images_s')
        if base is None:
            base = (d.get('time_screening_s') or 0) + (d.get('time_refinement_s') or 0)
        d['time_refine_all_images_s'] = round(base + d['time_spot_rejection_s'], 1)
        summary['materials'][m] = d
    summary['spot_rejection'] = {'method': method, **kw}
    summary['timing'] = timing_summary(summary)
    (new / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
    if verbose:
        print_timing(summary)
    if report:
        summary['pdf'] = str(report_grain_refinement(config, name, materials, out_name=new_out_name, root=folder))
    if write_fitfiles:
        written = write_refined_fitfiles(config, name, new_out_name, materials, root=folder,
                                         nb_cpus=min(32, nb_cpus), verbose=verbose, suffix=fitfiles_suffix)
        summary['refined_fit_folders'] = {m: str(f) for m, f in written.items()}
    (new / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
    return summary


_MG_STATE = {}


def _mg_init(cfg, params, output_folder, options, previous=None):
    _MG_STATE.update(cfg=cfg, params=params, out=Path(output_folder), options=options, previous=previous)


def _mg_image(task):
    """one image of refine_grains_multigrain(): detection among the screened clusters, exclusive refinement"""
    from LaueTools import indexing_batch as IB
    from LaueTools import multigrain as MG
    img, items = task
    st = _MG_STATE
    cfg, params, out, o = st['cfg'], st['params'], st['out'], st['options']
    corfile = IB.corfile_path(cfg, img)
    res = dict(image=img, kept=[], rejected=[], error=None)
    try:
        cor = MG.read_cor(corfile)
        lattice, extinction = MG.material(params)
        cands = [(int(cid), np.asarray(UBs[0], float)) for cid, UBs in items]
        pops = MG.pseudo_operations(lattice, o['pseudo_tol']) if o['check_settings'] else []
        if st.get('previous') and o['neighbours'] is not None and cands:
            # refined UBs of the image and of its neighbours (previous indexation): precise candidates, labelled by
            # the nearest screened cluster (a cluster mean, 0.1 - 0.4 deg off, misses the 2.5 px detection)
            B, ops = MG.B_of(lattice), MG.lattice_operations(lattice)
            scan = cfg['scan']
            prev = []
            for n in MG.neighbour_images(img, scan['mapdims'], int(o['neighbours'])):
                for g in MG.fit_ubs(st['previous'], scan['prefix'], n, scan['nbdigits']):
                    UB = MG.best_setting(g['UB'], lattice, pops)[0] if pops else np.asarray(g['UB'], float)
                    m = [MG.misorientation(UB, c, B, ops) for _, c in cands]
                    k = int(np.argmin(m))
                    if m[k] <= o['label_angle']:
                        prev.append((cands[k][0], UB))
            cands = prev + cands
        if pops:
            cands = [(cid, MG.best_setting(UB, lattice, pops)[0]) for cid, UB in cands]
        oo = dict(o, max_grains=max(int(o['max_grains']), 1))
        grains = MG.detect_grains(cor, [UB for _, UB in cands], lattice, extinction, params.e_min,
                                  o['emax_match'] or params.e_max_MR, (), oo)
        cids = []
        for g in grains:                       # cluster of each grain kept (its candidate matrix)
            k = int(np.argmin([np.abs(np.asarray(g['UB']) - UB).max() for _, UB in cands]))
            cids.append(cands[k][0])
        if len(set(cids)) < len(cids):         # two grains of one cluster at an image: the first one (most new spots)
            keep = [i for i, c in enumerate(cids) if c not in cids[:i]]
            grains, cids = [grains[i] for i in keep], [cids[i] for i in keep]
        res['rejected'] = sorted({cid for cid, _ in cands} - set(cids))
        if grains:
            stem = Path(corfile).stem
            dest = {cid: IB.grain_folder(out, cid) / f'{stem}_g0.fit' for cid in cids}
            r = MG.refine_exclusive(corfile, grains, params, out / 'tmp_multigrain', cids, cor, o, destinations=dest)
            res['kept'] = [(x['label'], x['nb'], float(x['pixdev']), x['nb_removed']) for x in r]
    except Exception as err:                   # one image failing does not stop the map
        res['error'] = f'{type(err).__name__}: {err}'
    return res


def refine_grains_multigrain(cfg: dict, tasks: Dict[int, Dict[int, list]], params, output_folder: Union[str, Path],
                             options: Optional[dict] = None, nb_cpus: Optional[int] = None, extra: Optional[dict] = None,
                             progress_interval: float = 120., previous_fit_folder=None) -> dict:
    """refine_grains() for maps of grains sharing spots (twins, variants of a martensite, see multigrain.py), same
    layout of the results (<output_folder>/grain_###/<prefix>####_g0.fit): at each image, the clusters of tasks
    (screened) are candidates (their first matrix), kept while they explain >= min_new spots not explained by the
    clusters kept before (all the spots; chance level of random orientations), in their setting of smallest
    deviatoric strain (check_settings, pseudo-symmetric cells); each kept grain refined (refinement_steps of params,
    or of options) without the spots within tol_exclusive pixels of the predicted spots of the other kept grains.
    previous_fit_folder: .fit files of the indexation (read only): the refined UBs of the image and of its neighbours
    (options neighbours, None: not used) are candidates too, labelled by the nearest screened cluster (within
    label_angle): needed for a detection within tol_match (2.5 px), the cluster means being 0.1 - 0.4 deg off.
    options: multigrain.DEFAULTS (min_new, tol_match, tol_exclusive, nsigma, max_grains (default: no limit),
    check_settings, refinement_steps ...). Returns a summary (also in multigrain_refinement.json)"""
    import multiprocessing as mp
    from LaueTools import indexing_batch as IB
    from LaueTools import multigrain as MG
    import dataclasses
    output_folder = Path(output_folder)
    IB.protect_fit_files(output_folder)
    o = dict(MG.DEFAULTS, max_grains=1000)
    o.update(options or {})
    params = dataclasses.replace(params, LUT=None)
    IB._write_grain_info(cfg, tasks, params, output_folder, 'grain_', extra=dict(extra or {}, multigrain=o))
    per_image = {}
    for cid, images in tasks.items():
        for img, UBs in images.items():
            per_image.setdefault(int(img), []).append((int(cid), [np.asarray(u, float).tolist() for u in UBs]))
    jobs = sorted(per_image.items())
    nb_cpus = nb_cpus or IB.available_cpus()
    t0 = last = time.time()
    results = []
    with mp.get_context('spawn').Pool(nb_cpus, initializer=_mg_init,
                                      initargs=(cfg, params, output_folder, o,
                                                None if previous_fit_folder is None else str(previous_fit_folder))) as pool:
        for r in pool.imap_unordered(_mg_image, jobs, chunksize=2):
            results.append(r)
            if time.time() - last > progress_interval:
                last = time.time()
                print(f'multigrain refinement: {len(results)} / {len(jobs)} images, {last - t0:.0f} s', flush=True)
    kept = [k for r in results for k in r['kept']]
    nb = [len(r['kept']) for r in results]
    summary = {'images': len(jobs), 'candidates': sum(len(v) for v in per_image.values()),
               'grains_refined': sum(1 for k in kept if np.isfinite(k[2])),
               'rejected_candidates': sum(len(r['rejected']) for r in results),
               'grains_per_image': {int(n): nb.count(n) for n in sorted(set(nb))},
               'errors': sum(r['error'] is not None for r in results),
               'median_spots_removed': float(np.median([k[3] for k in kept])) if kept else 0.,
               'time_s': round(time.time() - t0, 1), 'options': {k: v for k, v in o.items() if k != 'refinement_steps'}}
    (output_folder / 'multigrain_refinement.json').write_text(json.dumps(summary, indent=1, default=str))
    tmp = output_folder / 'tmp_multigrain'
    if tmp.is_dir():                           # temporary refinement folders (no .fit file left: moved)
        for f in sorted(tmp.glob('**/*'), reverse=True):
            if f.is_dir() and not any(f.iterdir()):
                f.rmdir()
        if not any(tmp.iterdir()):
            tmp.rmdir()
    print(f"multigrain refinement: {summary['grains_refined']} grains on {summary['images']} images "
          f"({summary['rejected_candidates']} screened candidates rejected), {summary['grains_per_image']}, "
          f"{summary['time_s']:.0f} s", flush=True)
    return summary


def refine_clusters_map(config: Union[str, Path], name: str = 'pairs_refine_v2',
                        materials: Optional[Sequence[str]] = None, threshold: float = 0.8,
                        min_cluster_size=None, ang_tol: float = 0.5, min_matches: int = 10, min_rate=None,
                        emax_screen: Optional[float] = None, nb_cpus: Optional[int] = None,
                        device: Optional[str] = None, redo: bool = False, report: bool = True,
                        verbose: bool = True, out_name: str = 'grain_refinement',
                        fit_folders: Optional[Dict[str, Union[str, Path]]] = None,
                        root: Optional[Union[str, Path]] = None, write_fitfiles: Optional[bool] = None,
                        spot_rejection: Optional[str] = None, spot_rejection_kw: Optional[dict] = None,
                        fitfiles_suffix: str = '', multigrain: Optional[dict] = None) -> dict:
    """clustering + screening + strain refinement of each grain-cluster on all the images of the map of config
    (configs/indexing.yaml of the map) indexed in <map>/<name> (see module doc). min_cluster_size: int or
    {material: int} (default {'Cr': 3, 'Zr': 15}, 15 otherwise); emax_screen: keV of the screening (default e_max_MR
    of the configuration). min_rate: float or {material: float} (default DEFAULT_MIN_RATE, 0.35 otherwise).
    out_name: results folder <map>/<name>/<out_name> (e.g. another folder to compare settings). Materials already
    done are skipped unless redo. fit_folders: {material: folder of the .fit files of the indexing} for maps indexed
    outside indexing_pairs_refine (default <map>/<name>/fitfiles_<material>); root: folder of the results (default
    <map>/<name>, or the common parent of fit_folders). write_fitfiles: write <root>/fitfiles_<material>_refined
    (write_refined_fitfiles(); None: only for out_name 'grain_refinement', not for tests of settings);
    fitfiles_suffix: fitfiles_<material>_refined<suffix> (e.g. '_v3': new folder, the previous ones untouched).
    spot_rejection: None (default), 'lmeds+rls' (recommended), 'lmeds', 'loo' or 'lmeds+loo': final step, rejection of the suspicious spots and
    LaueTools refit (reject_spots_refine_grains(); spot_rejection_kw: of spot_selection.reject_spots(), default
    LOO_DEFAULTS): the refinement
    with all the spots is kept in <out>/<material>_allspots, the final one in <out>/<material> (used by the tables,
    the report and fitfiles_<material>_refined). For results already computed: reject_spots_results().
    multigrain: None (default: each screened cluster refined on all the spots of the image), or options of
    multigrain.DEFAULTS ({} for the defaults) for maps of grains sharing spots (twins, variants): detection among the
    screened clusters, pseudo-symmetric settings, refinement without the spots close to the other grains
    (refine_grains_multigrain()); e.g. {'min_new': 15, 'tol_exclusive': 3., 'check_settings': True}.
    Returns the summary (summary.json)"""
    import pandas as pd
    from LaueTools import indexing_batch as IB
    from LaueTools import indexing_pairs_refine as PR
    from LaueTools import generaltools as GT
    t_start = time.time()
    cfg = IB.load_config(config)
    work = PR.map_folder(config)
    if fit_folders:
        fit_folders = {m: Path(f) for m, f in fit_folders.items()}
        folder = Path(root) if root else Path(os.path.commonpath([str(f.parent) for f in fit_folders.values()]))
    else:
        folder = Path(root) if root else work / name
    if 'RAW_DATA' in folder.parts:
        raise PermissionError('results are written in PROCESSED_DATA, never in RAW_DATA')
    out = folder / out_name
    out.mkdir(parents=True, exist_ok=True)
    if spot_rejection:
        from LaueTools.spot_selection import SPOT_REJECTION_METHODS
        if spot_rejection not in SPOT_REJECTION_METHODS:
            raise ValueError(f'spot_rejection: None or one of {SPOT_REJECTION_METHODS}, not {spot_rejection!r}')
    rates = {**DEFAULT_MIN_RATE, **(min_rate if isinstance(min_rate, dict) else {})}
    if isinstance(min_rate, (int, float)):
        rates = {k: float(min_rate) for k in rates}
    IB.protect_fit_files(out)   # never delete .fit files of previous analyses (only new folders are written)
    scan = cfg['scan']
    prefix = scan['prefix']
    nfast, nslow = scan['mapdims']
    inv = (nslow, nfast)
    info = json.loads((folder / 'run_info.json').read_text()) if (folder / 'run_info.json').exists() else {}
    seq = info.get('sequence') or [[m, 0] for m in (materials or list(fit_folders or ('Cr', 'Zr')))]
    materials = list(materials or [m for m, _ in seq])
    steps = scan.get('stepsizes')
    mcs_all = {**{k: min_cluster_size_for_steps(v, steps) for k, v in DEFAULT_MIN_CLUSTER_SIZE.items()},
               **(min_cluster_size if isinstance(min_cluster_size, dict) else {})}
    corfiles = [str(f) for f in IB.select_corfiles(cfg, None)]
    corfiles = [f for f in corfiles if 0 <= image_index(f, prefix) < nfast * nslow]
    nb_cpus = nb_cpus or IB.available_cpus()
    emax_screen = float(emax_screen or cfg['indexing'].get('e_max_MR') or cfg['indexing']['e_max'])
    fitl = IB.fitfiles_layout(cfg) if hasattr(IB, 'fitfiles_layout') else {}
    sumfile = out / 'summary.json'
    summary = json.loads(sumfile.read_text()) if (sumfile.exists() and not redo) else {}
    summary.update({'map': '/'.join(work.parts[-3:]), 'stepsizes': steps, 'config': str(config), 'results': str(out),
                    'images': len(corfiles), 'mapdims': [nfast, nslow], 'threshold_deg': threshold,
                    'ang_tol_screen_deg': ang_tol, 'min_matches': min_matches, 'min_rate': rates, 'emax_screen': emax_screen,
                    'valid': f'>= {MIN_SPOTS} indexed spots, pixdev <= {MAX_PIXDEV}'})
    summary['fit_folders'] = {**summary.get('fit_folders', {}),
                              **{m: str(fit_folders[m] if fit_folders and m in fit_folders else folder / f'fitfiles_{m}')
                                 for m in materials}}
    summary.setdefault('materials', {})
    computed = []
    for m in materials:
        csv = out / f'grains_{m}.csv'
        if csv.exists() and not redo and m in summary['materials']:
            if verbose:
                print(f'{m}: already done ({csv})', flush=True)
            continue
        t0 = time.time()
        mcs = (min_cluster_size if isinstance(min_cluster_size, int)
               else mcs_all.get(m, min_cluster_size_for_steps(15, steps)))
        ff = fit_folders[m] if fit_folders and m in fit_folders else folder / f'fitfiles_{m}'
        res, an = (cluster_material(ff, m, inv, prefix, threshold, mcs,
                                    nbfiles_per_folder=fitl.get('fit_nbfiles_per_folder'),
                                    subfolder_prefix=scan.get('subfolder_prefix', 'images_'))
                   if ff.is_dir() else (None, None))
        if res is None:
            summary['materials'][m] = {'clusters': 0}
            continue
        reps = representative_matrices(res, an, mcs)
        cids = sorted(reps)
        if not cids:
            summary['materials'][m] = {'clusters': 0}
            continue
        mats = np.array([reps[c]['mean'] for c in cids])
        t_cl = time.time() - t0
        # screening of all the representative matrices on all the images
        t1 = time.time()
        imgs, nc, nt = screen_clusters_parallel(corfiles, prefix, m, mats, emax_screen, ang_tol, device=device,
                                                nb_cpus=nb_cpus)
        np.savez_compressed(out / f'screening_{m}.npz', images=imgs, clusters=np.array(cids), nb_close=nc,
                            nb_theo=nt)
        t_sc = time.time() - t1
        rate_m = rates.get(m, float(min_rate) if isinstance(min_rate, (int, float)) else 0.35)
        keep = (nc >= min_matches) & (nc >= rate_m * nt)
        tasks = {}
        for j, cid in enumerate(cids):
            rows = np.nonzero(keep[:, j])[0]
            loc = reps[cid]['local']
            for r in rows:
                img = int(imgs[r])
                tasks.setdefault(cid, {})[img] = ([loc[img], reps[cid]['mean']] if img in loc
                                                  else [reps[cid]['mean']])
        # images of the clusters themselves are always refined (local matrix first), within the selected images
        selected = {int(i) for i in imgs}
        for cid in cids:
            for img, ub in reps[cid]['local'].items():
                if int(img) in selected and img not in tasks.setdefault(cid, {}):
                    tasks[cid][img] = [ub, reps[cid]['mean']]
        n_tasks = sum(len(v) for v in tasks.values())
        if verbose:
            print(f'{m}: {len(cids)} clusters (>= {mcs} matrices, {t_cl:.0f} s), screening {len(corfiles)} images in '
                  f'{t_sc:.0f} s -> {n_tasks} (grain, image) refinements '
                  f'({n_tasks / max(1, len(corfiles)):.1f} per image)', flush=True)
        # strain refinement
        t2 = time.time()
        params = IB.params_from_config(cfg, key_material=m)
        gfold = out / m
        gall = out / f'{m}_allspots' if spot_rejection else gfold
        for gf in {gfold, gall}:
            if gf.exists() and any(gf.iterdir()):   # never deleted: kept as <folder>_previous_<date>
                gf.rename(out / f"{gf.name}_previous_{time.strftime('%Y%m%d_%H%M%S')}")
        extra = {'representative': 'mean orientation of the cluster',
                 'screening': {'ang_tol': ang_tol, 'min_matches': min_matches, 'emax': emax_screen}}
        if multigrain is not None:
            mg = refine_grains_multigrain(cfg, tasks, params, gall, multigrain, nb_cpus=nb_cpus, extra=extra,
                                          previous_fit_folder=ff)
        else:
            IB.refine_grains(cfg, tasks, params, gall, nb_cpus=nb_cpus, progress_interval=30, extra=extra)
        t_ref = time.time() - t2
        t_rej = 0.
        if spot_rejection:
            t3 = time.time()
            reject_spots_refine_grains(cfg, params, gall, gfold, nb_cpus=nb_cpus, verbose=verbose,
                                       method=spot_rejection, **(spot_rejection_kw or {}))
            t_rej = time.time() - t3
        # table of the refined grains
        before = {(c, img) for c in cids for img in reps[c]['local']}
        df = _grain_table(out, gfold, m, cids, before, prefix, nb_cpus)
        df.to_csv(csv, index=False)
        v = df[df['valid']] if len(df) else df
        summary['materials'][m] = {
            'clusters': len(cids), 'min_cluster_size': mcs, 'min_rate': rate_m, 'refinements': n_tasks,
            'valid_refined': int(len(v)), 'valid_per_image': float(len(v) / max(1, len(corfiles))),
            'distinct_per_image': float((~v['duplicate']).sum() / max(1, len(corfiles))) if len(v) else 0.,
            'points_before': int(sum(len(reps[c]['local']) for c in cids)),
            'points_after': int(len(v)),
            'new_points': int((~v['before']).sum()) if len(v) else 0,
            'median_eq_strain_1e-3': float(1e3 * v['eq_vm'].median()) if len(v) and 'eq_vm' in v else None,
            'time_clustering_s': round(t_cl, 1), 'time_screening_s': round(t_sc, 1),
            'time_refinement_s': round(t_ref, 1), 'screen_device': device or 'auto',
            # the two times stated in every result (2026-11-26): orientation segmentation (reading the .fit files +
            # clustering) and refinement of all the images with the representative UB of each grain-cluster
            # (screening + refinement)
            'time_segmentation_s': round(t_cl, 1), 'time_refine_all_images_s': round(t_sc + t_ref + t_rej, 1),
            'time_spot_rejection_s': round(t_rej, 1) if spot_rejection else None, 'nb_cpus': nb_cpus}
        if multigrain is not None:
            summary['materials'][m]['multigrain'] = mg
        if spot_rejection:
            summary['materials'][m]['spot_rejection'] = json.loads((gfold / 'spot_rejection.json').read_text())
            summary['spot_rejection'] = {'method': spot_rejection, **LOO_DEFAULTS, **(spot_rejection_kw or {})}
        sumfile.write_text(json.dumps(summary, indent=1, default=str))
        computed.append(m)
        if verbose:
            print(f"{m}: {summary['materials'][m]}", flush=True)
    summary['wall_min'] = round((time.time() - t_start) / 60, 1)
    summary['timing'] = timing_summary(summary)
    sumfile.write_text(json.dumps(summary, indent=1, default=str))
    if verbose:
        print_timing(summary)
    if report:
        summary['pdf'] = str(report_grain_refinement(config, name, materials, out_name=out_name, root=folder))
        sumfile.write_text(json.dumps(summary, indent=1, default=str))
    if write_fitfiles or (write_fitfiles is None and out_name == 'grain_refinement'):
        # materials refined now, or whose fitfiles_<material>_refined folder is missing
        todo = [m for m in materials if m in computed
                or not (refined_fit_folder(folder, m, fitfiles_suffix) / 'refined_info.json').is_file()]
        if todo:
            written = write_refined_fitfiles(config, name, out_name, todo, root=folder, nb_cpus=min(32, nb_cpus),
                                             verbose=verbose, suffix=fitfiles_suffix)
            summary['refined_fit_folders'] = {**summary.get('refined_fit_folders', {}),
                                              **{m: str(f) for m, f in written.items()}}
            sumfile.write_text(json.dumps(summary, indent=1, default=str))
    return summary


GREY_FILTERED = 0.75


def _ri_hexbin(ax, x, ri, xlabel: str, threshold: float):
    """density of (quantity, reliability index) of the points of the map, with the RI threshold"""
    import matplotlib.pyplot as plt
    x, ri = np.asarray(x, float), np.asarray(ri, float)
    ok = np.isfinite(x) & np.isfinite(ri)
    if not ok.any():
        return
    lo, hi = np.nanpercentile(x[ok], [1, 99])
    hb = ax.hexbin(x[ok], ri[ok], gridsize=40, cmap='Blues', mincnt=1, extent=(lo, hi, 0, 1))
    ax.axhline(threshold, color='#C44E52', lw=1.2, ls='--')
    ax.text(0.02, threshold + 0.02, f'RI >= {threshold:g}: {100 * (ri[ok] >= threshold).mean():.0f}% kept',
            transform=ax.get_yaxis_transform(), color='#C44E52', fontsize=8)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel('reliability index RI', fontsize=8)
    ax.set_title(f'{xlabel} vs reliability (points of the map)', fontsize=8)
    plt.colorbar(hb, ax=ax, fraction=0.046, pad=0.03, label='points')


def report_grain_refinement(config: Union[str, Path], name: str = 'pairs_refine_v2',
                            materials: Optional[Sequence[str]] = None, ri_threshold: float = 0.5,
                            out_name: str = 'grain_refinement', root: Optional[Union[str, Path]] = None) -> Path:
    """PNG + PDF of <map>/<name>/grain_refinement: per material, grains per point before / after the refinement on
    all the images, deviatoric strain (sample frame, 1e-3), von Mises equivalent strain and lattice parameters of the grain with the most
    indexed spots at each point, histograms. Maps: y motor vertical, x motor horizontal"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import pandas as pd
    from LaueTools import indexing_batch as IB
    from LaueTools import indexing_pairs_refine as PR
    cfg = IB.load_config(config)
    work = PR.map_folder(config)
    out = (Path(root) if root else work / name) / out_name
    rep = out / 'report'
    rep.mkdir(parents=True, exist_ok=True)
    summary = json.loads((out / 'summary.json').read_text())
    scan = cfg['scan']
    nfast, nslow = scan['mapdims']
    npts = nfast * nslow
    fr = map_frame(scan)
    label = '/'.join(work.parts[-3:])
    materials = list(materials or summary.get('materials', {}).keys())
    figs = []

    def mapax(ax, data, title, cmap='viridis', vmin=None, vmax=None):
        im = ax.imshow(fr['view'](np.asarray(data, float).reshape(nslow, nfast)), origin='lower',
                       extent=fr['extent'], cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest', aspect='equal')
        ax.set_title(title, fontsize=8)
        fr['labels'](ax)
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7)
        cb.formatter.set_useOffset(False)
        cb.update_ticks()

    tables = {}
    for m in materials:
        f = out / f'grains_{m}.csv'
        if not f.exists() or f.stat().st_size < 3:
            continue
        df = pd.read_csv(f)
        if not len(df):
            continue
        if 'duplicate' not in df or 'rate' not in df:   # tables before the pseudo-symmetry duplicates (2026-11-26)
            df = add_screening_rate(df, out, m)
            df['duplicate'] = flag_duplicates(df, m)
            df.to_csv(f, index=False)
            if m in summary.get('materials', {}):
                summary['materials'][m]['distinct_per_image'] = float(
                    (df['valid'] & ~df['duplicate']).sum() / max(1, summary.get('images') or npts))
                (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
        ndup = int((df['valid'] & df['duplicate']).sum())
        tables[m] = df
        v = df[df['valid'] & ~df['duplicate']]
        before = np.bincount(v[v['before']]['image'], minlength=npts)[:npts].astype(float)
        after = np.bincount(v['image'], minlength=npts)[:npts].astype(float)
        fig, axs = plt.subplots(1, 3, figsize=(15, 5.2))
        vmax = max(1, after.max())
        mapax(axs[0], before, f'{m}: grains per point, clustered points before', 'magma', 0, vmax)
        mapax(axs[1], after, f'{m}: distinct grains per point after refinement on all images '
                             f'({ndup} duplicates < {DUPLICATE_ANGLE} deg removed)', 'magma', 0, vmax)
        mapax(axs[2], after - before, f'{m}: grains added per point', 'viridis', 0)
        fig.suptitle(f'{label}: {m} grain-clusters refined on all the images', fontsize=11)
        fig.tight_layout()
        figs.append((f'10_grains_per_point_{m}', fig))
        if 'eq_vm' in v:
            best = v.sort_values('nb_indexed').drop_duplicates('image', keep='last')
            idx = best['image'].to_numpy()

            def pmap(values):
                a = np.full(npts, np.nan)
                a[idx] = values
                return a
            nmap, pmap_ = pmap(best['nb_indexed'].to_numpy(float)), pmap(best['pixdev'].to_numpy(float))
            n_ref = float(np.percentile(v['nb_indexed'], 90))
            p_ref = float(np.percentile(v['pixdev'], 10))
            rel = pmap(reliability_index(best['nb_indexed'].to_numpy(float), best['pixdev'].to_numpy(float), n_ref,
                                         p_ref))
            comp = ['exx', 'eyy', 'ezz', 'exy', 'exz', 'eyz', 'eq_vm']
            # strain components + reliability of the same grain (nb of indexed spots, pixel deviation)
            fig, axs = plt.subplots(3, 4, figsize=(18, 12.6))
            for ax, c in zip(axs.flat, comp):
                a = pmap(1e3 * best[c].to_numpy())
                lim = np.nanpercentile(np.abs(a), 98) if np.isfinite(a).any() else 1
                if c == 'eq_vm':
                    mapax(ax, a, f'{m}: von Mises equivalent deviatoric strain (1e-3)', 'inferno', 0, lim)
                else:
                    mapax(ax, a, f'{m}: {c} (1e-3, sample frame)', 'RdBu_r', -lim, lim)
            ax = axs.flat[7]
            for c in comp[:-1]:
                ax.hist(1e3 * v[c].dropna(), bins=80, histtype='step', label=c)
            ax.set_xlabel('deviatoric strain (1e-3), all valid refined grains', fontsize=8)
            ax.legend(fontsize=7)
            mapax(axs.flat[8], nmap, f'{m}: reliability: nb of indexed spots (same grain)', 'viridis', MIN_SPOTS,
                  np.nanpercentile(nmap, 99) if np.isfinite(nmap).any() else None)
            mapax(axs.flat[9], pmap_, f'{m}: reliability: mean pixel deviation (px, same grain)', 'cividis_r', 0,
                  MAX_PIXDEV)
            mapax(axs.flat[10], rel, f'{m}: reliability index RI (n_ref {n_ref:.0f} spots, pixdev_ref {p_ref:.2f} px)', 'Greys_r', 0, 1)
            ax = axs.flat[11]
            ax.hist(best['nb_indexed'], bins=50, color='#4C72B0', alpha=0.7, label='nb indexed spots')
            ax2 = ax.twiny()
            ax2.hist(best['pixdev'], bins=50, color='#C44E52', alpha=0.5, label='pixdev')
            ax.set_xlabel('nb of indexed spots (blue)', fontsize=8)
            ax2.set_xlabel('pixel deviation (red)', fontsize=8)
            fig.suptitle(f'{label}: {m} deviatoric strain of the grain with most indexed spots at each point, '
                         f'with its reliability (nb of indexed spots, pixel deviation)', fontsize=11)
            fig.tight_layout()
            figs.append((f'11_strain_{m}', fig))
            ri_txt = (f'RI = min(1, n/{n_ref:.0f}) x ({MAX_PIXDEV:g} - pixdev)/({MAX_PIXDEV:g} - {p_ref:.2f} px), '
                      f'clipped to [0, 1]')
            # combined: structural quantity filtered by the reliability index
            fig, axs = plt.subplots(1, 4, figsize=(20, 5.4))
            a = pmap(1e3 * best['eq_vm'].to_numpy())
            lim = np.nanpercentile(a, 98) if np.isfinite(a).any() else 1
            reliability_map(axs[0], a, rel, fr, 'inferno', 0, lim, f'{m}: von Mises eq. strain (1e-3)',
                            label='1e-3', grey=GREY_FILTERED, threshold=ri_threshold)
            for ax, c in zip(axs[1:3], ('exx', 'ezz')):
                a = pmap(1e3 * best[c].to_numpy())
                lim = np.nanpercentile(np.abs(a), 98) if np.isfinite(a).any() else 1
                reliability_map(ax, a, rel, fr, 'RdBu_r', -lim, lim, f'{m}: {c} (1e-3)', label='1e-3',
                                grey=GREY_FILTERED, threshold=ri_threshold)
            _ri_hexbin(axs[3], 1e3 * best['eq_vm'].to_numpy(), rel[idx], 'von Mises eq. strain (1e-3)', ri_threshold)
            fig.suptitle(f'{label}: {m} strain where the reliability index RI >= {ri_threshold:g} '
                         f'(grey: RI < {ri_threshold:g}, white: no grain; {ri_txt})', fontsize=10)
            fig.tight_layout()
            figs.append((f'13_strain_reliability_{m}', fig))
            # lattice parameters (deviatoric fit: a fixed to the reference value)
            if not set(LATTICE_KEYS) <= set(best.columns) or best[list(LATTICE_KEYS)].isna().all().all():
                best = add_lattice_parameters(best, out / m, scan['prefix'])
            lat = best[list(LATTICE_KEYS)].to_numpy(float)
            if np.isfinite(lat).any():
                ref = reference_lattice(m, lat)
                quantities = [('b', lat[:, 1], ref[1], 'Angstrom'), ('c', lat[:, 2], ref[2], 'Angstrom'),
                              ('alpha', lat[:, 3], ref[3], 'deg'), ('beta', lat[:, 4], ref[4], 'deg'),
                              ('gamma', lat[:, 5], ref[5], 'deg'),
                              ('c/a', lat[:, 2] / lat[:, 0], ref[2] / ref[0], '')]
                lims = {q: (np.nanpercentile(np.abs(x - r0), 98) or 1e-6) for q, x, r0, _ in quantities}
                fig, axs = plt.subplots(3, 3, figsize=(15, 13))
                for ax, (q, x, r0, unit) in zip(axs.flat, quantities):
                    mapax(ax, pmap(x), f'{m}: {q} ({unit}, reference {r0:.5g})' if unit else
                          f'{m}: {q} (reference {r0:.5g})', 'RdBu_r', r0 - lims[q], r0 + lims[q])
                mapax(axs.flat[6], nmap, f'{m}: reliability: nb of indexed spots (same grain)', 'viridis', MIN_SPOTS,
                      np.nanpercentile(nmap, 99) if np.isfinite(nmap).any() else None)
                mapax(axs.flat[7], pmap_, f'{m}: reliability: mean pixel deviation (px, same grain)', 'cividis_r',
                      0, MAX_PIXDEV)
                mapax(axs.flat[8], rel, f'{m}: reliability index RI', 'Greys_r', 0, 1)
                fig.suptitle(f'{label}: {m} lattice parameters of the grain with most indexed spots at each point '
                             f'(deviatoric strain fit, a fixed to {lat[np.isfinite(lat[:, 0]), 0][0]:.5g} A), '
                             f'with its reliability', fontsize=11)
                fig.tight_layout()
                figs.append((f'14_lattice_{m}', fig))
                fig, axs = plt.subplots(2, 4, figsize=(20, 9.6))
                for ax, (q, x, r0, unit) in zip(list(axs[0]) + list(axs[1][:2]), quantities):
                    reliability_map(ax, pmap(x), rel, fr, 'RdBu_r', r0 - lims[q], r0 + lims[q], f'{m}: {q}',
                                    label=unit, grey=GREY_FILTERED, threshold=ri_threshold)
                _ri_hexbin(axs[1][2], quantities[5][1], rel[idx], 'c/a', ri_threshold)
                _ri_hexbin(axs[1][3], quantities[1][1], rel[idx], 'c (Angstrom)', ri_threshold)
                fig.suptitle(f'{label}: {m} lattice parameters where RI >= {ri_threshold:g} (grey: RI < '
                             f'{ri_threshold:g}, white: no grain; {ri_txt})', fontsize=10)
                fig.tight_layout()
                figs.append((f'15_lattice_reliability_{m}', fig))
    if tables:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        for m, df in tables.items():
            v = df[df['valid'] & ~df['duplicate']]
            pb = v[v['before']].groupby('cluster').size()
            pa = v.groupby('cluster').size()
            axs[0].scatter(pb.reindex(pa.index).fillna(0) + 1, pa + 1, s=6, label=m, alpha=0.6)
            axs[1].hist(v['nb_indexed'], bins=60, histtype='step', label=m)
        axs[0].set_xscale('log'); axs[0].set_yscale('log')
        axs[0].set_xlabel('points per grain before (+1)'); axs[0].set_ylabel('points per grain after (+1)')
        axs[0].plot([1, 1e5], [1, 1e5], 'k:', lw=0.8)
        axs[1].set_xlabel('indexed spots per refined grain (valid)')
        for ax in axs:
            ax.legend(fontsize=8)
        fig.tight_layout()
        figs.append(('12_grain_sizes_spots', fig))
    pdf = rep / f"report_grain_refinement_{label.replace('/', '_')}.pdf"
    with PdfPages(pdf) as pp:
        fig = plt.figure(figsize=(8.27, 11.69))
        lines = [label, '', 'grain-clusters refined on all the images of the map', f"results: {out}",
                 f"representative matrix of a cluster: mean orientation; screening: >= {summary['min_matches']} "
                 f"(and >= {summary.get('min_rate')} of the simulated) spots closer than {summary['ang_tol_screen_deg']} deg (E <= {summary['emax_screen']} keV)",
                 f"valid refined grain: {summary['valid']}; maps: {fr['hlab'].split()[0]} horizontal, "
                 f"{fr['vlab'].split()[0]} vertical", f"images: {summary['images']}, total {summary.get('wall_min')} min",
                 *timing_lines(summary),
                 *([f"final step: rejection of the suspicious spots and refit "
                    f"({', '.join(f'{k} {v}' for k, v in summary['spot_rejection'].items())})"]
                   if summary.get('spot_rejection') else []),
                 'reliability of the strain values: maps of the nb of indexed spots and of the pixel deviation of the '
                 'same grain; reliability index RI = min(1, n / n_ref) x clip((1 px - pixdev) / (1 px - pixdev_ref), 0, 1), '
                 'n_ref / pixdev_ref = 90th / 10th percentiles of the valid grains of the material (RI = 1: as well '
                 'determined as the best grains of the map, 0: at the validity limit); figures 13 (strain) and 15 '
                 f'(lattice parameters): values shown only where RI >= {ri_threshold:g}, grey elsewhere; figures 14: '
                 'lattice parameters (deviatoric strain fit, a fixed to the reference value: b, c, angles, c/a)',
                 '']
        for m, d in summary.get('materials', {}).items():
            lines.append(f'{m}: ' + ', '.join(f'{k} {v:.3g}' if isinstance(v, float) else f'{k} {v}'
                                              for k, v in d.items()))
        import textwrap
        txt = '\n'.join(sum((textwrap.wrap(x, 100) or [''] for x in lines), []))
        fig.text(0.06, 0.95, txt, va='top', family='monospace', fontsize=7.5)
        pp.savefig(fig)
        plt.close(fig)
        for fname, f in figs:
            f.savefig(rep / f'{fname}.png', dpi=110)
            pp.savefig(f)
            plt.close(f)
    return pdf


def refine_indexed_map(config: Union[str, Path], materials: Optional[Sequence[str]] = None, **kwargs) -> dict:
    """grain-cluster refinement on all the images (refine_clusters_map()) and fitfiles_<material>_refined
    (write_refined_fitfiles()) of a map indexed by the notebooks 1, 1b, 1c, 1d or the quickstart (configuration
    of the map: its fit_folder; configuration with a sequence of steps (1b, 1c): each fitfiles_<folder> of the
    steps, with the configuration of that folder). Results next to the .fit folders: grain_refinement/ (tables,
    report, grain_###/ per material) and fitfiles_<material>_refined (default folders of the notebooks 2, 3, 4 and
    of the quickstart maps). materials: None = all. kwargs: of refine_clusters_map (redo, device, nb_cpus,
    min_rate, min_cluster_size ...). Materials already done are skipped (redo=True: computed again).
    Returns {material: summary}"""
    from LaueTools import indexing_batch as IB
    cfg = IB.load_config(config)
    out = {}
    if cfg.get('sequence'):
        from LaueTools import indexing_sequence as IS
        for st in IS.normalize_sequence(cfg)['steps']:
            m = st['key_material']
            if ((materials and m not in materials) or st.get('write_fitfile') is False or m in out
                    or not Path(st['folder_path']).is_dir()):
                continue
            cf = IS.folder_config(cfg, st['folder'])
            out[m] = refine_clusters_map(cf['configfile'], fit_folders={m: st['folder_path']}, **kwargs)
    else:
        m = cfg['material']['key_material']
        if not materials or m in materials:
            out[m] = refine_clusters_map(config, fit_folders={m: cfg['output']['fit_folder']}, **kwargs)
    return out


def reject_spots_indexed_map(config: Union[str, Path], materials: Optional[Sequence[str]] = None,
                             **kwargs) -> dict:
    """reject_spots_results() (spot rejection + refit on a grain-cluster refinement ALREADY DONE) for a map indexed by
    the notebooks 1, 1b, 1c, 1d or the quickstart (same folders as refine_indexed_map(): results of
    <parent of the .fit folder>/grain_refinement -> grain_refinement_<method>). kwargs: of reject_spots_results()
    (method 'lmeds+rls' (default) / 'lmeds' / 'lmeds+loo' / 'loo', write_fitfiles, nb_cpus, new_out_name, k, min_spots ...).
    Returns {material: summary}"""
    from LaueTools import indexing_batch as IB
    cfg = IB.load_config(config)
    out = {}
    if cfg.get('sequence'):
        from LaueTools import indexing_sequence as IS
        for st in IS.normalize_sequence(cfg)['steps']:
            m = st['key_material']
            if (materials and m not in materials) or m in out or not Path(st['folder_path']).is_dir():
                continue
            root = Path(st['folder_path']).parent
            if not (root / kwargs.get('out_name', 'grain_refinement') / f'grains_{m}.csv').is_file():
                continue
            cf = IS.folder_config(cfg, st['folder'])
            out[m] = reject_spots_results(cf['configfile'], fit_folders={m: st['folder_path']}, materials=[m],
                                          **kwargs)
    else:
        m = cfg['material']['key_material']
        if not materials or m in materials:
            out[m] = reject_spots_results(config, fit_folders={m: cfg['output']['fit_folder']}, materials=[m],
                                          **kwargs)
    return out
