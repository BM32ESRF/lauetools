"""Screening of the Laue spots used by the refinement of each grain (stage 3, after the grain-cluster refinement)

The strain and lattice parameters of a grain are fitted on the positions of its indexed spots. A few spots with an
uncertain position (weak, broad, asymmetric, saturated) or biased by a neighbouring spot of another grain (overlap,
parasitic spot in the fit box) bias the fit. This module scores every spot of every grain of an image from the
properties already measured (no new peak search):

  .fit files (refined grains, e.g. fitfiles_<material>_refined)  per spot: pixDev (residual of the refinement),
      peak_fwaxmaj / peak_fwaxmin (fwhm), Xdev / Ydev (fitted center - initial position: asymmetric or multi-component
      spot), peak_bkg, Ipixmax, Itot
  .cor file of the image  all the spots found by the peak search (indexed or not): isolation of a spot
  the other grains of the image (all materials)  spots used by two grains (shared), theoretical spots of another
      grain close to the spot (its pattern overlaps: hidden or weak spot in the fit box)
  [option] the raw image (read only): ROI centered on the spot, other components above the background (second spot
      in the ROI), intensity centroid far from the fitted center, flux outside the main component

flags (thresholds DEFAULT_CRITERIA, relative to the spots of the same grain when 'rel'):
  resid      pixDev > max(median + k_mad x 1.4826 MAD, min_resid) of the grain (outlier of the refinement)
  offset     |(Xdev, Ydev)| > max_offset pixel
  elongated  (fwhm major / minor) > max_elong_rel x median of the grain
  broad      mean fwhm > max_width_rel x median of the grain
  weak       (Ipixmax - bkg) / sqrt(bkg) < min_snr
  saturated  Ipixmax >= saturation of the detector
  crowded    another spot of the .cor file closer than min_isolation pixel
  shared     the same experimental spot is indexed by another grain of the image
  overlap    a theoretical spot of another grain (not the same experimental spot) closer than overlap_dist pixel
  roi_*      (raw image) roi_multi: other component >= roi_second x max; roi_offset: centroid - center > roi_max_offset;
             roi_spread: flux outside the main component > roi_max_outside

screen_image() / screen_map(): table of all the spots with these indicators and 'reject' (any flag of
REJECT_FLAGS). Next step (screened_cor_files() + indexing_batch.refine_grains(cor_folders=...)): each grain refined
again with the .cor file of its image without the rejected spots (and without the .cor spots around them, so that
no neighbour is matched instead), from its refined UB matrix.

Only .fit, .cor (PROCESSED_DATA) and raw images (RAW_DATA, read only) are read.
"""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

FIT_SPOT_COLUMNS = ['spot_index', 'Intensity', 'h', 'k', 'l', 'pixDev', 'energy', 'Xexp', 'Yexp', '2theta_exp',
                    'chi_exp', 'Xtheo', 'Ytheo', '2theta_theo', 'chi_theo', 'Qx', 'Qy', 'Qz', 'peak_Itot',
                    'peak_fwaxmaj', 'peak_fwaxmin', 'peak_inclination', 'Xdev', 'Ydev', 'peak_bkg', 'Ipixmax',
                    'grainindex']

DEFAULT_CRITERIA = dict(k_mad=3.5, min_resid=0.5, max_offset=1.5, max_elong_rel=2.0, max_width_rel=2.0, min_snr=5.,
                        saturation=None, min_isolation=6., shared_tol=1.0, overlap_dist=4.,
                        roi_half=10, roi_nsigma=5., roi_second=0.2, roi_max_offset=1.0, roi_max_outside=0.3)
REJECT_FLAGS = ('resid', 'offset', 'elongated', 'broad', 'saturated', 'crowded', 'shared', 'overlap',
                'roi_multi', 'roi_offset', 'roi_spread')


def read_fit_spots(fitfile: Union[str, Path]):
    """pandas table of the indexed spots of a .fit file (columns of '##spot_index ...', FIT_SPOT_COLUMNS)"""
    import pandas as pd
    lines = Path(fitfile).read_text().splitlines()
    cols, rows = None, []
    for line in lines:
        if line.startswith('##spot_index'):
            cols = line[2:].split()
            continue
        if cols is not None:
            if not line or line.startswith('#'):
                if rows:
                    break
                continue
            vals = line.split()
            if len(vals) == len(cols):
                rows.append([float(v) for v in vals])
    df = pd.DataFrame(rows, columns=cols or FIT_SPOT_COLUMNS)
    for c in ('h', 'k', 'l', 'spot_index'):
        if c in df:
            df[c] = df[c].round().astype(int)
    return df


def read_cor_spots(corfile: Union[str, Path]) -> np.ndarray:
    """(n, 2) X, Y of all the spots of a .cor file"""
    from LaueTools import IOLaueTools as IOLT
    data = IOLT.readfile_cor(str(corfile))[0]
    data = np.atleast_2d(np.asarray(data, float))
    return data[:, 2:4] if data.shape[1] >= 4 else np.empty((0, 2))


def _nearest(xy: np.ndarray, ref: np.ndarray, exclude_self: bool = False) -> np.ndarray:
    """distance of each point of xy to its nearest point of ref (inf if none); exclude_self: ignore distances < 0.3"""
    if not len(ref) or not len(xy):
        return np.full(len(xy), np.inf)
    d = np.hypot(xy[:, None, 0] - ref[None, :, 0], xy[:, None, 1] - ref[None, :, 1])
    if exclude_self:
        d[d < 0.3] = np.inf
    return d.min(axis=1)


def roi_metrics(image: np.ndarray, spots, half: int = 10, nsigma: float = 5.) -> Dict[str, np.ndarray]:
    """indicators of the raw image ROI (2 half + 1 pixels) centered on each spot (Xexp, Yexp; image[Y, X]):
    'roi_second' (intensity of the 2nd component above bkg / main one), 'roi_dx', 'roi_dy' (pixel: intensity
    centroid of the main component - fitted center, with the constant shift of the pixel conventions, removed by
    screen_image()), 'roi_outside' (flux above bkg outside the main component / total)"""
    from scipy import ndimage
    n = len(spots)
    out = {'roi_second': np.full(n, np.nan), 'roi_dx': np.full(n, np.nan), 'roi_dy': np.full(n, np.nan),
           'roi_outside': np.full(n, np.nan)}
    ny, nx = image.shape
    for k, (x, y, bkg) in enumerate(zip(spots['Xexp'], spots['Yexp'], spots['peak_bkg'])):
        ix, iy = int(round(x)), int(round(y))
        x0, x1, y0, y1 = max(ix - half, 0), min(ix + half + 1, nx), max(iy - half, 0), min(iy + half + 1, ny)
        roi = image[y0:y1, x0:x1].astype(float)
        if roi.size < 9:
            continue
        b = np.median(np.concatenate([roi[0], roi[-1], roi[:, 0], roi[:, -1]])) if np.isnan(bkg) or bkg <= 0 else bkg
        net = roi - b
        mask = net > nsigma * np.sqrt(max(b, 1.))
        lab, nlab = ndimage.label(mask)
        if nlab == 0:
            continue
        peak = np.array(ndimage.maximum(net, lab, range(1, nlab + 1)))
        flux = np.array(ndimage.sum(net, lab, range(1, nlab + 1)))
        # main component: the one containing (or closest to) the fitted center
        cy, cx = y - y0, x - x0
        cyi, cxi = int(round(min(max(cy, 0), roi.shape[0] - 1))), int(round(min(max(cx, 0), roi.shape[1] - 1)))
        main = lab[cyi, cxi]
        if main == 0:
            main = int(np.argmax(peak)) + 1
        others = [i for i in range(nlab) if i != main - 1]
        out['roi_second'][k] = float(peak[others].max() / peak[main - 1]) if others else 0.
        out['roi_outside'][k] = float(flux[others].sum() / flux.sum()) if others and flux.sum() > 0 else 0.
        yy, xx = np.nonzero(lab == main)
        w = net[yy, xx]
        if w.sum() > 0:   # signed; the pixel convention shift (~1 pixel) is removed in screen_image()
            out['roi_dx'][k] = float((xx * w).sum() / w.sum() - cx)
            out['roi_dy'][k] = float((yy * w).sum() / w.sum() - cy)
    return out


def spot_flags(spots, others_used: np.ndarray, others_theo: np.ndarray, cor_xy: np.ndarray,
               criteria: Optional[dict] = None):
    """indicators and flags of the spots of one grain at one image (table of read_fit_spots(), + roi_* columns if
    measured). others_used: (n, 2) Xexp, Yexp of the spots indexed by the other grains of the image; others_theo:
    their Xtheo, Ytheo; cor_xy: all the spots of the .cor file. Adds the indicator, flag and 'reject' columns"""
    c = {**DEFAULT_CRITERIA, **(criteria or {})}
    s = spots.copy()
    xy = s[['Xexp', 'Yexp']].to_numpy(float)
    res = s['pixDev'].to_numpy(float)
    med = np.median(res)
    mad = 1.4826 * np.median(np.abs(res - med))
    s['resid_limit'] = max(med + c['k_mad'] * mad, c['min_resid'])
    s['offset_px'] = np.hypot(s['Xdev'], s['Ydev'])
    fmaj, fmin = s['peak_fwaxmaj'].to_numpy(float), s['peak_fwaxmin'].to_numpy(float)
    elong = np.maximum(fmaj, fmin) / np.maximum(np.minimum(fmaj, fmin), 1e-3)
    width = 0.5 * (fmaj + fmin)
    s['elongation'], s['fwhm'] = elong, width
    s['snr'] = (s['Ipixmax'] - s['peak_bkg']) / np.sqrt(np.maximum(s['peak_bkg'], 1.))
    s['isolation_px'] = _nearest(xy, cor_xy, exclude_self=True)
    s['shared_px'] = _nearest(xy, others_used)
    s['overlap_px'] = _nearest(xy, others_theo)
    flags = {
        'resid': res > s['resid_limit'],
        'offset': s['offset_px'] > c['max_offset'],
        'elongated': elong > c['max_elong_rel'] * np.median(elong),
        'broad': width > c['max_width_rel'] * np.median(width),
        'weak': s['snr'] < c['min_snr'],
        'saturated': (s['Ipixmax'] >= c['saturation']) if c['saturation'] else np.zeros(len(s), bool),
        'crowded': s['isolation_px'] < c['min_isolation'],
        'shared': s['shared_px'] < c['shared_tol'],
        'overlap': (s['overlap_px'] < c['overlap_dist']) & (s['shared_px'] >= c['shared_tol']),
    }
    if 'roi_second' in s:
        flags['roi_multi'] = s['roi_second'] >= c['roi_second']
        flags['roi_offset'] = s['roi_offset'] > c['roi_max_offset']
        flags['roi_spread'] = s['roi_outside'] > c['roi_max_outside']
    for k, v in flags.items():
        s[f'flag_{k}'] = np.asarray(v, bool)
    s['reject'] = np.any([s[f'flag_{k}'] for k in flags if k in REJECT_FLAGS], axis=0)
    return s


def _image_fitfiles(cfg: dict, image: int, fit_folders: Dict[str, Union[str, Path]]) -> List[tuple]:
    """[(material, grain k, path)] of the .fit files of an image in the folders {material: folder}"""
    from LaueTools import indexing_batch as IB
    out = []
    for m, folder in fit_folders.items():
        k = 0
        while True:
            f = IB.fitfile_path(cfg, image, k, fit_folder=folder)
            if not f.is_file():
                break
            out.append((m, k, f))
            k += 1
    return out


def screen_image(cfg: dict, image: int, fit_folders: Dict[str, Union[str, Path]], criteria: Optional[dict] = None,
                 raw_image: bool = False):
    """spots of all the grains of one image (fit_folders {material: folder of .fit files, e.g. the refined
    folders}) with their indicators and flags (spot_flags()); raw_image: ROI indicators from the raw image (read
    only, image_folder of the configuration)"""
    import pandas as pd
    from LaueTools import indexing_batch as IB
    c = {**DEFAULT_CRITERIA, **(criteria or {})}
    grains = []
    for m, k, f in _image_fitfiles(cfg, image, fit_folders):
        sp = read_fit_spots(f)
        if len(sp):
            sp['material'], sp['grain'], sp['image'] = m, k, image
            grains.append(sp)
    if not grains:
        return pd.DataFrame()
    cor_xy = read_cor_spots(IB.corfile_path(cfg, image))
    img = None
    if raw_image:
        img = read_raw_image(cfg, image)
    if img is not None:
        for sp in grains:
            for key, v in roi_metrics(img, sp, c['roi_half'], c['roi_nsigma']).items():
                sp[key] = v
        # constant shift between the pixel conventions of the peak search and of the image array: median of the image
        dx0 = np.nanmedian(np.concatenate([g['roi_dx'].to_numpy() for g in grains]))
        dy0 = np.nanmedian(np.concatenate([g['roi_dy'].to_numpy() for g in grains]))
        for sp in grains:
            sp['roi_offset'] = np.hypot(sp['roi_dx'] - dx0, sp['roi_dy'] - dy0)
    out = []
    for j, sp in enumerate(grains):
        others = [g for i, g in enumerate(grains) if i != j]
        used = np.concatenate([g[['Xexp', 'Yexp']].to_numpy(float) for g in others]) if others else np.empty((0, 2))
        theo = np.concatenate([g[['Xtheo', 'Ytheo']].to_numpy(float) for g in others]) if others else np.empty((0, 2))
        out.append(spot_flags(sp, used, theo, cor_xy, c))
    return pd.concat(out, ignore_index=True)


def read_raw_image(cfg: dict, image: int) -> np.ndarray:
    """raw image of the map (read only): <image_folder>/<prefix>####<suffix> of the peak search configuration"""
    from LaueTools import IOimagefile as IOI
    from LaueTools import indexing_batch as IB
    scan = cfg['scan']
    folder = cfg.get('peaksearch', {}).get('image_folder') or scan.get('image_folder')
    suffix = scan.get('image_suffix') or '.h5'
    if folder is None:   # configs/peaksearch.yaml of the map
        import yaml
        ps = Path(cfg['configfile']).with_name('peaksearch.yaml')
        pcfg = yaml.safe_load(ps.read_text())
        folder, suffix = pcfg['scan']['image_folder'], pcfg['scan'].get('suffix') or '.h5'
        label = pcfg.get('detector', {}).get('CCDLabel') or cfg.get('detector', {}).get('CCDLabel') or 'EIGER_4MCdTe'
    else:
        label = cfg.get('detector', {}).get('CCDLabel') or 'EIGER_4MCdTe'
    path = Path(folder) / f"{scan['prefix']}{image:0{scan['nbdigits']}d}{suffix}"
    return np.asarray(IOI.readCCDimage(str(path), CCDLabel=label)[0])


def _screen_task(args):
    cfg, image, fit_folders, criteria, raw_image = args
    try:
        return screen_image(cfg, image, fit_folders, criteria, raw_image)
    except Exception as err:   # noqa: BLE001 (one bad image does not stop the map)
        import pandas as pd
        return pd.DataFrame({'image': [image], 'error': [repr(err)]})


def screen_map(config: Union[str, Path], fit_folders: Optional[Dict[str, Union[str, Path]]] = None,
               images: Optional[Sequence[int]] = None, criteria: Optional[dict] = None, raw_image: bool = False,
               nb_cpus: int = 16):
    """screen_image() of images (default all the images of the map) in parallel; fit_folders default: the refined
    folders of the map (fitfiles_<material>_refined, indexing_batch.fit_folder_candidates()). Returns the table of
    all the spots"""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    from LaueTools import indexing_batch as IB
    cfg = IB.load_config(config)
    if fit_folders is None:
        fit_folders = {}
        for c in IB.fit_folder_candidates(cfg, config):
            if c['kind'] == 'refined':
                fit_folders.setdefault(c['material'], c['folder'])
    if images is None:
        images = range(int(cfg['scan']['mapdims'][0]) * int(cfg['scan']['mapdims'][1]))
    tasks = [(cfg, int(i), fit_folders, criteria, raw_image) for i in images]
    with ProcessPoolExecutor(max(1, min(nb_cpus, len(tasks)))) as ex:
        parts = list(ex.map(_screen_task, tasks, chunksize=max(1, len(tasks) // (8 * nb_cpus))))
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def screened_cor_files(cfg: dict, table, output_folder: Union[str, Path], exclusion: float = 4.,
                       material: Optional[str] = None, min_spots: int = 10) -> Dict[tuple, Path]:
    """.cor file per (material, grain, image) of table (screen_map()) without its rejected spots and without the
    .cor spots closer than exclusion pixel to them (no neighbour matched instead): <output_folder>/<material>/
    g<grain>/<name>.cor, other columns kept. (material, grain, image) with less than min_spots kept spots are skipped.
    Returns {(material, grain, image): .cor file}"""
    from LaueTools import IOLaueTools as IOLT
    from LaueTools import indexing_batch as IB
    if 'RAW_DATA' in Path(output_folder).resolve().parts or 'RAW_DATA' in Path(output_folder).parts:
        raise PermissionError('RAW_DATA is read only: results are written (added) in PROCESSED_DATA')
    if Path(output_folder).resolve() == Path(cfg['output']['cor_folder'] if 'cor_folder' in cfg['output']
                                             else IB.corfile_path(cfg, 0).parent).resolve():
        raise ValueError('output_folder must be a new folder, not the folder of the .cor files')
    out = {}
    t = table if material is None else table[table['material'] == material]
    for (m, g, img), sp in t.groupby(['material', 'grain', 'image']):
        if (~sp['reject']).sum() < min_spots:
            continue
        cor = IB.corfile_path(cfg, int(img))
        data, header = _read_cor_text(cor)
        xy = data[:, 2:4]
        bad = sp.loc[sp['reject'], ['Xexp', 'Yexp']].to_numpy(float)
        keep = _nearest(xy, bad) > exclusion if len(bad) else np.ones(len(xy), bool)
        dest = Path(output_folder) / m / f'g{int(g)}' / cor.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(header + ''.join(row for row, k in zip(data_rows(cor), keep) if k))
        out[(m, int(g), int(img))] = dest
    return out


def _read_cor_text(cor: Path):
    rows = data_rows(cor)
    data = np.array([[float(v) for v in r.split()[:5]] for r in rows]) if rows else np.empty((0, 5))
    header = ''.join(line for line in cor.read_text().splitlines(keepends=True)
                     if not _is_data(line))
    return data, header


def _is_data(line: str) -> bool:
    return bool(re.match(r'\s*[-+]?\d', line))


def data_rows(cor: Path) -> List[str]:
    """data lines of a .cor file (spots), in the order of the file"""
    return [line for line in Path(cor).read_text().splitlines(keepends=True) if _is_data(line)]


def summary(table) -> dict:
    """fractions of flagged spots per flag and of rejected spots, per material"""
    out = {}
    for m, t in table.groupby('material'):
        flags = [c for c in t.columns if c.startswith('flag_')]
        out[m] = {'spots': int(len(t)), 'rejected_%': round(100 * t['reject'].mean(), 1),
                  **{c[5:] + '_%': round(100 * t[c].mean(), 1) for c in flags}}
    return out
