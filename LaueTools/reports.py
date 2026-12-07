"""Reports of the automated analysis of a dataset: PNG figures of each main step, rebuilt from the results files on
disk (whatever ran the step: notebook, SLURM job, script), and a PDF synthesis of all the steps done.

Steps of a 2D map (results folder = <PROCESSED_DATA mirror of the images>, configs/peaksearch.yaml, indexing.yaml):
- 'peaksearch': maps of the nb of peaks, total and max peak intensity, histogram, failures, test image with peaks
- 'grainimaging': mosaics of a few intense peaks, grain imaging of the most intense peaks and of a grid of ~12 ROIs
  (ROI counters 'max'), overview, maps of the brightest ROIs, grains without indexation (computed if compute=True)
- 'indexing': per material (sequence of indexation: one folder per material): nb of indexed spots, mean pixel
  deviation, nb of grains of the best (dominant) grain of each point, phase map; IPF maps x, y, z; deviatoric strain
  (sample frame) and von Mises maps; lattice parameters; distributions
- 'segmentation': grains (orientation clusters), KAM, GROD per material
Steps of DAXM:
- 'quickdaxm' (one wire scan, configs/daxm.yaml): depth histogram, spots on the detector, dips abacus
- 'grid' (grid of wire scans or series of single wire scans, <grid folder>/grid_settings.json): maps of the checks,
  depth layers, grains indexed in the layers vs depth, core logs (series of points)
- 'reconstruction' (configs/daxm.yaml with reconstruction/rec.h5): profiles of the spots vs depth, slices, grains of
  the indexed slices

Files: <results folder>/report/<step>_<figure>.png, report/report_index.json (figures and captions, kept between
calls) and report/report_<name>.pdf (title page with the key numbers of each step, then one figure per page).
gallery=True: also copied in the GALLERY mirror of PROCESSED_DATA (ESRF data portal).

Usage:
    import LaueTools.reports as RP
    RP.report('/data/visitor/<proposal>/bm32/<date>/PROCESSED_DATA/<sample>/<dataset>/scan0001')   # steps done
    RP.report(icfg['configfile'], steps=['indexing', 'segmentation'])
    python -m LaueTools.reports <config file or results folder> [--steps peaksearch indexing] [--gallery]
Also MW.run_step(..., report=True) and DW.run_quickdaxm_grid(..., report=True): report of the step at its end.
Results are only read (images in RAW_DATA too); everything is written in the results folder (PROCESSED_DATA).
"""
from __future__ import annotations

import datetime
import json
import shutil
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

MAP_STEPS = ('peaksearch', 'grainimaging', 'indexing', 'segmentation')
DAXM_STEPS = ('quickdaxm', 'grid', 'reconstruction')
REPORT_FOLDER = 'report'
INDEX_FILE = 'report_index.json'
STRAINS = ('eps_sample_xx', 'eps_sample_yy', 'eps_sample_zz', 'eps_sample_xy', 'eps_sample_xz', 'eps_sample_yz',
           'von_mises')
LATTICE = ('a', 'b', 'c', 'alpha', 'beta', 'gamma')


# --------------------------------------------------------------------------------------
#  REPORT: figures, index, PDF
# --------------------------------------------------------------------------------------
class Report:
    """figures of the steps of a dataset in <folder>/report (index kept between calls: steps reported at different
    times are all in the PDF)"""

    def __init__(self, folder: Union[str, Path], name: str, dpi: int = 110):
        folder = Path(folder)
        if 'RAW_DATA' in folder.parts:
            raise PermissionError(f'{folder}: reports are written in PROCESSED_DATA, never in RAW_DATA')
        self.folder = folder / REPORT_FOLDER
        self.folder.mkdir(parents=True, exist_ok=True)
        self.name, self.dpi = name, dpi
        path = self.folder / INDEX_FILE
        self.index = json.loads(path.read_text()) if path.exists() else {'name': name, 'steps': {}}

    def start(self, step: str, info: Optional[Dict[str, Any]] = None):
        """new report of a step: its former figures removed"""
        for entry in self.index['steps'].get(step, {}).get('figures', []):
            (self.folder / entry['file']).unlink(missing_ok=True)
        self.index['steps'][step] = {'date': f'{datetime.datetime.now():%Y-%m-%d %H:%M}', 'info': info or {},
                                     'figures': []}

    def add(self, step: str, fig, name: str, caption: str = ''):
        """save a matplotlib figure (or Axes) as <step>_<name>.png and close it"""
        import matplotlib.pyplot as plt
        fig = getattr(fig, 'figure', fig)
        file = f'{step}_{name}.png'
        fig.savefig(self.folder / file, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        self.index['steps'].setdefault(step, {'figures': [], 'info': {}})['figures'].append(
            {'file': file, 'caption': caption})

    def note(self, step: str, **info):
        """add key figures (info) of step to the index of the report"""
        self.index['steps'].setdefault(step, {'figures': [], 'info': {}})['info'].update(info)

    def save(self):
        """write the index of the report (JSON) in its folder"""
        (self.folder / INDEX_FILE).write_text(json.dumps(self.index, indent=1, default=str))

    def pdf(self, order: Sequence[str] = MAP_STEPS + DAXM_STEPS) -> Path:
        """report_<name>.pdf: title page (key numbers of each step), then one page per figure"""
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        import matplotlib.image as mpimg
        steps = [s for s in order if s in self.index['steps']] + \
            [s for s in self.index['steps'] if s not in order]
        path = self.folder / f'report_{_safe(self.name)}.pdf'
        with plt.ioff(), PdfPages(path) as pdf:
            fig = plt.figure(figsize=(11.69, 8.27))
            from LaueTools import map_workflow as MW
            lines = [f'LaueTools report: {self.name}', MW._path_two_lines(self.folder.parent),
                     f'{datetime.datetime.now():%Y-%m-%d %H:%M}', '']
            for s in steps:
                entry = self.index['steps'][s]
                lines.append(f"{s} ({entry.get('date', '')}): {len(entry['figures'])} figures")
                for k, v in entry.get('info', {}).items():
                    lines.append(f'      {k}: {v}')
            fig.text(0.04, 0.96, '\n'.join(lines[:3]), fontsize=11, va='top', weight='bold')
            fig.text(0.04, 0.84, '\n'.join(lines[3:]), fontsize=8.5, va='top', family='monospace')
            pdf.savefig(fig)
            plt.close(fig)
            for s in steps:
                for entry in self.index['steps'][s]['figures']:
                    file = self.folder / entry['file']
                    if not file.exists():
                        continue
                    fig = plt.figure(figsize=(11.69, 8.27))
                    ax = fig.add_axes([0.02, 0.02, 0.96, 0.9])
                    ax.imshow(mpimg.imread(file))
                    ax.axis('off')
                    fig.suptitle(f"{s}: {entry['caption'] or entry['file']}", fontsize=10)
                    pdf.savefig(fig)
                    plt.close(fig)
        return path

    def to_gallery(self) -> Optional[Path]:
        """copy of the report folder in the GALLERY mirror of PROCESSED_DATA (None if not possible)"""
        from LaueTools import map_workflow as MW
        target = MW.gallery_folder(self.folder)
        if target is None:
            return None
        try:
            target.mkdir(parents=True, exist_ok=True)
            for f in self.folder.glob('*'):
                if f.suffix in ('.png', '.pdf'):
                    shutil.copy2(f, target / f.name)
        except PermissionError:
            print(f'no permission to write in {target}: report kept in {self.folder}')
            return None
        return target


def _safe(name: str) -> str:
    return ''.join(c if c.isalnum() or c in '-_.' else '_' for c in str(name))


def _run_step(report: Report, step: str, function: Callable, *args, **kwargs) -> bool:
    """report of one step; an error is reported (and written in the index) without stopping the other steps"""
    import matplotlib.pyplot as plt
    try:
        with plt.ioff():
            function(report, *args, **kwargs)
        return True
    except Exception as exc:
        report.note(step, error=f'{type(exc).__name__}: {exc}')
        print(f'report of {step} failed: {type(exc).__name__}: {exc}')
        traceback.print_exc()
        return False
    finally:
        plt.close('all')


# --------------------------------------------------------------------------------------
#  MAPS: helpers
# --------------------------------------------------------------------------------------
def _grid2d(values, cfg: dict) -> np.ndarray:
    """values per image (index = slow x nfast + fast) -> array (slow, fast) for map_workflow.plot_map()"""
    nfast, nslow = cfg['scan']['mapdims']
    out = np.full(nfast * nslow, np.nan)
    values = np.asarray(values, dtype=float)
    out[:min(len(values), out.size)] = values[:out.size]
    return out.reshape(nslow, nfast)


def _per_image(index, values, cfg: dict) -> np.ndarray:
    nfast, nslow = cfg['scan']['mapdims']
    out = np.full(nfast * nslow, np.nan)
    index = np.asarray(index, dtype=int)
    keep = (index >= 0) & (index < out.size)
    out[index[keep]] = np.asarray(values, dtype=float)[keep]
    return out


def _maps(cfg: dict, panels, ncols: int = 3, title: str = ''):
    """figure of maps: panels [(values per image, title, cmap, vmin, vmax), ...]"""
    import matplotlib.pyplot as plt
    from LaueTools import map_workflow as MW
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.3 * nrows), squeeze=False)
    for ax, (values, label, cmap, vmin, vmax) in zip(axes.flat, panels):
        MW.plot_map(_grid2d(values, cfg), cfg, label, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax)
    for ax in axes.flat[len(panels):]:
        ax.axis('off')
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def _limits(values, symmetric: bool = False, percentiles=(2, 98)):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None, None
    lo, hi = np.percentile(v, percentiles)
    if symmetric:
        m = max(abs(lo), abs(hi))
        return -m, m
    return lo, hi


# --------------------------------------------------------------------------------------
#  PEAK SEARCH
# --------------------------------------------------------------------------------------
def report_peaksearch(report: Report, pcfg: dict):
    """maps of the nb of peaks, total and max intensity of the peaks, histogram, test image with its peaks"""
    import matplotlib.pyplot as plt
    from LaueTools import map_workflow as MW, peaksearch_batch as PB
    step = 'peaksearch'
    resfile = MW._results_file('peaksearch', pcfg)
    allresults = PB.load_results(resfile)['allresults'] if resfile.exists() else MW.load_corfiles(pcfg)
    index = np.array([r[0] for r in allresults], dtype=int)
    nbpeaks = np.array([r[1] for r in allresults], dtype=float)
    total = np.array([np.nansum(r[2][:, 2]) if r[1] > 0 and r[2] is not None and np.ndim(r[2]) == 2 else np.nan
                      for r in allresults])
    peakmax = np.array([np.nanmax(r[2][:, 2]) if r[1] > 0 and r[2] is not None and np.ndim(r[2]) == 2 else np.nan
                        for r in allresults])
    good = nbpeaks >= 0
    nfast, nslow = pcfg['scan']['mapdims']
    info = {'images': f'{len(allresults)} searched / {nfast * nslow} map points',
            'threshold': pcfg['peaksearch']['IntensityThreshold'],
            'median nb of peaks': float(np.median(nbpeaks[good])) if good.any() else None,
            'failed (not readable)': int((nbpeaks == -1).sum()), 'without peak': int((nbpeaks == 0).sum()),
            'too many local maxima': int((nbpeaks == -3).sum()),
            'calibration': pcfg['scan']['detfile'], 'config': str(pcfg['configfile'])}
    report.start(step, info)
    shown = np.where(good, nbpeaks, np.nan)
    report.add(step, _maps(pcfg, [
        (_per_image(index, shown, pcfg), 'nb of peaks', 'viridis', *_limits(shown)),
        (_per_image(index, np.log10(total), pcfg), 'log10 total intensity of the peaks', 'magma', *_limits(np.log10(total))),
        (_per_image(index, np.log10(peakmax), pcfg), 'log10 intensity of the brightest peak', 'magma',
         *_limits(np.log10(peakmax)))], title=f"{report.name}: peak search"), 'maps',
        'nb of peaks, total and maximum peak intensity of each image')
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].hist(nbpeaks[good], bins=60)
    axes[0].set_xlabel('nb of peaks per image')
    axes[0].set_ylabel('nb of images')
    labels = ['peaks found', 'no peak', 'too many maxima', 'not readable']
    counts = [(nbpeaks > 0).sum(), (nbpeaks == 0).sum(), (nbpeaks == -3).sum(), (nbpeaks == -1).sum()]
    axes[1].barh(labels, counts, color=['tab:green', 'tab:gray', 'tab:orange', 'tab:red'])
    for k, c in enumerate(counts):
        axes[1].text(c, k, f' {c}', va='center', fontsize=8)
    axes[1].set_xlabel('nb of images')
    fig.tight_layout()
    report.add(step, fig, 'statistics', 'distribution of the nb of peaks, images without peaks or failed')
    if good.any():   # an image of the median nb of peaks, with its peaks
        k = int(np.argmin(np.abs(np.where(good, nbpeaks, 1e9) - np.median(nbpeaks[good]))))
        try:
            image = PB.read_image(PB.image_path(pcfg, int(index[k])), pcfg['scan']['CCDLabel'])
            ax = PB.plot_peaks(image, allresults[k][2], pcfg['exclusion_boxes'],
                               title=f'image {index[k]}: {int(nbpeaks[k])} peaks')
            report.add(step, ax, 'test_image', f'image {index[k]} (median nb of peaks) and its peaks')
        except Exception as exc:
            report.note(step, test_image=f'not readable: {exc}')


# --------------------------------------------------------------------------------------
#  MOSAIC AND GRAIN IMAGING
# --------------------------------------------------------------------------------------
def _gi_params(pcfg: dict) -> dict:
    """parameters of grainimaging (scan_params_from_info()) from a peak search configuration"""
    from LaueTools import grainimaging as GI
    scan = pcfg['scan']
    info = {'image_folder': scan['image_folder'], 'CCDLabel': scan['CCDLabel'], 'prefix': scan['prefix'],
            'suffix': scan['suffix'], 'nbdigits': scan['nbdigits'], 'mapdims': scan['mapdims'],
            'fast_motor': scan['fast_motor'], 'slow_motor': scan['slow_motor'], 'command': pcfg.get('description', ''),
            'name': pcfg.get('name', ''), 'hdf5_file': scan.get('hdf5_logfile'), 'index': None}
    return GI.scan_params_from_info(info)


def _peak_rois(pcfg: dict, nb: int) -> List[List[int]]:
    """centers of the nb most intense peaks of the image of the map with most peaks (peak search results)"""
    from LaueTools import map_workflow as MW, peaksearch_batch as PB
    resfile = MW._results_file('peaksearch', pcfg)
    allresults = PB.load_results(resfile)['allresults'] if resfile.exists() else MW.load_corfiles(pcfg)
    best = max((r for r in allresults if r[1] > 0 and r[2] is not None), key=lambda r: r[1], default=None)
    if best is None:
        return []
    peaks = np.asarray(best[2])
    order = np.argsort(-peaks[:, 2])[:nb]
    return [[int(round(x)), int(round(y))] for x, y in peaks[order, :2]]


def report_grainimaging(report: Report, pcfg: dict, compute: bool = False, resource: str = 'kernel',
                        nb_mosaic: int = 6, nb_peak_rois: int = 100, nb_grid_rois: int = 12, boxsize=(8, 8),
                        nb_cpus: Optional[int] = None):
    """mosaics of the nb_mosaic most intense peaks, grain imaging (counter 'max') of the nb_peak_rois most intense
    peaks and of a grid of ~nb_grid_rois ROIs on the detector. compute=False: results computed before with the same
    ROIs only (else nothing); True: computed (all the images read twice; resource: 'kernel', 'local', 'magnifix3'...)"""
    from LaueTools import grainimaging as GI, dict_LaueTools as DictLT
    from LaueTools.scripts import roicountersplot as RCP
    step = 'grainimaging'
    params = _gi_params(pcfg)
    output = str(Path(pcfg['output']['dat_folder']).parent / 'grainimaging')
    peaks = _peak_rois(pcfg, max(nb_mosaic, nb_peak_rois))
    if not peaks:
        raise ValueError('no peak search results: no ROI on the peaks')
    height, width = DictLT.dict_CCD[params['CCDLabel']][0]
    gridstep = int(np.sqrt(width * height / nb_grid_rois))
    grid = GI.grid_roicenters(params['CCDLabel'], gridstep, boxsize)
    rois_grain = peaks[:nb_peak_rois] + [list(map(int, c)) for c in grid]
    runs = {'mosaic': (peaks[:nb_mosaic], ['mosaic', 'max']), 'grains': (rois_grain, ['max'])}
    results = {}
    for key, (rois, counters) in runs.items():
        if compute:
            results[key] = GI.run(params, rois, counters=counters, boxsize=boxsize, output=output, resource=resource,
                                  nb_cpus=nb_cpus)
        else:   # results of the same ROIs computed before
            results[key] = _cached_gi(params, rois, counters, boxsize, output)
    if all(v is None for v in results.values()):
        raise FileNotFoundError(f'no grain imaging results of these ROIs in {output}: compute=True to compute them')
    report.start(step, {'mosaic ROIs': len(runs['mosaic'][0]), 'grain imaging ROIs':
                        f"{len(peaks[:nb_peak_rois])} peaks + {len(grid)} grid", 'results folder': output})
    if results['mosaic'] is not None:
        fig, _ = GI.plot_mosaics(results['mosaic'], roiindices=range(min(nb_mosaic, 6)))
        report.add(step, fig, 'mosaics', f'mosaics of the {nb_mosaic} most intense peaks (pixels of the ROI in each image)')
    res = results['grains']
    if res is not None:
        fig, _ = GI.plot_grain_overview(res, 'max', threshold=0.5, monitor=None)
        report.add(step, fig, 'overview', 'ROIs lit at each point, sum of the scaled intensities, brightest ROI')
        fig, _ = RCP.plot_counter_maps(res, 'max', roiindices=range(min(15, len(peaks))), nbcols=5)
        report.add(step, fig, 'peak_rois', 'maps of the max intensity of the 15 most intense peaks')
        first_grid = len(peaks[:nb_peak_rois])
        fig, _ = RCP.plot_counter_maps(res, 'max', roiindices=range(first_grid, min(first_grid + 15, len(rois_grain))),
                                       nbcols=5)
        report.add(step, fig, 'grid_rois', 'maps of the max intensity of the ROIs of the grid on the detector')
        try:
            found = GI.find_grains(res, method='regions')
            if found['grains']:
                fig, _ = GI.plot_grain_segmentation(found, res)
                report.add(step, fig, 'grains', f"{len(found['grains'])} grains without indexation (ROIs lit together)")
                report.note(step, **{'grains without indexation': len(found['grains'])})
        except Exception as exc:
            report.note(step, grains=f'not found: {exc}')


def _cached_gi(params, rois, counters, boxsize, output):
    """results of GI.run() already computed with these parameters (None if not)"""
    import os
    import LaueTools.scripts.workflows as wf
    p = {**params, 'roicenters': [list(map(int, c)) for c in rois], 'counters': list(counters),
         'boxsize_X': int(boxsize[0]), 'boxsize_Y': int(boxsize[1])}
    workflow = wf.ROICountersWorkflow(p)
    path = os.path.join(output, f'roicounters_{wf.params_hash(workflow.params)}.h5')
    if not os.path.exists(path):
        return None
    results = wf.load_results(path)
    results['resultsfile'] = path
    return results


# --------------------------------------------------------------------------------------
#  INDEXATION
# --------------------------------------------------------------------------------------
def map_grains_table(icfg: dict):
    """all the grains of the .fit files of a map (every material of a sequence): Daxm/coresampling.read_map_grains()"""
    from LaueTools.Daxm import coresampling as CS
    return CS.read_map_grains(CS.map_fit_folders(icfg), icfg['scan']['prefix'], icfg['scan']['nbdigits'])


def report_indexing(report: Report, icfg: dict):
    """quality, phases, orientation (IPF), strain and lattice parameters of the dominant grain of each point"""
    import matplotlib.pyplot as plt
    from LaueTools import ipfmap as IPF
    step = 'indexing'
    table = map_grains_table(icfg)
    if not len(table):
        raise FileNotFoundError('no .fit file')
    nfast, nslow = icfg['scan']['mapdims']
    npts = nfast * nslow
    post = icfg['postprocess']
    min_spots, max_pixdev = post['MinimumNbIndexedSpots'], post['LargestMeanPixelResidue']
    materials = list(dict.fromkeys(table['material']))
    best = table.loc[table.groupby(['image', 'material'])['nb_spots'].idxmax()]
    reliable = best[(best['nb_spots'] >= min_spots) & (best['pixdev'] <= max_pixdev)]
    info = {'materials': ', '.join(materials), 'reliable points': f'nb spots >= {min_spots}, pixdev <= {max_pixdev}'}
    for m in materials:
        b = best[best['material'] == m]
        r = reliable[reliable['material'] == m]
        info[m] = (f"{b['image'].nunique()} points indexed, {r['image'].nunique()} reliable / {npts}; median "
                   f"{b['nb_spots'].median():.0f} spots, pixdev {b['pixdev'].median():.2f}")
    report.start(step, info)
    # phase map: material of the grain with the most spots at each point (reliable grains)
    top = reliable.loc[reliable.groupby('image')['nb_spots'].idxmax()] if len(reliable) else reliable
    phase = _per_image(top['image'], [materials.index(m) for m in top['material']], icfg)
    nb_all = table.groupby('image').size()
    panels = [(phase, 'phase: ' + ', '.join(f'{k}={m}' for k, m in enumerate(materials)), 'tab10', -0.5, 9.5),
              (_per_image(nb_all.index, nb_all.values, icfg), 'nb of grains (all materials)', 'viridis', 0, None)]
    report.add(step, _maps(icfg, panels, ncols=2, title=f'{report.name}: phases'), 'phases',
               'material of the dominant reliable grain, nb of grains found at each point')
    for m in materials:
        b = best[best['material'] == m]
        nb_m = table[table['material'] == m].groupby('image').size()
        panels = [(_per_image(b['image'], b['nb_spots'], icfg), f'{m}: nb of indexed spots (best grain)', 'viridis',
                   0, None),
                  (_per_image(b['image'], b['pixdev'], icfg), f'{m}: mean pixel deviation', 'magma_r', 0,
                   _limits(b['pixdev'])[1]),
                  (_per_image(nb_m.index, nb_m.values, icfg), f'{m}: nb of grains found', 'viridis', 0, None)]
        report.add(step, _maps(icfg, panels, title=f'{report.name}: indexation quality, {m}'), f'quality_{m}',
                   f'{m}: indexed spots, pixel deviation and nb of grains')
        r = reliable[reliable['material'] == m]
        if not len(r):
            continue
        UB = np.full((npts, 3, 3), np.nan)
        keep = r['image'].to_numpy(int) < npts
        UB[r['image'].to_numpy(int)[keep]] = np.array([np.asarray(u, float) for u in r['UB']])[keep]
        group = IPF.laue_group_of_material(m)
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.3), gridspec_kw={'width_ratios': [1, 1, 1, 0.8]})
        from LaueTools import map_workflow as MW
        for ax, axis in zip(axes, 'xyz'):
            rgb = IPF.ipf_rgb_map(UB, (nslow, nfast), group, axis)
            rgba = np.ones(rgb.shape[:2] + (4,))
            rgba[..., :3] = np.nan_to_num(rgb)
            rgba[..., 3] = np.all(np.isfinite(rgb), axis=2)
            ax.set_facecolor('black')
            MW.plot_map(rgba, icfg, f'{m}: IPF-{axis.upper()} (sample frame)', ax=ax)
        IPF.plot_ipf_key(group, ax=axes[-1], directions=IPF.sample_directions_in_crystal(UB[np.isfinite(UB[:, 0, 0])], 'z'),
                         title=f'{group} (points: IPF-Z)')
        fig.tight_layout()
        report.add(step, fig, f'orientation_{m}', f'{m}: orientation of the dominant grain (black: not reliable)')
        strains = [q for q in STRAINS if q in r and r[q].notna().any()]
        if strains:
            panels = [(_per_image(r['image'], r[q], icfg), f'{m}: {q} (1e-3)', 'RdBu_r' if q != 'von_mises' else 'magma',
                       *_limits(r[q], symmetric=q != 'von_mises')) for q in strains]
            report.add(step, _maps(icfg, panels, ncols=4, title=f'{report.name}: deviatoric strain, {m}'),
                       f'strain_{m}', f'{m}: deviatoric strain in the sample frame and von Mises strain (1e-3)')
        lattice = [q for q in LATTICE if q in r and r[q].notna().any() and np.nanstd(r[q]) > 0]
        if lattice:
            panels = [(_per_image(r['image'], r[q], icfg), f'{m}: {q}', 'viridis', *_limits(r[q])) for q in lattice]
            report.add(step, _maps(icfg, panels, ncols=3, title=f'{report.name}: lattice parameters, {m}'),
                       f'lattice_{m}', f'{m}: lattice parameters of the deviatoric refinement')
        quantities = strains + lattice
        if quantities:
            fig, axes = plt.subplots(1, len(quantities), figsize=(2.6 * len(quantities), 2.8), squeeze=False)
            for ax, q in zip(axes[0], quantities):
                v = r[q].dropna()
                ax.hist(v.clip(*_limits(v, percentiles=(0.5, 99.5))), bins=50)
                ax.set_xlabel(q, fontsize=8)
                ax.set_title(f'median {v.median():.4g}', fontsize=7)
            fig.tight_layout()
            report.add(step, fig, f'distributions_{m}', f'{m}: distributions over the reliable points')


def report_segmentation(report: Report, icfg: dict, threshold: float = 1., min_size: int = 10):
    """grains (orientation clusters), KAM and GROD of each material"""
    import matplotlib.pyplot as plt
    from LaueTools import map_workflow as MW, orientationclustering as OC, indexing_sequence as IS
    step = 'segmentation'
    cfgs = ({IS.normalize_sequence(icfg)['steps'][k]['key_material']: IS.folder_config(icfg, f)
             for k, f in enumerate(IS.step_folders(IS.normalize_sequence(icfg)))}
            if icfg.get('sequence') else {icfg['material']['key_material']: icfg})
    report.start(step, {'threshold (deg)': threshold, 'min grain size (points)': min_size})
    for m, c in cfgs.items():
        result, analyzer = MW.segmentation(c, threshold=threshold, min_cluster_size=min_size)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        MW.plot_clusters(result, analyzer, c, min_size=min_size, ax=axes[0])
        kam = OC.compute_kam(analyzer, result, symmetry=result.symmetry)
        grod = OC.compute_grod_map(result, analyzer)
        MW.plot_map(kam, c, f'{m}: KAM (deg)', ax=axes[1], cmap='magma', vmin=0, vmax=np.nanpercentile(kam, 98))
        MW.plot_map(grod, c, f'{m}: GROD (deg)', ax=axes[2], cmap='magma', vmin=0, vmax=np.nanpercentile(grod, 98))
        fig.tight_layout()
        report.add(step, fig, f'grains_{m}', f'{m}: grains (misorientation < {threshold} deg), KAM, GROD')
        clusters = getattr(result, 'clusters', None)
        report.note(step, **{f'{m} grains': len(clusters) if clusters is not None else 'see figure'})


# --------------------------------------------------------------------------------------
#  DAXM
# --------------------------------------------------------------------------------------
def report_quickdaxm(report: Report, cfg: dict):
    """one wire scan: depth histogram, spots on the detector coloured by depth, dips abacus"""
    import matplotlib.pyplot as plt
    from LaueTools import daxm_workflow as DW
    from LaueTools.Daxm import quickdaxm as QD
    step = 'quickdaxm'
    results = DW.load_quickdaxm(cfg)
    spots = results['spots']
    found = np.isfinite(spots['ybeam'])
    report.start(step, {'spots': int(len(spots['X'])), 'spots with a depth': int(found.sum()),
                        'calibration': results.get('calibfile')})
    for name, function, caption in (('histogram', QD.plot_histogram, 'depth (ybeam) of the spots'),
                                    ('spots', QD.plot_spots, 'spots on the detector, colour: position along the beam'),
                                    ('abacus', QD.plot_abacus, 'dips of the spots vs pixel Y and the wire shadows')):
        fig, ax = plt.subplots(figsize=(8, 6))
        function(results, ax=ax)
        report.add(step, fig, name, caption)


def report_grid(report: Report, settings: dict, materials: Sequence[str] = ('Zr', 'Cr'), nb_grains: int = 2):
    """grid of wire scans or series of points: maps (or profiles) of the checks, depth layers, indexed grains vs depth,
    core logs of a series of points"""
    import matplotlib.pyplot as plt
    import pandas as pd
    from LaueTools import daxm_workflow as DW
    from LaueTools.Daxm import grains3d as G3
    step = 'grid'
    summary = DW.load_grid_summary(settings)
    layers = DW.load_grid_layers(settings)
    report.start(step, {'scans': len(summary), 'layers': len(layers), 'folder': settings['grid_folder']})
    columns = [c for c in ('offset', 'p0_shift', 'spots_with_depth', 'spread', 'mismatch', 'nb_layers', 'ybeam_median')
               if c in summary]
    if len(summary) and summary['row'].notna().all():
        fig, axes = plt.subplots(2, 4, figsize=(18, 7))
        for ax, c in zip(axes.flat, columns):
            values = DW.grid_map(summary, c)
            im = ax.imshow(values, origin='lower', cmap='viridis', vmin=_limits(values)[0], vmax=_limits(values)[1])
            ax.set_title(c, fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.8)
        for ax in axes.flat[len(columns):]:
            ax.axis('off')
    else:   # series of points: values vs scan
        fig, axes = plt.subplots(len(columns), 1, figsize=(12, 1.6 * len(columns)), sharex=True, squeeze=False)
        for ax, c in zip(axes[:, 0], columns):
            ax.plot(summary['position'], summary[c], 'o-', ms=3)
            ax.set_ylabel(c, fontsize=8)
        axes[-1, 0].set_xlabel('scan')
    fig.tight_layout()
    report.add(step, fig, 'checks', 'surface offset, p0 shift, spots with a depth, 2-wire spread, mismatch, layers')
    checks_file = Path(settings['grid_folder']) / 'grid_checks.csv'
    if checks_file.exists():
        try:
            checks = pd.read_csv(checks_file)
            DW.plot_grid_checks(checks, kind='map' if checks['row'].notna().all() else 'sequence')
            report.add(step, plt.gcf(), 'acquisition', 'checks of the acquisition and of the wire motion')
        except Exception as exc:
            report.note(step, acquisition=f'not plotted: {exc}')
    if len(layers):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].scatter(layers['position'], layers['ybeam'], s=6 + 0.05 * layers['nb_spots'], c=layers['extent'])
        axes[0].set_xlabel('scan')
        axes[0].set_ylabel('ybeam of the layer (µm)')
        axes[1].hist(layers['ybeam'], bins=40, weights=layers['nb_spots'])
        axes[1].set_xlabel('ybeam (µm)')
        fig.tight_layout()
        report.add(step, fig, 'layers', 'depth layers of the scans (size: nb of spots)')
    folder = Path(settings['grid_folder'])
    found = [m for m in materials if (folder / f'fitfiles_{m}').is_dir()]
    if not found:
        return
    obs_all = DW.grid_observations(settings, found, nb_grains)
    if not len(obs_all):
        return
    obs, obs_all = G3.clean_observations(obs_all, verbose=False)
    report.note(step, **{'grains indexed (kept)': obs.groupby('material').size().to_dict()})
    quantities = [q for q in ('eps_sample_xx', 'eps_sample_yy', 'eps_sample_zz', 'von_mises', 'a', 'c') if q in obs]
    fig, axes = plt.subplots(1, len(quantities), figsize=(2.4 * len(quantities), 4), sharey=True, squeeze=False)
    for ax, q in zip(axes[0], quantities):
        for m, t in obs.groupby('material'):
            ax.plot(t[q], t['depth'], 'o', ms=2.5, label=m)
        ax.set_xlabel(G3.label(q), fontsize=8)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_ylabel('depth (µm)')
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    report.add(step, fig, 'grains_depth', 'grains indexed in the layers: strain and lattice parameters vs depth')
    if len(summary) and summary['row'].isna().all() and len(summary) <= 120:   # series of points: core logs
        from LaueTools.Daxm import coresampling as CS
        points = CS.point_table(settings)
        obs = CS.add_positions(obs, points)
        ax = CS.plot_core_logs(obs, points, color='ipf')
        report.add(step, ax, 'core_logs', 'core logs: grains along each core, colour IPF-Z, Cr hatched')


def report_reconstruction(report: Report, cfg: dict):
    """reconstruction of a wire scan: intensity of the spots vs depth, slices, grains of the indexed slices"""
    import matplotlib.pyplot as plt
    from LaueTools import daxm_workflow as DW
    from LaueTools.Daxm import daxmrec as DR
    step = 'reconstruction'
    files = DW.rec_files(cfg)
    rec = DR.load_rec(files['rec'])
    _, info = DW.slice_files(cfg, files['slices'])
    slices = [s for s in info.get('slices', []) if s.get('file')]
    report.start(step, {'spots': int(len(rec['spot'])), 'depth bins': int(len(rec['ybeam'])),
                        'slices with a .cor file': len(slices)})
    fig, ax = plt.subplots(figsize=(10, 6))
    DR.plot_profiles_map(rec, ax=ax)
    report.add(step, fig, 'profiles', 'reconstructed intensity of each spot vs position along the beam')
    if slices:
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot([s['ybeam'] for s in slices], [s['nb_spots'] for s in slices], 'o-')
        ax.set_xlabel('ybeam of the slice (µm)')
        ax.set_ylabel('nb of spots')
        report.add(step, fig, 'slices', 'nb of spots of the depth slices (.cor files)')
    if DW.rec_is_indexed(cfg['output']['folder']):
        table = DW.rec_slices_ub_table(cfg)
        if len(table):
            DW.plot_slices_grains(table)
            report.add(step, plt.gcf(), 'grains', 'grains found in the indexed slices vs depth')


# --------------------------------------------------------------------------------------
#  ENTRY POINT
# --------------------------------------------------------------------------------------
def _find(path: Path) -> Dict[str, Any]:
    """kind of results of a path (config file or results folder): map (peaksearch / indexing configs), grid
    (grid_settings.json), daxm scan (configs/daxm.yaml)"""
    path = Path(path)
    if path.is_file():
        if path.name == 'grid_settings.json':
            return {'kind': 'grid', 'folder': path.parent}
        folder = path.parent.parent if path.parent.name == 'configs' else path.parent
        text = path.read_text(errors='replace')
        if 'quickdaxm:' in text or 'wires:' in text:
            return {'kind': 'daxm', 'folder': folder, 'config': path}
        key = 'indexing' if 'indexing:' in text and 'cor_folder' in text else 'peaksearch'
        out = {'kind': 'map', 'folder': folder, key: path}
        other = folder / 'configs' / ('peaksearch.yaml' if key == 'indexing' else 'indexing.yaml')
        if other.exists():
            out['indexing' if key == 'peaksearch' else 'peaksearch'] = other
        return out
    if (path / 'grid_settings.json').exists():
        return {'kind': 'grid', 'folder': path}
    if (path / 'configs' / 'daxm.yaml').exists():
        return {'kind': 'daxm', 'folder': path, 'config': path / 'configs' / 'daxm.yaml'}
    out = {'kind': 'map', 'folder': path}
    for key in ('peaksearch', 'indexing'):
        if (path / 'configs' / f'{key}.yaml').exists():
            out[key] = path / 'configs' / f'{key}.yaml'
    if len(out) == 2:
        raise FileNotFoundError(f'{path}: no configs/peaksearch.yaml, indexing.yaml, daxm.yaml nor grid_settings.json')
    return out


def report(path: Union[str, Path, dict], steps: Union[str, Sequence[str]] = 'auto', gallery: bool = False,
           compute_grainimaging: bool = False, resource: str = 'kernel', nb_cpus: Optional[int] = None,
           segmentation_threshold: float = 1., materials: Sequence[str] = ('Zr', 'Cr'), pdf: bool = True,
           output: Optional[Union[str, Path]] = None, verbose: bool = True) -> Optional[Path]:
    """report of the steps of a dataset (see the module docstring): PNG figures in <results folder>/report and the
    PDF synthesis of all the steps reported so far

    :param path: configuration file (peaksearch.yaml, indexing.yaml, daxm.yaml, grid_settings.json), results folder,
        or settings of a grid (dict of daxm_workflow.run_quickdaxm_grid(), written in <grid folder>/grid_settings.json)
    :param steps: 'auto' (every step whose results exist; grain imaging only if computed before or
        compute_grainimaging) or a list of steps (MAP_STEPS, DAXM_STEPS)
    :param compute_grainimaging: compute the mosaics and grain imaging (reads all the images; resource)
    :param output: folder of the report (default: the results folder; <output>/report)
    :return: path of the PDF
    """
    from LaueTools import peaksearch_batch as PB, indexing_batch as IB, map_workflow as MW
    from LaueTools import daxm_workflow as DW
    if isinstance(path, dict):   # settings of a grid (notebook 3_quick_daxm_grid, run_quickdaxm_grid())
        path = DW.write_grid_settings(path)
    found = _find(Path(path))
    folder = Path(found['folder'])
    steps = [steps] if isinstance(steps, str) and steps != 'auto' else steps
    if found['kind'] == 'map':
        pcfg = PB.load_config(found['peaksearch']) if 'peaksearch' in found else None
        icfg = IB.load_config(found['indexing']) if 'indexing' in found else None
        name = (pcfg or icfg)['name'] or folder.name
        rep = Report(output or folder, name)
        has_fits = icfg is not None and any(Path(f).is_dir() and any(Path(f).glob('*_g0.fit'))
                                            for f in _fit_folders(icfg))
        auto = {'peaksearch': pcfg is not None and (MW._results_file('peaksearch', pcfg).exists()
                                                    or any(Path(pcfg['output']['dat_folder']).glob('*.cor'))),
                'grainimaging': pcfg is not None and (compute_grainimaging or
                                                      any((folder / 'grainimaging').glob('roicounters_*.h5'))),
                'indexing': has_fits, 'segmentation': has_fits}
        todo = [s for s in MAP_STEPS if auto[s]] if steps == 'auto' else [s for s in steps if s in MAP_STEPS]
        functions = {'peaksearch': lambda r: report_peaksearch(r, pcfg),
                     'grainimaging': lambda r: report_grainimaging(r, pcfg, compute_grainimaging, resource,
                                                                   nb_cpus=nb_cpus),
                     'indexing': lambda r: report_indexing(r, icfg),
                     'segmentation': lambda r: report_segmentation(r, icfg, segmentation_threshold)}
    elif found['kind'] == 'grid':
        settings = json.loads((folder / 'grid_settings.json').read_text())
        rep = Report(output or folder, folder.name)
        todo = ['grid'] if steps == 'auto' else [s for s in steps if s == 'grid']
        functions = {'grid': lambda r: report_grid(r, settings, materials)}
    else:
        cfg = DW.load_config(found['config'])
        rep = Report(output or folder, cfg.get('name') or folder.name)
        rec = Path(DW.rec_files(cfg)['rec']).exists()
        auto = {'quickdaxm': (folder / 'quickdaxm.h5').exists() or Path(DW.output_files(cfg)['quickdaxm']).exists(),
                'reconstruction': rec}
        todo = [s for s in ('quickdaxm', 'reconstruction') if auto[s]] if steps == 'auto' else \
            [s for s in steps if s in ('quickdaxm', 'reconstruction')]
        functions = {'quickdaxm': lambda r: report_quickdaxm(r, cfg),
                     'reconstruction': lambda r: report_reconstruction(r, cfg)}
    for step in todo:
        if verbose:
            print(f'report of {step} ...', flush=True)
        _run_step(rep, step, functions[step])
        rep.save()
    if not todo and verbose:
        print(f'{folder}: no step to report')
    path_pdf = rep.pdf() if pdf else None
    if gallery:
        rep.to_gallery()
    if verbose:
        print(f"report: {rep.folder}" + (f"\n  {path_pdf}" if path_pdf else ''))
    return path_pdf


def _fit_folders(icfg: dict) -> List[Path]:
    from LaueTools.Daxm import coresampling as CS
    return list(CS.map_fit_folders(icfg).values())


def main(argv=None):
    """command line: python -m LaueTools.reports PATH ... [--steps ...] [--gallery]: PNG figures and PDF report of the
    analysis steps of datasets (configuration files or results folders)"""
    import argparse
    parser = argparse.ArgumentParser(description='LaueTools report of the analysis steps of a dataset (PNG + PDF)')
    parser.add_argument('path', nargs='+', help='configuration files or results folders')
    parser.add_argument('--steps', nargs='*', default=['auto'], help=f'steps ({", ".join(MAP_STEPS + DAXM_STEPS)})')
    parser.add_argument('--gallery', action='store_true', help='also copy the report in GALLERY')
    parser.add_argument('--grainimaging', action='store_true', help='compute the mosaics and grain imaging')
    parser.add_argument('--resource', default='kernel', help='resource of the grain imaging computation')
    parser.add_argument('--ncpus', type=int, default=None)
    args = parser.parse_args(argv)
    import matplotlib
    matplotlib.use('Agg')
    steps = 'auto' if args.steps == ['auto'] else args.steps
    for p in args.path:
        report(p, steps, gallery=args.gallery, compute_grainimaging=args.grainimaging, resource=args.resource,
               nb_cpus=args.ncpus)


if __name__ == '__main__':
    main()
