"""PNG figures and PDF report of a map indexed by indexing_pairs_refine.index_map() (one folder <map>/<name>):
maps of the valid grains per point and material, nb of indexed spots, pixel deviation, IPF colors (best grain of each
material per point), orientation clustering (grains) per material with the symmetry of each lattice, cpu time.

    from LaueTools import pairs_refine_report as PRR
    summary = PRR.report_map('<map>/configs/indexing.yaml', name='pairs_refine_v2')

Files: <map>/<name>/report/*.png, report_<map label>.pdf, summary.json, clusters_<material>.csv
"""
import json
import time
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

MIN_SPOTS, MAX_PIXDEV = 15, 1.0          # valid grain (as the hklclassifier benchmark)


def _records(folder: Path):
    for f in ('records.json', 'records_partial.json'):
        if (folder / f).exists():
            return json.loads((folder / f).read_text())
    raise FileNotFoundError(f'no records.json in {folder}')


def _image_index(rec, prefix, nbdigits):
    if rec.get('image') is not None:
        return int(rec['image'])
    stem = Path(rec['file']).stem
    return int(stem[len(prefix):len(prefix) + nbdigits]) if nbdigits else int(stem[len(prefix):])


def valid(g, min_spots=MIN_SPOTS, max_pixdev=MAX_PIXDEV):
    """True if grain g has at least min_spots indexed spots and a mean pixel deviation at most max_pixdev"""
    return g['nb_indexed'] >= min_spots and g['pixdev'] <= max_pixdev



def map_frame(scan: dict) -> dict:
    """how to draw a map (arrays (slow, fast)) with the y motor (yech, yps, sy) vertical and the x motor (xech, xps,
    sx) horizontal, whatever the fast and slow motors of the scan (generaltools.map_transposed(), same convention as
    the GUI and the notebooks): {'transposed', 'extent' (µm, for imshow origin='lower'), 'hlab', 'vlab',
    'view' (array (slow, fast[, 3]) -> array to imshow), 'labels' (ax -> sets the axes labels)}"""
    from LaueTools import generaltools as GT
    nfast, nslow = scan['mapdims']
    step = scan.get('stepsizes') or [1., 1.]
    fastm, slowm = scan.get('fast_motor', 'fast'), scan.get('slow_motor', 'slow')
    transposed = GT.map_transposed(fastm, slowm)
    extent = [-0.5 * step[0], (nfast - 0.5) * step[0], -0.5 * step[1], (nslow - 0.5) * step[1]]
    hlab, vlab = f'{fastm} (µm, fast)', f'{slowm} (µm, slow)'
    if transposed:   # horizontal: slow motor, vertical: fast motor
        extent = [extent[2], extent[3], extent[0], extent[1]]
        hlab, vlab = vlab, hlab

    def view(a2d):
        return np.swapaxes(np.asarray(a2d), 0, 1) if transposed else np.asarray(a2d)

    def labels(ax, fontsize=8):
        ax.set_xlabel(hlab, fontsize=fontsize)
        ax.set_ylabel(vlab, fontsize=fontsize)

    return {'transposed': transposed, 'extent': extent, 'hlab': hlab, 'vlab': vlab, 'view': view, 'labels': labels,
            'shape': (nslow, nfast)}

def cluster_material(fit_folder: Union[str, Path], material: str, invmapdims, prefix: str, threshold: float = 0.8,
                     min_cluster_size: int = 15, min_spots: int = MIN_SPOTS, max_pixdev: float = MAX_PIXDEV,
                     nbfiles_per_folder=None, subfolder_prefix='images_'):
    """orientation clustering (spatially connected, misorientation < threshold deg, symmetry of the lattice) of the
    valid grains of one material read from the .fit files of fit_folder. Returns (result, analyzer) or (None, None)"""
    from LaueTools import orientationclustering as OC
    from LaueTools import dict_LaueTools as DictLT
    an = OC.UBMatrixAnalyzer(input_dir=fit_folder, prefix=prefix, mapdimension=tuple(invmapdims),
                             nbfiles_per_folder=nbfiles_per_folder, subfolder_prefix=subfolder_prefix)
    if an.load_matrices() == 0:
        return None, None
    npts = int(invmapdims[0]) * int(invmapdims[1])  # images beyond the map (extra images of the scan) are ignored
    an.matrices = [m for m in an.matrices if m.material == material and m.nb_indexed >= min_spots
                   and (m.pixdev is None or m.pixdev <= max_pixdev) and 0 <= m.image_index < npts]
    if not an.matrices:
        return None, None
    an._build_arrays()
    ops = OC.lattice_symmetry_operators(DictLT.dict_Materials[material][1])
    res = OC.cluster_matrices_with_connectivity(an, threshold, connectivity_type='8', symmetry=ops,
                                                min_cluster_size=min_cluster_size)
    return res, an


def report_map(config: Union[str, Path], name: str = 'pairs_refine_v2', materials: Optional[Sequence[str]] = None,
               threshold: float = 0.8, min_cluster_size=None, timing: Optional[dict] = None,
               label: Optional[str] = None, out: Optional[Union[str, Path]] = None, verbose: bool = True) -> dict:
    """figures + PDF of <map>/<name> (config: configs/indexing.yaml of the map). timing: extra information printed
    in the report (e.g. {'indexing_wall_min': ..}); out: folder of the report (default <map>/<name>/report). Returns the summary (also in report/summary.json)"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from LaueTools import indexing_batch as IB, ipfmap
    from LaueTools import orientationclustering as OC
    from LaueTools import dict_LaueTools as DictLT

    t0 = time.time()
    min_cluster_size = {'Cr': 3, 'Zr': 15} if min_cluster_size is None else min_cluster_size
    cfg = IB.load_config(config)
    scan = cfg['scan']
    w = Path(config).resolve().parent.parent
    folder = w / name
    out = Path(out) if out else folder / 'report'
    out.mkdir(parents=True, exist_ok=True)
    label = label or '/'.join(w.parts[-3:])
    recs = _records(folder)
    info = json.loads((folder / 'run_info.json').read_text()) if (folder / 'run_info.json').exists() else {}
    prefix, nbdigits = scan['prefix'], scan.get('nbdigits', 4)
    nfast, nslow = scan['mapdims']
    inv = (nslow, nfast)
    npts = nfast * nslow
    step = scan.get('stepsizes') or [1., 1.]
    fastm, slowm = scan.get('fast_motor', 'fast'), scan.get('slow_motor', 'slow')
    fr = map_frame(scan)
    transposed, extent, hlab, vlab, view, axlabels = (fr['transposed'], fr['extent'], fr['hlab'], fr['vlab'],
                                                      fr['view'], fr['labels'])
    seq = info.get('sequence') or [[m, 0] for m in (materials or ('Cr', 'Zr'))]
    materials = list(materials or [m for m, _ in seq])

    ngr = {m: np.full(npts, np.nan) for m in materials}
    nind = {m: np.full(npts, np.nan) for m in materials}
    pix = {m: np.full(npts, np.nan) for m in materials}
    ub = {m: np.tile(np.eye(3), (npts, 1, 1)) for m in materials}
    has = {m: np.zeros(npts, bool) for m in materials}
    cpu = np.full(npts, np.nan)
    nspots = []
    errors = 0
    for r in recs:
        try:
            k = _image_index(r, prefix, nbdigits)
        except (ValueError, TypeError):
            continue
        if not 0 <= k < npts:
            continue
        cpu[k] = r['cpu_s']
        errors += bool(r.get('error'))
        if r.get('nb_spots') is not None:
            nspots.append(r['nb_spots'])
        for m in materials:
            gs = [g for g in r['grains'] if g['material'] == m and valid(g)]
            ngr[m][k] = len(gs)
            if gs:
                best = max(gs, key=lambda g: g['nb_indexed'])
                nind[m][k], pix[m][k] = best['nb_indexed'], best['pixdev']
                ub[m][k] = np.asarray(best['UB'])
                has[m][k] = True
    img = lambda a: np.asarray(a).reshape(inv)

    def mapax(ax, data, title, cmap='viridis', vmin=None, vmax=None, cbar=True):
        im = ax.imshow(view(img(data)), origin='lower', extent=extent, cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation='nearest', aspect='equal')
        ax.set_title(title, fontsize=9)
        axlabels(ax)
        ax.tick_params(labelsize=7)
        if cbar:
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7)
        return im

    figs = []
    # 1. valid grains per point
    nm = len(materials)
    fig, axs = plt.subplots(1, nm + 1, figsize=(4.6 * (nm + 1), 4.2))
    tot = np.nansum([ngr[m] for m in materials], axis=0)
    tot[np.isnan(cpu)] = np.nan
    for ax, m in zip(axs, materials):
        mapax(ax, ngr[m], f'{m}: valid grains per point (≥{MIN_SPOTS} spots, ≤{MAX_PIXDEV:g} px)', 'magma', 0,
              max(1, np.nanmax(ngr[m]) if np.isfinite(ngr[m]).any() else 1))
    mapax(axs[-1], tot, 'all materials: valid grains per point', 'magma', 0)
    fig.suptitle(f'{label}: grains found per map point', fontsize=11)
    fig.tight_layout()
    figs.append(('01_grains_per_point', fig))
    # 2. indexed spots and pixdev of the best grain of each material
    fig, axs = plt.subplots(2, nm, figsize=(4.8 * nm, 8), squeeze=False)
    for j, m in enumerate(materials):
        mapax(axs[0, j], nind[m], f'{m}: nb of indexed spots (best grain)', 'viridis', MIN_SPOTS)
        mapax(axs[1, j], pix[m], f'{m}: pixel deviation (best grain)', 'cividis', 0, MAX_PIXDEV)
    fig.suptitle(f'{label}: indexing quality', fontsize=11)
    fig.tight_layout()
    figs.append(('02_indexed_spots_pixdev', fig))
    # 3. IPF colors (sample z, best grain of each material) + key
    fig, axs = plt.subplots(2, nm, figsize=(4.8 * nm, 8.4), squeeze=False,
                            gridspec_kw={'height_ratios': [3, 1.4]})
    for j, m in enumerate(materials):
        lg = ipfmap.laue_group_of_material(m)
        rgb = ipfmap.ipf_rgb_map(ub[m], inv, lg, sample_axis='z', mask=~has[m].reshape(inv))
        rgb = np.where(np.isnan(rgb), 0., rgb)
        axs[0, j].imshow(view(rgb), origin='lower', extent=extent, interpolation='nearest', aspect='equal')
        axs[0, j].set_title(f'{m}: IPF z (sample normal), best grain ({lg})', fontsize=9)
        axlabels(axs[0, j])
        axs[0, j].tick_params(labelsize=7)
        try:
            ipfmap.plot_ipf_key(lg, ax=axs[1, j], resolution=200)
        except Exception:
            axs[1, j].axis('off')
    fig.suptitle(f'{label}: orientations (black: no valid grain)', fontsize=11)
    fig.tight_layout()
    figs.append(('03_ipf_z', fig))
    # 4. orientation clustering (grains) per material
    clusters = {}
    fitl = IB.fitfiles_layout(cfg) if hasattr(IB, 'fitfiles_layout') else {}
    for m in materials:
        ff = folder / f'fitfiles_{m}'
        mcs = min_cluster_size.get(m, 15) if isinstance(min_cluster_size, dict) else min_cluster_size
        res, an = (cluster_material(ff, m, inv, prefix, threshold, mcs,
                                    nbfiles_per_folder=fitl.get('fit_nbfiles_per_folder'),
                                    subfolder_prefix=scan.get('subfolder_prefix', 'images_'))
                   if ff.is_dir() else (None, None))
        if res is None:
            clusters[m] = {'nb_clusters': 0}
            continue
        stats = [s for s in res.get_cluster_stats_sorted(an, sort_by='size') if s.size >= mcs]
        rows = [{'cluster': s.cluster_id, 'points': s.nb_pixels, 'matrices': s.size,
                 'mean_col': s.mean_position[1] * step[0], 'mean_row': s.mean_position[0] * step[1],
                 'std_orientation_deg': s.std_orientation, 'max_misorientation_deg': s.max_angular_deviation,
                 'reference_image': s.reference_image_index,
                 'reference_UB': np.asarray(s.reference_matrix).round(6).tolist()} for s in stats]
        import pandas as pd
        pd.DataFrame(rows).to_csv(out / f'clusters_{m}.csv', index=False)
        in_cl = sum(s.size for s in stats)
        clusters[m] = {'nb_clusters': len(stats), 'matrices': int(len(an.matrices)), 'in_clusters': int(in_cl),
                       'largest_points': [s.nb_pixels for s in stats[:10]],
                       'median_std_orientation_deg': float(np.median([s.std_orientation for s in stats])) if stats else None,
                       'min_cluster_size': mcs}
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        try:
            OC.plot_cluster_map(res, an, min_size=mcs, show_ids=len(stats) <= 60, show_boundaries=True,
                                ax=ax, transpose=transposed,
                                xlabel=f'{slowm if transposed else fastm} (map point index)',
                                ylabel=f'{fastm if transposed else slowm} (map point index)')
        except Exception as exc:
            ax.text(0.5, 0.5, f'plot_cluster_map failed: {exc}', ha='center', transform=ax.transAxes)
        ax.set_title(f'{m}: {len(stats)} grains (clusters ≥ {mcs} matrices, neighbours < {threshold:g}°),\n'
                     f'{in_cl} of {len(an.matrices)} valid {m} matrices; axes: map point indices', fontsize=9)
        fig.tight_layout()
        figs.append((f'04_clusters_{m}', fig))
    # 5. statistics
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    c = cpu[np.isfinite(cpu)]
    axs[0].hist(c, bins=60, color='#4C72B0')
    axs[0].set_xlabel('cpu s per image'); axs[0].set_ylabel('images')
    axs[0].set_title(f'cpu time: median {np.median(c):.1f} s, mean {c.mean():.1f} s', fontsize=9)
    axs[1].hist(nspots, bins=60, color='#55A868')
    axs[1].set_xlabel('spots per image (.cor)')
    axs[1].set_title(f'spots per image: median {np.median(nspots):.0f}' if nspots else 'spots', fontsize=9)
    for m in materials:
        sz = [s for s in clusters[m].get('largest_points', [])]
    for m, col in zip(materials, ('#C44E52', '#8172B2', '#CCB974')):
        f = out / f'clusters_{m}.csv'
        if f.exists() and f.stat().st_size > 2:
            import pandas as pd
            d = pd.read_csv(f)
            if len(d):
                axs[2].hist(d['points'], bins=np.logspace(np.log10(max(1, d['points'].min())), np.log10(max(d['points'].max(), 20)), 25),
                            alpha=0.6, label=f'{m} ({len(d)})', color=col)
    axs[2].set_xscale('log'); axs[2].set_xlabel('grain size (map points)'); axs[2].set_ylabel('grains')
    axs[2].legend(fontsize=8); axs[2].set_title('grain sizes', fontsize=9)
    fig.tight_layout()
    figs.append(('05_statistics', fig))

    for fname, fig in figs:
        fig.savefig(out / f'{fname}.png', dpi=110)
    vg = {m: float(np.nansum(ngr[m]) / max(1, np.isfinite(cpu).sum())) for m in materials}
    summary = {'map': label, 'config': str(config), 'results': str(folder), 'images': int(np.isfinite(cpu).sum()),
               'map_points': npts, 'mapdims': [nfast, nslow], 'spots_per_image_median': float(np.median(nspots)) if nspots else None,
               'cpu_s_per_image_mean': float(c.mean()), 'cpu_s_per_image_median': float(np.median(c)),
               'errors': int(errors), 'valid_grains_per_image': vg, 'clusters': clusters,
               'indexing_wall_h': info.get('wall_h'), 'processes': info.get('processes'), 'gpus': info.get('gpus'),
               'sequence': seq, **(timing or {})}
    # PDF: text page + figures
    pdf = out / f"report_{label.replace('/', '_')}.pdf"
    with PdfPages(pdf) as pp:
        fig = plt.figure(figsize=(8.27, 11.69))
        lines = [f'{label}', '', f"results: {folder}", f"indexing: pairs_refine (2D CNN pairs, then CNN set A), sequence {seq}",
                 f"map {nfast} x {nslow} points ({fastm} fast, {slowm} slow), step {step[0]:g} x {step[1]:g} µm; "
                 f"plots: {hlab.split()[0]} horizontal, {vlab.split()[0]} vertical",
                 f"images indexed: {summary['images']}, errors: {errors}",
                 f"spots per image (.cor): median {summary['spots_per_image_median']:.0f}" if nspots else '',
                 f"indexing time: {60 * (info.get('wall_h') or 0):.1f} min wall on {info.get('processes')} processes, "
                 f"GPU {info.get('gpus')}",
                 f"cpu per image: mean {c.mean():.1f} s, median {np.median(c):.1f} s", '']
        for k, v in (timing or {}).items():
            lines.append(f'{k}: {v}')
        lines += ['', f'valid grain: >= {MIN_SPOTS} indexed spots and pixel deviation <= {MAX_PIXDEV:g}']
        for m in materials:
            cl = clusters[m]
            lines.append(f"{m}: {vg[m]:.2f} valid grains per image; {cl.get('nb_clusters', 0)} grains (clusters >= "
                         f"{cl.get('min_cluster_size', '')} matrices, neighbouring misorientation < {threshold:g} deg)")
            if cl.get('nb_clusters'):
                lines.append(f"    {cl['in_clusters']} of {cl['matrices']} valid matrices in these grains; largest grains "
                             f"(points): {cl['largest_points'][:8]}; median orientation spread "
                             f"{cl['median_std_orientation_deg']:.2f} deg")
        lines += ['', 'Figures: 01 grains per point, 02 indexed spots and pixel deviation, 03 IPF z, '
                  '04 grains (orientation clusters) per material, 05 statistics.',
                  'Grains: clusters of valid matrices of the same material at neighbouring points (8 neighbours) '
                  'with symmetry-reduced misorientation below the threshold (cubic for Cr, hexagonal 6/mmm for Zr).',
                  'Table of each grain (size, position, spread, reference UB): clusters_<material>.csv']
        y = 0.95
        for i, l in enumerate(lines):
            fig.text(0.07, y, l, fontsize=13 if i == 0 else 8.5, weight='bold' if i == 0 else 'normal', va='top',
                     wrap=True)
            y -= 0.03 if i == 0 else 0.022
        pp.savefig(fig); plt.close(fig)
        for _, f in figs:
            pp.savefig(f)
            plt.close(f)
    summary['pdf'] = str(pdf)
    summary['report_s'] = time.time() - t0
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
    if verbose:
        print(f"{label}: report in {out} ({summary['report_s']:.0f} s)", flush=True)
    return summary
