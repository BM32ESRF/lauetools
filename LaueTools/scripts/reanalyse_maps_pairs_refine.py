"""Index a list of maps with pairs_refine (indexing_pairs_refine.index_map), orientation clustering and report of each
map (pairs_refine_report.report_map), then a summary of all the maps (time per map, images, spots per image, grains)

    python -m LaueTools.scripts.reanalyse_maps_pairs_refine job.json

job.json: {"maps": [configs/indexing.yaml of each map, ...], "models": {"Cr": ..pt, "Zr": ..pt},
           "sequence": [["Cr", 3], ["Zr", 5]], "name": "pairs_refine_v2", "nb_cpus": 32, "max_gpu_workers": null,
           "pairs": {"min_score": 0.1}, "cap_per_material": true, "summary_folder": PROCESSED_DATA/..,
           "title": "Cr/Zr maps", "gpu_busy_file": optional file: while it exists, max_gpu_workers_busy workers,
           "max_gpu_workers_busy": 20, "grain_refinement": true (default: orientation clustering and strain
           refinement of each grain-cluster on all the images, cluster_strain_refinement.refine_clusters_map),
           "spot_rejection": null (default) or "lmeds+rls" (recommended) / "lmeds" / "lmeds+loo" / "loo": final step of the grain refinement}
Images (RAW_DATA) are not read: only the .cor files and the results folders in PROCESSED_DATA.
"""
import json
import socket
import sys
import time
from pathlib import Path


def summary_report(rows, folder: Path, title: str):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import pandas as pd
    folder.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(folder / 'summary_maps.csv', index=False)
    cols = ['map', 'images', 'spots/image', 'index min', 'cpu s/image', 'images/s', 'Cr grains/image',
            'Zr grains/image', 'Cr clusters', 'Zr clusters', 'grain refinement min', 'Cr cluster grains/image after',
            'Zr cluster grains/image after', 'errors']
    tab = df[[c for c in cols if c in df.columns]]
    figs = []
    fig, ax = plt.subplots(figsize=(11.69, 0.5 + 0.32 * (len(tab) + 3)))
    ax.axis('off')
    t = ax.table(cellText=tab.round(2).astype(str).values, colLabels=tab.columns, loc='upper center',
                 cellLoc='center')
    t.auto_set_font_size(False)
    t.set_fontsize(7)
    t.auto_set_column_width(list(range(len(tab.columns))))
    tot_img, tot_min = df['images'].sum(), df['index min'].sum()
    ax.set_title(f'{title}: {len(df)} maps, {tot_img} images, indexing {tot_min / 60:.1f} h '
                 f'({df["host"].iloc[0] if "host" in df else ""}), {tot_img / max(1e-9, 60 * tot_min):.2f} images/s',
                 fontsize=10)
    figs.append(('summary_table', fig))
    if len(df):
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
        lab = [f"{m.split('/')[-2][:26]} {m.split('/')[-1]}" for m in df['map']]
        axs[0].barh(range(len(lab)), df['index min'], color='#4C72B0')
        axs[0].set_yticks(range(len(lab)), lab)
        axs[0].set_xlabel('indexing time (min)')
        for k, (v, n) in enumerate(zip(df['index min'], df['images'])):
            axs[0].text(v, k, f' {n} img', va='center', fontsize=7)
        axs[1].scatter(df['spots/image'], df['cpu s/image'], color='#C44E52')
        for x, y, l in zip(df['spots/image'], df['cpu s/image'], lab):
            axs[1].annotate(l, (x, y), fontsize=6, xytext=(3, 2), textcoords='offset points')
        axs[1].set_xlabel('median spots per image')
        axs[1].set_ylabel('mean cpu s per image')
        axs[0].tick_params(labelsize=7)
        fig.tight_layout()
        figs.append(('summary_times', fig))
    with PdfPages(folder / f'summary_{title}.pdf') as pp:
        for name, f in figs:
            f.savefig(folder / f'{name}.png', dpi=110)
            pp.savefig(f)
            plt.close(f)


def main(jobfile):
    from LaueTools import indexing_pairs_refine as PR
    from LaueTools import pairs_refine_report as PRR
    job = json.loads(Path(jobfile).read_text())
    name = job.get('name', 'pairs_refine_v2')
    sfold = Path(job['summary_folder'])
    sfold.mkdir(parents=True, exist_ok=True)
    rowsfile = sfold / 'summary_maps.json'
    rows = json.loads(rowsfile.read_text()) if rowsfile.exists() else []
    done = {r['config'] for r in rows}
    for cfgfile in job['maps']:
        if cfgfile in done:
            continue
        busy = job.get('gpu_busy_file') and Path(job['gpu_busy_file']).exists()
        mgw = job.get('max_gpu_workers_busy', 20) if busy else job.get('max_gpu_workers')
        print(f"\n===== {time.strftime('%H:%M')} {cfgfile} (max GPU workers {mgw})", flush=True)
        t0 = time.time()
        try:
            PR.index_map(cfgfile, job['models'], name=name, sequence=[tuple(x) for x in job['sequence']],
                         cap_per_material=job.get('cap_per_material', True), mr_gpu=True,
                         pairs=job.get('pairs', {'min_score': 0.1}), nb_cpus=job.get('nb_cpus', 32),
                         max_gpu_workers=mgw, checkpoint_every=500, verbose=False)
        except Exception as exc:
            print(f'INDEXING FAILED {cfgfile}: {type(exc).__name__}: {exc}', flush=True)
            continue
        t_index = (time.time() - t0) / 60
        t1 = time.time()
        try:
            s = PRR.report_map(cfgfile, name=name, timing={'indexing wall (min, this run)': round(t_index, 1),
                                                          'host': socket.gethostname(),
                                                          'busy GPU (model training at the same time)': bool(busy)})
        except Exception as exc:
            print(f'REPORT FAILED {cfgfile}: {type(exc).__name__}: {exc}', flush=True)
            continue
        g = {}
        if job.get('grain_refinement', True):
            t2 = time.time()
            try:
                from LaueTools import cluster_strain_refinement as CSR
                g = CSR.refine_clusters_map(cfgfile, name=name, nb_cpus=job.get('nb_cpus', 32), verbose=False,
                                             spot_rejection=job.get('spot_rejection'))
            except Exception as exc:
                print(f'GRAIN REFINEMENT FAILED {cfgfile}: {type(exc).__name__}: {exc}', flush=True)
            g['wall'] = round((time.time() - t2) / 60, 1)
        info = json.loads((Path(cfgfile).resolve().parent.parent / name / 'run_info.json').read_text())
        rows.append({'map': s['map'], 'config': cfgfile, 'images': s['images'],
                     'spots/image': s['spots_per_image_median'],
                     'index min': round(60 * (info.get('wall_h') or t_index / 60), 1),
                     'report min': round((time.time() - t1) / 60, 1),
                     'cpu s/image': round(s['cpu_s_per_image_mean'], 1),
                     'images/s': round(s['images'] / max(1., 3600 * (info.get('wall_h') or t_index / 60)), 2),
                     'processes': info.get('processes'), 'gpus': str(info.get('gpus')),
                     **{f'{m} grains/image': round(v, 2) for m, v in s['valid_grains_per_image'].items()},
                     **{f'{m} clusters': c.get('nb_clusters', 0) for m, c in s['clusters'].items()},
                     'grain refinement min': g.get('wall'),
                     **{f'{m} cluster grains/image after': round(d.get('valid_per_image', 0), 2)
                        for m, d in g.get('materials', {}).items()},
                     'grain refinement pdf': g.get('pdf'),
                     'errors': s['errors'], 'host': socket.gethostname(), 'busy_gpu': bool(busy),
                     'pdf': s['pdf'], 'date': time.strftime('%Y-%m-%d %H:%M')})
        rowsfile.write_text(json.dumps(rows, indent=1))
        summary_report(rows, sfold, job.get('title', 'maps'))
        print(f"{s['map']}: {s['images']} images in {rows[-1]['index min']} min, report {s['pdf']}", flush=True)
    summary_report(rows, sfold, job.get('title', 'maps'))
    print('ALL MAPS DONE', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
