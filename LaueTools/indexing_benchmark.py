"""Benchmark of the providers of spots set A of the LaueTools indexation on real maps, for one sequence of indexation
steps (e.g. Cr 3 grains, then Zr 5 grains): the same images indexed with each strategy, then compared.

Providers of set A ('central spots indices' of each step, indexingSpotsSet: always among the spots not yet indexed):
- 'hklclassifier': spots whose hkl class is recognised by a neural network (LaueTools.hklclassifier, 2D rotation
  equivariant CNN on the gnomonic neighbourhood of each spot)
- 'zones' (spots at the intersections of most zone axes), 'triplets' (spots of most recognised low-index triplets),
  'zones+triplets', with the angular LUT up to nlutmax (3 or 4)
- n: the n most intense spots not yet indexed (brute force: set B = 0..max(n, MAXINDEXPROBED))

Comparison (compare()): for each image, the reference grains are the union of the grains found by all the strategies
(same material, misorientation < threshold, with at least min_spots indexed spots); each strategy: recall (fraction of
the reference grains it found), grains per image and material, indexed spots, fraction of the spots of the pattern
indexed, pixel deviation, cpu time per image (index_refine of one image on one cpu).

    import LaueTools.indexing_benchmark as BM
    strategies = BM.default_strategies(model='.../Zr_..._hklnet.pt')
    files = BM.select_images(icfg, 120)
    for name, steps in strategies.items():
        BM.run_strategy(icfg, name, steps, files, output_folder, nb_cpus=120)
    table, per_image = BM.compare(output_folder)

Results (PROCESSED_DATA): <output_folder>/<strategy>/fitfiles_<material>/*.fit, records.json; comparison.csv.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

SEQUENCE = (('Cr', 3), ('Zr', 5))   # (material, nb of grains) of the steps, in this order


def _mp_context():
    """context of the pools: 'spawn' when CUDA is already initialised in this process (e.g. by cnn_predict() or
    proposal_timing() in a notebook: a forked worker cannot use CUDA), otherwise that of indexing_batch"""
    import sys
    import multiprocessing as mp
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():
        return mp.get_context('spawn')
    from LaueTools import indexing_batch as IB
    return IB.mp_context()


class Progress:
    """text progress (works in any Jupyter front end, also without the tqdm widgets): one line printed every
    `every` items (default: 5 % of total, at most every 10 min), and one line per item appended to <folder>/progress.txt
    (follow it from a terminal: tail -f <folder>/progress.txt)"""

    def __init__(self, name: str, total: int, folder: Optional[Union[str, Path]] = None, verbose: bool = True,
                 every: Optional[int] = None):
        self.name, self.total, self.verbose = name, int(total), verbose
        self.every = every or max(1, self.total // 20)
        self.t0 = self.last = time.time()
        self.n = self.grains = self.errors = 0
        self.file = Path(folder) / 'progress.txt' if folder is not None else None
        if self.file is not None:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {name}: {total} items started\n')
        if verbose:
            print(f'{time.strftime("%H:%M:%S")} {name}: {total} items started (progress: {self.file})', flush=True)

    def update(self, item: str = '', grains: int = 0, cpu: Optional[float] = None, error: Optional[str] = None):
        self.n += 1
        self.grains += int(grains)
        self.errors += bool(error)
        now = time.time()
        if self.file is not None:
            with open(self.file, 'a') as fh:
                fh.write(f'{time.strftime("%H:%M:%S")} {self.n}/{self.total} {item} {grains} grains'
                         + (f' cpu {cpu:.0f} s' if cpu is not None else '') + (f' ERROR {error}' if error else '')
                         + '\n')
        if self.verbose and (self.n % self.every == 0 or self.n == self.total or now - self.last > 600):
            self.last = now
            el = now - self.t0
            eta = el / self.n * (self.total - self.n)
            print(f'{time.strftime("%H:%M:%S")} {self.name}: {self.n}/{self.total} ({100 * self.n / self.total:.0f} %), '
                  f'{self.grains / self.n:.1f} grains/item, {self.errors} errors, elapsed {el / 60:.1f} min, '
                  f'left ~{eta / 60:.1f} min', flush=True)


def default_strategies(model: Optional[str] = None, model_cr: Optional[str] = None,
                       sequence: Sequence = SEQUENCE, device: str = 'cpu',
                       lauenn: Optional[str] = None) -> Dict[str, Dict[str, dict]]:
    """{strategy: {material: dict_indexrefine changes of its step}}: zones / triplets / zones+triplets with nlutmax
    3 and 4, the n = 10, 20, 30, 50 most intense spots, and (model given) the hklclassifier for Zr (model) and for Cr
    (model_cr; else zones+triplets nlutmax 4 for Cr)"""
    out = {}
    for method in ('zones', 'triplets', 'zones+triplets'):
        for nlut in (3, 4):
            out[f'{method}_n{nlut}'] = {m: {'central spots indices': method, 'nlutmax': nlut} for m, _ in sequence}
    for n in (10, 20, 30, 50):
        out[f'intense{n}'] = {m: {'central spots indices': n, 'MAXINDEXPROBED': max(25, n)} for m, _ in sequence}
    if model:
        hkl = {'central spots indices': 'hklclassifier', 'proposal model': str(model), 'proposal nb spots': 15,
               'spots set B': 'to30', 'nlutmax': 3, 'proposal min score': 0.4, 'proposal max index sum': 10,
               'proposal device': device}
        steps = {}
        for m, _ in sequence:
            if m == 'Zr' or (m == 'Cr' and model_cr):
                steps[m] = dict(hkl, **({'proposal model': str(model_cr)} if m == 'Cr' else {}))
            else:
                steps[m] = {'central spots indices': 'zones+triplets', 'nlutmax': 4}
        out['hklclassifier'] = steps
    if lauenn:   # LaueNN (1D, numpy) model of all the materials of the sequence (.lauenn.npz)
        out['lauenn'] = {m: {'central spots indices': 'hklclassifier', 'proposal model': str(lauenn),
                             'proposal nb spots': 15, 'spots set B': 'to30', 'nlutmax': 3, 'proposal min score': 0.4,
                             'proposal max index sum': 10} for m, _ in sequence}
    return out


def strategy_config(icfg: dict, steps: Dict[str, dict], sequence: Sequence = SEQUENCE, max_grains: Optional[int] = None,
                    min_gain: int = 8) -> dict:
    """copy of an indexation configuration (in memory) with the sequence of the steps of a strategy"""
    from LaueTools import indexing_batch as IB
    cfg = copy.deepcopy(icfg)
    cfg['sequence'] = {'strategy': 'ordered', 'max_grains': max_grains or sum(n for _, n in sequence),
                       'min_gain_indexed_spots': min_gain,
                       'steps': [{'name': m, 'key_material': m, 'folder': m, 'nbGrainstoFind': n,
                                  'dict_indexrefine': dict(steps.get(m, {})), 'next': 'always'} for m, n in sequence]}
    # spots sets of the steps with the convention of the YAML files (as IB.load_config()): int n -> [0, ..., n-1]
    # (without it, 'central spots indices': 10 of the strategies 'intense10' ... was the single spot [10])
    for st in cfg['sequence']['steps']:
        for key in IB._SPOTS_SET_KEYS:
            if key in st['dict_indexrefine']:
                st['dict_indexrefine'][key] = IB._parse_indices(st['dict_indexrefine'][key])
    return cfg


def select_images(icfg: dict, nb: int = 120, seed: Optional[int] = None) -> List[str]:
    """nb .cor files spread evenly over the map (or at random with seed)"""
    from LaueTools import indexing_batch as IB
    files = IB.select_corfiles(icfg)
    if seed is not None:
        rng = np.random.default_rng(seed)
        return sorted(rng.choice(files, size=min(nb, len(files)), replace=False).tolist())
    idx = np.linspace(0, len(files) - 1, min(nb, len(files))).round().astype(int)
    return [files[i] for i in np.unique(idx)]


_PARAMS = None


def _init(params):
    global _PARAMS
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    _PARAMS = params


def _worker(corfile):
    from LaueTools import indexing_batch as IB
    t0, c0 = time.time(), time.process_time()
    try:
        res = IB.index_refine(corfile, _PARAMS)
        error = None
    except Exception as exc:
        res, error = None, f'{type(exc).__name__}: {exc}'
    wall, cpu = time.time() - t0, time.process_time() - c0
    records = []
    if res is not None and len(res) > 4 and isinstance(res[4], list):
        for r in res[4]:
            records.append({'material': r['key_material'], 'nb_indexed': int(r['nb_indexed']),
                            'matching_rate': float(r['matching_rate']), 'pixdev': float(r['pixdev']),
                            'UB': np.asarray(r['UB'], float).tolist()})
    nbspots = None
    try:
        nbspots = int(sum(1 for line in open(corfile) if line.strip() and not line.startswith('#')) - 1)
    except OSError:
        pass
    return {'file': str(corfile), 'image': int(res[0]) if res is not None and res[0] is not None else None,
            'wall_s': wall, 'cpu_s': cpu, 'nb_spots': nbspots, 'grains': records, 'error': error,
            'info': str(res[3])[:300] if res is not None else ''}


def run_strategy(icfg: dict, name: str, steps: Dict[str, dict], files: Sequence[str], output_folder: Union[str, Path],
                 nb_cpus: Optional[int] = None, sequence: Sequence = SEQUENCE, redo: bool = False,
                 verbose: bool = True) -> List[dict]:
    """index files with the sequence of one strategy (one process per image); .fit files in
    <output_folder>/<name>/fitfiles_<material>, records (per image: cpu time, grains) in <name>/records.json
    (reloaded unless redo)"""
    from tqdm.auto import tqdm
    from LaueTools import indexing_batch as IB
    folder = Path(output_folder) / name
    if 'RAW_DATA' in folder.parts:
        raise PermissionError('benchmark results are written in PROCESSED_DATA, never in RAW_DATA')
    out = folder / 'records.json'
    if out.exists() and not redo:
        records = json.loads(out.read_text())
        if {r['file'] for r in records} >= set(map(str, files)):
            return records
    cfg = strategy_config(icfg, steps, sequence)
    cfg['sequence']['folders_root'] = str(folder)
    cfg['output']['fit_folder'] = str(folder / f'fitfiles_{sequence[-1][0]}')
    params = IB.params_from_config(cfg, ignorefitfileresults=True, writefitfile=True, useinternalmultiprocessing=False)
    folder.mkdir(parents=True, exist_ok=True)
    nproc = max(1, min(nb_cpus or IB.available_cpus(), len(files)))
    t0 = time.time()
    records = []
    prog = Progress(name, len(files), folder, verbose)
    with _mp_context().Pool(processes=nproc, initializer=_init, initargs=(params,)) as pool:
        for r in pool.imap_unordered(_worker, list(map(str, files)), chunksize=1):
            records.append(r)
            prog.update(Path(r['file']).name, len(r['grains']), r['cpu_s'], r['error'])
            if len(records) % 50 == 0:   # partial results (a crash or a timeout keeps them)
                (folder / 'records_partial.json').write_text(json.dumps(records, default=str))
    out.write_text(json.dumps(records, default=str))
    (folder / 'strategy.json').write_text(json.dumps({'strategy': name, 'steps': steps, 'sequence': list(sequence),
                                                      'wall_total_s': time.time() - t0, 'nb_cpus': nproc}, indent=1))
    if verbose:
        cpu = np.median([r['cpu_s'] for r in records])
        print(f'{name}: {len(records)} images in {time.time() - t0:.0f} s on {nproc} processes, median cpu '
              f'{cpu:.0f} s / image')
    return records


def _misorientation(ub1, ub2, material: str) -> float:
    from LaueTools.Daxm import coresampling as CS
    return float(CS.misorientation_matrix([ub1], [ub2], material)[0, 0])


def compare(output_folder: Union[str, Path], strategies: Optional[Sequence[str]] = None, threshold: float = 0.5,
            min_spots: int = 15, max_pixdev: float = 1.0):
    """comparison of the strategies run in output_folder: (table per strategy, table per image and strategy),
    written in comparison.csv and comparison_per_image.csv"""
    import pandas as pd
    folder = Path(output_folder)
    names = strategies or sorted(p.name for p in folder.iterdir() if (p / 'records.json').exists())
    recs = {n: {r['file']: r for r in json.loads((folder / n / 'records.json').read_text())} for n in names}
    files = sorted(set.intersection(*(set(r) for r in recs.values()))) if recs else []
    rows = []
    for f in files:
        good = {n: [g for g in recs[n][f]['grains'] if g['nb_indexed'] >= min_spots and g['pixdev'] <= max_pixdev]
                for n in names}
        # reference grains: union over the strategies (greedy clustering per material)
        ref = []   # (material, UB)
        found_by = {n: [] for n in names}
        for n in names:
            for g in good[n]:
                k = next((i for i, (m, ub) in enumerate(ref) if m == g['material']
                          and _misorientation(ub, g['UB'], m) < threshold), None)
                if k is None:
                    ref.append((g['material'], g['UB']))
                    k = len(ref) - 1
                found_by[n].append(k)
        for n in names:
            r = recs[n][f]
            mats = {}
            for m in {m for m, _ in ref}:
                nref = sum(1 for mm, _ in ref if mm == m)
                hit = len({k for k in found_by[n] if ref[k][0] == m})
                mats[m] = (hit, nref)
            row = {'file': Path(f).name, 'strategy': n, 'cpu_s': r['cpu_s'], 'wall_s': r['wall_s'],
                   'nb_spots': r['nb_spots'], 'nb_grains': len(good[n]),
                   'indexed_spots': sum(g['nb_indexed'] for g in good[n]),
                   'pixdev': np.mean([g['pixdev'] for g in good[n]]) if good[n] else np.nan,
                   'ref_grains': len(ref), 'found': len(set(found_by[n])), 'error': r['error']}
            for m, (hit, nref) in mats.items():
                row[f'{m}_found'], row[f'{m}_ref'] = hit, nref
                row[f'{m}_grains'] = sum(1 for g in good[n] if g['material'] == m)
            rows.append(row)
    per_image = pd.DataFrame(rows)
    if not len(per_image):
        return per_image, per_image
    per_image['indexed_fraction'] = per_image['indexed_spots'] / per_image['nb_spots']
    agg = {'cpu_s': 'median', 'nb_grains': 'mean', 'indexed_spots': 'mean', 'indexed_fraction': 'mean',
           'pixdev': 'median', 'found': 'sum', 'ref_grains': 'sum'}
    for c in per_image.columns:
        if c.endswith(('_found', '_ref', '_grains')) and c not in agg and c != 'ref_grains':
            agg[c] = 'sum' if not c.endswith('_grains') else 'mean'
    table = per_image.groupby('strategy').agg(agg)
    table['recall'] = table['found'] / table['ref_grains']
    for m in sorted({c[:-6] for c in per_image.columns if c.endswith('_found')}):
        table[f'{m}_recall'] = table[f'{m}_found'] / table[f'{m}_ref']
    table['images'] = per_image.groupby('strategy').size()
    table = table.sort_values('recall', ascending=False)
    table.to_csv(folder / 'comparison.csv')
    per_image.to_csv(folder / 'comparison_per_image.csv', index=False)
    return table, per_image


def plot_comparison(table, ax=None, title: str = ''):
    """recall vs cpu time per image of each strategy"""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(table['cpu_s'], table['recall'], s=40)
    for name, r in table.iterrows():
        ax.annotate(name, (r['cpu_s'], r['recall']), xytext=(4, 2), textcoords='offset points', fontsize=7)
    ax.set_xscale('log')
    ax.set_xlabel('median cpu time per image (s, one cpu)')
    ax.set_ylabel('recall of the reference grains (union of the strategies)')
    ax.set_title(title or 'spots set A providers', fontsize=9)
    ax.grid(alpha=0.3)
    return ax


def proposal_timing(model: str, files: Sequence[str], icfg: dict, devices=('cuda', 'cpu'), nbproposed: int = 15,
                    nspots: Optional[int] = None) -> Dict[str, float]:
    """seconds per image of the hklclassifier proposal alone (set A of the first Zr grain: all spots), per device"""
    from LaueTools import IOLaueTools as IOLT
    from LaueTools.hklclassifier.proposal import propose_spots_set_A
    calib = IOLT.readCalib_det_file(str(icfg['scan']['detfile']))
    calib5 = [calib['dd'], calib['xcen'], calib['ycen'], calib['xbet'], calib['xgam']]
    out = {}
    for device in devices:
        times = []
        for k, f in enumerate(files):
            data = IOLT.readfile_cor(f)
            tth, chi, inten = 2 * data[1][:nspots], data[2][:nspots], data[5][:nspots]   # readfile_cor: theta, chi, X, Y, I
            t0 = time.time()
            propose_spots_set_A(model, tth, chi, inten, calib=calib5, ccdlabel=icfg['scan']['CCDLabel'],
                                nbproposed=nbproposed, nlutmax=3, key_material='Zr', device=device, verbose=0)
            if k:   # first call: loading the model
                times.append(time.time() - t0)
        out[device] = float(np.median(times)) if times else np.nan
    return out


# --------------------------------------------------------------------------------------
#  CLASSIFIERS: hkl predictions of the spots vs the grains indexed by the benchmark
# --------------------------------------------------------------------------------------
def ground_truth(output_folder: Union[str, Path], files: Sequence[str], min_spots: int = 15, max_pixdev: float = 1.0):
    """material and hkl of the spots of the grains indexed by the strategies of the benchmark (.fit files of
    <output_folder>/<strategy>/fitfiles_<material>): {.cor file name: pandas DataFrame spot_index, material, h, k, l,
    nb_indexed} (a spot of several grains: the grain with the most indexed spots)"""
    import pandas as pd
    from LaueTools import indexing_batch as IB
    folder = Path(output_folder)
    out = {}
    stems = {Path(f).stem: Path(f).name for f in files}
    rows = {s: [] for s in stems}
    for fit in folder.glob('*/fitfiles_*/*_g*.fit'):
        stem = fit.name.rsplit('_g', 1)[0]
        if stem not in rows:
            continue
        try:
            spots, _ = IB.read_fitfile_spots(fit)
        except Exception:
            continue
        text = fit.read_text(errors='replace')
        try:
            pixdev = float(next(l.split(':')[-1] for l in text.splitlines() if 'Mean Deviation' in l or 'Mean Pixel Deviation' in l))
        except (StopIteration, ValueError):
            pixdev = 0.
        if len(spots) < min_spots or pixdev > max_pixdev:
            continue
        material = fit.parent.name.replace('fitfiles_', '').split('_')[0]
        for r in spots.itertuples():
            rows[stem].append((int(r.spot_index), material, int(r.h), int(r.k), int(r.l), len(spots)))
    for stem, r in rows.items():
        t = pd.DataFrame(r, columns=['spot_index', 'material', 'h', 'k', 'l', 'nb_indexed'])
        if len(t):
            t = t.sort_values('nb_indexed', ascending=False).drop_duplicates('spot_index')
        out[stems[stem]] = t.set_index('spot_index') if len(t) else t
    return out


def _same_family(fam, pred_hkl, true_hkl) -> np.ndarray:
    """True where the predicted hkl is in the family of the true hkl (proper rotations of the Laue group, or of -hkl)"""
    pred_hkl, true_hkl = np.atleast_2d(pred_hkl), np.atleast_2d(true_hkl)
    ok = np.all(np.abs(pred_hkl) > -1, axis=1) & np.any(pred_hkl != 0, axis=1)
    out = np.zeros(len(pred_hkl), bool)
    if ok.any():
        ct = fam.canonicalize(true_hkl[ok])[0]
        same = np.all(fam.canonicalize(pred_hkl[ok])[0] == ct, axis=1) | \
            np.all(fam.canonicalize(-pred_hkl[ok])[0] == ct, axis=1)
        out[ok] = same
    return out


def cnn_predict(model: str, files: Sequence[str], icfg: dict, nspots: Optional[int] = None, device: Optional[str] = None,
                emin: float = 5., emax: float = 22., with_same: bool = False, min_same: float = 0.3,
                verbose: bool = True) -> dict:
    """2D CNN (hklclassifier) top-1 predictions of the first nspots spots of each .cor file:
    {file name: dict hkl (N, 3), p (N,), material (N,) ('other' if not recognised), time}"""
    from LaueTools import IOLaueTools as IOLT
    from LaueTools.hklclassifier.proposal import get_classifier
    calib = IOLT.readCalib_det_file(str(icfg['scan']['detfile']))
    calib5 = [calib['dd'], calib['xcen'], calib['ycen'], calib['xbet'], calib['xgam']]
    clf = get_classifier(str(model), calib5, icfg['scan']['CCDLabel'], device=device)
    out = {}
    prog = Progress(f'CNN predictions ({Path(model).name}, {clf.device.type})', len(files), verbose=verbose)
    for f in files:
        prog.update()
        d = IOLT.readfile_cor(f)
        tth, chi, inten = 2 * d[1][:nspots], d[2][:nspots], d[5][:nspots]   # readfile_cor: theta (2theta / 2)
        t0 = time.perf_counter()
        pred = clf.predict(tth, chi, emin, emax, top_k=1, n_psi_peaks=1, with_same=with_same, intensity=inten)
        dt = time.perf_counter() - t0
        other = pred['cls'][:, 0] == clf.families.other
        out[Path(f).name] = {'hkl': pred['hkl'][:, 0], 'p': np.where(pred['queried'], pred['p_cls'][:, 0], 0.),
                             'material': np.where(other | ~pred['queried'], 'other', clf.families.key_material),
                             'time': dt}
        if with_same:   # same-grain head: pairs (query i, neighbour j) of membership probability >= min_same
            ii, kk = np.nonzero((pred['same'] >= min_same) & (pred['nb_idx'] >= 0) & pred['queried'][:, None])
            out[Path(f).name].update(same_i=ii.astype(np.int32), same_j=pred['nb_idx'][ii, kk].astype(np.int32),
                                     same_p=pred['same'][ii, kk].astype(np.float16))
    return out


def lauenn_predict(model: str, files: Sequence[str], nspots: Optional[int] = None) -> dict:
    """LaueNN top-1 predictions (hklclassifier.lauenn, numpy) of the first nspots spots of each .cor file"""
    from LaueTools import IOLaueTools as IOLT
    from LaueTools.hklclassifier import lauenn
    out = {}
    prog = Progress(f'LaueNN predictions ({Path(model).name})', len(files))
    for f in files:
        prog.update()
        d = IOLT.readfile_cor(f)
        pred = lauenn.predict(model, 2 * d[1][:nspots], d[2][:nspots], nb_neighbours=300)   # theta -> 2theta
        out[Path(f).name] = {'hkl': pred['hkl'], 'p': pred['p'], 'material': pred['material'], 'time': pred['time']}
    return out


def lauenngpu_predict(model: str, files: Sequence[str], nspots: Optional[int] = None,
                      device: Optional[str] = None, verbose: bool = True) -> dict:
    """LaueNN-GPU (LaueTools.lauenngpu, one material per model) top-1 predictions of the first nspots spots of each
    .cor file (same format as cnn_predict())"""
    from LaueTools import IOLaueTools as IOLT
    from LaueTools.lauenngpu.predict import get_model
    clf = get_model(str(model), device)
    out = {}
    prog = Progress(f'LaueNN-GPU predictions ({Path(model).name}, {clf.device.type})', len(files), verbose=verbose)
    for f in files:
        prog.update()
        d = IOLT.readfile_cor(f)
        pred = clf.predict(2 * d[1][:nspots], d[2][:nspots])   # readfile_cor: theta -> 2theta
        out[Path(f).name] = {'hkl': pred['hkl'], 'p': pred['p'], 'material': pred['material'], 'time': pred['time']}
    return out


def predict_files(model: str, files: Sequence[str], icfg: dict, device: Optional[str] = None,
                  nspots: Optional[int] = None, verbose: bool = True) -> dict:
    """predictions of any classifier model file: .lauenngpu.pt (LaueNN-GPU), .lauenn.npz (LaueNN numpy), else the
    2D CNN (.pt of hklclassifier)"""
    if str(model).endswith('.lauenngpu.pt'):
        return lauenngpu_predict(model, files, nspots, device, verbose=verbose)
    if str(model).endswith('.lauenn.npz'):
        return lauenn_predict(model, files, nspots)
    return cnn_predict(model, files, icfg, nspots, device, verbose=verbose)


def setA_step(model: str, device: Optional[str] = None) -> dict:
    """dict_indexrefine of a spots set A step proposed by a classifier model (as the 'hklclassifier' strategy)"""
    return {'central spots indices': 'hklclassifier', 'proposal model': str(model), 'proposal nb spots': 15,
            'spots set B': 'to30', 'nlutmax': 3, 'proposal min score': 0.4, 'proposal max index sum': 10,
            'proposal device': device}


def classifier_metrics(truth: dict, predictions: Dict[str, dict], materials: Sequence[str] = ('Zr', 'Cr'),
                       n_top: int = 15, min_score: float = 0.4, nlutmax: int = 3):
    """per classifier and material, on the spots of indexed grains among the predicted ones: 'spots' (true spots),
    'recognised' (predicted of this material with p >= min_score), 'accuracy' (right material and hkl family among
    the recognised), 'top1' (right among all the true spots); set A of each image (the n_top spots of the material
    with the highest p, hkl in the LUT nlutmax): 'setA_size', 'setA_precision' (in a grain of the material with the
    right family), 'time_ms' (median prediction time per image)"""
    import pandas as pd
    from LaueTools.hklclassifier.symmetry import HKLFamilies
    fams = {m: HKLFamilies(m) for m in materials}
    rows = []
    for name, preds in predictions.items():
        for m in materials:
            n_true = n_rec = n_ok = 0
            setA_n, setA_ok = [], []
            times = []
            for f, t in truth.items():
                if f not in preds or not len(t):
                    continue
                pr = preds[f]
                times.append(pr['time'])
                N = len(pr['p'])
                tm = t[(t['material'] == m) & (t.index < N)]
                idx = tm.index.to_numpy()
                rec = (pr['material'][idx] == m) & (pr['p'][idx] >= min_score)
                good = rec & _same_family(fams[m], pr['hkl'][idx], tm[['h', 'k', 'l']].to_numpy())
                n_true += len(idx); n_rec += int(rec.sum()); n_ok += int(good.sum())
                cand = np.where((pr['material'] == m) & (pr['p'] >= min_score)
                                & (np.abs(pr['hkl']).max(axis=1) <= nlutmax))[0]
                cand = cand[np.argsort(-pr['p'][cand])][:n_top]
                setA_n.append(len(cand))
                inm = np.isin(cand, idx)
                ok = np.zeros(len(cand), bool)
                if inm.any():
                    sel = cand[inm]
                    ok[inm] = _same_family(fams[m], pr['hkl'][sel], t.loc[sel, ['h', 'k', 'l']].to_numpy())
                setA_ok.append(ok.sum())
            rows.append({'classifier': name, 'material': m, 'spots': n_true,
                         'recognised': n_rec / max(n_true, 1), 'accuracy': n_ok / max(n_rec, 1),
                         'top1': n_ok / max(n_true, 1), 'setA_size': np.mean(setA_n) if setA_n else np.nan,
                         'setA_precision': np.sum(setA_ok) / max(np.sum(setA_n), 1),
                         'time_ms': 1000 * np.median(times) if times else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
#  LaueNN-like indexation: orientation from pairs of spots with predicted hkl, kept by matching rate (no LUT)
# --------------------------------------------------------------------------------------
def pair_candidates(tth, chi, pred: dict, material: str, available: np.ndarray, max_grains: int, n_top: int = 15,
                    min_score: float = 0.4, pair_tol: float = 1.0, ang_tol: float = 0.5, min_matches: int = 10,
                    emin: float = 5., emax: float = 22., use_same: bool = False, min_same: float = 0.5,
                    max_pairs: Optional[int] = None, stop_matches: Optional[int] = None) -> List[dict]:
    """orientations of up to max_grains grains of material from pairs of spots with predicted hkl (LaueNN way):
    among the n_top available spots predicted of material with the highest p (>= min_score), each pair whose measured
    angle agrees (pair_tol, deg) with that of an equivalent of the predicted hkl gives a UB; the one matching most
    available spots (ang_tol) is kept if >= min_matches, its matched spots are made unavailable (available is
    updated), and the next grain is searched. Returns [{'UB', 'nb_matched', 'spots'}, ...] (not refined).
    use_same (predictions of cnn_predict(with_same=True)): only the pairs that the same-grain head of the 2D CNN
    predicts in the same grain (probability >= min_same, either way) are tested, by decreasing p_i * p_j * p_same;
    max_pairs: at most this number of pairs tested per grain (None: all); stop_matches: the search of a grain stops
    at the first pair whose UB matches at least this nb of spots (as stop_Nb_Matches of the indexation)"""
    from LaueTools import CrystalParameters as CP, findorient as FO, matchingrate as MR
    from LaueTools import dict_LaueTools as DictLT
    from LaueTools.hklclassifier.symmetry import HKLFamilies
    fam = HKLFamilies(material)
    B = np.array(CP.calc_B_RR(DictLT.dict_Materials[material][1]), float)
    n = len(tth)
    out = []
    for _ in range(int(max_grains)):
        cand = np.where(available & (pred['material'][:n] == material) & (pred['p'][:n] >= min_score))[0]
        cand = cand[np.argsort(-pred['p'][cand])][:n_top]
        best = None
        pairs = [(cand[a], cand[b]) for a in range(len(cand)) for b in range(a + 1, len(cand))]
        if use_same and 'same_p' in pred:
            S = {}
            for i, j, ps in zip(pred['same_i'], pred['same_j'], pred['same_p']):
                key = (min(i, j), max(i, j))
                S[key] = max(S.get(key, 0.), float(ps))
            scored = [(pred['p'][i] * pred['p'][j] * S.get((min(i, j), max(i, j)), 0.), i, j) for i, j in pairs]
            pairs = [(i, j) for sc, i, j in sorted(scored, reverse=True)
                     if S.get((min(i, j), max(i, j)), 0.) >= min_same]
        if max_pairs:
            pairs = pairs[:max_pairs]
        for i, j in pairs:
            if stop_matches and best is not None and best[0] >= stop_matches:
                break
            if True:
                pts = np.array([[tth[i] / 2, chi[i]], [tth[j] / 2, chi[j]]])
                meas = float(np.transpose(GT_dist(pts))[0, 1])
                hi = pred['hkl'][i]
                gi = B @ hi
                for hj in np.einsum('nij,j->ni', fam.ops_hkl, pred['hkl'][j]):
                    for sgn in (1, -1):
                        gj = B @ (sgn * hj)
                        ang = np.degrees(np.arccos(np.clip(gi @ gj / np.linalg.norm(gi) / np.linalg.norm(gj), -1, 1)))
                        if abs(ang - meas) > pair_tol:
                            continue
                        try:
                            UB = FO.OrientMatrix_from_2hkl(hi, [tth[i], chi[i]], sgn * hj, [tth[j], chi[j]], B)
                        except Exception:
                            continue
                        res = MR.Angular_residues_np(UB, tth[available], chi[available], ang_tol=ang_tol,
                                                     key_material=material, emin=emin, emax=emax)
                        if res is None:
                            continue
                        nb = int(res[2])
                        if best is None or nb > best[0]:
                            best = (nb, UB)
        if best is None or best[0] < min_matches:
            break
        nb, UB = best
        matched = _matched_spots(UB, tth, chi, material, emin, emax, ang_tol)
        matched = matched[available[matched]]
        available[matched] = False
        out.append({'UB': np.asarray(UB, float), 'nb_matched': int(nb), 'spots': matched.tolist()})
    return out


def _pair_task(args):
    f, pred, materials, n_top, min_score, pair_tol, ang_tol, min_matches, max_grains, emin, emax, nspots = args
    from LaueTools import IOLaueTools as IOLT
    t0, c0 = time.time(), time.process_time()
    d = IOLT.readfile_cor(f)
    tth, chi = 2 * np.asarray(d[1][:nspots], float), np.asarray(d[2][:nspots], float)   # readfile_cor: theta
    available = np.ones(len(tth), bool)
    grains = []
    for m in materials:
        for g in pair_candidates(tth, chi, pred, m, available, max_grains[m], n_top, min_score, pair_tol, ang_tol,
                                 min_matches, emin, emax):
            # 'matching_rate' of these records: nb of matched spots (not refined, no pixel deviation)
            grains.append({'material': m, 'nb_indexed': g['nb_matched'], 'matching_rate': float(g['nb_matched']),
                           'pixdev': 0., 'UB': g['UB'].tolist()})
    return {'file': str(f), 'image': None, 'wall_s': time.time() - t0, 'cpu_s': time.process_time() - c0,
            'nb_spots': int(len(d[1])), 'grains': grains, 'error': None, 'info': 'pairs'}


def GT_dist(pts):
    from LaueTools import generaltools as GT
    return GT.calculdist_from_thetachi(pts, pts)


def _matched_spots(UB, tth, chi, material, emin, emax, ang_tol) -> np.ndarray:
    """indices of the experimental spots closer than ang_tol to a simulated spot of UB (simulation as
    matchingrate.Angular_residues_np(), default detector geometry: all the spots of the half space Z > 0)"""
    from LaueTools import lauecore as LAUE, CrystalParameters as CP, generaltools as GT
    from LaueTools import dict_LaueTools as DictLT
    grain = CP.Prepare_Grain(material, np.asarray(UB, float), dictmaterials=DictLT.dict_Materials)
    spots2pi = LAUE.getLaueSpots(DictLT.CST_ENERGYKEV / emax, DictLT.CST_ENERGYKEV / emin, [grain], fastcompute=1,
                                 verbose=0, kf_direction='Z>0', dictmaterials=DictLT.dict_Materials)
    tth_s, chi_s = LAUE.filterLaueSpots_full_np(spots2pi[0][0], None, onlyXYZ=False, HarmonicsRemoval=0,
                                                fastcompute=1, kf_direction='Z>0', detectordistance=70.,
                                                detectordiameter=165., pixelsize=165. / 2048, dim=(2048, 2048),
                                                shiftcentercamera=None)[:2]
    if not len(tth_s):
        return np.array([], int)
    d = GT.calculdist_from_thetachi(np.column_stack([np.asarray(tth_s) / 2, chi_s]), np.column_stack([tth / 2, chi]))
    return np.where(np.min(np.atleast_2d(d), axis=1) < ang_tol)[0]


def run_pairs(name: str, files: Sequence[str], predictions: dict, output_folder: Union[str, Path],
              materials: Sequence[str] = ('Cr', 'Zr'), max_grains: Optional[dict] = None, n_top: int = 15,
              min_score: float = 0.4, pair_tol: float = 1.0, ang_tol: float = 0.5, min_matches: int = 10,
              emin: float = 5., emax: float = 22., nspots: int = 300, nb_cpus: Optional[int] = None) -> List[dict]:
    """LaueNN-like indexation of each image from the predictions of a classifier (see the section title);
    records in <output_folder>/<name>/records.json (same format as run_strategy(): compare())"""
    from LaueTools import indexing_batch as IB
    max_grains = max_grains or {m: n for m, n in SEQUENCE}
    tasks = [(str(f), predictions[Path(f).name], list(materials), n_top, min_score, pair_tol, ang_tol, min_matches,
              max_grains, emin, emax, nspots) for f in files if Path(f).name in predictions]
    folder = Path(output_folder) / name
    folder.mkdir(parents=True, exist_ok=True)
    prog = Progress(name, len(tasks), folder)
    records = []
    with _mp_context().Pool(processes=max(1, min(nb_cpus or IB.available_cpus(), len(tasks)))) as pool:
        for r in pool.imap_unordered(_pair_task, tasks, chunksize=1):
            records.append(r)
            prog.update(Path(r['file']).name, len(r['grains']), r['cpu_s'], r['error'])
    (folder / 'records.json').write_text(json.dumps(records, default=str))
    return records


# --------------------------------------------------------------------------------------
#  pairs, then refine: orientations from pairs of predicted spots (pair_candidates), refined by the indexing
#  sequence (usepreviousUB + skipindexing steps), then set A steps for the grains the pairs missed
# --------------------------------------------------------------------------------------
def pairs_refine_config(icfg: dict, seeds: Dict[str, List[np.ndarray]], fallback: Optional[Dict[str, dict]] = None,
                        sequence: Sequence = SEQUENCE, accept: Optional[dict] = None, min_gain: int = 8,
                        cap_per_material: bool = False) -> dict:
    """indexation configuration of one image: for each material of sequence (in this order), a step refining its
    seeds (pair orientations, skipindexing: no indexing from scratch, accept: default >= 15 indexed spots), then, if
    fallback[material] (dict_indexrefine of a set A provider), a step indexing from scratch the grains still missing
    (nb of grains of the material - nb of seeds, at least 1); .fit files of both steps in fitfiles_<material>.
    cap_per_material: at most n grains of each material of sequence in all (max_grains_per_material): the set A step
    looks for the grains of the material not found by its pair step, and is skipped when the pairs found n grains
    (False: it looks for at least 1 more grain, so a material may get n + 1 grains)"""
    cfg = copy.deepcopy(icfg)
    accept = accept or {'min_nb_indexed': 15}
    steps = []
    for m, n in sequence:
        ubs = [np.asarray(u, float).tolist() for u in seeds.get(m, [])][:n]
        if ubs:
            steps.append({'name': f'{m}_pairs', 'key_material': m, 'folder': m, 'nbGrainstoFind': len(ubs),
                          'usepreviousUB': ubs, 'skipindexing': True, 'accept': dict(accept), 'next': 'always'})
        if fallback and m in fallback:
            steps.append({'name': f'{m}_setA', 'key_material': m, 'folder': m,
                          'nbGrainstoFind': n if cap_per_material else max(1, n - len(ubs)),
                          'dict_indexrefine': dict(fallback[m]),
                          'next': 'always'})
    if not steps:   # nothing to do: an empty step list is not a valid sequence
        steps.append({'name': 'none', 'key_material': sequence[-1][0], 'folder': sequence[-1][0], 'nbGrainstoFind': 1,
                      'usepreviousUB': [np.eye(3).tolist()], 'skipindexing': True, 'next': 'always'})
    cfg['sequence'] = {'strategy': 'ordered', 'max_grains': sum(n for _, n in sequence),
                       'min_gain_indexed_spots': min_gain, 'steps': steps}
    if cap_per_material:
        cfg['sequence']['max_grains_per_material'] = {m: int(n) for m, n in sequence}
    return cfg


_PR = None


def _init_pairs_refine(state):
    global _PR
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    _PR = state
    if state.get('mr_device'):   # matching rates of the set A steps on the GPU
        from LaueTools import indexingAnglesLUT as IAL
        IAL.set_matching_rate_device(state['mr_device'])


def pairs_refine_image(corfile: str, preds: Dict[str, dict], st: dict):
    """'pairs, then refine' indexation of one image: st as in run_pairs_refine() (icfg, fallback, sequence, nspots,
    folder, pairs). Returns (result of IB.index_refine() or None, record as run_strategy())"""
    from LaueTools import IOLaueTools as IOLT, indexing_batch as IB
    t0, c0 = time.time(), time.process_time()
    error, res, seeds, t_pairs, d = None, None, {}, 0., None
    try:
        d = IOLT.readfile_cor(corfile)
        n = min(st['nspots'], len(d[1]))
        tth, chi = 2 * np.asarray(d[1][:n], float), np.asarray(d[2][:n], float)
        available = np.ones(n, bool)
        for m, nb in st['sequence']:
            if m in preds:
                seeds[m] = [g['UB'] for g in pair_candidates(tth, chi, preds[m], m, available, nb, **st['pairs'])]
        t_pairs = time.process_time() - c0
        cfg = pairs_refine_config(st['icfg'], seeds, st['fallback'], st['sequence'],
                                  cap_per_material=st.get('cap_per_material', False))
        cfg['sequence']['folders_root'] = st['folder']
        cfg['output']['fit_folder'] = str(Path(st['folder']) / f"fitfiles_{st['sequence'][-1][0]}")
        params = IB.params_from_config(cfg, ignorefitfileresults=True, writefitfile=True,
                                       useinternalmultiprocessing=False)
        res = IB.index_refine(corfile, params)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    records = []
    if res is not None and len(res) > 4 and isinstance(res[4], list):
        for r in res[4]:
            records.append({'material': r['key_material'], 'nb_indexed': int(r['nb_indexed']),
                            'matching_rate': float(r['matching_rate']), 'pixdev': float(r['pixdev']),
                            'UB': np.asarray(r['UB'], float).tolist()})
    rec = {'file': str(corfile), 'image': int(res[0]) if res is not None and res[0] is not None else None,
           'wall_s': time.time() - t0, 'cpu_s': time.process_time() - c0, 'cpu_pairs_s': t_pairs,
           'nb_seeds': {m: len(v) for m, v in seeds.items()}, 'nb_spots': len(d[1]) if d is not None else None,
           'grains': records, 'error': error, 'info': str(res[3])[:300] if res is not None else ''}
    return res, rec


def _pairs_refine_worker(task):
    corfile, preds = task
    return pairs_refine_image(corfile, preds, _PR)[1]


def run_pairs_refine(name: str, files: Sequence[str], predictions: Dict[str, dict], icfg: dict,
                     output_folder: Union[str, Path], fallback: Optional[Dict[str, dict]] = None,
                     sequence: Sequence = SEQUENCE, nspots: int = 300, nb_cpus: Optional[int] = None,
                     redo: bool = False, verbose: bool = True, cap_per_material: bool = False,
                     mr_device: Optional[str] = None, **pairs) -> List[dict]:
    """'pairs, then refine' strategy on files: predictions {material: {file name: prediction}} (cnn_predict() of the
    model of each material, lauenn_predict() ...; a material without predictions has only its fallback step);
    fallback {material: dict_indexrefine of a set A provider} for the grains the pairs miss (None: pairs only);
    pairs: parameters of pair_candidates() (n_top, min_score, pair_tol, ang_tol, min_matches, emin, emax); the pairs
    use the nspots most intense spots; cap_per_material: see pairs_refine_config(); mr_device: 'cuda': matching
    rates of the set A steps on the GPU (indexingAnglesLUT.set_matching_rate_device(), same figures). Records (as run_strategy(), plus cpu_pairs_s and nb_seeds) in
    <output_folder>/<name>/records.json, .fit files in <name>/fitfiles_<material>"""
    from LaueTools import indexing_batch as IB
    folder = Path(output_folder) / name
    if 'RAW_DATA' in folder.parts:
        raise PermissionError('benchmark results are written in PROCESSED_DATA, never in RAW_DATA')
    out = folder / 'records.json'
    if out.exists() and not redo:
        records = json.loads(out.read_text())
        if {r['file'] for r in records} >= set(map(str, files)):
            return records
    folder.mkdir(parents=True, exist_ok=True)
    state = {'icfg': icfg, 'fallback': fallback, 'sequence': [tuple(x) for x in sequence], 'nspots': int(nspots),
             'folder': str(folder), 'pairs': pairs, 'cap_per_material': bool(cap_per_material),
             'mr_device': mr_device}
    tasks = [(str(f), {m: p[Path(f).name] for m, p in predictions.items() if Path(f).name in p}) for f in files]
    nproc = max(1, min(nb_cpus or IB.available_cpus(), len(tasks)))
    t0 = time.time()
    prog = Progress(name, len(tasks), folder, verbose)
    records = []
    with _mp_context().Pool(processes=nproc, initializer=_init_pairs_refine, initargs=(state,)) as pool:
        for r in pool.imap_unordered(_pairs_refine_worker, tasks, chunksize=1):
            records.append(r)
            prog.update(Path(r['file']).name, len(r['grains']), r['cpu_s'], r['error'])
            if len(records) % 50 == 0:
                (folder / 'records_partial.json').write_text(json.dumps(records, default=str))
    out.write_text(json.dumps(records, default=str))
    (folder / 'strategy.json').write_text(json.dumps({'strategy': name, 'pairs': pairs, 'nspots': nspots,
                                                      'fallback': fallback, 'sequence': list(sequence),
                                                      'cap_per_material': bool(cap_per_material),
                                                      'mr_device': mr_device, 'wall_total_s': time.time() - t0, 'nb_cpus': nproc},
                                                     indent=1, default=str))
    if verbose:
        print(f"{name}: {len(records)} images in {time.time() - t0:.0f} s on {nproc} processes, median cpu "
              f"{np.median([r['cpu_s'] for r in records]):.1f} s / image (pairs "
              f"{np.median([r['cpu_pairs_s'] for r in records]):.1f} s)")
    return records


# --------------------------------------------------------------------------------------
#  whole benchmark in one call, and as a SLURM job on a GPU node
# --------------------------------------------------------------------------------------
def run_benchmark(work: str, n_images: Optional[int] = 1000, strategies: Sequence[str] = ('hklclassifier',),
                  pairs_refine: Sequence[str] = ('pairs_refine_only', 'pairs_refine'), pairs: bool = True,
                  model_cnn: Optional[str] = None, model_cnn_cr: Optional[str] = None,
                  model_lauenn: Optional[str] = None, reference: Optional[str] = None, out: Optional[str] = None,
                  nb_cpus: Optional[int] = None, max_gpu_workers: Optional[int] = None) -> Path:
    """benchmark of the spots set A providers on the map of work (configs/indexing.yaml, corfiles), as notebook
    8b: proposal timing, set A strategies (run_strategy), pairs then refine (run_pairs_refine), classifiers alone and
    LaueNN-like pairs (classifier_metrics, run_pairs), comparison (comparison.csv, .png). Strategies already done in
    <work>/<reference> (same images) are linked, not recomputed. Results in out (default
    <work>/benchmark_spotsA_<GPU name or cpu>); progress lines printed (job log) and <out>/<strategy>/progress.txt"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from LaueTools import indexing_batch as IB
    try:
        import torch
        gpus = [torch.cuda.get_device_name(k) for k in range(torch.cuda.device_count())]
        mem = [torch.cuda.get_device_properties(k).total_memory / 2 ** 30 for k in range(torch.cuda.device_count())]
    except ImportError:
        gpus, mem = [], []
    dev = 'cuda' if gpus else 'cpu'
    gpu_name = (gpus[0].split()[-1] if gpus else 'cpu').replace(' ', '')
    nb_cpus = nb_cpus or IB.available_cpus()
    n_models = 1 + bool(model_cnn_cr and Path(model_cnn_cr).is_file())
    # each process on the GPU: CUDA context + model(s) + mask table ~ 0.75 GB per model (A6000 48 GB: 120 processes
    # with 2 models ran out of memory)
    max_gpu_workers = max_gpu_workers or (int(64 * min(mem) / 48 / n_models) if mem else nb_cpus)
    print(f'{time.strftime("%H:%M:%S")} GPUs: {gpus} {[f"{m:.0f} GB" for m in mem]} | cpus: {nb_cpus}', flush=True)
    model_cnn_cr = model_cnn_cr if model_cnn_cr and Path(model_cnn_cr).is_file() else None
    print('Cr CNN model:', model_cnn_cr or 'none (zones+triplets for Cr)', flush=True)
    OUT = Path(out) if out else Path(work) / f'benchmark_spotsA_{gpu_name}'
    if 'RAW_DATA' in OUT.parts:
        raise PermissionError('benchmark results are written in PROCESSED_DATA, never in RAW_DATA')
    OUT.mkdir(parents=True, exist_ok=True)
    computed = set(strategies) | set(pairs_refine) | {'pairs_cnn', 'pairs_lauenn'}

    def link_reference():
        """strategies done in <work>/<reference> (not computed here) linked in OUT (again before the comparison:
        those finished meanwhile)"""
        if reference and (Path(work) / reference).is_dir() and (Path(work) / reference).resolve() != OUT.resolve():
            for d in sorted((Path(work) / reference).iterdir()):
                if d.name not in computed and (d / 'records.json').exists() and not (OUT / d.name).exists():
                    (OUT / d.name).symlink_to(d.resolve(), target_is_directory=True)
                    print('reused:', d.name, f'(from {reference})', flush=True)

    link_reference()
    icfg = IB.load_config(Path(work) / 'configs' / 'indexing.yaml')
    files = select_images(icfg, n_images or 10 ** 9)
    print(f'{len(files)} images, results in {OUT}', flush=True)
    # 1. proposal time
    timing = proposal_timing(model_cnn, files[:50], icfg, devices=('cuda', 'cpu') if gpus else ('cpu',))
    if model_lauenn:
        timing['lauenn_cpu'] = float(np.median([p['time'] for p in lauenn_predict(model_lauenn, files[:50]).values()]))
    (OUT / 'proposal_timing.json').write_text(json.dumps(timing, indent=1))
    print('proposal time per image:', {k: f'{1000 * v:.0f} ms' for k, v in timing.items()}, flush=True)
    # 2. set A strategies
    strats = default_strategies(model=model_cnn, model_cr=model_cnn_cr, device=dev, lauenn=model_lauenn)
    for name in strategies:
        ncpu = min(nb_cpus, max_gpu_workers) if name == 'hklclassifier' and gpus else nb_cpus
        run_strategy(icfg, name, strats[name], files, OUT, nb_cpus=ncpu)
    # 2b. pairs, then refine
    preds = {'Zr': cnn_predict(model_cnn, files, icfg, device=dev)}
    if model_cnn_cr:
        preds['Cr'] = cnn_predict(model_cnn_cr, files, icfg, device=dev)
    for name in pairs_refine:
        fb = strats['hklclassifier'] if name == 'pairs_refine' else None
        run_pairs_refine(name, files, preds, icfg, OUT, fallback=fb,
                         nb_cpus=min(nb_cpus, max_gpu_workers) if fb and gpus else nb_cpus)
    # 3. classifiers alone, LaueNN-like pairs
    truth = ground_truth(OUT, files)
    cl = {'CNN 2D Zr': preds['Zr']}
    if 'Cr' in preds:
        cl['CNN 2D Cr'] = preds['Cr']
    lnn = lauenn_predict(model_lauenn, files) if model_lauenn else None
    if lnn:
        cl['LaueNN 1D'] = lnn
    metrics = classifier_metrics(truth, cl)
    metrics.to_csv(OUT / 'classifiers_metrics.csv', index=False)
    print(metrics.round(3).to_string(), flush=True)
    if pairs:
        run_pairs('pairs_cnn', files, preds['Zr'], OUT, materials=('Zr',), nb_cpus=nb_cpus)
        if lnn:
            run_pairs('pairs_lauenn', files, lnn, OUT, materials=('Cr', 'Zr'), nb_cpus=nb_cpus)
    # 4. comparison
    link_reference()
    done = [s for s in list(strategies) + list(pairs_refine) if (OUT / s / 'records.json').exists()]
    others = [p.name for p in OUT.iterdir() if (p / 'records.json').exists() and p.name not in done
              and not p.name.startswith('pairs_')]
    table, _ = compare(OUT, strategies=done + others)
    table.to_csv(OUT / 'comparison.csv')
    table_all, _ = compare(OUT, threshold=1.0)
    table_all.to_csv(OUT / 'comparison_1deg_with_pairs.csv')
    print(table.round(3).to_string(), flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    plot_comparison(table, ax=axes[0], title=f'{gpu_name}: refined grains (0.5 deg)')
    plot_comparison(table_all, ax=axes[1], title=f'{gpu_name}: with the unrefined pairs routes (1 deg)')
    fig.tight_layout(); fig.savefig(OUT / 'comparison.png', dpi=120); plt.close(fig)
    n_map = len(IB.select_corfiles(icfg))
    hours = (table['cpu_s'] * n_map / nb_cpus / 3600).round(2)
    hours.to_csv(OUT / 'hours_for_the_map.csv')
    print(f'hours to index the whole map ({n_map} images) on this node ({nb_cpus} cpus):\n{hours.to_string()}',
          flush=True)
    print('BENCHMARK DONE', flush=True)
    return OUT


def gpu_partitions() -> 'pd.DataFrame':
    """SLURM partitions and nodes with GPUs (sinfo: partition, GRES, nb of nodes, cpus, memory MB, state, nodes)"""
    import pandas as pd
    from LaueTools import indexing_batch as IB
    res = IB._run(['sinfo', '-h', '-o', '%P|%G|%D|%c|%m|%t|%N'])
    rows = []
    for line in res.stdout.splitlines():
        p = line.split('|')
        if len(p) == 7 and 'gpu' in p[1].lower():
            rows.append(dict(zip(('partition', 'gres', 'nodes', 'cpus', 'mem_MB', 'state', 'nodelist'), p)))
    if res.returncode != 0:
        print('sinfo failed:', res.stderr.strip()[:300])
    return pd.DataFrame(rows)


def submit_gpu_job(settings: dict, partition: str, gres: str = 'gpu:1', cpus: int = 32, mem: str = '128G',
                   time_limit: str = '08:00:00', constraint: Optional[str] = None, name: str = 'hklbench') -> dict:
    """sbatch job running run_benchmark(**settings) on a GPU node of partition (gres: 'gpu:1', 'gpu:h200:1' ... as
    listed by gpu_partitions()). Job files in <work>/benchmark_jobs/: settings .json, .slurm script, .log.
    Returns {'jobid', 'log', 'script'}"""
    import sys
    from LaueTools import indexing_batch as IB
    from LaueTools.scripts import workflowlauncher as WL
    work = Path(settings['work'])
    if 'RAW_DATA' in work.parts:
        raise PermissionError('work: the PROCESSED_DATA folder of the map, never RAW_DATA')
    jobs = work / 'benchmark_jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    cfgfile, script, log = jobs / f'{name}_{stamp}.json', jobs / f'{name}_{stamp}.slurm', jobs / f'{name}_{stamp}.log'
    cfgfile.write_text(json.dumps(settings, indent=1))
    lines = ['#!/bin/bash', f'#SBATCH --job-name={name}', f'#SBATCH --partition={partition}',
             f'#SBATCH --gres={gres}', '#SBATCH --nodes=1', '#SBATCH --ntasks=1', f'#SBATCH --cpus-per-task={cpus}',
             f'#SBATCH --mem={mem}', f'#SBATCH --time={time_limit}', f'#SBATCH --output={log}']
    if constraint:
        lines.append(f'#SBATCH --constraint={constraint}')
    lines += ['export OMP_NUM_THREADS=1', f'export PYTHONPATH={WL.LAUETOOLS_PARENT_FOLDER}:$PYTHONPATH',
              'echo "node: $(hostname)  job: $SLURM_JOB_ID  cpus: $SLURM_CPUS_PER_TASK"',
              'nvidia-smi --query-gpu=name,memory.total --format=csv || echo "no nvidia-smi"',
              f'{sys.executable} -u -m LaueTools.indexing_benchmark {cfgfile}']
    script.write_text('\n'.join(lines) + '\n')
    res = IB._run(['sbatch', '--parsable', str(script)])
    if res.returncode != 0:
        raise RuntimeError(f'sbatch failed: {res.stderr.strip()}')
    jobid = res.stdout.strip().split(';')[0]
    print(f'job {jobid} submitted on {partition} ({gres}, {cpus} cpus, {mem}, {time_limit}); log: {log}')
    return {'jobid': jobid, 'log': str(log), 'script': str(script), 'settings': str(cfgfile)}


def job_status(job: dict, tail: int = 15) -> str:
    """state of a job of submit_gpu_job() (squeue, else sacct) and the last lines of its log"""
    from LaueTools import indexing_batch as IB
    st = IB._run(['squeue', '-h', '-j', str(job['jobid']), '-o', '%T %M %N %b']).stdout.strip()
    if not st:
        st = IB._run(['sacct', '-n', '-X', '-j', str(job['jobid']), '-o', 'State,Elapsed,NodeList']).stdout.strip()
    log = Path(job['log'])
    lines = log.read_text(errors='replace').splitlines() if log.exists() else ['(no log yet: job pending?)']
    return f"job {job['jobid']}: {st or 'unknown'}\n" + '\n'.join(lines[-tail:])


if __name__ == '__main__':   # python -m LaueTools.indexing_benchmark settings.json  (SLURM job of submit_gpu_job())
    import sys
    run_benchmark(**json.loads(Path(sys.argv[1]).read_text()))
