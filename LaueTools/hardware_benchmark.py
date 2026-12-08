"""Hardware benchmark of the pairs_refine indexation of one map on the SLURM nodes of magnifix (notebook
3_indexing/x10_hardware_benchmark_pairs_refine)

Each test indexes the same map (same models, sequence, settings) on n nodes of one kind: the images are split in n
contiguous ranges, one job per node (whole node: all its cpus and GPUs, mem=0), results of each part in
<map>/hwbench_<test>_p<k> (PROCESSED_DATA). Then (stage 2, one job on one node of the same kind, started when all the
parts are done): merge of the parts in <map>/hwbench_<test> (links to the .fit files), orientation clustering,
screening and strain refinement of each grain-cluster on all the images (cluster_strain_refinement), report. Then collect() reads run_info.json, records.json of each part and the
sacct start / end times: wall of the test (first start to last end, and longest part), images/s, cpu s/image, valid
grains/image, and writes a table + figures (PNG, PDF) in out_folder.

    from LaueTools import hardware_benchmark as HB
    jobs = HB.submit_tests(config, models, HB.DEFAULT_TESTS, dry_run=True)   # then dry_run=False
    HB.collect(jobs, out_folder)
"""
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

# node kinds of the partition magnifix (sinfo of 2026-11-23: 1 node 2 x H200, 1 node 4 x L40S, 3 cpu nodes)
NODE_KINDS = {
    'magnifix3': {'gres': None, 'cpus': 192, 'gpus': 0, 'nodes_pattern': 'frcrg-hpc8'},
    'h200': {'gres': 'gpu:nvidia_h200:2', 'cpus': 64, 'gpus': 2, 'nodes_pattern': 'h200'},
    'l40s': {'gres': 'gpu:nvidia_l40s:4', 'cpus': 64, 'gpus': 4, 'nodes_pattern': 'l40s'},
}
DEFAULT_TESTS = [('magnifix3', 3), ('magnifix3', 1), ('h200', 1), ('h200', 2), ('l40s', 1), ('l40s', 2),
                 ('l40s', 3)]


def available_nodes() -> Dict[str, List[str]]:
    """{kind: [node names]} of the partition magnifix (sinfo), {} if sinfo is not available"""
    from LaueTools import indexing_batch as IB
    res = IB._run(['sinfo', '-h', '-p', 'magnifix', '-N', '-o', '%N %G %c %T'])
    if res.returncode != 0:
        return {}
    out = {k: [] for k in NODE_KINDS}
    for line in res.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        node, gres = parts[0], (parts[1] if len(parts) > 1 else '')
        for k, d in NODE_KINDS.items():
            if d['nodes_pattern'] in node or (d['nodes_pattern'] in gres):
                if node not in out[k]:
                    out[k].append(node)
    return out


def test_name(kind: str, nnodes: int) -> str:
    """name of a benchmark test: {kind}_x{nnodes}"""
    return f'{kind}_x{nnodes}'


def split_range(n_images: int, nparts: int, first: int = 0) -> List[tuple]:
    """nparts contiguous (first, last) ranges (last included) covering first .. first + n_images - 1"""
    bounds = [first + round(k * n_images / nparts) for k in range(nparts + 1)]
    return [(bounds[k], bounds[k + 1] - 1) for k in range(nparts)]


def submit_tests(config: Union[str, Path], models: Dict[str, str], tests: Sequence[tuple] = DEFAULT_TESTS,
                 sequence=(('Cr', 3), ('Zr', 5)), pairs: Optional[dict] = None, cap_per_material: bool = True,
                 time_limit: str = '06:00:00', check_nodes: bool = True, dry_run: bool = False, stage2: bool = True,
                 jobs_file: Optional[Union[str, Path]] = None, stage2_min_rate=None,
                 stage2_out_name: str = 'grain_refinement', tag: str = '') -> List[dict]:
    """submit one job per node of each test (kind, nb of nodes) on the map of config. Tests needing more nodes of a
    kind than sinfo shows are skipped (check_nodes). Returns the jobs (also appended to jobs_file, default
    <map>/hwbench_jobs.json)"""
    from LaueTools import indexing_batch as IB
    from LaueTools import indexing_pairs_refine as PR
    cfg = IB.load_config(config)
    work = PR.map_folder(config)
    n_images = len(IB.select_corfiles(cfg, None))
    nodes = available_nodes() if check_nodes else {}
    jobs_file = Path(jobs_file) if jobs_file else work / 'hwbench_jobs.json'
    jobs = json.loads(jobs_file.read_text()) if jobs_file.exists() else []
    new = []
    for kind, nn in tests:
        d = NODE_KINDS[kind]
        if nodes and len(nodes.get(kind, [])) < nn:
            print(f'{test_name(kind, nn)}: skipped, {len(nodes.get(kind, []))} {kind} node(s) in sinfo: '
                  f'{nodes.get(kind)}')
            continue
        for k, rng in enumerate(split_range(n_images, nn)):
            name = f'hwbench{tag}_{test_name(kind, nn)}_p{k}'   # tag: new folders, previous runs kept
            j = PR.submit_map(config, models, partition='magnifix', gres=d['gres'], cpus=d['cpus'], mem='0',
                              time_limit=time_limit, name=name, dry_run=dry_run,
                              sequence=[list(x) for x in sequence], pairs=dict(pairs or {'min_score': 0.1}),
                              cap_per_material=cap_per_material, mr_gpu=True, image_range=list(rng),
                              resume=False, verbose=False)
            j.update({'test': test_name(kind, nn), 'kind': kind, 'nodes': nn, 'part': k, 'range': list(rng),
                      'name': name, 'gpus_per_node': d['gpus'], 'cpus_per_node': d['cpus'],
                      'submitted': time.strftime('%Y-%m-%d %H:%M:%S'), 'dry_run': dry_run})
            new.append(j)
            print(f"{j['test']} part {k} images {rng[0]}-{rng[1]}: job {j['jobid']}")
        if stage2:
            parts = [x for x in new if x['test'] == test_name(kind, nn)]
            j2 = submit_stage2(config, [x['name'] for x in parts], f'hwbench{tag}_{test_name(kind, nn)}', kind,
                               [x['jobid'] for x in parts], time_limit=time_limit, dry_run=dry_run,
                               min_rate=stage2_min_rate, out_name=stage2_out_name)
            j2.update({'test': test_name(kind, nn), 'kind': kind, 'nodes': nn, 'part': 'stage2',
                       'submitted': time.strftime('%Y-%m-%d %H:%M:%S'), 'dry_run': dry_run})
            new.append(j2)
            print(f"{j2['test']} stage 2 (clustering + strain refinement of the grains on all images): job "
                  f"{j2['jobid']} after {[x['jobid'] for x in parts]}")
    if not dry_run:
        jobs_file.write_text(json.dumps(jobs + new, indent=1))
    return new


def merge_parts(config: Union[str, Path], part_names: Sequence[str], name: str) -> Path:
    """<map>/<name> made of the results of the parts <map>/<part name>: links to their .fit files (fitfiles_*),
    records.json concatenated, run_info.json (sequence, images, longest part)"""
    from LaueTools import indexing_pairs_refine as PR
    work = PR.map_folder(config)
    out = work / name
    out.mkdir(parents=True, exist_ok=True)
    records, infos = [], []
    for pn in part_names:
        pf = work / pn
        for ff in pf.glob('fitfiles_*'):
            for f in ff.rglob('*.fit'):
                dst = out / f.relative_to(pf)
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    dst.symlink_to(f)
        if (pf / 'records.json').exists():
            records += json.loads((pf / 'records.json').read_text())
        if (pf / 'run_info.json').exists():
            infos.append(json.loads((pf / 'run_info.json').read_text()))
    (out / 'records.json').write_text(json.dumps(records, default=str))
    info = dict(infos[0]) if infos else {}
    info.update({'images': len(records), 'parts': list(part_names),
                 'wall_h': max([i.get('wall_h') or 0 for i in infos], default=None)})
    (out / 'run_info.json').write_text(json.dumps(info, indent=1, default=str))
    return out


IMAGE_READERS = ('readCCDimage', 'readoneimage_full', 'readoneimage', 'readoneimage_band', 'readoneimage_crop_fast',
                 'readrectangle_in_image', 'readoneimage_crop', 'readoneimage_manycrops', 'readoneimage_multiROIfit',
                 'getroismax', 'getroissum', 'getroisXYmax', 'getroiscenterofmass', 'pixelvalat', 'getpixelValue')


def forbid_image_reading(config: Optional[Union[str, Path]] = None):
    """guard of the jobs that only read .cor and .fit files (PROCESSED_DATA): every image reader of IOimagefile and
    h5py.File raise PermissionError in this process (and in its forked workers). With config: the .cor folder of
    the configuration must not be in RAW_DATA"""
    from LaueTools import IOimagefile as IOI

    def refuse(*args, **kwargs):
        raise PermissionError('this job reads only .cor and .fit files (PROCESSED_DATA), no image (RAW_DATA)')
    for f in IMAGE_READERS:
        if hasattr(IOI, f):
            setattr(IOI, f, refuse)
    try:
        import h5py
        h5py.File = refuse
    except ImportError:
        pass
    if config:
        from LaueTools import indexing_batch as IB
        cor = Path(IB.load_config(config)['scan']['cor_folder'])
        if 'RAW_DATA' in cor.parts or 'RAW_DATA' in cor.resolve().parts:
            raise PermissionError(f'.cor folder in RAW_DATA: {cor}')


def stage2(settings: Union[str, Path]):
    """job of submit_stage2(): merge_parts(), then cluster_strain_refinement.refine_clusters_map() on this node.
    Settings 'read_only_cor' (default True): no image is read (forbid_image_reading())"""
    from LaueTools import cluster_strain_refinement as CSR
    from LaueTools import indexing_batch as IB
    st = json.loads(Path(settings).read_text())
    if st.get('read_only_cor', True):
        forbid_image_reading(st['config'])
        print('read only: .cor and .fit files (image readers disabled)', flush=True)
    t0 = time.time()
    if st.get('reject_existing'):   # spot rejection on a grain-cluster refinement already done (old results)
        s = CSR.reject_spots_results(st['config'], name=st['name'], out_name=st.get('out_name', 'grain_refinement'),
                                     materials=st.get('materials'), new_out_name=st.get('new_out_name'),
                                     nb_cpus=IB.available_cpus(), write_fitfiles=bool(st.get('write_fitfiles')),
                                     method=st.get('spot_rejection') or 'lmeds+rls',
                                     fitfiles_suffix=st.get('fitfiles_suffix') or '')
        print(json.dumps(s, indent=1, default=str))
        print('STAGE2 DONE', flush=True)
        return
    if st.get('merge', True):
        merge_parts(st['config'], st['parts'], st['name'])
    t1 = time.time()
    s = CSR.refine_clusters_map(st['config'], name=st['name'], nb_cpus=IB.available_cpus(), redo=True,
                                min_rate=st.get('min_rate'), out_name=st.get('out_name', 'grain_refinement'),
                                materials=st.get('materials'), write_fitfiles=st.get('write_fitfiles'),
                                spot_rejection=st.get('spot_rejection'),
                                fitfiles_suffix=st.get('fitfiles_suffix') or '')
    s['stage2_merge_s'] = round(t1 - t0, 1)
    s['stage2_wall_min'] = round((time.time() - t0) / 60, 2)
    out = Path(s['results']) / 'summary.json'
    out.write_text(json.dumps(s, indent=1, default=str))
    print(json.dumps(s, indent=1, default=str))
    print('STAGE2 DONE', flush=True)


def submit_stage2(config: Union[str, Path], part_names: Sequence[str], name: str, kind: str, after: Sequence,
                  time_limit: str = '06:00:00', dry_run: bool = False, min_rate=None,
                  out_name: str = 'grain_refinement', merge: bool = True, write_fitfiles: Optional[bool] = None,
                  materials: Optional[Sequence[str]] = None, job_name: Optional[str] = None,
                  spot_rejection: Optional[str] = None, reject_existing: bool = False,
                  new_out_name: Optional[str] = None, fitfiles_suffix: str = '', read_only_cor: bool = True) -> dict:
    """sbatch job of stage2() on one node of kind, started when the jobs after are all done (afterok).
    min_rate: screening threshold(s) (None: cluster_strain_refinement.DEFAULT_MIN_RATE); out_name: results folder
    <map>/<name>/<out_name>; merge False: the indexing parts are already merged in <map>/<name>; write_fitfiles:
    fitfiles_<material>_refined (None: only for out_name 'grain_refinement'); materials: None = all.
    spot_rejection: None, 'lmeds+rls' (recommended), 'lmeds', 'loo' or 'lmeds+loo' (final step of refine_clusters_map()); reject_existing: only
    the spot rejection on the results already in <map>/<name>/<out_name> (cluster_strain_refinement.
    reject_spots_results(), new results in <new_out_name>, default <out_name>_<method>; method spot_rejection, default
    'lmeds+rls'); fitfiles_suffix: fitfiles_<material>_refined<suffix> written (e.g. '_v3', new folder); read_only_cor:
    the job reads no image (forbid_image_reading())"""
    import sys
    from LaueTools import indexing_batch as IB
    from LaueTools import indexing_pairs_refine as PR
    from LaueTools.scripts import workflowlauncher as WL
    d = NODE_KINDS[kind]
    work = PR.map_folder(config)
    jobs = work / f'{name}_jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    sfile, script, log = jobs / f'stage2_{stamp}.json', jobs / f'stage2_{stamp}.slurm', jobs / f'stage2_{stamp}.log'
    sfile.write_text(json.dumps({'config': str(config), 'parts': list(part_names), 'name': name, 'min_rate': min_rate,
                                 'out_name': out_name, 'merge': merge, 'write_fitfiles': write_fitfiles,
                                 'spot_rejection': spot_rejection, 'reject_existing': reject_existing,
                                 'new_out_name': new_out_name, 'fitfiles_suffix': fitfiles_suffix,
                                 'read_only_cor': read_only_cor,
                                 'materials': list(materials) if materials else None}, indent=1))
    dep = [str(a) for a in after if a]
    lines = ['#!/bin/bash', f'#SBATCH --job-name={job_name or "s2_" + name}'[:50], '#SBATCH --partition=magnifix',
             *([f"#SBATCH --gres={d['gres']}"] if d['gres'] else []), '#SBATCH --nodes=1', '#SBATCH --ntasks=1',
             f"#SBATCH --cpus-per-task={d['cpus']}", '#SBATCH --mem=0', f'#SBATCH --time={time_limit}',
             *([f"#SBATCH --dependency=afterok:{':'.join(dep)}"] if dep else []), f'#SBATCH --output={log}',
             'export OMP_NUM_THREADS=1', f'export PYTHONPATH={WL.LAUETOOLS_PARENT_FOLDER}:$PYTHONPATH',
             'echo "node: $(hostname)  job: $SLURM_JOB_ID  cpus: $SLURM_CPUS_PER_TASK"',
             'nvidia-smi --query-gpu=name,memory.total --format=csv || echo "no nvidia-smi"',
             f'{sys.executable} -u -m LaueTools.hardware_benchmark stage2 {sfile}']
    script.write_text('\n'.join(lines) + '\n')
    j = {'jobid': None, 'log': str(log), 'script': str(script), 'settings': str(sfile), 'map': str(work),
         'name': name, 'gpus_per_node': d['gpus'], 'cpus_per_node': d['cpus'], 'out_name': out_name,
         'min_rate': min_rate}
    if dry_run:
        print('dry run, script:', script)
        return j
    res = IB._run(['sbatch', '--parsable', str(script)])
    if res.returncode != 0:
        raise RuntimeError(f'sbatch failed: {res.stderr.strip()}')
    j['jobid'] = res.stdout.strip().split(';')[0]
    return j


# ----------------------------------------------------------------------------------------------------------------------
#  dispatch of stage 2 jobs over the GPU node kinds (one whole-node job at a time per node)
# ----------------------------------------------------------------------------------------------------------------------
# new spot rejection (2026-11-27: LMedS ranking on the GPUs, parallel copy / reading): wall s per .fit file and per
# refit on a 64-cpu node, estimated from a 32-cpu workstation (Cr 31.7 s / 5815 files, Zr 23.9 s / 7159 files) until
# measured on the nodes (then read from the previous results, 'time_lmeds_gpu_s' in spot_rejection.json)
NEW_REJECTION_S_PER_FILE = 0.0025
NEW_REFIT_S_PER_REFIT = 0.0008


def _stage2_history(roots: Sequence[Union[str, Path]], out_name: str) -> 'pd.DataFrame':
    """per (map, material) of the stage 2 jobs <root>/stage2_<out_name>_jobs.json: node kind and step times (s) and
    work (images x grain-clusters, refinements, .fit files, refits)"""
    import glob
    import pandas as pd
    rows = []
    for root in roots:
        for f in glob.glob(f'{root}/stage2_{out_name}_jobs.json'):
            for j in json.loads(Path(f).read_text()):
                rows += _summary_rows(Path(j['map_folder']), j.get('name', 'pairs_refine_v2'), out_name, j.get('kind'))
    return pd.DataFrame(rows)


def _summary_rows(m: Path, name: str, out_name: str, kind: Optional[str]) -> list:
    sf = m / name / out_name / 'summary.json'
    if not sf.is_file():
        return []
    s = json.loads(sf.read_text())
    tm = s.get('timing', {}).get('per_material', {})
    rows = []
    for mat, d in s.get('materials', {}).items():
        pm = tm.get(mat, {})
        sr = d.get('spot_rejection') or {}
        rows.append({'map': str(m), 'kind': kind, 'material': mat, 'images': s.get('images'),
                     'pairs': (s.get('images') or 0) * (d.get('clusters') or 0), 'refinements': d.get('refinements'),
                     'files': sr.get('files', 0), 'refits': sr.get('refits', 0),
                     'segmentation_s': pm.get('segmentation_s') or d.get('time_segmentation_s') or 0,
                     'screening_s': pm.get('screening_s') or d.get('time_screening_s') or 0,
                     'refinement_s': pm.get('refinement_s') or d.get('time_refinement_s') or 0,
                     'rejection_s': pm.get('spot_rejection_s') or d.get('time_spot_rejection_s') or 0,
                     'new_rejection': 'time_lmeds_gpu_s' in sr,
                     'wall_s': (s.get('stage2_wall_min') or s.get('wall_min') or 0) * 60})
    return rows


def plan_stage2_dispatch(maps: Sequence[Union[str, Path]], kinds: Sequence[str] = ('l40s', 'h200'),
                         name: str = 'pairs_refine_v2', ref_out_name: str = 'grain_refinement_v2',
                         roots: Optional[Sequence[Union[str, Path]]] = None, nodes: Optional[Dict[str, int]] = None,
                         spot_rejection: Optional[str] = 'lmeds+rls', margin: float = 3.0,
                         min_limit_min: float = 30, max_limit_min: float = 360) -> 'pd.DataFrame':
    """kind of GPU node of each map, and time limit, for the stage 2 jobs (one whole-node job at a time per node):
    1. predicted wall time of each map on each kind from its previous stage 2 (<map>/<name>/<ref_out_name>/
       summary.json, kind of node from <root>/stage2_<ref_out_name>_jobs.json): each step time measured on the kind
       it ran on, scaled to the other kinds by the speed ratio of the step (sum of times / sum of work of all the
       maps run on each kind, per material: screening per image x grain-cluster, refinement per refinement); the
       spot rejection from the new code constants (NEW_REJECTION_S_PER_FILE, NEW_REFIT_S_PER_REFIT) unless already
       measured with it; the rest (reading, tables, report, .fit files written) as measured;
    2. longest predicted maps first, each on the node that finishes it the earliest (LPT; nodes: {kind: number of
       nodes}, default 1 each).
    Maps without previous summary: predicted from the nb of images (median minutes per image of the others).
    time_limit: margin x predicted + 10 min, within [min_limit_min, max_limit_min].
    Returns the table (map, images, ref_kind, pred_<kind>_min, kind, start_min, end_min, time_limit) in submission
    order, attrs['rates']: the speed ratios used"""
    import numpy as np
    import pandas as pd
    maps = [Path(m) for m in maps]
    roots = roots or sorted({str(m.parents[2]) for m in maps})
    hist = _stage2_history(roots, ref_out_name)
    ref_kind = dict(zip(hist['map'], hist['kind'])) if len(hist) else {}
    # rates (s per unit of work) of each step, kind and material; missing: mean of the other kinds
    work = {'screening_s': 'pairs', 'refinement_s': 'refinements'}
    rates = {}
    for step, w in work.items():
        for mat, g in (hist.groupby('material') if len(hist) else []):
            tot = g.groupby('kind')[[step, w]].sum()
            r = {k: float(tot.loc[k, step] / tot.loc[k, w]) for k in tot.index if tot.loc[k, w] > 0}
            if r:
                rates[(step, mat)] = {k: r.get(k, float(np.mean(list(r.values())))) for k in kinds}

    def scale(step, mat, t, k_from, k_to):
        r = rates.get((step, mat))
        if not r or k_from not in r or k_to not in r or r[k_from] <= 0:
            return t
        return t * r[k_to] / r[k_from]
    rows = []
    for m in maps:
        r = pd.DataFrame(_summary_rows(m, name, ref_out_name, None))
        kf = ref_kind.get(str(m))
        row = {'map': str(m), 'images': int(r['images'].iloc[0]) if len(r) else None, 'ref_kind': kf}
        for k in kinds:
            if not len(r):
                row[f'pred_{k}_min'] = np.nan
                continue
            t = 0.
            for _, x in r.iterrows():
                if not spot_rejection:
                    rej = 0.
                elif x['new_rejection']:
                    rej = x['rejection_s']
                else:
                    rej = x['files'] * NEW_REJECTION_S_PER_FILE + x['refits'] * NEW_REFIT_S_PER_REFIT
                t += (x['segmentation_s'] + scale('screening_s', x['material'], x['screening_s'], kf, k)
                      + scale('refinement_s', x['material'], x['refinement_s'], kf, k) + rej)
            steps = r[['segmentation_s', 'screening_s', 'refinement_s', 'rejection_s']].to_numpy().sum()
            t += max(0., float(r['wall_s'].iloc[0]) - steps)    # reading, tables, report, .fit files written
            row[f'pred_{k}_min'] = t / 60
        rows.append(row)
    plan = pd.DataFrame(rows)
    pc = [f'pred_{k}_min' for k in kinds]
    known = plan.dropna(subset=pc)
    if len(known) and plan[pc].isna().any().any():   # maps without previous result: per image of the others
        per_img = {c: float((known[c] / known['images']).median()) for c in pc}
        for c in pc:
            plan[c] = plan[c].fillna(plan['images'].fillna(known['images'].median()) * per_img[c])
    nodes = nodes or {k: 1 for k in kinds}
    free = {(k, n): 0. for k in kinds for n in range(nodes.get(k, 1))}
    plan['_order'] = -plan[pc].max(axis=1)
    out = []
    for _, x in plan.sort_values('_order').iterrows():
        node = min(free, key=lambda kn: (free[kn] + x[f'pred_{kn[0]}_min'], kinds.index(kn[0])))
        d = float(x[f'pred_{node[0]}_min'])
        out.append({**x.drop('_order').to_dict(), 'kind': node[0], 'node': node[1], 'start_min': round(free[node], 1),
                    'end_min': round(free[node] + d, 1),
                    'time_limit': _hms(min(max_limit_min, max(min_limit_min, margin * d + 10)))})
        free[node] += d
    res = pd.DataFrame(out)
    for c in pc:
        res[c] = res[c].round(1)
    res.attrs['rates'] = {f'{st} {mat}': {k: round(v, 7) for k, v in r.items()} for (st, mat), r in rates.items()}
    return res


def _hms(minutes: float) -> str:
    m = int(-(-minutes // 1))   # ceil
    return f'{m // 60:02d}:{m % 60:02d}:00'


def submit_stage2_tests(jobs_indexing: Union[Sequence[dict], str, Path], min_rate=None,
                        out_name: str = 'grain_refinement_cr0.6', tests: Optional[Sequence[str]] = None,
                        time_limit: str = '04:00:00', check_nodes: bool = True, dry_run: bool = False,
                        jobs_file: Optional[Union[str, Path]] = None) -> List[dict]:
    """stage 2 only (clustering + screening + strain refinement), new settings, on the indexing already done by a
    previous benchmark (jobs of submit_tests(), merged in <map>/hwbench_<test>): one job per test, on one node of
    the kind of the test, results in <map>/hwbench_<test>/<out_name> (previous results kept). tests: names of the
    tests (default: all the tests of jobs_indexing whose indexing is merged). Returns the new stage-2 jobs (appended
    to jobs_file). collect(indexing_parts(jobs_indexing) + new jobs) gives the totals with the new stage 2"""
    if not isinstance(jobs_indexing, (list, tuple)):
        jobs_indexing = json.loads(Path(jobs_indexing).read_text())
    nodes = available_nodes() if check_nodes else {}
    done = {}
    for j in jobs_indexing:
        if j.get('part') != 'stage2' and j['test'] not in done:
            done[j['test']] = j
    new = []
    for t, j in done.items():
        if tests and t not in tests:
            continue
        kind, name = j['kind'], f'hwbench_{t}'
        merged = Path(j['map']) / name / 'run_info.json'
        if not merged.exists() and not dry_run:
            print(f'{t}: skipped, indexing not merged ({merged} missing: run the stage 2 of the first benchmark)')
            continue
        if nodes and not nodes.get(kind):
            print(f'{t}: skipped, no {kind} node in sinfo')
            continue
        cfg = json.loads(Path(j['settings']).read_text()).get('config') if j.get('settings') else None
        cfg = cfg or str(Path(j['map']) / 'configs' / 'indexing.yaml')
        j2 = submit_stage2(cfg, [], name, kind, [], time_limit=time_limit, dry_run=dry_run, min_rate=min_rate,
                           out_name=out_name, merge=False)
        j2.update({'test': t, 'kind': kind, 'nodes': j['nodes'], 'part': 'stage2',
                   'submitted': time.strftime('%Y-%m-%d %H:%M:%S'), 'dry_run': dry_run})
        new.append(j2)
        print(f"{t}: stage 2 ({out_name}, min_rate {min_rate or 'default'}) on one {kind} node: job {j2['jobid']}")
    if not dry_run and new:
        jobs_file = Path(jobs_file) if jobs_file else Path(new[0]['map']) / 'hwbench_stage2_jobs.json'
        old = json.loads(jobs_file.read_text()) if jobs_file.exists() else []
        jobs_file.write_text(json.dumps(old + new, indent=1))
    return new


def local_reference(config: Union[str, Path], label: str, index_min: float, out_name: str,
                    name: str = 'pairs_refine_v2', cpu_s_image: Optional[float] = None) -> dict:
    """reference row for collect() from a stage 2 run outside SLURM (e.g. a GPU workstation) whose summary.json is in
    <map>/<name>/<out_name> (with 'stage2_wall_min'), plus the indexing time index_min of that machine"""
    from LaueTools import indexing_pairs_refine as PR
    import numpy as np
    sf = PR.map_folder(config) / name / out_name / 'summary.json'
    sm = json.loads(sf.read_text()) if sf.exists() else {}
    mats = sm.get('materials', {})
    n = sm.get('images') or 1
    r = {'test': label, 'nodes': 1, 'images': sm.get('images'), 'index_min': index_min, 'cpu s/image': cpu_s_image}
    if mats:
        for key, col in (('time_clustering_s', 'cluster_min'), ('time_screening_s', 'screen_min'),
                         ('time_refinement_s', 'refine_min')):
            r[col] = round(sum(d.get(key, 0) for d in mats.values()) / 60, 1)
        r['segmentation_min'] = r['cluster_min']   # orientation segmentation (grain-clusters)
        r['refine_all_images_min'] = round(r['screen_min'] + r['refine_min'], 1)   # representative UBs on all images
        r['refinements'] = sum(d.get('refinements', 0) for d in mats.values())
        r['stage2_min'] = sm.get('stage2_wall_min', sm.get('wall_min'))
        r['cluster grains/image before'] = round(sum(d.get('points_before', 0) for d in mats.values()) / n, 2)
        r['cluster grains/image after'] = round(sum(d.get('valid_per_image', 0) for d in mats.values()), 2)
        r['distinct grains/image after'] = round(sum(d.get('distinct_per_image', np.nan) for d in mats.values()), 2)
        r['total_min'] = round(index_min + (r['stage2_min'] or 0), 1)
    return r


def indexing_parts(jobs: Union[Sequence[dict], str, Path]) -> List[dict]:
    """the indexing jobs (not stage 2) of a benchmark jobs list or file"""
    if not isinstance(jobs, (list, tuple)):
        jobs = json.loads(Path(jobs).read_text())
    return [j for j in jobs if j.get('part') != 'stage2']


def _sacct(jobid) -> dict:
    from LaueTools import indexing_batch as IB
    res = IB._run(['sacct', '-n', '-X', '-P', '-j', str(jobid), '-o', 'State,Start,End,Elapsed,NodeList'])
    line = res.stdout.strip().splitlines()[0] if res.returncode == 0 and res.stdout.strip() else ''
    keys = ('state', 'start', 'end', 'elapsed', 'node')
    return dict(zip(keys, line.split('|'))) if line else {}


def status(jobs: Union[Sequence[dict], str, Path]) -> 'pd.DataFrame':
    """one row per job: test, part, job id, state (sacct), node, last progress line (indexing) or stage 2 log line"""
    import pandas as pd
    if not isinstance(jobs, (list, tuple)):
        jobs = json.loads(Path(jobs).read_text())
    rows = []
    for j in jobs:
        sa = _sacct(j['jobid']) if j.get('jobid') else {}
        if j.get('part') == 'stage2':
            log = Path(j['log'])
            lines = [x for x in log.read_text(errors='replace').splitlines() if x.strip() and 'it/s' not in x] \
                if log.exists() else []
            last = lines[-1] if lines else ''
        else:
            prog = Path(j['map']) / j['name'] / 'progress.txt'
            last = prog.read_text().strip().splitlines()[-1] if prog.exists() and prog.stat().st_size else ''
        rows.append({'test': j['test'], 'part': j['part'], 'job': j.get('jobid'), 'state': sa.get('state'),
                     'node': sa.get('node'), 'elapsed': sa.get('elapsed'), 'last': last[-110:]})
    return pd.DataFrame(rows)


def collect(jobs: Union[Sequence[dict], str, Path], out_folder: Union[str, Path],
            reference: Optional[dict] = None, title: str = 'pairs_refine hardware benchmark') -> 'pd.DataFrame':
    """table of the tests (one row per test) from the jobs of submit_tests() (list, or the jobs json file):
    index_min (indexing: longest part, run_info), images/s (indexing), cpu s/image, valid grains/image of the
    indexing (>= 15 spots, pixdev <= 1); stage 2 (one node): clustering, screening, refinement (min, sum over the
    materials), stage2_min (merge + all), valid grains/image after the refinement of the grains on all the images;
    total_min = index_min + stage2_min; span_min (sacct: first start -> last end, includes waiting in the queue
    between the stages). reference: optional extra row (e.g. a GPU workstation). Writes hwbench_parts.csv,
    hwbench_tests.csv, hwbench.png and hwbench.pdf in out_folder"""
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from datetime import datetime
    if not isinstance(jobs, (list, tuple)):
        jobs = json.loads(Path(jobs).read_text())
    out_folder = Path(out_folder)
    out_folder.mkdir(parents=True, exist_ok=True)
    parts, s2 = [], {}
    for j in jobs:
        res = Path(j['map']) / j['name']
        sa = _sacct(j['jobid']) if j.get('jobid') else {}
        if j.get('part') == 'stage2':
            sf = res / j.get('out_name', 'grain_refinement') / 'summary.json'
            s2[j['test']] = {'summary': json.loads(sf.read_text()) if sf.exists() else {}, 'sacct': sa}
            continue
        info = json.loads((res / 'run_info.json').read_text()) if (res / 'run_info.json').exists() else {}
        recs = json.loads((res / 'records.json').read_text()) if (res / 'records.json').exists() else []
        valid = [sum(g['nb_indexed'] >= 15 and g['pixdev'] <= 1 for g in r['grains']) for r in recs]
        parts.append({'test': j['test'], 'kind': j['kind'], 'nodes': j['nodes'], 'part': j['part'],
                      'jobid': j.get('jobid'), 'state': sa.get('state'), 'node': sa.get('node'),
                      'start': sa.get('start'), 'end': sa.get('end'), 'images': len(recs),
                      'wall_min': 60 * info['wall_h'] if info.get('wall_h') else np.nan,
                      'processes': info.get('processes'), 'gpus': str(info.get('gpus')),
                      'cpu_s_mean': float(np.mean([r['cpu_s'] for r in recs])) if recs else np.nan,
                      'valid_grains_per_image': float(np.mean(valid)) if valid else np.nan,
                      'errors': sum(bool(r.get('error')) for r in recs)})
    dp = pd.DataFrame(parts)
    dp.to_csv(out_folder / 'hwbench_parts.csv', index=False)

    def tparse(x):
        try:
            return datetime.fromisoformat(x)
        except (TypeError, ValueError):
            return None
    rows = []
    for t, g in dp.groupby('test', sort=False):
        wmax = g['wall_min'].max()
        n = int(g['images'].sum())
        row = {'test': t, 'nodes': int(g['nodes'].iloc[0]), 'parts done': int(g['wall_min'].notna().sum()),
               'images': n, 'index_min': round(wmax, 1),
               'images/s': round(n / (60 * wmax), 2) if wmax and wmax > 0 else np.nan,
               'processes/node': g['processes'].iloc[0],
               'cpu s/image': round(float(np.average(g['cpu_s_mean'], weights=g['images'])) if n else np.nan, 1),
               'grains/image index': round(float(np.average(g['valid_grains_per_image'], weights=g['images']))
                                           if n else np.nan, 2), 'errors': int(g['errors'].sum())}
        st = s2.get(t, {})
        sm = st.get('summary', {})
        mats = sm.get('materials', {})
        for key, col in (('time_clustering_s', 'cluster_min'), ('time_screening_s', 'screen_min'),
                         ('time_refinement_s', 'refine_min')):
            row[col] = round(sum(d.get(key, 0) for d in mats.values()) / 60, 1) if mats else np.nan
        row['segmentation_min'] = row['cluster_min']   # orientation segmentation (grain-clusters)
        row['refine_all_images_min'] = round(row['screen_min'] + row['refine_min'], 1) if mats else np.nan
        row['refinements'] = sum(d.get('refinements', 0) for d in mats.values()) if mats else np.nan
        row['stage2_min'] = sm.get('stage2_wall_min', np.nan)
        nimg = max(1, sm.get('images', 1))
        row['cluster grains/image before'] = (round(sum(d.get('points_before', 0) for d in mats.values()) / nimg, 2)
                                              if mats else np.nan)
        row['cluster grains/image after'] = (round(sum(d.get('valid_per_image', 0) for d in mats.values()), 2)
                                             if mats else np.nan)
        # distinct grains: same grain reached from two grain-clusters counted once (needs the grain report)
        row['distinct grains/image after'] = (round(sum(d.get('distinct_per_image', np.nan) for d in mats.values()), 2)
                                              if mats else np.nan)
        row['total_min'] = round(wmax + row['stage2_min'], 1) if np.isfinite(row['stage2_min']) else np.nan
        starts = [tparse(x) for x in g['start']]
        end = tparse(st.get('sacct', {}).get('end')) or max([tparse(x) for x in g['end'] if tparse(x)], default=None)
        row['span_min'] = (round((end - min(starts)).total_seconds() / 60, 1)
                           if end and starts and all(starts) else np.nan)
        rows.append(row)
    for ref in ([reference] if isinstance(reference, dict) else list(reference or [])):
        r = dict(ref)
        if 'images/s' not in r and r.get('index_min'):
            r['images/s'] = round(r['images'] / (60 * r['index_min']), 2)
        rows.append(r)
    dt = pd.DataFrame(rows)
    dt.to_csv(out_folder / 'hwbench_tests.csv', index=False)
    fig, axs = plt.subplots(1, 2, figsize=(14, 1.4 + 0.45 * max(4, len(dt))))
    y = np.arange(len(dt))
    left = np.zeros(len(dt))
    for col, lab, c in (('index_min', 'indexing (Cr 3 + Zr 5)', '#4C72B0'), ('cluster_min', 'orientation segmentation', '#8172B2'),
                        ('screen_min', 'all images: screening', '#CCB974'), ('refine_min', 'all images: refinement', '#55A868')):
        v = pd.to_numeric(dt.get(col, pd.Series(np.nan, index=dt.index)), errors='coerce').fillna(0).to_numpy()
        axs[0].barh(y, v, left=left, color=c, label=lab)
        left += v
    for k, v in enumerate(left):
        axs[0].text(v, k, f' {v:.0f} min', va='center', fontsize=8)
    axs[0].set_yticks(y, dt['test'])
    axs[0].set_xlabel('wall time (min): indexing (longest part) + stage 2 (one node)')
    axs[0].set_xlim(0, 1.18 * max(left.max(), 1))
    axs[0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.32), ncol=4, frameon=False)
    axs[1].barh(y, pd.to_numeric(dt['images/s'], errors='coerce'), color='#4C72B0')
    axs[1].set_yticks(y, dt['test'])
    axs[1].set_xlabel('indexing images / s')
    fig.suptitle(f'{title}: {int(dt["images"].max()) if len(dt) else 0} images', fontsize=11)
    fig.tight_layout()
    fig.savefig(out_folder / 'hwbench.png', dpi=110)
    with PdfPages(out_folder / 'hwbench.pdf') as pp:
        f2, ax = plt.subplots(figsize=(16, 0.8 + 0.35 * (len(dt) + 2)))
        ax.axis('off')
        tb = ax.table(cellText=dt.astype(str).values, colLabels=dt.columns, loc='upper center', cellLoc='center')
        tb.auto_set_font_size(False)
        tb.set_fontsize(6.5)
        tb.auto_set_column_width(list(range(len(dt.columns))))
        ax.set_title(title, fontsize=10)
        pp.savefig(f2)
        pp.savefig(fig)
        plt.close(f2)
    plt.close(fig)
    return dt

if __name__ == '__main__':   # python -m LaueTools.hardware_benchmark stage2 settings.json
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == 'stage2':
        stage2(sys.argv[2])
