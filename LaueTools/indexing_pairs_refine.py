# -*- coding: utf-8 -*-
"""
Indexation of whole maps with the 'pairs, then refine' strategy (best of the hklclassifier benchmark on a Cr/Zr map,
see indexing_benchmark.py and notebooks/3_indexing/x08*_hklclassifier_benchmark*.ipynb):

1. hkl predictions of all the spots of all the images by one classifier per material (2D CNN on the GPU, or
   LaueNN-GPU), in the main process;
2. per image (one process per image) and per material of the sequence (Cr then Zr): orientations from pairs of
   spots of predicted hkl (indexing_benchmark.pair_candidates), refined by the indexing sequence (usepreviousUB +
   skipindexing), then spots set A steps (proposed by the same classifier) for the grains the pairs missed.

Results in <map folder>/<name> (default name 'pairs_refine'): fitfiles_<material>/*.fit, allresults_<name>.pickle (in
fitfiles_<last material>), records.json (per image: cpu time, grains), progress.txt; and the configuration
configs/indexing_<name>.yaml of the postprocessing notebooks (02_postprocess_maps ...). A job stopped by its time
limit is resumed by the next one (resume=True: images already done are kept).

As a SLURM job on a GPU node:  submit_map(config, models, gres='gpu:1') (python -m LaueTools.indexing_pairs_refine
settings.json); notebook notebooks/3_indexing/x09_index_maps_pairs_refine_gpu.ipynb.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np

from LaueTools import indexing_benchmark as BM
from LaueTools.indexing_benchmark import SEQUENCE

_STATE = None


def _init(state):
    global _STATE
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    _STATE = state
    if state.get('folder'):   # .fit files can be deleted (replaced) only in the results folder of this run
        os.environ['LAUETOOLS_FIT_DELETE_ROOTS'] = str(Path(state['folder']).resolve())
    if state.get('mr_device', 'cpu') != 'cpu':   # several GPUs (e.g. 2 x H200, 4 x L40S): workers spread over them
        try:
            import multiprocessing as mp
            import torch
            n = torch.cuda.device_count()
            ident = mp.current_process()._identity
            if n > 1 and ident:
                torch.cuda.set_device((ident[0] - 1) % n)
        except Exception:
            pass
    if state.get('mr_device'):   # matching rates of the set A steps on the GPU
        from LaueTools import indexingAnglesLUT as IAL
        IAL.set_matching_rate_device(state['mr_device'])


def _worker(task):
    corfile, preds = task
    if _STATE.get('predict_in_worker'):   # cpu-only node: predictions of this image in this process
        import torch
        torch.set_num_threads(1)
        preds = {}
        for m, model in _STATE['models'].items():
            try:
                preds[m] = BM.predict_files(model, [corfile], _STATE['icfg'], device='cpu',
                                            verbose=False)[Path(corfile).name]
            except Exception as exc:
                print(f'{Path(corfile).name}: {m} prediction failed ({type(exc).__name__}: {exc})', flush=True)
    res, rec = BM.pairs_refine_image(corfile, preds, _STATE)
    if rec['error'] and 'cuda' in rec['error'].lower() and not _STATE.get('gpu_failed'):
        # a CUDA error (e.g. cudaErrorUnknown seen on a shared GPU) leaves the CUDA context of this process unusable:
        # this worker goes on with the set A steps and matching rates on the cpus, and the image is redone
        print(f'{Path(corfile).name}: {rec["error"][:80]} -> this worker continues on the cpus', flush=True)
        _STATE['gpu_failed'] = True
        _STATE['fallback'] = {m: {**d, 'proposal device': 'cpu'} for m, d in (_STATE.get('fallback') or {}).items()}
        from LaueTools import indexingAnglesLUT as IAL
        IAL.set_matching_rate_device('cpu')
        res, rec = BM.pairs_refine_image(corfile, preds, _STATE)
    return res, rec


def map_folder(config: Union[str, Path]) -> Path:
    """<map folder> of <map folder>/configs/indexing.yaml"""
    p = Path(config).resolve()
    return p.parent.parent if p.parent.name == 'configs' else p.parent


def gpu_info():
    """names and memories (GiB) of the CUDA GPUs seen by torch; ([], []) without torch"""
    try:
        import torch
        n = torch.cuda.device_count()
        return ([torch.cuda.get_device_name(k) for k in range(n)],
                [torch.cuda.get_device_properties(k).total_memory / 2 ** 30 for k in range(n)])
    except ImportError:
        return [], []


def index_map(config: Union[str, Path], models: Dict[str, str], name: str = 'pairs_refine',
              sequence: Sequence = SEQUENCE, nb_cpus: Optional[int] = None, max_gpu_workers: Optional[int] = None,
              nspots: int = 300, fallback: bool = True, resume: bool = True, image_range=None,
              checkpoint_every: int = 500, pairs: Optional[dict] = None, cap_per_material: bool = False,
              mr_gpu: bool = True, verbose: bool = True) -> Path:
    """index the map of config (configs/indexing.yaml of the map) with 'pairs, then refine'.
    models: {material: classifier model file} (2D CNN .pt or LaueNN-GPU .lauenngpu.pt); sequence: ((material, nb of
    grains), ...) in the order of indexing; fallback: set A steps for the grains the pairs missed (False: pairs only);
    pairs: parameters of indexing_benchmark.pair_candidates(); image_range: (first, last) or None (all .cor files);
    cap_per_material: at most n grains of each (material, n) of sequence (False: the set A step of a material looks
    for 1 more grain even when its pairs gave n grains, see indexing_benchmark.pairs_refine_config());
    mr_gpu: with a GPU, matching rates of the candidate matrices of the set A steps on the GPU (matchingrate_gpu: same
    figures as the cpu, see indexingAnglesLUT.set_matching_rate_device()).
    Returns the results folder"""
    from LaueTools import indexing_batch as IB
    t_start = time.time()
    cfg = IB.load_config(config)
    work = map_folder(config)
    out = work / name
    if 'RAW_DATA' in out.parts:
        raise PermissionError('results are written in PROCESSED_DATA, never in RAW_DATA')
    out.mkdir(parents=True, exist_ok=True)
    from LaueTools import indexing_batch as _IB
    _IB.protect_fit_files(out)   # .fit files of previous analyses (e.g. <map>/fitfiles_*) are never deleted
    gpus, mem = gpu_info()
    dev = 'cuda' if gpus else 'cpu'   # no GPU (e.g. magnifix3 cpu nodes): predictions on the cpus, in the workers
    nb_cpus = nb_cpus or IB.available_cpus()
    # GPU memory per worker (CUDA context + models of the set A steps): ~0.75 GB per 2D CNN model
    n_models = max(1, len(models))
    max_gpu_workers = max_gpu_workers or (int(64 * min(mem) / 48 / n_models) * len(mem) if mem else nb_cpus)
    nproc = min(nb_cpus, max_gpu_workers) if (fallback and gpus) else nb_cpus
    files = [str(f) for f in IB.select_corfiles(cfg, image_range)]
    print(f'{time.strftime("%H:%M:%S")} {cfg.get("name")}: {len(files)} images, GPUs {gpus}, {nb_cpus} cpus '
          f'({nproc} processes), results in {out}', flush=True)
    print('models:', models, '| sequence:', list(sequence), flush=True)
    # resume
    part_res, part_rec = out / 'allresults_partial.pickle', out / 'records_partial.json'
    allresults, records = [], []
    if resume and part_res.exists() and part_rec.exists():
        with open(part_res, 'rb') as f:
            allresults = pickle.load(f)
        records = json.loads(part_rec.read_text())
        print(f'resumed: {len(records)} images already done', flush=True)
    done = {r['file'] for r in records}
    todo = [f for f in files if f not in done]
    # 1. predictions (GPU: all images in this process; cpu only: in the workers, image by image)
    preds = {}
    for m, model in (models.items() if gpus else ()):
        t0 = time.time()
        preds[m] = BM.predict_files(model, todo, cfg, device=dev) if todo else {}
        print(f'{time.strftime("%H:%M:%S")} {m} predictions of {len(todo)} images in {time.time() - t0:.0f} s',
              flush=True)
    # 2. pairs, then refine
    fb = {m: BM.setA_step(models[m], dev) for m in models} if fallback else None
    state = {'icfg': cfg, 'fallback': fb, 'sequence': [tuple(x) for x in sequence], 'nspots': int(nspots),
             'folder': str(out), 'pairs': dict(pairs or {}), 'models': dict(models), 'predict_in_worker': not gpus,
             'cap_per_material': bool(cap_per_material), 'mr_device': 'cuda' if (gpus and mr_gpu) else 'cpu'}
    tasks = [(f, {m: p[Path(f).name] for m, p in preds.items() if Path(f).name in p}) for f in todo]
    prog = BM.Progress(name, len(tasks), out, verbose)

    def checkpoint():
        with open(str(part_res) + '.tmp', 'wb') as f:
            pickle.dump(allresults, f)
        os.replace(str(part_res) + '.tmp', part_res)
        part_rec.write_text(json.dumps(records, default=str))

    if tasks:
        with BM._mp_context().Pool(processes=max(1, min(nproc, len(tasks))), initializer=_init,
                                   initargs=(state,)) as pool:
            for k, (res, rec) in enumerate(pool.imap_unordered(_worker, tasks, chunksize=1)):
                records.append(rec)
                if res is not None:
                    allresults.append(res)
                prog.update(Path(rec['file']).name, len(rec['grains']), rec['cpu_s'], rec['error'])
                if (k + 1) % checkpoint_every == 0:
                    checkpoint()
        checkpoint()
    (out / 'records.json').write_text(json.dumps(records, default=str))
    # 3. results for the postprocessing: allresults pickle and configuration
    last = sequence[-1][0]
    cfg2 = BM.strategy_config(cfg, fb or {}, sequence)
    cfg2['sequence']['folders_root'] = str(out)
    cfg2['output']['fit_folder'] = str(out / f'fitfiles_{last}')
    cfg2['output']['results_folder'] = str(out / f'fitfiles_{last}')
    cfg2['output']['results_stamp'] = name
    newcfg = work / 'configs' / f'indexing_{name}.yaml'
    try:
        cfg2 = IB.save_config(cfg2, newcfg, overwrite=True)
    except Exception as exc:   # the results are kept anyway
        print(f'configuration not written ({type(exc).__name__}: {exc})', flush=True)
    params = IB.params_from_config(cfg2, build_LUT=False)
    summary = IB.summarize_results(allresults, cfg['scan']['mapdims'])
    IB.save_allresults(cfg2, params, allresults, summary, filepath=out / f'fitfiles_{last}' / f'allresults_{name}.pickle',
                       overwrite=True, nb_cpus=nproc)
    errors = sum(1 for r in records if r['error'])
    grains = np.mean([len(r['grains']) for r in records]) if records else 0
    info = {'map': cfg.get('name'), 'images': len(records), 'errors': errors, 'grains_per_image': float(grains),
            'median_cpu_s': float(np.median([r['cpu_s'] for r in records])) if records else None,
            'wall_h': (time.time() - t_start) / 3600, 'gpus': gpus, 'nb_cpus': nb_cpus, 'processes': nproc,
            'models': models, 'sequence': list(sequence), 'cap_per_material': bool(cap_per_material),
            'mr_gpu': bool(gpus and mr_gpu), 'config': str(newcfg), 'date': time.strftime('%Y-%m-%d %H:%M')}
    (out / 'run_info.json').write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps(info, indent=1, default=str), flush=True)
    print('PAIRS REFINE DONE', flush=True)
    return out


# --------------------------------------------------------------------------------------
#  SLURM jobs (one per map)
# --------------------------------------------------------------------------------------
def submit_map(config: Union[str, Path], models: Dict[str, str], partition: str = 'magnifix', gres: str = 'gpu:1',
               cpus: int = 32, mem: str = '0', time_limit: str = '12:00:00', name: str = 'pairs_refine',
               dry_run: bool = False, **settings) -> dict:
    """sbatch job running index_map(config, models, name, **settings) on a GPU node. gres 'gpu:1': any GPU of the
    partition (H200 or L40S on magnifix), 'gpu:nvidia_h200:1' / 'gpu:nvidia_l40s:1': that type; gres None: no GPU
    (cpus=192: a whole magnifix cpu node frcrg-hpc8-*, predictions on the cpus). mem '0': all the
    memory of the node allotted to the job ('64G' ... to share the node). Job files in <map>/<name>_jobs/"""
    from LaueTools import indexing_batch as IB
    from LaueTools.scripts import workflowlauncher as WL
    work = map_folder(config)
    if 'RAW_DATA' in work.parts:
        raise PermissionError('config: the one of the PROCESSED_DATA folder of the map, never RAW_DATA')
    jobs = work / f'{name}_jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    cfgfile, script, log = jobs / f'{stamp}.json', jobs / f'{stamp}.slurm', jobs / f'{stamp}.log'
    cfgfile.write_text(json.dumps(dict(config=str(config), models=models, name=name, **settings), indent=1,
                                  default=list))
    jobname = f'pr_{work.parent.name}'[:40]
    lines = ['#!/bin/bash', f'#SBATCH --job-name={jobname}', f'#SBATCH --partition={partition}',
             *([f'#SBATCH --gres={gres}'] if gres else []), '#SBATCH --nodes=1', '#SBATCH --ntasks=1', f'#SBATCH --cpus-per-task={cpus}',
             f'#SBATCH --mem={mem}', f'#SBATCH --time={time_limit}', f'#SBATCH --output={log}',
             'export OMP_NUM_THREADS=1', f'export PYTHONPATH={WL.LAUETOOLS_PARENT_FOLDER}:$PYTHONPATH',
             'echo "node: $(hostname)  job: $SLURM_JOB_ID  cpus: $SLURM_CPUS_PER_TASK"',
             'nvidia-smi --query-gpu=name,memory.total --format=csv || echo "no nvidia-smi"',
             f'{sys.executable} -u -m LaueTools.indexing_pairs_refine {cfgfile}']
    script.write_text('\n'.join(lines) + '\n')
    if dry_run:
        print('dry run, script:', script)
        return {'jobid': None, 'log': str(log), 'script': str(script), 'settings': str(cfgfile), 'map': str(work)}
    res = IB._run(['sbatch', '--parsable', str(script)])
    if res.returncode != 0:
        raise RuntimeError(f'sbatch failed: {res.stderr.strip()}')
    jobid = res.stdout.strip().split(';')[0]
    print(f'{work.relative_to(work.parents[2]) if len(work.parents) > 2 else work}: job {jobid} ({gres or "no GPU"}, {cpus} cpus, '
          f'{time_limit}), log {log}')
    return {'jobid': jobid, 'log': str(log), 'script': str(script), 'settings': str(cfgfile), 'map': str(work)}


def status(jobs: Sequence[dict], name: str = 'pairs_refine') -> 'pd.DataFrame':
    """one row per job: map, job state (squeue / sacct), last progress line, run_info when done"""
    import pandas as pd
    from LaueTools import indexing_batch as IB
    rows = []
    for j in jobs:
        st = ''
        if j.get('jobid'):
            st = IB._run(['squeue', '-h', '-j', str(j['jobid']), '-o', '%T %M %N']).stdout.strip()
            if not st:
                st = IB._run(['sacct', '-n', '-X', '-j', str(j['jobid']), '-o', 'State,Elapsed,NodeList']).stdout.strip()
        out = Path(j['map']) / name
        prog = out / 'progress.txt'
        last = prog.read_text().strip().splitlines()[-1] if prog.exists() and prog.stat().st_size else ''
        info = json.loads((out / 'run_info.json').read_text()) if (out / 'run_info.json').exists() else {}
        rows.append({'map': Path(j['map']).parent.name + '/' + Path(j['map']).name, 'job': j.get('jobid'),
                     'state': st, 'progress': last[-110:], 'grains/image': info.get('grains_per_image'),
                     'wall_h': info.get('wall_h')})
    return pd.DataFrame(rows)


if __name__ == '__main__':   # python -m LaueTools.indexing_pairs_refine settings.json  (job of submit_map())
    index_map(**json.loads(Path(sys.argv[1]).read_text()))
