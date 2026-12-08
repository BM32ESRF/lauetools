# -*- coding: utf-8 -*-
r"""
Indexing advisor: recommends an indexing method, its main parameters, the notebooks to run and the computing resource
from a few answers about the sample and the measurement (for new users). The rules and the costs are those of the
reference manual, chapter "Cost of the indexing methods and how to choose one"; the times are orders of magnitude
(one CPU core: 0.7 ms + 20 ns x N_th x N per matching rate, ~0.5 s per grain refinement), not promises.

    from LaueTools import indexing_advisor as ADV
    adv = ADV.advise(['Zr', 'Cr'], grains_per_image=6, grain_size=0.5, nb_points=14641, exposure='normal',
                     resources=['local', 'jupyter-slurm', 'magnifix', 'magnifix-h200'], classifier_models=['Zr', 'Cr'])
    print(adv)                    # method, steps, parameters, resource, times, warnings
    print(adv.config_yaml())      # changes of configs/indexing.yaml (keys of indexing_batch.DEFAULT_CONFIG)
    ADV.widget()                  # form in a notebook (ipywidgets)
    print(ADV.format_detection(ADV.detect_resources()))     # test of this computer (or: lauetools-advisor resources)
    adv = ADV.advise('Cu', grains_per_image=2, nb_points=2000, detect=True)   # resources of this computer
    python -m LaueTools.indexing_advisor            # questions in the terminal (or: lauetools-advisor)

Questions (arguments of advise()):
    materials          keys of the materials (dict_LaueTools / materials.yaml), e.g. ['Cu'] or ['Zr', 'Cr']
    substrate          key of a single-crystal substrate seen in every image (or None)
    grains_per_image   grains (all phases) in one image: int, or None if unknown
    grains_in_map      distinct grains (orientations) in the whole map: int, or None if unknown
    grain_size         'single_crystal', or grain diameter in map steps (e.g. 0.3: several grains per image,
                       1: about one step, 10: large grains), or None if unknown
    nb_points          images of the map (1: one image)
    exposure           'normal', 'low' (weak spots, few per grain) or 'very_low' (a few tens of spots per image)
    spots_per_image    spots per image after the peak search (None: estimated)
    resources          names of RESOURCES the user can use (default: those of the profile, or of the test)
    profile            who runs the analysis (PROFILES): 'A' home laboratory (own cpus / GPU), 'B' external user on
                       ESRF resources (jupyter-slurm session, VISA / docker instance, partition nice), 'C' BM32 staff
                       (+ the shared GPU workstation, magnifix cpu nodes, H200 / L40S GPU nodes)
    detect             True: test of this computer (detect_resources): profile guessed, cpus usable, GPU usable by
                       torch, SLURM partitions allowed, speed of one core
    classifier_models  materials for which a trained hklclassifier model (.pt) exists
    twins              twins, variants or pseudo-symmetric orientations are expected
    detector, exposure_time   CCDLabel and s per image: used to find similar previous analyses

Records of previous analyses (the database of the advisor): LaueTools/advisor_records.yaml (reference records,
anonymized), the files of LAUETOOLS_ADVISOR_DB (shared by a team), ~/.lauetools/advisor_records.yaml (personal).
A record of the same materials with grains per image within a factor 2 comes before the rules: a method that worked is
proposed again with its parameters, a failed one is avoided, its measured spots and time per image replace the
estimates. Fields: RECORD_FIELDS.
    rec = ADV.record_from_map('configs/indexing.yaml', outcome='good', description='Cu polycrystal', nb_cpus=64)
    ADV.add_record(rec)                                   # after checking it (no names, no dates, no paths)
    ADV.add_material('Ti', ADV.measure_material('Ti'))    # candidates per pair of a new material
    ADV.records_table(['Zr'])
    ADV.apply_to_config(adv, 'configs/indexing.yaml')     # new file indexing_advised.yaml
Lauetools project
"""
import argparse
import inspect
import math
import os
from typing import Dict, List, Optional, Sequence, Union

# ----------------------------------------------------------------------------------------------------------------------
#  resources
# ----------------------------------------------------------------------------------------------------------------------
# Host name of the shared GPU workstation of the beamline (resource 'workstation', profile C). Internal host names are
# not written in the code, the notebooks or the documentation: give it at start, by LAUETOOLS_WORKSTATION, by
# set_workstation('name'), by the setting WORKSTATION of the notebook or by --workstation NAME. '': none (the resource
# stays usable by its generic name, but this computer is never recognised as the workstation).
WORKSTATION = os.environ.get('LAUETOOLS_WORKSTATION', '').strip()


def set_workstation(name: Optional[str]) -> str:
    """host name of the shared GPU workstation of the beamline ('' or None: none); returns it"""
    global WORKSTATION
    WORKSTATION = (name or '').strip()
    _DETECTION.clear()       # the detection of this computer depends on it
    return WORKSTATION


def _is_workstation(hostname: Optional[str] = None) -> bool:
    """True if hostname (default: this computer) is the shared workstation WORKSTATION (short names compared)"""
    if not WORKSTATION:
        return False
    if hostname is None:
        import socket
        hostname = socket.gethostname()
    return hostname.split('.')[0].lower() == WORKSTATION.split('.')[0].lower()


def _resource_name(r: str) -> str:
    """resource name given by a user: the host name of the workstation means 'workstation'"""
    return 'workstation' if WORKSTATION and _is_workstation(str(r)) else r


# cpus: cpus used by one job (or by the notebook); gpu: a CUDA GPU is available; slurm: job submitted by SLURM
RESOURCES = {
    'local': dict(cpus=None, gpu=False, slurm=False,
                  desc='this computer (multiprocessing in the notebook; cpus: all - 1)'),
    'local_gpu': dict(cpus=None, gpu=True, slurm=False, desc='this computer, with a CUDA GPU'),
    'workstation': dict(cpus=32, gpu=True, slurm=False,
                        desc='shared GPU workstation of the beamline (WORKSTATION; A6000, 144 cpus): ask colleagues '
                             'before long runs; 32 cpus'),
    'jupyter-slurm': dict(cpus=None, gpu=False, slurm=False,
                          desc='ESRF jupyter-slurm session: the notebooks submit SLURM jobs (EXECUTION = "slurm")'),
    'magnifix': dict(cpus=192, gpu=False, slurm=True, desc='SLURM partition magnifix, 1 cpu node (192 cpus)'),
    'magnifix2': dict(cpus=384, gpu=False, slurm=True, desc='magnifix, 2 cpu nodes'),
    'magnifix3': dict(cpus=576, gpu=False, slurm=True, desc='magnifix, 3 cpu nodes'),
    'magnifix-h200': dict(cpus=32, gpu=True, slurm=True, desc='magnifix GPU node, 1 x H200 + 32 cpus per job'),
    'magnifix-l40s': dict(cpus=16, gpu=True, slurm=True, desc='magnifix GPU node, 1 x L40S + 16 cpus per job'),
    'hpc6': dict(cpus=96, gpu=False, slurm=True, desc='SLURM partition nice, hpc6 node (96 cpus)'),
    'hpc7': dict(cpus=96, gpu=False, slurm=True, desc='SLURM partition nice, hpc7 node (96 cpus)'),
    'hpc8': dict(cpus=96, gpu=False, slurm=True, desc='SLURM partition nice, hpc8 node (96 cpus)'),
    'nice': dict(cpus=96, gpu=False, slurm=True, desc='SLURM partition nice, any node (96 cpus)'),
}
EFFICIENCY = 0.8           # parallel efficiency of the multiprocessing
OMEGA_DEG2 = 6000.         # solid angle of the detector in the (2theta, chi) plane (deg2), for the chance level
# thresholds of the rules (reference manual, chapter 38). A section 'rules:' of a records file changes them (the
# later files of db_paths() win): the advice can be tuned without changing this code
METHODS = {'known_ub': 'known UB matrix (single crystal)', 'neighbours': 'seeds + neighbours',
           'subset_then_cluster': 'subset from scratch, then grain-cluster refinement',
           'pairs_refine': 'pairs, then refine (2D CNN)', 'hklclassifier': 'angular LUT, set A from the hklclassifier',
           'zones+triplets': 'angular LUT, set A from zones + triplets',
           'lut_intense': 'angular LUT, set A = most intense spots'}
PER_IMAGE_METHODS = ('lut_intense', 'zones+triplets', 'hklclassifier', 'pairs_refine')
RESOURCE_PARTITION = {'magnifix': 'magnifix', 'magnifix2': 'magnifix', 'magnifix3': 'magnifix',
                      'magnifix-h200': 'magnifix', 'magnifix-l40s': 'magnifix', 'hpc6': 'nice', 'hpc7': 'nice',
                      'hpc8': 'nice', 'nice': 'nice'}
RULES = {
    'crowded_grains_per_image': 3,     # more grains per image: crowded (set A providers, pairs then refine)
    'crowded_spots_per_image': 500,    # more spots per image: crowded
    'large_L3': 50,                    # candidates per pair (nlutmax 3) above: costly cell (nlutmax 3, GPU, classifier)
    'big_grain_steps': 3,              # grain diameter (map steps) from which seeds + neighbours pay off
    'distinct_orientations_ratio': 0.1,   # grains of the map / images below: seeds + neighbours
    'record_max_score': 0.7,           # similar record: |log2 grains-per-image ratio| (+ detector, exposure) below
    'fit_time_s': 0.6,                 # cpu s per grain and image of the grain-cluster refinement
    'local_max_wall_s': 1800,          # this computer if the map takes less (else SLURM when available)
    'slurm_chunk_s': 12 * 3600,        # one job array chunk per this wall time
    'max_wall_s': 12 * 3600,           # time budget of a map: a cheaper workflow is proposed beyond
}

# candidates per pair of spots L(nlutmax 3), L(4) at 0.5 deg (reference manual, measured); other materials by class
KNOWN_L = {'Cu': (5, 12), 'Al2O3': (10, 60), 'Zr': (430, 1600)}
CLASS_L = {'small': (5, 12), 'medium': (10, 60), 'large': (430, 1600), 'very_large': (3000, 10000)}
NOTEBOOKS = {
    'quickstart': 'notebooks/0_quickstart/laue_maps_quickstart.ipynb',
    'peaksearch': 'notebooks/2_peaksearch/peaksearch_map.ipynb',
    'grainimaging': 'notebooks/1_optional_mosaicgrainimaging/mosaic_grainimaging.ipynb',
    '1': 'notebooks/3_indexing/01_index_refine.ipynb',
    '1b': 'notebooks/3_indexing/01b_index_refine_substrate.ipynb',
    '1c': 'notebooks/3_indexing/01c_index_refine_multimaterials.ipynb',
    '1d': 'notebooks/3_indexing/01d_index_refine_neighbours.ipynb',
    '2': 'notebooks/3_indexing/02_postprocess_maps.ipynb',
    '3': 'notebooks/3_indexing/03_segmentation_grains.ipynb',
    '11': 'notebooks/3_indexing/x11_rerun_stage2_maps.ipynb',
    '12': 'notebooks/3_indexing/x12_unknown_cell_four_spots.ipynb',
    '14': 'notebooks/3_indexing/x14_multigrain_map.ipynb',
}


# ----------------------------------------------------------------------------------------------------------------------
#  materials
# ----------------------------------------------------------------------------------------------------------------------
def material_profile(key: str, dictmaterials=None, simulate: bool = True, e_max: float = 19.,
                     db: Optional[dict] = None) -> dict:
    """cost class of a material: lattice, extinction, candidates per pair L3, L4 (measured for Cu, Al2O3, Zr, else
    estimated from the class: cubic 'small', extinction rules 'medium', no extinction 'large', cell > 10 A
    'very_large'), N_th: spots of one grain on the detector up to e_max (simulated, None if not possible)"""
    from LaueTools import dict_LaueTools as DictLT
    dm = dictmaterials or DictLT.dict_Materials
    if key not in dm:
        raise KeyError(f"material '{key}' unknown: add it with lauetools-add-material or in materials.yaml")
    lat, ext = dm[key][1], dm[key][2]
    a, b, c, alpha, beta, gamma = [float(x) for x in lat]
    cubic = abs(a - b) < 1e-6 and abs(a - c) < 1e-6 and all(abs(x - 90.) < 1e-6 for x in (alpha, beta, gamma))
    if max(a, b, c) > 10.:
        cls = 'very_large'
    elif cubic:
        cls = 'small'
    elif str(ext).lower() not in ('no', 'none', ''):
        cls = 'medium'
    else:
        cls = 'large'
    L3, L4 = KNOWN_L.get(key, CLASS_L[cls])
    if key in KNOWN_L:
        cls = 'small' if L3 <= 20 else 'large'
    nth = _simulated_nb_spots(key, dm, e_max) if simulate else None
    if nth is None:
        nth = {'small': 60, 'medium': 220, 'large': 250, 'very_large': 2500}[cls]
    source = 'measured' if key in KNOWN_L else 'estimated from the class'
    rec = ((db if db is not None else load_db()).get('materials') or {}).get(key)
    if rec:                                   # measured values of the records (measure_material, add_material)
        L3, L4 = rec.get('L3', L3), rec.get('L4', L4)
        if rec.get('N_th') and not simulate:
            nth = rec['N_th'] * (e_max / float(rec.get('e_max', e_max))) ** 2
        source = 'records'
    if L3 is not None and key not in KNOWN_L and rec and 'L3' in rec:
        cls = 'very_large' if cls == 'very_large' else ('small' if L3 <= 20 else 'large' if L3 > 50 else 'medium')
    return {'key': key, 'lattice': [a, b, c, alpha, beta, gamma], 'extinction': ext, 'cubic': cubic, 'class': cls,
            'L3': L3, 'L4': L4, 'N_th': int(nth), 'L_source': source}


def _simulated_nb_spots(key, dm, e_max) -> Optional[float]:
    """mean nb of spots of one grain on a 2D detector at 77 mm (top reflection), 3 random orientations"""
    try:
        import numpy as np
        from scipy.spatial.transform import Rotation
        from LaueTools import CrystalParameters as CP
        from LaueTools import lauecore as LAUE
        n = []
        for seed in range(3):
            g = CP.Prepare_Grain(key, Rotation.random(random_state=seed).as_matrix(), dictmaterials=dm)
            tth = LAUE.SimulateLaue_full_np(g, 5, e_max, [77., 1000., 1000., 0., 0.], kf_direction='Z>0',
                                            removeharmonics=1, pixelsize=0.0734, dim=(2018, 2016),
                                            detectordiameter=165 * 1.75, dictmaterials=dm)[0]
            n.append(len(tth))
        return float(np.mean(n))
    except Exception:
        return None


# ----------------------------------------------------------------------------------------------------------------------
#  cost model (one CPU core, seconds per image)
# ----------------------------------------------------------------------------------------------------------------------
def t_matching_rate(n_th: float, n_spots: float) -> float:
    return 0.7e-3 + 20e-9 * n_th * n_spots


def time_per_image(method: str, prof: dict, g: float, n_spots: float, set_b: int = 25, nlutmax: int = 3,
                   gpu: bool = False) -> float:
    """CPU seconds per image of one material with g grains (order of magnitude: within a factor 3 of the measured
    times of a Cr/Zr map, 6 grains per image: LUT n=3 135 s, classifier set A 31-99 s, pairs then refine 5 s)"""
    tmr = t_matching_rate(prof['N_th'], n_spots)
    L = prof['L3'] if nlutmax <= 3 else prof['L4']
    t_fit = 0.5
    crowd = 1 + 0.5 * (g - 1)      # central spots tried per grain grow with the grains of the image
    if method == 'lut':            # set A: intense spots or zones+triplets; early stop on success
        return g * (0.6 * set_b * L * tmr * crowd + t_fit)
    if method == 'hklclassifier':  # hkl known: L restricted to the partners of one family
        return (0.03 if gpu else 0.5) + g * (0.6 * set_b * max(L / 4., 2.) * tmr * crowd + t_fit)
    if method == 'pairs_refine':
        return 1. + g * (100 * tmr + 0.15)
    if method == 'known_ub':
        return g * (3 * tmr + t_fit)
    if method == 'neighbours':     # check of a few candidates + 1 refinement per grain (seeds counted apart)
        return g * (8 * tmr + 0.1 + 1.0)
    raise ValueError(method)


def chance_level(n_th: float, n_spots: float, tol_deg: float = 0.2, nb_candidates: float = 1e4) -> dict:
    """matched spots of a wrong orientation: mean lambda and best of nb_candidates (lambda + sqrt(2 lambda ln M))"""
    lam = n_th * n_spots * math.pi * tol_deg ** 2 / OMEGA_DEG2
    return {'mean': lam, 'best': lam + math.sqrt(2 * lam * math.log(max(nb_candidates, 2)))}


# ----------------------------------------------------------------------------------------------------------------------
#  user profiles and test of the resources available
# ----------------------------------------------------------------------------------------------------------------------
# who runs the analysis decides the resources that can be used (and the settings written for the notebooks)
PROFILES = {
    'A': dict(name='external user, home laboratory (own computer, cpus and GPU)',
              resources=('local', 'local_gpu')),
    'B': dict(name='external user on ESRF resources (jupyter-slurm session, VISA / docker instance)',
              resources=('local', 'local_gpu', 'jupyter-slurm', 'hpc6', 'hpc7', 'hpc8', 'nice')),
    'C': dict(name='BM32 staff (ESRF resources + shared GPU workstation, magnifix cpu nodes, H200 / L40S GPU nodes)',
              resources=tuple(RESOURCES)),
}
STAFF_GROUPS = ('bm32', 'all-bl-staff')     # unix groups of the BM32 staff (profile C)
REFERENCE_T_MR_S = 0.62e-3                 # benchmark_cpu() on the workstation, where the cost model was calibrated
_DETECTION = {}


def _groups() -> List[str]:
    try:
        import grp
        return sorted({grp.getgrgid(g).gr_name for g in os.getgroups()})
    except Exception:
        return []


def _memory_gb() -> Optional[float]:
    """memory available to this process (cgroup limit of a container or SLURM job, else the machine)"""
    lim = None
    for f in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        try:
            v = open(f).read().strip()
            if v.isdigit() and int(v) < 1 << 60:
                lim = int(v) / 1024 ** 3
                break
        except OSError:
            pass
    try:
        tot = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024 ** 3
    except (ValueError, OSError, AttributeError):
        tot = None
    if os.environ.get('SLURM_MEM_PER_NODE', '').isdigit():
        lim = min(lim or 1e9, int(os.environ['SLURM_MEM_PER_NODE']) / 1024)
    return round(min(x for x in (lim, tot) if x), 1) if (lim or tot) else None


def _container() -> Optional[str]:
    if os.path.exists('/.dockerenv'):
        return 'docker'
    if os.path.exists('/run/.containerenv'):
        return 'podman'
    try:
        cg = open('/proc/1/cgroup').read()
        if 'docker' in cg or 'kubepods' in cg or 'containerd' in cg:
            return 'container'
    except OSError:
        pass
    return 'visa' if os.environ.get('VISA_INSTANCE_ID') or os.path.isdir('/opt/visa') else None


def _gpu() -> dict:
    """CUDA GPU usable by torch (name, memory, a small computation checked), or seen by nvidia-smi only"""
    out = {'available': False}
    try:
        import torch
        out['torch'] = torch.__version__
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            x = torch.ones((512, 512), device='cuda')
            float((x @ x).sum())                       # the GPU really computes
            out.update(available=True, name=p.name, memory_gb=round(p.total_memory / 1024 ** 3, 1),
                       count=torch.cuda.device_count())
    except Exception as e:
        out['error'] = str(e)[:120]
    if not out['available']:
        import shutil
        import subprocess
        if shutil.which('nvidia-smi'):
            try:
                r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                                   capture_output=True, text=True, timeout=10)
                if r.returncode == 0 and r.stdout.strip():
                    out['seen_by_nvidia_smi'] = r.stdout.strip().splitlines()[0]
            except Exception:
                pass
    return out


def _slurm(probe: bool = True) -> dict:
    """SLURM from this machine: 'sbatch' (here), 'ssh' (LAUETOOLS_SLURM_SUBMIT_HOST, tested only if probe) or None;
    partitions visible with their cpus, GPUs, nodes, and whether the groups of the user may use them"""
    import shutil
    import subprocess
    out = {'access': None, 'partitions': {}}
    if shutil.which('sbatch'):
        base, out['access'] = [], 'sbatch'
    elif probe and os.environ.get('LAUETOOLS_SLURM_SUBMIT_HOST'):
        base = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', os.environ['LAUETOOLS_SLURM_SUBMIT_HOST']]
        out['access'] = 'ssh'
    else:
        return out

    def run(cmd):
        try:
            r = subprocess.run(base + ([' '.join(cmd)] if base else cmd), capture_output=True, text=True, timeout=20)
            return r.stdout if r.returncode == 0 else None
        except Exception:
            return None
    txt = run(['sinfo', '-h', '-o', '%P|%a|%c|%D|%G|%f'])
    if txt is None:
        out['access'] = None
        return out
    groups = set(_groups())
    for line in txt.splitlines():
        try:
            part, avail, cpus, nodes, gres, feat = line.split('|')
        except ValueError:
            continue
        part = part.rstrip('*')
        d = out['partitions'].setdefault(part, {'cpus': 0, 'nodes': 0, 'gres': set(), 'features': set(),
                                                'up': avail == 'up'})
        d['cpus'] = max(d['cpus'], int(cpus.rstrip('+') or 0))
        d['nodes'] += int(nodes or 0)
        d['gres'].update(g for g in gres.split(',') if g and g != '(null)')
        d['features'].update(feat.split(','))
    for part, d in out['partitions'].items():
        info = run(['scontrol', 'show', 'partition', part, '-o']) or ''
        allow = dict(kv.split('=', 1) for kv in info.split() if '=' in kv)
        ag = allow.get('AllowGroups', 'ALL')
        d['allowed'] = ag == 'ALL' or bool(groups & set(ag.split(',')))
        d['gres'] = sorted(d['gres'])
        d['features'] = sorted(f for f in d['features'] if f and f != '(null)')
    return out


def benchmark_cpu(repeat: int = 20) -> Optional[dict]:
    """time of one matching rate on 1 core (Cu grain, 300 spots, 22 keV) and speed relative to the reference machine
    of the cost model (> 1: faster; best of 3). About 3 s"""
    try:
        import time
        import numpy as np
        from scipy.spatial.transform import Rotation
        from LaueTools import CrystalParameters as CP
        from LaueTools import lauecore as LAUE
        from LaueTools import matchingrate as MR
        calib = [77., 1000., 1000., 0., 0.]
        det = dict(kf_direction='Z>0', detectorparameters=calib, detectordiameter=165 * 1.75, pixelsize=0.0734,
                   dim=(2018, 2016))

        def sim(mat, seed):
            g = CP.Prepare_Grain(mat, Rotation.random(random_state=seed).as_matrix())
            t, c = LAUE.SimulateLaue_full_np(g, 5, 22, calib, kf_direction='Z>0', removeharmonics=1, pixelsize=0.0734,
                                             dim=(2018, 2016), detectordiameter=165 * 1.75)[:2]
            return list(t), list(c)
        U = Rotation.random(random_state=0).as_matrix()
        T, C = sim('Cu', 0)
        seed = 1
        while len(T) < 300:
            t, c = sim('Ge', seed)
            T, C, seed = T + t, C + c, seed + 1
        T, C = np.array(T[:300]), np.array(C[:300])
        for _ in range(repeat):                    # warm up (caches, cpu frequency)
            MR.Angular_residues_np(U, T, C, ang_tol=0.5, key_material='Cu', emax=22, detectorparameters=det)
        dts = []
        for _ in range(3):                         # best of 3: other processes of a shared machine
            t0 = time.perf_counter()
            for _ in range(repeat):
                MR.Angular_residues_np(U, T, C, ang_tol=0.5, key_material='Cu', emax=22, detectorparameters=det)
            dts.append((time.perf_counter() - t0) / repeat)
        dt = min(dts)
        return {'t_matching_rate_ms': round(dt * 1e3, 2), 'speed_factor': round(REFERENCE_T_MR_S / dt, 2)}
    except Exception as e:
        return {'error': str(e)[:120]}


def detect_resources(probe_slurm: bool = True, benchmark: bool = True, refresh: bool = False) -> dict:
    """test of the resources available from here: machine, cpus usable (affinity, container / SLURM quota, 1 GB
    of memory per worker), memory, container, GPU (torch CUDA, checked by a computation), SLURM access and partitions
    allowed to the user, speed of 1 core (benchmark_cpu), guessed profile (A home lab, B external user at the ESRF,
    C BM32 staff) and the names of RESOURCES usable. Cached (refresh=True to test again)"""
    import socket
    key = (probe_slurm, benchmark)
    if _DETECTION.get(key) and not refresh:
        return _DETECTION[key]
    from LaueTools import generaltools as GT
    host = socket.gethostname()
    fqdn = socket.getfqdn()
    groups = _groups()
    cpus = GT.available_cpus()
    mem = _memory_gb()
    usable = max(1, min(cpus, int(mem / 1.0) if mem else cpus))      # ~1 GB per worker process
    jupyter_slurm = bool(os.environ.get('SLURM_JOB_ID') and (os.environ.get('JUPYTERHUB_USER')
                                                             or os.environ.get('JPY_API_TOKEN')))
    d = {'hostname': host, 'cpus': cpus, 'memory_gb': mem, 'cpus_usable': usable, 'container': _container(),
         'jupyter_slurm_session': jupyter_slurm, 'groups_staff': [g for g in groups if g in STAFF_GROUPS],
         'esrf': fqdn.endswith('esrf.fr') or os.path.isdir('/data/visitor') or jupyter_slurm,
         'gpu': _gpu(), 'slurm': _slurm(probe_slurm), 'speed': benchmark_cpu() if benchmark else None}
    if d['groups_staff'] or _is_workstation(host):
        d['profile'], why = 'C', 'staff group ' + ', '.join(d['groups_staff']) if d['groups_staff'] else 'workstation'
    elif d['esrf']:
        d['profile'], why = 'B', 'ESRF machine' + (' (jupyter-slurm session)' if jupyter_slurm else '')
    else:
        d['profile'], why = 'A', 'not an ESRF machine'
    d['profile_reason'] = why
    d['resources'], d['notes'] = resources_from_detection(d)
    _DETECTION[key] = d
    return d


def resources_from_detection(d: dict, profile: Optional[str] = None) -> tuple:
    """names of RESOURCES usable for a detection (detect_resources) and a profile (default: the guessed one), and
    notes (what is missing, how to get it)"""
    profile = profile or d['profile']
    allowed = PROFILES[profile]['resources']
    res, notes = ['local'], []
    if d['gpu'].get('available'):
        res.append('local_gpu')
    elif d['gpu'].get('seen_by_nvidia_smi'):
        notes.append(f"GPU {d['gpu']['seen_by_nvidia_smi']} seen but not usable by torch (install torch with CUDA): "
                     'classifier predictions on the cpus')
    parts = d['slurm'].get('partitions') or {}
    if d['slurm'].get('access'):
        res.append('jupyter-slurm')
        mag = parts.get('magnifix', {})
        if mag.get('allowed') and mag.get('up', True):
            res += ['magnifix'] + (['magnifix2'] if mag.get('nodes', 0) >= 2 else []) + \
                   (['magnifix3'] if mag.get('nodes', 0) >= 3 else [])
            gres = ' '.join(mag.get('gres', []))
            res += [r for r, g in (('magnifix-h200', 'h200'), ('magnifix-l40s', 'l40s')) if g in gres]
        nice = parts.get('nice', {})
        if nice.get('allowed') and nice.get('up', True):
            feats = nice.get('features', [])
            res += [h for h in ('hpc6', 'hpc7', 'hpc8') if h in feats or not feats] + ['nice']
    elif profile in ('B', 'C'):
        notes.append('no SLURM from this machine: run the notebook in a jupyter-slurm session '
                     '(https://jupyter-slurm.esrf.fr) to submit jobs on the cluster' +
                     (' (magnifix cpu and GPU nodes for the staff)' if profile == 'C' else ' (partition nice)'))
    if profile == 'C' and not _is_workstation(d['hostname']):
        res.append('workstation')
    res = [r for r in dict.fromkeys(res) if r in allowed]
    if profile == 'A':
        notes.append('home laboratory: copy RAW_DATA (or the .cor files) to this computer; in the notebooks '
                     'RAW_DATA_FOLDER = your copy and OUTPUT_ROOT = a writable folder')
    if d.get('container'):
        notes.append(f"{d['container']} instance: {d['cpus']} cpus of its quota, {d.get('memory_gb')} GB")
    if d['cpus_usable'] < d['cpus']:
        notes.append(f"{d['cpus_usable']} worker processes at most (memory {d['memory_gb']} GB, ~1 GB each)")
    return res, notes


def format_detection(d: dict) -> str:
    g = d['gpu']
    gpu = (f"{g['name']} ({g['memory_gb']} GB) x{g.get('count', 1)}, usable by torch" if g.get('available') else
           f"seen by nvidia-smi only: {g['seen_by_nvidia_smi']}" if g.get('seen_by_nvidia_smi') else 'none')
    sl = d['slurm']
    parts = ', '.join(f"{p} ({v['cpus']} cpus{', ' + '/'.join(v['gres']) if v['gres'] else ''}"
                      f"{'' if v.get('allowed') else ', not allowed'})" for p, v in sl.get('partitions', {}).items())
    sp = d.get('speed') or {}
    lines = [f"machine: {d['hostname']}  profile {d['profile']}: {PROFILES[d['profile']]['name']} ({d['profile_reason']})",
             f"cpus: {d['cpus']} available ({d['cpus_usable']} usable), memory {d['memory_gb']} GB"
             + (f", {d['container']} instance" if d['container'] else '')
             + (', jupyter-slurm session' if d['jupyter_slurm_session'] else ''),
             f'GPU: {gpu}',
             f"SLURM: {sl.get('access') or 'not reachable from here'}" + (f'; partitions: {parts}' if parts else ''),
             (f"speed of 1 core: matching rate {sp['t_matching_rate_ms']} ms, x{sp['speed_factor']} the reference "
              'machine of the cost model' if sp.get('speed_factor') else f"speed: {sp.get('error', 'not measured')}"),
             'resources usable: ' + ', '.join(d['resources'])]
    return '\n'.join(lines + [f'  - {n}' for n in d['notes']])


# ----------------------------------------------------------------------------------------------------------------------
#  records of previous analyses (database of the advisor)
# ----------------------------------------------------------------------------------------------------------------------
# What a record needs (the more fields, the better the advice). Never write proposal ids, sample names, dates or paths:
# 'description' tells the kind of data ("Zr alloy with Cr coating, crowded patterns")
RECORD_FIELDS = {
    'id': 'short unique name, e.g. crzr-pairs-gpu',
    'source': "'benchmark', 'simulation', 'production', 'user' or 'harvested'",
    'description': 'kind of sample and data, without names',
    'materials': 'material keys, e.g. [Zr, Cr]',
    'substrate': 'single-crystal substrate key or null',
    'detector': 'CCDLabel, e.g. sCMOS, EIGER_4MCdTe',
    'dd_mm': 'sample-detector distance (mm)',
    'e_max': 'e_max of the refinement (keV)',
    'exposure_time': 'exposure time per image (s)',
    'exposure': "'normal', 'low' or 'very_low'",
    'nb_points': 'images of the map',
    'grain_size_steps': 'grain diameter in map steps',
    'grains_per_image': 'grains per image (all phases), found or known',
    'grains_in_map': 'distinct grains of the map',
    'spots_per_image': 'median spots per image after the peak search',
    'method': 'lut_intense, zones+triplets, hklclassifier, pairs_refine, neighbours, known_ub, subset_then_cluster, '
              'lauenngpu, ...',
    'parameters': 'main parameters used (dict_indexrefine keys, MAXNBSPOTS, sequence ...)',
    'resource': 'name of RESOURCES',
    'nb_cpus': 'cpus used',
    'time_per_image_cpu_s': 'cpu seconds per image (wall time x cpus / images)',
    'wall_time_s': 'wall time of the whole map (s)',
    'indexed_fraction': 'fraction of the images with at least one grain',
    'grains_found_per_image': 'mean grains found per image',
    'recall': 'fraction of the true grains found (when known)',
    'median_indexed_spots': 'median indexed spots of the grains',
    'median_pixdev': 'median mean pixel deviation (px)',
    'outcome': "'good' (would use it again), 'partial' (slow or incomplete) or 'failed'",
    'comment': 'what went wrong or what to change, without names',
}
OUTCOMES = ('good', 'partial', 'failed')
PACKAGED_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'advisor_records.yaml')


def user_db_path() -> str:
    """personal records file: ~/.lauetools/advisor_records.yaml"""
    return os.path.join(os.path.expanduser('~'), '.lauetools', 'advisor_records.yaml')


def db_paths() -> List[str]:
    """records files read, in order: packaged reference records, files of LAUETOOLS_ADVISOR_DB (shared by a team,
    separated by os.pathsep), personal file"""
    paths = [PACKAGED_DB] + [p for p in os.environ.get('LAUETOOLS_ADVISOR_DB', '').split(os.pathsep) if p]
    return paths + [user_db_path()]


def _read_yaml(path: str) -> dict:
    import yaml
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_db(paths: Optional[Sequence[str]] = None) -> dict:
    """records of all the files of db_paths(): {'materials': {key: {...}}, 'analyses': [records], 'rules': {...}};
    a later file overrides the materials and rules of an earlier one, a record with the same id replaces the earlier
    one"""
    mats, analyses, rules = {}, {}, {}
    for p in (paths or db_paths()):
        try:
            d = _read_yaml(p)
        except Exception as e:
            print(f'indexing_advisor: records file {p} not read: {e}')
            continue
        for k, v in (d.get('materials') or {}).items():
            mats[k] = {**mats.get(k, {}), **(v or {})}
        rules.update({k: v for k, v in (d.get('rules') or {}).items() if k in RULES})
        for r in d.get('analyses') or []:
            if r and r.get('id'):
                analyses[r['id']] = {**r, '_file': p}
    return {'materials': mats, 'analyses': list(analyses.values()), 'rules': rules}


def similar_records(db: dict, materials: Sequence[str], grains_per_image: Optional[float] = None,
                    detector: Optional[str] = None, exposure_time: Optional[float] = None) -> List[dict]:
    """records of the same set of materials, closest first: score = |log2 of the ratio of grains per image|
    (+0.3 other detector, +0.3 exposure time x3 away); good outcomes first at equal score"""
    want = set(materials)
    out = []
    for r in db.get('analyses', []):
        if set(r.get('materials') or []) != want:
            continue
        sc = 0.
        if grains_per_image and r.get('grains_per_image'):
            sc += abs(math.log2(float(grains_per_image) / float(r['grains_per_image'])))
        elif grains_per_image or r.get('grains_per_image'):
            sc += 0.5
        if detector and r.get('detector') and str(r['detector']).split('_')[0] != str(detector).split('_')[0]:
            sc += 0.3
        if exposure_time and r.get('exposure_time'):
            sc += 0.3 * min(abs(math.log(float(exposure_time) / float(r['exposure_time']))) / math.log(3.), 2.)
        out.append({**r, '_score': round(sc, 3)})
    rank = {'good': 0, 'partial': 1, 'failed': 2}
    return sorted(out, key=lambda r: (r['_score'], rank.get(r.get('outcome'), 1), r.get('time_per_image_cpu_s') or 1e9))


def check_record(record: dict) -> List[str]:
    """problems of a record: unknown keys, missing id / materials / method / outcome, private-looking text"""
    import re
    errors = [f'unknown field {k!r} (see RECORD_FIELDS)' for k in record if k not in RECORD_FIELDS]
    for k in ('id', 'materials', 'method', 'outcome'):
        if not record.get(k):
            errors.append(f'field {k!r} missing')
    if record.get('outcome') and record['outcome'] not in OUTCOMES:
        errors.append(f"outcome must be one of {OUTCOMES}")
    text = ' '.join(str(record.get(k, '')) for k in ('id', 'description', 'comment'))
    if re.search(r'/home/|/data/visitor|(^|[^a-z0-9])(ihma|ih|hc|ma|me|mi|ch|ev|es|in|blc|a3)-?[0-9]{3,6}([^a-z0-9]|$)'
                 r'|20[0-9]{6}', text, re.I):
        errors.append('id / description / comment look like they contain a proposal id, a date or a path: '
                      'describe the data without names')
    return errors


def add_record(record: dict, path: Optional[str] = None, replace: bool = False) -> str:
    """append a record (checked by check_record) to the personal records file (or path, e.g. a shared file).
    replace: a record with the same id is replaced (else error). Returns the file"""
    errors = check_record(record)
    if errors:
        raise ValueError('record not added:\n  ' + '\n  '.join(errors))
    path = path or user_db_path()
    if os.path.abspath(path) == os.path.abspath(PACKAGED_DB):
        raise PermissionError('the packaged records are curated: edit LaueTools/advisor_records.yaml by hand '
                              '(anonymized)')
    d = _read_yaml(path) or {'version': 1, 'materials': {}, 'analyses': []}
    d.setdefault('analyses', [])
    ids = [r.get('id') for r in d['analyses']]
    rec = {k: record[k] for k in RECORD_FIELDS if k in record}
    if rec['id'] in ids:
        if not replace:
            raise ValueError(f"record id {rec['id']!r} exists in {path}: replace=True or another id")
        d['analyses'][ids.index(rec['id'])] = rec
    else:
        d['analyses'].append(rec)
    _write_db(d, path)
    return path


def add_material(key: str, values: dict, path: Optional[str] = None) -> str:
    """store measured values of a material (L3, L4, N_th, e_max: see measure_material) in the personal records"""
    path = path or user_db_path()
    d = _read_yaml(path) or {'version': 1, 'materials': {}, 'analyses': []}
    d.setdefault('materials', {})[key] = {k: (float(v) if isinstance(v, float) else v) for k, v in values.items()}
    _write_db(d, path)
    return path


def measure_material(key: str, nlutmax: Sequence[int] = (3, 4), e_max: float = 22., set_b: int = 10,
                     trials: int = 2, dictmaterials=None) -> dict:
    """candidates per pair of spots of the angular LUT (L3, L4 at 0.5 deg) and spots of one grain (N_th) up to e_max,
    measured on simulated patterns (one core, seconds to a minute for hexagonal or large cells). Store the result
    with add_material(key, result)"""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from LaueTools import CrystalParameters as CP
    from LaueTools import dict_LaueTools as DictLT
    from LaueTools import generaltools as GT
    from LaueTools import indexingAnglesLUT as INDEX
    from LaueTools import lauecore as LAUE
    from LaueTools import matchingrate as MR
    dm = dictmaterials or DictLT.dict_Materials
    calib = [77., 1000., 1000., 0., 0.]
    det = dict(kf_direction='Z>0', detectorparameters=calib, detectordiameter=165 * 1.75, pixelsize=0.0734,
               dim=(2018, 2016))
    rng = np.random.default_rng(1)
    lat = dm[key][1]
    B = CP.calc_B_RR(lat)
    calls = {'n': 0}
    orig = MR.Angular_residues_np

    def counted(*a, **k):
        calls['n'] += 1
        return orig(*a, **k)
    out = {'e_max': e_max, 'source': 'measure_material'}
    nth = []
    MR.Angular_residues_np = counted
    device = INDEX.MR_DEVICE
    INDEX.set_matching_rate_device('cpu')        # one call of Angular_residues_np per candidate matrix
    try:
        for n in nlutmax:
            per_pair = []
            for _ in range(trials):
                g = CP.Prepare_Grain(key, Rotation.random(random_state=rng).as_matrix(), dictmaterials=dm)
                tth, chi = LAUE.SimulateLaue_full_np(g, 5, e_max, calib, kf_direction='Z>0', removeharmonics=1,
                                                     pixelsize=0.0734, dim=(2018, 2016),
                                                     detectordiameter=165 * 1.75, dictmaterials=dm)[:2]
                tth, chi = np.asarray(tth), np.asarray(chi)
                nth.append(len(tth))
                o = rng.permutation(len(tth))[:set_b + 1]
                TD = GT.calculdist_from_thetachi(np.c_[tth[o] / 2, chi[o]], np.c_[tth[o] / 2, chi[o]])
                calls['n'] = 0
                INDEX.getOrientMatrices(0, e_max, TD, tth[o] / 2, chi[o], n=n, B=B, LUT=None,
                                        cubicSymmetry=CP.isCubic(lat), LUT_tol_angle=0.5, MR_tol_angle=0.5,
                                        Minimum_Nb_Matches=8, key_material=key, detectorparameters=det,
                                        useparallelcomputing=False, stop_Nb_Matches=10 ** 6, verbose=0)
                per_pair.append(calls['n'] / float(set_b))
            out[f'L{n}'] = round(float(np.mean(per_pair)), 1)
    finally:
        MR.Angular_residues_np = orig
        INDEX.set_matching_rate_device(device)
    out['N_th'] = int(np.mean(nth)) if nth else None
    return out


def _method_from_config(cfg: dict) -> str:
    run = cfg.get('run') or {}
    upub = run.get('usepreviousUB')
    if upub == 'neighbours':
        return 'neighbours'
    if upub and upub != 'fromfitfile' and run.get('skipindexing'):
        return 'known_ub'
    a = ((cfg.get('indexing') or {}).get('dict_indexrefine') or {}).get('central spots indices')
    if isinstance(a, str) and a in ('hklclassifier',):
        return 'hklclassifier'
    if isinstance(a, str) and any(w in a for w in ('zones', 'triplets', 'neighbours')):
        return 'zones+triplets'
    return 'lut_intense'


def record_from_map(config: Union[str, dict], fit_folder: Optional[str] = None, record_id: Optional[str] = None,
                    method: Optional[str] = None, outcome: Optional[str] = None, description: str = '',
                    comment: str = '', resource: Optional[str] = None, nb_cpus: Optional[int] = None,
                    wall_time_s: Optional[float] = None, exposure_time: Optional[float] = None,
                    recall: Optional[float] = None, max_files: int = 300) -> dict:
    """draft record from a finished indexation (configs/indexing.yaml of the map and its .fit folder): materials,
    detector, parameters, images, spots per image (.cor files), grains found per image, indexed fraction, median
    indexed spots and pixel deviation (up to max_files .fit files read). The wall time is taken from the times of the
    .fit files if not given (approximate: wrong if the map was indexed in several runs). Check it, set outcome,
    description and comment, then add_record(record). Nothing is written here; no path is kept in the record"""
    import re
    import numpy as np
    from pathlib import Path
    from LaueTools import indexing_batch as IB
    from LaueTools import strain_uncertainty as SU
    cfg = config if isinstance(config, dict) else IB.load_config(config)
    if fit_folder:
        folders = [Path(fit_folder)]
    elif cfg.get('sequence'):                  # sequence (substrate, several materials): fitfiles_<folder> of the steps
        from LaueTools import indexing_sequence as IS
        nseq = IS.normalize_sequence(cfg)
        folders = list(IS.step_folders(nseq).values())
        sub_folders = {str(Path(st['folder_path'])) for st in nseq['steps']
                       if st['usepreviousUB'] and st['folder'].startswith('substrate')}
    else:
        folders = [Path(cfg['output']['fit_folder'])]
    if not cfg.get('sequence') or fit_folder:
        sub_folders = set()
    cor_folder = Path(cfg['scan']['cor_folder'])
    cors = sorted(cor_folder.rglob('*.cor'))
    fits = sorted(f for fo in folders if fo.is_dir() for f in fo.rglob('*_g*.fit'))
    if not fits:
        raise FileNotFoundError(f"no .fit files in {', '.join(str(f) for f in folders)}")
    grains = {}
    per_folder = {}
    for f in fits:
        m = re.search(r'(\d+)_g(\d+)\.fit$', f.name)
        if m:
            key = (str(f.parent), int(m.group(1)))
            per_folder[key] = max(per_folder.get(key, 0), int(m.group(2)) + 1)
    for (folder, img), n in per_folder.items():      # grains of all the folders (materials) of an image
        if folder not in sub_folders:                  # substrate not counted
            grains[img] = grains.get(img, 0) + n
    nb_img = len(cors) or len(grains)
    rng = np.random.default_rng(0)
    nspots = []
    for f in (rng.choice(cors, min(max_files, len(cors)), replace=False) if cors else []):
        with open(f) as fh:
            nspots.append(sum(1 for line in fh if line.strip() and line.lstrip()[0] in '0123456789-.'))
    nidx, pixdev = [], []
    for f in rng.choice(fits, min(max_files, len(fits)), replace=False):
        try:
            d = SU.read_fit_spots(f)
        except Exception:
            continue
        nidx.append(len(d['X']))
        if d.get('pixdev') is not None:
            pixdev.append(float(d['pixdev']))
    if wall_time_s is None and len(fits) > 1:
        t = [f.stat().st_mtime for f in fits]
        wall_time_s = max(t) - min(t)
    seq = cfg.get('sequence') or {}
    mats = ([s.get('key_material', cfg['material']['key_material']) for s in seq.get('steps', [])] if seq
            else [cfg['material']['key_material']])
    sub = ([s.get('key_material') for s in seq.get('steps', [])
            if s.get('usepreviousUB') and str(s.get('folder', s.get('name', ''))).startswith('substrate')]
           if seq else [])
    dir_ = dict((cfg.get('indexing') or {}).get('dict_indexrefine') or {})
    A = dir_.get('central spots indices')
    if isinstance(A, (list, tuple)) and list(A) == list(range(len(A))):
        dir_['central spots indices'] = len(A)     # [0, ..., n-1] -> n
    params = {k: dir_[k] for k in ('central spots indices', 'nlutmax', 'MAXINDEXPROBED', 'spots set B', 'AngleTolLUT',
                                   'MATCHINGRATE_ANGLE_TOL', 'MinimumNumberMatches') if k in dir_}
    if (cfg.get('indexing') or {}).get('MAXNBSPOTS'):
        params['MAXNBSPOTS'] = cfg['indexing']['MAXNBSPOTS']
    if seq:
        params['sequence'] = [[s.get('key_material', mats[0]), s.get('nbGrainstoFind', 1)] for s in seq.get('steps', [])]
    gpi = float(np.mean(list(grains.values()))) if grains else 0.
    rec = {'id': record_id or f"{'-'.join(m.lower() for m in dict.fromkeys(mats))}-{method or _method_from_config(cfg)}"
                              f"-{nb_img}",
           'source': 'harvested', 'description': description,
           'materials': list(dict.fromkeys(m for m in mats if m not in sub)),
           'substrate': sub[0] if sub else None, 'detector': cfg['scan'].get('CCDLabel'),
           'e_max': (cfg.get('indexing') or {}).get('e_max'), 'exposure_time': exposure_time, 'nb_points': nb_img,
           'grains_per_image': round(gpi, 2), 'grains_found_per_image': round(gpi, 2),
           'spots_per_image': int(np.median(nspots)) if nspots else None,
           'method': method or _method_from_config(cfg), 'parameters': params, 'resource': resource,
           'nb_cpus': nb_cpus, 'wall_time_s': round(wall_time_s) if wall_time_s else None,
           'time_per_image_cpu_s': (round(wall_time_s * nb_cpus / max(nb_img, 1), 2)
                                    if (wall_time_s and nb_cpus) else None),
           'indexed_fraction': round(len(grains) / max(nb_img, 1), 3), 'recall': recall,
           'median_indexed_spots': int(np.median(nidx)) if nidx else None,
           'median_pixdev': round(float(np.median(pixdev)), 3) if pixdev else None,
           'outcome': outcome, 'comment': comment}
    return {k: v for k, v in rec.items() if v not in (None, '', [], {})}


def record_this_analysis(config: Union[str, dict], namespace: Optional[dict] = None, outcome: Optional[str] = None,
                         description: str = '', comment: str = '', add: bool = False, **kwargs) -> Optional[dict]:
    """end of an indexation notebook: draft record of the analysis (record_from_map), resource and cpus taken from
    the variables of the notebook (namespace = globals(): EXECUTION, nb_cpus / NB_CPUS, SLURM_MACHINE, SLURM_CPUS),
    printed with its problems; add=True stores it in the personal records file. outcome None: nothing done"""
    import yaml
    if not outcome:
        print('RECORD_OUTCOME = None: no record (give good, partial or failed to record this analysis)')
        return None
    ns = namespace or {}
    execution = str(ns.get('EXECUTION', ns.get('execution', 'local')) or 'local')
    if execution == 'slurm':
        resource, nb_cpus = ns.get('SLURM_MACHINE'), ns.get('SLURM_CPUS')
    else:
        resource = 'workstation' if _on_shared_workstation() else 'local'
        nb_cpus = ns.get('nb_cpus') or ns.get('ncpus') or ns.get('NB_CPUS')
    resource = _resource_name(resource) if resource else resource
    kwargs.setdefault('resource', resource if resource in RESOURCES else None)
    kwargs.setdefault('nb_cpus', int(nb_cpus) if isinstance(nb_cpus, (int, float)) else None)
    rec = record_from_map(config, outcome=outcome, description=description, comment=comment, **kwargs)
    print(yaml.safe_dump(rec, sort_keys=False, allow_unicode=True, width=110))
    problems = check_record(rec)
    if problems:
        print('problems (not added):\n  ' + '\n  '.join(problems))
    elif add:
        print('added to', add_record(rec, replace=True))
    else:
        print('RECORD_ADD = True to store it in', user_db_path())
    return rec


def records_table(materials: Optional[Sequence[str]] = None, db: Optional[dict] = None):
    """records as a pandas DataFrame (optionally only those with one of materials)"""
    import pandas as pd
    db = db or load_db()
    rows = [r for r in db['analyses'] if not materials or set(materials) & set(r.get('materials') or [])]
    cols = ['id', 'outcome', 'materials', 'method', 'grains_per_image', 'spots_per_image', 'nb_points', 'recall',
            'indexed_fraction', 'time_per_image_cpu_s', 'resource', 'detector', 'source', 'comment']
    df = pd.DataFrame(rows)
    return df[[c for c in cols if c in df.columns]] if len(df) else df


def _write_db(d: dict, path: str):
    import yaml
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write('# records of the LaueTools indexing advisor (indexing_advisor.py): fields in RECORD_FIELDS;\n'
                '# no proposal ids, sample names, dates or paths\n')
        yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True, width=110)
    os.replace(tmp, path)                       # never a half-written file


def update_record(record_id: str, path: Optional[str] = None, **fields) -> dict:
    """change fields of a record of a records file (default: the personal one), e.g. outcome='failed',
    comment='false grains'. Returns the new record"""
    path = path or user_db_path()
    d = _read_yaml(path)
    for i, r in enumerate(d.get('analyses') or []):
        if r.get('id') == record_id:
            new = {**r, **fields}
            errors = check_record(new)
            if errors:
                raise ValueError('record not changed:\n  ' + '\n  '.join(errors))
            d['analyses'][i] = new
            _write_db(d, path)
            return new
    raise KeyError(f'no record {record_id!r} in {path}')


def remove_record(record_id: str, path: Optional[str] = None) -> dict:
    """remove a record from a records file (default: the personal one); returns it"""
    path = path or user_db_path()
    d = _read_yaml(path)
    for i, r in enumerate(d.get('analyses') or []):
        if r.get('id') == record_id:
            d['analyses'].pop(i)
            _write_db(d, path)
            return r
    raise KeyError(f'no record {record_id!r} in {path}')


def check_db(path: str) -> List[str]:
    """problems of a whole records file: YAML, version, duplicated ids, each record (check_record), materials
    (known keys L3, L4, N_th, e_max, source), rules (keys of RULES)"""
    try:
        d = _read_yaml(path)
    except Exception as e:
        return [f'{path}: not a YAML file ({e})']
    errors = []
    if d.get('version') not in (1, None):
        errors.append(f"version {d.get('version')} unknown (1 expected)")
    ids = [r.get('id') for r in d.get('analyses') or []]
    errors += [f'id {i!r} used {ids.count(i)} times' for i in sorted(set(ids), key=str) if ids.count(i) > 1]
    for r in d.get('analyses') or []:
        errors += [f"record {r.get('id')!r}: {e}" for e in check_record(r)]
    for k, v in (d.get('materials') or {}).items():
        bad = [x for x in (v or {}) if x not in ('L3', 'L4', 'N_th', 'e_max', 'source')]
        if bad:
            errors.append(f'material {k}: unknown fields {bad}')
    bad = [k for k in (d.get('rules') or {}) if k not in RULES]
    if bad:
        errors.append(f'rules: unknown keys {bad} (see RULES)')
    unknown = set(d) - {'version', 'materials', 'analyses', 'rules'}
    if unknown:
        errors.append(f'unknown sections {sorted(unknown)}')
    return errors


def merge_records(source: str, destination: str, outcomes: Sequence[str] = OUTCOMES, replace: bool = False) -> dict:
    """copy the records (and measured materials) of source into destination, e.g. personal file -> team file
    (LAUETOOLS_ADVISOR_DB), after checking each record. replace: a record of the same id is replaced (else kept).
    Returns {'added': [...], 'replaced': [...], 'skipped': [...]}"""
    if os.path.abspath(destination) == os.path.abspath(PACKAGED_DB):
        raise PermissionError('the packaged records are curated by hand (anonymized), see the user guide')
    src, dst = _read_yaml(source), (_read_yaml(destination) or {'version': 1, 'materials': {}, 'analyses': []})
    dst.setdefault('analyses', [])
    dst.setdefault('materials', {})
    out = {'added': [], 'replaced': [], 'skipped': []}
    ids = [r.get('id') for r in dst['analyses']]
    for r in src.get('analyses') or []:
        if r.get('outcome') not in outcomes or check_record(r):
            out['skipped'].append(r.get('id'))
        elif r['id'] in ids:
            if replace:
                dst['analyses'][ids.index(r['id'])] = r
                out['replaced'].append(r['id'])
            else:
                out['skipped'].append(r['id'])
        else:
            dst['analyses'].append(r)
            ids.append(r['id'])
            out['added'].append(r['id'])
    for k, v in (src.get('materials') or {}).items():
        dst['materials'].setdefault(k, v)
    _write_db(dst, destination)
    return out


def records_summary(db: Optional[dict] = None):
    """per set of materials and method: nb of records, outcomes, median grains per image, time per image, recall
    (pandas DataFrame): what worked so far"""
    import numpy as np
    import pandas as pd
    db = db or load_db()
    rows = {}
    for r in db['analyses']:
        key = ('+'.join(sorted(r.get('materials') or [])), r.get('method'))
        rows.setdefault(key, []).append(r)
    out = []
    for (mats, meth), rs in sorted(rows.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        def med(f):
            v = [float(r[f]) for r in rs if r.get(f) is not None]
            return round(float(np.median(v)), 2) if v else None
        out.append({'materials': mats, 'method': meth, 'records': len(rs),
                    'good': sum(r.get('outcome') == 'good' for r in rs),
                    'partial': sum(r.get('outcome') == 'partial' for r in rs),
                    'failed': sum(r.get('outcome') == 'failed' for r in rs),
                    'grains_per_image': med('grains_per_image'), 'time_per_image_cpu_s': med('time_per_image_cpu_s'),
                    'recall': med('recall'), 'indexed_fraction': med('indexed_fraction')})
    return pd.DataFrame(out)


def _free_name(path: str) -> str:
    """path, or path with _2, _3 ... before the extension if it exists (files are never overwritten)"""
    root, ext = os.path.splitext(path)
    k, out = 2, path
    while os.path.exists(out):
        out, k = f'{root}_{k}{ext}', k + 1
    return out


def notebook_settings(adv: 'Advice', cfg: Optional[dict] = None) -> dict:
    """variables of the first cell (and of the SLURM cell) of the recommended indexation notebook, from the advice:
    {'settings': {...}, 'slurm': {...}} (see write_advice)"""
    st, slurm = {}, {}
    ex = adv.execution
    if 'EXECUTION' in ex:
        st['EXECUTION'] = ex['EXECUTION']
        if ex['EXECUTION'] == 'local':
            st['NB_CPUS'] = ex.get('NB_CPUS')
        else:
            slurm = {k: ex[k] for k in ('SLURM_MACHINE', 'SLURM_TIME', 'SLURM_CPUS', 'NCHUNKS') if k in ex}
            if adv.notebook == '1d':
                st.update(SLURM_MACHINE=ex['SLURM_MACHINE'], TIME_LIMIT=ex['SLURM_TIME'],
                          SEEDS_MACHINE=ex['SLURM_MACHINE'].rstrip('23') if ex['SLURM_MACHINE'].startswith('magnifix')
                          else ex['SLURM_MACHINE'], NB_CPUS=None)
    seq = (adv.config.get('sequence') or {})
    if adv.notebook == '1b':
        sub = [x for x in seq.get('steps', []) if x.get('name') == 'substrate']
        sample = [x for x in seq.get('steps', []) if x.get('name') != 'substrate']
        st.update(STRATEGY='refine', SUBSTRATE=sub[0]['key_material'] if sub else None, SUBSTRATE_UB=None,
                  NB_SUBSTRATE_GRAINS=1, NB_GRAINS=int(sample[0]['nbGrainstoFind']) if sample else 1,
                  SAMPLE_INDEXING={**{k: v for k, v in adv.config['indexing']['dict_indexrefine'].items()
                                      if k in ('central spots indices', 'MAXINDEXPROBED', 'nlutmax')},
                                   **(sample[0].get('dict_indexrefine') or {} if sample else {})},
                  MIN_GAIN=int(seq.get('min_gain_indexed_spots', 8)))
    elif adv.notebook == '1c':
        steps = []
        for x in seq.get('steps', []):
            x = {k: v for k, v in x.items() if k not in ('usepreviousUB', 'skipindexing')}   # substrate from scratch
            if x.get('name') == 'substrate':
                x['folder'] = 'substrate'
            x['dict_indexrefine'] = {**{k: v for k, v in adv.config['indexing']['dict_indexrefine'].items()
                                        if k in ('central spots indices', 'MAXINDEXPROBED')},
                                     **(x.get('dict_indexrefine') or {})}
            steps.append(x)
        st.update(STRATEGY=seq.get('strategy', 'ordered'), MAX_GRAINS=seq.get('max_grains'),
                  MAX_GRAINS_PER_MATERIAL=seq.get('max_grains_per_material'),
                  MIN_GAIN=int(seq.get('min_gain_indexed_spots', 8)), STEPS=steps)
    elif adv.notebook == '1d':
        nb_ = ((adv.config.get('run') or {}).get('neighbours') or {})
        st.update(SEED_SOURCE='from_scratch',
                  SEEDS={'seed_grid': 'rectangular', 'seed_spacing': None, 'seed_step': nb_.get('seed_step', 10),
                         'seed_images': []},
                  NEIGHBOURS={'radius': nb_.get('radius', 2), 'min_nb_matches': nb_.get('min_nb_matches', 30),
                              'min_matching_rate': 0, 'dispatch': 'front', 'check_angle_tol': None,
                              'check_min_matching_rate': None})
    return {'settings': st, 'slurm': slurm}


def write_advice(adv: 'Advice', config: str, advice_file: Optional[str] = None) -> dict:
    """files to run the recommended notebook without editing anything by hand:
    - <config>_advised.yaml: config + the changes of the advice (apply_to_config); for a subset of the map, the
      images of the subset (selection: image_indices, from the map dimensions of config)
    - advice_<notebook>.yaml (configs folder of the map): CONFIG = the new file and the other variables of the
      notebook (execution, SLURM machine, sequence of materials, seeds ...). In the notebook: ADVICE = this file.
    Returns {'config': ..., 'advice': ..., 'notebook': ..., 'to_fill': [...]}. No file is overwritten"""
    import yaml
    from LaueTools import indexing_batch as IB
    cfg = IB.load_config(config)
    extra = {}
    if adv.method_key == 'subset_then_cluster':
        nfast, nslow = (cfg['scan'].get('mapdims') or [0, 0])[:2]
        npts = adv.inputs.get('nb_points') or nfast * nslow
        k = max(3, int(round(math.sqrt(max(npts, 1) / 400.))))
        if nfast and nslow:
            extra['selection'] = {'image_indices': [j * nfast + i for j in range(0, nslow, k)
                                                    for i in range(0, nfast, k)], 'image_range': None, 'roi': None}
    if adv.method_key == 'known_ub':        # the test image gives the UB matrix first
        extra['run'] = {'usepreviousUB': False, 'skipindexing': False}
    newconfig, todo = apply_to_config(adv, config, extra=extra, drop_sequence=adv.notebook in ('1b', '1c'),
                                      quiet=True)
    if adv.method_key == 'known_ub':
        todo.append('test image (notebook 1, RUN_BATCH = False): copy its UB matrix in ub_matrices (e.g. UB_ref) of '
                    f'{newconfig} and set run: usepreviousUB: [UB_ref] before the batch')
    nbs = notebook_settings(adv, cfg)
    newconfig = os.path.abspath(newconfig)
    nbs['settings']['CONFIG'] = newconfig
    if adv.notebook == '1d':
        nbs['settings']['INDEXING'] = {}
    doc = {'advisor': 'LaueTools indexing_advisor (no file is changed by the notebook settings)',
           'method': adv.method_key, 'notebook': NOTEBOOKS.get(adv.notebook, 'LaueTools.indexing_pairs_refine'),
           'profile': (f"{adv.profile}: {PROFILES[adv.profile]['name']}" if adv.profile else None),
           'computer': ({k: v for k, v in adv.detection.items() if k != 'hostname'} if adv.detection else None),
           'config': newconfig, 'settings': nbs['settings'], 'slurm': nbs['slurm'], 'to_fill': todo,
           'steps': adv.steps, 'why': adv.why, 'warnings': adv.warnings}
    if adv.method_key == 'pairs_refine':
        call = adv.execution.get('submit_map') or adv.execution.get('index_map') or {}
        seq = [ln for ln in adv.steps if 'index_map(' in ln]
        doc['pairs_refine'] = {'function': 'submit_map' if 'submit_map' in adv.execution else 'index_map',
                               'arguments': call, 'step': seq[0] if seq else ''}
    folder = os.path.dirname(os.path.abspath(newconfig))
    name = 'advice_' + (adv.notebook or 'pairs_refine') + '.yaml'
    advice_file = _free_name(advice_file or os.path.join(folder, name))
    with open(advice_file, 'w') as f:
        f.write('# indexing advice: in the notebook, ADVICE = this file (its settings replace those of the first '
                'cell)\n')
        yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True, width=110)
    print(f"notebook: {doc['notebook']}\n  ADVICE = '{advice_file}'\nconfiguration: {newconfig}")
    if todo:
        print('to fill in by hand:\n  ' + '\n  '.join(todo))
    return {'config': newconfig, 'advice': advice_file, 'notebook': doc['notebook'], 'to_fill': todo}


def load_advice(advice_file: Union[str, None], notebook: Optional[str] = None, section: str = 'settings',
                verbose: bool = True) -> dict:
    """variables of an advice file (write_advice) for a notebook: section 'settings' (first cell) or 'slurm' (cell
    of the SLURM job). In the notebook: globals().update(ADV.load_advice(ADVICE, '01c_index_refine_multimaterials'))"""
    if not advice_file:
        return {}
    d = _read_yaml(str(advice_file))
    if notebook and d.get('notebook') and notebook not in str(d['notebook']):
        print(f"! advice written for {d['notebook']}, not for {notebook}: settings used anyway")
    out = dict(d.get(section) or {})
    if verbose and out:
        print(f'settings of the advice ({advice_file}):')
        for k, v in out.items():
            print(f'  {k} = {v!r}' if len(repr(v)) < 100 else f'  {k} = {repr(v)[:100]}...')
    for t in d.get('to_fill') or [] if section == 'settings' else []:
        print('  ! to fill in by hand:', t)
    return out


def apply_to_config(adv: 'Advice', config: str, newfile: Optional[str] = None, extra: Optional[dict] = None,
                    drop_sequence: bool = False, quiet: bool = False):
    """new configuration file = config + the changes of the advice (+ extra changes; drop_sequence: the section
    sequence is not written, the notebooks 1b and 1c write it from their settings). Placeholders such as UB matrices
    or model paths are not applied: listed to fill in by hand. The original file is never overwritten.
    Returns the new file (quiet: (new file, list of the values to fill in))"""
    import copy
    import yaml
    from LaueTools import indexing_batch as IB
    with open(config) as f:
        raw = yaml.safe_load(f) or {}
    todo = []

    def merge(dst, src, where=''):
        for k, v in src.items():
            if isinstance(v, str) and (v.startswith('3x3') or v.startswith('path/to')):
                todo.append(f'{where}{k}: {v}')
                continue
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                merge(dst[k], v, f'{where}{k}.')
            else:
                dst[k] = copy.deepcopy(v)
    changes = copy.deepcopy(adv.config)
    if drop_sequence:
        changes.pop('sequence', None)
        changes.pop('ub_matrices', None)
    merge(raw, changes)
    if extra:
        merge(raw, extra)
    for ub in ('UB_ref', 'substrate_ref'):       # usepreviousUB names of matrices not given yet
        if any(ub in t for t in todo):
            run = raw.get('run') or {}
            if run.get('usepreviousUB') == [ub]:
                todo.append(f'run.usepreviousUB: [{ub}] needs ub_matrices.{ub}')
    newfile = newfile or _free_name(config.replace('.yaml', '_advised.yaml'))
    if os.path.abspath(newfile) == os.path.abspath(config) or os.path.exists(newfile):
        raise FileExistsError(f'{newfile} exists (or is the original): give another newfile')
    if drop_sequence:
        raw.pop('sequence', None)
    with open(newfile, 'w') as f:
        yaml.safe_dump(raw, f, sort_keys=False, allow_unicode=True, width=110)
    try:
        IB.check_config(IB.load_config(newfile), verbose=False)
    except Exception as e:
        todo.append(f'check_config: {e}')
    if quiet:
        return newfile, todo
    if todo:
        print('to fill in by hand in', newfile, ':\n  ' + '\n  '.join(todo))
    return newfile


# ----------------------------------------------------------------------------------------------------------------------
#  advice
# ----------------------------------------------------------------------------------------------------------------------
class Advice:
    """result of advise(): method, steps (text), config (changes of the indexing YAML), execution, times, warnings"""

    def __init__(self):
        self.method = ''
        self.why: List[str] = []
        self.steps: List[str] = []
        self.config: dict = {}
        self.execution: dict = {}
        self.times: dict = {}
        self.warnings: List[str] = []
        self.materials: Dict[str, dict] = {}
        self.history: List[dict] = []
        self.profile: Optional[str] = None
        self.detection: Optional[dict] = None

    def config_yaml(self) -> str:
        import yaml
        return yaml.safe_dump(self.config, sort_keys=False, default_flow_style=None, width=110)

    def __str__(self) -> str:
        out = [f'METHOD: {self.method}']
        if self.profile:
            out.append(f"USER: profile {self.profile}, {PROFILES[self.profile]['name']}")
        out += ['', 'Why:'] + [f'  - {w}' for w in self.why]
        out += ['', 'Materials:']
        for k, p in self.materials.items():
            out.append(f"  - {k}: class {p['class']}, candidates per pair L(3) ~{p['L3']}, L(4) ~{p['L4']}, "
                       f"~{p['N_th']} spots per grain up to e_max_MR")
        if self.history:
            out += ['', 'Previous analyses of similar data (records):']
            for r in self.history:
                res = ', '.join(f'{k} {r[k]}' for k in ('recall', 'indexed_fraction', 'time_per_image_cpu_s')
                                if r.get(k) is not None)
                out.append(f"  - [{r.get('outcome', '?')}] {r.get('id')}: {r.get('method')}, "
                           f"{r.get('grains_per_image', '?')} grains/image ({res}) {r.get('comment', '')}".rstrip())
        out += ['', 'Steps:'] + [f'  {i + 1}. {s}' for i, s in enumerate(self.steps)]
        out += ['', 'Changes of configs/indexing.yaml:'] + ['  ' + x for x in self.config_yaml().splitlines()]
        if self.execution:
            out += ['', 'Computing:'] + [f'  {k} = {v!r}' for k, v in self.execution.items()]
        if self.times:
            out += ['', 'Time (order of magnitude, within a factor ~3):'] + [f'  {k}: {v}' for k, v in self.times.items()]
        if self.warnings:
            out += ['', 'Warnings:'] + [f'  ! {w}' for w in self.warnings]
        return '\n'.join(out)

    __repr__ = __str__


def _hms(seconds: float) -> str:
    if seconds < 60:
        return f'{seconds:.0f} s'
    if seconds < 3600:
        return f'{seconds / 60:.0f} min'
    if seconds < 48 * 3600:
        return f'{seconds / 3600:.1f} h'
    return f'{seconds / 86400:.1f} days'


def _on_shared_workstation() -> bool:
    return _is_workstation()


def _cpus(name: str, local_cpus: Optional[int]) -> int:
    c = RESOURCES[name]['cpus']
    if c is None:
        c = local_cpus or (32 if _on_shared_workstation() else max((os.cpu_count() or 2) - 1, 1))
    return int(c)


def advise(materials: Union[str, Sequence[str]], grains_per_image: Optional[int] = None,
           grains_in_map: Optional[int] = None, grain_size: Union[str, float, None] = None, nb_points: int = 1,
           exposure: str = 'normal', substrate: Optional[str] = None, spots_per_image: Optional[int] = None,
           resources: Sequence[str] = ('local',), classifier_models: Sequence[str] = (), twins: bool = False,
           local_cpus: Optional[int] = None, dictmaterials=None, simulate: bool = True,
           detector: Optional[str] = None, exposure_time: Optional[float] = None,
           use_records: bool = True, max_wall_hours: Optional[float] = None,
           method: Optional[str] = None, profile: Optional[str] = None,
           detect: Union[bool, dict] = False) -> Advice:
    """recommendation of an indexing method, parameters, notebooks and resource (see the module docstring).
    detector (CCDLabel) and exposure_time (s) are used to find records of previous analyses of similar data
    (use_records: records of load_db(): their outcome, parameters, spots per image and times come before the rules).
    max_wall_hours: time budget of the map on the best resource given (default RULES['max_wall_s']): when the
    proposed workflow is longer, cheaper workflows are tried (pairs then refine on cpu or GPU nodes, subset then
    grain-cluster refinement, seeds + neighbours) and the first one within the budget is proposed.
    method: force a workflow (keys of METHODS), e.g. to compare.
    profile: who runs the analysis (PROFILES): 'A' home laboratory, 'B' external user on ESRF resources, 'C' BM32
    staff; it limits the resources (those not allowed are dropped with a warning) and, when resources is left to
    its default, gives them.
    detect: True (or the dict of detect_resources()) tests this computer: profile guessed when not given, resources
    actually reachable (GPU usable by torch, SLURM partitions allowed), cpus usable (quota, memory) and speed of
    one core, which scales the local wall times"""
    adv = Advice()
    det = None
    if detect:
        det = detect if isinstance(detect, dict) else detect_resources()
        profile = profile or det['profile']
    resources = [_resource_name(r) for r in resources]     # host name of the workstation -> 'workstation'
    if profile is not None:
        profile = str(profile).upper()
        if profile not in PROFILES:
            raise ValueError(f'profile: one of {list(PROFILES)} ({PROFILES})')
        allowed = PROFILES[profile]['resources']
        if tuple(resources) == ('local',):          # default: the resources of the profile (or of this computer)
            resources = resources_from_detection(det, profile)[0] if det else list(allowed)
            if not det and profile == 'A':
                adv.warnings.append('a local GPU is assumed for CNN methods: detect=True tests this computer')
        else:
            dropped = [r for r in resources if r not in allowed]
            if dropped:
                adv.warnings.append(f"resources {dropped} not open to profile {profile} "
                                    f"({PROFILES[profile]['name']}): ignored")
            resources = [r for r in resources if r in allowed] or ['local']
        adv.profile = profile
    local_speed = 1.
    shared = _is_workstation(det['hostname']) if det else _on_shared_workstation()
    if det:
        if local_cpus is None:
            local_cpus = min(det['cpus_usable'], 32) if shared else det['cpus_usable']
        sf = (det.get('speed') or {}).get('speed_factor')
        if sf:
            local_speed = min(max(float(sf), 0.2), 5.)
        adv.detection = {k: det[k] for k in ('hostname', 'cpus', 'cpus_usable', 'memory_gb', 'container', 'profile')}
        adv.detection['gpu'] = det['gpu'].get('name') if det['gpu'].get('available') else None
        adv.detection['speed_factor'] = local_speed
        adv.detection['slurm'] = det['slurm'].get('access')
        adv.warnings += [n for n in resources_from_detection(det, profile)[1]]
    inputs = {k: v for k, v in locals().items() if k in inspect.signature(advise).parameters
              and k not in ('method', 'max_wall_hours', 'detect', 'profile')}
    inputs.update(detect=det or False, profile=profile)
    forced = method
    db = load_db() if use_records else {'materials': {}, 'analyses': [], 'rules': {}}
    rules = {**RULES, **(load_db().get('rules') or {})}   # tuned thresholds apply even without the records
    mats = [materials] if isinstance(materials, str) else list(materials)
    if not mats:
        raise ValueError('give at least one material')
    if exposure not in ('normal', 'low', 'very_low'):
        raise ValueError("exposure: 'normal', 'low' or 'very_low'")
    unknown = [r for r in resources if r not in RESOURCES]
    if unknown:
        raise ValueError(f'unknown resources {unknown}: choose among {list(RESOURCES)}')
    classifier_models = set(classifier_models or ())
    profs = {m: material_profile(m, dictmaterials, simulate, db=db) for m in mats}
    if substrate:
        profs_sub = material_profile(substrate, dictmaterials, simulate, db=db)
    adv.materials = dict(profs)
    nb_points = max(int(nb_points or 1), 1)
    is_map = nb_points > 1
    single = grain_size == 'single_crystal'
    size = None if (grain_size is None or single) else float(grain_size)

    # ---------------------------------------------------------------- grains per image and in the map
    g_known = grains_per_image is not None
    if single:
        g = 1. * len(mats)
    elif g_known:
        g = float(max(grains_per_image, 1))
    elif size is not None:
        g = max(1., round(1. / max(size, 0.05) ** 2)) if size < 1 else 1.5   # grains crossing one beam footprint
    else:
        g = 3.
    if grains_in_map is None and size is not None and is_map:
        grains_in_map = max(1, int(nb_points / max(size, 1.) ** 2 * max(g, 1.) / (1. if size >= 1 else g)))
    ratio = (grains_in_map / nb_points) if (grains_in_map and is_map) else None
    if not single and not g_known and size is None:
        adv.warnings.append('grains per image and grain size unknown (3 grains per image assumed): first count the '
                            'grains and their footprints with the grain imaging notebook (no indexing needed)')
    g_mat = {m: max(g / len(mats), 1.) for m in mats}

    # ---------------------------------------------------------------- spots per image
    frac = {'normal': 0.6, 'low': 0.3, 'very_low': 0.12}[exposure]
    sims = similar_records(db, mats, g, detector=detector, exposure_time=exposure_time) if use_records else []
    if spots_per_image is None:
        with_spots = [r for r in sims if r.get('spots_per_image') and r['_score'] < 1.
                      and (exposure_time is None or r.get('exposure_time')) and (exposure == 'normal'
                                                                                 or r.get('exposure') == exposure)]
        if with_spots:
            r = with_spots[0]
            spots_per_image = int(r['spots_per_image'] * g / float(r.get('grains_per_image') or g))
            adv.why.append(f"spots per image ~{spots_per_image} from the record '{r['id']}'")
    n_spots = spots_per_image or int(sum(frac * profs[m]['N_th'] * g_mat[m] for m in mats)
                                     + (frac * profs_sub['N_th'] if substrate else 0) + 10)
    if spots_per_image is None:
        adv.warnings.append(f'spots per image not given: ~{n_spots} assumed from the exposure; give the number '
                            'found by the peak search for better times')

    # ---------------------------------------------------------------- method
    has_gpu = any(RESOURCES[r]['gpu'] for r in resources)
    large_L = any(profs[m]['L3'] > rules['large_L3'] for m in mats)
    very_large = any(profs[m]['class'] == 'very_large' for m in mats)
    crowded = g > rules['crowded_grains_per_image'] or n_spots > rules['crowded_spots_per_image']
    models_ok = all(m in classifier_models for m in mats)
    big_grains = single or (size is not None and size >= rules['big_grain_steps']) or \
        (ratio is not None and ratio < rules['distinct_orientations_ratio'])
    multi = len(mats) > 1

    if single and not multi:
        method = 'known_ub'
        adv.why.append('single crystal: index one image from scratch, then refine its UB matrix on every image')
    elif big_grains and is_map and not multi:
        method = 'neighbours'
        adv.why.append('grains larger than the map step (distinct orientations / images < 0.1): index seeds from '
                       'scratch, then check the UB matrices of the neighbouring points (seconds per image)')
    elif very_large or (big_grains and is_map and multi):
        method = 'subset_then_cluster'
        adv.why.append('large cell or several phases with large grains: index a subset of the images from scratch, '
                       'then grain-cluster refinement completes every grain on all the images')
    elif (crowded or multi or large_L) and has_gpu and models_ok and is_map:
        method = 'pairs_refine'
        adv.why.append('crowded patterns / several phases / costly cell, a GPU and classifier models: '
                       '"pairs, then refine" (cost ~ g, independent of nlutmax and of the cell)')
    elif (crowded or large_L) and models_ok:
        method = 'hklclassifier'
        adv.why.append('the 2D CNN gives set A with known hkl: L restricted to one family, far fewer candidates')
    elif crowded or (large_L and g > 2):
        method = 'zones+triplets'
        adv.why.append('more than 3 grains or a costly cell without classifier model: set A from zone lines and '
                       'triplets (low-index spots, no training)')
    else:
        method = 'lut_intense'
        adv.why.append('few grains and cheap material: angular LUT from scratch with the most intense spots '
                       '(< 1 s per grain for cubic materials)')
    def feasible(meth):
        return {'pairs_refine': models_ok and is_map, 'hklclassifier': models_ok,
                'neighbours': is_map and not multi, 'subset_then_cluster': is_map, 'known_ub': True,
                'zones+triplets': True, 'lut_intense': True}.get(meth, False)
    close = [r for r in sims if r['_score'] <= rules['record_max_score']]
    # records choose among the methods of indexing an image; the workflow of the map (known UB, seeds + neighbours,
    # subset then grain-cluster refinement) is decided by the grain size, the map and the time budget
    if method not in PER_IMAGE_METHODS:
        close = [r for r in close if r.get('method') == method]            # same materials, grains per image within x2
    adopted = None
    good = [r for r in close if r.get('outcome') == 'good' and feasible(r.get('method'))
            and (r.get('method') in PER_IMAGE_METHODS or r.get('method') == method)]
    bad = [r for r in close if r.get('method') == method and r.get('outcome') == 'failed']
    if forced:
        pass
    elif good and (bad or good[0]['method'] != method):
        adopted = good[0]
        adv.why.insert(0, f"record '{adopted['id']}' ({adopted.get('description', '')}): {adopted['method']} worked "
                          f"on similar data (rules alone: {method})")
        method = adopted['method']
    elif good and good[0]['method'] == method:
        adopted = good[0]
        adv.why.insert(0, f"confirmed by the record '{adopted['id']}' ({adopted.get('description', '')})")
    elif bad:
        partial = [r for r in close if r.get('outcome') == 'partial' and feasible(r.get('method'))
                   and r.get('method') in PER_IMAGE_METHODS]
        adv.warnings.append(f"the record '{bad[0]['id']}' failed with {method} on similar data: "
                            f"{bad[0].get('comment', '')}")
        if partial:
            adopted = partial[0]
            adv.why.insert(0, f"record '{adopted['id']}': {adopted['method']} gave a partial result on similar data "
                              f"({adopted.get('comment', '')}), better than {method}")
            method = adopted['method']
    adv.history = [{k: v for k, v in r.items() if not k.startswith('_')} for r in sims[:5]]
    if forced:
        if forced not in METHODS:
            raise ValueError(f'method {forced!r}: one of {list(METHODS)}')
        adv.why.insert(0, f'workflow {forced} asked (rules alone: {method})')
        method = forced
    if twins:
        adv.why.append('twins / variants expected: after indexing, multigrain (notebook 14) assigns the shared spots')
    if exposure != 'normal':
        adv.why.append('low exposure: the risk is false solutions, not time: strict acceptance criteria below')
    adv.method = METHODS[method]
    adv.method_key = method
    adv.inputs = inputs

    # ---------------------------------------------------------------- parameters
    nlut = 3 if large_L or very_large else 4
    setA = {'lut_intense': 10, 'zones+triplets': 'zones+triplets', 'hklclassifier': 'hklclassifier'}.get(method, 10)
    setB = 20 if large_L else 30
    dir_ = {'central spots indices': setA, 'MAXINDEXPROBED': setB, 'nlutmax': nlut, 'AngleTolLUT': 0.2,
            'MATCHINGRATE_ANGLE_TOL': 0.2}
    if method in ('zones+triplets', 'hklclassifier'):
        dir_['proposal nb spots'] = 20 if method == 'hklclassifier' else 10
        dir_['spots set B'] = None
    if method == 'hklclassifier':
        dir_['proposal model'] = 'path/to/{material}_hklnet.pt'
        dir_['proposal min score'] = 0.4
    tol = 0.2
    M = 10 ** 4 if (large_L or exposure != 'normal') else 10 ** 3
    worst = 0
    for m in mats:
        cl = chance_level(profs[m]['N_th'], n_spots, tol, M)
        need = int(math.ceil(cl['best'] + 10))
        worst = max(worst, need)
        if exposure != 'normal':
            adv.warnings.append(f"{m}: a wrong orientation can match ~{cl['best']:.0f} spots by chance (N={n_spots},"
                                f" tol {tol} deg): require at least {need} matched spots")
        expected = frac * profs[m]['N_th']
        if expected < need:
            adv.warnings.append(f'{m}: ~{expected:.0f} spots expected per grain, close to or below the chance '
                                f'level ({need}): results not reliable, lower e_max_MR, increase the exposure, or '
                                'index only with known orientations (neighbours / grain-cluster refinement)')
    dir_['MinimumNumberMatches'] = max(10, worst)
    if adopted and adopted.get('parameters'):
        from LaueTools import indexing_batch as IB
        for k, v in adopted['parameters'].items():
            if k in IB.DEFAULT_CONFIG['indexing']['dict_indexrefine']:
                dir_[k] = v
    indexing = {'e_max_MR': 19 if not very_large else 17, 'e_max': 22, 'nbGrainstoFind': int(round(g_mat[mats[0]])),
                'dict_indexrefine': dir_}
    if exposure != 'normal' or large_L:
        indexing['solution_criteria'] = [[19, 0.2, max(10, worst)], [22, 0.15, max(12, worst)]]
        indexing['solution_reject'] = True
    if adopted and (adopted.get('parameters') or {}).get('MAXNBSPOTS'):
        indexing['MAXNBSPOTS'] = adopted['parameters']['MAXNBSPOTS']
    if very_large:
        indexing['refinement_steps'] = [[17, 0.3, 10], [20, 0.2, 12], [22, 0.15, 15]]
    cfg = {'material': {'key_material': mats[0]}, 'indexing': indexing}
    run = {}
    if method == 'known_ub':
        run = {'usepreviousUB': ['UB_ref'], 'skipindexing': False}
        cfg['ub_matrices'] = {'UB_ref': '3x3 UB matrix of the test image (.fit file)'}
    elif method == 'neighbours':
        seed_step = int(min(max(2, (size or 6) / 2), 10))
        run = {'usepreviousUB': 'neighbours',
               'neighbours': {'seed_step': seed_step, 'radius': 2, 'min_nb_matches': max(30, worst)}}
    if run:
        cfg['run'] = run
    if multi or substrate:
        order = sorted(mats, key=lambda m: profs[m]['L3'])     # cheap material first: its spots are removed
        steps = []
        if substrate:
            steps.append({'name': 'substrate', 'key_material': substrate, 'nbGrainstoFind': 1,
                          'usepreviousUB': ['substrate_ref'], 'skipindexing': True, 'remove_spots': True})
            cfg['ub_matrices'] = {'substrate_ref': '3x3 UB matrix of the substrate (.fit file of a test image)'}
        for m in order:
            steps.append({'name': m, 'key_material': m, 'nbGrainstoFind': int(math.ceil(g_mat[m])),
                          'dict_indexrefine': {'nlutmax': 3 if profs[m]['L3'] > rules['large_L3'] else 4}})
        cfg['sequence'] = {'strategy': 'ordered', 'max_grains': int(math.ceil(g)) + (1 if substrate else 0),
                           'max_grains_per_material': {m: int(math.ceil(g_mat[m])) for m in mats},
                           'min_gain_indexed_spots': 8, 'steps': steps}
        if len(order) > 1:
            adv.why.append(f"sequence of materials {' -> '.join(order)}: the material with fewer candidates per "
                           'pair first, its spots removed before the costly one')
    adv.config = cfg

    # ---------------------------------------------------------------- steps (notebooks)
    st = adv.steps
    st.append(f"peak search of the map: {NOTEBOOKS['peaksearch']} (or {NOTEBOOKS['quickstart']} for a first map)")
    if not single and not g_known and size is None and is_map:
        st.append(f"count grains and footprints: {NOTEBOOKS['grainimaging']}")
    if method in ('known_ub',) or substrate:
        st.append('index one test image from scratch (notebook 1, RUN_BATCH = False) and copy its UB matrix into '
                  'ub_matrices')
    if very_large and not is_map:
        st.append(f"if the lattice parameters are not known well: unknown-cell method {NOTEBOOKS['12']}")
    seq_nb = '1c' if multi else ('1b' if substrate else '1')
    nb = {'known_ub': seq_nb, 'neighbours': '1d', 'subset_then_cluster': seq_nb, 'hklclassifier': seq_nb,
          'zones+triplets': seq_nb, 'lut_intense': seq_nb, 'pairs_refine': None}[method]
    if method == 'pairs_refine':
        seq_pr = ((adopted or {}).get('parameters') or {}).get('sequence') or \
            [(m, int(math.ceil(g_mat[m]))) for m in sorted(mats, key=lambda m: profs[m]['L3'])]
        st.append('index the map with LaueTools.indexing_pairs_refine: index_map(config, models, sequence=' +
                  repr([tuple(x) for x in seq_pr]) +
                  ") on a GPU machine, or submit_map(..., partition='magnifix', gres='gpu:1') from jupyter-slurm")
    else:
        if method == 'subset_then_cluster':
            k = max(3, int(round(math.sqrt(nb_points / 400.))))
            st.append(f'{NOTEBOOKS[nb]} on a subset: one image every {k} points in each direction '
                      f'(selection: image_indices), test 1 image first (RUN_BATCH = False)')
        elif method == 'neighbours':
            st.append(f'{NOTEBOOKS[nb]}: check the seeds first (seed pass, validated seeds), then the whole map')
        else:
            st.append(f'{NOTEBOOKS[nb]}: test on 1 image (RUN_BATCH = False), check the grains found, then the batch')
    if is_map and not single:
        st.append(f"grain-cluster refinement (stage 2, completes each grain on all the images): {NOTEBOOKS['11']} "
                  "or cluster_strain_refinement (CSR), with SPOT_REJECTION = 'lmeds+rls'")
    if twins:
        st.append(f"twins / variants: {NOTEBOOKS['14']}")
    st.append(f"maps and error bars: {NOTEBOOKS['2']} (strain_uncertainty: error bars of strain and orientation)")
    if is_map and not single:
        st.append(f"grains: {NOTEBOOKS['3']}")

    # ---------------------------------------------------------------- times and resource
    def per_image(gpu: bool) -> float:
        t = 0.
        if substrate:
            t += time_per_image('known_ub', profs_sub, 1, n_spots)
        for m in mats:
            meth = {'known_ub': 'known_ub', 'neighbours': 'neighbours', 'subset_then_cluster': 'lut',
                    'pairs_refine': 'pairs_refine', 'hklclassifier': 'hklclassifier', 'zones+triplets': 'lut',
                    'lut_intense': 'lut'}[method]
            t += time_per_image(meth, profs[m], g_mat[m], n_spots, setB,
                                nlut if profs[m]['L3'] > rules['large_L3'] else 4, gpu)
        return t

    t_img = per_image(False)
    timed = [r for r in close if r.get('method') == method and r.get('time_per_image_cpu_s')]
    if timed:
        r = timed[0]
        t_rec = float(r['time_per_image_cpu_s']) * g / float(r.get('grains_per_image') or g)
        adv.times['per image, 1 cpu (cost model)'] = _hms(t_img)
        adv.why.append(f"time per image from the record '{r['id']}' (measured {r['time_per_image_cpu_s']} s, "
                       f"{r.get('grains_per_image', '?')} grains/image)")
        t_img = t_rec
    if method == 'neighbours':
        nseeds = nb_points / max(cfg['run']['neighbours']['seed_step'], 1) ** 2
        scratch = sum(time_per_image('lut', profs[m], g_mat[m], n_spots, setB, nlut) for m in mats)
        total = nseeds * scratch + nb_points * t_img
        adv.times['per seed image (from scratch)'] = _hms(scratch)
    elif method == 'subset_then_cluster':
        k = max(3, int(round(math.sqrt(nb_points / 400.))))
        total = nb_points / k ** 2 * t_img + nb_points * sum(g_mat.values()) * rules['fit_time_s']   # subset + stage 2 fits
    else:
        total = nb_points * t_img
    adv.times['per image, 1 cpu'] = _hms(t_img)
    if is_map and not single and method != 'subset_then_cluster':
        stage2 = nb_points * sum(g_mat.values()) * rules['fit_time_s']    # grain-cluster refinement: ~1 fit per grain, image
        adv.times['grain-cluster refinement, cpu time (not in the totals)'] = _hms(stage2)
    adv.times['whole map, cpu time' if is_map else 'total, cpu time'] = _hms(total)
    gpu_method = method in ('pairs_refine', 'hklclassifier')
    choices = []
    for r in resources:
        if r == 'jupyter-slurm':
            continue
        R = RESOURCES[r]
        if R['slurm'] and 'jupyter-slurm' not in resources:
            continue
        ncpu = _cpus(r, local_cpus)
        if method == 'pairs_refine' and R['slurm']:
            ncpu = min(ncpu, 192)                      # submit_map: one job on one node
        speed = 1. if R['slurm'] or r == 'workstation' else local_speed   # local: speed of 1 core measured
        if R['gpu'] and gpu_method:
            speed = 3.     # CNN predictions and matching rates on the GPU (pairs, then refine benchmark)
        wall = total / (ncpu * EFFICIENCY * speed)
        choices.append((r, ncpu, wall))
    if not choices:
        choices = [('local', _cpus('local', local_cpus), total / (_cpus('local', local_cpus) * EFFICIENCY))]
        adv.warnings.append('SLURM resources need a jupyter-slurm session (or a machine with sbatch) to submit '
                            'the jobs: computing time given for this computer')

    def rank(c):
        r, ncpu, wall = c
        R = RESOURCES[r]
        local_ok = not R['slurm'] and wall < rules['local_max_wall_s']
        gpu_pen = 0 if (R['gpu'] == gpu_method or not R['gpu']) else 1
        return (0 if local_ok else 1, gpu_pen if wall < 4 * 3600 else 0, wall if wall > rules['local_max_wall_s'] else 0,
                R['cpus'] or 0, r != 'workstation')
    best = min(choices, key=rank)
    r, ncpu, wall = best
    if gpu_method and not RESOURCES[r]['gpu'] and has_gpu:
        gpus = [c for c in choices if RESOURCES[c[0]]['gpu']]
        if gpus and min(gpus, key=lambda c: c[2])[2] < 2 * wall:
            best = min(gpus, key=lambda c: c[2])
            r, ncpu, wall = best
    R = RESOURCES[r]
    adv.times[f"{'whole map' if is_map else 'total'}, wall time on {r}"] = _hms(wall)
    for c in sorted(choices, key=lambda c: c[2]):
        if c[0] != r:
            adv.times[f'  (on {c[0]}: {c[1]} cpus)'] = _hms(c[2])
    if R['slurm']:
        nchunks = max(1, int(math.ceil(wall / rules['slurm_chunk_s'])))
        if method == 'pairs_refine':
            gres = {'magnifix-h200': 'gpu:nvidia_h200:1', 'magnifix-l40s': 'gpu:nvidia_l40s:1'}.get(r)
            adv.execution = {'submit_map': dict(partition=RESOURCE_PARTITION.get(r, 'magnifix'), gres=gres,
                                                cpus=192 if gres is None else ncpu, time_limit=_slurm_time(wall))}
        else:
            adv.execution = {'EXECUTION': 'slurm', 'SLURM_MACHINE': r, 'SLURM_CPUS': ncpu,
                             'SLURM_TIME': _slurm_time(wall / nchunks), 'NCHUNKS': nchunks}
    elif method == 'pairs_refine':
        adv.execution = {'index_map': dict(nb_cpus=ncpu)}
        if r == 'workstation' or (r.startswith('local') and shared):
            adv.warnings.append('the workstation is shared: tell colleagues before a long run, keep nb_cpus <= 32')
    else:
        adv.execution = {'EXECUTION': 'local', 'NB_CPUS': ncpu}
        if r == 'workstation' or (r.startswith('local') and shared):
            adv.warnings.append('the workstation is shared: tell colleagues before a long run, keep NB_CPUS <= 32, prefer '
                                'SLURM for whole maps')
    adv.execution['resource'] = f"{r}: {R['desc']}"
    dr = (adv.config.get('indexing') or {}).get('dict_indexrefine') or {}
    if method == 'hklclassifier' and dr:      # where the CNN predictions run
        dr['proposal device'] = 'cuda' if R['gpu'] else 'cpu'
    if adv.profile == 'A' and not R['slurm']:
        adv.steps.append('home laboratory: set RAW_DATA_FOLDER to your copy of the images (or of the .cor files) '
                         'and OUTPUT_ROOT to a writable folder in the first cell of the notebook')
    adv.resource, adv.wall_s, adv.cpu_s = r, wall, total
    if gpu_method and not R['gpu']:
        adv.warnings.append('no GPU in the chosen resource: CNN predictions on the cpus (slower, ~0.5 s per image)')
    if method in ('pairs_refine', 'hklclassifier') and not models_ok:
        adv.warnings.append('a classifier model is missing for ' + ', '.join(m for m in mats if m not in
                            classifier_models) + ': train one (LaueTools/hklclassifier/README.md) or use zones+triplets')
    if method in ('zones+triplets', 'lut_intense') and (crowded or large_L) and not models_ok:
        adv.warnings.append('a trained hklclassifier model (one per material and detector geometry) would make this '
                            'map faster and more complete: see LaueTools/hklclassifier/README.md')
    if very_large:
        adv.warnings.append('large cell: never index every image from scratch; refinement with an energy ramp '
                            '(refinement_steps)')
    if grains_per_image is not None and method not in ('known_ub', 'neighbours'):
        adv.warnings.append('nbGrainstoFind / max_grains: ask the true number of grains; each missing grain costs '
                            'a full exploration of set A x set B')
    adv.notebook = nb
    adv.seed_step = (cfg.get('run') or {}).get('neighbours', {}).get('seed_step')

    if det and forced is None and is_map and not det['slurm'].get('access') and profile in ('B', 'C') \
            and not R['slurm'] and wall > rules['local_max_wall_s']:
        a3 = advise(**{**inputs, 'detect': False, 'resources': list(PROFILES[profile]['resources']),
                       'local_cpus': 64}, max_wall_hours=max_wall_hours)
        if a3.wall_s < wall / 2:
            adv.warnings.insert(0, f'{_hms(wall)} on this computer: from a jupyter-slurm session '
                                   f'(https://jupyter-slurm.esrf.fr) {a3.method} would take {_hms(a3.wall_s)} on '
                                   f'{a3.resource}: run the advisor again there')
    # ---------------------------------------------------------------- time budget: cheaper workflow if too long
    budget = (max_wall_hours * 3600.) if max_wall_hours else rules['max_wall_s']
    if forced is None and is_map and wall > budget:
        alternatives = [m for m in ('pairs_refine', 'neighbours', 'subset_then_cluster')
                        if m != method and feasible(m)]
        tried = []
        for alt in alternatives:
            a2 = advise(method=alt, max_wall_hours=max_wall_hours, **inputs)
            tried.append((alt, a2.wall_s))
            if a2.wall_s <= budget:
                a2.why.insert(0, f'{method} would take {_hms(wall)} on the resources given ({r}), more than the '
                                 f'budget {_hms(budget)}: {alt} takes {_hms(a2.wall_s)} on {a2.resource}')
                a2.why[1] = a2.why[1].replace('asked', 'chosen for the time budget')
                return a2
        adv.warnings.insert(0, f'{_hms(wall)} on {r}: more than the budget {_hms(budget)}; other workflows: ' +
                            (', '.join(f'{m} {_hms(w)}' for m, w in tried) or 'none possible with these answers') +
                            '. More resources (SLURM via jupyter-slurm, GPU), a classifier model, or index a part '
                            'of the map (selection: image_range / roi)')
    return adv


def _slurm_time(seconds: float) -> str:
    s = int(min(max(seconds * 1.5 + 600, 1800), 72 * 3600))   # margin x1.5 + 10 min
    return f'{s // 3600}:{(s % 3600) // 60:02d}:00'


# ----------------------------------------------------------------------------------------------------------------------
#  front ends: terminal questions, notebook form
# ----------------------------------------------------------------------------------------------------------------------
QUESTIONS = [
    ('profile', "who runs the analysis: A home laboratory, B external user on ESRF resources, C BM32 staff, "
                "auto: test this computer", 'auto'),
    ('materials', 'materials (keys, comma separated, e.g. Cu or Zr,Cr)', 'Cu'),
    ('substrate', 'single-crystal substrate key (empty: none)', ''),
    ('nb_points', 'nb of images in the map (1: one image)', '1'),
    ('grain_size', "grain size: 'single_crystal', or diameter in map steps (0.3, 1, 10...), empty: unknown", ''),
    ('grains_per_image', 'grains per image, all phases (empty: unknown)', ''),
    ('grains_in_map', 'distinct grains in the whole map (empty: unknown)', ''),
    ('exposure', "exposure: normal, low or very_low", 'normal'),
    ('exposure_time', 'exposure time per image in s (empty: unknown)', ''),
    ('detector', 'detector CCDLabel, e.g. sCMOS, EIGER_4MCdTe (empty: unknown)', ''),
    ('spots_per_image', 'spots per image after the peak search (empty: unknown)', ''),
    ('resources', 'resources, comma separated, among ' + ', '.join(RESOURCES) + ' (auto: those of the profile '
                  'reachable from here)', 'auto'),
    ('classifier_models', 'materials with a trained hklclassifier model (comma separated, empty: none)', ''),
    ('twins', 'twins or variants expected (y/n)', 'n'),
]


def _parse(answers: Dict[str, str]) -> dict:
    def lst(s):
        return [x.strip() for x in str(s).split(',') if x.strip()]

    def num(s, f=int):
        s = str(s).strip()
        return f(s) if s else None
    gs = str(answers.get('grain_size', '')).strip()
    return dict(materials=lst(answers['materials']), substrate=answers.get('substrate') or None,
                nb_points=num(answers.get('nb_points', '1')) or 1,
                grain_size=('single_crystal' if gs.startswith('single') else num(gs, float)),
                grains_per_image=num(answers.get('grains_per_image', '')),
                grains_in_map=num(answers.get('grains_in_map', '')),
                exposure=str(answers.get('exposure', 'normal')).strip() or 'normal',
                spots_per_image=num(answers.get('spots_per_image', '')),
                resources=[r for r in lst(answers.get('resources', 'auto')) if r != 'auto'] or ['local'],
                profile=(None if str(answers.get('profile', 'auto')).strip().lower() in ('', 'auto')
                         else str(answers['profile']).strip().upper()),
                detect=str(answers.get('profile', 'auto')).strip().lower() in ('', 'auto')
                or str(answers.get('resources', 'auto')).strip().lower() in ('', 'auto'),
                classifier_models=lst(answers.get('classifier_models', '')),
                twins=str(answers.get('twins', 'n')).strip().lower().startswith('y'),
                exposure_time=num(answers.get('exposure_time', ''), float),
                detector=str(answers.get('detector', '')).strip() or None)


def ask() -> Advice:
    """questions in the terminal, then the advice"""
    print('LaueTools indexing advisor (Enter: default in brackets)\n')
    print('resources:\n' + '\n'.join(f'  {k:14s} {v["desc"]}' for k, v in RESOURCES.items()) + '\n')
    answers = {}
    for key, text, default in QUESTIONS:
        a = input(f'{text} [{default}]: ').strip()
        answers[key] = a if a else default
    adv = advise(**_parse(answers))
    print('\n' + str(adv))
    return adv


def widget():
    """form in a notebook (ipywidgets): fill in, press 'Advise'"""
    import ipywidgets as W
    from IPython.display import display
    from LaueTools import dict_LaueTools as DictLT
    keys = sorted(DictLT.dict_Materials)
    w = dict(
        materials=W.TagsInput(value=['Cu'], allowed_tags=keys, description='materials')
        if hasattr(W, 'TagsInput') else W.Text(value='Cu', description='materials'),
        substrate=W.Dropdown(options=[''] + keys, value='', description='substrate'),
        nb_points=W.IntText(value=1, description='images'),
        grain_size=W.Text(value='', description='grain size', placeholder="'single_crystal' or steps, e.g. 0.5"),
        grains_per_image=W.Text(value='', description='grains/image', placeholder='empty: unknown'),
        grains_in_map=W.Text(value='', description='grains/map', placeholder='empty: unknown'),
        exposure=W.Dropdown(options=['normal', 'low', 'very_low'], value='normal', description='exposure'),
        spots_per_image=W.Text(value='', description='spots/image', placeholder='empty: unknown'),
        profile=W.Dropdown(options=[('auto: test this computer', 'auto'), ('A home laboratory', 'A'),
                                    ('B external user, ESRF resources', 'B'), ('C BM32 staff', 'C')],
                           value='auto', description='user'),
        resources=W.SelectMultiple(options=['auto'] + list(RESOURCES), value=['auto'], description='resources',
                                   rows=7),
        classifier_models=W.Text(value='', description='CNN models', placeholder='materials, e.g. Zr,Cr'),
        twins=W.Checkbox(value=False, description='twins / variants'),
        exposure_time=W.Text(value='', description='exposure (s)', placeholder='empty: unknown'),
        detector=W.Text(value='', description='detector', placeholder='CCDLabel, e.g. sCMOS'),
    )
    out = W.Output()
    button = W.Button(description='Advise', button_style='success')

    def on_click(_):
        out.clear_output()
        mats = w['materials'].value
        answers = {k: (','.join(v.value) if isinstance(v.value, (list, tuple)) else v.value) for k, v in w.items()}
        answers['materials'] = ','.join(mats) if isinstance(mats, (list, tuple)) else mats
        answers['twins'] = 'y' if w['twins'].value else 'n'
        with out:
            try:
                print(advise(**_parse(answers)))
            except Exception as e:
                print('error:', e)
    button.on_click(on_click)
    display(W.VBox(list(w.values()) + [button, out]))


def records_cli(argv: Sequence[str]) -> int:
    """lauetools-advisor records|material ...: management of the records without python (see main())"""
    import yaml
    p = argparse.ArgumentParser(prog='lauetools-advisor', description='records of previous analyses and materials '
                                f'of the indexing advisor (personal file: {user_db_path()})')
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('list', help='records (all files of db_paths) as a table')
    a.add_argument('--materials', default='', help='only records with one of these materials (comma separated)')
    sub.add_parser('summary', help='per materials and method: outcomes, grains per image, time, recall')
    sub.add_parser('files', help='records files read, in order')
    a = sub.add_parser('show', help='one record (YAML)')
    a.add_argument('id')
    a = sub.add_parser('harvest', help='draft a record from an indexed map (configs/indexing.yaml); --add stores it')
    a.add_argument('config')
    a.add_argument('--fit-folder', default=None)
    a.add_argument('--id', dest='record_id', default=None)
    a.add_argument('--method', default=None)
    a.add_argument('--outcome', choices=OUTCOMES, default=None)
    a.add_argument('--description', default='', help='kind of data, no names')
    a.add_argument('--comment', default='')
    a.add_argument('--resource', default=None)
    a.add_argument('--nb-cpus', type=int, default=None)
    a.add_argument('--wall-time', type=float, default=None, help='s')
    a.add_argument('--exposure-time', type=float, default=None, help='s per image')
    a.add_argument('--add', action='store_true', help='store it in the personal file (or --file)')
    a.add_argument('--file', default=None)
    a = sub.add_parser('add', help='add the records of a YAML file (one record or a list) to the personal file')
    a.add_argument('yamlfile')
    a.add_argument('--file', default=None)
    a.add_argument('--replace', action='store_true')
    a = sub.add_parser('set', help='change fields of a record: set ID outcome=failed comment="false grains"')
    a.add_argument('id')
    a.add_argument('fields', nargs='+')
    a.add_argument('--file', default=None)
    a = sub.add_parser('remove', help='remove a record')
    a.add_argument('id')
    a.add_argument('--file', default=None)
    a = sub.add_parser('check', help='check records files (default: all of them)')
    a.add_argument('files', nargs='*')
    a = sub.add_parser('merge', help='copy the records of a file into another one (e.g. personal -> team file)')
    a.add_argument('source')
    a.add_argument('destination')
    a.add_argument('--replace', action='store_true')
    a.add_argument('--outcomes', default=','.join(OUTCOMES))
    a = sub.add_parser('measure', help='measure the candidates per pair and spots of a material (simulation)')
    a.add_argument('material')
    a.add_argument('--add', action='store_true', help='store the result in the personal file (or --file)')
    a.add_argument('--file', default=None)
    args = p.parse_args(list(argv))
    try:
        import pandas as pd
        pd.set_option('display.width', 200)
        pd.set_option('display.max_columns', 30)
    except ImportError:
        pass
    if args.cmd == 'list':
        print(records_table([m for m in args.materials.split(',') if m] or None).to_string())
    elif args.cmd == 'summary':
        print(records_summary().to_string())
    elif args.cmd == 'files':
        for f in db_paths():
            print(('  ' if os.path.isfile(f) else '  (missing) ') + f)
    elif args.cmd == 'show':
        r = [r for r in load_db()['analyses'] if r['id'] == args.id]
        if not r:
            print(f'no record {args.id}')
            return 1
        print(yaml.safe_dump(r[0], sort_keys=False, allow_unicode=True, width=110))
    elif args.cmd == 'harvest':
        rec = record_from_map(args.config, fit_folder=args.fit_folder, record_id=args.record_id, method=args.method,
                              outcome=args.outcome, description=args.description, comment=args.comment,
                              resource=args.resource, nb_cpus=args.nb_cpus, wall_time_s=args.wall_time,
                              exposure_time=args.exposure_time)
        print(yaml.safe_dump(rec, sort_keys=False, allow_unicode=True, width=110))
        problems = check_record(rec)
        print('problems:', '; '.join(problems) if problems else 'none')
        if args.add:
            if problems:
                print('not added: fix the problems (e.g. --outcome, --description)')
                return 1
            print('added to', add_record(rec, path=args.file))
    elif args.cmd == 'add':
        d = _read_yaml(args.yamlfile)
        recs = d.get('analyses', d) if isinstance(d, dict) else d
        recs = [recs] if isinstance(recs, dict) else recs
        for r in recs:
            print(r.get('id'), '->', add_record(r, path=args.file, replace=args.replace))
    elif args.cmd == 'set':
        fields = {}
        for f in args.fields:
            k, _, v = f.partition('=')
            fields[k] = yaml.safe_load(v)
        print(yaml.safe_dump(update_record(args.id, path=args.file, **fields), sort_keys=False, allow_unicode=True))
    elif args.cmd == 'remove':
        print('removed', remove_record(args.id, path=args.file).get('id'))
    elif args.cmd == 'check':
        bad = 0
        for f in args.files or [f for f in db_paths() if os.path.isfile(f)]:
            errors = check_db(f)
            bad += len(errors)
            print(f, ': ok' if not errors else ':\n  ' + '\n  '.join(errors))
        return 1 if bad else 0
    elif args.cmd == 'merge':
        print(merge_records(args.source, args.destination, outcomes=args.outcomes.split(','), replace=args.replace))
    elif args.cmd == 'measure':
        values = measure_material(args.material)
        print(args.material, values)
        if args.add:
            print('added to', add_material(args.material, values, path=args.file))
    return 0


def main(argv=None):
    """lauetools-advisor: questions in the terminal, or the answers as options (--materials Zr,Cr --nb-points ...);
    lauetools-advisor records ... (list, summary, files, show, harvest, add, set, remove, check, merge, measure):
    management of the records, see records_cli(); lauetools-advisor resources: test of this computer"""
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'resources':
        q = argparse.ArgumentParser(prog='lauetools-advisor resources',
                                    description='test of the resources reachable from this computer')
        q.add_argument('--no-slurm', action='store_true', help='do not probe SLURM through ssh')
        q.add_argument('--no-benchmark', action='store_true', help='do not time one matching rate')
        q.add_argument('--profile', default=None, choices=list(PROFILES), help='resources for this profile')
        q.add_argument('--workstation', default=None, help='host name of the shared GPU workstation (else '
                       'LAUETOOLS_WORKSTATION)')
        o = q.parse_args(argv[1:])
        if o.workstation is not None:
            set_workstation(o.workstation)
        d = detect_resources(probe_slurm=not o.no_slurm, benchmark=not o.no_benchmark)
        if o.profile:
            d = {**d, 'profile': o.profile, 'profile_reason': 'given'}
            d['resources'], d['notes'] = resources_from_detection(d, o.profile)
        print(format_detection(d))
        return d
    if argv and argv[0] in ('records', 'record', 'material'):
        rest = argv[1:]
        if argv[0] == 'material' and rest and rest[0] != 'measure':
            rest = ['measure'] + rest
        return records_cli(rest)
    p = argparse.ArgumentParser(description='LaueTools indexing advisor: method, parameters, notebooks, resource')
    for key, text, default in QUESTIONS:
        p.add_argument('--' + key.replace('_', '-'), dest=key, default=None, help=f'{text} (default {default})')
    p.add_argument('--max-wall-hours', type=float, default=None, help='time budget of the map (default 12 h)')
    p.add_argument('--method', default=None, choices=list(METHODS), help='force a workflow')
    p.add_argument('--config', default=None, help='indexing.yaml of the map (with --write)')
    p.add_argument('--workstation', default=None, help='host name of the shared GPU workstation of the beamline '
                   '(else LAUETOOLS_WORKSTATION)')
    p.add_argument('--write', action='store_true', help='write <config>_advised.yaml and advice_<notebook>.yaml '
                   '(ADVICE of the notebook)')
    args = vars(p.parse_args(argv))
    extra = {k: args.pop(k) for k in ('max_wall_hours', 'method', 'config', 'write', 'workstation')}
    if extra['workstation'] is not None:
        set_workstation(extra['workstation'])
    if all(v is None for v in args.values()):
        adv = ask()
    else:
        answers = {k: (args[k] if args[k] is not None else d) for k, _, d in QUESTIONS}
        adv = advise(**_parse(answers), max_wall_hours=extra['max_wall_hours'], method=extra['method'])
        print(adv)
    if extra['write']:
        if not extra['config']:
            print('--write needs --config (configs/indexing.yaml of the map, written by the quickstart or STEP 0 of '
                  'an indexing notebook)')
            return adv
        print()
        write_advice(adv, extra['config'])
    return adv


if __name__ == '__main__':
    main()
