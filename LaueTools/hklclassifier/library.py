# -*- coding: utf-8 -*-
"""
Library of trained hkl classifier models: one folder (bookmarked in ~/.lauetools/hklclassifier_settings.json by
set_models_dir(), default ~/.lauetools/hklclassifier_models, or the environment variable
LAUETOOLS_HKLCLASSIFIER_MODELS_DIR) holding the models trained from the GUI (or build_model.py), plus the
models distributed with LaueTools (hklclassifier/models, read only).

Per model <name> in the folder:
    <name>_hklnet.pt        checkpoint (written after each epoch, usable as soon as the 1st epoch is done)
    <name>_info.json        material, detector geometry, training parameters, state of the training job
    <name>.log              log of the training job
    <name>_families.json    hkl class table

A model is valid for ONE material and ONE detector geometry: find_model() picks the best trained model for a
material and a calibration (small calibration differences, ~1 mm, ~20 px, are covered by the training augmentation).

Numpy only (torch is imported only to read the metadata of a checkpoint without _info.json).
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from typing import List, Optional, Sequence

ENV_DIR = 'LAUETOOLS_HKLCLASSIFIER_MODELS_DIR'
ENV_DATA_DIR = 'LAUETOOLS_HKLCLASSIFIER_DATA_DIR'
PACKAGED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
SUFFIX = '_hklnet.pt'
RUNNING_STATES = ('queued', 'simulating', 'training')
# training data (HDF5) size and time: ~ samples per pattern (6-20 grains, k_max 400), bytes per sample
SAMPLES_PER_PATTERN = 135
BYTES_PER_SAMPLE = 3600
TRAIN_SAMPLES_PER_S = 2000       # RTX A6000, bf16
# geometry tolerances of a model (training augmentation: 0.3 mm, 3 px, 0.05 deg sigma)
TOL_DD, TOL_CEN, TOL_ANG = 1.5, 20., 0.3

_INFO_CACHE = {}


def _user_dir() -> str:
    from LaueTools import dict_LaueTools as DictLT
    return DictLT.USER_LAUETOOLS_DIR


def settings_file() -> str:
    """remembered (bookmarked) folders of the library: ~/.lauetools/hklclassifier_settings.json"""
    return os.path.join(_user_dir(), 'hklclassifier_settings.json')


def get_settings() -> dict:
    return read_json(settings_file()) or {}


def _set_setting(key: str, value):
    d = get_settings()
    d[key] = value
    os.makedirs(os.path.dirname(settings_file()), exist_ok=True)
    write_json(settings_file(), d)


def default_models_dir() -> str:
    return os.path.join(_user_dir(), 'hklclassifier_models')


def models_dir(create: bool = True) -> str:
    """folder of the user's trained models: LAUETOOLS_HKLCLASSIFIER_MODELS_DIR, else the bookmarked one
    (set_models_dir()), else ~/.lauetools/hklclassifier_models"""
    d = os.environ.get(ENV_DIR) or get_settings().get('models_dir') or default_models_dir()
    d = os.path.abspath(os.path.expanduser(d))
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def set_models_dir(folder: str) -> str:
    """bookmark the models folder (created if needed, must be writable)"""
    folder = os.path.abspath(os.path.expanduser(folder))
    os.makedirs(folder, exist_ok=True)
    if not os.access(folder, os.W_OK):
        raise PermissionError('folder not writable: %s' % folder)
    _set_setting('models_dir', folder)
    return folder


def default_data_dir() -> str:
    """folder of the temporary training data (several GB, deleted at the end of the training):
    LAUETOOLS_HKLCLASSIFIER_DATA_DIR, else the bookmarked one (set_data_dir()), else the models folder"""
    return os.environ.get(ENV_DATA_DIR) or get_settings().get('data_dir') or models_dir()


def set_data_dir(folder: Optional[str]):
    """bookmark the training data folder (None: follow the models folder)"""
    _set_setting('data_dir', os.path.abspath(os.path.expanduser(folder)) if folder else None)


def check_space(folder: str, nbytes: float, margin: float = 1.2) -> dict:
    """free space (bytes) of the file system of folder (or of its nearest existing parent) vs the data size:
    dict 'free', 'needed' (nbytes * margin), 'ok', 'folder' (existing folder checked)"""
    f = os.path.abspath(os.path.expanduser(folder or '.'))
    while not os.path.isdir(f) and os.path.dirname(f) != f:
        f = os.path.dirname(f)
    try:
        free = shutil.disk_usage(f).free
    except OSError:
        free = 0
    return {'free': free, 'needed': nbytes * margin, 'ok': free >= nbytes * margin, 'folder': f}


def model_paths(name: str, folder: Optional[str] = None) -> dict:
    folder = folder or models_dir()
    base = os.path.join(folder, name)
    return {'file': base + SUFFIX, 'info': base + '_info.json', 'log': base + '.log',
            'families': base + '_families.json'}


def write_json(filename: str, d: dict):
    """atomic write (the GUI may read it at any time)"""
    tmp = filename + '.tmp%d' % os.getpid()
    with open(tmp, 'w') as f:
        json.dump(d, f, indent=1)
    os.replace(tmp, filename)


def read_json(filename: str) -> Optional[dict]:
    try:
        with open(filename) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _info_from_checkpoint(ptfile: str) -> dict:
    """metadata of a checkpoint without _info.json (needs torch, cached)"""
    key = (ptfile, os.path.getmtime(ptfile))
    if key not in _INFO_CACHE:
        import torch
        ck = torch.load(ptfile, map_location='cpu', weights_only=False)
        fam, meta, hist = ck['families'], ck.get('meta', {}), ck.get('history', [])
        _INFO_CACHE[key] = {'material': fam['key_material'], 'latticeparameters': fam['latticeparameters'],
                            'laue_group': fam['laue_group'], 'n_classes': len(fam['classes']),
                            'geometry': meta.get('geometry'), 'simulation': meta.get('simulation'),
                            'epoch': len(hist), 'epochs': len(hist), 'metrics': hist[-1] if hist else {},
                            'state': 'done', 'k_max': ck['cfg'].get('k_max')}
    return dict(_INFO_CACHE[key])


def model_info(ptfile: str = None, infofile: str = None) -> dict:
    """information of a model (from its _info.json if any, else from the checkpoint). 'state' of a job whose
    process has disappeared is 'interrupted'. 'usable': the checkpoint exists"""
    if infofile is None and ptfile is not None and ptfile.endswith(SUFFIX):
        cand = ptfile[:-len(SUFFIX)] + '_info.json'
        infofile = cand if os.path.isfile(cand) else None
    info = read_json(infofile) if infofile else None
    if info is None:
        info = _info_from_checkpoint(ptfile)
        info['name'] = os.path.basename(ptfile)[:-len(SUFFIX)] if ptfile.endswith(SUFFIX) else os.path.basename(ptfile)
        info['file'] = os.path.abspath(ptfile)
    else:
        info['file'] = info.get('file') or (infofile[:-len('_info.json')] + SUFFIX)
        if info.get('state') in RUNNING_STATES and not pid_alive(info.get('pid')):
            info['state'] = 'interrupted'
    info['infofile'] = infofile
    info['usable'] = os.path.isfile(info['file'])
    info['packaged'] = os.path.dirname(os.path.abspath(info['file'])) == PACKAGED_DIR
    return info


def list_models(folders: Optional[Sequence[str]] = None, packaged: bool = True) -> List[dict]:
    """models (and training jobs) of the user's folder and the distributed ones"""
    if folders is None:     # bookmarked folder, + the default one (models trained before a change of folder)
        folders = [models_dir()]
        if os.path.isdir(default_models_dir()) and os.path.abspath(default_models_dir()) != folders[0]:
            folders.append(default_models_dir())
    folders = [os.path.abspath(f) for f in folders]
    if packaged and os.path.isdir(PACKAGED_DIR) and PACKAGED_DIR not in folders:
        folders.append(PACKAGED_DIR)
    out, seen = [], set()
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        names = sorted(os.listdir(folder))
        for fn in names:            # jobs (with or without checkpoint yet)
            if fn.endswith('_info.json'):
                try:
                    info = model_info(infofile=os.path.join(folder, fn))
                except Exception as err:    # noqa: BLE001  a corrupted file must not hide the others
                    print('hklclassifier library: %s ignored (%s)' % (fn, err))
                    continue
                seen.add(os.path.abspath(info['file']))
                out.append(info)
        for fn in names:
            f = os.path.abspath(os.path.join(folder, fn))
            if fn.endswith('.pt') and f not in seen:
                try:
                    out.append(model_info(ptfile=f))
                except Exception as err:    # noqa: BLE001
                    print('hklclassifier library: %s ignored (%s)' % (fn, err))
    return out


def geometry_mismatch(info: dict, calib: Sequence[float], ccdlabel: Optional[str] = None) -> Optional[dict]:
    """differences between the training geometry of a model and the calibration of the data:
    dict 'dd' (mm), 'cen' (px), 'ang' (deg), 'ccd' (bool same detector), 'ok' (within tolerances), 'score'
    (0 = identical). None if unknown"""
    geo = info.get('geometry')
    if not geo or calib is None:
        return None
    c = [float(v) for v in geo['calib']]
    calib = [float(v) for v in calib]
    dd = abs(c[0] - calib[0])
    cen = max(abs(c[1] - calib[1]), abs(c[2] - calib[2]))
    ang = max(abs(c[3] - calib[3]), abs(c[4] - calib[4]))
    same_ccd = ccdlabel is None or geo.get('ccdlabel') is None or geo.get('ccdlabel') == ccdlabel
    ok = same_ccd and dd <= TOL_DD and cen <= TOL_CEN and ang <= TOL_ANG
    return {'dd': dd, 'cen': cen, 'ang': ang, 'ccd': same_ccd, 'ok': ok,
            'score': dd / TOL_DD + cen / TOL_CEN + ang / TOL_ANG + (0 if same_ccd else 100)}


def lattice_range(info: dict) -> Optional[List[List[float]]]:
    """6 (min, max) of the random lattice parameters of the training, None if the nominal lattice only"""
    rg = (info.get('params') or {}).get('lattice_range') or (info.get('simulation') or {}).get('lattice_range')
    if not rg:
        return None
    return [sorted(float(v) for v in r) for r in rg]


def lattice_mismatch(info: dict, latticeparameters: Optional[Sequence[float]]) -> Optional[float]:
    """largest relative difference (%) of the lattice lengths, largest angle difference (deg) / 1 deg ~ 1 %"""
    lp = info.get('latticeparameters')
    if lp is None or latticeparameters is None:
        return None
    lp, ref = [float(v) for v in lp], [float(v) for v in latticeparameters]
    rg = lattice_range(info)
    if rg is not None:      # trained on a range of lattices: distance to the range
        lp = [min(max(r, lo), hi) for r, (lo, hi) in zip(ref, rg)]
    return max([100 * abs(a - b) / b for a, b in zip(lp[:3], ref[:3])] + [abs(a - b) for a, b in zip(lp[3:], ref[3:])])


def find_model(key_material: str, calib: Sequence[float], ccdlabel: Optional[str] = None,
               latticeparameters: Optional[Sequence[float]] = None, folders: Optional[Sequence[str]] = None,
               finished_only: bool = True) -> Optional[dict]:
    """best trained model for this material and detector geometry (None if no model within the tolerances).
    finished_only: skip the models still being trained"""
    best = None
    for info in list_models(folders):
        if info.get('material') != key_material or not info['usable']:
            continue
        if finished_only and info.get('state') != 'done':
            continue
        mis = geometry_mismatch(info, calib, ccdlabel)
        if mis is None or not mis['ok']:
            continue
        lat = lattice_mismatch(info, latticeparameters)
        if lat is not None and lat > 2.:
            continue
        # geometry and lattice first, then the validation accuracy (top-1 0.75 vs 0.10: +1.3)
        score = mis['score'] + (lat or 0.) + 2. * (1. - float((info.get('metrics') or {}).get('top1', 0.5)))
        if best is None or score < best[0]:
            best = (score, info)
    return best[1] if best else None


def unique_name(name: str, folder: Optional[str] = None) -> str:
    """name not used yet in the folder (suffix _2, _3...)"""
    folder = folder or models_dir()
    out, k = name, 2
    while any(os.path.exists(p) for p in model_paths(out, folder).values()):
        out, k = '%s_%d' % (name, k), k + 1
    return out


def default_name(key_material: str, calib: Sequence[float], ccdlabel: Optional[str]) -> str:
    safe = lambda s: ''.join(ch if ch.isalnum() or ch in '-.' else '-' for ch in str(s))
    return unique_name('%s_%s_dd%.0f_%s' % (safe(key_material), safe(ccdlabel or 'detector'), float(calib[0]),
                                            time.strftime('%Y%m%d')))


def estimate(npatterns: int, nval: int, epochs: int) -> dict:
    """rough size (bytes) of the training data and training time (s, GPU)"""
    n = (npatterns + nval) * SAMPLES_PER_PATTERN
    return {'bytes': n * BYTES_PER_SAMPLE, 'samples': n,
            'train_s': epochs * npatterns * SAMPLES_PER_PATTERN / TRAIN_SAMPLES_PER_S}


def start_training(name: str, key_material: str, material_def: Sequence, geometry: dict, params: dict,
                   folder: Optional[str] = None, data_dir: Optional[str] = None,
                   clutter_def: Optional[Sequence] = None) -> dict:
    """launch the training job (build_model.py) in a detached process (it goes on if the GUI is closed)

    :param material_def: dict_Materials entry [key, [a, b, c, alpha, beta, gamma], extinction]
    :param geometry: DetectorGeometry.to_dict()-like: 'calib', 'ccdlabel', 'pixelsize', 'framedim', 'kf_direction'
    :param params: see build_model.py arguments: npatterns, nval, epochs, grains, emin, emax, clutter_material,
                   clutter_grains, k_max, min_visible, workers, keep_data, lattice_range (6 (min, max) of a, b, c,
                   alpha, beta, gamma, or None: lattice of material_def)
    :return: info of the job
    """
    folder = os.path.abspath(folder or models_dir())     # the job runs in this folder: absolute paths
    data_dir = os.path.abspath(data_dir or default_data_dir())
    os.makedirs(data_dir, exist_ok=True)
    est = estimate(params['npatterns'], params.get('nval', 500), params['epochs'])
    space = check_space(data_dir, est['bytes'])
    if not space['ok']:
        raise OSError('not enough disk space in %s for the training data: %.1f GB needed, %.1f GB free. '
                      'Choose another data folder or fewer patterns.' % (data_dir, space['needed'] / 1e9,
                                                                           space['free'] / 1e9))
    paths = model_paths(name, folder)
    if any(os.path.exists(p) for p in paths.values()):
        raise FileExistsError('a model named %s already exists in %s' % (name, folder))
    info = {'name': name, 'file': paths['file'], 'log': paths['log'], 'state': 'queued', 'pid': None,
            'material': key_material, 'material_def': list(material_def), 'clutter_def': clutter_def,
            'latticeparameters': [float(v) for v in material_def[1]], 'geometry': geometry, 'params': params,
            'data_dir': data_dir, 'epoch': 0, 'epochs': int(params['epochs']), 'metrics': {},
            'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'started': None, 'finished': None, 'error': None}
    write_json(paths['info'], info)
    cmd = [sys.executable, '-u', '-m', 'LaueTools.hklclassifier.build_model', paths['info']]
    env = dict(os.environ)
    pkgparent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env['PYTHONPATH'] = pkgparent + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    with open(paths['log'], 'w') as log:
        log.write('%s\n' % ' '.join(cmd))
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                cwd=folder, start_new_session=True)
    info['pid'] = proc.pid
    cur = read_json(paths['info']) or info      # the job may already have updated it
    if not cur.get('pid'):
        cur['pid'] = proc.pid
        write_json(paths['info'], cur)
    return model_info(infofile=paths['info'])


def stop_training(info: dict, grace: float = 20.) -> bool:
    """stop a training job (the checkpoint of the last finished epoch is kept). True if a signal was sent.
    SIGTERM first (the job cleans up and writes its state); if the job is still alive after `grace` s, SIGKILL
    and the state and the temporary data are handled here (background thread)"""
    pid = info.get('pid')
    if info.get('state') not in RUNNING_STATES or not pid_alive(pid):
        return False
    try:
        pgid = os.getpgid(int(pid))
        # main process only: it terminates its simulation pool itself (killing the workers of the group at the
        # same time may leave a pool queue lock held by a dead worker -> deadlock of Pool.terminate())
        os.kill(int(pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return False

    def escalate():
        t0 = time.time()
        while time.time() - t0 < grace:
            time.sleep(0.5)
            cur = read_json(info['infofile']) if info.get('infofile') else None
            if cur is not None and cur.get('state') not in RUNNING_STATES:
                return                      # the job stopped by itself
        try:
            os.killpg(pgid, signal.SIGKILL)    # job + simulation workers
        except (ProcessLookupError, PermissionError):
            pass
        cur = read_json(info['infofile']) if info.get('infofile') else None
        if cur is not None and cur.get('state') in RUNNING_STATES:
            cur.update(state='stopped', finished=time.strftime('%Y-%m-%d %H:%M:%S'),
                       error='stopped by the user (killed)')
            write_json(info['infofile'], cur)
            if cur.get('data_path') and not (cur.get('params') or {}).get('keep_data'):
                shutil.rmtree(cur['data_path'], ignore_errors=True)

    import threading
    threading.Thread(target=escalate, daemon=True).start()
    return True


def tail(filename: str, nlines: int = 40) -> str:
    try:
        with open(filename, errors='replace') as f:
            return ''.join(f.readlines()[-nlines:])
    except OSError as err:
        return str(err)
