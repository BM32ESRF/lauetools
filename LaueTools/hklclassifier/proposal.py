# -*- coding: utf-8 -*-
"""
Spots set A for the classical indexing (GUI AutoindexationGUI, scripts) from a trained hkl classifier.

Requires pytorch (pip install lauetools[ml]). The classifier (model + tabulated detector visibility masks) is
loaded once per (model file, device, geometry) and kept in memory, so that the next calls take only the
recognition time (~30-60 ms per pattern on GPU, ~0.5-1 s on CPU for ~900 spots).

    from LaueTools.hklclassifier.proposal import propose_spots_set_A
    proposed, info = propose_spots_set_A('Zr_sCMOS_v2_hklnet.pt', twotheta, chi, intensity,
                                         calib=[84.539, 1056.75, 1128.13, 0.139, 0.336], ccdlabel='sCMOS')

The model file may also be given by the environment variable LAUETOOLS_HKLCLASSIFIER_MODEL.
"""
import os
import time
from typing import Optional, Sequence

import numpy as np

ENV_MODEL = 'LAUETOOLS_HKLCLASSIFIER_MODEL'
_CACHE = {}


def _gpu_memory_error(exc: BaseException) -> bool:
    """CUDA out of memory (or cuBLAS / context creation failing for lack of GPU memory)"""
    text = f'{type(exc).__name__} {exc}'
    return any(k in text for k in ('out of memory', 'OutOfMemoryError', 'CUBLAS_STATUS_ALLOC_FAILED',
                                   'cudaErrorMemoryAllocation'))


def _release_gpu():
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def default_model_file() -> Optional[str]:
    f = os.environ.get(ENV_MODEL)
    return f if f and os.path.isfile(f) else None


def get_classifier(model_file: str, calib: Sequence[float], ccdlabel: Optional[str] = None,
                   pixelsize: Optional[float] = None, framedim: Optional[Sequence[int]] = None,
                   kf_direction: str = 'Z>0', device: Optional[str] = None):
    """cached HKLClassifier for this model and detector geometry"""
    from .infer import HKLClassifier
    from .neighbourhood import DetectorGeometry
    key = (os.path.abspath(model_file), os.path.getmtime(model_file), tuple(float(v) for v in calib), ccdlabel,
           pixelsize, tuple(framedim) if framedim is not None else None, kf_direction, device)
    if key not in _CACHE:
        geo = DetectorGeometry(calib=list(calib), ccdlabel=ccdlabel, pixelsize=pixelsize,
                               framedim=tuple(int(v) for v in framedim) if framedim is not None else None,
                               kf_direction=kf_direction)
        _CACHE.clear()          # one geometry at a time (the mask table is ~60 MB)
        clf = HKLClassifier.load(model_file, device=device, geometry=geo)
        tab = geo.mask_table(clf.ncfg)      # tabulated visibility masks (a few s, once per geometry)
        # warm up (cuda kernels) with a random pattern of spots on the detector
        rng = np.random.default_rng(0)
        cells = np.flatnonzero(tab['index'].ravel() >= 0)
        cells = rng.choice(cells, min(300, len(cells)), replace=False)
        i, j = np.unravel_index(cells, tab['index'].shape)
        st = tab['step']
        clf.predict((i + 0.5) * st, (j + 0.5) * st - 180., with_same=False)
        _CACHE[key] = clf
    return _CACHE[key]


def propose_spots_set_A(model_file: str, twotheta, chi, intensity=None, calib: Sequence[float] = None,
                        ccdlabel: Optional[str] = None, pixelsize: Optional[float] = None,
                        framedim: Optional[Sequence[int]] = None, kf_direction: str = 'Z>0',
                        emin: float = 5., emax: float = 23., nbproposed: int = 30,
                        candidates: Optional[Sequence[int]] = None, min_score: float = 0.4,
                        max_index_sum: Optional[int] = 10, nlutmax: Optional[int] = 4,
                        min_visible: Optional[float] = None,
                        key_material: Optional[str] = None, device: Optional[str] = None, verbose: int = 1):
    """spots of the pattern whose hkl class is recognised with the highest confidence (low Miller indices)

    :param twotheta, chi: (deg) ALL the spots of the pattern (they all are neighbours of the query spots)
    :param candidates: indices (in twotheta) of the spots that may be proposed (e.g. not yet indexed spots);
                       default: all
    :param nlutmax: index of the angular LUT of the classical indexing (3 or 4): only spots whose predicted hkl class
                    is in the LUT are proposed (the others cannot be recognised by the LUT and only cost time)
    :param key_material: material selected by the user, only checked against the one of the model
    :return: list of proposed spot indices (best first), dict info: 'hkl', 'score' of the proposed spots,
             'time' (s, recognition only), 'n_queried', 'material', 'message'
    """
    clf = get_classifier(model_file, calib, ccdlabel, pixelsize, framedim, kf_direction, device)
    fam = clf.families
    t0 = time.perf_counter()
    pred = clf.predict(np.asarray(twotheta, float), np.asarray(chi, float), emin, emax, top_k=1, n_psi_peaks=1,
                       with_same=False, intensity=intensity, min_visible=min_visible)
    ok = np.ones(len(twotheta), bool)
    if candidates is not None:
        ok[:] = False
        ok[np.asarray(candidates, int)] = True
    pred['p_cls'][~ok] = 0.
    idx = clf.best_spots(pred, nbproposed, min_score, max_index_sum, nlutmax)
    dt = time.perf_counter() - t0
    info = {'hkl': pred['hkl'][idx, 0], 'score': pred['p_cls'][idx, 0], 'time': dt,
            'n_queried': int(pred['queried'].sum()), 'material': fam.key_material}
    msg = (f"hkl classifier ({fam.key_material}, {os.path.basename(model_file)}, {clf.device.type}): "
           f"{len(idx)} spots with score >= {min_score}" + (f" and hkl in LUT n={nlutmax}" if nlutmax else "")
           + f", {info['n_queried']} spots queried, {1000 * dt:.0f} ms")
    if key_material is not None and key_material != fam.key_material:
        msg += f"  WARNING: the model is trained for {fam.key_material}, not {key_material}"
    info['message'] = msg
    if verbose:
        print(msg)
        print('spot index  hkl class (canonical)  score')
        for i, h, s in zip(idx, info['hkl'], info['score']):
            print(f'{i:5d}   [{h[0]:3d} {h[1]:3d} {h[2]:3d}]   {s:.3f}')
    return [int(i) for i in idx], info


def propose_for_spotsset(dataset, dict_parameters: dict, key_material: Optional[str], emin: float, emax: float,
                         nlutmax: Optional[int], verbose: int = 0):
    """spots set A of indexingSpotsSet.spotsset.IndexSpotsSet() ('central spots indices': 'hklclassifier'),
    called for each grain to find: proposed among the spots not yet indexed (dataset.TwiceTheta_Chi_Int,
    dataset.absolute_index), all the spots of the pattern (indexed or not) being the neighbours of the query spots.

    dict_parameters (dict_indexrefine) keys: 'proposal model' (.pt file, default: env. LAUETOOLS_HKLCLASSIFIER_MODEL),
    'proposal nb spots', 'proposal min score' (0.4), 'proposal max index sum' (10), 'proposal device' (None: cuda if
    available), 'proposal threads' (torch cpu threads in a pool worker, default 1), 'proposal emax' (None: emax)

    Returns (proposed positions in dataset.TwiceTheta_Chi_Int, best first; info dict)
    """
    model = dict_parameters.get('proposal model') or default_model_file()
    if model is None or not os.path.isfile(str(model)):
        raise ValueError(f"spots set A 'hklclassifier': model file not found ({model}): set 'proposal model' in "
                         f"dict_indexrefine or the environment variable {ENV_MODEL}")
    spots = dataset.indexed_spots_dict
    keys = sorted(spots)
    alldata = np.array([spots[k][:6] for k in keys], dtype=float)  # abs. index, 2theta, chi, X, Y, intensity
    allabs = alldata[:, 0].astype(int)
    order = np.argsort(allabs)
    allabs, alldata = allabs[order], alldata[order]
    unindexed = np.asarray(dataset.absolute_index, int)
    pos = np.searchsorted(allabs, unindexed)
    if np.any(pos >= len(allabs)) or np.any(allabs[np.minimum(pos, len(allabs) - 1)] != unindexed):
        raise ValueError('hklclassifier proposal: spots not yet indexed missing in indexed_spots_dict')
    if str(model).endswith(('.lauenn.npz', '.lauenngpu.pt')):   # LaueNN (numpy) or LaueNN-GPU (torch), 1D features
        common = dict(candidates=pos, min_score=float(dict_parameters.get('proposal min score', 0.4)),
                      max_index_sum=dict_parameters.get('proposal max index sum', 10), nlutmax=nlutmax)
        nb = int(dict_parameters.get('proposal nb spots', 10))
        if str(model).endswith('.lauenn.npz'):
            from . import lauenn
            proposed, info = lauenn.propose_spots_set_A(str(model), alldata[:, 1], alldata[:, 2], key_material, nb,
                                                        **common)
        else:
            from LaueTools.lauenngpu import predict as LNG
            device = dict_parameters.get('proposal device')
            try:
                proposed, info = LNG.propose_spots_set_A(str(model), alldata[:, 1], alldata[:, 2], key_material, nb,
                                                         device=device, **common)
            except Exception as exc:   # GPU full: this process goes on on the cpu
                if not _gpu_memory_error(exc) or device == 'cpu':
                    raise
                LNG._CACHE.clear()
                _release_gpu()
                print(f'LaueNN-GPU: GPU out of memory ({type(exc).__name__}): this process uses the cpu')
                proposed, info = LNG.propose_spots_set_A(str(model), alldata[:, 1], alldata[:, 2], key_material, nb,
                                                         device='cpu', **common)
        to_unindexed = {int(p): i for i, p in enumerate(pos)}
        positions = [to_unindexed[p] for p in proposed]
        info['hklclassifier'] = [(i, float(s)) for i, s in zip(positions, info['score'])]
        return positions, info
    calib = np.ravel(dataset.detectorparameters)[:5]
    device = dict_parameters.get('proposal device')
    try:
        clf = get_classifier(str(model), calib, dataset.CCDLabel, dataset.pixelsize, dataset.dim,
                             dataset.kf_direction or 'Z>0', device)
    except Exception as exc:   # GPU full (too many processes on it): this process goes on on the cpu
        if not _gpu_memory_error(exc):
            raise
        _CACHE.clear()
        _release_gpu()
        device = 'cpu'
        print(f'hklclassifier: GPU out of memory ({type(exc).__name__}): this process uses the cpu')
        clf = get_classifier(str(model), calib, dataset.CCDLabel, dataset.pixelsize, dataset.dim,
                             dataset.kf_direction or 'Z>0', device)
    if clf.device.type == 'cpu':
        import multiprocessing
        if multiprocessing.parent_process() is not None:   # pool worker: no oversubscription of the cpus
            import torch
            torch.set_num_threads(int(dict_parameters.get('proposal threads') or 1))
    emax_ml = dict_parameters.get('proposal emax') or emax
    kwargs = dict(calib=calib, ccdlabel=dataset.CCDLabel, pixelsize=dataset.pixelsize,
                  framedim=dataset.dim, kf_direction=dataset.kf_direction or 'Z>0', emin=emin, emax=emax_ml,
                  nbproposed=int(dict_parameters.get('proposal nb spots', 10)), candidates=pos,
                  min_score=float(dict_parameters.get('proposal min score', 0.4)),
                  max_index_sum=dict_parameters.get('proposal max index sum', 10), nlutmax=nlutmax,
                  key_material=key_material, verbose=verbose > 1)
    try:
        proposed, info = propose_spots_set_A(str(model), alldata[:, 1], alldata[:, 2], alldata[:, 5], device=device,
                                             **kwargs)
    except Exception as exc:   # GPU full during the prediction: same on the cpu
        if not _gpu_memory_error(exc) or device == 'cpu':
            raise
        _CACHE.clear()
        _release_gpu()
        print(f'hklclassifier: GPU out of memory ({type(exc).__name__}): this process uses the cpu')
        proposed, info = propose_spots_set_A(str(model), alldata[:, 1], alldata[:, 2], alldata[:, 5], device='cpu',
                                             **kwargs)
    to_unindexed = {int(p): i for i, p in enumerate(pos)}
    positions = [to_unindexed[p] for p in proposed]
    info['hklclassifier'] = [(i, float(s)) for i, s in zip(positions, info['score'])]
    return positions, info
