"""LaueNN (lauetoolsNN, BM32 2022) hkl classifier evaluated with numpy, for comparison with the 2D rotation-equivariant
CNN of this package (same spots set A interface, see proposal.propose_for_spotsset()).

LaueNN features of a spot: histogram of the angular distances (deg) between the spot and the other spots of the
pattern, bins of the model (0-20 deg, 0.1 deg), normalised by its maximum; a dense network (3 hidden layers, ReLU,
softmax) gives the probability of each hkl class of each material (2-phase models: classes of material 0, then of
material 1). The model is exported once from Keras to <name>.lauenn.npz (scratch script lauenn_export.py: dense
layers, activations, classes, materials, bins), so that no TensorFlow is needed here.
"""
from __future__ import annotations

import functools
import time
from typing import Optional, Sequence

import numpy as np

from .. import generaltools as GT


@functools.lru_cache(maxsize=4)
def load(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    kinds = [str(k) for k in z['kinds']]
    layers = []
    for k, kind in enumerate(kinds):
        if kind.startswith('dense'):
            layers.append(('dense', z[f'W{k}'], z[f'b{k}']))
            if ':' in kind:
                layers.append(('act', kind.split(':')[1]))
        else:
            layers.append(('act', kind.split(':')[1]))
    return {'layers': layers, 'classhkl': z['classhkl'].astype(int), 'material': z['material'].astype(str),
            'angbins': z['angbins']}


def features(tth, chi, angbins, nb_neighbours: Optional[int] = None) -> np.ndarray:
    """LaueNN histograms (N, nbins) of the angular distances of each spot to the others (the first nb_neighbours)"""
    pts = np.column_stack([np.asarray(tth, float) / 2., np.asarray(chi, float)])
    nb = len(pts) if nb_neighbours is None else min(nb_neighbours, len(pts))
    dist = np.asarray(GT.calculdist_from_thetachi(pts[:nb], pts))   # (N, nb)
    out = np.empty((len(pts), len(angbins) - 1))
    for i in range(len(pts)):
        d = dist[i]
        if i < nb:
            d = np.delete(d, i)
        h = np.histogram(d, bins=angbins)[0].astype(float)
        out[i] = h / max(h.max(), 1.)
    return out


def forward(model: dict, x: np.ndarray) -> np.ndarray:
    h = np.asarray(x, np.float32)
    for layer in model['layers']:
        if layer[0] == 'dense':
            h = h @ layer[1] + layer[2]
        elif layer[1] == 'relu':
            h = np.maximum(h, 0.)
        elif layer[1] == 'softmax':
            h = np.exp(h - h.max(axis=1, keepdims=True))
            h /= h.sum(axis=1, keepdims=True)
    return h


def predict(model_file: str, tth, chi, nb_neighbours: Optional[int] = 300) -> dict:
    """per spot: 'cls' (top class), 'p' (its probability), 'hkl', 'material', 'time' (s)"""
    model = load(str(model_file))
    t0 = time.perf_counter()
    prob = forward(model, features(tth, chi, model['angbins'], nb_neighbours))
    cls = np.argmax(prob, axis=1)
    return {'cls': cls, 'p': prob[np.arange(len(cls)), cls], 'hkl': model['classhkl'][cls],
            'material': model['material'][cls], 'time': time.perf_counter() - t0}


def propose_spots_set_A(model_file: str, twotheta, chi, key_material: str, nbproposed: int = 15,
                        candidates: Optional[Sequence[int]] = None, min_score: float = 0.4,
                        max_index_sum: Optional[int] = 10, nlutmax: Optional[int] = 4,
                        nb_neighbours: Optional[int] = 300):
    """spots predicted of key_material with the highest probability (at least min_score), |h|+|k|+|l| <= max_index_sum,
    hkl in the LUT (max |index| <= nlutmax), among candidates: (spot indices best first, info)"""
    pred = predict(model_file, twotheta, chi, nb_neighbours)
    ok = (pred['material'] == key_material) & (pred['p'] >= min_score)
    if candidates is not None:
        mask = np.zeros(len(ok), bool)
        mask[np.asarray(candidates, int)] = True
        ok &= mask
    hkl = np.abs(pred['hkl'])
    if max_index_sum is not None:
        ok &= hkl.sum(axis=1) <= max_index_sum
    if nlutmax:
        ok &= hkl.max(axis=1) <= nlutmax
    idx = np.where(ok)[0]
    idx = idx[np.argsort(-pred['p'][idx])][:nbproposed]
    info = {'hkl': pred['hkl'][idx], 'score': pred['p'][idx], 'time': pred['time'], 'n_queried': len(pred['p']),
            'material': key_material,
            'message': f'LaueNN ({key_material}): {len(idx)} spots with p >= {min_score}, {1000 * pred["time"]:.0f} ms'}
    return [int(i) for i in idx], info
