# -*- coding: utf-8 -*-
"""LaueNN-GPU predictions: features and network on the GPU (or cpu), one model file per material (*.lauenngpu.pt)"""
from __future__ import annotations

import time
from typing import Optional, Sequence

import numpy as np
import torch

from LaueTools.hklclassifier.symmetry import HKLFamilies
from .features import FeatureConfig, features_from_twchi
from .models import build

_CACHE = {}


class LaueNNGPU:
    def __init__(self, model_file: str, device: Optional[str] = None):
        dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        ck = torch.load(str(model_file), map_location=dev, weights_only=False)
        self.model = build(ck['hparams']).to(dev).eval()
        self.model.load_state_dict(ck['state_dict'])
        self.cfg = FeatureConfig(**ck['features'])
        self.families = HKLFamilies.from_dict(ck['families'])
        self.key_material = self.families.key_material
        self.device = dev
        self.hparams = ck['hparams']
        self.n_parameters = ck.get('n_parameters')

    @torch.no_grad()
    def predict(self, tth, chi, exclude_other: bool = False) -> dict:
        """per spot: 'cls', 'p' (softmax probability of cls), 'hkl' (canonical hkl of cls; 0 0 0 for other),
        'material' (key_material, or 'other'), 'time' (s, features + network, synchronised).
        exclude_other: cls = best hkl class (never 'other'), p its probability"""
        t0 = time.perf_counter()
        x = features_from_twchi(tth, chi, self.cfg, self.device)
        prob = torch.softmax(self.model(x).float(), -1)
        if exclude_other:
            prob[:, self.families.other] = -1.
        p, cls = prob.max(-1)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        cls, p = cls.cpu().numpy(), p.cpu().numpy()
        other = cls == self.families.other
        hkl = np.zeros((len(cls), 3), int)
        hkl[~other] = self.families.classes[cls[~other]]
        return {'cls': cls, 'p': p, 'hkl': hkl,
                'material': np.where(other, 'other', self.key_material).astype(object), 'time': dt}


def get_model(model_file: str, device: Optional[str] = None) -> LaueNNGPU:
    key = (str(model_file), device)
    if key not in _CACHE:
        _CACHE[key] = LaueNNGPU(model_file, device)
    return _CACHE[key]


def propose_spots_set_A(model_file: str, twotheta, chi, key_material: str, nbproposed: int = 15,
                        candidates: Optional[Sequence[int]] = None, min_score: float = 0.4,
                        max_index_sum: Optional[int] = 10, nlutmax: Optional[int] = 4, device: Optional[str] = None):
    """as hklclassifier.lauenn.propose_spots_set_A(): spots predicted of key_material with the highest probability
    (>= min_score), |h|+|k|+|l| <= max_index_sum, max |index| <= nlutmax, among candidates"""
    clf = get_model(model_file, device)
    pred = clf.predict(twotheta, chi)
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
            'message': f'LaueNN-GPU {clf.hparams["arch"]} ({key_material}, {clf.device.type}): {len(idx)} spots '
                       f'with p >= {min_score}, {1000 * pred["time"]:.0f} ms'}
    return [int(i) for i in idx], info
