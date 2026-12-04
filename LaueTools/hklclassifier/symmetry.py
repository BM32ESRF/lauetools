# -*- coding: utf-8 -*-
"""
hkl classes of Laue spots for the neighbourhood classifier (numpy only)

A Laue spot is labelled by the *signed primitive* Miller vector g of its scattering vector q (q_lab ∝ U B0 g).
The gnomonic neighbourhood of a spot (the other spots projected on the plane tangent to q, viewed from the q side)
is unchanged, up to a rotation in the plane, when g is replaced by S g with S a *proper* rotation of the Laue group
(the crystal U and U S give the same Laue pattern). Hence:

- class of a spot = orbit of its primitive signed g under the proper rotations G+ of the Laue group.
  g and -g are generally NOT in the same class: their neighbourhoods are mirror images of each other
  (they are only merged when a 2-fold axis perpendicular to g exists, e.g. for most directions in cubic crystals).
- canonical representative g_c of a class = the lexicographically largest (h, k, l) of the orbit
- the in-plane angle psi of a spot = azimuth, in the local frame (e1, e2) of the spot (see neighbourhood.py), of the
  lab image R r_c of a fixed reference vector r_c perpendicular to g_c, where R = U S maps g_c on q.
  psi is defined modulo 360 / n_fold, n_fold being the order of the stabilizer of g_c in G+ (1, 2, 3, 4 or 6).
- (class, psi, q direction) => full orientation matrix (see orientation_from_class_psi())

Frames: orthonormal crystal frame of CrystalParameters.calc_B_RR (x // a*, z // c), where the Laue groups operators of
ipfmap.LAUE_GROUPS are written. LaueTools convention: q_lab = U B0 hkl (U = grain[2] of CrystalParameters.Prepare_Grain)
"""
import json
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from LaueTools import CrystalParameters as CP
from LaueTools import dict_LaueTools as DictLT
from LaueTools import ipfmap as IPF

_KEYBASE = 101  # integer key of (h, k, l) with |h|,|k|,|l| <= 50


def primitive(hkl: np.ndarray) -> np.ndarray:
    """(N, 3) integer Miller vectors divided by the gcd of their components (harmonics -> fundamental direction)"""
    hkl = np.asarray(hkl, dtype=np.int64).reshape(-1, 3)
    g = np.gcd.reduce(np.abs(hkl), axis=1)
    g[g == 0] = 1
    return hkl // g[:, None]


def _hkl_key(hkl: np.ndarray) -> np.ndarray:
    h = np.clip(hkl, -50, 50) + 50
    return (h[..., 0] * _KEYBASE + h[..., 1]) * _KEYBASE + h[..., 2]


class HKLFamilies:
    """Laue group symmetry of a material and table of hkl classes

    :param key_material: key of LaueTools dict_Materials (or of dictmaterials)
    :param laue_group: key of ipfmap.LAUE_GROUPS. None: guessed from lattice parameters (use '-3m1' for trigonal)
    :param classes: (K, 3) canonical hkl of the classes. None: empty table (see build_from_counts())
    """

    def __init__(self, key_material: str, laue_group: Optional[str] = None, classes=None,
                 dictmaterials: Optional[dict] = None, counts=None):
        dictmaterials = dictmaterials if dictmaterials is not None else DictLT.dict_Materials
        self.key_material = key_material
        self.latticeparameters = [float(v) for v in dictmaterials[key_material][1]]
        self.extinction = dictmaterials[key_material][2]
        self.laue_group = laue_group or IPF.guess_laue_group(self.latticeparameters)
        self.B0 = np.array(CP.calc_B_RR(self.latticeparameters), dtype=float)
        self.B0inv = np.linalg.inv(self.B0)

        ops = IPF.LAUE_GROUPS[self.laue_group]['ops']
        self.ops_cart = np.array([op for op in ops if np.linalg.det(op) > 0])   # proper rotations G+
        ops_hkl = np.einsum('ij,njk,kl->nil', self.B0inv, self.ops_cart, self.B0)
        self.ops_hkl = np.rint(ops_hkl).astype(np.int64)
        if not np.allclose(ops_hkl, self.ops_hkl, atol=1e-6):
            raise ValueError(f'Laue group {self.laue_group} is not compatible with the lattice of {key_material} '
                             f'{self.latticeparameters}')

        self.classes = np.zeros((0, 3), dtype=np.int64)
        self.counts = None
        self._set_classes(classes, counts)

    # ------------------------------------------------------------------ classes table
    def _set_classes(self, classes, counts=None):
        if classes is None:
            return
        classes = np.asarray(classes, dtype=np.int64).reshape(-1, 3)
        canon, _ = self.canonicalize(classes)
        if not np.array_equal(canon, classes):
            raise ValueError('classes must be canonical representatives (see canonicalize())')
        self.classes = classes
        self.counts = None if counts is None else np.asarray(counts, dtype=np.int64)
        self._key_to_class = {int(k): i for i, k in enumerate(_hkl_key(classes))}
        gc = (self.B0 @ classes.T).T
        self.g_cart = gc / np.linalg.norm(gc, axis=1)[:, None]                    # (K, 3) unit g_c (crystal)
        self.ref_cart = np.array([_reference_vector(g) for g in self.g_cart])     # (K, 3) unit r_c ⟂ g_c
        self.n_fold = np.array([int(np.sum(np.all(self.ops_hkl @ c == c, axis=1))) for c in classes])

    @property
    def n_classes(self) -> int:
        """number of hkl classes (the classifier has one more output: 'other' = index n_classes)"""
        return len(self.classes)

    @property
    def other(self) -> int:
        """label of spots of unknown or high index class, spurious spots"""
        return len(self.classes)

    def build_from_counts(self, hkl_counts: Dict[Tuple[int, int, int], int], coverage: float = 0.97,
                          max_classes: int = 400, min_count: int = 1):
        """keep the most frequent classes covering a fraction `coverage` of the spots (at most max_classes)"""
        items = sorted(hkl_counts.items(), key=lambda kv: -kv[1])
        total = float(sum(c for _, c in items))
        kept, cum = [], 0.
        for hkl, c in items:
            if len(kept) >= max_classes or c < min_count or cum / total >= coverage:
                break
            kept.append((hkl, c))
            cum += c
        self._set_classes([k for k, _ in kept], [c for _, c in kept])
        return cum / total

    def canonicalize(self, hkl: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """canonical representative of the class of each hkl (made primitive) and index j of the operator such
        that canonical = ops_hkl[j] @ hkl, i.e. in the orthonormal frame B0 hkl = ops_cart[j].T @ B0 canonical"""
        hkl = primitive(hkl)
        orbit = np.einsum('nij,mj->mni', self.ops_hkl, hkl)          # (M, nops, 3)
        j = np.argmax(_hkl_key(orbit), axis=1)
        return orbit[np.arange(len(hkl)), j], j

    def labels(self, hkl: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """class index of each hkl (self.other if not in the table) and symmetry operator index"""
        canon, j = self.canonicalize(hkl)
        keys = _hkl_key(canon)
        lab = np.array([self._key_to_class.get(int(k), self.other) for k in keys], dtype=np.int64)
        return lab, j

    # ------------------------------------------------------------------ in-plane angle psi
    def psi_labels(self, U: np.ndarray, hkl: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """class labels and psi (deg, in [0, 360)) of spots hkl (N, 3) of a grain U (q_lab ∝ U B0 hkl)
        e1, e2: (N, 3) local frames of the spots. psi = nan for class 'other'"""
        lab, j = self.labels(hkl)
        psi = np.full(len(lab), np.nan)
        ok = lab != self.other
        if np.any(ok):
            # R = U S with S = ops_cart[j].T maps g_c on q;  reference in the lab: R r_c
            ref_lab = np.einsum('ij,njk,nk->ni', U, np.transpose(self.ops_cart[j[ok]], (0, 2, 1)),
                                self.ref_cart[lab[ok]])
            psi[ok] = np.degrees(np.arctan2(np.sum(ref_lab * e2[ok], 1), np.sum(ref_lab * e1[ok], 1))) % 360.
        return lab, psi

    def orientation_from_class_psi(self, cls: int, psi_deg: float, q0: np.ndarray, e1: np.ndarray,
                                   e2: np.ndarray) -> np.ndarray:
        """orientation matrix U (rotation, q_lab ∝ U B0 hkl) such that g_c of class cls is along q0 and the
        reference vector r_c is at azimuth psi in the local frame (e1, e2) of q0"""
        g, r = self.g_cart[cls], self.ref_cart[cls]
        C = np.column_stack((r, np.cross(g, r), g))
        p = np.radians(psi_deg)
        rl = np.cos(p) * e1 + np.sin(p) * e2
        L = np.column_stack((rl, np.cross(q0, rl), q0))
        return L @ C.T

    def misorientation(self, U1: np.ndarray, U2: np.ndarray) -> float:
        """smallest rotation angle (deg) between orientations U1 and U2 taking into account G+"""
        M = U1.T @ U2
        tr = np.einsum('ij,nji->n', M, self.ops_cart)   # trace(M S)
        return float(np.degrees(np.arccos(np.clip((np.max(tr) - 1) / 2, -1, 1))))

    def material_dict(self) -> dict:
        """dict_Materials-like entry of the material (for simulations)"""
        return {self.key_material: [self.key_material, list(self.latticeparameters), self.extinction]}

    def class_name(self, cls: int) -> str:
        if cls == self.other:
            return 'other'
        return '[%d %d %d]' % tuple(self.classes[cls])

    # ------------------------------------------------------------------ IO
    def to_dict(self) -> dict:
        return {'key_material': self.key_material, 'latticeparameters': self.latticeparameters,
                'extinction': self.extinction, 'laue_group': self.laue_group, 'classes': self.classes.tolist(),
                'counts': None if self.counts is None else self.counts.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> 'HKLFamilies':
        key = d['key_material']
        dm = {key: [key, d['latticeparameters'], d.get('extinction', 'no')]}
        return cls(key, d['laue_group'], d['classes'], dictmaterials=dm, counts=d.get('counts'))

    def save(self, filename: str):
        with open(filename, 'w') as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, filename: str) -> 'HKLFamilies':
        with open(filename) as f:
            return cls.from_dict(json.load(f))


def _reference_vector(g: np.ndarray) -> np.ndarray:
    """fixed unit vector perpendicular to unit vector g (deterministic choice)"""
    for axis in (np.array([0., 0, 1]), np.array([1., 0, 0])):
        r = np.cross(g, axis)
        if np.linalg.norm(r) > 0.1:
            return r / np.linalg.norm(r)
    raise RuntimeError('unreachable')


def count_classes(families: HKLFamilies, hkl_list: Sequence[np.ndarray]) -> Dict[Tuple[int, int, int], int]:
    """histogram of canonical classes of a list of (N, 3) hkl arrays"""
    counts: Dict[Tuple[int, int, int], int] = {}
    for hkl in hkl_list:
        canon, _ = families.canonicalize(hkl)
        for c in map(tuple, canon.tolist()):
            counts[c] = counts.get(c, 0) + 1
    return counts
