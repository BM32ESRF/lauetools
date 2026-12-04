# -*- coding: utf-8 -*-
"""
Rotation-equivariant encoding of the gnomonic neighbourhood of Laue spots (numpy only)

For a query spot of unit scattering vector q0 (lab frame, q = kf - ki), a right-handed local frame (e1, e2, q0) is
built from q0 only:  e1 = x ^ q0 / |x ^ q0|  (x // ki),  e2 = q0 ^ e1.
Every other spot q is projected on the plane tangent to q0 (gnomonic projection, as LauePatternStatistics_gnomonic):
p = (q.e1, q.e2) / q.q0 and described in polar coordinates:

- rho = arctan |p| = angle (deg) between q and q0: depends only on the crystal lattice
- phi = azimuth (deg) of p: a rotation of the crystal by psi around q0 shifts all phi by psi

The neighbourhood is stored *sparse* (rho, phi of the K nearest spots within rho_max) and rasterized on a polar grid
(n_rho x n_phi) with bilinear splatting, where a rotation around q0 is a circular shift along phi.
A second channel is the detector visibility mask of the polar grid (where a spot *could* be seen), so that the
network can distinguish a spot missing because of the detector edges from a spot missing because of the crystal.
"""
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

from LaueTools import LaueGeometry as LTGeo
from LaueTools import dict_LaueTools as DictLT

DEG = np.pi / 180.

DEFAULT_CALIB = (100., 1076., 1178., 0.4, 0.4)     # dd (mm), xcen, ycen (pixel), xbet, xgam (deg)
DEFAULT_CCDLABEL = 'EIGER_4MCdTe'


def parse_calib(values) -> list:
    """5 calibration values dd, xcen, ycen, xbet, xgam from a list of numbers or of strings such as
    ['100', '1076', '1178', '0.4', '0.4'], ['100,1076,1178,0.4,0.4'] or ['[100, 1076, 1178, 0.4, 0.4]']"""
    if isinstance(values, str):
        values = [values]
    tokens = []
    for v in values:
        if isinstance(v, str):
            tokens += [t for t in v.replace('[', ' ').replace(']', ' ').replace('(', ' ').replace(')', ' ')
                       .replace(',', ' ').replace(';', ' ').split() if t]
        else:
            tokens.append(v)
    calib = [float(t) for t in tokens]
    if len(calib) != 5:
        raise ValueError(f'calib needs 5 values dd, xcen, ycen, xbet, xgam: got {values}')
    return calib


@dataclass
class NeighbourhoodConfig:
    """polar description of the neighbourhood of a spot"""
    rho_max: float = 16.        # deg, angular radius of the neighbourhood
    n_rho: int = 32             # radial bins of the polar grid
    n_phi: int = 72             # azimuthal bins (5 deg)
    k_max: int = 96             # max number of neighbours kept (nearest first)
    rho_min: float = 0.05       # deg, closer spots are ignored (duplicates)
    min_visible: float = 0.9    # query spots need this fraction of their neighbourhood disk on the detector
                                # (spots close to the frame border have a partial neighbourhood: an empty region
                                # means nothing there). 0: no rejection

    def to_dict(self):
        return asdict(self)


@dataclass
class DetectorGeometry:
    """detector geometry used to compute the visibility mask (top reflection geometry 'Z>0')

    calib: [dd (mm), xcen, ycen (pixel), xbet, xgam (deg)]
    ccdlabel: key of dict_LaueTools.dict_CCD, gives pixelsize and framedim when they are None
    framedim: (dim1, dim2) = (nb of rows, nb of columns) of the image, LaueTools convention:
              spots on the frame: 0 <= posx < framedim[1], 0 <= posy < framedim[0]
    """
    calib: Sequence[float] = field(default_factory=lambda: list(DEFAULT_CALIB))
    ccdlabel: Optional[str] = DEFAULT_CCDLABEL
    pixelsize: Optional[float] = None
    framedim: Optional[Tuple[int, int]] = None
    kf_direction: str = 'Z>0'
    lut_step: float = 0.5       # deg, sampling of the (2theta, chi) visibility table

    def __post_init__(self):
        self._lut = None
        self.calib = [float(v) for v in self.calib]
        if len(self.calib) != 5:
            raise ValueError(f'calib must have 5 values (dd, xcen, ycen, xbet, xgam), not {self.calib}')
        if self.pixelsize is None or self.framedim is None:
            if self.ccdlabel not in DictLT.dict_CCD:
                raise KeyError(f'unknown CCDLabel {self.ccdlabel}: see dict_LaueTools.dict_CCD')
            framedim, pixelsize = DictLT.dict_CCD[self.ccdlabel][:2]
            self.framedim = tuple(framedim) if self.framedim is None else self.framedim
            self.pixelsize = float(pixelsize) if self.pixelsize is None else self.pixelsize
        self.framedim = tuple(int(v) for v in self.framedim)

    def to_dict(self):
        return {'calib': [float(v) for v in self.calib], 'ccdlabel': self.ccdlabel,
                'pixelsize': float(self.pixelsize), 'framedim': [int(v) for v in self.framedim],
                'kf_direction': self.kf_direction, 'lut_step': float(self.lut_step)}

    @classmethod
    def from_dict(cls, d: dict) -> 'DetectorGeometry':
        return cls(calib=d['calib'], ccdlabel=d.get('ccdlabel'), pixelsize=d['pixelsize'],
                   framedim=tuple(d['framedim']), kf_direction=d.get('kf_direction', 'Z>0'),
                   lut_step=d.get('lut_step', 0.5))

    @property
    def size_xy(self) -> Tuple[int, int]:
        """(nb of pixels along X, along Y)"""
        return self.framedim[1], self.framedim[0]

    def on_detector_xy(self, posx, posy) -> np.ndarray:
        posx, posy = np.asarray(posx), np.asarray(posy)
        nx, ny = self.size_xy
        return (posx >= 0) & (posx < nx) & (posy >= 0) & (posy < ny)

    def _build_lut(self):
        st = self.lut_step
        tth, chi = np.meshgrid(np.arange(st / 2, 180, st), np.arange(-180 + st / 2, 180, st), indexing='ij')
        tth, chi = tth.ravel(), chi.ravel()
        with np.errstate(all='ignore'):
            x, y = LTGeo.calc_xycam_from2thetachi(tth, chi, self.calib, pixelsize=self.pixelsize,
                                                  kf_direction=self.kf_direction)[:2]
        x, y = np.asarray(x, float), np.asarray(y, float)
        ins = self.on_detector_xy(x, y) & np.isfinite(x) & np.isfinite(y)
        # reject rays pointing away from the detector (their line also crosses the detector plane)
        idx = np.where(ins)[0]
        tb, cb = LTGeo.calc_uflab(x[idx], y[idx], self.calib, pixelsize=self.pixelsize,
                                  kf_direction=self.kf_direction)[:2]
        good = (np.abs(np.asarray(tb) - tth[idx]) < 2 * st) & (np.abs(((np.asarray(cb) - chi[idx]) + 180) % 360 - 180) < 2 * st)
        ins[idx[~good]] = False
        self._lut = ins.reshape(int(round(180 / st)), int(round(360 / st)))

    def visible_twchi(self, tth, chi) -> np.ndarray:
        """bool: is the direction (2theta, chi) seen by the detector"""
        if self._lut is None:
            self._build_lut()
        st = self.lut_step
        i = np.clip((np.asarray(tth) / st).astype(np.int64), 0, self._lut.shape[0] - 1)
        j = np.clip(((np.asarray(chi) + 180.) / st).astype(np.int64) % self._lut.shape[1], 0, self._lut.shape[1] - 1)
        return self._lut[i, j]

    def visible_q(self, q: np.ndarray) -> np.ndarray:
        """bool: is a spot of unit scattering vector q (..., 3) seen by the detector"""
        tth, chi = qunit_to_twchi(q)
        return self.visible_twchi(tth, chi) & (q[..., 0] < -1e-9)

    def mask_table(self, cfg: 'NeighbourhoodConfig', step: float = 0.5) -> dict:
        """tabulated visibility masks (n_rho, n_phi) and visible area fractions of the neighbourhood disk, for
        spot directions on the detector, on a (2theta, chi) grid of `step` deg (built once, cached).
        The mask only depends on the spot direction q0 (the local frame e1 = x ^ q0 is fixed), so a nearest
        grid lookup replaces the computation of the n_rho * n_phi directions of every query spot"""
        key = (cfg.rho_max, cfg.n_rho, cfg.n_phi, step)
        cache = self.__dict__.setdefault('_mask_tables', {})
        if key in cache:
            return cache[key]
        if self._lut is None:
            self._build_lut()
        tth_g = np.arange(step / 2, 180, step)
        chi_g = np.arange(-180 + step / 2, 180, step)
        T, C = np.meshgrid(tth_g, chi_g, indexing='ij')
        on = self.visible_twchi(T.ravel(), C.ravel()).reshape(T.shape)
        index = np.full(T.shape, -1, np.int64)
        cells = np.where(on.ravel())[0]
        index.ravel()[cells] = np.arange(len(cells))
        q0 = twchi_to_qunit(T.ravel()[cells], C.ravel()[cells])
        e1, e2 = local_frames(q0)
        masks = visibility_masks(q0, e1, e2, cfg, self, use_table=False)
        w = np.sin((np.arange(cfg.n_rho) + 0.5) * cfg.rho_max / cfg.n_rho * DEG)
        frac = np.einsum('nrp,r->n', masks.astype(np.float32), w) / (w.sum() * cfg.n_phi)
        cache[key] = {'step': step, 'index': index, 'masks': masks, 'frac': frac.astype(np.float32)}
        return cache[key]

    def lookup_masks(self, tth, chi, cfg: 'NeighbourhoodConfig', step: float = 0.5):
        """(masks (N, n_rho, n_phi) bool, visible fractions (N,)) of spots at (2theta, chi), from mask_table()"""
        tab = self.mask_table(cfg, step)
        idx = tab['index']
        i = np.clip((np.asarray(tth) / step).astype(np.int64), 0, idx.shape[0] - 1)
        j = np.clip(((np.asarray(chi) + 180.) / step).astype(np.int64), 0, idx.shape[1] - 1)
        k = idx[i, j]
        ok = k >= 0
        masks = np.zeros((len(k), cfg.n_rho, cfg.n_phi), bool)
        frac = np.zeros(len(k), np.float32)
        masks[ok], frac[ok] = tab['masks'][k[ok]], tab['frac'][k[ok]]
        return masks, frac


# ---------------------------------------------------------------------------------------------- vectors and frames
def twchi_to_qunit(tth, chi) -> np.ndarray:
    """(N, 3) unit scattering vectors (LaueTools lab frame, x // ki) from 2theta, chi (deg)"""
    return np.asarray(LTGeo.from_twchi_to_qunit((np.asarray(tth, float), np.asarray(chi, float)))).T


def qunit_to_twchi(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """inverse of twchi_to_qunit for unit q (..., 3) with q_x < 0: q = (-sin th, cos th sin chi, cos th cos chi)"""
    theta = np.arcsin(np.clip(-q[..., 0], -1, 1))
    chi = np.arctan2(q[..., 1], q[..., 2])
    return 2 * theta / DEG, chi / DEG


def local_frames(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """right-handed local frames (e1, e2, q) of unit vectors q (N, 3): e1 = x ^ q / |x ^ q|, e2 = q ^ e1"""
    x = np.array([1., 0, 0])
    e1 = np.cross(x, q)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(q, e1)
    return e1, e2


# ---------------------------------------------------------------------------------------------- sparse neighbourhoods
def extract_neighbours(q: np.ndarray, cfg: NeighbourhoodConfig, query_idx: Optional[np.ndarray] = None,
                       chunk: int = 2048):
    """polar coordinates of the neighbours of query spots

    :param q: (N, 3) unit scattering vectors of all spots of the pattern
    :param query_idx: indices of the query spots (default: all)
    :return: dict with (Nq, K) arrays 'rho', 'phi' (deg, float32), 'nb_idx' (int, -1 = empty slot),
             (Nq, 3) 'e1', 'e2' and 'query_idx'
    """
    q = np.asarray(q, float)
    N = len(q)
    query_idx = np.arange(N) if query_idx is None else np.asarray(query_idx)
    K = cfg.k_max
    e1_all, e2_all = local_frames(q[query_idx])
    rho = np.zeros((len(query_idx), K), np.float32)
    phi = np.zeros((len(query_idx), K), np.float32)
    nb_idx = np.full((len(query_idx), K), -1, np.int64)
    cmax, cmin = np.cos(cfg.rho_max * DEG), np.cos(cfg.rho_min * DEG)

    for s in range(0, len(query_idx), chunk):
        qi = query_idx[s:s + chunk]
        cosang = q[qi] @ q.T                                            # (n, N)
        cand = (cosang > cmax) & (cosang < cmin)
        key = np.where(cand, -cosang, np.inf)                           # nearest first
        if N > K:
            part = np.argpartition(key, K - 1, axis=1)[:, :K]
        else:
            part = np.tile(np.arange(N), (len(qi), 1))
        kk = np.take_along_axis(key, part, 1)
        order = np.argsort(kk, axis=1)
        part = np.take_along_axis(part, order, 1)
        kk = np.take_along_axis(kk, order, 1)
        valid = np.isfinite(kk)
        n_k = part.shape[1]
        qn = q[part]                                                    # (n, K, 3)
        e1, e2 = e1_all[s:s + chunk], e2_all[s:s + chunk]
        c0 = np.einsum('nkj,nj->nk', qn, q[qi])
        a1 = np.einsum('nkj,nj->nk', qn, e1)
        a2 = np.einsum('nkj,nj->nk', qn, e2)
        r = np.degrees(np.arctan2(np.hypot(a1, a2), c0))
        f = np.degrees(np.arctan2(a2, a1)) % 360.
        rho[s:s + chunk, :n_k] = np.where(valid, r, 0)
        phi[s:s + chunk, :n_k] = np.where(valid, f, 0)
        nb_idx[s:s + chunk, :n_k] = np.where(valid, part, -1)
    return {'rho': rho, 'phi': phi, 'nb_idx': nb_idx, 'e1': e1_all, 'e2': e2_all, 'query_idx': query_idx}


def polar_grid_directions(q0: np.ndarray, e1: np.ndarray, e2: np.ndarray, cfg: NeighbourhoodConfig) -> np.ndarray:
    """(Nq, n_rho, n_phi, 3) unit directions at the centres of the polar grid bins"""
    rr = (np.arange(cfg.n_rho) + 0.5) * cfg.rho_max / cfg.n_rho * DEG
    pp = (np.arange(cfg.n_phi) + 0.5) * 360. / cfg.n_phi * DEG
    cr, sr = np.cos(rr)[:, None, None], np.sin(rr)[:, None, None]
    cp, sp = np.cos(pp)[None, :, None], np.sin(pp)[None, :, None]
    return (cr * q0[:, None, None, :] + sr * (cp * e1[:, None, None, :] + sp * e2[:, None, None, :]))


def visibility_masks(q0, e1, e2, cfg: NeighbourhoodConfig, geometry: DetectorGeometry, chunk: int = 1024,
                     use_table: bool = False) -> np.ndarray:
    """(Nq, n_rho, n_phi) bool detector visibility of the polar grid of each query spot
    (use_table: nearest lookup in geometry.mask_table(), much faster, for spots on the detector)"""
    if use_table:
        tth, chi = qunit_to_twchi(q0)
        return geometry.lookup_masks(tth, chi, cfg)[0]
    out = np.zeros((len(q0), cfg.n_rho, cfg.n_phi), bool)
    for s in range(0, len(q0), chunk):
        d = polar_grid_directions(q0[s:s + chunk], e1[s:s + chunk], e2[s:s + chunk], cfg)
        out[s:s + chunk] = geometry.visible_q(d)
    return out


def rasterize(rho: np.ndarray, phi: np.ndarray, valid: np.ndarray, cfg: NeighbourhoodConfig,
              weights: Optional[np.ndarray] = None) -> np.ndarray:
    """(Nq, n_rho, n_phi) float32 occupancy image: bilinear splatting (circular along phi, clipped along rho)"""
    Nq, K = rho.shape
    w = valid.astype(np.float32) if weights is None else weights * valid
    fr = rho / cfg.rho_max * cfg.n_rho - 0.5
    fp = phi / 360. * cfg.n_phi - 0.5
    r0, p0 = np.floor(fr).astype(np.int64), np.floor(fp).astype(np.int64)
    dr, dp = fr - r0, fp - p0
    img = np.zeros((Nq, cfg.n_rho * cfg.n_phi), np.float32)
    rows = np.repeat(np.arange(Nq), K).reshape(Nq, K)
    for ir, wr in ((r0, 1 - dr), (r0 + 1, dr)):
        okr = (ir >= 0) & (ir < cfg.n_rho)
        for ip, wp in ((p0, 1 - dp), (p0 + 1, dp)):
            ww = (w * wr * wp * okr).ravel()
            flat = (np.clip(ir, 0, cfg.n_rho - 1) * cfg.n_phi + ip % cfg.n_phi).ravel()
            np.add.at(img, (rows.ravel(), flat), ww)
    return img.reshape(Nq, cfg.n_rho, cfg.n_phi)


def visible_fraction(q: np.ndarray, cfg: NeighbourhoodConfig, geometry: DetectorGeometry,
                     n_rho: int = 8, n_phi: int = 36) -> np.ndarray:
    """(N,) fraction of the area of the disk rho <= rho_max around each spot q (N, 3) seen by the detector
    (coarse polar grid, cells weighted by their area ~ sin(rho))"""
    coarse = NeighbourhoodConfig(rho_max=cfg.rho_max, n_rho=n_rho, n_phi=n_phi)
    e1, e2 = local_frames(q)
    vis = visibility_masks(q, e1, e2, coarse, geometry)                       # (N, n_rho, n_phi)
    w = np.sin((np.arange(n_rho) + 0.5) * cfg.rho_max / n_rho * DEG)
    return np.einsum('nrp,r->n', vis.astype(float), w) / (w.sum() * n_phi)


def select_queries(tth, chi, cfg: NeighbourhoodConfig, geometry: DetectorGeometry, use_table: bool = False) -> np.ndarray:
    """indices of the spots whose neighbourhood is (almost) fully on the detector (cfg.min_visible)"""
    if not cfg.min_visible:
        return np.arange(len(tth))
    if use_table:
        return np.where(geometry.lookup_masks(tth, chi, cfg)[1] >= cfg.min_visible)[0]
    q = twchi_to_qunit(tth, chi)
    return np.where(visible_fraction(q, cfg, geometry) >= cfg.min_visible)[0]


# ---------------------------------------------------------------------------------------------- whole pattern
def encode_pattern(tth, chi, cfg: NeighbourhoodConfig, geometry: DetectorGeometry,
                   query_idx: Optional[np.ndarray] = None, with_mask: bool = True, use_table: bool = False) -> dict:
    """sparse neighbourhood encoding of (some) spots of a Laue pattern given by 2theta, chi (deg)

    :return: dict of extract_neighbours() + 'q' (N, 3), 'q0' (Nq, 3), 'mask' (Nq, n_rho, n_phi) bool,
             'tth0', 'chi0' (Nq,) of the query spots
    """
    tth, chi = np.asarray(tth, float), np.asarray(chi, float)
    q = twchi_to_qunit(tth, chi)
    enc = extract_neighbours(q, cfg, query_idx)
    qi = enc['query_idx']
    enc['q'] = q
    enc['q0'] = q[qi]
    enc['tth0'], enc['chi0'] = tth[qi].astype(np.float32), chi[qi].astype(np.float32)
    if with_mask:
        enc['mask'] = visibility_masks(q[qi], enc['e1'], enc['e2'], cfg, geometry, use_table=use_table)
    return enc


def extract_neighbours_torch(q: np.ndarray, cfg: NeighbourhoodConfig, query_idx: np.ndarray, device='cpu'):
    """torch version of extract_neighbours() (same output, rho / phi / nb_idx as torch tensors on `device`;
    'e1', 'e2', 'query_idx' numpy). Fast on GPU; also faster than numpy on CPU for dense patterns"""
    import torch
    qt = torch.as_tensor(np.asarray(q, np.float32), device=device)
    qi = torch.as_tensor(np.asarray(query_idx), device=device, dtype=torch.long)
    e1_np, e2_np = local_frames(np.asarray(q, float)[query_idx])
    e1 = torch.as_tensor(e1_np, dtype=torch.float32, device=device)
    e2 = torch.as_tensor(e2_np, dtype=torch.float32, device=device)
    q0 = qt[qi]
    cosang = q0 @ qt.T                                                    # (Nq, N)
    cmax, cmin = np.cos(cfg.rho_max * DEG), np.cos(cfg.rho_min * DEG)
    key = torch.where((cosang > cmax) & (cosang < cmin), cosang, torch.full_like(cosang, -2.))
    K = min(cfg.k_max, qt.shape[0])
    val, part = key.topk(K, dim=1)                                        # nearest first
    valid = val > -1.5
    qn = qt[part]                                                         # (Nq, K, 3)
    c0 = (qn * q0[:, None]).sum(-1)
    a1 = (qn * e1[:, None]).sum(-1)
    a2 = (qn * e2[:, None]).sum(-1)
    rho = torch.rad2deg(torch.atan2(torch.hypot(a1, a2), c0))
    phi = torch.remainder(torch.rad2deg(torch.atan2(a2, a1)), 360.)
    Nq = len(query_idx)
    out_r = torch.zeros((Nq, cfg.k_max), device=device)
    out_p = torch.zeros((Nq, cfg.k_max), device=device)
    out_i = torch.full((Nq, cfg.k_max), -1, dtype=torch.long, device=device)
    out_r[:, :K] = torch.where(valid, rho, 0.)
    out_p[:, :K] = torch.where(valid, phi, 0.)
    out_i[:, :K] = torch.where(valid, part, -1)
    return {'rho': out_r, 'phi': out_p, 'nb_idx': out_i, 'e1': e1_np, 'e2': e2_np, 'query_idx': np.asarray(query_idx)}
