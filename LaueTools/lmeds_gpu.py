"""LMedS spot rejection (spot_selection.lmeds_rejection()) with the quadruplet algebra on the GPU (torch)

lmeds_rejection() spends 80 % of its time in quad_strains(): analytic UB.B0 of 4000 quadruplets and their strain
derivatives (16 perturbed positions) only to rank the quadruplets by kappa. Here this ranking is done for many
grain-images at once on the GPU, with closed-form 3x3 algebra (cofactor inverses and determinants, elementwise 3x3
products, one 3x3 inverse per evaluation, series of the square root of F F^T). Same candidates, removed spots and
refits as spot_selection.lmeds_rejection() (tests of 2026-11-27 on 182 Zr and 23 Cr grain-images of a Cr/Zr map:
kappa to 1e-11, identical removed spots and pixdev); 1.1 ms per grain-image on an A6000 (float64) against ~270 ms of
cpu for the numpy version. The rest stays on the cpus, as in lmeds_rejection():
  1. lmeds_prepare(): spot directions u at the measured positions and +-h pixel (cpu, per grain-image);
  2. lmeds_candidates(): kappa of the quadruplets of a batch of grain-images, the nb_lmeds best of each (GPU);
  3. lmeds_finish(): positions predicted by the candidates, least median, outliers, refine() (cpu, per grain-image).
The quadruplets depend only on (nb of spots, nb_quads, seed) (same rule as lmeds_rejection(): rng(seed) per
grain-image), so they are computed once per nb of spots (quadruplets()).

    preps = [lmeds_prepare(g) for g in grains]
    cands = lmeds_candidates(preps, device='cuda')
    results = [lmeds_finish(g, p, c) for g, p, c in zip(grains, preps, cands)]
or lmeds_rejection_batch(grains) (same output as lmeds_rejection() for each grain-image)
"""
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

from LaueTools import spot_selection as SP

LMEDS_DEFAULTS = dict(k=3.0, min_spots=15, max_removed=0.5, nb_quads=4000, nb_lmeds=400, min_threshold_px=0.3,
                      seed=0)


# ----------------------------------------------------------------------------------------------------------------------
#  quadruplets (cpu, cached per nb of spots)
# ----------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=512)
def quadruplets(n: int, nb_quads: int = 4000, seed: int = 0) -> np.ndarray:
    """quadruplets of lmeds_rejection() for n spots (rng(seed), spot_selection.random_quadruplets()), cached"""
    q = SP.random_quadruplets(n, nb_quads, np.random.default_rng(seed))
    q.setflags(write=False)
    return q


# ----------------------------------------------------------------------------------------------------------------------
#  step 1 (cpu): directions
# ----------------------------------------------------------------------------------------------------------------------
def lmeds_prepare(grain: dict, sel=None, h: float = 0.05) -> dict:
    """'u' (5, n, 3): unit q directions at the measured positions, then X + h, X - h, Y + h, Y - h (pixel); 'hkl'
    (n, 3): B0 . hkl; 'sel': spot indices of the grain"""
    sel = np.arange(len(grain['hkl'])) if sel is None else np.asarray(sel)
    X, Y = grain['X'][sel], grain['Y'][sel]
    u = np.stack([SP.spot_directions(grain, X + dx, Y + dy)
                  for dx, dy in ((0., 0.), (h, 0.), (-h, 0.), (0., h), (0., -h))])
    return {'u': u, 'hkl': (grain['B0'] @ grain['hkl'][sel].T).T, 'sel': sel, 'h': h}


# ----------------------------------------------------------------------------------------------------------------------
#  step 2 (GPU): kappa of the quadruplets, best candidates
# ----------------------------------------------------------------------------------------------------------------------
def _det3(M):
    return (M[..., 0, 0] * (M[..., 1, 1] * M[..., 2, 2] - M[..., 1, 2] * M[..., 2, 1])
            - M[..., 0, 1] * (M[..., 1, 0] * M[..., 2, 2] - M[..., 1, 2] * M[..., 2, 0])
            + M[..., 0, 2] * (M[..., 1, 0] * M[..., 2, 1] - M[..., 1, 1] * M[..., 2, 0]))


def _inv3(M, det):
    """inverse of 3x3 matrices (adjugate / det; det != 0 is the caller's business)"""
    import torch
    r0, r1, r2 = M[..., 0, :], M[..., 1, :], M[..., 2, :]
    adj = torch.stack([torch.linalg.cross(r1, r2), torch.linalg.cross(r2, r0), torch.linalg.cross(r0, r1)], dim=-1)
    return adj / det[..., None, None]


def _safe(det, ok):
    import torch
    return torch.where(ok, det, torch.ones_like(det))


def _strain_from_ubb0(UBB0, ok, iters: int = 12):   # reference (_kappa_batch)
    """deviatoric strain components (B, 6) (spot_selection._deviatoric_batch() with B0 = I): A = inv(UBB0)^T,
    V = sqrt(A A^T) normalised to det 1, minus I. Square root by Denman-Beavers iterations"""
    import torch
    d = _safe(_det3(UBB0), ok)
    A = _inv3(UBB0, d).transpose(1, 2)
    M = A @ A.transpose(1, 2)
    dm = _det3(M)
    good = ok & (dm > 0)
    M = M / torch.pow(torch.where(good, dm, torch.ones_like(dm)), 1. / 3)[:, None, None]
    M = torch.where(good[:, None, None], M, torch.eye(3, dtype=M.dtype, device=M.device).expand_as(M))
    Y, Z = M, torch.eye(3, dtype=M.dtype, device=M.device).expand_as(M).clone()
    for _ in range(iters):
        dy, dz = _det3(Y), _det3(Z)
        Y, Z = 0.5 * (Y + _inv3(Z, dz)), 0.5 * (Z + _inv3(Y, dy))
    V = Y - torch.eye(3, dtype=M.dtype, device=M.device)
    return torch.stack([V[:, i, j] for i, j in SP._IJ], dim=1), good


def _kappa_batch(u5, hkl, quads, dtype):
    """reference (slow): u5 (5, N, 3), hkl (N, 3) (all the spots of the batch, torch), quads (B, 4) global indices ->
    (sum of the squared strain differences of the 16 perturbations (B,), ok (B,)), algebra of
    spot_selection.quad_strains() (Denman-Beavers square root)"""
    import torch
    H4 = hkl[quads]                                         # (B, 4, 3)
    Hc = H4[:, :3].transpose(1, 2)                          # columns h_1 h_2 h_3
    dh = _det3(Hc)
    ok = dh.abs() > 1e-6
    Hinv = _inv3(Hc, _safe(dh, ok))
    alpha = (Hinv @ H4[:, 3, :, None])[..., 0]
    ok &= torch.all(alpha.abs() > 1e-6, dim=1)

    def ubb0(U4, ok):
        U = U4[:, :3].transpose(1, 2)
        M = U * alpha[:, None, :]
        dm = _det3(M)
        ok = ok & (dm.abs() > 1e-9)
        lam = (_inv3(M, _safe(dm, ok)) @ U4[:, 3, :, None])[..., 0]
        ok = ok & torch.all(lam > 0, dim=1)
        R = (U * lam[:, None, :]) @ Hinv
        d = _det3(R).abs()
        ok = ok & (d > 0)
        R = R / torch.pow(torch.where(ok, d, torch.ones_like(d)), 1. / 3)[:, None, None]
        return R, ok

    base = u5[0][quads]                                     # (B, 4, 3)
    _, ok = ubb0(base, ok)
    sumsq = torch.zeros(len(quads), dtype=dtype, device=hkl.device)
    for ip, im in ((1, 2), (3, 4)):
        for k in range(4):
            res = []
            for ii in (ip, im):
                v = base.clone()
                v[:, k] = u5[ii][quads[:, k]]
                Rb, okb = ubb0(v, ok)
                ok = ok & okb
                e, g = _strain_from_ubb0(Rb, okb)
                ok = ok & g
                res.append(e)
            sumsq += torch.sum((res[0] - res[1]) ** 2, dim=1)   # / (2h)^2 applied by the caller
    return sumsq, ok


_SQRT_SERIES = (1 / 2, -1 / 8, 1 / 16, -5 / 128, 7 / 256)   # sqrt(I + E) = I + sum c_k E^k


def _mm3(A, B):
    """products of 3x3 matrices (B, 3, 3), elementwise (much faster than the batched gemm of tiny matrices)"""
    return (A[..., :, :, None] * B[..., None, :, :]).sum(dim=-2)


def _mv3(A, v):
    return (A * v[..., None, :]).sum(dim=-1)


def _kappa_fast(u5, hkl, quads, dtype):
    """_kappa_batch() with less algebra (same kappa to ~1e-9 for |strain| ~1e-3):
    UBB0 = U diag(lam) inv(H) with u_4 = U mu, lam_i = mu_i / alpha_i, so A = inv(UBB0)^T = inv(U)^T diag(1/lam) H^T
    and F F^T = W (H^T H) W^T, W = inv(U)^T diag(1/lam): one 3x3 inverse per evaluation. sqrt of F F^T (det
    normalised to 1, = I + E) by its series to E^5"""
    import torch
    H4 = hkl[quads]
    Hc = H4[:, :3].transpose(1, 2)
    dh = _det3(Hc)
    ok = dh.abs() > 1e-6
    Hinv = _inv3(Hc, _safe(dh, ok))
    alpha = _mv3(Hinv, H4[:, 3])
    ok &= torch.all(alpha.abs() > 1e-6, dim=1)
    G = _mm3(Hc.transpose(1, 2), Hc)                             # h_i . h_j
    palpha = alpha.prod(dim=1)
    eye = torch.eye(3, dtype=dtype, device=hkl.device)

    def stretch(U4, ok):
        U = U4[:, :3].transpose(1, 2)
        du = _det3(U)
        ok = ok & ((du * palpha).abs() > 1e-9)
        Ui = _inv3(U, _safe(du, ok))
        lam = _mv3(Ui, U4[:, 3]) / alpha
        ok = ok & torch.all(lam > 0, dim=1)
        W = Ui.transpose(1, 2) / torch.where(ok[:, None], lam, torch.ones_like(lam))[:, None, :]
        M = _mm3(_mm3(W, G), W.transpose(1, 2))
        dm = _det3(M)
        ok = ok & (dm > 0)
        E = M / torch.pow(torch.where(ok, dm, torch.ones_like(dm)), 1. / 3)[:, None, None] - eye
        V, P = _SQRT_SERIES[0] * E, E
        for c in _SQRT_SERIES[1:]:
            P = _mm3(P, E)
            V = V + c * P
        return torch.stack([V[:, i, j] for i, j in SP._IJ], dim=1), ok

    base = u5[0][quads]
    _, ok = stretch(base, ok)
    sumsq = torch.zeros(len(quads), dtype=dtype, device=hkl.device)
    for ip, im in ((1, 2), (3, 4)):
        for k in range(4):
            res = []
            for ii in (ip, im):
                v = base.clone()
                v[:, k] = u5[ii][quads[:, k]]
                e, ok = stretch(v, ok)
                res.append(e)
            sumsq += torch.sum((res[0] - res[1]) ** 2, dim=1)
    return sumsq, ok


KAPPA_FUNCTIONS = {'exact': _kappa_batch, 'fast': _kappa_fast}


def _rank_batch(preps, batch, nb_quads, nb_lmeds, seed, device, dtype, kappa):
    """candidates of the grain-images batch (indices in preps) on one device"""
    import torch
    u5 = np.concatenate([preps[i]['u'] for i in batch], axis=1)
    hkl = np.concatenate([preps[i]['hkl'] for i in batch], axis=0)
    offs = np.cumsum([0] + [len(preps[i]['sel']) for i in batch])
    qs = [quadruplets(len(preps[i]['sel']), nb_quads, seed) for i in batch]
    lens_np = np.array([len(q) for q in qs])
    allq = np.concatenate([q + o for q, o in zip(qs, offs[:-1])])
    h = preps[batch[0]]['h']
    with torch.no_grad():
        s, ok = KAPPA_FUNCTIONS[kappa](torch.as_tensor(u5, dtype=dtype, device=device),
                                       torch.as_tensor(hkl, dtype=dtype, device=device),
                                       torch.as_tensor(allq, dtype=torch.long, device=device), dtype)
        kap = torch.sqrt(s / 6.) / (2 * h)               # rms over the 6 components of the 8-column jacobian
        kap = torch.where(ok & torch.isfinite(kap), kap, torch.full_like(kap, float('inf')))
        # padded (grain-images, quadruplets) table, nb_lmeds smallest of each row
        lens = torch.as_tensor(lens_np, device=device)
        L = int(lens_np.max())
        row = torch.repeat_interleave(torch.arange(len(batch), device=device), lens)
        col = torch.arange(len(allq), device=device) - torch.repeat_interleave(
            torch.as_tensor(np.cumsum(np.r_[0, lens_np])[:-1], device=device), lens)
        table = torch.full((len(batch), L), float('inf'), dtype=dtype, device=device)
        table[row, col] = kap
        val, idx = torch.topk(table, min(nb_lmeds, L), dim=1, largest=False)
        nvalid = torch.isfinite(table).sum(dim=1)
        val, idx, nvalid = val.cpu().numpy(), idx.cpu().numpy(), nvalid.cpu().numpy()
    return {i: (idx[r][np.isfinite(val[r])] if nvalid[r] >= 10 else None) for r, i in enumerate(batch)}


def gpu_devices() -> list:
    """['cuda:0', ...] of the visible GPUs, [] without GPU or torch"""
    try:
        import torch
    except ImportError:
        return []
    return [f'cuda:{k}' for k in range(torch.cuda.device_count())] if torch.cuda.is_available() else []


def lmeds_candidates(preps: Sequence[dict], nb_quads: int = 4000, nb_lmeds: int = 400, seed: int = 0,
                     device=None, dtype=None, max_quads_per_pass: int = 1_000_000, kappa: str = 'fast') -> list:
    """for each prepared grain-image (lmeds_prepare()): indices (in quadruplets(n, nb_quads, seed)) of its nb_lmeds
    valid quadruplets of smallest kappa (strain error per pixel), sorted by kappa; None if fewer than 10 are valid
    (lmeds_rejection() keeps all the spots then). device: None (all the visible GPUs, else cpu), a device name, or a
    list of devices (batches of at most max_quads_per_pass quadruplets distributed over them, one thread each).
    kappa: 'fast' (default) or 'exact' (reference algebra, slower)"""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    devices = ([device] if isinstance(device, str) else list(device)) if device else (gpu_devices() or ['cpu'])
    dtype = dtype or torch.float64
    out = [None] * len(preps)
    batches, batch, nq = [], [], 0
    for i, p in enumerate(preps):
        n = len(p['sel'])
        if n < 4:
            continue
        q = quadruplets(n, nb_quads, seed)
        if batch and nq + len(q) > max_quads_per_pass:
            batches.append(batch)
            batch, nq = [], 0
        batch.append(i)
        nq += len(q)
    if batch:
        batches.append(batch)

    def run(k):
        res = {}
        for b in batches[k::len(devices)]:
            res.update(_rank_batch(preps, b, nb_quads, nb_lmeds, seed, devices[k], dtype, kappa))
        return res
    devices = devices[:max(1, len(batches))]
    if len(devices) == 1:
        results = [run(0)]
    else:
        with ThreadPoolExecutor(len(devices)) as ex:
            results = list(ex.map(run, range(len(devices))))
    for r in results:
        for i, c in r.items():
            out[i] = c
    return out


# ----------------------------------------------------------------------------------------------------------------------
#  step 3 (cpu): least median, outliers, refinement
# ----------------------------------------------------------------------------------------------------------------------
def lmeds_finish(grain: dict, prep: dict, cand: Optional[np.ndarray], k: float = 3.0, min_spots: int = 15,
                 max_removed: float = 0.5, nb_quads: int = 4000, min_threshold_px: float = 0.3, seed: int = 0,
                 first: Optional[dict] = None, **_) -> dict:
    """end of spot_selection.lmeds_rejection() with the candidates of lmeds_candidates(): same output
    {'initial', 'final', 'removed', 'lmeds_px'}"""
    allsel = prep['sel']
    first = first or SP.refine(grain, allsel)
    n = len(allsel)
    if first is None:
        return {'initial': None, 'final': None, 'removed': [], 'lmeds_px': np.nan}
    if cand is None or len(cand) == 0:
        return {'initial': first, 'final': first, 'removed': [], 'lmeds_px': np.nan}
    g = {**grain, 'hkl': grain['hkl'][allsel], 'X': grain['X'][allsel], 'Y': grain['Y'][allsel]}
    quads = quadruplets(n, nb_quads, seed)[cand]
    UBB0, _ = SP.quad_matrices(prep['u'][0], prep['hkl'], quads)
    Xp, Yp = SP.quad_predicted_xy(g, UBB0)
    d = np.hypot(Xp - g['X'][None], Yp - g['Y'][None])
    meds = np.median(d, axis=1)
    j = int(np.argmin(meds))
    scale = 1.4826 * (1 + 5. / max(n - 4, 1)) * meds[j]
    n_keep = max(min_spots, int(np.ceil(n * (1 - max_removed))))
    out = np.nonzero(d[j] > max(k * scale, min_threshold_px))[0]
    out = out[np.argsort(-d[j][out])][:max(0, n - n_keep)]
    keep = np.setdiff1d(np.arange(n), out)
    final = SP.refine(grain, allsel[keep], p0=first['p']) if len(out) else first
    if final is None:
        final, out = first, np.array([], int)
    return {'initial': first, 'final': final, 'removed': sorted(int(allsel[i]) for i in out),
            'lmeds_px': float(meds[j])}


def lmeds_rejection_batch(grains: Sequence[dict], device=None, **kw) -> list:
    """spot_selection.lmeds_rejection() of each grain-image, quadruplet ranking batched on the GPU"""
    kw = {**LMEDS_DEFAULTS, **kw}
    preps = [lmeds_prepare(g) for g in grains]
    cands = lmeds_candidates(preps, kw['nb_quads'], kw['nb_lmeds'], kw['seed'], device=device)
    return [lmeds_finish(g, p, c, **kw) for g, p, c in zip(grains, preps, cands)]
