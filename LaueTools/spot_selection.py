"""Best set of Laue spots for the most reliable strain of a grain (resolution of the structural parameters)

The deviatoric strain (and orientation) of a grain is fitted on the positions of its indexed spots (8 parameters, as
FitOrient.fit_on_demand_strain: 5 deviatoric strain + 3 small rotations). Its reliability depends on
  - the number of spots N (more equations),
  - the residual mean pixel deviation (noise and bias of the positions),
  - how the spots are spread on the detector (solid angle): spots concentrated in a small cone leave combinations of
    strain components undetermined.

FIGURE OF MERIT (predicted strain resolution, the smaller the better):
    sigma_strain = s * sqrt(mean of the diagonal of G (J^T J)^-1 G^T)          (1e-4 units in the tables)
  J: derivatives of the 2N spot coordinates (pixel) with respect to the 8 parameters; s: rms residual (pixel, with
  2N - 8 degrees of freedom); G: derivatives of the 6 components of the deviatoric strain with respect to the
  parameters. It contains the three criteria: N and the spread through J^T J, the residuals through s.
  Spread indicators are also given: solid angle of the convex hull of the scattering directions (q unit vectors), and
  isotropy = smallest / largest eigenvalue of the orientation tensor of the q directions.

SELECTION (select_spots()): backward elimination. At each step the spot whose removal lowers sigma_strain the most
  is removed (refit without it), while the gain is at least min_gain (relative) and at least min_spots remain. A spot
  with a large residual is removed only if the precision gained by a smaller s is not lost by fewer or less spread
  spots. residual_rejection(): the usual rule (residual > median + k MAD, iterated) for comparison.

LEAVE-ONE-OUT: loo_rejection() (test of 2026-11-26 on 5569 refinements of 6 Zr grains of a Cr/Zr map):
  strain noise between neighbouring map points 4.20 -> 2.62e-4 (-38 %), median pixdev 0.569 -> 0.404 px, 2.4 spots
  removed on average (5.4 %), grain-images with pixdev <= 1 px 90.4 -> 97.9 %; residual rule 2.96e-4, greedy on the
  predicted resolution 3.84e-4 (the predicted resolution assumes unbiased random errors: it keeps biased spots of
  large weight; it is a good predictor of the strain error of a set of spots, not a rejection criterion), same number
  of spots removed at random 4.62e-4. Number and spread (subsets of n spots): the strain error falls as 1/sqrt(n) and
  is 6 times smaller for spots spread over the detector than for spots clustered in a cone (n = 10).

ANALYTIC STRAIN FROM 4 SPOTS (quad_matrices(), quad_strains(), quadruplet_analysis(), test of 2026-11-27, same 5569
Zr grain-images + 1396 synthetic ones with known strain, sigma 0.3 px, 6 % outliers of 1.5-4 px):
  - exact: with noise-free positions every quadruplet gives the least-squares strain (difference < 1e-12);
  - one quadruplet amplifies the pixel error by kappa = 11e-4 (best of 4000) ... 120e-4 (median) strain per pixel,
    large for 4 spots close together (kappa ~ 1 / solid angle of the 4 spots); measured error / (kappa sigma) = 0.73:
    the best quadruplet is 3 times worse than the least squares (3.0 vs 1.06e-4), 9.1 vs 4.2e-4 of map noise;
  - averages of the quadruplets: the median is robust but biased (the 4-spot strain is a nonlinear function of the
    positions: median offset -1.9e-4 on exx compared with the least squares), the 1/kappa^2 weighted mean is ~ the
    least squares and not robust: neither replaces the least squares for the VALUES of the strain;
  - their use is the CHOICE OF THE SPOTS: least median of squares (lmeds_rejection(): the quadruplet whose matrix
    fits the median spot best, spots far from its prediction rejected, then least squares on the others) has a high
    breakdown point (several outliers do not mask each other, unlike residual and leave-one-out tests): synthetic
    error with outliers 1.15e-4 (least squares all spots 1.96, leave-one-out 1.14), precision 98 % / recall 87 %
    (leave-one-out 88 % / 99 %); measured maps: strain noise 4.20 (all) / 2.62 (loo) / 2.18 (lmeds) / 2.16e-4
    (lmeds+loo, lower than loo in the 6 grains), median pixdev 0.569 / 0.404 / 0.416 / 0.399 px, cpu 0.94 / 0.38 /
    0.86 s per grain-image.
  Cr (40 largest grains, 2957 grain-images, 25 spots per pattern, cleaner: 0.4 spot rejected on average): strain noise
    2.63 (all) / 2.38 (loo) / 2.23 (lmeds) / 2.31e-4 (lmeds+loo), median pixdev 0.411 / 0.397 / 0.403 / 0.394 px;
    synthetic with outliers 2.58 (all) / 1.49 (loo) / 1.53 (lmeds), without outliers 1.37 / 1.45 / 1.40 (small cost of
    the false rejections with few spots). Bootstrap over the grains (95 %): lmeds vs loo -7 % [-14, -1] (Cr),
    -18 % [-25, -12] (Zr); lmeds+loo vs lmeds +3 % [-3, +8] (Cr), -1 % [-6, +3] (Zr).
  LMedS + RECLASSIFICATION ('lmeds+rls', 2026-11-27, whole Cr/Zr map, 66280 Zr / 43192 Cr grain-images):
    the LMedS inliers judged again from the least-squares fit (reclassify_rejection()). LMedS alone depends on the
    random draw of the quadruplets (30 % Zr / 8.6 % Cr of grain-images changed between two draws, strain rms 1.5 /
    0.9e-4); with the reclassification 3.0 % / 0.9 % (95th percentile of the difference 0.01e-4), and the neighbour
    noise is lower: Zr 2.33 -> 2.23e-4, Cr 2.60 -> 2.48e-4 (all spots 5.56 / 3.24). Precision set by the nb of
    spots (sigma ~ n^-0.7) and the solid angle (~ omega^-0.8), then pixdev; intensity and energy act through them.
  RECOMMENDED (default since 2026-11-30): reject_spots(grain, 'lmeds+rls') (stage 2 option
    cluster_strain_refinement.refine_clusters_map(spot_rejection='lmeds+rls'), old results:
    cluster_strain_refinement.reject_spots_results()).

Spots are read from the refined .fit files (hkl, Xexp, Yexp, UB, B0, detector parameters): no new peak search.
Strain here: deviatoric strain in the laboratory frame (left stretch of the fitted lattice; frame of q = UB.B0.hkl),
the reference lattice being the B0 of the .fit file.
"""
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np

DEG = np.pi / 180.
STRAIN_KEYS = ('xx', 'yy', 'zz', 'xy', 'xz', 'yz')
_IJ = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def read_grain(fitfile: Union[str, Path]) -> dict:
    """spots and matrices of the (first) grain of a .fit file: 'hkl' (n, 3), 'X', 'Y', 'pixdev' (n,), 'UB', 'B0',
    'detector' (5 calibration parameters), 'pixelsize', 'props' (table of the spots: read_fit_spots() of
    spot_screening, peak shape columns), 'image', 'file'"""
    from LaueTools import orientationclustering as OC
    from LaueTools import spot_screening as SS
    g = OC.read_fitfile_grains(fitfile)[0]
    sp = SS.read_fit_spots(fitfile)
    lines = Path(fitfile).read_text().splitlines()
    det, pix = None, 0.075
    for i, line in enumerate(lines):
        if line.startswith('#DetectorParameters'):
            det = [float(v) for v in lines[i + 1].strip('#[] ').replace(',', ' ').split()]
        elif line.startswith('#pixelsize'):
            pix = float(lines[i + 1].strip('# '))
    return {'hkl': sp[['h', 'k', 'l']].to_numpy(float), 'X': sp['Xexp'].to_numpy(float),
            'Y': sp['Yexp'].to_numpy(float), 'pixdev': sp['pixDev'].to_numpy(float), 'UB': np.asarray(g['UB'], float),
            'B0': np.asarray(g['props']['B0'], float), 'detector': det, 'pixelsize': pix, 'props': sp,
            'file': str(fitfile), 'nb_indexed': g['nb_indexed'], 'pixdev_file': g['pixdev']}


def _matrix(p, initrot):
    from LaueTools.FitOrient import _strain_orient_matrix
    return _strain_orient_matrix(p, initrot)


def _model_xy(p, grain, sel):
    from LaueTools import LaueGeometry as F2TC
    BH = grain['B0'] @ grain['hkl'][sel].T
    q = _matrix(p, grain['UB']) @ BH
    twthe, chi = F2TC.from_qunit_to_twchi(q / np.sqrt(np.sum(q ** 2, axis=0)))
    X, Y = F2TC.calc_xycam_from2thetachi(twthe, chi, grain['detector'], pixelsize=grain['pixelsize'],
                                        kf_direction='Z>0')[:2]
    return np.asarray(X, float), np.asarray(Y, float)


def deviatoric_strain(UB: np.ndarray, B0: np.ndarray) -> np.ndarray:
    """deviatoric strain (3x3, laboratory frame) of the lattice q = UB.B0.hkl with respect to the lattice of B0:
    left stretch V of F = A.inv(A0) (A, A0: direct bases), V / det(V)^(1/3) - I"""
    A = np.linalg.inv(UB @ B0).T
    A0 = np.linalg.inv(B0).T
    F = A @ np.linalg.inv(A0)
    w, v = np.linalg.eigh(F @ F.T)
    V = (v * np.sqrt(w)) @ v.T
    return V / np.cbrt(np.linalg.det(V)) - np.eye(3)


def _strain_vec(p, grain):
    e = deviatoric_strain(_matrix(p, grain['UB']), grain['B0'])
    return np.array([e[i, j] for i, j in _IJ])


def _solid_angle_hull(u: np.ndarray) -> float:
    """solid angle (sr) of the convex hull of unit vectors u (n, 3) (spherical polygon of their gnomonic hull)"""
    from scipy.spatial import ConvexHull
    if len(u) < 3:
        return 0.
    c = u.mean(axis=0)
    c /= np.linalg.norm(c)
    e1 = np.cross(c, [1., 0., 0.] if abs(c[0]) < 0.9 else [0., 1., 0.])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(c, e1)
    d = u @ c
    if np.any(d <= 0.05):
        return np.nan
    pts = np.column_stack([(u @ e1) / d, (u @ e2) / d])   # gnomonic projection: great circles -> lines
    try:
        hull = ConvexHull(pts)
    except Exception:   # noqa: BLE001 (aligned points)
        return 0.
    poly = pts[hull.vertices]
    v = np.column_stack([poly[:, 0], poly[:, 1], np.ones(len(poly))])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    # spherical polygon area = sum of the triangles (fan from vertex 0), Van Oosterom-Strackee formula
    area = 0.
    for k in range(1, len(v) - 1):
        a, b, cc = v[0], v[k], v[k + 1]
        num = abs(np.dot(a, np.cross(b, cc)))
        den = 1 + a @ b + b @ cc + cc @ a
        area += 2 * np.arctan2(num, den)
    return float(area)


def coverage(grain: dict, sel=None, p=None) -> dict:
    """spread of the spots: 'solid_angle_sr' (convex hull of the q directions), 'isotropy' (smallest / largest
    eigenvalue of the orientation tensor of the q directions)"""
    sel = np.arange(len(grain['hkl'])) if sel is None else np.asarray(sel)
    p = np.array([1., 1., 0, 0, 0, 0, 0, 0]) if p is None else p
    q = (_matrix(p, grain['UB']) @ grain['B0'] @ grain['hkl'][sel].T).T
    u = q / np.linalg.norm(q, axis=1, keepdims=True)
    w = np.linalg.eigvalsh(u.T @ u / len(u))
    return {'solid_angle_sr': _solid_angle_hull(u), 'isotropy': float(w[0] / w[-1]) if w[-1] > 0 else 0.}


def refine(grain: dict, sel=None, p0=None) -> Optional[dict]:
    """strain refinement of the grain on the spots sel (indices, default all): 'p' (8 parameters), 'strain' (6
    deviatoric components, lab frame), 'pixdev' (mean distance, pixel), 'rms' (pixel), 'n', 'sigma_strain' (6 predicted
    standard deviations), 'fom' (predicted strain resolution, rms of sigma_strain), 'residuals' (n,), 'sel'"""
    from scipy.optimize import leastsq
    sel = np.arange(len(grain['hkl'])) if sel is None else np.asarray(sel)
    n = len(sel)
    if n < 6:
        return None
    X, Y = grain['X'][sel], grain['Y'][sel]
    p0 = np.array([1., 1., 0, 0, 0, 0, 0, 0]) if p0 is None else p0

    def res(p):
        x, y = _model_xy(p, grain, sel)
        return np.concatenate([x - X, y - Y])

    out = leastsq(res, p0, full_output=1, xtol=1e-11, epsfcn=0.0, maxfev=4000)
    p, cov = out[0], out[1]
    if out[4] not in (1, 2, 3, 4) or cov is None:
        return None
    r = res(p)
    d = np.hypot(r[:n], r[n:])
    dof = max(2 * n - 8, 1)
    s2 = float(np.sum(r ** 2) / dof)
    # strain derivatives (central differences)
    e0 = _strain_vec(p, grain)
    G = np.zeros((6, 8))
    for k in range(8):
        h = 1e-6 if k < 5 else 1e-5
        dp = np.zeros(8)
        dp[k] = h
        G[:, k] = (_strain_vec(p + dp, grain) - _strain_vec(p - dp, grain)) / (2 * h)
    cs = G @ (cov * s2) @ G.T
    sig = np.sqrt(np.clip(np.diag(cs), 0, None))
    return {'p': p, 'strain': e0, 'pixdev': float(d.mean()), 'rms': float(np.sqrt(s2)), 'n': n,
            'sigma_strain': sig, 'fom': float(np.sqrt(np.mean(sig ** 2))), 'residuals': d, 'sel': sel}


def select_spots(grain: dict, min_spots: int = 15, min_gain: float = 0.02, max_removed: float = 0.5,
                 sel=None, verbose: bool = False) -> dict:
    """backward elimination of the spots that most improve the predicted strain resolution (fom): at each step every
    spot is tried out (refit without it); the best removal is kept if it lowers fom by at least min_gain (relative)
    and if at least min_spots and (1 - max_removed) of the spots remain. Returns {'initial', 'final' (refine()
    results), 'removed' (spot indices in the order of removal), 'path' (n, pixdev, fom after each step)}"""
    sel = list(np.arange(len(grain['hkl'])) if sel is None else sel)
    cur = refine(grain, sel)
    if cur is None:
        return {'initial': None, 'final': None, 'removed': [], 'path': []}
    first = cur
    n_min = max(min_spots, int(np.ceil(len(sel) * (1 - max_removed))))
    removed, path = [], [(cur['n'], cur['pixdev'], cur['fom'])]
    while len(sel) > n_min:
        best = None
        # candidates: all spots (cheap enough); refit starts from the current solution
        for k in sel:
            trial = refine(grain, [s for s in sel if s != k], p0=cur['p'])
            if trial is not None and (best is None or trial['fom'] < best[1]['fom']):
                best = (k, trial)
        if best is None or best[1]['fom'] > cur['fom'] * (1 - min_gain):
            break
        sel.remove(best[0])
        removed.append(int(best[0]))
        cur = best[1]
        path.append((cur['n'], cur['pixdev'], cur['fom']))
        if verbose:
            print(f"removed spot {best[0]}: n {cur['n']} pixdev {cur['pixdev']:.3f} fom {1e4 * cur['fom']:.2f}e-4")
    return {'initial': first, 'final': cur, 'removed': removed, 'path': path}


def residual_rejection(grain: dict, k: float = 3.0, min_spots: int = 15, max_removed: float = 0.5) -> dict:
    """usual rejection: spots with residual > median + k x 1.4826 MAD removed (largest first, refit after each
    removal) while at least min_spots and (1 - max_removed) of the spots remain"""
    sel = list(range(len(grain['hkl'])))
    cur = refine(grain, sel)
    first = cur
    removed = []
    n_min = max(min_spots, int(np.ceil(len(sel) * (1 - max_removed))))
    while cur is not None and len(sel) > n_min:
        d = cur['residuals']
        med = np.median(d)
        lim = med + k * 1.4826 * np.median(np.abs(d - med))
        worst = int(np.argmax(d))
        if d[worst] <= lim:
            break
        removed.append(int(sel[worst]))
        sel.pop(worst)
        nxt = refine(grain, sel, p0=cur['p'])
        if nxt is None:
            break
        cur = nxt
    return {'initial': first, 'final': cur, 'removed': removed}


def loo_rejection(grain: dict, k: float = 3.0, min_spots: int = 15, max_removed: float = 0.5,
                  max_solid_angle_loss: float = 0.2, sel=None) -> dict:
    """outliers by leave-one-out (deleted) residuals: each spot is predicted by the fit of all the OTHER spots; the
    spot with the largest deleted residual is removed if it exceeds median + k x 1.4826 MAD of the deleted residuals
    (refit, repeat). A biased spot with a large weight in the fit (far from the others on the detector) pulls the fit
    towards itself and hides its own residual: its deleted residual shows it. Stops at min_spots, at (1 -
    max_removed) of the spots, or before the solid angle of the spots drops by more than max_solid_angle_loss.
    Returns {'initial', 'final', 'removed', 'deleted_residuals' (of the initial set)}"""
    sel = list(np.arange(len(grain['hkl'])) if sel is None else sel)
    cur = refine(grain, sel)
    if cur is None:
        return {'initial': None, 'final': None, 'removed': [], 'deleted_residuals': None}
    first = cur
    omega0 = coverage(grain, sel, cur['p'])['solid_angle_sr']
    n_min = max(min_spots, int(np.ceil(len(sel) * (1 - max_removed))))
    removed, first_dr = [], None
    while len(sel) > n_min:
        dr = np.full(len(sel), np.nan)
        for j, kk in enumerate(sel):
            others = [s for s in sel if s != kk]
            r = refine(grain, others, p0=cur['p'])
            if r is None:
                continue
            x, y = _model_xy(r['p'], grain, np.array([kk]))
            dr[j] = float(np.hypot(x[0] - grain['X'][kk], y[0] - grain['Y'][kk]))
        if first_dr is None:
            first_dr = dr.copy()
        if np.all(np.isnan(dr)):
            break
        med = np.nanmedian(dr)
        lim = med + k * 1.4826 * np.nanmedian(np.abs(dr - med))
        worst = int(np.nanargmax(dr))
        if dr[worst] <= lim:
            break
        trial_sel = [s for s in sel if s != sel[worst]]
        nxt = refine(grain, trial_sel, p0=cur['p'])
        if nxt is None:
            break
        if omega0 and coverage(grain, trial_sel, nxt['p'])['solid_angle_sr'] < (1 - max_solid_angle_loss) * omega0:
            break
        removed.append(int(sel[worst]))
        sel, cur = trial_sel, nxt
    return {'initial': first, 'final': cur, 'removed': removed, 'deleted_residuals': first_dr}


def subset(grain: dict, n: int, kind: str, rng) -> np.ndarray:
    """n spot indices: 'random'; 'spread' (farthest point sampling of the q directions, maximal coverage);
    'clustered' (the n spots closest to a random spot, minimal coverage)"""
    m = len(grain['hkl'])
    q = (grain['UB'] @ grain['B0'] @ grain['hkl'].T).T
    u = q / np.linalg.norm(q, axis=1, keepdims=True)
    if kind == 'random':
        return np.sort(rng.choice(m, n, replace=False))
    start = int(rng.integers(m))
    if kind == 'clustered':
        return np.sort(np.argsort(-(u @ u[start]))[:n])
    chosen = [start]
    dmin = 1 - u @ u[start]
    for _ in range(n - 1):
        k = int(np.argmax(dmin))
        chosen.append(k)
        dmin = np.minimum(dmin, 1 - u @ u[k])
    return np.sort(np.array(chosen))


# ----------------------------------------------------------------------------------------------------------------------
#  STUDY on the grains of a grain-cluster refinement (<results>/<material>/grain_###)
# ----------------------------------------------------------------------------------------------------------------------
def _grain_task(args):
    """all the methods on one (grain, image) .fit file"""
    f, cid, image, seed, kw = args
    rng = np.random.default_rng(seed)
    try:
        g = read_grain(f)
    except Exception:   # noqa: BLE001
        return None
    if len(g['hkl']) < kw.get('min_spots', 15) + 2:
        return None
    sel = select_spots(g, min_spots=kw.get('min_spots', 15), min_gain=kw.get('min_gain', 0.02))
    if sel['initial'] is None or sel['final'] is None:
        return None
    rr = residual_rejection(g, k=kw.get('k_mad', 3.0), min_spots=kw.get('min_spots', 15))
    lo = loo_rejection(g, k=kw.get('k_mad', 3.0), min_spots=kw.get('min_spots', 15))
    a, b = sel['initial'], sel['final']
    nrem = len(sel['removed'])
    rand = refine(g, np.sort(rng.choice(len(g['hkl']), len(g['hkl']) - nrem, replace=False))) if nrem else a
    row = {'cluster': cid, 'image': image, 'n_all': a['n'], 'pixdev_all': a['pixdev'], 'fom_all': a['fom'],
           'n_sel': b['n'], 'pixdev_sel': b['pixdev'], 'fom_sel': b['fom'],
           'n_res': rr['final']['n'] if rr['final'] else np.nan,
           'pixdev_res': rr['final']['pixdev'] if rr['final'] else np.nan,
           'fom_res': rr['final']['fom'] if rr['final'] else np.nan,
           'pixdev_rand': rand['pixdev'] if rand else np.nan, 'fom_rand': rand['fom'] if rand else np.nan,
           'n_loo': lo['final']['n'] if lo['final'] else np.nan,
           'pixdev_loo': lo['final']['pixdev'] if lo['final'] else np.nan,
           'fom_loo': lo['final']['fom'] if lo['final'] else np.nan}
    if lo['final'] is not None:
        cl = coverage(g, lo['final']['sel'], lo['final']['p'])
        row.update({'omega_loo': cl['solid_angle_sr'], 'iso_loo': cl['isotropy']})
    cov_a, cov_b = coverage(g, a['sel'], a['p']), coverage(g, b['sel'], b['p'])
    row.update({'omega_all': cov_a['solid_angle_sr'], 'omega_sel': cov_b['solid_angle_sr'],
                'iso_all': cov_a['isotropy'], 'iso_sel': cov_b['isotropy']})
    for tag, r in (('all', a), ('sel', b), ('res', rr['final']), ('rand', rand), ('loo', lo['final'])):
        for k, key in enumerate(STRAIN_KEYS):
            row[f'e{key}_{tag}'] = r['strain'][k] if r else np.nan
    # properties of the removed spots (peak shape columns of the .fit file) and residuals before removal
    sp = g['props']
    rem = np.zeros(len(sp), bool)
    rem[sel['removed']] = True
    cols = [c for c in ('Intensity', 'pixDev', 'peak_fwaxmaj', 'peak_fwaxmin', 'Xdev', 'Ydev', 'peak_bkg', 'Ipixmax',
                        '2theta_exp', 'chi_exp', 'energy(keV)', 'energy', 'Xexp', 'Yexp', 'h', 'k', 'l') if c in sp]
    spots = sp[cols].copy().rename(columns={'energy(keV)': 'energy'})
    spots['removed_sel'] = rem
    rem2 = np.zeros(len(sp), bool)
    rem2[rr['removed']] = True
    spots['removed_res'] = rem2
    rem3 = np.zeros(len(sp), bool)
    rem3[lo['removed']] = True
    spots['removed_loo'] = rem3
    spots['deleted_residual'] = lo['deleted_residuals'] if lo['deleted_residuals'] is not None else np.nan
    spots['residual_all'] = a['residuals']
    spots['cluster'], spots['image'] = cid, image
    # subsets: role of the number of spots and of their spread (reference: the selected set)
    subs = []
    if kw.get('subsets') and len(b['sel']) >= 30:
        gb = dict(g)
        for key in ('hkl', 'X', 'Y'):
            gb[key] = g[key][b['sel']]
        ref = b['strain']
        for n in kw['subsets']:
            if n >= len(b['sel']):
                continue
            for kind in ('random', 'spread', 'clustered'):
                for rep in range(kw.get('repeats', 4)):
                    s = subset(gb, n, kind, rng)
                    r = refine(gb, s, p0=b['p'])
                    if r is None:
                        continue
                    c = coverage(gb, s, r['p'])
                    subs.append({'cluster': cid, 'image': image, 'n': n, 'kind': kind, 'pixdev': r['pixdev'],
                                 'fom': r['fom'], 'omega': c['solid_angle_sr'], 'iso': c['isotropy'],
                                 'dev_rms': float(np.sqrt(np.mean((r['strain'] - ref) ** 2)))})
    return row, spots, subs


def study_grains(results: Union[str, Path], material: str, mapdims: Sequence[int], out: Union[str, Path],
                 cluster_ids: Optional[Sequence[int]] = None, nb_grains: int = 6, min_spots: int = 15,
                 min_gain: float = 0.02, subsets=(10, 15, 20, 25, 30, 40), subset_images: int = 60,
                 nb_cpus: int = 32, seed: int = 0) -> dict:
    """spot selection methods on the grains of a grain-cluster refinement (<results>/<material>/grain_###): every
    image of each grain refined with all its spots, with the spots selected by select_spots() (predicted strain
    resolution), by residual_rejection(), and with the same number of spots removed at random (control); subsets of
    n spots (random / spread / clustered) on subset_images images per grain; strain noise between neighbouring map
    points (same grain) for each method. Tables and figures in out. Returns the summary"""
    import json
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    out = Path(out)
    if 'RAW_DATA' in out.parts:
        raise PermissionError('RAW_DATA is read only')
    out.mkdir(parents=True, exist_ok=True)
    folder = Path(results) / material
    if cluster_ids is None:
        counts = {int(p.name.split('_')[1]): sum(1 for _ in p.glob('*_g0.fit')) for p in folder.glob('grain_[0-9]*')}
        cluster_ids = [c for c, _ in sorted(counts.items(), key=lambda x: -x[1])[:nb_grains]]
    tasks = []
    rng = np.random.default_rng(seed)
    for cid in cluster_ids:
        files = sorted((folder / f'grain_{cid:03d}').glob('*_g0.fit'))
        sub = set(rng.choice(len(files), min(subset_images, len(files)), replace=False).tolist()) if files else set()
        for k, f in enumerate(files):
            image = int(f.name.split('_')[-2])
            kw = {'min_spots': min_spots, 'min_gain': min_gain, 'subsets': subsets if k in sub else None}
            tasks.append((str(f), cid, image, seed + len(tasks), kw))
    with ProcessPoolExecutor(nb_cpus) as ex:
        res = [r for r in ex.map(_grain_task, tasks, chunksize=4) if r is not None]
    table = pd.DataFrame([r[0] for r in res])
    spots = pd.concat([r[1] for r in res], ignore_index=True) if res else pd.DataFrame()
    subs = pd.DataFrame([s for r in res for s in r[2]])
    table.to_csv(out / f'grains_{material}.csv', index=False)
    spots.to_csv(out / f'spots_{material}.csv', index=False)
    subs.to_csv(out / f'subsets_{material}.csv', index=False)
    summary = {'material': material, 'clusters': [int(c) for c in cluster_ids], 'grain_images': len(table),
               'min_spots': min_spots, 'min_gain': min_gain, 'noise_1e-4': neighbour_noise(table, mapdims)}
    for tag in ('all', 'sel', 'res', 'rand', 'loo'):
        summary[f'median_pixdev_{tag}'] = float(table[f'pixdev_{tag}'].median())
        summary[f'median_fom_1e-4_{tag}'] = float(1e4 * table[f'fom_{tag}'].median())
    for tag in ('all', 'sel', 'res', 'loo'):
        summary[f'mean_n_{tag}'] = float(table[f'n_{tag}'].mean())
    (out / f'summary_{material}.json').write_text(json.dumps(summary, indent=1))
    plot_study(table, spots, subs, summary, out, material)
    return summary


def neighbour_noise(table, mapdims: Sequence[int], tags: Sequence[str] = ('all', 'sel', 'res', 'rand', 'loo')) -> dict:
    """rms (1e-4) of the differences of each strain component between 4-neighbour map points of the same grain, per
    method (columns e<component>_<tag>): the noise of the strain maps (the strain varies slowly inside a grain)"""
    ncols = int(mapdims[0])
    out = {}
    for tag in tags:
        d = []
        for _, g in table.groupby('cluster'):
            e = g.set_index('image')[[f'e{k}_{tag}' for k in STRAIN_KEYS]]
            for step in (1, ncols):
                idx = [i for i in e.index if i + step in e.index and (step != 1 or (i + 1) % ncols)]
                if idx:
                    d.append(e.loc[[i + step for i in idx]].to_numpy() - e.loc[idx].to_numpy())
        d = np.concatenate(d) if d else np.empty((0, 6))
        rms = np.sqrt(np.nanmean(d ** 2, axis=0)) * 1e4 / np.sqrt(2)   # per point
        out[tag] = {**{k: round(float(v), 3) for k, v in zip(STRAIN_KEYS, rms)}, 'mean': round(float(np.nanmean(rms)), 3),
                    'pairs': int(len(d))}
    return out


def plot_study(table, spots, subs, summary, out: Path, material: str):
    """figures of the study of spot selection (role of the number and of the spread of the spots in the strain
    refinement), saved in folder out"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'random': '#4C72B0', 'spread': '#55A868', 'clustered': '#C44E52'}
    # 1. role of the number and of the spread of the spots
    if len(subs):
        fig, axs = plt.subplots(1, 4, figsize=(19, 4.3))
        for kind, g in subs.groupby('kind'):
            m = g.groupby('n').median(numeric_only=True)
            axs[0].plot(m.index, 1e4 * m['dev_rms'], 'o-', color=colors[kind], label=kind)
            axs[1].plot(m.index, 1e4 * m['fom'], 'o-', color=colors[kind], label=kind)
            axs[2].plot(m.index, m['pixdev'], 'o-', color=colors[kind], label=kind)
            axs[3].plot(m.index, m['omega'], 'o-', color=colors[kind], label=kind)
        axs[0].set_ylabel('strain deviation from the selected set (rms, 1e-4)')
        axs[1].set_ylabel('predicted strain resolution (1e-4)')
        axs[2].set_ylabel('mean pixel deviation')
        axs[3].set_ylabel('solid angle of the spots (sr)')
        for ax in axs:
            ax.set_xlabel('nb of spots')
            ax.grid(alpha=.3)
        axs[0].legend(title='subset')
        axs[0].set_yscale('log')
        axs[1].set_yscale('log')
        fig.suptitle(f'{material}: role of the number of spots and of their spread (medians over '
                     f"{subs.groupby(['cluster', 'image']).ngroups} grain-images)")
        fig.tight_layout()
        fig.savefig(out / f'01_nb_spots_spread_{material}.png', dpi=110)
        plt.close(fig)
        # predicted resolution vs measured deviation
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for kind, g in subs.groupby('kind'):
            ax.loglog(1e4 * g['fom'], 1e4 * g['dev_rms'], '.', ms=3, alpha=.4, color=colors[kind], label=kind)
        lim = [1e4 * subs['fom'].quantile(0.01), 1e4 * subs['fom'].quantile(0.99)]
        ax.plot(lim, lim, 'k--', lw=1, label='y = x')
        ax.set_xlabel('predicted strain resolution (1e-4)')
        ax.set_ylabel('measured deviation from the selected set (1e-4)')
        ax.legend()
        ax.set_title('the figure of merit predicts the strain error')
        fig.tight_layout()
        fig.savefig(out / f'02_fom_vs_error_{material}.png', dpi=110)
        plt.close(fig)
    # 3. methods: pixdev, fom, n
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
    lab = {'all': 'all spots', 'sel': 'resolution greedy', 'res': 'residual > 3 MAD', 'rand': 'random removal',
           'loo': 'leave-one-out > 3 MAD'}
    for tag, c in zip(lab, ('grey', '#8172B2', '#4C72B0', '#C44E52', '#55A868')):
        axs[0].hist(table[f'pixdev_{tag}'].clip(upper=2), bins=60, histtype='step', lw=1.5, color=c,
                    label=f"{lab[tag]} (median {table[f'pixdev_{tag}'].median():.3f})")
        axs[1].hist(np.log10(1e4 * table[f'fom_{tag}']), bins=60, histtype='step', lw=1.5, color=c,
                    label=f"{lab[tag]} (median {1e4 * table[f'fom_{tag}'].median():.2f})")
    axs[0].set_xlabel('mean pixel deviation')
    axs[1].set_xlabel('log10 predicted strain resolution (1e-4)')
    axs[2].hist(table['n_all'] - table['n_loo'], bins=np.arange(-0.5, 30), color='#55A868', alpha=.7,
                label='leave-one-out')
    axs[2].hist(table['n_all'] - table['n_sel'], bins=np.arange(-0.5, 30), histtype='step', color='#8172B2', lw=1.5,
                label='resolution greedy')
    axs[2].hist(table['n_all'] - table['n_res'], bins=np.arange(-0.5, 30), histtype='step', color='#4C72B0', lw=1.5,
                label='residual rule')
    axs[2].set_xlabel('nb of spots removed')
    for ax in axs:
        ax.legend(fontsize=8)
    noise = summary['noise_1e-4']
    fig.suptitle(f"{material}, {len(table)} grain-images: strain noise between neighbouring points (1e-4): all "
                 f"{noise['all']['mean']}, leave-one-out {noise['loo']['mean']}, residual rule {noise['res']['mean']}, "
                 f"resolution greedy {noise['sel']['mean']}, random removal {noise['rand']['mean']}")
    fig.tight_layout()
    fig.savefig(out / f'03_methods_{material}.png', dpi=110)
    plt.close(fig)
    # 4. removed spots: what they are
    if len(spots) and 'peak_fwaxmaj' in spots:
        s = spots.copy()
        s['offset'] = np.hypot(s['Xdev'], s['Ydev'])
        s['elongation'] = np.maximum(s['peak_fwaxmaj'], s['peak_fwaxmin']) / np.maximum(
            np.minimum(s['peak_fwaxmaj'], s['peak_fwaxmin']), 1e-3)
        s['snr'] = (s['Ipixmax'] - s['peak_bkg']) / np.sqrt(np.maximum(s['peak_bkg'], 1))
        cols = [('residual_all', 'residual before (pixel)', True), ('deleted_residual', 'deleted residual (pixel)', True),
                ('offset', 'fitted - initial center (pixel)', True),
                ('elongation', 'fwhm ratio', True), ('snr', 'peak / sqrt(bkg)', True),
                ('2theta_exp', '2theta (deg)', False), ('energy', 'energy (keV)', False)]
        fig, axs = plt.subplots(1, len(cols), figsize=(20, 3.8))
        for ax, (c, xl, logy) in zip(axs, cols):
            v = s[c].replace([np.inf, -np.inf], np.nan)
            hi = np.nanpercentile(v, 99.5)
            bins = np.linspace(np.nanmin(v), hi, 40)
            ax.hist(v[~s['removed_loo']].clip(upper=hi), bins=bins, density=True, histtype='step', color='grey',
                    label='kept')
            ax.hist(v[s['removed_loo']].clip(upper=hi), bins=bins, density=True, histtype='step', color='#C44E52',
                    lw=1.5, label='removed (leave-one-out)')
            ax.set_xlabel(xl)
            if logy:
                ax.set_yscale('log')
        axs[0].legend(fontsize=8)
        fig.suptitle(f"{material}: spots removed by the leave-one-out test ({int(s['removed_loo'].sum())} of {len(s)}) and kept")
        fig.tight_layout()
        fig.savefig(out / f'04_removed_spots_{material}.png', dpi=110)
        plt.close(fig)
        # hidden outliers: small residual in the fit, large residual when predicted by the other spots
        fig, ax = plt.subplots(figsize=(6, 5.5))
        k = s['removed_loo'].astype(bool)
        ax.loglog(s.loc[~k, 'residual_all'], s.loc[~k, 'deleted_residual'], '.', ms=2, alpha=.3, color='grey',
                  label='kept')
        ax.loglog(s.loc[k, 'residual_all'], s.loc[k, 'deleted_residual'], '.', ms=4, alpha=.7, color='#C44E52',
                  label='removed (leave-one-out)')
        lim = [1e-2, max(10, float(np.nanmax(s['deleted_residual'])))]
        ax.plot(lim, lim, 'k--', lw=1)
        ax.set_xlabel('residual in the fit of all the spots (pixel)')
        ax.set_ylabel('deleted residual: predicted by the other spots (pixel)')
        ax.set_title('spots that pull the fit hide their residual')
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f'05_deleted_residuals_{material}.png', dpi=110)
        plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
#  ANALYTIC STRAIN FROM 4 LAUE SPOTS (quadruplets)
# ----------------------------------------------------------------------------------------------------------------------
#  The directions of 4 spots of known hkl (8 coordinates) determine the 8 parameters of the lattice (3 orientation + 5
#  deviatoric strain: b/a, c/a, alpha, beta, gamma) exactly, without fit (Diamond/multigrain.four_spots_to_mat):
#    h4 = sum_i alpha_i h_i (i = 1..3, alpha from the hkl);  q_i = lambda_i u_i (u_i measured unit directions)
#    q4 = sum_i alpha_i q_i  ->  [alpha_1 u_1, alpha_2 u_2, alpha_3 u_3] (lambda_1, lambda_2, lambda_3) = u_4  (lambda_4 = 1)
#    UB.B0 = [q_1 q_2 q_3] inv([h_1 h_2 h_3])  (up to a scale: no energy is measured)
#  All lambda_i > 0 is required (else the 4 directions are inconsistent with the hkl). The strain error of a quadruplet
#  is kappa x the pixel error: kappa (strain per pixel, from the derivatives of the 6 strain components with respect to
#  the 8 pixel coordinates) is large when the 4 directions are close or nearly coplanar.

def spot_directions(grain: dict, X=None, Y=None) -> np.ndarray:
    """unit q vectors (n, 3) of the spots (frame of q = UB.B0.hkl) from their pixel positions (default the measured
    ones)"""
    from LaueTools import LaueGeometry as F2TC
    X = grain['X'] if X is None else np.asarray(X, float)
    Y = grain['Y'] if Y is None else np.asarray(Y, float)
    tth, chi = F2TC.calc_uflab(X, Y, grain['detector'], pixelsize=grain['pixelsize'], kf_direction='Z>0')
    return np.asarray(F2TC.from_twchi_to_qunit([tth, chi]), float).T


def _deviatoric_batch(UBB0: np.ndarray, B0: np.ndarray) -> np.ndarray:
    """deviatoric_strain() of a stack of matrices UB.B0 (m, 3, 3) -> (m, 6) components STRAIN_KEYS"""
    A = np.linalg.inv(UBB0).transpose(0, 2, 1)
    F = A @ np.linalg.inv(np.linalg.inv(B0).T)
    w, v = np.linalg.eigh(F @ F.transpose(0, 2, 1))
    V = (v * np.sqrt(np.clip(w, 1e-30, None))[:, None, :]) @ v.transpose(0, 2, 1)
    V = V / np.cbrt(np.linalg.det(V))[:, None, None] - np.eye(3)
    return np.stack([V[:, i, j] for i, j in _IJ], axis=1)


def lattice_ratios(UBB0: np.ndarray) -> np.ndarray:
    """(..., 5): b/a, c/a, alpha, beta, gamma (deg) of the direct lattice of UB.B0 (stack (m, 3, 3) or one matrix)"""
    M = np.asarray(UBB0, float)
    one = M.ndim == 2
    M = M[None] if one else M
    A = np.linalg.inv(M)            # rows: direct basis vectors a, b, c (a_i . q_j = delta_ij)
    a, b, c = (np.linalg.norm(A[:, k], axis=1) for k in range(3))

    def ang(i, j, ni, nj):
        return np.degrees(np.arccos(np.clip(np.sum(A[:, i] * A[:, j], axis=1) / (ni * nj), -1, 1)))
    out = np.stack([b / a, c / a, ang(1, 2, b, c), ang(0, 2, a, c), ang(0, 1, a, b)], axis=1)
    return out[0] if one else out


def quad_matrices(u: np.ndarray, hkl: np.ndarray, quads: np.ndarray):
    """analytic UB.B0 of each quadruplet (m, 4) of spots (unit directions u (n, 3), hkl (n, 3)), normalised to
    |det| = 1 -> (UBB0 (m, 3, 3), ok (m,) bool: well conditioned hkl, consistent directions (all lambda > 0))"""
    quads = np.asarray(quads, int)
    Hc = hkl[quads[:, :3]].transpose(0, 2, 1)               # columns h_1 h_2 h_3
    det_h = np.linalg.det(Hc)
    ok = np.abs(det_h) > 1e-6
    Hc_ok = np.where(ok[:, None, None], Hc, np.eye(3))
    alpha = np.linalg.solve(Hc_ok, hkl[quads[:, 3]][..., None])[..., 0]
    ok &= np.all(np.abs(alpha) > 1e-6, axis=1)
    U = u[quads[:, :3]].transpose(0, 2, 1)                  # columns u_1 u_2 u_3
    M = U * alpha[:, None, :]
    det_m = np.linalg.det(M)
    ok &= np.abs(det_m) > 1e-9
    lam = np.linalg.solve(np.where(ok[:, None, None], M, np.eye(3)), u[quads[:, 3]][..., None])[..., 0]
    ok &= np.all(lam > 0, axis=1)
    UBB0 = (U * lam[:, None, :]) @ np.linalg.inv(Hc_ok)
    d = np.abs(np.linalg.det(UBB0))
    ok &= d > 0
    UBB0 = UBB0 / np.cbrt(np.where(d > 0, d, 1.))[:, None, None]
    return UBB0, ok


def random_quadruplets(n: int, m: int, rng) -> np.ndarray:
    """m distinct random quadruplets of n spots (all of them if C(n, 4) <= m). Vectorised drawing since 2026-11-27
    (first 4 of a random permutation of each row), shared with the GPU version (lmeds_gpu.quadruplets()): same
    quadruplets, hence same results, on cpu and GPU"""
    from itertools import combinations
    from math import comb
    if comb(n, 4) <= m:
        return np.array(list(combinations(range(n), 4)), int).reshape(-1, 4)
    q = np.sort(np.argsort(rng.random((int(1.3 * m), n)), axis=1)[:, :4], axis=1)
    q = np.unique(q, axis=0)
    return q[rng.permutation(len(q))[:m]]


def quad_strains(grain: dict, quads: np.ndarray, X=None, Y=None, h: float = 0.05) -> dict:
    """analytic strain of each quadruplet of spots: 'strain' (m, 6), 'kappa' (m,) strain error (rms of the 6
    components) per pixel of position error (derivatives by +-h pixel), 'lattice' (m, 5) b/a, c/a, alpha, beta,
    gamma, 'UBB0' (m, 3, 3), 'ok' (m,) (valid, finite kappa)"""
    X = grain['X'] if X is None else np.asarray(X, float)
    Y = grain['Y'] if Y is None else np.asarray(Y, float)
    hkl = grain['B0'] @ grain['hkl'].T                     # reciprocal vectors in the B0 frame (exact ratios)
    hkl = hkl.T
    u = spot_directions(grain, X, Y)
    UBB0, ok = quad_matrices(u, hkl, quads)
    e = _deviatoric_batch(np.where(ok[:, None, None], UBB0, np.eye(3)), np.eye(3))
    J = np.zeros((len(quads), 6, 8))
    for col, (dx, dy) in enumerate(((h, 0.), (0., h))):
        up = spot_directions(grain, X + dx, Y + dy)
        um = spot_directions(grain, X - dx, Y - dy)
        for k in range(4):
            res = []
            for uu in (up, um):
                v = u[quads].copy()
                v[:, k] = uu[quads[:, k]]
                Ub, okb = _quad_from_dirs(v, hkl[quads])
                ok &= okb
                res.append(_deviatoric_batch(np.where(okb[:, None, None], Ub, np.eye(3)), np.eye(3)))
            J[:, :, 2 * k + col] = (res[0] - res[1]) / (2 * h)
    kappa = np.sqrt(np.mean(np.sum(J ** 2, axis=2), axis=1))
    ok &= np.isfinite(kappa)
    # strain relative to B0: the B0 frame was used for hkl, so UBB0 here is the matrix of q = UBB0 . (B0 hkl)
    return {'strain': e, 'kappa': kappa, 'lattice': lattice_ratios(np.where(ok[:, None, None], UBB0, np.eye(3))
                                                                    @ grain['B0']),
            'UBB0': UBB0, 'ok': ok, 'quads': np.asarray(quads)}


def _quad_from_dirs(v: np.ndarray, H4: np.ndarray):
    """quad_matrices() with the directions v (m, 4, 3) and reciprocal vectors H4 (m, 4, 3) of each quadruplet"""
    m = len(v)
    idx = np.arange(4 * m).reshape(m, 4)
    return quad_matrices(v.reshape(-1, 3), H4.reshape(-1, 3), idx)


def quad_predicted_xy(grain: dict, UBB0: np.ndarray):
    """pixel positions (X, Y) (m, n) of all the spots of the grain predicted by each matrix UBB0 (m, 3, 3) of
    quad_strains() (q = UBB0 . B0 . hkl)"""
    from LaueTools import LaueGeometry as F2TC
    G = grain['B0'] @ grain['hkl'].T
    q = np.einsum('mij,jn->min', UBB0, G)                   # (m, 3, n)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    m, _, n = q.shape
    tth, chi = F2TC.from_qunit_to_twchi(q.transpose(1, 0, 2).reshape(3, -1))
    X, Y = F2TC.calc_xycam_from2thetachi(tth, chi, grain['detector'], pixelsize=grain['pixelsize'],
                                         kf_direction='Z>0')[:2]
    return np.asarray(X, float).reshape(m, n), np.asarray(Y, float).reshape(m, n)


def quadruplet_analysis(grain: dict, nb_quads: int = 4000, rng=None, X=None, Y=None, k: float = 3.0,
                        min_spots: int = 15, max_removed: float = 0.5, nb_lmeds: int = 400,
                        best_fraction: float = 0.25) -> dict:
    """strain of a single Laue pattern from its quadruplets of spots (analytic, no fit), and spot rejections based on
    them, each followed by a least-squares refine() on the kept spots:
      'quad_best'   : the quadruplet of smallest kappa (best conditioned, 4 spots only)
      'quad_median' : component-wise median of the strains of the best_fraction best-conditioned quadruplets
      'quad_wmean'  : mean of all the quadruplet strains weighted by 1 / kappa^2 (non robust: ~ least squares)
      'lmeds'       : least median of squares: among the nb_lmeds best-conditioned quadruplets, the one whose matrix
                      gives the smallest median distance between predicted and measured positions of ALL the spots;
                      inliers = distance <= max(k x robust scale, 0.3 px), refine() on the inliers
      'vote'        : score of each spot = median over the quadruplets containing it of |strain - quad_median| /
                      kappa; spots with score > median + k MAD rejected (at most max_removed, >= min_spots kept),
                      refine() on the others
    X, Y: positions to use (default measured; e.g. synthetic ones). Returns {method: {'strain' (6,), 'n', 'pixdev',
    'removed' (spot indices)}, 'kappa' (valid quadruplets), 'quad_strain' (valid quadruplets, (m, 6)), 'nb_quads'}"""
    rng = np.random.default_rng(0) if rng is None else rng
    n = len(grain['hkl'])
    g = grain
    if X is not None:
        g = dict(grain, X=np.asarray(X, float), Y=np.asarray(Y, float))
    quads = random_quadruplets(n, nb_quads, rng)
    qs = quad_strains(g, quads)
    ok = qs['ok']
    if ok.sum() < 10:
        return {}
    e, kap, Q = qs['strain'][ok], qs['kappa'][ok], quads[ok]
    out = {'kappa': kap, 'quad_strain': e, 'nb_quads': int(ok.sum())}
    order = np.argsort(kap)
    best = order[:max(1, int(best_fraction * len(order)))]
    emed = np.median(e[best], axis=0)
    out['quad_best'] = {'strain': e[order[0]], 'n': 4, 'pixdev': np.nan, 'removed': [],
                        'kappa': float(kap[order[0]])}
    out['quad_median'] = {'strain': emed, 'n': n, 'pixdev': np.nan, 'removed': []}
    w = 1 / kap ** 2
    out['quad_wmean'] = {'strain': (w[:, None] * e).sum(0) / w.sum(), 'n': n, 'pixdev': np.nan, 'removed': []}
    n_keep = max(min_spots, int(np.ceil(n * (1 - max_removed))))
    # least median of squares
    cand = order[:nb_lmeds]
    Xp, Yp = quad_predicted_xy(g, qs['UBB0'][ok][cand])
    d = np.hypot(Xp - g['X'][None], Yp - g['Y'][None])
    meds = np.median(d, axis=1)
    j = int(np.argmin(meds))
    scale = 1.4826 * (1 + 5. / max(n - 4, 1)) * meds[j]
    inl = np.nonzero(d[j] <= max(k * scale, 0.3))[0]
    if len(inl) < n_keep:
        inl = np.argsort(d[j])[:n_keep]
    r = refine(g, np.sort(inl))
    out['lmeds'] = {'strain': r['strain'] if r else np.full(6, np.nan), 'n': len(inl),
                    'pixdev': r['pixdev'] if r else np.nan,
                    'removed': sorted(set(range(n)) - set(inl.tolist())), 'lmeds_px': float(meds[j])}
    # votes of the quadruplets
    z = np.linalg.norm(e - emed, axis=1) / kap
    score = np.full(n, np.nan)
    for s in range(n):
        m = np.any(Q == s, axis=1)
        if m.any():
            score[s] = np.median(z[m])
    med = np.nanmedian(score)
    lim = med + k * 1.4826 * np.nanmedian(np.abs(score - med))
    bad = [int(s) for s in np.argsort(-np.nan_to_num(score, nan=-1)) if score[s] > lim][:max(0, n - n_keep)]
    keep = np.array(sorted(set(range(n)) - set(bad)))
    r = refine(g, keep)
    out['vote'] = {'strain': r['strain'] if r else np.full(6, np.nan), 'n': len(keep),
                   'pixdev': r['pixdev'] if r else np.nan, 'removed': sorted(bad), 'score': score}
    return out


QUAD_METHODS = ('all', 'loo', 'quad_best', 'quad_median', 'quad_wmean', 'lmeds', 'vote')


def _methods_row(g, X, Y, rng, kw, prefix=''):
    """strain of each QUAD_METHODS on the grain g with positions X, Y -> (row, removed sets)"""
    gg = dict(g, X=X, Y=Y)
    a = refine(gg)
    if a is None:
        return None, None
    lo = loo_rejection(gg, k=kw.get('k_mad', 3.0), min_spots=kw.get('min_spots', 15))
    qa = quadruplet_analysis(gg, nb_quads=kw.get('nb_quads', 4000), rng=rng, k=kw.get('k_mad', 3.0),
                             min_spots=kw.get('min_spots', 15))
    if not qa or lo['final'] is None:
        return None, None
    res = {'all': {'strain': a['strain'], 'n': a['n'], 'pixdev': a['pixdev'], 'removed': []},
           'loo': {'strain': lo['final']['strain'], 'n': lo['final']['n'], 'pixdev': lo['final']['pixdev'],
                   'removed': lo['removed']}}
    res.update({m: qa[m] for m in QUAD_METHODS[2:]})
    row = {f'{prefix}kappa_min': float(qa['kappa'].min()), f'{prefix}kappa_med': float(np.median(qa['kappa'])),
           f'{prefix}nb_quads': qa['nb_quads']}
    for m, r in res.items():
        row[f'{prefix}n_{m}'] = r['n']
        row[f'{prefix}pixdev_{m}'] = r['pixdev']
        for k, key in enumerate(STRAIN_KEYS):
            row[f'{prefix}e{key}_{m}'] = r['strain'][k]
    return row, {m: set(r['removed']) for m, r in res.items()}, a


def _quad_task(args):
    """quadruplet methods on one (grain, image) .fit file: measured positions, and synthetic positions (model of the
    least-squares fit + gaussian noise sigma_px, without / with outliers) when synthetic"""
    f, cid, image, seed, kw = args
    rng = np.random.default_rng(seed)
    try:
        g = read_grain(f)
    except Exception:   # noqa: BLE001
        return None
    n = len(g['hkl'])
    if n < kw.get('min_spots', 15) + 2:
        return None
    out = _methods_row(g, g['X'], g['Y'], rng, kw)
    if out[0] is None:
        return None
    row, rem, a = out
    row.update({'cluster': cid, 'image': image, 'n_spots': n})
    for m in QUAD_METHODS[2:]:
        if m in ('lmeds', 'vote'):
            r = rem[m]
            row[f'overlap_loo_{m}'] = len(r & rem['loo']) / max(1, len(r | rem['loo'])) if (r or rem['loo']) else 1.
    quads = []
    if kw.get('synthetic'):
        sig = kw.get('sigma_px', 0.3)
        Xm, Ym = _model_xy(a['p'], g, np.arange(n))
        etrue = a['strain']
        for scen in ('clean', 'outliers'):
            X = Xm + rng.normal(0, sig, n)
            Y = Ym + rng.normal(0, sig, n)
            bad = set()
            if scen == 'outliers':
                nb = max(1, int(round(kw.get('outlier_fraction', 0.06) * n)))
                bad = set(rng.choice(n, nb, replace=False).tolist())
                for b in bad:
                    amp, phi = rng.uniform(*kw.get('outlier_px', (1.5, 4.0))), rng.uniform(0, 2 * np.pi)
                    X[b] += amp * np.cos(phi)
                    Y[b] += amp * np.sin(phi)
            o = _methods_row(g, X, Y, rng, kw, prefix=f'{scen}_')
            if o[0] is None:
                continue
            r2, rem2, _ = o
            row.update(r2)
            for m in QUAD_METHODS:
                e = np.array([r2[f'{scen}_e{k}_{m}'] for k in STRAIN_KEYS])
                row[f'{scen}_err_{m}'] = float(np.sqrt(np.mean((e - etrue) ** 2)))
                if bad and m in ('loo', 'lmeds', 'vote'):
                    row[f'{scen}_recall_{m}'] = len(rem2[m] & bad) / len(bad)
                    row[f'{scen}_precision_{m}'] = len(rem2[m] & bad) / len(rem2[m]) if rem2[m] else np.nan
            if scen == 'clean':
                # quadruplets: actual error vs kappa x sigma, and vs the solid angle of the 4 spots
                qq = random_quadruplets(n, kw.get('nb_quads_sample', 300), rng)
                qs = quad_strains(dict(g, X=X, Y=Y), qq)
                uu = spot_directions(g, X, Y)
                for j in np.nonzero(qs['ok'])[0]:
                    quads.append({'cluster': cid, 'image': image, 'kappa': qs['kappa'][j],
                                  'err': float(np.sqrt(np.mean((qs['strain'][j] - etrue) ** 2))),
                                  'omega': _solid_angle_hull(uu[qq[j]]),
                                  'dca': qs['lattice'][j, 1] / lattice_ratios(g['B0'])[1] - 1})
    return row, quads


def study_quadruplets(results: Union[str, Path], material: str, mapdims: Sequence[int], out: Union[str, Path],
                      cluster_ids: Optional[Sequence[int]] = None, nb_grains: int = 6, min_spots: int = 15,
                      nb_quads: int = 4000, synthetic_every: int = 4, sigma_px: float = 0.3,
                      outlier_fraction: float = 0.06, outlier_px=(1.5, 4.0), nb_cpus: int = 32, seed: int = 0) -> dict:
    """analytic 4-spot strains compared with the least-squares refinement on the grains of a grain-cluster refinement
    (<results>/<material>/grain_###): every image with its measured spots (strain noise between neighbouring map
    points per method), and one image in synthetic_every with synthetic positions (least-squares model + gaussian
    noise sigma_px per coordinate; 'clean', and 'outliers': outlier_fraction of the spots shifted by outlier_px
    pixels) where the true strain is known. Tables, summary_quadruplets_<material>.json and figures 06-08 in out"""
    import json
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    out = Path(out)
    if 'RAW_DATA' in out.parts:
        raise PermissionError('RAW_DATA is read only')
    out.mkdir(parents=True, exist_ok=True)
    folder = Path(results) / material
    if cluster_ids is None:
        counts = {int(p.name.split('_')[1]): sum(1 for _ in p.glob('*_g0.fit')) for p in folder.glob('grain_[0-9]*')}
        cluster_ids = [c for c, _ in sorted(counts.items(), key=lambda x: -x[1])[:nb_grains]]
    kw0 = {'min_spots': min_spots, 'nb_quads': nb_quads, 'sigma_px': sigma_px, 'outlier_fraction': outlier_fraction,
           'outlier_px': tuple(outlier_px)}
    tasks = []
    for cid in cluster_ids:
        for k, f in enumerate(sorted((folder / f'grain_{cid:03d}').glob('*_g0.fit'))):
            image = int(f.name.split('_')[-2])
            tasks.append((str(f), cid, image, seed + len(tasks),
                          {**kw0, 'synthetic': synthetic_every and k % synthetic_every == 0}))
    t0 = __import__('time').time()
    with ProcessPoolExecutor(nb_cpus) as ex:
        res = [r for r in ex.map(_quad_task, tasks, chunksize=2) if r is not None]
    table = pd.DataFrame([r[0] for r in res])
    quads = pd.DataFrame([q for r in res for q in r[1]])
    table.to_csv(out / f'quadruplets_grains_{material}.csv', index=False)
    quads.to_csv(out / f'quadruplets_sample_{material}.csv', index=False)
    summary = {'material': material, 'clusters': [int(c) for c in cluster_ids], 'grain_images': len(table),
               'synthetic_images': int(table['clean_err_all'].notna().sum()) if 'clean_err_all' in table else 0,
               'sigma_px': sigma_px, 'outlier_fraction': outlier_fraction, 'outlier_px': list(outlier_px),
               'nb_quads': nb_quads, 'time_s': round(__import__('time').time() - t0, 1),
               'noise_1e-4': neighbour_noise(table, mapdims, QUAD_METHODS)}
    for m in QUAD_METHODS:
        summary[f'median_pixdev_{m}'] = float(table[f'pixdev_{m}'].median())
        summary[f'mean_n_{m}'] = float(table[f'n_{m}'].mean())
        for scen in ('clean', 'outliers'):
            c = f'{scen}_err_{m}'
            if c in table:
                summary[f'{scen}_median_err_1e-4_{m}'] = float(1e4 * table[c].median())
                summary[f'{scen}_rms_err_1e-4_{m}'] = float(1e4 * np.sqrt(np.mean(table[c] ** 2)))
    for m in ('loo', 'lmeds', 'vote'):
        for q in ('recall', 'precision'):
            c = f'outliers_{q}_{m}'
            if c in table:
                summary[f'{q}_{m}'] = float(table[c].mean())
    for m in ('lmeds', 'vote'):
        summary[f'jaccard_loo_{m}'] = float(table[f'overlap_loo_{m}'].mean())
    summary['kappa_1e-4_per_px'] = {'min_median': float(1e4 * table['kappa_min'].median()),
                                    'all_median': float(1e4 * table['kappa_med'].median())}
    if len(quads):
        ratio = quads['err'] / (sigma_px * quads['kappa'])
        summary['quad_err_over_sigma_kappa_median'] = float(ratio.median())
        summary['quad_omega_median_sr'] = float(quads['omega'].median())
    (out / f'summary_quadruplets_{material}.json').write_text(json.dumps(summary, indent=1))
    plot_quadruplets(table, quads, summary, out, material)
    return summary


def plot_quadruplets(table, quads, summary, out: Path, material: str):
    """figures comparing the strain estimators (least squares on all spots, leave-one-out, quadruplets, LMedS,
    votes) of the study, saved in folder out"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = {'all': 'LSQ all spots', 'loo': 'LSQ leave-one-out', 'quad_best': 'best quadruplet',
              'quad_median': 'median of quadruplets', 'quad_wmean': 'weighted mean of quadruplets',
              'lmeds': 'LMedS quadruplet + LSQ', 'vote': 'quadruplet votes + LSQ'}
    sig = summary['sigma_px']
    # 6. quadruplets: error amplification
    if len(quads):
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
        axs[0].hist(np.log10(1e4 * quads['kappa']), 80, color='#4C72B0')
        axs[0].set_xlabel('log10 kappa (strain 1e-4 per pixel)')
        axs[0].set_ylabel('quadruplets')
        axs[0].set_title('error amplification of the quadruplets')
        axs[1].loglog(1e4 * sig * quads['kappa'], 1e4 * quads['err'], '.', ms=2, alpha=.3, color='#4C72B0')
        lim = [1e4 * sig * quads['kappa'].quantile(.005), 1e4 * sig * quads['kappa'].quantile(.995)]
        axs[1].plot(lim, lim, 'k--', lw=1, label='y = x')
        axs[1].set_xlabel(f'predicted error kappa x {sig} px (1e-4)')
        axs[1].set_ylabel('actual error of the quadruplet (1e-4, synthetic)')
        axs[1].legend()
        axs[2].loglog(quads['omega'], 1e4 * quads['kappa'], '.', ms=2, alpha=.3, color='#55A868')
        axs[2].set_xlabel('solid angle of the 4 spots (sr)')
        axs[2].set_ylabel('kappa (1e-4 per pixel)')
        axs[2].set_title('spread 4 spots -> smaller amplification')
        for ax in axs:
            ax.grid(alpha=.3)
        fig.suptitle(f'{material}: analytic strain from 4 Laue spots ({len(quads)} quadruplets, synthetic clean '
                     f'positions, sigma {sig} px)')
        fig.tight_layout()
        fig.savefig(out / f'06_quadruplets_kappa_{material}.png', dpi=110)
        plt.close(fig)
    # 7. synthetic: errors and detection
    if summary.get('synthetic_images'):
        fig, axs = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={'width_ratios': [2.2, 1]})
        x = np.arange(len(QUAD_METHODS))
        for k, (scen, col) in enumerate((('clean', '#4C72B0'), ('outliers', '#C44E52'))):
            v = [summary.get(f'{scen}_median_err_1e-4_{m}', np.nan) for m in QUAD_METHODS]
            axs[0].bar(x + (k - .5) * 0.38, v, 0.36, color=col, label=f'{scen}')
        axs[0].set_xticks(x)
        axs[0].set_xticklabels([labels[m] for m in QUAD_METHODS], rotation=20, ha='right')
        axs[0].set_yscale('log')
        axs[0].set_ylabel('median strain error vs truth (1e-4)')
        axs[0].legend(title=f"synthetic, {100 * summary['outlier_fraction']:.0f} % outliers "
                            f"{summary['outlier_px'][0]}-{summary['outlier_px'][1]} px")
        axs[0].grid(alpha=.3, axis='y')
        ms = ('loo', 'lmeds', 'vote')
        axs[1].bar(np.arange(3) - .2, [summary.get(f'recall_{m}', np.nan) for m in ms], .38, color='#55A868',
                   label='recall')
        axs[1].bar(np.arange(3) + .2, [summary.get(f'precision_{m}', np.nan) for m in ms], .38, color='#8172B2',
                   label='precision')
        axs[1].set_xticks(np.arange(3))
        axs[1].set_xticklabels([labels[m] for m in ms], rotation=20, ha='right')
        axs[1].set_ylim(0, 1.25)
        axs[1].set_title('detection of the outliers')
        axs[1].legend(loc='upper center', ncol=2)
        fig.suptitle(f"{material}: {summary['synthetic_images']} synthetic grain-images (true strain known)")
        fig.tight_layout()
        fig.savefig(out / f'07_quadruplets_synthetic_{material}.png', dpi=110)
        plt.close(fig)
    # 8. measured: strain noise between neighbours
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(QUAD_METHODS))
    axs[0].bar(x, [summary['noise_1e-4'][m]['mean'] for m in QUAD_METHODS], color='#4C72B0')
    axs[0].set_yscale('log')
    axs[0].set_ylabel('strain noise between neighbouring points (1e-4)')
    axs[1].bar(x, [summary[f'median_pixdev_{m}'] for m in QUAD_METHODS], color='#55A868')
    axs[1].set_ylabel('median pixdev (px, after the LSQ refit)')
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels([labels[m] for m in QUAD_METHODS], rotation=20, ha='right')
        ax.grid(alpha=.3, axis='y')
    fig.suptitle(f"{material}: measured Laue patterns ({summary['grain_images']} grain-images)")
    fig.tight_layout()
    fig.savefig(out / f'08_quadruplets_measured_{material}.png', dpi=110)
    plt.close(fig)


def lmeds_rejection(grain: dict, k: float = 3.0, min_spots: int = 15, max_removed: float = 0.5,
                    nb_quads: int = 4000, nb_lmeds: int = 400, min_threshold_px: float = 0.3, seed: int = 0,
                    sel=None) -> dict:
    """outliers by least median of squares on the analytic quadruplets (quad_strains()): among the nb_lmeds
    best-conditioned quadruplets of nb_quads random ones, the matrix giving the smallest median distance between
    predicted and measured positions of all the spots; spots farther than max(k x robust scale, min_threshold_px)
    are rejected (at most max_removed, >= min_spots kept), refine() on the others. High breakdown point: several
    outliers do not mask each other (a quadruplet free of outliers is found). Same output as loo_rejection():
    {'initial', 'final', 'removed', 'lmeds_px'}"""
    rng = np.random.default_rng(seed)
    allsel = np.arange(len(grain['hkl'])) if sel is None else np.asarray(sel)
    first = refine(grain, allsel)
    n = len(allsel)
    if first is None:
        return {'initial': None, 'final': None, 'removed': [], 'lmeds_px': np.nan}
    g = {**grain, 'hkl': grain['hkl'][allsel], 'X': grain['X'][allsel], 'Y': grain['Y'][allsel]}
    quads = random_quadruplets(n, nb_quads, rng)
    qs = quad_strains(g, quads)
    ok = np.nonzero(qs['ok'])[0]
    if len(ok) < 10:
        return {'initial': first, 'final': first, 'removed': [], 'lmeds_px': np.nan}
    cand = ok[np.argsort(qs['kappa'][ok])[:nb_lmeds]]
    Xp, Yp = quad_predicted_xy(g, qs['UBB0'][cand])
    d = np.hypot(Xp - g['X'][None], Yp - g['Y'][None])
    meds = np.median(d, axis=1)
    j = int(np.argmin(meds))
    scale = 1.4826 * (1 + 5. / max(n - 4, 1)) * meds[j]
    n_keep = max(min_spots, int(np.ceil(n * (1 - max_removed))))
    out = np.nonzero(d[j] > max(k * scale, min_threshold_px))[0]
    out = out[np.argsort(-d[j][out])][:max(0, n - n_keep)]
    keep = np.setdiff1d(np.arange(n), out)
    final = refine(grain, allsel[keep], p0=first['p']) if len(out) else first
    if final is None:
        final, out = first, np.array([], int)
    return {'initial': first, 'final': final, 'removed': sorted(int(allsel[i]) for i in out),
            'lmeds_px': float(meds[j])}


def reclassify_rejection(grain: dict, start: dict, k: float = 3.0, min_spots: int = 15, max_removed: float = 0.5,
                         min_threshold_px: float = 0.3, iters: int = 6, **_) -> dict:
    """reclassification of the spots from the least-squares fit, starting from a rejection result start ({'initial',
    'final', 'removed'}, e.g. lmeds_rejection()): distances of ALL the spots to the positions predicted by the fit
    on the kept spots, robust scale 1.4826 (1 + 5 / (n - 8)) median of the distances, spots farther than
    max(k scale, min_threshold_px) rejected (the farthest first, at most max_removed, >= min_spots kept), refit,
    until the kept set does not change (at most iters refits).
    Why: the inliers of LMedS alone are judged from ONE exact 4-spot solution, so a spot near the threshold is kept
    or not depending on the random draw of the quadruplets (study of 2026-11-27 on a Cr/Zr map: 30 % of the Zr
    grain-images, 8.6 % of the Cr ones, changed between two draws). Judged from the fit on all the good spots, the
    choice is reproducible (3.0 % / 0.9 % changed) and the strain noise between neighbouring points is lower
    (Zr 2.33 -> 2.23e-4, Cr 2.60 -> 2.48e-4). Same output as lmeds_rejection()"""
    if start.get('final') is None:
        return start
    n = len(grain['hkl'])
    allidx = np.arange(n)
    sel, fit = np.sort(np.asarray(start['final']['sel'])), start['final']
    n_keep = max(min_spots, int(np.ceil(n * (1 - max_removed))))
    for _ in range(iters):
        x, y = _model_xy(fit['p'], grain, allidx)
        d = np.hypot(x - grain['X'], y - grain['Y'])
        scale = 1.4826 * (1 + 5. / max(n - 8, 1)) * np.median(d)
        out = np.nonzero(d > max(k * scale, min_threshold_px))[0]
        out = out[np.argsort(-d[out])][:max(0, n - n_keep)]
        new = np.setdiff1d(allidx, out)
        if len(new) == len(sel) and np.all(new == sel):
            break
        f2 = refine(grain, new, p0=fit['p'])
        if f2 is None:
            break
        sel, fit = new, f2
    return {'initial': start.get('initial'), 'final': fit,
            'removed': sorted(int(i) for i in np.setdiff1d(allidx, sel)), 'lmeds_px': start.get('lmeds_px', np.nan)}


DEFAULT_SPOT_REJECTION = 'lmeds+rls'
SPOT_REJECTION_METHODS = ('lmeds+rls', 'lmeds', 'loo', 'lmeds+loo')


def reject_spots(grain: dict, method: str = DEFAULT_SPOT_REJECTION, lmeds_result: Optional[dict] = None,
                 **kw) -> dict:
    """suspicious spots rejection of one grain: 'lmeds+rls' (DEFAULT: lmeds_rejection() then
    reclassify_rejection(), reproducible), 'lmeds' (lmeds_rejection()), 'loo' (loo_rejection()), 'lmeds+loo'
    (lmeds_rejection() then loo_rejection() on the kept spots). kw: k, min_spots, max_removed (both),
    max_solid_angle_loss (loo), nb_quads, nb_lmeds, min_threshold_px, seed (lmeds). lmeds_result: result of the LMedS
    step already computed (lmeds_gpu.lmeds_finish(), GPU ranking of the quadruplets), used instead of
    lmeds_rejection(). Returns {'initial', 'final', 'removed'} (removed: spot indices of the grain)"""
    lkw = {a: kw[a] for a in ('k', 'min_spots', 'max_removed', 'max_solid_angle_loss') if a in kw}
    mkw = {a: kw[a] for a in ('k', 'min_spots', 'max_removed', 'nb_quads', 'nb_lmeds', 'min_threshold_px', 'seed')
           if a in kw}
    if method == 'loo':
        return loo_rejection(grain, **lkw)
    if method == 'lmeds':
        return lmeds_result if lmeds_result is not None else lmeds_rejection(grain, **mkw)
    if method == 'lmeds+rls':
        a = lmeds_result if lmeds_result is not None else lmeds_rejection(grain, **mkw)
        return reclassify_rejection(grain, a, **{x: mkw[x] for x in ('k', 'min_spots', 'max_removed',
                                                                      'min_threshold_px') if x in mkw})
    if method == 'lmeds+loo':
        a = lmeds_result if lmeds_result is not None else lmeds_rejection(grain, **mkw)
        if a['final'] is None:
            return a
        n = len(grain['hkl'])
        # the max_removed limit applies to the whole: loo may remove the remainder of it
        rest = max(0., 1 - (1 - lkw.get('max_removed', 0.5)) * n / max(1, len(a['final']['sel'])))
        b = loo_rejection(grain, sel=list(a['final']['sel']), **{**lkw, 'max_removed': rest})
        if b['final'] is None:
            return a
        return {'initial': a['initial'], 'final': b['final'], 'removed': sorted(a['removed'] + b['removed'])}
    raise ValueError(f'method: one of {SPOT_REJECTION_METHODS}, not {method!r}')


def _compare_task(args):
    f, cid, image, methods, kw = args
    try:
        g = read_grain(f)
    except Exception:   # noqa: BLE001
        return None
    if len(g['hkl']) < kw.get('min_spots', 15) + 2:
        return None
    a = refine(g)
    if a is None:
        return None
    row = {'cluster': cid, 'image': image, 'n_all': a['n'], 'pixdev_all': a['pixdev']}
    row.update({f'e{k}_all': a['strain'][i] for i, k in enumerate(STRAIN_KEYS)})
    row.update({f'omega_all': coverage(g, a['sel'], a['p'])['solid_angle_sr']})
    for m in methods:
        t = __import__('time').time()
        r = reject_spots(g, m, **kw)
        tag = m.replace('+', '_')
        fin = r['final'] or a
        row.update({f'n_{tag}': fin['n'], f'pixdev_{tag}': fin['pixdev'], f'time_{tag}': __import__('time').time() - t,
                    f'omega_{tag}': coverage(g, fin['sel'], fin['p'])['solid_angle_sr']})
        row.update({f'e{k}_{tag}': fin['strain'][i] for i, k in enumerate(STRAIN_KEYS)})
    return row


def compare_rejections(results: Union[str, Path], material: str, mapdims: Sequence[int], out: Union[str, Path],
                       cluster_ids: Sequence[int], methods=SPOT_REJECTION_METHODS, nb_cpus: int = 32, **kw) -> dict:
    """reject_spots() methods on all the images of the grains cluster_ids of <results>/<material>/grain_###:
    strain noise between neighbouring points, pixdev, nb of spots, solid angle, cpu time per grain-image.
    rejection_comparison_<material>.csv / .json in out"""
    import json
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    out = Path(out)
    if 'RAW_DATA' in out.parts:
        raise PermissionError('RAW_DATA is read only')
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(str(f), cid, int(f.name.split('_')[-2]), tuple(methods), kw) for cid in cluster_ids
             for f in sorted((Path(results) / material / f'grain_{cid:03d}').glob('*_g0.fit'))]
    with ProcessPoolExecutor(nb_cpus) as ex:
        t = pd.DataFrame([r for r in ex.map(_compare_task, tasks, chunksize=2) if r is not None])
    t.to_csv(out / f'rejection_comparison_{material}.csv', index=False)
    tags = ['all'] + [m.replace('+', '_') for m in methods]
    noise = neighbour_noise(t, mapdims, tags)
    s = {'material': material, 'clusters': [int(c) for c in cluster_ids], 'grain_images': len(t), 'parameters': kw,
         'noise_1e-4': {k: v['mean'] for k, v in noise.items()},
         'noise_per_cluster_1e-4': {int(c): {k: v['mean'] for k, v in neighbour_noise(g, mapdims, tags).items()}
                                    for c, g in t.groupby('cluster')},
         **{f'median_pixdev_{k}': float(t[f'pixdev_{k}'].median()) for k in tags},
         **{f'mean_n_{k}': float(t[f'n_{k}'].mean()) for k in tags},
         **{f'valid_pixdev_le1_{k}': float((t[f'pixdev_{k}'] <= 1).mean()) for k in tags},
         **{f'median_omega_{k}': float(t[f'omega_{k}'].median()) for k in tags},
         **{f'mean_time_s_{k}': float(t[f'time_{k}'].mean()) for k in tags[1:]}}
    (out / f'rejection_comparison_{material}.json').write_text(json.dumps(s, indent=1))
    plot_rejection_comparison(s, out, material)
    return s


def plot_rejection_comparison(s: dict, out: Union[str, Path], material: str):
    """09_rejection_comparison_<material>.png: strain noise between neighbouring points per grain and method, median
    pixdev and nb of spots (summary of compare_rejections())"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tags = list(s['noise_1e-4'])
    names = {'all': 'all spots', 'loo': 'leave-one-out', 'lmeds': 'LMedS (quadruplets)', 'lmeds_loo': 'LMedS + LOO',
             'lmeds_rls': 'LMedS + reclassification'}
    cols = {'all': '#8C8C8C', 'loo': '#4C72B0', 'lmeds': '#55A868', 'lmeds_loo': '#C44E52', 'lmeds_rls': '#8172B2'}
    per = s['noise_per_cluster_1e-4']
    clusters = list(per)[:12]   # the 12 first (largest) grains
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={'width_ratios': [2.2, 1, 1]})
    w = 0.8 / len(tags)
    x = np.arange(len(clusters) + 1)
    for k, t in enumerate(tags):
        v = [per[c][t] for c in clusters] + [s['noise_1e-4'][t]]
        axs[0].bar(x + (k - (len(tags) - 1) / 2) * w, v, w * 0.92, color=cols.get(t), label=names.get(t, t))
    axs[0].set_xticks(x)
    axs[0].set_xticklabels([f'grain {c}' for c in clusters] + [f"all {len(per)} grains"], rotation=30 if len(clusters) > 8 else 0)
    axs[0].set_ylabel('strain noise between neighbouring points (1e-4)')
    axs[0].legend(ncol=2, fontsize=9)
    axs[1].bar(range(len(tags)), [s[f'median_pixdev_{t}'] for t in tags], color=[cols.get(t) for t in tags])
    axs[1].set_ylabel('median pixdev (px)')
    axs[2].bar(range(len(tags)), [s[f'mean_n_{t}'] for t in tags], color=[cols.get(t) for t in tags])
    axs[2].set_ylabel('mean nb of spots')
    axs[2].set_ylim(min(s[f'mean_n_{t}'] for t in tags) * 0.9, max(s[f'mean_n_{t}'] for t in tags) * 1.02)
    for ax in axs[1:]:
        ax.set_xticks(range(len(tags)))
        ax.set_xticklabels([names.get(t, t) for t in tags], rotation=20, ha='right')
    for ax in axs:
        ax.grid(alpha=.3, axis='y')
    fig.suptitle(f"{material}: spot rejection methods on {s['grain_images']} measured grain-images (strain noise: "
                 f"rms difference between 4-neighbour points of the same grain)")
    fig.tight_layout()
    fig.savefig(Path(out) / f'09_rejection_comparison_{material}.png', dpi=110)
    plt.close(fig)
