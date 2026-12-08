# -*- coding: utf-8 -*-
r"""
Error bars of the results of a strain refinement (one grain, one Laue pattern) from the jacobian of the least squares
fit, propagated to the strain components and to the other refined quantities.

Refined parameters (FitOrient.fit_on_demand_strain, used by the indexation):
    p = (b/a-like p0, p1, p2, p3, p4: upper triangular distortion V = [[1, p2, p3], [0, p0, p4], [0, 0, p1]],
         p5, p6, p7: small rotations (deg) about y, x, z of the LaueTools frame)
    UB = R3(p7) R2(p6) R1(p5) . UB_start . V,  q = UB B0 G*
These are neither the strain components of the crystal frame nor those of the sample frame. The covariance of p is
propagated by the jacobian G = d f / d p of any derived quantity f (computed by the LaueTools functions themselves, so
that the frames and conventions are those of the .fit files):

    random part (noise of the spot positions):  Cov_p = s^2 (J^T J)^-1,  s^2 = sum(r^2) / (2 N - 8)
    calibration part (systematic, common to all the patterns refined with the same calibration):
        dp = S dc,  S = -(J^T J)^-1 J^T J_c,  Cov_p,cal = S Cov_c S^T
        (c = dd, xcen, ycen, xbet, xgam and optionally the source depth; Cov_c from calibration_covariance() or given)
    Cov_f = G Cov_p G^T, error bar = sqrt(diag(Cov_f))

J is the jacobian of the residues (dx, dy) in pixel (weighted as in the refinement), computed by central finite
differences. Linear propagation: valid while the error bars are small compared with the curvature of f (not for the
von Mises equivalent strain near 0, whose error bar is then an upper bound of its random part).

Frames (as in the .fit files):
    crystal frame: direct crystal frame, x // a, z // c* (CrystalParameters.compute_deviatoricstrain)
    sample frame ('sample2'): expressed in the LaueTools frame (x_LT // incoming beam, z_LT vertical up, towards the
        detector in top reflection): X_s = (cos 40, 0, sin 40): in the sample surface, its projection is along the
        incoming beam (y_beam of the BM32 / LT2 frame); Y_s = y_LT, horizontal, perpendicular to the beam;
        Z_s = (-sin 40, 0, cos 40), outward normal of the sample surface. BM32 motors: yech = X_s, xech = -Y_s, zech = Z_s
    orientation: small rotation vector (deg) of the grain about X_s, Y_s, Z_s
    Voigt order of the 6 components: 11, 22, 33, 23, 13, 12 (tensor components, not engineering shears)

    from LaueTools import strain_uncertainty as SU
    res = SU.fitfile_uncertainty('img_0123_g0.fit')            # random part only
    cal = SU.calibration_covariance('calib_Ge.fit')             # calibration covariance from the Ge calibration fit
    res = SU.fitfile_uncertainty('img_0123_g0.fit', calib_cov=cal['cov'], depth_sigma=10.)
    SU.print_uncertainty(res)
    table = SU.fitfolder_uncertainty('fitfiles_Cu', calib_cov=cal['cov'])   # one row per .fit file (pandas)
    SU.misorientation_noise(res['random']['rotation'])         # noise floor of KAM / misorientations (deg)

The grain tables of the grain-cluster refinement (cluster_strain_refinement, grains_<material>.csv) carry the random
error bars as columns <key>_err (cluster_strain_refinement.grain_error_bars()).

Lauetools project
"""
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from LaueTools import CrystalParameters as CP
from LaueTools import FitOrient as FitO
from LaueTools import LaueGeometry as F2TC
from LaueTools import dict_LaueTools as DictLT

DEG = np.pi / 180.
SAMPLE_TILT = 40.
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
VOIGT_NAMES = ('11', '22', '33', '23', '13', '12')
CALIB_NAMES = ('dd', 'xcen', 'ycen', 'xbet', 'xgam')
# finite difference steps of the 8 parameters (distortion: no unit, rotations: deg) and of the calibration
STEP_P = np.array([1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-5, 1e-5, 1e-5])
STEP_CALIB = np.array([1e-3, 1e-2, 1e-2, 1e-3, 1e-3])   # mm, pixel, pixel, deg, deg
STEP_DEPTH = 0.1   # micron


# ----------------------------------------------------------------------------------------------------------------------
#  residues and jacobians
# ----------------------------------------------------------------------------------------------------------------------
def sample_frame_matrix(sampletilt: float = SAMPLE_TILT) -> np.ndarray:
    """columns: X_s, Y_s, Z_s of the sample frame ('sample2') in the LaueTools frame (x_LT // incoming beam)"""
    t = sampletilt * DEG
    return np.array([[np.cos(t), 0., -np.sin(t)], [0., 1., 0.], [np.sin(t), 0., np.cos(t)]])


def _xy(UB, BH, calib, pixelsize, kf_direction):
    q = UB @ BH
    twthe, chi = F2TC.from_qunit_to_twchi(q / np.sqrt(np.sum(q ** 2, axis=0)))
    X, Y = F2TC.calc_xycam_from2thetachi(twthe, chi, list(calib), pixelsize=pixelsize, kf_direction=kf_direction)[:2]
    return np.asarray(X, float), np.asarray(Y, float)


class StrainFit:
    """one grain of one pattern: indexed spots (hkl, X, Y in pixel), starting UB, calibration; residues (dx, dy) of the
    8 parameters of FitOrient.fit_on_demand_strain (around UB_start: p = (1, 1, 0, 0, 0, 0, 0, 0) gives UB_start)"""

    def __init__(self, hkl, X, Y, UB_start, key_material: str, calib: Sequence[float], pixelsize: float,
                 kf_direction: str = 'Z>0', weights=None, depth: float = 0., dictmaterials=None,
                 sampletilt: float = SAMPLE_TILT):
        self.dictmaterials = dictmaterials or DictLT.dict_Materials
        self.key_material = key_material
        self.latticeparams = self.dictmaterials[key_material][1]
        self.B0 = np.asarray(CP.calc_B_RR(self.latticeparams), float)
        self.hkl = np.asarray(hkl, float)
        self.BH = self.B0 @ self.hkl.T
        self.X, self.Y = np.asarray(X, float), np.asarray(Y, float)
        self.UB_start = np.asarray(UB_start, float)
        self.calib = np.asarray(calib, float)
        self.pixelsize = float(pixelsize)
        self.kf_direction = kf_direction
        self.w = None if weights is None else np.asarray(weights, float) / np.sum(weights)
        self.depth = float(depth)
        self.sampletilt = sampletilt
        self.p = np.array([1., 1., 0., 0., 0., 0., 0., 0.])

    @property
    def nspots(self) -> int:
        return len(self.X)

    def UB(self, p=None) -> np.ndarray:
        return FitO._strain_orient_matrix(self.p if p is None else p, self.UB_start)

    def residues(self, p=None, calib=None, depth=None) -> np.ndarray:
        """(dx, dy) in pixel (weighted as in the refinement if weights were given)"""
        calib = self.calib if calib is None else calib
        depth = self.depth if depth is None else depth
        X, Y = _xy(self.UB(p), self.BH, calib, self.pixelsize, self.kf_direction)
        Yexp = self.Y - depth / 1000. / self.pixelsize / np.sin(self.sampletilt * DEG)
        r = np.concatenate((X - self.X, Y - Yexp))
        if self.w is not None:
            r = r * np.concatenate((self.w, self.w))
        return r

    def refine(self) -> np.ndarray:
        """least squares from p = (1, 1, 0, ...), as fit_on_demand_strain (fast residues); sets self.p"""
        from scipy.optimize import leastsq
        sol = leastsq(lambda p: self.residues(p), np.array([1., 1., 0., 0., 0., 0., 0., 0.]), maxfev=5000,
                      full_output=1, xtol=1e-11, epsfcn=0.0)
        self.p = sol[0]
        return self.p

    def jacobian(self, p=None) -> np.ndarray:
        """d residues / d p (2N x 8), central differences"""
        p = self.p if p is None else np.asarray(p, float)
        J = np.empty((2 * self.nspots, 8))
        for k in range(8):
            d = np.zeros(8)
            d[k] = STEP_P[k]
            J[:, k] = (self.residues(p + d) - self.residues(p - d)) / (2 * STEP_P[k])
        return J

    def jacobian_calib(self, with_depth: bool = False) -> np.ndarray:
        """d residues / d (dd, xcen, ycen, xbet, xgam[, depth in micron]) at self.p"""
        cols = []
        for k in range(5):
            d = np.zeros(5)
            d[k] = STEP_CALIB[k]
            cols.append((self.residues(calib=self.calib + d) - self.residues(calib=self.calib - d)) / (2 * STEP_CALIB[k]))
        if with_depth:
            cols.append((self.residues(depth=self.depth + STEP_DEPTH) - self.residues(depth=self.depth - STEP_DEPTH))
                        / (2 * STEP_DEPTH))
        return np.array(cols).T

    # ------------------------------------------------------------------------------------------------ derived values
    def derived(self, p=None) -> Dict[str, np.ndarray]:
        """quantities written in the .fit files, from the parameters p (LaueTools functions, same frames):
        devstrain_crystal, devstrain_sample (Voigt, 10-3), lattice (b/a, c/a, alpha, beta, gamma in deg),
        rotation (deg, about X_s, Y_s, Z_s, relative to the refined orientation), and if the stiffness of the material
        is known: fullstrain_sample (10-3), stress_sample (MPa), hydrostatic (10-3), assuming stress_zz = 0"""
        UB = self.UB(p)
        dev_c, dev_s, latt = CP.evaluate_strain_fromUBmat(UB, self.key_material, dictmaterials=self.dictmaterials)
        out = {'devstrain_crystal': 1e3 * _voigt(dev_c), 'devstrain_sample': 1e3 * _voigt(dev_s),
               'lattice': np.array([latt[1] / latt[0], latt[2] / latt[0], latt[3], latt[4], latt[5]], float)}
        R = CP.pure_rotation_part(UB)
        R0 = CP.pure_rotation_part(self.UB(self.p))
        dR = R @ R0.T
        w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 2.   # small rotation (rad), LT
        out['rotation'] = sample_frame_matrix(self.sampletilt).T @ w / DEG
        try:
            full = CP.fullstrain_from_deviatoricstrain(dev_c, UB, self.key_material, dictmaterials=self.dictmaterials,
                                                       sampletilt=self.sampletilt)
        except Exception:
            full = None
        if full is not None:
            out['fullstrain_sample'] = 1e3 * _voigt(full['fullstrain_sample'])
            out['stress_sample'] = 1e3 * _voigt(full['stress_sample'])   # GPa -> MPa
            out['hydrostatic'] = np.array([1e3 * full['hydrostaticstrain']])
        return out

    def derived_jacobian(self, p=None) -> Dict[str, np.ndarray]:
        """d f / d p for each derived quantity (central differences)"""
        p = self.p if p is None else np.asarray(p, float)
        plus, minus = [], []
        for k in range(8):
            d = np.zeros(8)
            d[k] = STEP_P[k]
            plus.append(self.derived(p + d))
            minus.append(self.derived(p - d))
        return {key: np.array([(plus[k][key] - minus[k][key]) / (2 * STEP_P[k]) for k in range(8)]).T
                for key in plus[0]}


def _voigt(m) -> np.ndarray:
    m = np.asarray(m, float)
    return np.array([m[i, j] for i, j in VOIGT])


def voigt_to_matrix(v) -> np.ndarray:
    m = np.zeros((3, 3))
    for (i, j), x in zip(VOIGT, v):
        m[i, j] = m[j, i] = x
    return m


# ----------------------------------------------------------------------------------------------------------------------
#  covariance and propagation
# ----------------------------------------------------------------------------------------------------------------------
def parameter_covariance(fit: StrainFit, sigma_px: Optional[float] = None, calib_cov=None,
                         depth_sigma: Optional[float] = None) -> dict:
    """covariance of the 8 parameters: random part (sigma_px: position noise in pixel, None: from the residues of the
    fit) and calibration part (calib_cov 5x5, or 6x6 with the depth last; depth_sigma (micron) adds the uncertainty of
    the source depth). Returns dict(cov_random, cov_calib, s_px, dof, J, cond)"""
    J = fit.jacobian()
    r = fit.residues()
    dof = max(2 * fit.nspots - 8, 1)
    JTJ = J.T @ J
    JTJinv = np.linalg.pinv(JTJ)
    if sigma_px is None:
        s2 = float(np.sum(r ** 2) / dof)
    else:
        s2 = float(sigma_px) ** 2 if fit.w is None else float(sigma_px) ** 2 * float(np.mean(fit.w ** 2))
    out = {'cov_random': s2 * JTJinv, 's_px': float(np.sqrt(np.sum(r ** 2) / dof)), 'dof': dof, 'J': J,
           'cond': float(np.linalg.cond(JTJ)), 'cov_calib': None}
    if fit.w is not None and sigma_px is None:   # residues weighted: report the unweighted rms too
        ww = np.concatenate((fit.w, fit.w))
        out['s_px'] = float(np.sqrt(np.sum((r / ww) ** 2) / dof))
    if calib_cov is not None or depth_sigma:
        C = np.zeros((6, 6))
        if calib_cov is not None:
            calib_cov = np.asarray(calib_cov, float)
            n = calib_cov.shape[0]
            C[:n, :n] = calib_cov
        if depth_sigma:
            C[5, 5] += float(depth_sigma) ** 2
        Jc = fit.jacobian_calib(with_depth=True)
        S = -JTJinv @ J.T @ Jc
        out['cov_calib'] = S @ C @ S.T
        out['sensitivity_calib'] = S
    return out


def propagate(fit: StrainFit, cov_p: np.ndarray, G: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    """error bars (1 sigma) of every derived quantity of fit.derived() for the parameter covariance cov_p"""
    G = fit.derived_jacobian() if G is None else G
    return {k: np.sqrt(np.clip(np.diag(g @ cov_p @ g.T), 0, None)) for k, g in G.items()}


def covariance_of(fit: StrainFit, cov_p: np.ndarray, key: str = 'devstrain_sample',
                  G: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
    """full covariance matrix of one derived quantity (e.g. the 6 x 6 of the sample-frame strain)"""
    G = fit.derived_jacobian() if G is None else G
    return G[key] @ cov_p @ G[key].T


def equivalent_strain(dev_voigt) -> float:
    """von Mises equivalent strain sqrt(2/3 dev:dev) (same unit as dev_voigt)"""
    m = voigt_to_matrix(dev_voigt)
    return float(np.sqrt(2. / 3. * np.sum(m * m)))


def uncertainty(fit: StrainFit, refine: bool = True, sigma_px: Optional[float] = None, calib_cov=None,
                depth_sigma: Optional[float] = None) -> dict:
    """values and error bars of all the derived quantities of one grain:
    {'values': {...}, 'random': {...}, 'calib': {...} or None, 'total': {...}, 'cov_strain_sample': 6x6 random,
     's_px', 'nspots', 'dof', 'cond'}; the equivalent strain and its random error bar are added"""
    if refine:
        fit.refine()
    cov = parameter_covariance(fit, sigma_px=sigma_px, calib_cov=calib_cov, depth_sigma=depth_sigma)
    G = fit.derived_jacobian()
    values = fit.derived()
    rnd = propagate(fit, cov['cov_random'], G)
    cal = propagate(fit, cov['cov_calib'], G) if cov['cov_calib'] is not None else None
    tot = propagate(fit, cov['cov_random'] + (cov['cov_calib'] if cov['cov_calib'] is not None else 0.), G)
    eq = equivalent_strain(values['devstrain_sample'])
    values['equivalent'] = np.array([eq])
    m = voigt_to_matrix(values['devstrain_sample'])
    geq = np.array([(2. / 3.) * m[i, j] * (1. if i == j else 2.) / max(eq, 1e-12) for i, j in VOIGT])
    for d, cp in ((rnd, cov['cov_random']), (tot, cov['cov_random'] + (cov['cov_calib'] if cov['cov_calib'] is not None else 0.))):
        Cs = G['devstrain_sample'] @ cp @ G['devstrain_sample'].T
        d['equivalent'] = np.array([float(np.sqrt(max(geq @ Cs @ geq, 0.)))])
    if cal is not None:
        Cs = G['devstrain_sample'] @ cov['cov_calib'] @ G['devstrain_sample'].T
        cal['equivalent'] = np.array([float(np.sqrt(max(geq @ Cs @ geq, 0.)))])
    return {'values': values, 'random': rnd, 'calib': cal, 'total': tot,
            'cov_strain_sample': G['devstrain_sample'] @ cov['cov_random'] @ G['devstrain_sample'].T,
            'cov_strain_crystal': G['devstrain_crystal'] @ cov['cov_random'] @ G['devstrain_crystal'].T,
            's_px': cov['s_px'], 'nspots': fit.nspots, 'dof': cov['dof'], 'cond': cov['cond'], 'p': fit.p.copy()}


def misorientation_noise(rot_err_1, rot_err_2=None, nb_draws: int = 20000, seed: int = 0) -> dict:
    """noise floor of the misorientation between two measurements of the SAME orientation (KAM, GROD, cluster
    threshold): rot_err_i = error bars (deg) of the 3 rotation components (res['random']['rotation']); the second
    point has the same error bars if rot_err_2 is None. Returns mean and 95 % quantile (deg) of the misorientation
    angle |w1 - w2| (independent gaussian components): a KAM below the mean is noise"""
    s1 = np.asarray(rot_err_1, float)
    s2 = s1 if rot_err_2 is None else np.asarray(rot_err_2, float)
    sd = np.sqrt(s1 ** 2 + s2 ** 2)
    a = np.linalg.norm(np.random.default_rng(seed).normal(0., 1., (nb_draws, 3)) * sd, axis=1)
    return {'mean': float(a.mean()), 'q95': float(np.quantile(a, 0.95)), 'rms': float(np.sqrt(np.sum(sd ** 2)))}


# ----------------------------------------------------------------------------------------------------------------------
#  .fit files
# ----------------------------------------------------------------------------------------------------------------------
def read_fit_spots(fitfile: Union[str, Path]) -> dict:
    """indexed spots (h, k, l, Xexp, Yexp, intensity), UB, material, calibration, pixel size of a .fit file of one
    grain (indexing .fit file or calibration .fit file)"""
    from LaueTools import fitfilereader as FF
    fitfile = str(fitfile)
    f = FF.parsed_fitfile(fitfile)
    header = None
    rows = []
    with open(fitfile) as fh:
        for line in fh:
            if line.startswith('#'):
                if line.lstrip('#').strip().startswith('spot_index'):
                    header = line.lstrip('#').split()
                continue
            if header is not None and line.strip():
                vals = line.split()
                if len(vals) >= len(header) - 1:
                    try:
                        rows.append([float(v) for v in vals[:len(header)]])
                    except ValueError:
                        pass
    if header is None or not rows:
        raise ValueError(f'no indexed spots found in {fitfile}')
    data = np.array([r + [np.nan] * (len(header) - len(r)) for r in rows])
    col = {name: i for i, name in enumerate(header)}
    inten = col.get('Intensity', col.get('Itot'))
    return {'hkl': data[:, [col['h'], col['k'], col['l']]], 'X': data[:, col['Xexp']], 'Y': data[:, col['Yexp']],
            'intensity': data[:, inten] if inten is not None else None, 'UB': np.asarray(f.UB, float),
            'material': f.Element, 'calib': list(f.DetectorParameters)[:5], 'pixelsize': float(f.PixelSize),
            'CCDLabel': getattr(f, 'CCDLabel', None), 'pixdev': getattr(f, 'MeanDevPixel', None)}


def fitfile_uncertainty(fitfile: Union[str, Path], calib_cov=None, depth_sigma: Optional[float] = None,
                        sigma_px: Optional[float] = None, use_weights: bool = False, kf_direction: str = 'Z>0',
                        key_material: Optional[str] = None, dictmaterials=None, depth: float = 0.) -> dict:
    """error bars of the results of one .fit file (one grain): the refinement is redone from its UB on its indexed
    spots (same model as the indexation, positions of the file), then the covariance is propagated (see uncertainty()).
    use_weights: intensity weights as 'UseIntensityWeights' of the indexation (default False, as the indexation)"""
    d = read_fit_spots(fitfile)
    fit = StrainFit(d['hkl'], d['X'], d['Y'], d['UB'], key_material or d['material'], d['calib'], d['pixelsize'],
                    kf_direction=kf_direction, weights=d['intensity'] if use_weights else None, depth=depth,
                    dictmaterials=dictmaterials)
    res = uncertainty(fit, refine=True, sigma_px=sigma_px, calib_cov=calib_cov, depth_sigma=depth_sigma)
    res['fitfile'] = str(fitfile)
    res['pixdev_file'] = d['pixdev']
    res['material'] = fit.key_material
    res['latticeparams'] = list(fit.latticeparams)
    return res


def _row(res: dict) -> dict:
    row = {'fitfile': Path(res.get('fitfile', '')).name, 'nspots': res['nspots'], 's_px': res['s_px']}
    for key, names in (('devstrain_sample', VOIGT_NAMES), ('devstrain_crystal', VOIGT_NAMES),
                       ('lattice', ('b/a', 'c/a', 'alpha', 'beta', 'gamma')), ('rotation', ('Xs', 'Ys', 'Zs')),
                       ('stress_sample', VOIGT_NAMES), ('equivalent', ('',))):
        if key not in res['values']:
            continue
        for i, n in enumerate(names):
            tag = f'{key}_{n}' if n else key
            row[tag] = res['values'][key][i]
            row[f'{tag}_err'] = res['random'][key][i]
            if res['calib'] is not None:
                row[f'{tag}_err_calib'] = res['calib'][key][i]
    return row


def _worker(args):
    f, kw = args
    try:
        return _row(fitfile_uncertainty(f, **kw))
    except Exception as exc:   # one bad file must not stop a map
        return {'fitfile': Path(f).name, 'error': str(exc)}


def fitfolder_uncertainty(fit_folder: Union[str, Path], pattern: str = '*_g*.fit', nb_cpus: int = 1, **kwargs):
    """table (pandas DataFrame) of values and error bars of every .fit file of a folder (only read): columns
    <quantity>_<component>, <...>_err (random), <...>_err_calib (calibration and depth, if calib_cov / depth_sigma)"""
    import pandas as pd
    files = sorted(str(f) for f in Path(fit_folder).glob(pattern))
    tasks = [(f, kwargs) for f in files]
    if nb_cpus > 1 and len(files) > 1:
        from LaueTools import generaltools as GT
        with GT.mp_context().Pool(nb_cpus) as pool:
            rows = pool.map(_worker, tasks, chunksize=max(1, len(tasks) // (4 * nb_cpus)))
    else:
        rows = [_worker(t) for t in tasks]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
#  calibration
# ----------------------------------------------------------------------------------------------------------------------
def calibration_covariance(fitfile: Union[str, Path, None] = None, hkl=None, X=None, Y=None, UB=None,
                           key_material: Optional[str] = None, calib=None, pixelsize: Optional[float] = None,
                           kf_direction: str = 'Z>0', refine_strain: bool = False, sigma_px: Optional[float] = None,
                           dictmaterials=None) -> dict:
    """covariance of the 5 calibration parameters (dd mm, xcen px, ycen px, xbet deg, xgam deg) from the spots of a
    reference crystal (e.g. Ge calibration .fit file): refinement of calibration + orientation (+ the 5 distortion
    parameters if refine_strain; usually the reference is taken unstrained), jacobian, s^2 (J^T J)^-1.
    Returns dict(calib, cov (5x5), sigma (5), corr (5x5), s_px, nspots)"""
    from scipy.optimize import leastsq
    if fitfile is not None:
        d = read_fit_spots(fitfile)
        hkl, X, Y, UB = d['hkl'], d['X'], d['Y'], d['UB']
        key_material = key_material or d['material']
        calib = d['calib'] if calib is None else calib
        pixelsize = d['pixelsize'] if pixelsize is None else pixelsize
    fit = StrainFit(hkl, X, Y, CP.pure_rotation_part(np.asarray(UB, float)), key_material, calib, pixelsize,
                    kf_direction=kf_direction, dictmaterials=dictmaterials)
    c0 = np.asarray(calib, float)
    scale = STEP_CALIB * 100.   # scaled variables: same order of magnitude

    def unpack(x):
        c = c0 + x[:5] * scale
        p = np.array([1., 1., 0., 0., 0., x[5], x[6], x[7]])
        if refine_strain:
            p[:5] += x[8:13]
        return c, p

    nx = 13 if refine_strain else 8

    def res(x):
        c, p = unpack(x)
        return fit.residues(p=p, calib=c)

    sol = leastsq(res, np.zeros(nx), maxfev=20000, full_output=1, xtol=1e-12, epsfcn=0.0)
    x = sol[0]
    h = np.full(nx, 1e-5)
    J = np.empty((2 * fit.nspots, nx))
    for k in range(nx):
        d = np.zeros(nx)
        d[k] = h[k]
        J[:, k] = (res(x + d) - res(x - d)) / (2 * h[k])
    r = res(x)
    dof = max(2 * fit.nspots - nx, 1)
    s2 = float(np.sum(r ** 2) / dof) if sigma_px is None else float(sigma_px) ** 2
    cov_x = s2 * np.linalg.pinv(J.T @ J)
    D = np.diag(scale)
    cov = D @ cov_x[:5, :5] @ D
    sig = np.sqrt(np.diag(cov))
    c, _ = unpack(x)
    return {'calib': c, 'cov': cov, 'sigma': sig, 'corr': cov / np.outer(sig, sig), 's_px': float(np.sqrt(s2)),
            'nspots': fit.nspots, 'names': CALIB_NAMES}


# ----------------------------------------------------------------------------------------------------------------------
#  report
# ----------------------------------------------------------------------------------------------------------------------
def format_uncertainty(res: dict) -> str:
    """text table: value, random error bar, calibration error bar (if any)"""
    lines = [f"{res['nspots']} spots, residue rms {res['s_px']:.3f} px, condition number {res['cond']:.2e}"]
    labels = {'devstrain_crystal': ('deviatoric strain, crystal frame (10-3)', VOIGT_NAMES),
              'devstrain_sample': ('deviatoric strain, sample frame X_s Y_s Z_s (10-3)', VOIGT_NAMES),
              'equivalent': ('equivalent (von Mises) strain (10-3)', ('',)),
              'lattice': ('lattice parameters', ('b/a', 'c/a', 'alpha', 'beta', 'gamma')),
              'rotation': ('orientation, rotation about X_s Y_s Z_s (deg)', ('Xs', 'Ys', 'Zs')),
              'fullstrain_sample': ('full strain, sample frame, stress_zz = 0 (10-3)', VOIGT_NAMES),
              'stress_sample': ('stress, sample frame, stress_zz = 0 (MPa)', VOIGT_NAMES),
              'hydrostatic': ('hydrostatic strain, stress_zz = 0 (10-3)', ('',))}
    for key, (title, names) in labels.items():
        if key not in res['values']:
            continue
        lines.append(title)
        for i, n in enumerate(names):
            v, e = res['values'][key][i], res['random'][key][i]
            s = f"  {n:6s} {v:12.5f} +- {e:.5f}"
            if res['calib'] is not None:
                s += f"  (calibration +- {res['calib'][key][i]:.5f})"
            lines.append(s)
    return '\n'.join(lines)


def print_uncertainty(res: dict):
    print(format_uncertainty(res))
