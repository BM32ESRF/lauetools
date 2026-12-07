r"""intensity_depth: depth and thickness along the beam of a grain from the intensities of the spots of ONE Laue
pattern (no wire scan), validated with the DAXM 3D microstructure (grains3d)

Model of the intensity of spot k (indexed: hkl, energy E, 2theta, chi) of a grain occupying the depths [z1, z2]
below the surface (sample surface inclined by tilt = 40 deg on the incident beam):

    I_k = sum over the harmonics n (n x the prime hkl, energy n E1 in [emin, emax], structure factor not 0)
          S(E_n) Q_n T_n A_n(z1, z2)

    Q_n = |F(n hkl)|^2 lambda_n^4 / sin^2(theta) x P             kinematic Laue factor (P: horizontal polarisation,
                                                                  F: structure factor, Debye-Waller included)
    T_n = exp(-G_k mu_coat(E_n) t_coat)                           coating (Cr on Zr) crossed in and out
    A_n = int_{z1}^{z2} exp(-G_k mu(E_n) (z - z_interface)) dz / sin(tilt)
        = exp(-a (z1 - zi)) (1 - exp(-a (z2 - z1))) / (a sin(tilt)),  a = G_k mu(E_n)
    G_k = 1 / sin(tilt) + 1 / cos(exit_k)                         path in (along the beam) + path out (to the surface)
          per unit depth; dz / sin(tilt): length of the beam inside the grain

S(E): spectrum x detector efficiency x air x anomalous scattering, common to all the grains (log S piecewise linear
on knots, dense around the Zr K edge), t_coat: thickness of the coating; both are calibrated once (calibrate()) on
patterns whose depths are known (DAXM). Then each pattern alone gives (infer()):
- 'absolute': z1 and the thickness z2 - z1 (the absolute intensity fixes the length of beam in the grain)
- 'relative': free scale of the pattern (unknown flux, partial illumination): z1 and thickness from the shape only

The depth information is in the spectral contrast: mu(E) jumps x 6.6 at the Zr K edge (18.0 keV), so the spots
above the edge fade quickly with depth, and in the exit paths (cos(exit) differs from spot to spot). The harmonics
matter: a spot of prime hkl at E1 < 18 keV can be dominated by its 2nd harmonic above the edge.

Ground truth (ground_truth()): along the beam line of each scan, the voxels of the grain in the DAXM voxel map
(grains3d.voxelize()), and the depth segments of the spots of the grain in the scan (spotclusters.grid_segments()).

Author: J.-S. Micha (LaueTools, BM32 ESRF), Nov 2026
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

from LaueTools import grain_stacking as GS

DEG = np.pi / 180.
CST_ENERGYKEV = 12.398419843320026   # keV.Angstrom
TILT = 40.
# knots of log S(E) (keV): every keV, denser around the Zr K edge (18.0 keV: anomalous scattering f')
KNOTS = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 17.6, 17.95, 18.05, 18.4, 19, 20, 21, 22, 23, 24, 25, 27)

# Cromer-Mann coefficients (International Tables C) added to those of grain_stacking
CROMER_MANN = dict(GS._CROMER_MANN,
                   Zr=(17.8765, 1.27618, 10.948, 11.916, 5.41732, 0.117622, 3.65721, 87.6627, 2.06929),
                   Cr=(10.6406, 6.1038, 7.3537, 0.392, 3.324, 20.2626, 1.4922, 98.7399, 1.1832))
# crystal structures: element, fractional positions of the atoms (cell of LaueTools dict_Materials), Debye-Waller B
CRYSTALS = {'Zr': ('Zr', [(1 / 3, 2 / 3, 1 / 4), (2 / 3, 1 / 3, 3 / 4)], 0.55),    # hcp, a = b, gamma = 120
            'Ti': ('Ti', [(1 / 3, 2 / 3, 1 / 4), (2 / 3, 1 / 3, 3 / 4)], 0.50),
            'Cr': ('Cr', [(0, 0, 0), (.5, .5, .5)], 0.25),                          # bcc
            'Fe': ('Fe', [(0, 0, 0), (.5, .5, .5)], 0.35),
            'Ni': ('Ni', [(0, 0, 0), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)], 0.37),   # fcc
            'Cu': ('Cu', [(0, 0, 0), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)], 0.55)}

FIT_COLUMNS = ('spot_index Intensity h k l pixDev E Xexp Yexp tth chi Xtheo Ytheo tth_theo chi_theo Qx Qy Qz ybeam '
               'depth extent wire nb_dips grainindex').split()


def form_factor(element: str, s) -> np.ndarray:
    """atomic form factor at s = sin(theta)/lambda (1/Angstrom)"""
    p = CROMER_MANN[element]
    s = np.asarray(s, float)
    return sum(p[2 * k] * np.exp(-p[2 * k + 1] * s ** 2) for k in range(4)) + p[8]


def structure_factor2(material: str, h, k, l, s, energy=None, anomalous: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """|F_hkl|^2 (electrons^2, Debye-Waller exp(-2 B s^2) included) of a material of CRYSTALS at s = sin(theta)/lambda;
    with energy (keV) and anomalous (anomalous_table()): f = f0(s) + f'(E) + i f''(E)"""
    element, sites, b = CRYSTALS[material]
    h, k, l = (np.asarray(v, float) for v in (h, k, l))
    phase = sum(np.exp(2j * np.pi * (h * x + k * y + l * z)) for x, y, z in sites)
    f = form_factor(element, s).astype(complex)
    if anomalous is not None and element in anomalous and energy is not None:
        e, f1, f2 = anomalous[element]
        f = f + np.interp(energy, e, f1) + 1j * np.interp(energy, e, f2)
    return np.abs(phase) ** 2 * np.abs(f * np.exp(-b * np.asarray(s, float) ** 2)) ** 2


def anomalous_table(path: Union[str, Path, None] = None) -> Dict[str, Any]:
    """anomalous scattering factors f'(E), f''(E) per element: from a csv (columns element, E_keV, f1, f2, e.g.
    written with xraylib Fi, -Fii), or from xraylib if path is None"""
    if path is not None:
        import pandas as pd
        table = pd.read_csv(path)
        return {el: (g['E_keV'].to_numpy(float), g['f1'].to_numpy(float), g['f2'].to_numpy(float))
                for el, g in table.groupby('element')}
    import xraylib
    energy = np.arange(4., 30.001, 0.02)
    out = {}
    for element in {c[0] for c in CRYSTALS.values()}:
        z = xraylib.SymbolToAtomicNumber(element)
        out[element] = (energy, np.array([xraylib.Fi(z, e) for e in energy]),
                        np.array([-xraylib.Fii(z, e) for e in energy]))
    return out


def spectrum_prior(path: Union[str, Path], column: str = 'flux_per_0.1pcBW'):
    """(E, ln S) of an incident spectrum (csv: E_keV and flux per 0.1 % bandwidth, e.g. pyXRT BM32_WHITE_BEAM):
    S per unit wavelength (the Laue integrated intensity is i(lambda) lambda^4 ...) = flux per 0.1 % BW x E"""
    import pandas as pd
    table = pd.read_csv(path)
    e = table['E_keV'].to_numpy(float)
    flux = np.clip(table[column].to_numpy(float), 1e-300, None)
    return e, np.log(flux * e)


# --------------------------------------------------------------------------------------
#  1. DATA: spots of the indexed patterns, ground truth along the beam
# --------------------------------------------------------------------------------------
_FIT_NAMES = {'energy(keV)': 'E', '2theta_exp': 'tth', 'chi_exp': 'chi', '2theta_theo': 'tth_theo',
              'chi_theo': 'chi_theo'}


def read_fit_spots(path: Union[str, Path]):
    """spots of a .fit file: columns of its header line '#spot_index Intensity h k l pixDev energy(keV) Xexp Yexp
    2theta_exp chi_exp ...' renamed E, tth, chi (FIT_COLUMNS for the .fit files of the quick daxm grid, with the DAXM
    depth of each spot, not used by the model)"""
    import pandas as pd
    rows, names = [], None
    with open(path) as f:
        for line in f:
            if line.startswith('#'):
                if names is None and 'spot_index' in line and 'Intensity' in line:
                    names = [_FIT_NAMES.get(n, n) for n in line.lstrip('#').split()]
                continue
            if not line.strip():
                continue
            values = line.split()
            if names is None and len(values) == len(FIT_COLUMNS):
                names = list(FIT_COLUMNS)
            if names is not None and len(values) == len(names):
                try:
                    rows.append([float(v) for v in values])
                except ValueError:
                    continue
    return pd.DataFrame(rows, columns=names or list(FIT_COLUMNS))


def grid_patterns(obs, material: Optional[str] = 'Zr'):
    """spots of each pattern = (scan position, 3D grain) of the observations of grains3d (obs, column 'file': the .fit
    files), the spots of the layers of the same grain in the same scan merged (same Xexp, Yexp once). Columns of
    the .fit files + position, grain3d, material, pattern (number)"""
    import pandas as pd
    sel = obs if material is None else obs[obs['material'] == material]
    parts = []
    for (position, grain), group in sel.groupby(['position', 'grain3d']):
        spots = pd.concat([read_fit_spots(f) for f in group['file']]).drop_duplicates(subset=['Xexp', 'Yexp'])
        spots = spots.assign(position=position, grain3d=grain, material=group['material'].iloc[0])
        parts.append(spots)
    spots = pd.concat(parts, ignore_index=True)
    spots = spots[spots['Intensity'] > 0].reset_index(drop=True)
    spots['pattern'] = spots.groupby(['position', 'grain3d']).ngroup()
    return spots


def ground_truth(spots, volume: Dict[str, Any], obs, segments=None, step: float = 0.25, max_distance: float = 1.5):
    """depth range of the grain of each pattern along the beam line of its scan (DAXM):
    - from the voxel map (grains3d.voxelize()): z1, z2 (shallowest and deepest voxel of the grain on the line),
      thickness_voxels (depth extent of its voxels on the line: gaps not counted)
    - from the depth segments of its spots in the scan (spotclusters.grid_segments(), optional): seg_z1, seg_z2
      (medians over the spots of the depth_min and depth_max of their main segment), seg_depth, nb_segments
    One line per pattern, indexed by pattern, with position, grain3d"""
    import pandas as pd
    from scipy.spatial import cKDTree
    from LaueTools.Daxm import grains3d as G3
    x, y, z = G3.volume_axes(volume)
    v = volume['voxel']
    labels = volume['labels']
    u = G3.beam_direction(volume['tilt'], volume['beam_sign'])
    t = np.arange((z[0] - 2 * v) / u[2], (z[-1] + 2 * v) / u[2], step)
    line = t[:, None] * u[None]
    depth = line[:, 2]
    cores = obs.groupby('position')[['x_um', 'y_um']].first()
    patterns = spots.groupby('pattern')[['position', 'grain3d']].first()
    on_line = {}
    for position, (xu, yu) in cores.iterrows():
        p = line + np.array([xu, yu, 0.])
        index = [np.rint((p[:, a] - c[0]) / v).astype(int) for a, c in enumerate((x, y, z))]
        inside = np.all([(i >= 0) & (i < len(c)) for i, c in zip(index, (x, y, z))], axis=0)
        lab = np.zeros(len(t), np.int32)
        lab[inside] = labels[index[2][inside], index[1][inside], index[0][inside]]
        on_line[position] = lab
    rows = []
    for pattern, (position, grain) in patterns.iterrows():
        mine = on_line[position] == grain
        rows.append({'pattern': pattern, 'position': position, 'grain3d': grain,
                     'z1': depth[mine].min() if mine.any() else np.nan,
                     'z2': depth[mine].max() if mine.any() else np.nan,
                     'thickness_voxels': mine.sum() * step * u[2]})
    gt = pd.DataFrame(rows).set_index('pattern')
    if segments is not None:
        seg = segments.sort_values('weight', ascending=False).drop_duplicates(subset=['position', 'X', 'Y'])
        trees = {p: (cKDTree(s[['X', 'Y']].to_numpy()), s) for p, s in seg.groupby('position')}
        extra = []
        for pattern, group in spots.groupby('pattern'):
            position = group['position'].iloc[0]
            if position not in trees:
                continue
            tree, s = trees[position]
            dist, i = tree.query(group[['Xexp', 'Yexp']].to_numpy(), distance_upper_bound=max_distance)
            matched = s.iloc[i[np.isfinite(dist)]]
            if len(matched):
                extra.append({'pattern': pattern, 'seg_z1': matched['depth_min'].median(),
                              'seg_z2': matched['depth_max'].median(), 'seg_depth': matched['depth'].median(),
                              'nb_segments': len(matched)})
        if extra:
            gt = gt.join(pd.DataFrame(extra).set_index('pattern'))
    return gt


def read_fit_header(path: Union[str, Path]) -> Dict[str, Any]:
    """UB matrix (q = UB B0 G*), detector parameters, pixel size, frame dimensions and peak list (.cor) of a .fit file"""
    import re
    text = open(path).read()

    def numbers(pattern):
        found = re.search(pattern, text, re.S)
        return np.array(found.group(1).replace('#', '').replace('[', ' ').replace(']', ' ').replace(',', ' ').split(),
                        float) if found else None
    ub = numbers(r'#UB matrix in q= \(UB\) B0 G\* *\n(#\[\[.*?\]\])')
    cor = re.search(r'experimental file: (\S+)', text)
    framedim = numbers(r'#Frame dimensions\n(#\[.*?\])')
    pixelsize = numbers(r'#pixelsize\n(#[0-9.eE+-]+)')
    return {'UB': ub.reshape(3, 3) if ub is not None else None,
            'detparams': list(numbers(r'#DetectorParameters\n(#\[.*?\])')),
            'pixelsize': float(pixelsize[0]) if pixelsize is not None else 0.075,
            'framedim': tuple(int(v) for v in framedim) if framedim is not None else (2162, 2068),
            'cor': cor.group(1) if cor else None}


def detector_dead_mask(obs) -> Optional[np.ndarray]:
    """dead pixels and gaps of the detector (quickdaxm.dead_pixels() of the max projection of the first scan)"""
    import h5py
    from LaueTools.Daxm import quickdaxm as QD
    for workdir in obs['workdir'].unique():
        path = Path(workdir) / 'quickdaxm.h5'
        if path.exists():
            with h5py.File(path, 'r') as f:
                if 'max_projection' in f:
                    return QD.dead_pixels(f['max_projection'][()])
    return None


def missing_spots(spots, obs, material_key: str = 'Zr', emin: float = 5., emax: float = 22.,
                  tolerance: float = 2.5, gap_margin: float = 4., border: int = 8,
                  dead: Optional[np.ndarray] = None):
    """spots EXPECTED for the orientation of the grain of each pattern (simulation with the UB and the detector of its
    .fit file, energies [emin, emax] = those of the indexation, one spot per reflection direction) and NOT DETECTED
    in the scan (no spot of the peak list of the scan closer than tolerance pixels): censored spots, fainter than
    the detection limit. Spots near the gaps of the detector (dead: dead_pixels mask; gap_margin) or its borders
    are not counted. One line per missing spot: pattern, h, k, l, E, tth, chi, X, Y"""
    import pandas as pd
    from scipy.spatial import cKDTree
    from LaueTools.Daxm import quickdaxm as QD
    patterns = spots.groupby('pattern')[['position', 'grain3d']].first()
    by_core = obs.groupby(['position', 'grain3d'])
    cor_cache = {}
    parts = []
    for pattern, (position, grain) in patterns.iterrows():
        group = by_core.get_group((position, grain))
        best = group.sort_values('nb_spots', ascending=False).iloc[0]
        head = read_fit_header(best['file'])
        sim = GS.expected_spots(head['UB'], material_key, emin, emax, head)
        if not len(sim):
            continue
        cor = head['cor']
        if cor not in cor_cache:
            cor_cache[cor] = QD.read_peaklist(cor)[:, :2]
        detected = cor_cache[cor]
        if len(detected):
            dist, _ = cKDTree(detected).query(sim[['X', 'Y']].to_numpy())
            sim = sim[dist > tolerance]
        h, w = head['framedim']
        inside = ((sim['X'] > border) & (sim['X'] < w - border) & (sim['Y'] > border) & (sim['Y'] < h - border))
        sim = sim[inside]
        if dead is not None and len(sim):
            sim = sim[~QD.near_dead(sim[['X', 'Y']].to_numpy(), dead, gap_margin)]
        parts.append(sim.assign(pattern=pattern))
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------------------
#  2. HARMONICS, KINEMATIC FACTORS AND PATHS
# --------------------------------------------------------------------------------------
def harmonics(spots, material: str = 'Zr', coating: Optional[str] = 'Cr', emin: float = 5., emax: float = 27.,
              tilt: float = TILT, max_order: int = 8, all_harmonics: bool = True,
              anomalous: Optional[Dict[str, Any]] = None):
    """one line per (spot, harmonic n) contributing to the spot: n x the prime hkl at energy n E1 in [emin, emax]
    with a structure factor not 0. Columns: spot (row of spots), n, E, logQ (ln of |F|^2 lambda^4 P / sin^2 theta),
    a (G mu(E), 1/micron: attenuation per micron of depth in the material, in + out), a_coat (same in the coating).
    Spots leaving the sample at grazing exit (cos(exit) < 0.05) are dropped. all_harmonics False: only the harmonic
    of the indexed hkl (test of the model without harmonics). anomalous: anomalous_table() (f', f'' in |F|^2)"""
    import pandas as pd
    hkl = np.rint(spots[['h', 'k', 'l']].to_numpy(float)).astype(int)
    order = np.gcd.reduce(np.abs(hkl), axis=1)
    order[order == 0] = 1
    prime = hkl // order[:, None]
    e1 = spots['E'].to_numpy(float) / order
    theta = spots['tth'].to_numpy(float) / 2 * DEG
    chi = spots['chi'].to_numpy(float) * DEG
    cosout = GS.exit_cosine(spots['tth'], spots['chi'], tilt)
    G = 1 / np.sin(tilt * DEG) + 1 / np.clip(cosout, 0.05, None)
    pol = np.clip(1 - (np.sin(2 * theta) * np.sin(chi)) ** 2, 1e-3, None)
    parts = []
    for n in range(1, max_order + 1):
        en = n * e1
        lam = CST_ENERGYKEV / en
        s = np.sin(theta) / lam
        f2 = structure_factor2(material, *(n * prime).T, s, en, anomalous)
        ok = (en >= emin) & (en <= emax) & (f2 > 1e-6 * np.nanmax(f2)) & (cosout > 0.05)
        if not all_harmonics:
            ok &= order == n
        i = np.flatnonzero(ok)
        parts.append(pd.DataFrame({'spot': i, 'n': n, 'E': en[i], 'logQ': np.log(f2[i]) + 4 * np.log(lam[i])
                                   - 2 * np.log(np.sin(theta[i])) + np.log(pol[i]), 'G': G[i]}))
    H = pd.concat(parts, ignore_index=True)
    H['a'] = H['G'] * GS.attenuation_coefficient(material, H['E'].to_numpy())
    H['a_coat'] = H['G'] * GS.attenuation_coefficient(coating, H['E'].to_numpy()) if coating else 0.
    return H


def _spectrum_index(E, knots):
    knots = np.asarray(knots, float)
    pos = np.clip(np.interp(E, knots, np.arange(len(knots))), 0, len(knots) - 1 - 1e-9)
    k0 = pos.astype(int)
    return k0, pos - k0


def _log_absorbed(a, z1, z2, interface: float, tilt: float, thin: bool = False):
    """ln of int_{z1}^{z2} exp(-a (z - interface)) dz / sin(tilt) (z1 >= interface)"""
    sa = np.sin(tilt * DEG)
    z1 = np.maximum(z1, interface)
    t = np.maximum(z2 - z1, 0.05)
    if thin:
        return np.log(t / sa) - a * (z1 + t / 2 - interface)
    return -a * (z1 - interface) + np.log(-np.expm1(-a * t)) - np.log(a * sa)


def _logsum_by_spot(lh, spot_of_h, nb_spots):
    """ln sum over the harmonics of each spot of exp(lh) (lh: (nh, ...))"""
    mx = np.full((nb_spots,) + lh.shape[1:], -np.inf)
    np.maximum.at(mx, spot_of_h, lh)
    acc = np.zeros_like(mx)
    np.add.at(acc, spot_of_h, np.exp(lh - mx[spot_of_h]))
    with np.errstate(divide='ignore'):
        return mx + np.log(acc)


def log_spectrum(E, calib: Dict[str, Any]) -> np.ndarray:
    """ln S(E): prior (calib['prior'] = (E, ln S), e.g. spectrum_prior()) + piecewise linear on the knots"""
    E = np.asarray(E, float)
    k0, frac = _spectrum_index(E, calib['knots'])
    s = np.asarray(calib['log_spectrum'])
    out = s[k0] * (1 - frac) + s[np.minimum(k0 + 1, len(s) - 1)] * frac
    if calib.get('prior') is not None:
        out = out + np.interp(E, *calib['prior'])
    return out


def log_model(H, nb_spots: int, calib: Dict[str, Any], z1_of_h, z2_of_h):
    """ln of the model intensity of each spot (nb_spots) for the depths z1, z2 of its grain (given per harmonic)"""
    lh = (log_spectrum(H['E'].to_numpy(), calib) + H['logQ'].to_numpy()
          - H['a_coat'].to_numpy() * calib['coating_thickness']
          + _log_absorbed(H['a'].to_numpy() * calib.get('mu_scale', 1.), z1_of_h, z2_of_h, calib['interface'],
                          calib['tilt'], calib['thin']))
    return _logsum_by_spot(lh, H['spot'].to_numpy(), nb_spots)


# --------------------------------------------------------------------------------------
#  3. CALIBRATION (spectrum, coating) AND INFERENCE OF ONE PATTERN
# --------------------------------------------------------------------------------------
def calibrate(spots, H, gt, z1: str = 'seg_z1', z2: str = 'seg_z2', patterns: Optional[Sequence[int]] = None,
              knots: Sequence[float] = KNOTS, interface: float = 0., coating: bool = True, max_coating: float = 40.,
              thin: bool = False, tilt: float = TILT, f_scale: float = 0.5, smooth: float = 3.,
              fit_mu_scale: bool = False, prior=None, free_scale: bool = False,
              verbose: bool = True) -> Dict[str, Any]:
    """spectrum S(E) (log, piecewise linear on knots) and coating thickness (micron) fitted on the spots of patterns
    (default: all) whose depths z1, z2 (columns of gt, DAXM) are known: robust least squares (soft L1, f_scale in
    ln I) of ln I - ln model. interface: depth of the top of the material (DAXM depth of the coating/material
    boundary); thin: thin grain approximation (exp at the mean depth); smooth: weight of the penalty on the second
    differences of ln S between the knots (knots with few spots stay on the trend); fit_mu_scale: also a factor on the
    attenuation coefficient of the material (tables, density, alloy, and the depth scale of the DAXM; Zr sample of the tests: ~0.82,
    not physical: off by default). prior: (E, ln S) incident spectrum (spectrum_prior()): ln S = prior + the
    piecewise linear correction on knots (use few knots, none at the absorption edge). free_scale: a free ln scale
    per pattern (self-calibration, the thicknesses being unknown). Returns the calibration dict"""
    from scipy.optimize import least_squares
    knots = np.asarray(knots, float)
    pattern = spots['pattern'].to_numpy()
    use = np.isin(pattern, gt.index[gt[z1].notna() & gt[z2].notna()])
    if patterns is not None:
        use &= np.isin(pattern, np.asarray(patterns))
    use &= np.isin(np.arange(len(spots)), H['spot'].to_numpy())
    y = np.log(spots['Intensity'].to_numpy(float))
    pat_h = pattern[H['spot'].to_numpy()]
    z1h = gt[z1].reindex(pat_h).to_numpy(float)
    z2h = gt[z2].reindex(pat_h).to_numpy(float)
    z1h, z2h = np.nan_to_num(z1h, nan=interface + 1.), np.nan_to_num(z2h, nan=interface + 2.)
    calib = {'knots': knots, 'interface': float(interface), 'tilt': float(tilt), 'thin': bool(thin), 'mu_scale': 1.,
             'prior': prior}
    if free_scale:
        group = pattern
        keys, group_index = np.unique(group[use], return_inverse=True)

    spacing = np.diff(knots)

    nk = len(knots)

    def residuals(p, penalty=True):
        calib.update(log_spectrum=p[:nk], coating_thickness=p[nk], mu_scale=p[nk + 1])
        r = (y - log_model(H, len(spots), calib, z1h, z2h))[use]
        if free_scale:          # ln scale of each pattern: its median residual
            medians = np.array([np.median(v) for v in np.split(r[np.argsort(group_index, kind='stable')],
                                                                np.cumsum(np.bincount(group_index))[:-1])])
            r = r - medians[group_index]
        if not penalty or not smooth:
            return r
        slope = np.diff(p[:nk]) / spacing
        return np.r_[r, smooth * np.diff(slope)]
    start = np.median(y) - H['logQ'].median() - (np.median(np.interp(H['E'], *prior)) if prior is not None else 0.)
    x0 = np.r_[np.full(nk, start), 5. if coating else 0., 1.]
    upper = np.r_[np.full(nk, np.inf), max_coating if coating else 1e-9, 1.5 if fit_mu_scale else 1. + 1e-9]
    lower = np.r_[np.full(nk, -np.inf), 0., 0.5 if fit_mu_scale else 1. - 1e-9]
    sol = least_squares(residuals, x0, loss='soft_l1', f_scale=f_scale, x_scale='jac', bounds=(lower, upper))
    r = residuals(sol.x, penalty=False)
    calib.update(log_spectrum=sol.x[:nk], coating_thickness=float(sol.x[nk]), mu_scale=float(sol.x[nk + 1]),
                 residual_std=float(1.4826 * np.median(np.abs(r - np.median(r)))), nb_spots=int(use.sum()),
                 nb_patterns=int(len(np.unique(pattern[use]))))
    if verbose:
        print(f"calibration on {calib['nb_patterns']} patterns ({calib['nb_spots']} spots): coating "
              f"{calib['coating_thickness']:.2f} µm, mu scale {calib['mu_scale']:.3f}, robust std of ln I "
              f"{calib['residual_std']:.3f}")
    return calib


def _huber(r, delta):
    ar = np.abs(r)
    return np.where(ar < delta, 0.5 * r * r, delta * (ar - 0.5 * delta)).sum(axis=0)


def _log_detect(m, detection):
    """ln P(detected) and ln P(not detected) of a spot of model ln intensity m: (1 - eps) Phi((m - ln T) / width)
    (eps: spots lost for other reasons: overlaps, unmasked gaps)"""
    from scipy.special import log_ndtr
    u = (m - detection['log_threshold']) / detection['width']
    eps = detection['eps']
    return np.log1p(-eps) + log_ndtr(u), np.logaddexp(np.log(eps), np.log1p(-eps) + log_ndtr(-u))


def calibrate_detection(spots, H, missing, Hm, gt, calib: Dict[str, Any], z1: str = 'seg_z1', z2: str = 'seg_z2',
                        patterns: Optional[Sequence[int]] = None, verbose: bool = True) -> Dict[str, Any]:
    """detection limit of the spots: probability (1 - eps) Phi((ln I_model - ln T) / width) that a spot of model
    intensity I_model is detected, fitted (maximum likelihood) on the indexed spots (detected) and the missing spots
    (missing_spots(): expected, not detected) of patterns of known depths (gt), the spectrum and the coating of
    calib (calibrate()) fixed. Adds calib['detection'] = {log_threshold, width, eps} and returns calib"""
    from scipy.optimize import minimize
    keep = gt.index[gt[z1].notna() & gt[z2].notna()]
    if patterns is not None:
        keep = keep.intersection(pd_index(patterns))
    lm = {}
    for name, table, h in (('obs', spots, H), ('miss', missing, Hm)):
        pat_h = table['pattern'].to_numpy()[h['spot'].to_numpy()]
        z1h = np.nan_to_num(gt[z1].reindex(pat_h).to_numpy(float), nan=1.)
        z2h = np.nan_to_num(gt[z2].reindex(pat_h).to_numpy(float), nan=2.)
        values = log_model(h, len(table), calib, z1h, z2h)
        use = np.isin(table['pattern'].to_numpy(), keep) & np.isfinite(values)
        lm[name] = values[use]

    def nll(p):
        detection = {'log_threshold': p[0], 'width': np.exp(p[1]), 'eps': 1 / (1 + np.exp(-p[2]))}
        log_p, _ = _log_detect(lm['obs'], detection)
        _, log_q = _log_detect(lm['miss'], detection)
        return -(log_p.sum() + log_q.sum())
    x0 = [np.percentile(lm['obs'], 5), np.log(0.5), -3.]
    sol = minimize(nll, x0, method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-3, 'maxiter': 4000})
    calib = dict(calib, detection={'log_threshold': float(sol.x[0]), 'width': float(np.exp(sol.x[1])),
                                   'eps': float(1 / (1 + np.exp(-sol.x[2])))})
    if verbose:
        d = calib['detection']
        print(f"detection: ln threshold {d['log_threshold']:.2f} (median ln I of the indexed spots "
              f"{np.median(np.log(spots['Intensity'])):.2f}), width {d['width']:.2f}, eps {d['eps']:.3f} "
              f"({len(lm['obs'])} detected, {len(lm['miss'])} missing spots)")
    return calib


def pd_index(values):
    """pandas.Index of values (array-like); pandas imported on demand"""
    import pandas as pd
    return pd.Index(np.asarray(values))


def _grid_model(base, a, spot_of_h, rows, z1_grid, thickness_grid, calib):
    """ln model intensity (len(rows), nz1, nthickness) of the spots rows (harmonics: base, a, spot_of_h)"""
    hm = np.isin(spot_of_h, rows)
    sub = np.searchsorted(rows, spot_of_h[hm])
    lh = base[hm][:, None, None] + _log_absorbed(a[hm][:, None, None], z1_grid[None, :, None],
                                                 z1_grid[None, :, None] + thickness_grid[None, None, :],
                                                 calib['interface'], calib['tilt'], calib['thin'])
    return _logsum_by_spot(lh, sub, len(rows))


def _harmonic_terms(H, calib):
    base = (log_spectrum(H['E'].to_numpy(), calib) + H['logQ'].to_numpy()
            - H['a_coat'].to_numpy() * calib['coating_thickness'])
    return base, H['a'].to_numpy() * calib.get('mu_scale', 1.), H['spot'].to_numpy()


def infer(spots, H, calib: Dict[str, Any], patterns: Optional[Sequence[int]] = None, min_spots: int = 15,
          z1_grid: Optional[np.ndarray] = None, thickness_grid: Optional[np.ndarray] = None, delta: float = 0.5,
          missing=None, Hm=None, nb_cpus: int = 1):
    """depth z1 (top) and thickness (z2 - z1, micron of depth) of the grain of each pattern from its spot intensities
    only (calibration fixed): grid search over z1_grid x thickness_grid of
    - 'abs': robust (Huber, delta in ln I) misfit with the calibrated scale
    - 'rel': same with a free scale of the pattern (median of the residuals)
    - 'cens' (with missing, Hm = harmonics(missing) and calib['detection']): censored likelihood: Huber misfit /
      residual_std^2 of the detected spots - ln P(detected) + sum over the expected spots NOT detected of
      - ln P(not detected | model intensity): a too shallow grain would show spots that are missing
    depth_*: centre (z1 + thickness / 2); depth_lo/hi_*: range of the centres of the grid points within
    residual_std^2 (abs, rel) or 0.5 (cens, log-likelihood) of the minimum (indicative). One line per pattern.
    nb_cpus > 1: patterns shared between processes (fork)"""
    import pandas as pd
    if nb_cpus and nb_cpus > 1:
        import multiprocessing
        wanted = np.unique(spots['pattern']) if patterns is None else np.asarray(patterns)
        chunks = [c for c in np.array_split(wanted, nb_cpus * 4) if len(c)]
        _INFER_ARGS.update(spots=spots, H=H, calib=calib, kwargs=dict(min_spots=min_spots, z1_grid=z1_grid,
                           thickness_grid=thickness_grid, delta=delta, missing=missing, Hm=Hm))
        try:
            with multiprocessing.get_context('fork').Pool(nb_cpus) as pool:
                parts = pool.map(_infer_chunk, chunks)
        finally:
            _INFER_ARGS.clear()
        parts = [p for p in parts if len(p)]
        return pd.concat(parts) if parts else pd.DataFrame()
    z1_grid = np.arange(calib['interface'], 90.01, 0.5) if z1_grid is None else np.asarray(z1_grid, float)
    thickness_grid = np.geomspace(0.5, 60., 36) if thickness_grid is None else np.asarray(thickness_grid, float)
    base, a_all, spot_of_h = _harmonic_terms(H, calib)
    censored = missing is not None and Hm is not None and 'detection' in calib
    if censored:
        base_m, a_m, spot_of_hm = _harmonic_terms(Hm, calib)
        miss_pattern = missing['pattern'].to_numpy()
        sigma2 = calib['residual_std'] ** 2
    y_all = np.log(spots['Intensity'].to_numpy(float))
    pattern = spots['pattern'].to_numpy()
    wanted = np.unique(pattern) if patterns is None else np.asarray(patterns)
    centres = z1_grid[:, None] + thickness_grid[None, :] / 2
    tolerance = calib['residual_std'] ** 2
    rows = []
    for p in wanted:
        si = np.unique(spot_of_h[np.isin(spot_of_h, np.flatnonzero(pattern == p))])
        if len(si) < min_spots:
            continue
        lm = _grid_model(base, a_all, spot_of_h, si, z1_grid, thickness_grid, calib)
        r = y_all[si][:, None, None] - lm
        row = {'pattern': p, 'nb_spots': len(si)}
        offset = np.median(r, axis=0)       # free ln scale of the pattern ('relative')
        losses = [('abs', _huber(r, delta), tolerance), ('rel', _huber(r - offset, delta), tolerance)]
        if censored:
            mi = np.unique(spot_of_hm[np.isin(spot_of_hm, np.flatnonzero(miss_pattern == p))])
            log_p, _ = _log_detect(lm, calib['detection'])
            loss = _huber(r, delta) / sigma2 - log_p.sum(axis=0)
            if len(mi):
                _, log_q = _log_detect(_grid_model(base_m, a_m, spot_of_hm, mi, z1_grid, thickness_grid, calib),
                                       calib['detection'])
                loss = loss - log_q.sum(axis=0)
            losses.append(('cens', loss, 0.5))
            row['nb_missing'] = len(mi)
        for tag, loss, tol in losses:
            i, j = np.unravel_index(np.argmin(loss), loss.shape)
            close = loss <= loss.min() + tol
            row.update({f'z1_{tag}': z1_grid[i], f'thickness_{tag}': thickness_grid[j],
                        f'depth_{tag}': centres[i, j], f'depth_lo_{tag}': centres[close].min(),
                        f'depth_hi_{tag}': centres[close].max(), f'loss_{tag}': loss.min() / len(si)})
            if tag == 'rel':
                row['log_scale_rel'] = float(offset[i, j])
        rows.append(row)
    return pd.DataFrame(rows).set_index('pattern') if rows else pd.DataFrame()


_INFER_ARGS: Dict[str, Any] = {}


def _infer_chunk(chunk):
    a = _INFER_ARGS
    return infer(a['spots'], a['H'], a['calib'], patterns=chunk, nb_cpus=1, **a['kwargs'])


def cross_validate(spots, H, gt, z1: str = 'seg_z1', z2: str = 'seg_z2', nb_folds: int = 4, nb_cols: int = 28,
                   missing=None, Hm=None, verbose: bool = True, **kwargs):
    """calibration on the scans of nb_folds - 1 blocks of grid columns, inference on the other block (no pattern
    used for its own calibration), for each block. kwargs: calibrate() options (knots, interface, coating, thin).
    missing, Hm (missing_spots(), harmonics(missing)): also the detection limit (calibrate_detection()) and the
    censored inference ('cens'). Returns results (infer() columns + fold, joined with gt) and the calibrations"""
    import pandas as pd
    positions = spots.groupby('pattern')['position'].first()
    block = ((positions % nb_cols) * nb_folds // nb_cols).astype(int)
    results, calibs = [], []
    for f in range(nb_folds):
        train, test = block.index[block != f], block.index[block == f]
        calib = calibrate(spots, H, gt, z1, z2, patterns=train, verbose=verbose, **kwargs)
        if missing is not None and Hm is not None:
            calib = calibrate_detection(spots, H, missing, Hm, gt, calib, z1, z2, patterns=train, verbose=verbose)
        out = infer(spots, H, calib, patterns=test, missing=missing, Hm=Hm)
        out['fold'] = f
        results.append(out)
        calibs.append(calib)
    results = pd.concat(results).join(gt)
    return results, calibs


COARSE_KNOTS = (5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27)   # no knot at the edge: the depth signal stays in mu(E)


def self_calibrate(spots, H, prior=None, knots: Sequence[float] = COARSE_KNOTS, n_iter: int = 5,
                   coating_start: float = 10., interface: float = 0., patterns: Optional[Sequence[int]] = None,
                   verbose: bool = True, **infer_options):
    """calibration WITHOUT known depths (2D map, no DAXM): alternately (1) depths of all the patterns with a free
    scale each ('rel' of infer()) and (2) spectrum correction (on coarse knots, around the prior incident spectrum
    if given, spectrum_prior()) and coating fitted with these depths and a free scale per pattern (calibrate(...,
    free_scale=True)). The attenuation coefficients (tables) fix the depth scale. Harmonics H should include the
    anomalous scattering (harmonics(..., anomalous=anomalous_table())): the dip of |F|^2 at the edge is not in the
    smooth spectrum. Returns the last calibration and the depths (infer() table, 'rel' columns), and the history"""
    import pandas as pd
    knots = np.asarray(knots, float)
    y = np.log(spots['Intensity'].to_numpy(float))
    base = y.mean() - H['logQ'].mean() - (np.mean(np.interp(H['E'], *prior)) if prior is not None else 0.)
    calib = {'knots': knots, 'log_spectrum': np.full(len(knots), base), 'coating_thickness': float(coating_start),
             'mu_scale': 1., 'interface': float(interface), 'tilt': TILT, 'thin': False, 'prior': prior,
             'residual_std': 0.3}
    history = []
    for it in range(n_iter):
        depths = infer(spots, H, calib, patterns=patterns, **infer_options)
        pseudo = pd.DataFrame({'z1': depths['z1_rel'], 'z2': depths['z1_rel'] + depths['thickness_rel']})
        calib = calibrate(spots, H, pseudo, 'z1', 'z2', patterns=depths.index, knots=knots, interface=interface,
                          prior=prior, free_scale=True, verbose=False)
        history.append({'iteration': it, 'coating': calib['coating_thickness'],
                        'residual_std': calib['residual_std'], 'median depth': float(depths['depth_rel'].median())})
        if verbose:
            print(f"self-calibration {it}: coating {calib['coating_thickness']:.2f} µm, robust std of ln I "
                  f"{calib['residual_std']:.3f}, median depth {history[-1]['median depth']:.1f} µm")
    depths = infer(spots, H, calib, patterns=patterns, **infer_options)
    return calib, depths, pd.DataFrame(history)


def scores(results, z1: str = 'seg_z1', z2: str = 'seg_z2', modes=None):
    """errors of the inferred depths (centre, top z1) and thicknesses vs the DAXM truth: MAE, median absolute error,
    bias (median error), Spearman, fraction within 2 and 5 µm; baseline: the median depth of all patterns"""
    import pandas as pd
    from scipy.stats import spearmanr
    centre = (results[z1] + results[z2]) / 2
    thickness = results[z2] - results[z1]
    if modes is None:
        modes = [m for m in ('abs', 'rel', 'cens') if f'depth_{m}' in results]
    rows = [{'mode': 'baseline (median depth)', 'depth MAE': (centre - centre.median()).abs().mean(),
             'thickness MAE': (thickness - thickness.median()).abs().mean()}]
    for m in modes:
        e = results[f'depth_{m}'] - centre
        rows.append({'mode': {'abs': 'absolute', 'rel': 'relative (free scale)', 'cens': 'censored (absolute)'}.get(m, m),
                     'depth MAE': e.abs().mean(), 'depth median |error|': e.abs().median(), 'depth bias': e.median(),
                     'depth spearman': spearmanr(results[f'depth_{m}'], centre)[0],
                     'within 2 µm': (e.abs() < 2).mean(), 'within 5 µm': (e.abs() < 5).mean(),
                     'z1 MAE': (results[f'z1_{m}'] - results[z1]).abs().mean(),
                     'thickness MAE': (results[f'thickness_{m}'] - thickness).abs().mean(),
                     'thickness spearman': spearmanr(results[f'thickness_{m}'], thickness)[0]})
    return pd.DataFrame(rows).set_index('mode')


# --------------------------------------------------------------------------------------
#  4. PLOTS
# --------------------------------------------------------------------------------------
def plot_depth_vs_truth(results, z1: str = 'seg_z1', z2: str = 'seg_z2', mode: str = 'abs', axes=None):
    """inferred vs DAXM: centre depth (error bars: depth_lo/hi), thickness, and error vs depth"""
    import matplotlib.pyplot as plt
    if axes is None:
        _, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    centre = (results[z1] + results[z2]) / 2
    thickness = results[z2] - results[z1]
    pred = results[f'depth_{mode}']
    err = np.vstack([pred - results[f'depth_lo_{mode}'], results[f'depth_hi_{mode}'] - pred]).clip(0)
    sc = axes[0].scatter(centre, pred, c=results['nb_spots'], s=8, cmap='viridis', zorder=3)
    axes[0].errorbar(centre, pred, yerr=err, fmt='none', ecolor='0.8', lw=0.6, zorder=2)
    lim = [min(centre.min(), pred.min()) - 2, max(centre.max(), pred.max()) + 2]
    axes[0].plot(lim, lim, 'k--', lw=0.8)
    axes[0].set(xlabel='DAXM depth of the grain (centre, µm)', ylabel='depth from the intensities of ONE pattern (µm)',
                title=f'depth ({mode}): MAE {np.abs(pred - centre).mean():.2f} µm', xlim=lim, ylim=lim, aspect='equal')
    plt.colorbar(sc, ax=axes[0], label='nb of spots', shrink=0.8)
    axes[1].scatter(thickness, results[f'thickness_{mode}'], s=8, c=centre, cmap='viridis_r')
    axes[1].plot([0, thickness.max()], [0, thickness.max()], 'k--', lw=0.8)
    axes[1].set(xlabel='DAXM thickness (µm of depth)', ylabel='inferred thickness (µm of depth)',
                title=f'thickness ({mode}), colour: depth', yscale='log')
    bins = np.arange(np.floor(centre.min() / 5) * 5, centre.max() + 5, 5)
    which = np.digitize(centre, bins)
    e = pred - centre
    axes[2].scatter(centre, e, s=5, c='0.6')
    mids = [(bins[b - 1] + bins[b]) / 2 for b in np.unique(which) if 0 < b < len(bins)]
    med = [np.median(e[which == b]) for b in np.unique(which) if 0 < b < len(bins)]
    q = [np.percentile(np.abs(e[which == b]), 68) for b in np.unique(which) if 0 < b < len(bins)]
    axes[2].errorbar(mids, med, yerr=q, fmt='o-', color='C3', label='median, 68 % of |error| per 5 µm')
    axes[2].axhline(0, color='k', lw=0.8)
    axes[2].set(xlabel='DAXM depth (µm)', ylabel='error (µm)', title='error vs depth')
    axes[2].legend(fontsize=8)
    return axes


def plot_calibration(calibs, ax=None):
    """log S(E) of the calibrations (one per fold), with the Zr K edge"""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    for k, c in enumerate(calibs):
        ax.plot(c['knots'], c['log_spectrum'] - np.max(c['log_spectrum']), 'o-', ms=3,
                label=f"fold {k}: coating {c['coating_thickness']:.1f} µm")
    ax.axvline(17.998, color='k', ls=':', lw=0.8)
    ax.set(xlabel='energy (keV)', ylabel='ln S(E) (spectrum x efficiency), max = 0',
           title='calibrated spectrum (dotted: Zr K edge)')
    ax.legend(fontsize=8)
    return ax


def plot_pattern(spots, H, calib, pattern: int, result=None, truth=None, offsets=(-10., 10.), ax=None):
    """one pattern: ln I measured - ln model vs energy for the inferred depth (or the DAXM truth if no result), and
    for the same grain moved by offsets (µm): the spots above the Zr K edge fall far below the model of a too
    shallow grain. truth: (z1, z2) of the DAXM"""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
    si = np.flatnonzero(spots['pattern'].to_numpy() == pattern)
    hm = np.isin(H['spot'].to_numpy(), si)
    Hp = H[hm].copy()
    si = np.unique(Hp['spot'])
    Hp['spot'] = np.searchsorted(si, Hp['spot'])
    y = np.log(spots['Intensity'].to_numpy(float)[si])
    E = spots['E'].to_numpy(float)[si]
    if result is not None:
        z1, z2 = result['z1_abs'], result['z1_abs'] + result['thickness_abs']
        label = f'inferred z {z1:.1f} - {z2:.1f} µm'
    else:
        z1, z2 = truth
        label = f'DAXM z {z1:.1f} - {z2:.1f} µm'
    for dz, color in ((0., 'C0'),) + tuple(zip(offsets, ('C1', 'C2'))):
        z1h = np.full(len(Hp), max(z1 + dz, calib['interface']))
        lm = log_model(Hp, len(si), calib, z1h, z1h + (z2 - z1))
        ax.scatter(E, y - lm, s=12, color=color, label=label if dz == 0 else f'grain moved by {dz:+g} µm', alpha=0.8)
    ax.axhline(0, color='k', lw=0.8)
    ax.axvline(17.998, color='k', ls=':', lw=0.8)
    title = f'pattern {pattern}: {len(si)} spots'
    if truth is not None and result is not None:
        title += f' (DAXM {truth[0]:.1f} - {truth[1]:.1f} µm)'
    ax.set(xlabel='energy of the indexed spot (keV)', ylabel='ln I measured - ln model', title=title)
    ax.legend(fontsize=8)
    return ax


# --------------------------------------------------------------------------------------
#  5. 3D MICROSTRUCTURE OF A 2D MAP FROM THE INFERRED DEPTHS (no wire)
# --------------------------------------------------------------------------------------
def map_patterns(fit_folder: Union[str, Path], mapdims: Sequence[int], stepsizes: Sequence[float],
                 material: str = 'Zr', prefix: Optional[str] = None, min_spots: int = 15, max_pixdev: float = 1.,
                 intensity: str = 'integrated'):
    """spots and patterns of the .fit files of a 2D map (map_workflow: <name>_<image index>_g<k>.fit, one grain each):
    spots table (as grid_patterns(), with position = image index, grain = k) and one line per pattern (position,
    row, col, x_um, y_um, UB, nb_spots, pixdev, file). mapdims = [nb fast, nb slow], stepsizes [fast, slow] (micron):
    image index = row x nb_fast + col; y_um along the FAST motor, x_um along the slow one (BEAM_AXIS 'Y' of grains3d:
    the beam projected along the fast motor yps, as the rows of the DAXM grid). intensity 'integrated': peak amplitude
    x the two widths of the peak fit (peak_fwaxmaj, peak_fwaxmin), ~ integrated intensity; 'peak': column Intensity"""
    import re
    import pandas as pd
    files = sorted(Path(fit_folder).glob('*.fit'))
    rows, parts = [], []
    for k, path in enumerate(files):
        match = re.search(r'_(\d+)_g(\d+)\.fit$', path.name)
        if not match:
            continue
        image, grain = int(match.group(1)), int(match.group(2))
        spots = read_fit_spots(path)
        if intensity == 'integrated' and {'peak_fwaxmaj', 'peak_fwaxmin'} <= set(spots.columns):
            width = (spots['peak_fwaxmaj'] * spots['peak_fwaxmin']).abs().clip(0.1, 100.)
            spots['Intensity'] = spots['Intensity'] * width
        if len(spots) < min_spots or not (spots['pixDev'].mean() <= max_pixdev):
            continue
        head = read_fit_header(path)
        row, col = divmod(image, int(mapdims[0]))
        rows.append({'pattern': len(rows), 'position': image, 'grain_in_image': grain, 'row': row, 'col': col,
                     'x_um': row * float(stepsizes[1]), 'y_um': col * float(stepsizes[0]), 'UB': head['UB'],
                     'nb_spots': len(spots), 'pixdev': float(spots['pixDev'].mean()), 'material': material,
                     'file': str(path)})
        parts.append(spots.assign(pattern=rows[-1]['pattern'], position=image, grain3d=grain, material=material))
    patterns = pd.DataFrame(rows).set_index('pattern')
    spots = pd.concat(parts, ignore_index=True)
    spots = spots[spots['Intensity'] > 0].reset_index(drop=True)
    return spots, patterns


def patterns_of_grid(spots, obs):
    """one line per pattern of grid_patterns() (DAXM grid used as a 2D map): position, row, col, x_um, y_um, UB (of its
    observation with most spots), nb_spots, material, file. No depth"""
    best = obs.sort_values('nb_spots', ascending=False).drop_duplicates(['position', 'grain3d'])
    meta = spots.groupby('pattern')[['position', 'grain3d']].first().reset_index()
    meta = meta.merge(best[['position', 'grain3d', 'row', 'col', 'x_um', 'y_um', 'UB', 'material', 'file']],
                      on=['position', 'grain3d'], how='left')
    meta['nb_spots'] = spots.groupby('pattern').size().reindex(meta['pattern']).to_numpy()
    return meta.rename(columns={'grain3d': 'daxm_grain'}).set_index('pattern')


def inferred_observations(patterns, depths, mode: str = 'rel', thickness: Optional[float] = 2.,
                          tilt: float = TILT):
    """observations of grains3d (segments along the beam at each map point) from the inferred depths (infer() table,
    columns z1_<mode>, thickness_<mode>, depth_<mode>): ybeam_min / max, depth_min / max, thickness. thickness given
    (micron of depth): segment of this length centred on the inferred depth (the inferred thicknesses are poorly
    determined without a calibrated scale); None: the inferred z1 and thickness"""
    sa = np.sin(tilt * DEG)
    obs = patterns.join(depths[[c for c in depths if c.endswith(mode) or c == 'nb_missing']], how='inner').copy()
    if thickness is None:
        z1 = obs[f'z1_{mode}']
        z2 = z1 + obs[f'thickness_{mode}']
    else:
        z1 = obs[f'depth_{mode}'] - thickness / 2
        z2 = obs[f'depth_{mode}'] + thickness / 2
    obs['depth_min'], obs['depth_max'] = z1, z2
    obs['depth'] = (z1 + z2) / 2
    obs['thickness'] = z2 - z1
    obs['ybeam_min'], obs['ybeam_max'], obs['ybeam'] = z1 / sa, z2 / sa, obs['depth'] / sa
    return obs.reset_index()


def reconstruct(obs, threshold: float = 1., voxel: float = 1., along_beam: float = 0.4, smooth: float = 1.,
                max_distance: Optional[float] = None, beam_sign: int = 1, verbose: bool = True):
    """3D grains (grains3d.segment_grains(): same orientation within threshold deg and neighbouring segments) and
    voxel map (grains3d.voxelize()) of the observations with inferred depths. Returns obs (with grain3d), volume"""
    from LaueTools.Daxm import grains3d as G3
    grains = G3.segment_grains(obs, threshold=threshold, max_distance=max_distance, beam_sign=beam_sign,
                               verbose=verbose)
    volume = G3.voxelize(grains, voxel=voxel, beam_sign=beam_sign, along_beam=along_beam, smooth=smooth,
                         verbose=verbose)
    return grains, volume


def match_to_reference(grains, reference_grain: str = 'daxm_grain'):
    """reference grain of each reconstructed grain: the most frequent reference grain (column of its observations,
    e.g. the DAXM grain3d of the pattern). Returns a table cluster, grain3d, purity (as spotclusters.compare_spots(),
    for spotclusters.compare_volumes())"""
    import pandas as pd
    counts = grains.groupby(['grain3d', reference_grain]).size().rename('n').reset_index()
    best = counts.sort_values('n', ascending=False).drop_duplicates('grain3d')
    total = grains.groupby('grain3d').size()
    out = pd.DataFrame({'cluster': best['grain3d'].to_numpy(), 'grain3d': best[reference_grain].to_numpy(),
                        'purity': best['n'].to_numpy() / total.reindex(best['grain3d']).to_numpy()})
    return out.sort_values('cluster').reset_index(drop=True)


def _hull_faces(points):
    from scipy.spatial import ConvexHull, QhullError
    try:
        hull = ConvexHull(points)
    except (QhullError, ValueError):
        return []
    return [points[s] for s in hull.simplices]


def plot_grains_polyhedra(obs, ax=None, colors: Optional[Dict[int, Any]] = None, min_obs: int = 2,
                          tilt: float = TILT, beam_sign: int = 1, half_width: Optional[float] = None,
                          alpha: float = 0.55, view=(22, -60), title: str = '', max_depth: Optional[float] = None,
                          edge: str = 'k'):
    """3D polygonal view of the grains: each grain = convex hull of its segments along the beam (each segment widened
    by half the step of the map across the beam), coloured by colors[grain3d] (default: label colours), depth
    downwards. Grains with fewer than min_obs observations are not drawn. The convex hull overestimates concave
    grains: an estimate of their envelopes"""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from LaueTools.Daxm import grains3d as G3
    if ax is None:
        fig = plt.figure(figsize=(9, 8))
        ax = fig.add_subplot(projection='3d')
    u = G3.beam_direction(tilt, beam_sign)
    step = G3._grid_step(obs)
    h = step / 2 if half_width is None else half_width
    nb = int(obs['grain3d'].max())
    cmap = G3.label_colormap(max(nb, 1))
    sizes = obs.groupby('grain3d').size()
    depth_order = obs.groupby('grain3d')['depth'].mean().sort_values(ascending=False)   # deep first
    corners = np.array([[dx, dy] for dx in (-h, h) for dy in (-h, h)])
    for grain in depth_order.index:
        if sizes[grain] < min_obs:
            continue
        g = obs[obs['grain3d'] == grain]
        if max_depth is not None and g['depth'].mean() > max_depth:
            continue
        pts = []
        for _, o in g.iterrows():
            for t in (o['ybeam_min'], o['ybeam_max']):
                c = np.array([o['x_um'], o['y_um'], 0.]) + t * u
                pts.extend(c + np.c_[corners, np.zeros(4)])
        pts = np.asarray(pts)
        color = (colors or {}).get(grain, cmap(grain % 256 if nb > 256 else grain))
        faces = _hull_faces(pts)
        if faces:
            ax.add_collection3d(Poly3DCollection(faces, facecolor=color, edgecolor=edge, linewidths=0.05,
                                                 alpha=alpha))
    pts_all = np.r_[[[obs['x_um'].min(), obs['y_um'].min() + 0, obs['depth_min'].min()],
                     [obs['x_um'].max(), obs['y_um'].max() + obs['ybeam_max'].max() * u[1],
                      obs['depth_max'].max() if max_depth is None else max_depth]]]
    ax.set_xlim(pts_all[0, 0] - step, pts_all[1, 0] + step)
    ax.set_ylim(pts_all[0, 1] - step, pts_all[1, 1] + step)
    ax.set_zlim(pts_all[1, 2], min(pts_all[0, 2], 0.))
    ax.set_xlabel('X (µm)')
    ax.set_ylabel('Y (µm)')
    ax.set_zlabel('depth (µm)')
    ax.view_init(*view)
    try:
        ax.set_box_aspect((np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim()), np.ptp(ax.get_zlim())))
    except Exception:
        pass
    ax.set_title(title, fontsize=10)
    return ax
