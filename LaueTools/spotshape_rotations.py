r"""
Lattice rotations, rotation axes and slip systems from the 2D shapes of Laue spots.

Principle (white beam, small rotations)
---------------------------------------
A local lattice rotation :math:`\boldsymbol\omega` (rotation vector, crystal frame) moves the reciprocal lattice vector
:math:`\mathbf{G}` to :math:`R(\boldsymbol\omega)\mathbf{G}`. In white beam only the *direction* :math:`\hat{\mathbf{q}}`
of :math:`\mathbf{G}` is measured (the pixel), so each pixel of the spot of :math:`\mathbf{G}_j` gives

.. math:: \boldsymbol\omega_{\perp j} = \hat{\mathbf{G}}_j \times \hat{\mathbf{q}}\quad(\text{angle } \angle(\hat{\mathbf{G}}_j, \hat{\mathbf{q}}))

the component of :math:`\boldsymbol\omega` perpendicular to :math:`\mathbf{G}_j` (rotations about :math:`\mathbf{G}_j` are
invisible to this spot). This is a gnomonic projection centred on the spot: rotations about a fixed axis are straight
segments. **Each spot is a 2D projection, along** :math:`\hat{\mathbf{G}}_j`, **of the same 3D distribution**
:math:`\rho(\boldsymbol\omega)` **of the lattice rotations of the illuminated volume**: a few spots of different
:math:`\mathbf{G}` give :math:`\rho` by tomography.

- continuous, smooth spots (lattice bending, rotation about a fixed axis): :math:`\rho` = ridge (segment) along the axis
- multi-component spots ("archipelagos": subgrains, cells): :math:`\rho` = islands; the misorientation axes are the
  directions between islands
- both: the **misorientation distribution** (autocorrelation of :math:`\rho`) has its weight along the rotation axes,
  whatever the type of distribution; slip systems: rotation axis :math:`\mathbf{n}\times\mathbf{b}` (edge dislocations:
  bending, tilt walls), or :math:`\mathbf{n}` (twist walls), or :math:`\mathbf{b}`

Methods
-------
- :func:`rotation_moments`: fast (ms): mean rotation and covariance tensor S of :math:`\rho` from the second moments of
  the spots (3 equations per spot, 6 unknowns): principal rotation axes, rms angles; slip decomposition
  :math:`S \simeq \sum_k w_k\,\mathbf{r}_k\mathbf{r}_k^T + w_0 I` (non-negative least squares). For maps.
- :class:`RotationTomography`: :math:`\rho(\boldsymbol\omega)` on a 3D grid by Poisson maximum likelihood (MLEM) on the
  pixel counts (background, detector gaps, weak spots), exact projection (LaueGeometry)
- :func:`analyse_density`: islands (components) and their elongation axes, misorientations between islands,
  misorientation-axis distribution and its peaks (general rotation axes), slip system scores

Pixel convention: LaueTools X, Y (= array column + 1, row + 1).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, optimize

from . import LaueGeometry as LTGeo
from . import dict_LaueTools as DictLT
from . import CrystalParameters as CP
from . import lauecore as lc

DEG = np.pi / 180.
FWHM_TO_SIGMA = 1 / (2 * np.sqrt(2 * np.log(2)))


# ====================================================================================================================
# slip systems
# ====================================================================================================================
def _family(v):
    """all the vectors of the family {v} (cubic symmetry), one of each pair +-"""
    import itertools
    out = set()
    for p in itertools.permutations(v):
        for s in itertools.product((1, -1), repeat=3):
            w = tuple(int(a * b) for a, b in zip(p, s))
            if tuple(-x for x in w) not in out:
                out.add(w)
    return sorted(out, reverse=True)


SLIP_FAMILIES = {'fcc': ((1, 1, 1), (1, 1, 0)),        # {111}<110>
                 'bcc': ((1, 1, 0), (1, 1, 1)),        # {110}<111>
                 'bcc112': ((1, 1, 2), (1, 1, 1)),     # {112}<111>
                 'rocksalt': ((1, 1, 0), (1, 1, 0))}   # {110}<1-10>


def slip_systems(kind='fcc', B0=None, axis_rule='n_x_b'):
    """slip systems and their lattice rotation axes

    :param kind: 'fcc' (12 {111}<110>, order of DictLT.SLIPSYSTEMS_FCC as the GUI polygrains simulator), 'bcc',
        'bcc112', 'rocksalt', or an array (k, 2, 3) of (plane hkl, direction uvw)
    :param B0: matrix of the reciprocal unit cell (columns a*, b*, c*); None: cubic
    :param axis_rule: 'n_x_b': n x b, line of the edge dislocations (bending, tilt walls; LaueSimulatorGUI);
        'n': plane normal (twist walls); 'b': slip direction
    :return: dict with 'axes' (k, 3) unit vectors (cartesian crystal frame of B0), 'labels', 'planes', 'directions',
        'uvw' (axes in direct space)
    """
    B0 = np.eye(3) if B0 is None else np.asarray(B0, dtype=float)
    if isinstance(kind, str) and kind == 'fcc':
        sys_ = np.asarray(DictLT.SLIPSYSTEMS_FCC)
    elif isinstance(kind, str):
        pf, df = SLIP_FAMILIES[kind]
        sys_ = np.array([(p, d) for p in _family(pf) for d in _family(df) if np.dot(p, d) == 0])
    else:
        sys_ = np.asarray(kind)
    n = sys_[:, 0].astype(float) @ B0.T                     # plane normals (reciprocal vectors), cartesian
    b = sys_[:, 1].astype(float) @ np.linalg.inv(B0)        # directions [uvw] -> cartesian (inv(B0).T @ uvw)
    axes = {'n_x_b': np.cross(n, b), 'n': n, 'b': b}[axis_rule]
    axes = axes / np.linalg.norm(axes, axis=1)[:, None]
    lab = lambda v: ''.join(f'{x:d}' if x >= 0 else f'-{-x:d}' for x in v)
    labels = [f'({lab(p)})[{lab(d)}]' for p, d in sys_.tolist()]
    uvw = axes @ B0
    uvw = uvw / np.abs(uvw).max(axis=1)[:, None]
    return {'axes': axes, 'labels': labels, 'planes': sys_[:, 0], 'directions': sys_[:, 1], 'uvw': uvw,
            'axis_rule': axis_rule, 'kind': kind if isinstance(kind, str) else 'custom'}


def axis_to_uvw(axis, B0):
    """unit axis (cartesian crystal frame) -> direct space [u v w] (max component 1) and (hkl) normal"""
    uvw = np.asarray(axis) @ B0
    hkl = np.linalg.solve(B0, np.asarray(axis, dtype=float))
    return uvw / np.abs(uvw).max(), hkl / np.abs(hkl).max()


# ====================================================================================================================
# geometry
# ====================================================================================================================
def rotate(v, omega):
    """rotation of vectors v by the rotation vectors omega (rad) (Rodrigues, broadcast on the last axis)"""
    theta = np.linalg.norm(omega, axis=-1, keepdims=True)
    k = np.divide(omega, theta, out=np.zeros_like(omega, dtype=float), where=theta > 0)
    return (v * np.cos(theta) + np.cross(k, v) * np.sin(theta)
            + k * np.sum(k * v, axis=-1, keepdims=True) * (1 - np.cos(theta)))


class Detector:
    """detector geometry: calibration (dd, xcen, ycen, xbet, xgam), pixel size (mm), frame dimensions, kf direction"""

    def __init__(self, calib, pixelsize, framedim, kf_direction='Z>0'):
        self.calib = list(np.asarray(calib, dtype=float)[:5])
        self.pixelsize = float(pixelsize)
        self.framedim = tuple(int(x) for x in framedim)
        self.kf_direction = kf_direction

    @classmethod
    def from_detfile(cls, detfile, kf_direction='Z>0'):
        """Detector from a calibration .det file (detector parameters, pixel size, frame dimensions)"""
        from . import IOLaueTools as IOLT
        c = IOLT.readCalib_det_file(str(detfile))
        return cls(c['CCDCalibParameters'], c['pixelsize'], c['framedim'], kf_direction)

    def q_from_pixels(self, X, Y):
        """unit plane normals q (lab frame) of pixels X, Y (LaueTools convention)"""
        tth, chi = LTGeo.calc_uflab(np.asarray(X, float), np.asarray(Y, float), self.calib, pixelsize=self.pixelsize,
                                    kf_direction=self.kf_direction)
        t, c = np.radians(np.asarray(tth)), np.radians(np.asarray(chi))
        kf = np.stack([np.cos(t), np.sin(t) * np.sin(c), np.sin(t) * np.cos(c)], -1)
        q = kf - np.array([1., 0., 0.])
        return q / np.linalg.norm(q, axis=-1, keepdims=True)

    def pixels_from_q(self, q):
        """pixel positions X, Y of unit plane normals q (..., 3) (lab frame); NaN if sin(theta) <= 0"""
        q = np.asarray(q, dtype=float)
        sin_theta = -q[..., 0]
        kf = np.array([1., 0., 0.]) + 2 * sin_theta[..., None] * q
        tth = np.degrees(np.arccos(np.clip(kf[..., 0], -1, 1)))
        chi = np.degrees(np.arctan2(kf[..., 1], kf[..., 2]))
        shape = tth.shape
        X, Y, _ = LTGeo.calc_xycam_from2thetachi(tth.ravel(), chi.ravel(), self.calib, pixelsize=self.pixelsize,
                                                 kf_direction=self.kf_direction)
        X, Y = np.asarray(X, float).reshape(shape), np.asarray(Y, float).reshape(shape)
        bad = sin_theta <= 0
        X[bad], Y[bad] = np.nan, np.nan
        return X, Y


def simulate_spots(UB, key_material, detector, emin=5., emax=27.):
    """integer spots (fundamental reflections) of the orientation UB: hkl (n, 3) int, X, Y, energy (keV)"""
    grain = CP.Prepare_Grain(key_material, np.asarray(UB, dtype=float))
    tth, chi, hkl, X, Y, E = lc.SimulateLaue_full_np(grain, emin, emax, detector.calib,
                                                     kf_direction=detector.kf_direction,
                                                     pixelsize=detector.pixelsize, dim=detector.framedim,
                                                     removeharmonics=1)
    return np.array(hkl, dtype=int), np.asarray(X, float), np.asarray(Y, float), np.asarray(E, float)


def read_fit_UB(fitfile):
    """UB matrix of a LaueTools .fit file (q = UB B0 G*)"""
    lines = open(fitfile).read().split('\n')
    k = next(i for i, l in enumerate(lines) if l.startswith('#UB matrix'))
    return np.array([[float(x) for x in l.replace('#', '').replace('[', '').replace(']', '').split()]
                     for l in lines[k + 1:k + 4]])


def read_fit_info(fitfile):
    """UB, material, detector and peak list of a LaueTools .fit file (single grain, as written by the refinement
    GUI or indexing_batch): dict with 'UB', 'key_material', 'grain_index', 'CCDLabel', 'calib', 'pixelsize',
    'framedim', 'kf_direction', 'peaklist' (None when absent from the file)"""
    lines = open(fitfile).read().split('\n')
    info = {'UB': read_fit_UB(fitfile), 'key_material': None, 'grain_index': None, 'CCDLabel': None, 'calib': None,
            'pixelsize': None, 'framedim': None, 'kf_direction': 'Z>0', 'peaklist': None, 'fitfile': str(fitfile)}
    nxt = lambda i: lines[i + 1].lstrip('#').strip() if i + 1 < len(lines) else ''
    vec = lambda t: [float(x) for x in t.replace('[', ' ').replace(']', ' ').replace(',', ' ').split()]
    for i, l in enumerate(lines):
        t = l.strip()
        if t.startswith('#Strain and Orientation Refinement from experimental file:'):
            info['peaklist'] = t.split(':', 1)[1].strip()
        elif t == '#Element':
            info['key_material'] = nxt(i)
        elif t == '#grainIndex':
            g = nxt(i)
            info['grain_index'] = int(g.split('_')[-1]) if g.split('_')[-1].isdigit() else None
        elif t == '#CCDLabel':
            info['CCDLabel'] = nxt(i)
        elif t == '#DetectorParameters':
            info['calib'] = vec(nxt(i))[:5]
        elif t == '#pixelsize':
            info['pixelsize'] = vec(nxt(i))[0]
        elif t == '#Frame dimensions':
            info['framedim'] = tuple(int(round(x)) for x in vec(nxt(i))[:2])
        elif t.startswith('#kf_direction'):
            v = t.split(':', 1)[1].strip() if ':' in t else nxt(i)
            info['kf_direction'] = v or 'Z>0'
    return info


def sibling_fit_files(fitfile):
    """the .fit files of the other grains of the same image ({stem}_g{k}.fit in the same folder)"""
    from pathlib import Path
    import re
    f = Path(fitfile)
    m = re.match(r'(.*)_g(\d+)$', f.stem)
    if m is None:
        return []
    return sorted(p for p in f.parent.glob(m.group(1) + '_g*.fit') if p != f and re.match(r'.*_g\d+$', p.stem))


IMAGE_EXTENSIONS = ('.h5', '.tif', '.tiff', '.mccd', '.edf', '.cbf', '.unstacked', '.raw')


def guess_image_file(fitfile, peaklist=None):
    """image file of a .fit (or .cor) file: same stem (without _g{k}) in the folder of the peak list, its parent,
    and their RAW_DATA mirror (PROCESSED_DATA -> RAW_DATA, without the corfiles/fitfiles subfolder); None if not found"""
    from pathlib import Path
    import re
    f = Path(fitfile)
    stem = re.sub(r'_g\d+$', '', f.stem)
    folders = [f.parent, f.parent.parent]
    if peaklist:
        pl = Path(peaklist)
        stem = re.sub(r'_g\d+$', '', pl.stem) or stem
        folders = [pl.parent, pl.parent.parent] + folders
    more = []
    for d in folders:
        if '/PROCESSED_DATA/' in str(d):
            more.append(Path(str(d).replace('/PROCESSED_DATA/', '/RAW_DATA/')))
    for d in folders + more:
        for ext in IMAGE_EXTENSIONS:
            c = d / (stem + ext)
            if c.is_file():
                return str(c)
    return None


def read_image(imagefile, CCDLabel='EIGER_4MCdTe', saturation=1e9, mask_zeros='auto', dilate_gaps=1):
    """image as float array; invalid pixels -> NaN: saturated / flagged (> saturation), < 0, and the detector gaps
    (value 0, e.g. EIGER) if mask_zeros (True, or 'auto': when the median of the image is > 10 counts), dilated by
    dilate_gaps pixels"""
    from . import peaksearch_batch as PB
    a = np.array(PB.read_image(imagefile, CCDLabel), dtype=float)
    bad = (a > saturation) | (a < 0)
    if mask_zeros is True or (mask_zeros == 'auto' and np.median(a) > 10):
        gaps = a == 0
        if dilate_gaps:
            gaps = ndimage.binary_dilation(gaps, iterations=dilate_gaps)
        bad |= gaps
    a[bad] = np.nan
    return a


# ====================================================================================================================
# spots: regions of interest, background, rotation-space coordinates
# ====================================================================================================================
class Spot:
    """region of interest of one Laue spot (counts, valid pixels, background) and its rotation-space mapping"""

    def __init__(self, hkl, roi, corner, B0, UB, detector, X0=None, Y0=None, energy=None, background=None):
        self.hkl = np.asarray(hkl, dtype=int)
        self.roi = np.asarray(roi, dtype=float)
        self.corner = (int(corner[0]), int(corner[1]))          # array column, row of roi[0, 0]
        self.valid = np.isfinite(self.roi)
        self.counts = np.where(self.valid, self.roi, 0.)
        self.X0, self.Y0, self.energy = X0, Y0, energy
        G = B0 @ self.hkl.astype(float)
        self.G = G / np.linalg.norm(G)                           # unit, crystal frame
        self.UB = np.asarray(UB, dtype=float)
        self.detector = detector
        self.background = estimate_background(self.roi) if background is None else background
        h, w = self.roi.shape
        cols, rows = np.meshgrid(np.arange(w) + self.corner[0], np.arange(h) + self.corner[1])
        self.X, self.Y = cols + 1., rows + 1.                    # LaueTools pixel coordinates
        q_lab = detector.q_from_pixels(self.X.ravel(), self.Y.ravel())
        q_c = q_lab @ np.linalg.inv(self.UB).T
        q_c /= np.linalg.norm(q_c, axis=1)[:, None]
        if np.nanmean(q_c @ self.G) < 0:                        # orientation of G as the measured normals
            self.G = -self.G
        cr = np.cross(self.G, q_c)
        s = np.linalg.norm(cr, axis=1)
        ang = np.arctan2(s, q_c @ self.G)
        self.omega_perp = (cr / np.where(s > 0, s, 1)[:, None] * ang[:, None]).reshape(h, w, 3)   # rad
        # basis of the plane perpendicular to G (for 2D views)
        e1 = np.cross(self.G, [0., 0., 1.] if abs(self.G[2]) < 0.9 else [1., 0., 0.])
        self.e1 = e1 / np.linalg.norm(e1)
        self.e2 = np.cross(self.G, self.e1)

    @property
    def net(self):
        """intensity of the spot ROI minus the background, 0 on invalid pixels"""
        return np.where(self.valid, self.roi - self.background, 0.)

    def noise(self):
        """estimated noise (counts) per pixel: square root of the background (Poisson), at least 1"""
        return np.sqrt(np.maximum(self.background, 1.))

    def signal_mask(self, n_sigma=4., min_size=3, dilate=1, smooth_px=1.5, min_component=0.03):
        """pixels of the spot: smoothed net > n_sigma x smoothed noise (weak streaks), small blobs removed, dilated
        (the smoothing, gaussian of rms smooth_px, divides the noise of independent pixels by 2 sqrt(pi) smooth_px);
        connected components with less than min_component of the net signal of all the components are removed
        (noise blobs)"""
        if smooth_px:
            net = ndimage.gaussian_filter(self.net, smooth_px)
            noise = self.noise() / (2 * np.sqrt(np.pi) * smooth_px)
        else:
            net, noise = self.net, self.noise()
        m = (net > n_sigma * noise) & self.valid
        lab, nb = ndimage.label(m)
        if nb:
            sizes = ndimage.sum(m, lab, range(1, nb + 1))
            sig = ndimage.sum(np.clip(net, 0, None), lab, range(1, nb + 1))
            ok = (sizes >= min_size) & (sig >= min_component * sig[sizes >= min_size].sum())
            m = np.isin(lab, 1 + np.flatnonzero(ok))
        if dilate:
            m = ndimage.binary_dilation(m, iterations=dilate) & self.valid
        return m

    def snr(self, n_sigma=4.):
        """signal-to-noise ratio: net intensity of the spot pixels (signal_mask()) / square root of their background"""
        m = self.signal_mask(n_sigma)
        return float(self.net[m].sum() / np.sqrt(max(self.background[m].sum(), 1.))) if m.any() else 0.


def estimate_background(roi, size=31, percentile=50, smooth=3.):
    """smooth background of a region (median filter: unbiased for the noise, robust to thin streaks occupying less
    than half of the window; a lower percentile is biased low and leaves a positive halo; NaN pixels ignored)"""
    a = np.where(np.isfinite(roi), roi, np.nanmedian(roi))
    b = ndimage.percentile_filter(a, percentile, size=size, mode='nearest')
    return ndimage.gaussian_filter(b, smooth, mode='nearest')


def extract_spots(image, UB, B0, key_material, detector, half_width=80, emin=5., emax=27., hkl_list=None,
                  nb_spots=12, other_UBs=(), isolation=0.8, n_sigma=4., min_snr=10., max_invalid=0.2, verbose=True):
    """regions of interest of the spots of the orientation UB in an image, sorted by decreasing signal

    :param half_width: pixels: half width of the square region centred on the predicted position (the whole
        streak / archipelago must be inside)
    :param hkl_list: spots to use (list of hkl); None: the nb_spots best isolated spots with signal
    :param other_UBs: orientation matrices of other grains (their spots must not be in the regions)
    :param isolation: no other predicted spot closer than isolation x half_width (Chebyshev distance)
    :param min_snr: minimum signal / noise of a spot (net counts / sqrt(background counts) in the spot pixels)
    :param max_invalid: maximum fraction of invalid pixels (detector gaps) in a region
    """
    hkl, X, Y, E = simulate_spots(UB, key_material, detector, emin, emax)
    others = [np.column_stack(simulate_spots(U, key_material, detector, emin, emax)[1:3]) for U in other_UBs]
    allxy = np.concatenate([np.column_stack([X, Y])] + others) if others else np.column_stack([X, Y])
    h, w = image.shape
    if hkl_list is not None:
        keep = [int(np.flatnonzero(np.all(hkl == np.asarray(k), axis=1))[0]) for k in hkl_list]
    else:
        keep = range(len(hkl))
    spots, rejected = [], []
    for i in keep:
        c0, r0 = int(round(X[i] - 1)) - half_width, int(round(Y[i] - 1)) - half_width
        if c0 < 0 or r0 < 0 or c0 + 2 * half_width + 1 > w or r0 + 2 * half_width + 1 > h:
            rejected.append((tuple(hkl[i]), 'region out of the detector')); continue
        d = np.max(np.abs(allxy - [X[i], Y[i]]), axis=1)
        if hkl_list is None and np.sum(d < isolation * half_width) > 1:
            rejected.append((tuple(hkl[i]), 'not isolated')); continue
        roi = image[r0:r0 + 2 * half_width + 1, c0:c0 + 2 * half_width + 1]
        if np.mean(~np.isfinite(roi)) > max_invalid:
            rejected.append((tuple(hkl[i]), 'detector gap')); continue
        s = Spot(hkl[i], roi, (c0, r0), B0, UB, detector, X[i], Y[i], E[i])
        snr = s.snr(n_sigma)
        if hkl_list is None and snr < min_snr:
            rejected.append((tuple(hkl[i]), f'weak (snr {snr:.0f})')); continue
        s.snr_value = snr
        spots.append(s)
    spots.sort(key=lambda s: -s.net[s.signal_mask(n_sigma)].sum())
    if hkl_list is None:
        sel = diverse_subset([s.G for s in spots], nb_spots)
        spots = [spots[i] for i in sel]
    if verbose:
        print(f'{len(hkl)} simulated spots, {len(spots)} selected:',
              ', '.join(f'{tuple(s.hkl.tolist())} (snr {s.snr_value:.0f})' for s in spots))
    return spots


def visibility_tensor(Gs):
    """sum_j (I - G_j G_j^T) / n: d^T V d = mean visibility (0-1) of a rotation about d by the spots G_j"""
    Gs = np.asarray(Gs, float)
    Gs = Gs / np.linalg.norm(Gs, axis=1)[:, None]
    return np.eye(3) - Gs.T @ Gs / len(Gs)


def nb_seeing(axis, Gs, min_sin=0.5):
    """number of spots that see a rotation about axis well (|axis x G| > min_sin)"""
    Gs = np.asarray(Gs, float)
    Gs = Gs / np.linalg.norm(Gs, axis=1)[:, None]
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    return int(np.sum(np.linalg.norm(np.cross(Gs, a), axis=1) > min_sin))


def visibility(axis, Gs):
    """mean visibility (0: invisible to all the spots (axis // G), 1: axis perpendicular to all the G) of a rotation
    about axis; a low value means that the tomography is poorly constrained along this direction (artifacts)"""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    return float(a @ visibility_tensor(Gs) @ a)


def diverse_subset(Gs, n, pool_factor=3):
    """indices of n vectors (sorted by priority) such that all the rotation components are visible: among the
    pool_factor x n first ones, greedy maximisation of the smallest eigenvalue of the visibility tensor"""
    Gs = np.asarray(Gs, float)
    pool = list(range(min(len(Gs), pool_factor * n)))
    chosen = [pool.pop(0)] if pool else []
    while pool and len(chosen) < n:
        best = max(pool, key=lambda i: (np.linalg.eigvalsh(visibility_tensor(Gs[chosen + [i]]))[0], -i))
        chosen.append(best); pool.remove(best)
    return sorted(chosen)


# ====================================================================================================================
# fast method: moments
# ====================================================================================================================
def _sym6(e_a, e_b):
    """coefficients of the 6 components (xx, yy, zz, xy, xz, yz) of a symmetric S in e_a^T S e_b"""
    return np.array([e_a[0] * e_b[0], e_a[1] * e_b[1], e_a[2] * e_b[2], e_a[0] * e_b[1] + e_a[1] * e_b[0],
                     e_a[0] * e_b[2] + e_a[2] * e_b[0], e_a[1] * e_b[2] + e_a[2] * e_b[1]])


def _unsym6(s):
    return np.array([[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]])


def rotation_moments(spots, slip=None, n_sigma=4., instrument_deg=None, psf_px=1.0):
    """mean lattice rotation and rotation covariance tensor from the 2D moments of the spots (fast)

    :param slip: dict of slip_systems() (optional): non-negative decomposition S = sum w_k r_k r_k^T + w_0 I
    :param instrument_deg: rms (deg) of the instrumental spot size on q (subtracted, isotropic in the plane of each
        spot); None: psf_px pixels (pixel / (2 distance)). Note: an isotropic term cannot be fitted together with S
        (P (S + c I) P = P S P + c P): measure it on a perfect spot if needed
    :return: dict: omega_mean (deg, crystal frame), S (deg^2), principal axes (columns) and rms angles (deg),
        anisotropy, slip weights (deg^2) and fractions
    """
    det = spots[0].detector
    if instrument_deg is None:
        instrument_deg = psf_px * np.degrees(det.pixelsize / det.calib[0]) / 2
    A_mean, b_mean, rows, rhs, wts = np.zeros((3, 3)), np.zeros(3), [], [], []
    for s in spots:
        m = s.signal_mask(n_sigma)
        w = np.clip(s.net, 0, None) * m
        if w.sum() <= 0:
            continue
        om = s.omega_perp[m] / DEG                                   # deg
        wn = w[m] / w[m].sum()
        mu = wn @ om
        P = np.eye(3) - np.outer(s.G, s.G)
        A_mean += P; b_mean += mu
        d = om - mu
        C = (wn[:, None] * d).T @ d
        for ea, eb in ((s.e1, s.e1), (s.e2, s.e2), (s.e1, s.e2)):
            rows.append(_sym6(ea, eb))
            rhs.append(ea @ C @ eb - instrument_deg ** 2 * float(ea @ eb))
            wts.append(np.sqrt(w.sum()))
    if len(rows) < 6:
        raise ValueError('not enough spots with signal (at least 2 spots of different G)')
    omega_mean = np.linalg.lstsq(A_mean, b_mean, rcond=None)[0]
    M, r, wt = np.array(rows), np.array(rhs), np.array(wts) / np.max(wts)
    sol = np.linalg.lstsq(M * wt[:, None], r * wt, rcond=None)[0]
    S = _unsym6(sol[:6])
    evals, evecs = np.linalg.eigh(S)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    out = {'omega_mean_deg': omega_mean, 'S_deg2': S, 'rms_deg': np.sqrt(np.clip(evals, 0, None)),
           'axes': evecs, 'instrument_deg': instrument_deg,
           'anisotropy': (evals[0] - evals[1]) / max(evals[0], 1e-12), 'nb_spots': len(rows) // 3}
    if slip is not None:
        R = np.array([_sym6(a, a) * [1, 1, 1, 0.5, 0.5, 0.5] for a in slip['axes']])   # vec(r r^T)
        D = np.vstack([R, [1, 1, 1, 0, 0, 0]]).T                       # + isotropic
        target = np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]])
        wk, res = optimize.nnls(D, target)
        out['slip_weights_deg2'] = wk[:-1]
        out['slip_isotropic_deg2'] = wk[-1]
        out['slip_fractions'] = wk[:-1] / max(wk.sum(), 1e-12)
        out['slip_residual'] = res / max(np.linalg.norm(target), 1e-12)
    return out


def print_moments(res, B0, slip=None, nb=4):
    """print the result of the moment analysis of the spot shapes: mean lattice rotation, instrumental width,
    rms spreads along the principal axes (as [uvw] of the crystal, cell B0) and, with slip, the fractions of the slip
    systems"""
    om = res['omega_mean_deg']
    print(f"mean lattice rotation (crystal frame): {np.round(om, 3).tolist()} deg, |omega| = {np.linalg.norm(om):.3f} deg"
          f" ({res['nb_spots']} spots)")
    print(f"instrumental rms (subtracted) {res['instrument_deg']:.3f} deg; rotation spread rms along the principal axes "
          f"{np.round(res['rms_deg'], 3).tolist()} deg, anisotropy {res['anisotropy']:.2f}")
    for k in range(3):
        uvw, _ = axis_to_uvw(res['axes'][:, k], B0)
        print(f"   principal axis {k}: [uvw] {np.round(uvw, 2).tolist()}  rms {res['rms_deg'][k]:.3f} deg")
    if slip is not None and 'slip_fractions' in res:
        order = np.argsort(-res['slip_fractions'])[:nb]
        print('slip decomposition of the covariance (non-negative, not unique with 2nd moments only): '
              + ', '.join(f"{slip['labels'][k]} {100 * res['slip_fractions'][k]:.0f}%" for k in order)
              + f", isotropic {100 * res['slip_isotropic_deg2'] / max(res['slip_weights_deg2'].sum() + res['slip_isotropic_deg2'], 1e-12):.0f}%")


# ====================================================================================================================
# tomography of the rotation density
# ====================================================================================================================
class RotationTomography:
    r"""density :math:`\rho(\boldsymbol\omega)` of the lattice rotations (3D grid, crystal frame) from the pixel counts
    of several spots: Poisson maximum likelihood (MLEM), counts = s_j PSF * (projection of rho) + background

    :param spots: list of Spot (same UB)
    :param step_deg: voxel size (deg); None: 2 x the rotation of q per pixel (pixel / 2 distance)
    :param half_width_deg: half width of the grid around center_deg; None: from the extent of the spots
    :param center_deg: centre of the grid (rotation vector, deg); None: mean rotation (moments)
    :param psf_px: rms of the instrumental spot (pixels, gaussian): beam convergence, pixel, detector
    :param support_n_sigma: voxels kept if they project on signal pixels of at least (nb spots - support_misses) spots
    :param support_misses: None: 0 with less than 6 spots, 1 with 6-7, 2 with 8 or more (a spot partly hidden by
        a neighbour, or slightly inconsistent: strain, calibration); projections on invalid pixels (gaps) count as
        compatible
    """

    def __init__(self, spots, step_deg=None, half_width_deg=None, center_deg=None, psf_px=1.0, support_n_sigma=3.,
                 support_misses=None, max_voxels=200000, verbose=True):
        self.spots, self.psf_px = spots, psf_px
        det = spots[0].detector
        if step_deg is None:
            step_deg = 2 * np.degrees(det.pixelsize / det.calib[0]) / 2     # 2 x (angle of q per pixel)
        self.step = step_deg
        masks = [s.signal_mask(support_n_sigma, dilate=3, min_size=8) for s in spots]
        if support_misses is None:
            support_misses = 0 if len(spots) < 6 else (1 if len(spots) < 8 else 2)
        if center_deg is None:
            center_deg = rotation_moments(spots, n_sigma=support_n_sigma)['omega_mean_deg']
        self.center = np.asarray(center_deg, dtype=float)
        if half_width_deg is None:
            ext = []
            for s, m in zip(spots, masks):
                if m.any():
                    dist = np.linalg.norm(s.omega_perp[m] / DEG - (self.center - (self.center @ s.G) * s.G), axis=1)
                    wgt = np.clip(s.net[m], 0, None) + 1e-9
                    o = np.argsort(dist)
                    ext.append(dist[o][np.searchsorted(np.cumsum(wgt[o]) / wgt.sum(), 0.99)])
            half_width_deg = 1.15 * max(ext) + 3 * step_deg
        self.half_width = half_width_deg
        n = int(np.ceil(half_width_deg / step_deg))
        t = np.arange(-n, n + 1) * step_deg
        self.axis_values = t
        self.shape = (len(t),) * 3
        grid = np.stack(np.meshgrid(t, t, t, indexing='ij'), -1).reshape(-1, 3) + self.center
        # support: linear projection (fast) of all the voxels, kept if on the signal of most spots
        hits = np.zeros(len(grid), np.int16)
        lin = []
        for s, m in zip(spots, masks):
            P = np.stack([s.e1, s.e2])                                        # (2, 3) plane basis
            om2 = s.omega_perp.reshape(-1, 3) @ P.T / DEG                     # 2D coordinates (deg) of the pixels
            # affine pixel <- (u, v) fit on the region
            A = np.column_stack([om2, np.ones(len(om2))])
            coef = np.linalg.lstsq(A, np.column_stack([s.X.ravel(), s.Y.ravel()]), rcond=None)[0]
            lin.append((P, coef))
            uv = grid @ P.T
            xy = np.column_stack([uv, np.ones(len(uv))]) @ coef
            c = np.round(xy[:, 0] - 1 - s.corner[0]).astype(int)
            r = np.round(xy[:, 1] - 1 - s.corner[1]).astype(int)
            inside = (c >= 0) & (r >= 0) & (c < m.shape[1]) & (r < m.shape[0])
            hit = np.zeros(len(grid), bool)                 # outside the region: miss; invalid pixel (gap): unknown
            hit[inside] = m[r[inside], c[inside]] | ~s.valid[r[inside], c[inside]]
            hits += hit
        need = max(len(spots) - support_misses, 2)
        keep = hits >= need
        if keep.sum() > max_voxels:
            order = np.argsort(-hits)
            keep = np.zeros(len(grid), bool)
            keep[order[:max_voxels]] = True
        self.index = np.flatnonzero(keep)
        self.omega = grid[keep]                                                # (nv, 3) deg
        # exact projection of the kept voxels on each detector region
        self.proj = []
        for s in spots:
            q_c = rotate(s.G, self.omega * DEG)
            q_lab = q_c @ s.UB.T
            q_lab /= np.linalg.norm(q_lab, axis=1)[:, None]
            X, Y = det.pixels_from_q(q_lab)
            self.proj.append((X - 1 - s.corner[0], Y - 1 - s.corner[1]))      # fractional array coordinates
        self.rho = np.full(len(self.omega), 1. / len(self.omega))
        self.scale = np.array([max(s.net[s.signal_mask(support_n_sigma)].sum(), 1.) for s in spots])
        if verbose:
            print(f'rotation grid: step {step_deg:.3f} deg, half width {half_width_deg:.2f} deg ({len(t)}^3 voxels), '
                  f'{len(self.omega)} voxels in the support ({need} of {len(spots)} spots)')

    # --- splatting (bilinear) and its adjoint -------------------------------------------------------------------
    def _splat(self, j, values):
        x, y = self.proj[j]
        shape = self.spots[j].roi.shape
        img = np.zeros(shape)
        ok = np.isfinite(x) & (x >= 0) & (y >= 0) & (x < shape[1] - 1) & (y < shape[0] - 1)
        x0, y0 = np.floor(x[ok]).astype(int), np.floor(y[ok]).astype(int)
        fx, fy, v = x[ok] - x0, y[ok] - y0, values[ok]
        for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            np.add.at(img, (y0 + dy, x0 + dx), v * wgt)
        return ndimage.gaussian_filter(img, self.psf_px, mode='constant') if self.psf_px > 0 else img

    def _sample(self, j, img):
        if self.psf_px > 0:
            img = ndimage.gaussian_filter(img, self.psf_px, mode='constant')
        x, y = self.proj[j]
        shape = img.shape
        out = np.zeros(len(x))
        ok = np.isfinite(x) & (x >= 0) & (y >= 0) & (x < shape[1] - 1) & (y < shape[0] - 1)
        x0, y0 = np.floor(x[ok]).astype(int), np.floor(y[ok]).astype(int)
        fx, fy = x[ok] - x0, y[ok] - y0
        out[ok] = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
                   + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
        return out

    def model(self, j, rho=None):
        """expected counts of spot j"""
        rho = self.rho if rho is None else rho
        return self.scale[j] * self._splat(j, rho) + self.spots[j].background

    def loglik(self):
        """Poisson log-likelihood of the measured counts of all the spots given the current rotation density"""
        L = 0.
        for j, s in enumerate(self.spots):
            mu = np.maximum(self.model(j), 1e-9)
            L += np.sum((s.counts * np.log(mu) - mu)[s.valid])
        return L

    def run(self, n_iter=150, update_scale=True, verbose=True):
        """MLEM iterations (rho >= 0, sum 1) with update of the spot scales"""
        sv = [self._sample(j, s.valid.astype(float)) for j, s in enumerate(self.spots)]   # per-spot sensitivity
        for it in range(n_iter):
            sens = sum(self.scale[j] * sv[j] for j in range(len(self.spots)))
            sens = np.maximum(sens, 1e-12 * sens.max())
            back = np.zeros(len(self.rho))
            for j, s in enumerate(self.spots):
                proj = self._splat(j, self.rho)
                mu = np.maximum(self.scale[j] * proj + s.background, 1e-9)
                ratio = np.where(s.valid, s.counts / mu, 0.)
                back += self.scale[j] * self._sample(j, ratio)
                if update_scale:
                    num = np.sum((proj * ratio)[s.valid])
                    den = np.sum(proj[s.valid])
                    if den > 0:
                        self.scale[j] *= num / den
            self.rho *= back / sens
            tot = self.rho.sum()
            self.rho /= tot
            self.scale *= tot
            if verbose and (it % 50 == 0 or it == n_iter - 1):
                print(f'  MLEM iteration {it:4d}  log-likelihood {self.loglik():.6g}')
        return self

    def density_grid(self, smooth=0.):
        """rho on the full 3D grid (indices i, j, k along crystal x, y, z)"""
        g = np.zeros(np.prod(self.shape))
        g[self.index] = self.rho
        g = g.reshape(self.shape)
        return ndimage.gaussian_filter(g, smooth) if smooth else g


# ====================================================================================================================
# analysis of the density: islands, misorientations, rotation axes, slip systems
# ====================================================================================================================
def fibonacci_hemisphere(n):
    """n unit vectors quasi uniform on the hemisphere z >= 0"""
    i = np.arange(n) + 0.5
    z = 1 - i / n
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def line_pursuit(tomo, directions=None, n_dirs=1500, smooth=1.0, min_fraction=0.05, max_lines=6, bin_factor=1.5,
                 min_elongation=2., reuse=0.3, refine=True, merge_deg=10., max_points=20000):
    r"""rotation axes as lines of the rotation density (greedy 3D Hough transform): continuous ridges (bending about a
    fixed axis) and aligned islands (archipelago of subgrains misoriented about the same axis)

    For each direction r (hemisphere grid, or the given directions, e.g. the slip axes), rho is projected along r on
    the plane perpendicular to r (bins of bin_factor x step, 3 x 3 smoothing): a line parallel to r becomes one bin.
    The line of largest mass is kept: direction refined by the principal axis of its points (refine, free directions
    only), points within a tube of radius max(2 bins, 2.5 x rms thickness); it is accepted if its length (5-95 %)
    is at least min_elongation x its width (3.3 x rms thickness: a compact island is not a rotation axis). The weight
    of its points is multiplied by reuse (junctions: a V of 2 segments from a common origin), and the search is
    repeated until the mass of the line < min_fraction. Lines within merge_deg of a previous one are merged.
    The fractions count each point once (first line that contains it): they add up to <= 1.
    Discrete islands (archipelagos) are better described by the minimum spanning tree of analyse_density().

    :return: list of dicts: axis (unit, crystal frame), index (in directions), fraction (of the total mass),
        extent_deg (5-95 % of the positions along the line), width_deg (rms), point (deg), profile (positions, weights)
    """
    g = tomo.density_grid(smooth)
    t = tomo.axis_values
    coords = np.stack(np.meshgrid(t, t, t, indexing='ij'), -1).reshape(-1, 3) + tomo.center
    w = g.ravel()
    keep = np.flatnonzero(w > 1e-2 * w.max())
    if len(keep) > max_points:                                          # the heaviest points only (memory, speed)
        keep = keep[np.argsort(-w[keep])[:max_points]]
    P, w = coords[keep], w[keep] / w[keep].sum()
    b = bin_factor * tomo.step
    D = fibonacci_hemisphere(n_dirs) if directions is None else np.asarray(directions, float)
    D = D / np.linalg.norm(D, axis=1)[:, None]
    E1 = np.cross(D, np.where(np.abs(D[:, 2:3]) < 0.9, [[0., 0., 1.]], [[1., 0., 0.]]))
    E1 /= np.linalg.norm(E1, axis=1)[:, None]
    E2 = np.cross(D, E1)
    U = np.floor(P @ E1.T / b).astype(np.int32)                       # (npts, ndirs) bins
    V = np.floor(P @ E2.T / b).astype(np.int32)
    U -= U.min(0); V -= V.min(0)
    nU, nV = U.max(0) + 1, V.max(0) + 1
    lines, wr = [], w.copy()
    assigned = np.zeros(len(w), bool)
    for _ in range(3 * max_lines):
        best = (-1., None, None)
        for d in range(len(D)):
            m = np.bincount(U[:, d] * nV[d] + V[:, d], weights=wr, minlength=nU[d] * nV[d]).reshape(nU[d], nV[d])
            m = ndimage.uniform_filter(m, 3, mode='constant') * 9
            k = int(np.argmax(m))
            if m.flat[k] > best[0]:
                best = (m.flat[k], d, k)
        mass, d, k = best
        if d is None or mass < min_fraction:
            break
        u0, v0 = divmod(k, nV[d])
        seed = (np.abs(U[:, d] - u0) <= 1) & (np.abs(V[:, d] - v0) <= 1) & (wr > 0)
        axis = D[d]
        for _it in range(2):                                         # tube around the line, refined direction
            ws = wr[seed]
            mu = (ws / ws.sum()) @ P[seed]
            if refine and directions is None:
                dd = P[seed] - mu
                axis = np.linalg.eigh((ws[:, None] * dd).T @ dd)[1][:, -1]
                axis = axis if axis[2] >= 0 else -axis
            dperp = np.linalg.norm(np.cross(P[seed] - mu, axis), axis=1)
            thick = np.sqrt((ws @ dperp ** 2) / ws.sum())
            tube = max(2 * b, 2.5 * thick)
            seed = (np.linalg.norm(np.cross(P - mu, axis), axis=1) <= tube) & (wr > 0)
        wm = wr[seed]
        pos = P[seed] @ axis
        o = np.argsort(pos)
        cw = np.cumsum(wm[o]) / wm.sum()
        ext = pos[o][min(np.searchsorted(cw, 0.95), len(o) - 1)] - pos[o][np.searchsorted(cw, 0.05)]
        dperp = np.linalg.norm(np.cross(P[seed] - mu, axis), axis=1)
        width = np.sqrt((wm @ dperp ** 2) / wm.sum())
        wr[seed] *= reuse
        new = float(w[seed & ~assigned].sum())
        if ext < min_elongation * max(3.3 * width, 2 * b) or new < min_fraction:
            continue                                                 # compact island or already explained
        assigned |= seed
        same = [l for l in lines if abs(l['axis'] @ axis) > np.cos(np.radians(merge_deg))]
        if same:
            same[0]['fraction'] += new
            continue
        lines.append({'axis': axis, 'index': d, 'fraction': new, 'extent_deg': float(ext),
                      'width_deg': float(width), 'point': mu, 'profile': (pos[o], wm[o])})
        if len(lines) == max_lines:
            break
    return lines


def analyse_density(tomo, slip=None, threshold=0.05, smooth=1.0, core_deg=None, n_dirs=2000, kernel_deg=4.,
                    min_peak=0.2, min_separation_deg=15., slip_tolerance_deg=8., min_island=0.03):
    r"""islands, misorientation-axis distribution, rotation axes and slip system scores of a RotationTomography

    - islands: connected components of the smoothed density above threshold x max (26-connectivity): mass fraction,
      centroid (rotation vector, deg), rms extents and elongation axis
    - misorientation distribution M(d) = autocorrelation of rho (all the pairs of volume elements); the core
      |d| < core_deg (resolution) is excluded; axis distribution A(r) = weight of M along +-r (smoothed on the
      sphere with kernel_deg); its peaks are the rotation axes (ridges and islands alike)
    - slip: enrichment of the misorientation weight within slip_tolerance_deg of each slip axis, relative to an
      isotropic distribution (1: random, >> 1: active)
    """
    g = tomo.density_grid(smooth)
    step = tomo.step
    t = tomo.axis_values
    out = {'step_deg': step}
    # --- islands
    lab, nb = ndimage.label(g > threshold * g.max(), structure=np.ones((3, 3, 3)))
    islands = []
    coords = np.stack(np.meshgrid(t, t, t, indexing='ij'), -1) + tomo.center
    tot = g.sum()
    for k in range(1, nb + 1):
        m = lab == k
        w = g[m]
        if w.sum() < min_island * tot:
            continue
        c = coords[m]
        mu = (w / w.sum()) @ c
        d = c - mu
        C = (w[:, None] * d).T @ d / w.sum()
        ev, evec = np.linalg.eigh(C)
        islands.append({'fraction': float(w.sum() / tot), 'centroid_deg': mu, 'rms_deg': np.sqrt(np.clip(ev[::-1], 0, None)),
                        'elongation_axis': evec[:, -1], 'peak': float(w.max())})
    islands.sort(key=lambda d: -d['fraction'])
    out['islands'] = islands
    # misorientations between islands
    pairs = []
    for a in range(len(islands)):
        for b in range(a + 1, len(islands)):
            d = islands[b]['centroid_deg'] - islands[a]['centroid_deg']
            ang = np.linalg.norm(d)
            pairs.append({'islands': (a, b), 'angle_deg': float(ang), 'axis': d / max(ang, 1e-12),
                          'weight': min(islands[a]['fraction'], islands[b]['fraction'])})
    out['pairs'] = pairs
    # elementary misorientations of an archipelago: minimum spanning tree of the islands (rotation space)
    edges = []
    if len(islands) > 1:
        from scipy.sparse.csgraph import minimum_spanning_tree
        c = np.array([d['centroid_deg'] for d in islands])
        dist = np.linalg.norm(c[:, None] - c[None], axis=-1)
        mst = minimum_spanning_tree(dist).tocoo()
        for a, b_ in zip(mst.row, mst.col):
            a, b_ = sorted((int(a), int(b_)))
            p = next(p for p in pairs if p['islands'] == (a, b_))
            edges.append(p)
    out['tree_edges'] = sorted(edges, key=lambda p: -p['weight'])
    # --- misorientation distribution (autocorrelation, FFT with zero padding)
    G = np.fft.rfftn(g, s=[2 * n for n in g.shape])
    ac = np.fft.irfftn(G * np.conj(G), s=[2 * n for n in g.shape])
    ac = np.fft.fftshift(ac)
    n = g.shape[0]
    if core_deg is None:
        core_deg = 3 * step + 2 * tomo.psf_px * np.degrees(tomo.spots[0].detector.pixelsize / tomo.spots[0].detector.calib[0]) / 2
    idx = np.nonzero(ac > 1e-5 * ac.max())                          # significant lags only
    L = (np.stack(idx, -1) - n) * step
    r_all = np.linalg.norm(L, axis=1)
    sel = r_all > core_deg
    L, r_sel, wts = L[sel], r_all[sel], ac[idx][sel] * r_all[sel]    # x lag length: directions of long lags are
    #                                                                   less blurred by the width of the structures
    dirs = L / r_sel[:, None]
    dirs[dirs[:, 2] < 0] *= -1
    H = fibonacci_hemisphere(n_dirs)
    # smoothed axis distribution: sum over lags of w * exp(-angle^2 / 2 kernel^2) (axial: |cos|)
    from scipy.spatial import cKDTree
    tree = cKDTree(np.vstack([H, -H]))
    _, nearest = tree.query(dirs)
    nearest = nearest % n_dirs
    hist = np.bincount(nearest, weights=wts, minlength=n_dirs)
    cosk = np.cos(np.radians(3 * kernel_deg))
    A = np.zeros(n_dirs)
    HH = H @ H.T
    K = np.exp(-np.degrees(np.arccos(np.clip(np.abs(HH), -1, 1))) ** 2 / (2 * kernel_deg ** 2)) * (np.abs(HH) > cosk)
    A = K @ hist
    A /= A.max() if A.max() > 0 else 1
    out['axis_distribution'] = (H, A)
    out['core_deg'] = core_deg
    # peaks (non-maximum suppression)
    peaks = []
    for i in np.argsort(-A):
        if A[i] < min_peak:
            break
        if all(np.degrees(np.arccos(min(abs(H[i] @ p['axis']), 1.))) > min_separation_deg for p in peaks):
            on = np.abs(dirs @ H[i]) > np.cos(np.radians(kernel_deg))
            ang = r_sel[on]
            ext = np.percentile(ang, 95) if on.any() else 0.
            peaks.append({'axis': H[i], 'strength': float(A[i]), 'extent_deg': float(ext)})
    out['axes'] = peaks
    # lines (greedy Hough): general rotation axes; slip: same with the slip axes only
    out['lines'] = line_pursuit(tomo)
    Gs = [sp.G for sp in tomo.spots]
    for l in out['lines']:
        l['visibility'] = visibility(l['axis'], Gs)
        l['nb_spots_seeing'] = nb_seeing(l['axis'], Gs)
    if slip is not None:
        out['slip_lines'] = line_pursuit(tomo, directions=slip['axes'], max_lines=len(slip['axes']))
        frac = np.zeros(len(slip['axes']))
        for l in out['slip_lines']:
            frac[l['index']] += l['fraction']
        out['slip_line_fraction'] = frac
        for l in out['lines']:
            angs = np.degrees(np.arccos(np.clip(np.abs(slip['axes'] @ l['axis']), 0, 1)))
            l['nearest_slip'], l['slip_angle_deg'] = int(np.argmin(angs)), float(angs.min())
    # slip systems
    if slip is not None:
        cos_t = np.cos(np.radians(slip_tolerance_deg))
        frac_random = 1 - cos_t                                     # solid angle of a double cone / 2 pi... per hemisphere
        total = wts.sum()
        enrich = np.array([wts[np.abs(dirs @ a) > cos_t].sum() / total / frac_random for a in slip['axes']])
        out['slip_enrichment'] = enrich
        out['slip_fraction'] = enrich * frac_random
        for p in peaks:
            angs = np.degrees(np.arccos(np.clip(np.abs(slip['axes'] @ p['axis']), 0, 1)))
            p['nearest_slip'] = int(np.argmin(angs))
            p['slip_angle_deg'] = float(angs.min())
        for p in pairs:                       # (the tree edges are items of pairs)
            angs = np.degrees(np.arccos(np.clip(np.abs(slip['axes'] @ p['axis']), 0, 1)))
            p['nearest_slip'], p['slip_angle_deg'] = int(np.argmin(angs)), float(angs.min())
        for isl in islands:
            angs = np.degrees(np.arccos(np.clip(np.abs(slip['axes'] @ isl['elongation_axis']), 0, 1)))
            isl['nearest_slip'], isl['slip_angle_deg'] = int(np.argmin(angs)), float(angs.min())
    return out


LOW_INDEX_FAMILIES = ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 1, 2), (1, 2, 0), (1, 2, 3))


def nearest_directions(axis, B0, families=LOW_INDEX_FAMILIES, kind=None, rules=('n_x_b', 'n', 'b')):
    """nearest low-index direction [uvw] and nearest slip axis for each axis rule (n x b, n, b) of an axis
    (cartesian crystal frame): list of (label, angle deg)"""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    out = []
    best = (None, 180.)
    for f in families:
        for v in _family(f):
            d = np.asarray(v, float) @ np.linalg.inv(B0)
            ang = np.degrees(np.arccos(min(abs(a @ d) / np.linalg.norm(d), 1.)))
            if ang < best[1]:
                best = (v, ang)
    out.append(('[%s]' % ' '.join(str(x) for x in best[0]), best[1]))
    if kind is not None:
        for r in rules:
            sl = slip_systems(kind, B0, r)
            angs = np.degrees(np.arccos(np.clip(np.abs(sl['axes'] @ a), 0, 1)))
            k = int(np.argmin(angs))
            out.append((f"{sl['labels'][k]} ({r})", float(angs[k])))
    return out


def slip_pairs(axis, slip, nb=3):
    """pairs of slip systems acting together whose combined rotation axis (a r_i + b r_j) is closest to axis:
    list of (i, j, angle to the plane (r_i, r_j) in deg, fraction of the rotation by system i, by system j)"""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    R = slip['axes']
    out = []
    for i in range(len(R)):
        for j in range(i + 1, len(R)):
            n = np.cross(R[i], R[j])
            if np.linalg.norm(n) < 1e-6:
                continue
            n /= np.linalg.norm(n)
            ang = np.degrees(np.arcsin(min(abs(a @ n), 1.)))
            p = a - (a @ n) * n                                   # projection on the plane, = x r_i + y r_j
            x, y = np.linalg.lstsq(np.column_stack([R[i], R[j]]), p, rcond=None)[0]
            f = np.abs([x, y]) / (abs(x) + abs(y))
            out.append((i, j, float(ang), float(f[0]), float(f[1])))
    out.sort(key=lambda t: t[2])
    return out[:nb]


def print_analysis(res, B0, slip=None, max_islands=6, max_pairs=8):
    """print the islands of the rotation density (fraction, centroid, rms, elongation axis as [uvw], nearest slip
    system) and the elementary misorientations between islands (minimum spanning tree)"""
    fmt = lambda a: str(np.round(axis_to_uvw(a, B0)[0], 2).tolist())
    isl = res['islands']
    print(f"{len(isl)} island(s) in the rotation density:")
    for k, d in enumerate(isl[:max_islands]):
        print(f"  {k}: {100 * d['fraction']:5.1f} %  centroid {np.round(d['centroid_deg'], 3).tolist()} deg  "
              f"rms {np.round(d['rms_deg'], 3).tolist()} deg  elongation axis [uvw] {fmt(d['elongation_axis'])}"
              + (f"  ~ {slip['labels'][d['nearest_slip']]} ({d['slip_angle_deg']:.0f} deg)" if slip and 'nearest_slip' in d else ''))
    if res['tree_edges']:
        print('elementary misorientations between islands (minimum spanning tree in rotation space):')
        for p in res['tree_edges'][:max_pairs]:
            print(f"  {p['islands']}: {p['angle_deg']:.3f} deg about [uvw] {fmt(p['axis'])}"
                  + (f"  ~ {slip['labels'][p['nearest_slip']]} ({p['slip_angle_deg']:.0f} deg)" if slip else ''))
    print(f"rotation axes (peaks of the misorientation-axis distribution, core < {res['core_deg']:.2f} deg excluded):")
    for p in res['axes']:
        print(f"  [uvw] {fmt(p['axis'])}  strength {p['strength']:.2f}  extent (95 %) {p['extent_deg']:.2f} deg"
              + (f"  ~ {slip['labels'][p['nearest_slip']]} ({p['slip_angle_deg']:.0f} deg)" if slip else ''))
    print('rotation axes (lines of the rotation density, greedy Hough; fraction of the intensity on the line):')
    for l in res['lines']:
        flag = '  SEEN BY < 3 SPOTS (artifact?)' if l.get('nb_spots_seeing', 3) < 3 else ''
        print(f"  [uvw] {fmt(l['axis'])}  {100 * l['fraction']:.0f} %  extent (5-95 %) {l['extent_deg']:.2f} deg"
              f"  seen by {l.get('nb_spots_seeing', -1)} spots{flag}"
              + (f"  ~ {slip['labels'][l['nearest_slip']]} ({l['slip_angle_deg']:.1f} deg)" if slip else ''))
        if slip is not None:
            print('      nearest: ' + ', '.join(f'{lab} {ang:.1f} deg' for lab, ang in
                                            nearest_directions(l['axis'], B0, kind=slip['kind'])))
            print('      2 slip systems together (axis in the plane of their axes): ' + ', '.join(
                f"{slip['labels'][i]} {100 * fi:.0f}% + {slip['labels'][j]} {100 * fj:.0f}% ({ang:.1f} deg)"
                for i, j, ang, fi, fj in slip_pairs(l['axis'], slip, 2)))
    if slip is not None:
        print('slip systems (lines along the slip axes only):')
        for l in res['slip_lines']:
            print(f"  {slip['labels'][l['index']]:>14s}  {100 * l['fraction']:.0f} %  extent {l['extent_deg']:.2f} deg")
        order = np.argsort(-res['slip_enrichment'])
        print('slip systems (enrichment of the misorientation axes, 1 = random):')
        print('  ' + ', '.join(f"{slip['labels'][k]} {res['slip_enrichment'][k]:.1f}" for k in order[:6]))


# ====================================================================================================================
# synthetic spots (tests)
# ====================================================================================================================
def omega_samples(kind, n, rng, **kw):
    """random rotation vectors (deg, crystal frame) of model microstructures

    - 'bent': rotation about kw['axis'] (unit, cartesian), angles uniform in [0, kw['amplitude']]
    - 'islands': kw['centres'] (k, 3) deg, kw['weights'], kw['spread'] (rms deg) (archipelago, subgrains)
    - 'mixed': list kw['parts'] of (kind, fraction, kwargs)
    plus an isotropic spread kw.get('blur', 0.) (rms deg)
    """
    if kind == 'bent':
        a = kw['amplitude']
        om = rng.uniform(min(0, a), max(0, a), n)[:, None] * np.asarray(kw['axis'], float)
    elif kind == 'islands':
        c = np.asarray(kw['centres'], float)
        w = np.asarray(kw.get('weights', np.ones(len(c))), float)
        k = rng.choice(len(c), n, p=w / w.sum())
        om = c[k] + kw.get('spread', 0.02) * rng.normal(size=(n, 3))
    elif kind == 'mixed':
        parts = kw['parts']
        f = np.array([p[1] for p in parts], float)
        ns = rng.multinomial(n, f / f.sum())
        om = np.concatenate([omega_samples(p[0], m, rng, **p[2]) for p, m in zip(parts, ns)])
    else:
        raise ValueError(kind)
    if kw.get('blur'):
        om = om + kw['blur'] * rng.normal(size=om.shape)
    return om


def axis_from_spec(spec, B0, slip=None, frame='uvw'):
    """unit rotation axis (cartesian crystal frame) from a text: 'sK' or 'K' (axis of slip system K of slip), or
    '1 1 -2' (direct-space [uvw] if frame == 'uvw', plane normal (hkl) if frame == 'hkl')"""
    t = str(spec).strip().lower().replace(',', ' ').replace('[', ' ').replace(']', ' ').replace('(', ' ').replace(')', ' ')
    w = t.split()
    if len(w) == 1:
        if slip is None:
            raise ValueError(f'axis {spec!r}: slip system index needs slip systems')
        return np.asarray(slip['axes'][int(w[0].lstrip('s'))], float)
    v = np.array([float(x) for x in w[:3]])
    B0 = np.asarray(B0, float)
    a = B0 @ v if frame == 'hkl' else np.linalg.inv(B0).T @ v
    return a / np.linalg.norm(a)


def omega_model(components, n, rng, B0, slip=None, blur=0.):
    """random rotation vectors (deg, crystal frame) of a microstructure defined by a list of components (dict):

    - 'type': 'bend' (rotations about the axis, angles uniform in [0, angle], from the 'from' point) or 'island'
      (subgrain at 'from' + angle x axis, gaussian spread 'spread' deg rms)
    - 'axis': text of axis_from_spec ('s3', '1 1 -2'), 'frame': 'uvw' or 'hkl', 'angle' (deg), 'weight' (fraction of the
      volume), 'from': index of an earlier island component (its centre), or None (origin, the reference orientation)
    - 'spread' (deg, islands)

    :return: (n, 3) rotation vectors (deg), list of the centres of the components (deg)
    """
    comps = list(components)
    if not comps:
        return blur * rng.normal(size=(n, 3)), []
    centres, parts = [], []
    for k, c in enumerate(comps):
        ax = axis_from_spec(c['axis'], B0, slip, c.get('frame', 'uvw'))
        f = c.get('from')
        origin = np.zeros(3) if f in (None, '', -1) else np.asarray(centres[int(f)], float)
        ang = float(c.get('angle', 0.))
        if c.get('type', 'island').startswith('bend'):
            centres.append(origin + ang * ax)
            parts.append(('bend', float(c.get('weight', 1.)), origin, ax, ang, 0.))
        else:
            centres.append(origin + ang * ax)
            parts.append(('island', float(c.get('weight', 1.)), origin + ang * ax, ax, ang, float(c.get('spread', 0.02))))
    w = np.array([p[1] for p in parts], float)
    ns = rng.multinomial(n, w / w.sum())
    out = []
    for p, m in zip(parts, ns):
        kind, _, o, ax, ang, sp = p
        if kind == 'bend':
            out.append(o + rng.uniform(min(0, ang), max(0, ang), m)[:, None] * ax)
        else:
            out.append(o + sp * rng.normal(size=(m, 3)))
    om = np.concatenate(out)
    if blur:
        om = om + blur * rng.normal(size=om.shape)
    return om, centres


def choose_hkl(UB, B0, key_material, detector, nb_spots=8, half_width=70, emin=5., emax=27., other_UBs=(),
               isolation=0.8):
    """hkl of nb_spots isolated simulated spots, inside the detector, chosen so that all the rotations are seen (no
    image needed: simulation)"""
    hkl, X, Y, E = simulate_spots(UB, key_material, detector, emin, emax)
    others = [np.column_stack(simulate_spots(U, key_material, detector, emin, emax)[1:3]) for U in other_UBs]
    allxy = np.concatenate([np.column_stack([X, Y])] + others) if others else np.column_stack([X, Y])
    w, h = detector.framedim[1], detector.framedim[0]
    ok = []
    for i in range(len(hkl)):
        c0, r0 = int(round(X[i] - 1)) - half_width, int(round(Y[i] - 1)) - half_width
        if c0 < 0 or r0 < 0 or c0 + 2 * half_width + 1 > w or r0 + 2 * half_width + 1 > h:
            continue
        if np.sum(np.max(np.abs(allxy - [X[i], Y[i]]), axis=1) < isolation * half_width) > 1:
            continue
        ok.append(i)
    ok.sort(key=lambda i: np.abs(hkl[i]).sum())        # low-index (bright) first
    Gs = [B0 @ hkl[i] / np.linalg.norm(B0 @ hkl[i]) for i in ok]
    return [hkl[ok[i]] for i in diverse_subset(Gs, nb_spots)] if ok else []


def plot_image(image, UB, key_material, detector, other_UBs=(), spots=None, emin=5., emax=27., fig=None,
               num='image', title=''):
    """image (log scale) with the simulated spots of UB (red circles), of other_UBs (squares) and the regions of the
    spots used (cyan squares)"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    fig, ax, show = _figure(fig, num, (8, 8))
    if image is not None:
        a = np.nan_to_num(np.asarray(image, float))
        vmin = max(np.median(a), 1)
        ax.imshow(a + 1, norm=LogNorm(vmin=vmin, vmax=max(np.percentile(a, 99.99), 2 * vmin)), cmap='gray_r',
                  interpolation='nearest')
    else:
        ax.set_xlim(0, detector.framedim[1]); ax.set_ylim(detector.framedim[0], 0)
    _, X, Y, _ = simulate_spots(UB, key_material, detector, emin, emax)
    ax.plot(X - 1, Y - 1, 'o', mfc='none', mec='r', ms=9, alpha=0.6, label='grain (simulated)')
    for U in other_UBs:
        _, Xo, Yo, _ = simulate_spots(U, key_material, detector, emin, emax)
        ax.plot(Xo - 1, Yo - 1, 's', mfc='none', mec='tab:green', ms=7, alpha=0.5, label='other grain')
    for s in spots or []:
        hh, ww = s.roi.shape
        ax.add_patch(Rectangle((s.corner[0] - 0.5, s.corner[1] - 0.5), ww, hh, fill=False, ec='c', lw=1))
        ax.text(s.corner[0], s.corner[1] - 4, str(tuple(s.hkl.tolist())), color='c', fontsize=7)
    h_, l_ = ax.get_legend_handles_labels()
    keep = {l: h for h, l in zip(h_, l_)}
    ax.legend(keep.values(), keep.keys(), fontsize=8, loc='upper right')
    ax.set_title(title, fontsize=9)
    if show:
        plt.show()
    return fig


def synthetic_spots(UB, B0, key_material, detector, omega_deg, hkl_list, rng, half_width=80, peak_counts=500.,
                    background=50., psf_px=1.2, convergence_mrad=(1., 0.4), weights=None):
    """Spot objects with simulated counts (exact projection of the rotation vectors omega_deg (n, 3), beam
    convergence, gaussian PSF, background, Poisson noise), centred on the predicted positions of hkl_list"""
    hkl, X, Y, E = simulate_spots(UB, key_material, detector)
    spots = []
    for h in hkl_list:
        i = int(np.flatnonzero(np.all(hkl == np.asarray(h), axis=1))[0])
        c0, r0 = int(round(X[i] - 1)) - half_width, int(round(Y[i] - 1)) - half_width
        G = B0 @ np.asarray(h, float)
        q = rotate(G / np.linalg.norm(G), np.asarray(omega_deg) * DEG) @ np.asarray(UB, float).T
        q /= np.linalg.norm(q, axis=1)[:, None]
        if any(convergence_mrad):        # incident direction in a top-hat: equivalent to a rotation of q about z, y
            n = len(q)
            ki = np.column_stack([np.ones(n), 1e-3 * convergence_mrad[0] * rng.uniform(-.5, .5, n),
                                  1e-3 * convergence_mrad[1] * rng.uniform(-.5, .5, n)])
            ki /= np.linalg.norm(ki, axis=1)[:, None]
            sin_t = -np.sum(ki * q, 1)
            kf = ki + 2 * sin_t[:, None] * q
            qq = kf - np.array([1., 0., 0.])
            q = qq / np.linalg.norm(qq, axis=1)[:, None]
        Xs, Ys = detector.pixels_from_q(q)
        size = 2 * half_width + 1
        img, _, _ = np.histogram2d(Ys - 1 - r0, Xs - 1 - c0, bins=size, range=((-.5, size - .5), (-.5, size - .5)),
                                   weights=weights)
        img = ndimage.gaussian_filter(img, psf_px)
        counts = rng.poisson(img * peak_counts / max(img.max(), 1e-12) + background).astype(float)
        spots.append(Spot(h, counts, (c0, r0), B0, UB, detector, X[i], Y[i], E[i]))
    return spots


# ====================================================================================================================
# plots
# ====================================================================================================================
def _figure(fig, num, figsize, nrows=1, ncols=1, **kw):
    """(fig, axes, show): new pyplot figure if fig is None, else the given (e.g. wx-embedded) Figure, cleared"""
    import matplotlib.pyplot as plt
    if fig is None:
        fig, axs = plt.subplots(nrows, ncols, figsize=figsize, num=num, clear=True, layout='constrained', **kw)
        return fig, axs, True
    fig.clear()
    try:
        fig.set_layout_engine('constrained')
    except Exception:
        pass
    return fig, fig.subplots(nrows, ncols, **kw), False


def plot_spots(spots, tomo=None, ncols=None, num='spots', log=True, fig=None, compare=None, labels=None):
    """regions of the spots: data (net counts) | model of the tomography | residual / sqrt(model)

    :param ncols: nb of spots per block of rows (None: all on one block)
    :param compare: list of Spot (same length, e.g. simulated spots of the same hkl): plotted as a second row
        (instead of the tomography model)
    :param fig: matplotlib Figure to draw in (GUI); None: new pyplot figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import MaxNLocator
    n = len(spots)
    if compare is not None:
        tomo = None
    rows = 3 if tomo is not None else (2 if compare is not None else 1)
    ncols = n if not ncols else min(int(ncols), n)
    nblk = int(np.ceil(n / ncols))
    fig, axs, show = _figure(fig, num, (2.4 * ncols, (2.5 * rows) * nblk + 0.5), rows * nblk, ncols, squeeze=False)

    def show_net(ax, sp):
        ext = (sp.corner[0] + 0.5, sp.corner[0] + sp.roi.shape[1] + 0.5, sp.corner[1] + sp.roi.shape[0] + 0.5,
               sp.corner[1] + 0.5)
        net = np.clip(np.nan_to_num(sp.net), 0, None)
        vmax = max(np.percentile(net, 99.9), 1)
        norm = LogNorm(vmin=max(vmax * 1e-3, 0.5), vmax=vmax) if log else None
        ax.imshow(net + (0.5 if log else 0), extent=ext, cmap='inferno', norm=norm,
                  vmin=None if log else 0, vmax=None if log else vmax, interpolation='nearest')
        return ext, norm, vmax

    for j, s in enumerate(spots):
        b, c = divmod(j, ncols)
        A = [axs[b * rows + r, c] for r in range(rows)]
        ext, norm, vmax = show_net(A[0], s)
        A[0].set_title(f'{tuple(s.hkl.tolist())}', fontsize=8)
        if tomo is not None:
            mod = tomo.model(j) - s.background
            A[1].imshow(np.clip(mod, 0, None) + (0.5 if log else 0), extent=ext, cmap='inferno', norm=norm,
                        vmin=None if log else 0, vmax=None if log else vmax, interpolation='nearest')
            res = np.where(s.valid, (s.counts - tomo.model(j)) / np.sqrt(np.maximum(tomo.model(j), 1)), np.nan)
            A[2].imshow(res, extent=ext, cmap='RdBu_r', vmin=-5, vmax=5, interpolation='nearest')
        if compare is not None:
            show_net(A[1], compare[j])
        for ax in A:
            ax.tick_params(labelsize=6)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(3))
    for j in range(n, nblk * ncols):
        b, c = divmod(j, ncols)
        for r in range(rows):
            axs[b * rows + r, c].axis('off')
    labels = labels or ('data (net)', 'simulation (net)')
    for b in range(nblk):
        axs[b * rows, 0].set_ylabel(labels[0])
        if tomo is not None:
            axs[b * rows + 1, 0].set_ylabel('model'); axs[b * rows + 2, 0].set_ylabel('(data-model)/sqrt(model)', fontsize=8)
        if compare is not None:
            axs[b * rows + 1, 0].set_ylabel(labels[1])
    if show:
        plt.show()
    return fig


def plot_density(tomo, res=None, slip=None, B0=None, num='rotation density', smooth=0.7, gamma=0.5, fig=None):
    """projections of the rotation density rho(omega) (sum along crystal x, y, z), lines and islands"""
    import matplotlib.pyplot as plt
    g = tomo.density_grid(smooth)
    t = tomo.axis_values
    fig, axs, show = _figure(fig, num, (15, 5), 1, 3)
    names = ('omega_x', 'omega_y', 'omega_z')
    for ax, k in zip(axs, range(3)):
        i, j = [a for a in range(3) if a != k]
        img = g.sum(axis=k)
        ext = (t[0] + tomo.center[i], t[-1] + tomo.center[i], t[0] + tomo.center[j], t[-1] + tomo.center[j])
        ax.imshow((img / img.max()).T ** gamma, origin='lower', extent=ext, cmap='magma')
        ax.set_xlabel(f'{names[i]} (deg)'); ax.set_ylabel(f'{names[j]} (deg)')
        ax.set_title(f'sum along {names[k]} (crystal frame)', fontsize=9)
        if res is not None:
            for n, l in enumerate(res.get('lines', [])):
                p, a = l['point'], l['axis']
                h = 0.6 * l['extent_deg'] + 0.1
                ax.plot([p[i] - h * a[i], p[i] + h * a[i]], [p[j] - h * a[j], p[j] + h * a[j]], '-', lw=1.2,
                        color='c', alpha=0.8)
                ax.text(p[i] + h * a[i], p[j] + h * a[j], f'L{n}', color='c', fontsize=8)
            for n, d in enumerate(res.get('islands', [])):
                ax.plot(d['centroid_deg'][i], d['centroid_deg'][j], '+', color='lime', ms=8)
                ax.text(d['centroid_deg'][i], d['centroid_deg'][j], f' {n}', color='lime', fontsize=8)
            for e in res.get('tree_edges', []):
                a_, b_ = e['islands']
                c1, c2 = res['islands'][a_]['centroid_deg'], res['islands'][b_]['centroid_deg']
                ax.plot([c1[i], c2[i]], [c1[j], c2[j]], ':', color='lime', lw=1)
        ax.set_aspect('equal')
    fig.suptitle('density of the lattice rotations (rotation vectors, crystal frame, deg; gamma %.1f)' % gamma)
    if show:
        plt.show()
    return fig


def _stereo(v):
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    v = np.where(v[..., 2:3] < 0, -v, v)
    return v[..., 0] / (1 + v[..., 2]), v[..., 1] / (1 + v[..., 2])


def plot_axes(res, slip=None, B0=None, spots=None, num='rotation axes', fig=None):
    """stereographic projection (crystal frame, upper hemisphere, axes +-) of the misorientation-axis distribution,
    with the rotation axes (lines L, island tree edges E), the slip axes and the directions G of the spots (invisible
    rotations)"""
    import matplotlib.pyplot as plt
    H, A = res['axis_distribution']
    x, y = _stereo(H)
    fig, ax, show = _figure(fig, num, (7.5, 7))
    sc = ax.tricontourf(x, y, A, levels=20, cmap='Greys')
    fig.colorbar(sc, ax=ax, shrink=0.7, label='misorientation-axis distribution')
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), 'k-', lw=0.8)
    if slip is not None:
        sx, sy = _stereo(slip['axes'])
        ax.plot(sx, sy, 's', mfc='none', mec='tab:blue', ms=8)
        for k, (a, b) in enumerate(zip(sx, sy)):
            ax.text(a, b, f' {k}', color='tab:blue', fontsize=7)
    for n, l in enumerate(res.get('lines', [])):
        a, b = _stereo(l['axis'])
        ax.plot(a, b, 'o', color='r', ms=6 + 20 * l['fraction'])
        ax.text(a, b, f'  L{n} {100 * l["fraction"]:.0f}%', color='r', fontsize=8)
    for n, e in enumerate(res.get('tree_edges', [])):
        a, b = _stereo(e['axis'])
        ax.plot(a, b, 'D', color='g', ms=6)
        ax.text(a, b, f'  E{n} {e["angle_deg"]:.2f}°', color='g', fontsize=8)
    if spots is not None:
        gx, gy = _stereo(np.array([s.G for s in spots]))
        ax.plot(gx, gy, 'x', color='orange', ms=7, label='G of the spots')
    for v, lab in (([0, 0, 1], '001'), ([1, 0, 0], '100'), ([0, 1, 0], '010'), ([1, 1, 1], '111')):
        a, b = _stereo(v)
        ax.text(a, b, lab, fontsize=7, color='k', ha='center', va='center')
    ax.set_aspect('equal'); ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.axis('off')
    ax.set_title('rotation axes (crystal frame; blue squares: slip axes, red: lines, green: island edges, '
                 'orange x: G of the spots)', fontsize=8)
    if show:
        plt.show()
    return fig
