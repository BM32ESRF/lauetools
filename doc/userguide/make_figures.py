"""
Figures of the LaueTools user guide (doc/userguide/LaueTools_UserGuide.md)

All figures are computed with LaueTools itself (simulation, peak search, strain refinement), so that they can be
reproduced and updated when the code changes:

    python doc/userguide/make_figures.py            # all figures
    python doc/userguide/make_figures.py mc_noise   # one figure (names: see FIGURES at the end)

Output: doc/userguide/figures/*.png
"""
import os
import sys
import copy
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Arc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))   # the LaueTools clone

import LaueTools.lauecore as LT
import LaueTools.CrystalParameters as CP
import LaueTools.FitOrient as FitO
import LaueTools.LaueGeometry as LTGeo
import LaueTools.dict_LaueTools as DictLT
import LaueTools.generaltools as GT

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

# BM32-like sCMOS detector in top reflection geometry (2theta ~ 90 deg at the detector center)
DETPARAMS = [77.0, 1012.0, 1049.0, 0.40, 0.20]     # dd (mm), xcen, ycen (pixel), xbet, xgam (deg)
PIXELSIZE = 0.0734                                   # mm
FRAMEDIM = (2018, 2016)
EMIN, EMAX = 5, 22

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3, C4 = "#2b6cb0", "#c05621", "#2f855a", "#6b46c1"


def random_UB(seed):
    from scipy.spatial.transform import Rotation as R
    return R.random(random_state=seed).as_matrix()


def simulate(key_material, UB, detparams=DETPARAMS, emax=EMAX):
    """pixel positions, miller indices, 2theta, chi, energies of the spots of one grain on the detector"""
    grain = CP.Prepare_Grain(key_material, UB)
    tth, chi, miller, posx, posy, E = LT.SimulateLaue_full_np(grain, EMIN, emax, detparams, removeharmonics=1,
                                                              pixelsize=PIXELSIZE, dim=FRAMEDIM,
                                                              detectordiameter=PIXELSIZE * FRAMEDIM[0] * 1.6)
    inside = (posx > 0) & (posx < FRAMEDIM[0]) & (posy > 0) & (posy < FRAMEDIM[1])
    return posx[inside], posy[inside], np.array(miller)[inside], tth[inside], chi[inside], E[inside]


def refine_strain(miller, X, Y, UB0, key_material, detparams=DETPARAMS):
    """refinement of orientation + 5 deviatoric strain parameters (a fixed), as in indexingSpotsSet.refineUBSpotsFamily()
    returns deviatoric strain (crystal frame), new lattice parameters, refined UB, mean pixel deviation"""
    latticeparams = DictLT.dict_Materials[key_material][1]
    Bmatrix = CP.calc_B_RR(latticeparams)
    initial_values = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0])
    allparameters = np.array(list(detparams) + [1, 1, 0, 0, 0] + [0, 0, 0])
    varying = np.arange(5, 13)
    idx = np.arange(len(X))
    res = FitO.fit_on_demand_strain(initial_values, miller, allparameters, FitO.error_function_on_demand_strain,
                                    varying, idx, X, Y, initrot=UB0, Bmat=Bmatrix, pixelsize=PIXELSIZE,
                                    dim=FRAMEDIM, verbose=0, weights=None, kf_direction="Z>0")
    residues, deltamat, _ = FitO.error_function_on_demand_strain(res, miller, allparameters, varying, idx, X, Y,
                                                                 initrot=UB0, Bmat=Bmatrix, pureRotation=0, verbose=1,
                                                                 pixelsize=PIXELSIZE, dim=FRAMEDIM, weights=None,
                                                                 kf_direction="Z>0")
    varyingstrain = np.array([[1.0, res[2], res[3]], [0, res[0], res[4]], [0, 0, res[1]]])
    newUB = np.dot(np.dot(deltamat, UB0), varyingstrain)
    devstrain, latpar = CP.compute_deviatoricstrain(newUB, Bmatrix, latticeparams)
    return devstrain, np.array(latpar), newUB, float(np.mean(residues))


# ---------------------------------------------------------------------------------------------------------------
def fig_geometry():
    """sketch of the BM32 top reflection geometry and of the 5 detector parameters"""
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.set_aspect("equal")
    ax.axis("off")
    # beam
    ax.annotate("", xy=(0, 0), xytext=(-4.2, 0), arrowprops=dict(arrowstyle="-|>", lw=2.2, color=C2))
    ax.text(-4.1, 0.15, "incident white beam  $\\mathbf{u_i}$  (x$_{LT}$)", color=C2)
    # sample tilted 40 deg
    t = np.radians(40)
    L = 1.6
    p1 = np.array([-L * np.cos(t), -L * np.sin(t)]); p2 = -p1
    ax.add_patch(Polygon([p1, p2, p2 + [0.12, -0.14], p1 + [0.12, -0.14]], closed=True, color="#a0aec0"))
    ax.text(1.35, 0.95, "sample surface\n(tilted 40° from beam)", fontsize=8, color="#4a5568")
    ax.add_patch(Arc((0, 0), 1.4, 1.4, theta1=0, theta2=40, color="#4a5568"))
    ax.text(0.75, 0.18, "40°", fontsize=8, color="#4a5568")
    # detector on top
    ax.plot([-1.6, 1.6], [3.0, 3.0], lw=5, color=C1, solid_capstyle="butt")
    ax.text(1.7, 3.0, "2D detector\n(pixel frame X, Y)", va="center", color=C1)
    # IO normal
    ax.annotate("", xy=(0.0, 3.0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=1.2, ls="--", color="k"))
    ax.text(-1.95, 1.9, "dd = |IO| (mm)\nO = (xcen, ycen) pixel", fontsize=8)
    # scattered ray
    tt = np.radians(62)
    M = np.array([3.0 / np.tan(tt), 3.0])
    ax.annotate("", xy=M, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=1.8, color=C3))
    ax.text(M[0] + 0.25, M[1] - 0.75, "$\\mathbf{k_f}$ → Laue spot M", color=C3)
    ax.add_patch(Arc((0, 0), 2.2, 2.2, theta1=0, theta2=62, color=C3))
    ax.text(0.55, 1.1, "2θ", color=C3, fontsize=11)
    ax.plot(0, 0, "ko", ms=4); ax.text(-0.35, -0.35, "I (source)")
    ax.text(-4.1, 3.55, "xbet: tilt of the detector plane (deg) – xgam: rotation of the pixel frame around IO (deg)\n"
            "χ: azimuth of k$_f$ around the beam (0 for spots in the vertical plane, i.e. top of the detector)",
            fontsize=8, color="#2d3748")
    ax.set_xlim(-4.3, 3.4); ax.set_ylim(-1.4, 4.1)
    fig.savefig(FIG / "geometry.png", bbox_inches="tight")
    plt.close(fig)


def fig_pattern():
    """a simulated Ge Laue pattern in pixel, (2theta, chi) and gnomonic coordinates"""
    UB = random_UB(7)
    X, Y, miller, tth, chi, E = simulate("Ge", UB)
    import LaueTools.indexingImageMatching as IMM
    gx, gy = IMM.ComputeGnomon_2((tth, chi))
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.0), layout="constrained")
    sc = axs[0].scatter(X, Y, c=E, s=12, cmap="viridis")
    axs[0].set_xlim(0, FRAMEDIM[0]); axs[0].set_ylim(FRAMEDIM[1], 0); axs[0].set_aspect("equal")
    axs[0].set_title("pixel frame (X, Y)"); axs[0].set_xlabel("X (pixel)"); axs[0].set_ylabel("Y (pixel)")
    axs[1].scatter(chi, tth, c=E, s=12, cmap="viridis")
    axs[1].set_title("scattering angles"); axs[1].set_xlabel("χ (deg)"); axs[1].set_ylabel("2θ (deg)")
    axs[2].scatter(gx, gy, c=E, s=12, cmap="viridis")
    axs[2].set_title("gnomonic: spots of a zone on a line"); axs[2].set_xlabel("gX"); axs[2].set_ylabel("gY")
    for i in np.argsort(E)[:6]:
        axs[0].annotate("(%d %d %d)" % tuple(miller[i]), (X[i], Y[i]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    cb = fig.colorbar(sc, ax=axs, shrink=0.85); cb.set_label("energy (keV)")
    fig.suptitle("Simulated Laue pattern of Ge (5–22 keV, %d spots on the detector)" % len(X), y=1.02)
    fig.savefig(FIG / "pattern_coordinates.png", bbox_inches="tight")
    plt.close(fig)


def fig_peaksearch():
    """effect of IntensityThreshold on the local maxima found in a real Ge image (MARCCD165)"""
    import LaueTools.readmccd as RMCCD
    img = HERE.parent.parent / "LaueTools" / "LaueImages" / "Ge_blanc_0000.mccd"
    if not img.exists():
        print("no", img); return
    data = RMCCD.readCCDimage(str(img), CCDLabel="MARCCD165", dirname=None)[0]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, thr in zip(axs, (2000, 200, 110)):
        res = RMCCD.PeakSearch(str(img), CCDLabel="MARCCD165", PixelNearRadius=10, IntensityThreshold=thr,
                               boxsize=10, local_maxima_search_method=0, fit_peaks_gaussian=1, FitPixelDev=4,
                               return_histo=0, write_execution_time=0, PeakSizeRange=(0.65, 3),
                               Remove_BlackListedPeaks_fromfile=None, verbose=0)
        peaks = res[0] if res is not None and res[0] is not None else np.zeros((0, 2))
        ax.imshow(np.log10(np.clip(data, 1, None)), cmap="gray_r", vmin=1.7, vmax=3.0)
        if len(peaks):
            ax.plot(peaks[:, 0] - 1, peaks[:, 1] - 1, "o", mfc="none", mec="r", ms=6, mew=0.8)
        ax.set_title("IntensityThreshold = %d → %d peaks" % (thr, len(peaks)))
        print("  threshold", thr, len(peaks))
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle("Same Ge image, log scale. High threshold: weak spots missed. Low threshold on a raw image: "
                 "noise picked where the background is high (remove the background first)", y=1.0)
    fig.savefig(FIG / "peaksearch_threshold.png", bbox_inches="tight")
    plt.close(fig)


def _mc(key_material, UB, X, Y, miller, sigma, nbspots, ntrials, rng):
    out = []
    for _ in range(ntrials):
        sel = rng.choice(len(X), size=min(nbspots, len(X)), replace=False)
        Xn = X[sel] + rng.normal(0, sigma, len(sel))
        Yn = Y[sel] + rng.normal(0, sigma, len(sel))
        dev, _, _, _ = refine_strain(miller[sel], Xn, Yn, UB, key_material)
        out.append(dev)
    return np.array(out)


def fig_mc_noise():
    """statistical error of the deviatoric strain: Monte Carlo on spot positions noise and nb of spots"""
    rng = np.random.default_rng(1)
    key = "Ge"
    UB = random_UB(3)
    X, Y, miller, *_ = simulate(key, UB)
    print("mc_noise:", len(X), "spots")
    sigmas = [0.05, 0.1, 0.2, 0.3, 0.5]
    nbs = [10, 20, 40, 80]
    ntrials = 60
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for nb, col in zip(nbs, (C2, C4, C1, C3)):
        std = []
        for s in sigmas:
            devs = _mc(key, UB, X, Y, miller, s, nb, ntrials, rng)
            # std of the 6 independent components, averaged (1e-4 unit)
            comp = np.array([devs[:, 0, 0], devs[:, 1, 1], devs[:, 2, 2], devs[:, 0, 1], devs[:, 0, 2], devs[:, 1, 2]])
            std.append(np.mean(np.std(comp, axis=1)) * 1e4)
        axs[0].plot(sigmas, std, "o-", color=col, label="%d spots" % nb)
        print("  nb", nb, np.round(std, 2))
    axs[0].set_xlabel("σ of the spot positions (pixel)")
    axs[0].set_ylabel("std of deviatoric strain components (10$^{-4}$)")
    axs[0].set_title("Random error: ∝ σ / √N")
    axs[0].legend()
    # histogram at sigma 0.2, 40 spots
    devs = _mc(key, UB, X, Y, miller, 0.2, 40, 300, rng)
    for (i, j), lab, col in zip(((0, 0), (1, 1), (0, 1)), ("ε$_{xx}$", "ε$_{yy}$", "ε$_{xy}$"), (C1, C2, C3)):
        axs[1].hist(devs[:, i, j] * 1e4, bins=30, histtype="step", lw=1.5, color=col,
                    label="%s  std %.2f" % (lab, np.std(devs[:, i, j]) * 1e4))
    axs[1].set_xlabel("deviatoric strain (10$^{-4}$), true value 0")
    axs[1].set_ylabel("nb of trials")
    axs[1].set_title("σ = 0.2 pixel, 40 spots, 300 trials")
    axs[1].legend(fontsize=8)
    fig.suptitle("Monte Carlo: Ge grain, sCMOS at 77 mm, orientation + 5 strain parameters refined", y=1.02)
    fig.savefig(FIG / "strain_error_montecarlo.png", bbox_inches="tight")
    plt.close(fig)


def fig_calib_bias():
    """systematic error: fake deviatoric strain produced by a wrong detector calibration or source position"""
    key = "Ge"
    names = ["dd (mm)", "xcen (pixel)", "ycen (pixel)", "xbet (deg)", "xgam (deg)"]
    deltas = [np.linspace(-0.3, 0.3, 7), np.linspace(-3, 3, 7), np.linspace(-3, 3, 7),
              np.linspace(-0.05, 0.05, 7), np.linspace(-0.1, 0.1, 7)]
    UBs = [random_UB(s) for s in (3, 11, 21)]
    fig, axs = plt.subplots(1, 5, figsize=(13, 3.0), sharey=True)
    for k, (ax, name, dl) in enumerate(zip(axs, names, deltas)):
        for u, (UB, ls) in enumerate(zip(UBs, ("-", "--", ":"))):
            X, Y, miller, *_ = simulate(key, UB)
            eq = []
            for d in dl:
                wrong = list(DETPARAMS)
                wrong[k] += d
                dev, *_ = refine_strain(miller, X, Y, UB, key, detparams=wrong)
                eq.append(CP.equivalent_strain(dev) * 1e4)
            ax.plot(dl, eq, ls, color=C1, marker="o", ms=3, label="orientation %d" % (u + 1))
        ax.set_xlabel("error on " + name)
        ax.set_title(name.split()[0])
    axs[0].set_ylabel("fake equivalent strain (10$^{-4}$)")
    axs[0].legend(fontsize=7)
    fig.suptitle("Systematic error: strain-free Ge refined with a wrong calibration "
                 "(ycen error ≈ source shifted along the beam, i.e. depth or sample height)", y=1.04)
    fig.savefig(FIG / "strain_bias_calibration.png", bbox_inches="tight")
    plt.close(fig)


def fig_tolerance():
    """matching rate of the true and of a wrong orientation vs the matching tolerance angle"""
    import LaueTools.matchingrate as MR
    key = "Ge"
    UB = random_UB(5)
    X, Y, miller, tth, chi, E = simulate(key, UB)
    rng = np.random.default_rng(2)
    # experimental list: 70 % of the true spots (others too weak), noise 0.1 deg, + 30 spurious spots
    keep = rng.random(len(tth)) < 0.7
    etth = np.concatenate([tth[keep] + rng.normal(0, 0.05, keep.sum()), rng.uniform(40, 140, 30)])
    echi = np.concatenate([chi[keep] + rng.normal(0, 0.05, keep.sum()), rng.uniform(-45, 45, 30)])
    tols = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2]
    res_true, res_wrong = [], []
    wrongUB = np.dot(GT.matRot([1, 2, 3], 4.0), UB)
    for tol in tols:
        for mat, lst in ((UB, res_true), (wrongUB, res_wrong)):
            grain = CP.Prepare_Grain(key, mat)
            stth, schi, *_ = LT.SimulateLaue_full_np(grain, EMIN, EMAX, DETPARAMS, removeharmonics=1,
                                                     pixelsize=PIXELSIZE, dim=FRAMEDIM,
                                                     detectordiameter=PIXELSIZE * FRAMEDIM[0] * 1.6)
            # angular distance between each simulated spot and its nearest exp. spot
            ang = GT.calculdist_from_thetachi(np.array([stth / 2., schi]).T, np.array([etth / 2., echi]).T)
            nmatch = np.sum(np.amin(ang, axis=0) < tol)   # ang shape (nb exp, nb sim)
            lst.append(100. * nmatch / len(stth))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(tols, res_true, "o-", color=C3, label="true orientation")
    ax.plot(tols, res_wrong, "s-", color=C2, label="orientation rotated by 4°")
    ax.set_xlabel("matching tolerance angle (deg)")
    ax.set_ylabel("matching rate (%)")
    ax.set_title("True vs wrong orientation (Ge, 30 spurious spots)")
    ax.legend()
    fig.savefig(FIG / "matchingrate_tolerance.png", bbox_inches="tight")
    plt.close(fig)


FIGURES = {"geometry": fig_geometry, "pattern": fig_pattern, "peaksearch": fig_peaksearch,
           "mc_noise": fig_mc_noise, "calib_bias": fig_calib_bias, "tolerance": fig_tolerance}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGURES)
    for n in names:
        print("figure", n)
        FIGURES[n]()
