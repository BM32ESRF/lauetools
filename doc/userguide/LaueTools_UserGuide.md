# LaueTools — User Guide and Reference

*Laue microdiffraction data analysis at BM32 (ESRF) and elsewhere: concepts, GUIs, workflows, decision parameters,
reliability of indexing and refinement, uncertainty of strain and lattice parameters.*

Version of the code described: LaueTools 3.3.0 (December 2026). Figures: computed with LaueTools itself by
[make_figures.py](make_figures.py) (run it again to update them).

**Who this is for**
- *Newcomers*: read Part I (concepts) then Part III (§10, practical guide) and use the quickstart notebook.
- *Advanced users*: Part II (§7–§9: GUIs, workflows, decision parameters) and Part IV (§11–§12: reliability, error bars).
- *AI assistants and script writers*: §14 (module map, entry points, conventions and pitfalls), the glossary (§15) and
  the configuration keys of §9. Parameter names are written exactly as in the code and YAML files.

---

## Table of contents

**Part I — Concepts**
1. [Laue microdiffraction in a nutshell](#1-laue-microdiffraction-in-a-nutshell)
2. [Geometry, frames and detector calibration parameters](#2-geometry-frames-and-detector-calibration-parameters)
3. [Crystal description: materials, B0, UB, extinctions](#3-crystal-description-materials-b0-ub-extinctions)
4. [Strain and stress in LaueTools](#4-strain-and-stress-in-lauetools)
5. [File formats](#5-file-formats)

**Part II — Tools**

6. [Installation and commands](#6-installation-and-commands)
7. [Graphical user interfaces (GUIs): windows, buttons and their effect](#7-graphical-user-interfaces-guis)
8. [Notebook and batch workflows](#8-notebook-and-batch-workflows)
9. [Decision parameters: reference, effects and examples](#9-decision-parameters-reference-effects-and-examples)

**Part III — Practical guide**

10. [Handling, reducing, analysing and visualising your data](#10-handling-reducing-analysing-and-visualising-your-data)

**Part IV — Quality**

11. [Evaluating the reliability of indexing and refinement](#11-evaluating-the-reliability-of-indexing-and-refinement)
12. [Uncertainty and error bars of strain and lattice parameters](#12-uncertainty-and-error-bars-of-strain-and-lattice-parameters)
13. [Tips, troubleshooting and FAQ](#13-tips-troubleshooting-and-faq)

**Part V — Reference**

14. [For AI assistants and script writers](#14-for-ai-assistants-and-script-writers)
15. [Glossary](#15-glossary)
16. [Alphabetical index](#16-alphabetical-index)

---

# Part I — Concepts

## 1. Laue microdiffraction in a nutshell

A **polychromatic (white) X-ray beam** (BM32: about 5–22 keV, focused to ~0.5 × 0.5 µm² by Kirkpatrick–Baez mirrors)
hits a crystal. Each family of lattice planes *(hkl)* selects, by Bragg's law, the wavelength λ that it can diffract:

  2 d<sub>hkl</sub> sin θ = n λ

so *every* plane family whose Bragg energy falls in the band pass produces a spot, without rotating the sample.
The 2D detector records a **Laue pattern**: tens to hundreds of spots whose *positions* depend only on the
**directions** of the reciprocal lattice vectors **G**\*<sub>hkl</sub> (the energy of a spot is not measured).

Consequences that drive the whole analysis:

| What is measured | What can be derived | What cannot be derived from spot positions alone |
|---|---|---|
| directions of **q** = **k**<sub>f</sub> − **k**<sub>i</sub> (one per spot) | crystal **orientation** (UB matrix), phase (which material fits) | the **absolute size** of the unit cell |
| angles between pairs of **q** | the **shape** of the unit cell: b/a, c/a, α, β, γ → **deviatoric strain** (5 components) | the **hydrostatic strain** (volume change), unless the energy of one spot is measured (monochromatic scan, energy-resolved detector) or an assumption is made (σ<sub>zz</sub> = 0, §4.3) |
| spot intensity, shape (FWHM, elongation) | defects (spot streaking = lattice curvature, GND), grain imaging (intensity maps) | structure factors (intensities depend on the unknown spectrum and absorption) |

A **spot** may contain several harmonics (n·h, n·k, n·l at n× the energy): only the fundamental (lowest
Miller indices, "prime" hkl) is kept in simulations (`removeharmonics=1`).

**Typical analysis chain** (each step is a section of this guide):

```mermaid
flowchart LR
    A[Images<br/>.tif .h5 .mccd] -->|peak search §9.1| B[.dat peak list<br/>X, Y, I, shape]
    B -->|detector calibration .det §7.3| C[.cor<br/>+ 2θ, χ]
    C -->|indexing §9.2| D[UB matrix<br/>hkl of spots]
    D -->|refinement §9.2| E[.fit<br/>UB, strain, pixdev]
    E -->|post-processing §8.4| F[maps: orientation IPF,<br/>strain, grains, KAM, GROD]
    A -->|no indexing §8.5| G[mosaic, grain imaging]
    A -->|wire scans §8.6| H[DAXM: depth of spots,<br/>3D grains]
```

## 2. Geometry, frames and detector calibration parameters

![BM32 geometry](figures/geometry.png)

*Figure 2.1 — Top-reflection geometry used at BM32 (`kf_direction = 'Z>0'`): beam along x, sample surface tilted by
40° from the beam, detector above the sample (2θ ≈ 90° at its centre).*

### 2.1 Laboratory frame (LaueTools frame, "LT")
- **x** along the incident beam (**u**<sub>i</sub>), **z** vertical up (towards the detector in top geometry),
  **y** horizontal, completing the right-handed frame.
- Scattering angles of a spot: **2θ** (angle between **u**<sub>i</sub> and **k**<sub>f</sub>) and **χ** (azimuth
  around the beam, 0 for **k**<sub>f</sub> in the vertical plane x–z).
- Unit scattered vector: **k**<sub>f</sub> ∝ (cos 2θ, sin 2θ sin χ, sin 2θ cos χ) up to the LaueTools sign
  conventions (see `LaueGeometry.py` docstring; the internal "LT2" frame used there has y along the beam).

### 2.2 Sample frame ("sample2" in `.fit` files)
- **Z<sub>sample</sub>** normal to the sample surface; **X<sub>sample</sub>** in the plane (beam, Z<sub>sample</sub>),
  tilted by the sample tilt (40°) from the beam; **Y<sub>sample</sub>** = y<sub>LT</sub> (horizontal).
- On BM32 stages: `xech = −Y_sample`, `yech = X_sample`, `zech = Z_sample` (see
  `CrystalParameters.strain_from_crystal_to_sample_frame2`).

### 2.3 Detector geometry: the 5 calibration parameters
| Parameter | Unit | Meaning | Typical BM32 value |
|---|---|---|---|
| `dd` | mm | distance from the source point I to the detector plane (length of **IO**, O = foot of the normal) | 70–80 |
| `xcen`, `ycen` | pixel | position of O in the pixel frame | ≈ detector centre |
| `xbet` | deg | tilt of the detector plane (angle between **IO** and the vertical) | < 1 |
| `xgam` | deg | rotation of the pixel frame around **IO** | < 1 |

plus the detector description (`CCDLabel`): pixel size, frame dimensions, saturation, file format, orientation
transform. Keys of `dict_LaueTools.dict_CCD`, e.g.:

| `CCDLabel` | frame (pixels) | pixel (mm) | saturation | file |
|---|---|---|---|---|
| `sCMOS` | 2018 × 2016 | 0.0734 | 65535 | .tif |
| `sCMOS_4M` | 2048 × 2064 | 0.0756 | 65535 | .tif |
| `EIGER_4MCdTe` | 2162 × 2068 | 0.075 | 2³²−1 | .h5 |
| `MARCCD165` | 2048 × 2048 | 0.079142 | 65535 | .mccd |

Other labels: `sCMOS_16M`, `sCMOS_9M`, `ImageStar*`, `VHR*`, `EIGER_1M`, `EIGER_4M`, `pnCCD`, `FRELON`, `PRINCETON`,
`EDF`, `MaxiPIXCdTe`, …

Conventions to remember:
- **Pixel positions start at (1, 1)** (`position_definition: 1`), not (0, 0) as in numpy.
- **`kf_direction`** (mean direction of the scattered beams): `'Z>0'` top reflection (BM32 default),
  `'X>0'` transmission, `'X<0'` back reflection, `'Y>0'`/`'Y<0'` side detectors.
- The calibration is valid **for one detector position and one source position**: a spot coming from a point
  shifted along the beam (depth in the sample, sample height, different sample) moves on the detector (§12.3, recipe 7).

### 2.4 Gnomonic projection
Each spot can be projected on the plane tangent to the unit sphere at 2θ = 90°, χ = 0. In this projection,
**spots of a same zone axis lie on straight lines**, which makes low-index spots (at intersections of many lines) easy
to recognise. Used by the manual indexing, the Autoindexation spot proposal (`zones`) and the browsers.

![Laue pattern in three coordinate systems](figures/pattern_coordinates.png)

*Figure 2.2 — The same simulated Ge pattern in pixel, (2θ, χ) and gnomonic coordinates (colour = energy). In the
gnomonic plane the zone of spots with gY ≈ −0.05 is a straight line.*

## 3. Crystal description: materials, B0, UB, extinctions

- **Material**: `[key, [a, b, c, α, β, γ], extinction rules]` (Å, degrees). 170+ entries in
  `dict_LaueTools.dict_Materials`, extended by `materials.yaml` (user file). Add one with the *Materials Editor* GUI,
  `lauetools-add-material` (command line) or `mymaterials:` in an indexing YAML file.
- **Extinction rules** (systematic absences), e.g. `'no'`, `'fcc'`, `'bcc'`, `'dia'` (diamond), `'wurtzite'`,
  `'Al2O3'`, `'h+k+l=2n'`, `'SG166'`, … (`dict_LaueTools.dict_Extinc`). Wrong rules → missing or extra simulated
  spots → lower matching rate, wrong indexing of pseudo-symmetric patterns.
- **B0**: upper triangular matrix whose columns are **a**\*, **b**\*, **c**\* of the *reference* (unstrained) cell
  (`CrystalParameters.calc_B_RR`).
- **UB**: orientation (and distortion) matrix, LaueTools convention:

  **q** = UB · B0 · **G**\*  with **G**\* = (h, k, l)

  so the columns of UB·B0 are **a**\*, **b**\*, **c**\* in the lab frame (written as `UBB0` in `.fit` files). If UB is
  a pure rotation, the crystal is unstrained. After refinement UB = U·B with U a rotation and B upper triangular
  ("Bmatrix" in `.fit` files; (B − I) × 1000 is a direct view of the distortion).
- **Euler angles** (φ, θ, ψ) are also written but UB is the reference: always exchange UB matrices.
- **Crystal symmetry**: 24 equivalent UB for cubic crystals, 12 for hexagonal… Two solutions differing by a symmetry
  operator are the same orientation; misorientations are computed with the symmetry operators
  (`postprocess: symmetry`, `laue_group`).

## 4. Strain and stress in LaueTools

### 4.1 Deviatoric strain (what Laue gives)
Refinement fits 8 parameters to the spot positions: 3 small rotations and 5 cell shape parameters
(b/a, c/a and three shears, `a` fixed). From the refined UB:

1. the new reciprocal then direct lattice parameters are computed (`CrystalParameters.compute_deviatoricstrain`);
2. the transformation T = B<sub>direct,strained</sub> · B<sub>direct,ref</sub><sup>−1</sup> gives the strain
   ε = (T + Tᵀ)/2 − I;
3. the **deviatoric** part ε' = ε − tr(ε)/3 · I is kept (trace 0 by construction).

Written in `.fit` files (unit 10⁻³):
- `deviatoric strain in direct crystal frame` (x ∥ a, z ∥ c\* for non orthogonal cells),
- `deviatoric strain in sample2 frame` (§2.2) — the one to compare with mechanics,
- `equivalent (von Mises) strain` ε<sub>eq</sub> = √(2/3 ε':ε'), frame independent,
- `new lattice parameters` with `a` kept at its reference value (so b, c, angles carry the distortion).

> **Release 3.2.22 / Oct. 2026 fix**: the sample-frame deviatoric strain was wrong for hexagonal, trigonal, monoclinic
> and triclinic cells before Oct. 2026. Files written during the transition contain a `[TEMPORARY] OLD deviatoric
> strain …` block for comparison; `fitfile_strainfix.py` rewrites old files.

### 4.2 Lattice parameters
"new lattice parameters" keep `a` = a<sub>ref</sub>: only **ratios and angles** are measured. To report lattice
parameters, give b/a, c/a, α, β, γ, or scale them with an independent value of the volume or of one d-spacing.

### 4.3 Full strain and stress (assumption σ<sub>zz</sub> = 0)
With the elastic constants of the material (`dict_Stiffness`: Ge, Si, GaAs, Cu, Al, Ni, Au, Ag, W, Fe, MgO, UO2, Cr,
Ti, Mg, Zr, GaN, ZnO), LaueTools computes the hydrostatic part assuming **no stress normal to the sample surface**
(valid near a free surface, within the penetration depth):

  n·σ·n = 0 ⇒ ε<sub>h</sub> = −3 (n n : C : ε') / (n n : C : I)

and writes `full strain in sample2 frame assuming stress_zz=0`, `hydrostatic strain`, `lattice parameters from full
strain` and `stress in sample2 frame` (MPa). **This is a model, not a measurement**: its error bar includes the
validity of σ<sub>zz</sub> = 0 (not valid deep in bulk, under a coating, near cracks or in DAXM data at depth).

### 4.4 Sign and unit conventions
- Positive strain = tension. Units 10⁻³ in `.fit` files (×1000), 10⁻⁴ is a convenient unit for error bars.
- Tensorial shear components (ε<sub>ij</sub>), not engineering (2ε<sub>ij</sub>).
- Voigt order in tables: xx, yy, zz, yz, xz, xy (`strain6_*`, `stress6_*` columns of summary files).

## 5. File formats

| Extension | Content | Written by | Read by |
|---|---|---|---|
| `.tif`, `.h5`, `.mccd`, `.edf` … | images (`CCDLabel` gives the format) | detector | PeakSearchGUI, peaksearch |
| `.psp` | peak search parameters (GUI) | PeakSearchGUI, `peaksearch` | `PB.import_pspfile()` |
| `.dat` | peak list: `peak_X peak_Y peak_Itot peak_Isub peak_fwaxmaj peak_fwaxmin peak_inclination Xdev Ydev peak_bkg Ipixmax` (+ X, Y error bars if requested) | peak search | calibration, `.cor` conversion |
| `.det` | calibration: `dd, xcen, ycen, xbet, xgam, pixelsize, dim1, dim2`, orientation matrix of the reference crystal, CCDLabel, kf_direction | Detector Calibration GUI | everything that needs 2θ, χ |
| `.cor` | peak list + `2theta chi` (+ calibration in the header) | `LaueGeometry.convert2corfile`, peaksearch batch | indexing |
| `.irp` | index & refine parameters (GUI, legacy FileSeries) | Autoindexation GUI, `indexrefine` | `IB.config_from_irp()` |
| `.fit` | refined grain: indexed spots (hkl, 2θ, χ, X, Y, energy, pixdev), UB, B0, UBB0, Euler, strains, lattice parameters, stress, calibration; one file per grain `_g0`, `_g1`… or merged | refinement (GUIs, batch) | post-processing, Build_Summary |
| `.idx` | indexing results of the main GUI | main GUI | — |
| `.mat`, `.mats`, `.ubs` | (lists of) orientation matrices | GUIs | guessed matrices (`usepreviousUB`) |
| `.yaml` | configuration of a workflow (peak search, indexing, DAXM) | you, notebooks, `new_config()` | `PB/IB/DW.load_config()` |
| `allresults_<stamp>.pickle` | batch indexing results of a map | `indexing_batch` | notebooks 2, 3 |
| `roicounters_<hash>.h5` | ROI intensities over a map (mosaic, grain imaging) | `grainimaging` | browsers |
| `.calib` | DAXM wires calibration | daxm notebook 1 | quick DAXM, reconstruction |
| `.stf` | stiffness (elastic constants) | user | Build_Summary, Plot_Maps |
| `*_SUMMARY_*.dat`, `.hdf5` | one line per image: orientation, strain, stress | `buildsummary` | `plotmap` |

`.fit` footer example (ZrO2, monoclinic):

```text
#UB matrix in q= (UB) B0 G*
#[[ 0.868810565 -0.485205041 -0.101304301] ...]
#deviatoric strain in direct crystal frame (10-3 unit)
#[[-0.37  0.42  0.01] [ 0.42  0.09  0.1 ] [ 0.01  0.1   0.28]]
#deviatoric strain in sample2 frame (10-3 unit)
#new lattice parameters
#[ 5.1505     5.2139658  5.3196619 90.0014085 99.2252622 89.9524622]
#DetectorParameters
#[79.0, 975.0, 941.0, 0.0, 0.0]
```

Header lines to read programmatically: `#Number of indexed spots`, `#Mean Deviation(pixel)`, `#Element`,
`#grainIndex` (`IOLaueTools.readfitfile_multigrains`).

---

# Part II — Tools

## 6. Installation and commands

```bash
pip install lauetools                 # core
pip install "lauetools[daxm]"         # + depth-resolved analysis (numba, photutils, pypubsub)
pip install "lauetools[hdf5]"         # + .hdf5 summary files, EIGER stacked hdf5 images (tables)
pip install "lauetools[all]"          # all optional features
# development (editable) install from a clone
git clone https://github.com/BM32ESRF/lauetools.git && cd lauetools
pip install -r requirements-gui.txt && pip install -e .
```

Python ≥ 3.9. macOS GUIs need a *framework* Python (python.org or Homebrew; with conda: `conda install python.app`,
then `pythonw -m LaueTools.LaueToolsGUI`). See [README.md](../../README.md).

| Command | What it opens / does |
|---|---|
| `lauetools` | **main GUI**: image & peak search, calibration, indexing, simulation (§7.1) |
| `peaksearch` | GUI: peak search of a series of images (legacy FileSeries, §7.9) |
| `indexrefine` | GUI: indexing & refinement of a series of peak lists (§7.9) |
| `buildsummary` | GUI: one summary file from all `.fit` files of a map |
| `plotmap` | GUI: 2D maps of a summary file |
| `mapanalyzer` | GUI grouping the FileSeries steps |
| `plotmeshGUI` | GUI: 2D maps of counters of a BLISS/spec scan (`mesh`, `amesh`, `dmesh`) |
| `show2DmapGUI` | GUI: replot mosaic/monitor results of PeakSearchGUI |
| `daxmgui` | GUI: depth-resolved Laue (wire scans), needs `[daxm]` |
| `lauetools-copy -d my_folder [--download] [-w notebooks]` | copies the notebooks, YAML templates, tutorials, scripts (and example images) |
| `lauetools-copy-gui` | same with a folder dialog |
| `lauetools-copy-materials`, `lauetools-add-material` | user materials file, add a material from the command line |
| `lauetools-export-notebook` | export a notebook (HTML, anonymised) |
| `python -m LaueTools.peaksearch_batch --config cfg.yaml --ncpus 64` | batch peak search without notebook |
| `python -m LaueTools.daxm_workflow quickdaxm cfg.yaml --resource magnifix` | DAXM without notebook |

## 7. Graphical user interfaces (GUIs)

GUIs (wxPython + matplotlib) are the best way to **understand a pattern, set parameters, calibrate the detector and
check a few images**; batches of thousands of images are done with the notebooks (§8). All plots have the matplotlib
toolbar (zoom rectangle, pan, home/back/forward, save) and show the pixel/angle and intensity under the mouse.

### 7.1 Main window (`lauetools`) — menus

| Menu → item | Effect |
|---|---|
| **ReadImage → Set CCD File Parameters** | choose the detector (`CCDLabel`): frame size, pixel size, format, header. **Do it first.** |
| ReadImage → Set Laue Geometry | top reflection / transmission / back reflection (`kf_direction`) |
| ReadImage → **Open Image & PeakSearch** | opens an image in the PeakSearch board (§7.2) |
| ReadImage → **Pattern simulation & Detector Calibration** | calibration board (§7.3) |
| ReadImage → Set or Reset Detector Parameters | edit the 5 calibration parameters (or load a `.det`) and recompute 2θ, χ of the current peak list |
| ReadImage → Folder Preferences | where files are written |
| **Indexation → Open Peak List** | load a `.dat` (needs a calibration) or `.cor` file: the spots become the current data |
| Indexation → Reload Materials / **Materials Editor** | reload `materials.yaml`; browse (by name or lattice parameters) and add materials |
| Indexation → **Check Orientation** | enter a UB matrix and material → matching with the current spots (quick test of a known orientation) |
| Indexation → Find Spots family | cliques of spots whose mutual angles are all in the reference LUT (spots of one grain) |
| Indexation → **Automatic Indexation** | Autoindexation board (§7.4) |
| Indexation → Image Matching | (disabled) matching with a databank in Hough space |
| Indexation → **Manual Indexation → 2thetaChi / Gnomon. / CCD Pixel** | plot for manual recognition of angles between picked spots (§7.6) |
| Indexation → Save Indexation Results (As) | `.idx` file of the current results |
| Indexation → Save Non Indexed .cor file | spots not yet indexed → new `.cor` (e.g. to index a second phase elsewhere) |
| **Simulation → PolyGrains Simulation** | Laue simulator of one or several grains, with strain and transforms (§7.7) |
| Simulation → Edit Matrix / Edit UB, B, Crystal | define orientation matrices; B0/UB, unit cell and extinctions (B0 matrix lattice editor) |
| Help → HTML / PDF Documentation, About | |

The central panel lists the spots of the current file (index, 2θ, χ, X, Y, intensity) with their indexing status.

### 7.2 PeakSearch board (image viewer and peak search)

Top tabs:

| Tab | Controls and effect |
|---|---|
| **View & Color** | colour map (LUT), min/max of the display, `ShowHisto` (intensity histogram — use it to choose thresholds), `Open LineProfiler` (profile along a movable line), `Enable X Y profiler` (profiles through a clicked pixel), `Show Values` |
| **ImageFilter** | `Blur Image` (gaussian low-pass = background estimate), `Show Blur Image`, `Save Blur Image`, **`Substract blur as background`**; image arithmetic `Update A = f(A,B)` with B = another image (e.g. `A-1.1*B` dark/background subtraction), `use also for fit` (fit on the transformed image instead of the raw one), `Save result` |
| **Browse & Crop** | `index -1/+1`, `index -n/+n` (n = images per map line: move along the slow axis), `Go to index`, `Auto index+1` (wait for the next image during acquisition), `CropData` with half box sizes (faster browsing of a ROI), `image folder`, `PROCESSED_DATA mirror` |
| **Mosaic & Monitor** | counters from a ROI around a clicked pixel over a series of images: `Mosaic` (ROI pixels arranged as the map), `Mean Value`, `Max Value`, `Peak to Peak`, `Peak Position`, `Peak Amplitude`, `Peak Size`, `Peak Displacement`, `Monitor Normalization`, `Transpose Map`, `start collect`, `Save results files (.h5, maps .txt)`, `Send ROIs->SPEC` |
| ROIs Selector | define several ROIs (`Manual Rectangle`, `Save ROIs from Peaks`, `Save ROIs in file`, `Delete ROIs`) |

Middle tabs (peak search):

| Tab | Parameters | Notes |
|---|---|---|
| **1_Threshold** | `IntensityThreshold`, `MinimumDistance` | method 0: every pixel above threshold is a candidate; fast, needs a flat background |
| **1_ArrayShift** | `PixelNearRadius`, `IntensityThreshold` (relative to local background) | method 1: hottest pixel in a box; misses perfectly flat (saturated) tops |
| **1_Convolution** | `ThresholdConvolve`, `Intensity Threshold (raw data)`, `Max. Intensity`, `Compute Conv.`, `Show Conv. Image`, `Show thresholding` | method 2: convolution with a mexican-hat kernel (`paramsHat`): robust to varying background, best for batches |
| 1_skimage | scikit-image blob detection | |
| **2_FitParams** | `FitFunction` (gaussian, lorentzian, no fit), `boxsize`, `xtol`, `Max. Deviation (pixel)` (`FitPixelDev`), `Peak size` min/max (`PeakSizeRange`), `Peak Intensity Max` (saturation), `Max. Nb of Fits`, rejection of peaks near detector gaps | |
| PeakNavigator | browse found peaks, `show peak`, `plot single fit results` | |

Buttons below the image:

| Button | Effect |
|---|---|
| **`Search All Peaks`** | local maxima search (selected method) + fit of each peak → current peak list (blue circles) |
| `Fit Peak` / `Add Peak` / `Remove Peak` / `auto. add peak` | fit the peak near the click, add it to / remove it from the list |
| `Remove All Peaks`, `Purge List`, `Remove BlackListed Peaks` | clean the list (blacklist: spots of a substrate or of a reference file) |
| `Centroid`, `XY Centroid`, `Hottest Pixel`, `Center on pixel` | position of a clicked spot without fit |
| **`Save PeakList`** | writes `.dat` (and `.cor` if a calibration is set) and the `.psp` of the parameters used |
| `Show 2theta Chi` | the peak list in angular coordinates (needs a calibration) |
| `Open PeakLists`, `show spots of grains` | overlay other peak lists or indexed grains on the image |

![Effect of IntensityThreshold](figures/peaksearch_threshold.png)

*Figure 7.1 — Same Ge image, method 0 (threshold on raw intensity). 2000: only the strongest spots; 200: all real
spots; 110: hundreds of false peaks where the background (diffuse scattering, fluorescence) is high. Remove the
background (or use the convolution method) rather than lowering the threshold.*

### 7.3 Detector Calibration board

Purpose: find `dd, xcen, ycen, xbet, xgam` from the pattern of a **perfectly known, strain-free crystal** (Ge, Si,
reference grain of the substrate) recorded at the same detector position. Spots of the pattern are linked to
simulated spots and the 5 parameters + 3 orientation angles are refined.

Tabs: **Plot Range** (2θ, χ limits, energy range), **Crystal Param** (material, energy range, extinctions; lattice
parameter refinement checkboxes a, b, c), **CCD Param** (current and fitted calibration values, `Accept`),
**Move CCD and Xtal** (`+`/`-` buttons to change each detector parameter and rotate the crystal around 3 axes, with
step sizes — used to bring the simulation close to the data by hand), **Strain Xtal** (deviatoric strain of the
reference crystal).

| Button | Effect |
|---|---|
| `Import Spots List` | open `.dat` or `.cor` peak list |
| `Enter UB`, `center on hkl =` | set the orientation (matrix, or put a chosen hkl at the detector centre) |
| `Switch Space` | display in (2θ, χ), gnomonic or pixel coordinates |
| `Replot Simul.` | simulate with the current parameters |
| `Exp. spot` / `Simul. spot` / `Reset` | show properties of a clicked experimental (index, intensity) or simulated spot (hkl, energy) |
| **`Auto. Links`** | link each simulated spot to the nearest experimental spot within the angle tolerance |
| `Manual Links` | build links by clicking pairs (when the starting point is far) |
| `Filter Links` | browse and select links (remove doubtful pairs) |
| `use weights` | weight residuals by experimental intensity |
| checkboxes of `dd xcen ycen xbet xgam` and angles, lattice parameters | parameters to refine (at least one of a, b, c fixed: spot positions don't depend on the cell volume) |
| **`Start FIT`** | least-squares refinement of the checked parameters; mean pixel deviation displayed |
| `GOTO fit results` / `Undo GOTO last fit` | adopt the refined values (and replot) / go back |
| `Assess Resid. Strain`, `Resid. Strain Statistics` | fit orientation and strain only (detector fixed): residual strain of the reference — should be ≲ 1×10⁻⁴ |
| **`Save calibration.det file`** | writes `.det` (calibration + orientation of the reference); `increment saved filenameindex` avoids overwriting |
| `Save .fit file` | spots used for the calibration |
| `Store U`, `Store UB`, `set UB with B`, `sort UBs name` | keep matrices in the session (reuse in indexing) |
| `show detector bands` | gaps between detector modules |
| `Save created materials in materials.yaml` | keep `strained_<material>` created during lattice refinement |

**Good calibration practice**: start with `Auto. Links` at a large tolerance (0.5–1°), fit orientation only, then
`dd, xcen, ycen`, then all; reduce the tolerance (0.2 → 0.1°) and `Auto. Links` again; use **≥ 50–100 spots spread
over the whole detector**; target mean pixel deviation ≲ 0.3 pixel (sCMOS, sharp Ge spots). Check the result with
`Assess Resid. Strain`.

### 7.4 Autoindexation board (Indexation → Automatic Indexation)

Indexing from scratch by recognition of **angles between pairs of spots** in a look-up table (LUT) of angles between
low-index reciprocal lattice vectors.

| Section | Control | Meaning |
|---|---|---|
| Spots Selection | `Spots set A` | "central" spots: each is tried as one spot of a pair (e.g. `0`, `to10`, `[0,2,5]`) |
| | `Spots Set B (0 to MAXINDEXPROBED)` | partners of the pairs |
| | `Propose spots set A`: **`Zones intersects`**, **`Triplets`** (with tol. and nb spots), **`HKL classifier (ML)`** with `model...` | automatic choice of spots likely to have low hkl (gnomonic zone intersections, triplets of low-index directions, neural network) |
| | `set hkl of set A spots` | impose known hkl of a spot |
| Angles LUT Recognition | `Recognition Tol. Angle(deg)` (`AngleTolLUT`), `LUT Nmax` (`nlutmax`), `Apply Extinc. Rules` | |
| Materials | material list, `Refresh` | |
| Matching | `Matching Tol. Angle(deg)`, `Min. d-spacing`, `Energy max.`, `Matching Threshold` | matching rate of each candidate orientation |
| Filtering & Post Processing | `Merge` (keep one of symmetry-equivalent matrices), minimum nb of matched spots, `verbose level` | |
| | **`Start`** / **`Stop`** | run (stop keeps the solutions found so far) |
| | `Plot Best result` | plot exp. and simulated patterns of solutions above the minimum nb of matches |
| | `Write stats file`, `Saving parameters in config file` (`.irp`) | |

Results window (`ResultsIndexationGUI`): list of solutions (matching rate, nb of matches, UB); `Plot` opens the
refinement board of the selected solution; `Simul S3` simulates the solution.

### 7.5 Refinement board (`PlotRefineGUI`)

Overlay of experimental spots and simulated spots (red hollow circles) of one solution.

| Button / control | Effect |
|---|---|
| `Filter Exp. Data` | select the experimental spots plotted and used |
| **`AutoLinks`** | pairs exp./simulated spots closer than the angular tolerance |
| `Filter Links`, `Show Results` | boards to select pairs to refine with |
| `Use Intensity Weights` | weight residuals by intensity |
| strain checkboxes `a b c alpha beta gamma` / `Ts00…Ts22` | lattice parameters or deviatoric strain components refined |
| `Fit Global operator`, `Fit depth` | refine a general deformation operator; source depth (experimental) |
| **`Refine`** | least squares on the chosen pairs (orientation + strain) |
| `Replot`, `Undo Replot`, `Use fitting results` | update the simulation with the refined model |
| **`Accept Matching`** | spots within tolerance get the hkl of the nearest simulated spot and leave the list of spots to index (next grain) |
| `Store UBMat` | keep the refined UB in the session |
| **`Save Results`** | write the `.fit` file; `Auto Increment .fit file` avoids overwriting |
| `Draw Exp. Spot index` / `Draw Theo. Spot index` | labels on the plot |
| `Switch Coord.` | (2θ, χ) ↔ pixel (X, Y) |
| `Load Image`, `Logscale`, `Remove Background` | show the image under the spots (check for missed or wrongly fitted spots) |
| `Enter Matrix`, `Orient. 1/2/3` | set or compare orientations |
| `Add Noise` | add noise to simulated data (tests) |
| `show detector bands` | detector gaps |

### 7.6 Manual indexing (`ManualIndexFrame`)
Plot in 2θχ, gnomonic or pixel coordinates. Click two spots: their angular distance is compared with the LUT
(`Pick distance`, `Spot Size LUT`, `Consider only closest distance`); possible hkl pairs are listed; `set spot1 hkl`,
then candidate orientations are tested (`Matching Rate computed with filtered Data`). Tools: `Draw line` (zone lines),
`Select closest Exp. Spots`, `Show Exp. Spot Props`, `Show Spot Index`, `Load Image`, `Plot limits`. Use it for
difficult cases (few spots, large cells, unknown phase).

### 7.7 Laue simulator (Simulation → PolyGrains Simulation)
Tabs **Transforms**, **PredefinedTransforms** (slip systems), **Simulation**. `Add Grain` (material, orientation
from `Edit Matrix`), `Delete`/`DeleteAll`, transforms: `No rotation`, `Axis-angle Variation`, `General Transform`,
`No strain`, `Tensile axis`; geometry: `Reflection mode top`, `Reflection mode side +/-`, `Transmission mode`,
`Back Reflection mode`; `Simulate`, plot in `2ThetaChi`, `Gnomon`, `XYPixel`; `Show Exp. Data`, `Show Exp. Image`,
`Show Fluo. Det. Frame`; `Create .cor file` (simulated data to test indexing parameters), `Save File`. In the
simulation plot (`SimulFrame`): `Draw indices`, `GetAngularDistance`, `GetPixelDistance`.

Use cases: teaching; checking which spots fall on the detector for an orientation; simulating streaks from a
distribution of orientations (lattice rotation, slip); **creating test data** to validate indexing parameters.

### 7.8 Editors
- **Materials Editor**: list of materials sorted by name or lattice parameters, add a material (key, a, b, c, α, β,
  γ, extinction rule), saved in `materials.yaml`.
- **Edit Matrix**: enter/load orientation matrices (`.mat`), give names.
- **Edit UB, B, Crystal** (`B0matrixLatticeEditor`): build B0 from lattice parameters, apply a strain or a
  transformation, change extinctions.

### 7.9 FileSeries GUIs (legacy batch: `peaksearch`, `indexrefine`, `buildsummary`, `plotmap`, `mapanalyzer`)
- `peaksearch`: image folder, prefix/suffix, nb of digits, first/last index and step, output folder, **`.psp`
  file** (`Create .psp file` or load the one saved by the PeakSearch board), blacklist file → `START PEAK SEARCH`.
- `indexrefine`: `.dat`/`.cor` folder, `.det` file, `.fit` output folder, **`.irp` file** (parameters of the
  Autoindexation board), guessed matrices (`.mat`, `.ubs`), *Index n using n−1 results*, map shape, nb of CPUs.
- `buildsummary`: `.fit` folder → `*_SUMMARY_*.dat` (and `.hdf5`) with orientation, strain (crystal/sample), stress
  (`.stf` stiffness file), and a file `image index, x, y` (`Build file xy manually`).
- `plotmap`: summary file + xy file → maps of any column (`strain6_sample`, `stress6_sample`, Euler angles, …).

These are kept for compatibility; the YAML notebooks (§8) are the recommended way and can import `.psp` and `.irp`
files (`PB.import_pspfile`, `IB.config_from_irp`).

### 7.10 Other GUIs
- `plotmeshGUI`: maps of the counters (fluorescence, monitor, ROI counters, …) of BLISS/spec mesh scans; choose the
  scan, the counter, normalisation; quick view of the sample (where is the sample, where to make a Laue map).
- `show2DmapGUI`: reopen maps saved by the Mosaic & Monitor tab.
- `daxmgui` (`Daxm/DaxmAnalyzerGui.py`): legacy DAXM GUI (wire calibration, reconstruction); the notebooks of §8.6 are
  the current workflow.

## 8. Notebook and batch workflows

Copy the notebooks with `lauetools-copy -d my_folder`, then `jupyter lab my_folder/notebooks/...`. Principles common
to all workflows:
- **one YAML configuration file per map** (dataset): it is the only reference of the parameters; keep it next to
  the results (one file per analysis variant rather than values overwritten in the notebooks);
- images are only read; results go to `PROCESSED_DATA` (mirror of `RAW_DATA`) or `OUTPUT_ROOT`;
- **test on one image** (`test_image_index`), save the good parameters (`save_config(cfg, 'v2.yaml', params=...)`),
  then run the batch (local multiprocessing, or SLURM on the ESRF cluster: `EXECUTION = 'slurm'`/`'auto'`,
  partitions `magnifix`, `hpc6/7/8`, `nice`);
- steps already done are reloaded (`REDO = True` to recompute);
- first cell tagged `parameters`: runs with **papermill** (`papermill nb.ipynb out.ipynb -p CONFIG cfg.yaml -p NB_CPUS 64`).

```mermaid
flowchart TD
    Q[0_quickstart/laue_maps_quickstart] --> P[2_peaksearch/peaksearch_map]
    Q --> M[1_optional_mosaicgrainimaging/mosaic_grainimaging]
    P -->|PB.indexing_config| I1[3_indexing/01_index_refine]
    P --> I1b[01b_index_refine_substrate]
    P --> I1c[01c_index_refine_multimaterials]
    P --> I1d[01d_index_refine_neighbours]
    I1 & I1b & I1c & I1d --> I2[02_postprocess_maps]
    I2 --> I3[03_segmentation_grains]
    D1[x_daxm/1_wires_calibration] --> D2[2_quick_daxm] --> D3[3_quick_daxm_grid] --> D4[4_daxm_reconstruction]
```

### 8.1 Quickstart (`notebooks/0_quickstart/laue_maps_quickstart.ipynb`)
For new users, one settings cell: `EXP_ID` (proposal), `PARENT_PATH` (`/data/visitor` or `/data/bm32/inhouse`),
`KEY_MATERIAL`, optionally `SCAN_FILTER` (text `'ZONE3 -align'` or dict `include/exclude/logic/only_success`),
`NB_GRAINS`, `BLACKLIST`, `REFINEMENT_STEPS`, `PSPFILE`, `DETFILE` (`'auto'`: last `.det` acquired before the map —
**check the printed file**), `MODE = 'show'` (only read results).

Steps: (1) table of the maps of the experiment (from the BLISS `.h5`), choose one; (1b, option) browser of the patterns,
mosaic and grain imaging, grains without indexing; (2) `configs/peaksearch.yaml` and `configs/indexing.yaml`
written; (3) peak search test then all images; (4) indexing test then all images; (5) maps: quality, orientation (IPF),
grains, KAM, GROD; (6) the same for a series of maps (e.g. temperatures) with `MW.process_maps`.
Code: `LaueTools/map_workflow.py`.

### 8.2 Peak search of a map (`notebooks/2_peaksearch/peaksearch_map.ipynb`)
Input: images. Output: `.dat` and `.cor` files (`dat_folder`). Code: `peaksearch_batch.py` (`PB`).
`PB.new_config(...)` or copy `config_template.yaml`; `PB.import_pspfile(cfg, 'my.psp')` copies GUI parameters.
Large maps: `output: nbfiles_per_folder: 10000` → subfolders `images_0_9999/…`.
The last cell writes the indexing configuration (`PB.indexing_config`).

### 8.3 Indexing & refinement (`notebooks/3_indexing/`)

| Notebook | Use it when | Output |
|---|---|---|
| `01_index_refine` | one material, 1–n grains per image | `.fit` files, `allresults_<stamp>.pickle` |
| `01b_index_refine_substrate` | a substrate (single crystal) + a film/deposit | `fitfiles_substrate/`, `fitfiles_<material>/` |
| `01c_index_refine_multimaterials` | several phases | one folder per material, phase map |
| `01d_index_refine_neighbours` | large maps of large grains: guided by the UB of indexed neighbours (much faster, more robust) | `.fit` files |

Code: `indexing_batch.py` (`IB`), `indexing_sequence.py` (substrate/multi-material sequences),
`indexing_neighbours.py`. A configuration can be created without editing YAML:

```python
import LaueTools.indexing_batch as IB
IB.new_config('configs/my_experiment.yaml', cor_folder='/data/.../corfiles', prefix='img_', mapdims=[51, 51],
              fit_folder='/data/.../fitfiles', key_material='Al', nbGrainstoFind=1)
cfg = IB.load_config('configs/my_experiment.yaml')
IB.check_config(cfg)                      # misspelled keys raise an error
```

#### 8.3.1 Indexing advisor and its records of previous analyses (`indexing_advisor.py`)

**Goal**: a new user launches a *pertinent* analysis (not an optimised one) in a reasonable time. Notebook
`notebooks/0_quickstart/indexing_advisor.ipynb`, or in a terminal `lauetools-advisor` (questions) /
`lauetools-advisor --materials Zr,Cr --nb-points 14641 --grains-per-image 8 --resources local,jupyter-slurm,magnifix-h200 --classifier-models Zr,Cr`.
Everything runs without any external service: rules, cost model and records are in the package and in YAML files.

**Questions**: materials, substrate, images of the map, grain size in map steps (or `single_crystal`), grains per image
and in the map, exposure (`normal`, `low`, `very_low`) and exposure time, spots per image, detector, profile (A, B, C or
`auto`), resources (`auto` or among `local`,
`local_gpu`, `workstation`, `jupyter-slurm`, `magnifix`, `magnifix2`, `magnifix3`, `magnifix-h200`, `magnifix-l40s`,
`hpc6/7/8`, `nice`; the SLURM ones need `jupyter-slurm`), materials with a trained classifier model, twins, time
budget (`max_wall_hours`, default 12 h).

**Who runs the analysis, and on which computer** (`profile`, `detect`; `lauetools-advisor resources` tests this
computer, also the first cells of the notebook):

| profile | user | resources the advice may choose |
|---|---|---|
| A | external user in a home laboratory | this computer: its cpus, its GPU if torch can use it |
| B | external user on ESRF resources | `local` (jupyter-slurm session, 64 cpus on hpc6...; VISA / docker instance, 32 cores, GPU or not), SLURM `nice`, `hpc6/7/8` |
| C | BM32 staff | B + `workstation` (shared GPU workstation of the beamline), `magnifix` cpu nodes (1 to 3), `magnifix-h200`, `magnifix-l40s` |

The host name of the shared workstation is written neither in the code nor in the documentation: the staff give it
at start, with the setting `WORKSTATION` of the notebook, `ADV.set_workstation('name')`, `lauetools-advisor
--workstation name` or the environment variable `LAUETOOLS_WORKSTATION`. Without it the resource `workstation` can
still be chosen by its generic name, but this computer is never recognised as the workstation.

`detect_resources()` measures, in a few seconds: cpus available (affinity, quota of a container or of a SLURM job,
at most one worker per GB of memory), the GPU (torch CUDA, checked by a small computation; a GPU seen by
`nvidia-smi` only is reported), SLURM (`sbatch` here, or through ssh to `LAUETOOLS_SLURM_SUBMIT_HOST`) with the
partitions and the GPUs open to the groups of the user, and the speed of one core (one matching rate timed; ×1 =
the shared workstation, where the cost model was calibrated). It guesses the profile (staff groups `bm32` /
`all-bl-staff`, or this computer is the workstation → C,
ESRF machine or jupyter-slurm session → B, else A). With `detect=True` (default answer `auto` of the questions)
the resources are those of the profile reachable from here, `NB_CPUS` is the number of cpus usable and the local
wall times are scaled by the speed of the core. A resource not open to the profile is dropped with a warning. A
B or C user on a computer without SLURM gets, for a long map, the time it would take from a jupyter-slurm session.
The advice file keeps the profile and the computer (without its name); with the hklclassifier,
`proposal device` is `cuda` or `cpu` according to the resource. Profile A: copy the images (or the `.cor` files)
to your computer and set `RAW_DATA_FOLDER` and `OUTPUT_ROOT` in the notebook.

**Decision, in this order**

1. *Workflow of the map* (rules of chapter 38 of the reference manual): single crystal → known UB; grains larger than
   `big_grain_steps` map steps (or distinct orientations / images < 0.1), one phase → seeds + neighbours (notebook 1d);
   large cell, or several phases with large grains → a subset of the images, then grain-cluster refinement; otherwise
   every image is indexed.
2. *Method of indexing an image*: few grains and a cheap material → most intense spots; crowded (more than 3 grains or
   500 spots) or costly cell (candidates per pair L(3) > 50) → hklclassifier if a model exists, pairs then refine if a
   model exists and the map is large, else zones + triplets. **Records** of previous analyses of the same materials
   (grains per image within a factor 2) come before these rules: a method that worked (`good`) is proposed again with
   its parameters, a failed one is replaced (by a `partial` one if any), their spots and times per image replace
   the estimates. Records never change the workflow of step 1.
3. *Resource*: the time per image (cost model or records) gives the cpu time of the map; each resource gives a wall
   time (cpus × 0.8, ×3 for CNN methods on a GPU). This computer if < 30 min, else the smallest SLURM resource that
   is fast enough; GPU nodes for the CNN methods.
4. *Time budget*: if the best resource needs more than the budget, cheaper workflows are tried (pairs then refine on
   cpu or GPU nodes, seeds + neighbours, subset then grain-cluster refinement) and the first one within the budget is
   proposed, with the reason. If none fits, the advice says what to add (SLURM, GPU, a classifier model, a part of
   the map).

**Files written for the notebooks** (no manual editing of YAML): `write_advice(adv, 'configs/indexing.yaml')`
(notebook option `WRITE = True`, or `lauetools-advisor ... --config configs/indexing.yaml --write`) writes, without
overwriting anything,

- `indexing_advised.yaml`: the configuration of the map with the changes of the advice (sets A and B, `nlutmax`,
  acceptance above the chance level, `solution_criteria`, neighbours settings, images of a subset ...);
- `advice_<notebook>.yaml`: the settings of the first cell of the recommended notebook (`CONFIG` = the new file,
  `EXECUTION`, `NB_CPUS`, SLURM machine, time and chunks; 1b: substrate and sample settings; 1c: `STEPS` and limits
  of grains; 1d: `SEEDS`, `NEIGHBOURS`, machines). In notebooks 1, 1b, 1c and 1d set only `ADVICE = '<that file>'`:
  its values replace the settings of the first cell (and of the SLURM cell). For pairs then refine the file gives the
  arguments of `indexing_pairs_refine.index_map()` / `submit_map()`. Values only the user knows (UB matrix of a test
  image, path of a classifier model) are listed in `to_fill`.

**Records (the knowledge of the advisor)**: YAML files read in this order, a later one overriding the materials, rules
and records of the same `id` of an earlier one:

| file | content | who updates it |
|---|---|---|
| `LaueTools/advisor_records.yaml` (package) | reference records (benchmarks, anonymized), measured materials | maintainer, by hand, at a release |
| files of `LAUETOOLS_ADVISOR_DB` (`:`-separated) | records of a team (e.g. a file on the beamline disk) | `lauetools-advisor records merge` |
| `~/.lauetools/advisor_records.yaml` | personal records | indexing notebooks, `records harvest --add` |

A record (fields: `indexing_advisor.RECORD_FIELDS`) describes one way of indexing one kind of data: materials,
substrate, detector, exposure time, images, grains per image, spots per image, method and main parameters, resource,
cpus, cpu time per image, wall time, indexed fraction, recall, median indexed spots and pixel deviation, **outcome**
(`good`: would use it again, `partial`: slow or incomplete, `failed`) and a comment. The most useful pieces of
information, in this order: the outcome and its reason, the true grains per image, the measured times, the spots per
image for an exposure time and detector, the recall, the constants of new materials, the causes of failures.

Records contain numbers only: **no proposal id, sample name, date or path**. `check_record()` refuses texts that look
like them (same pattern as the commit check of the repository); the description is the kind of data ("Zr alloy with
Cr coating, crowded patterns").

**Maintenance without any assistant** (`lauetools-advisor records ...`, functions of the same names in python):

```bash
lauetools-advisor records files                       # files read, in order
lauetools-advisor records list --materials Zr         # records as a table
lauetools-advisor records summary                     # per materials and method: outcomes, grains, time, recall
lauetools-advisor records harvest configs/indexing.yaml --outcome good --description "Cu polycrystal" \
        --nb-cpus 64 --wall-time 1800 --add            # record of an indexed map (no path kept)
lauetools-advisor records set cu-lut_intense-1497 outcome=partial comment="slow beyond 3 grains"
lauetools-advisor records remove cu-lut_intense-1497
lauetools-advisor records check                       # all the files: YAML, ids, fields, privacy, rules
lauetools-advisor records merge ~/.lauetools/advisor_records.yaml /path/of/team_records.yaml
lauetools-advisor material Ti --add                   # candidates per pair L3, L4 and spots of a new material
```

At the end of notebooks 1, 1b, 1c and 1d the section *Record this analysis* does the harvest (`RECORD_OUTCOME`,
`RECORD_DESCRIPTION`, `RECORD_ADD`). Curation at a release: `records summary` on the team file, copy the
representative and anonymized records into `LaueTools/advisor_records.yaml` by hand, `records check` on it (the CI
test `tests/test_advisor_records.py` checks it too).

**Tuning the rules without changing the code**: a section `rules:` in a team or personal file changes the thresholds
of `indexing_advisor.RULES`, e.g.

```yaml
rules: {crowded_grains_per_image: 4, local_max_wall_s: 3600, max_wall_s: 28800}
```

(`crowded_grains_per_image`, `crowded_spots_per_image`, `large_L3`, `big_grain_steps`, `distinct_orientations_ratio`,
`record_max_score`, `fit_time_s`, `local_max_wall_s`, `slurm_chunk_s`, `max_wall_s`).

### 8.4 Post-processing (`02_postprocess_maps`) and segmentation (`03_segmentation_grains`)
- **Quality maps** (`MW.quality_maps`): nb of indexed spots, mean pixel deviation, matching rate; points with fewer
  than `MinimumNbIndexedSpots` spots or `pixdev > LargestMeanPixelResidue` are masked (map *why masked*).
- **Strain** maps (crystal and sample frames, equivalent strain), **lattice parameters**, **stress** (σ<sub>zz</sub> = 0),
  **orientation**: IPF colour maps along x, y, z of the sample (`laue_group`: m-3m, 6/mmm, -3m1, 4/mmm, mmm, auto),
  pole figures, misorientation to a reference point (`reference_image_index`).
- **Segmentation** (`orientationclustering.py`): grains = clusters of neighbouring map points misoriented by less than
  `threshold` (deg, default 1°, symmetry taken into account), `min_cluster_size`, `connectivity` 4/8;
  `split_non_compact_clusters`; **KAM** (kernel average misorientation, neighbours up to `max_angle` = 2°),
  **GROD** (deviation from the grain reference orientation), boundary maps with misorientation (Σ3 twins detected),
  grain statistics, interactive grain browser.

### 8.5 Mosaic and grain imaging without indexing (`notebooks/1_optional_mosaicgrainimaging/`)
ROIs on chosen Laue spots (picked, most intense peaks, or a regular grid): **mosaic** = the pixels of each ROI in every
image arranged as the map (shows spot shape changes, rotations, streaks); **grain imaging** = map of the max/mean
intensity of each ROI → grains appear as regions where a spot is lit; ROIs lit at the same map points are grouped into
grains (`QL_GRAINS_*` parameters: `NSIGMA`, `MIN_JACCARD`, `MIN_ROIS`…). Fast first look before (or instead of) indexing,
e.g. for phases with unknown structure. Code: `grainimaging.py`, `scripts/roicountersplot.py`.

### 8.6 Depth-resolved Laue (DAXM) (`notebooks/x_daxm/`)
A wire (or several) scanned above the sample shadows the scattered rays; the image at which a spot disappears gives
the depth of its source along the beam. Notebooks: `1_wires_calibration` (Ge or sample wire scan; fluorescence
refinement), `2_quick_daxm` (dips → depth of each spot, `.cor` per depth slice), `3_quick_daxm_grid` (all scans of a
grid, depth layers, indexing, 3D grains, voxels), `4_daxm_reconstruction` (pixel intensity vs depth). Key parameters
(`config_template.yaml`): `boxsize`, `boxsize_probe`, `low_fraction`, `min_edge_fraction`, `min_snr`, `ybeam_range`,
`max_mismatch`, `slice_step`, `sample: tilt`, `detector_offset`. Units: `ybeam` in µm along the beam,
depth = ybeam · sin(tilt). See `notebooks/x_daxm/README.md`.

## 9. Decision parameters: reference, effects and examples

Parameters are named as in the YAML files (`peaksearch:` and `indexing:` sections; `dict_indexrefine` sub-section).
Defaults: `peaksearch_batch.DEFAULT_CONFIG`, `indexing_batch.DEFAULT_CONFIG`.

### 9.1 Peak search

| Parameter | Default | Effect of increasing it | Typical choice |
|---|---|---|---|
| `background` | `auto` | — (`auto`: minimum filter of the image; `null`: raw; or a background image) | `auto` |
| `formulaexpression` | `A-1.1*B` | stronger background subtraction | keep |
| `local_maxima_search_method` | 0 | 0 threshold, 1 array shift, 2 convolution | 0 with `background: auto`; 2 for strongly varying background |
| **`IntensityThreshold`** | 200 | fewer, stronger peaks; faster | 3–10 × noise of the background-subtracted image (use `ShowHisto`) |
| `thresholdConvolve`, `paramsHat` | 200, [4,5,2] | (method 2) fewer blobs | from the histogram of the convolved image |
| **`PixelNearRadius`** | 5 | close peaks merged (one kept) | ≈ 1–2 × spot size; larger for streaky spots |
| `boxsize` | 3 | larger fitted region (half size) | 3–5 sharp spots; 7–15 broad/streaked |
| `fit_peaks_gaussian` | 1 | 0 none, 1 gaussian, 2 lorentzian | 1 |
| **`FitPixelDev`** | 6 | accepts fits far from the local maximum | 2–6; small values reject doublets/streaks |
| **`PeakSizeRange`** | [0.65, 3] | accepts broader peaks | rejects hot pixels (too small) and diffuse blobs (too big) |
| `Saturation_value` | detector | peaks above are rejected (`null`: detector saturation) | keep; saturated peaks bias positions |
| `NumberMaxofFits` | 5000 | allows more local maxima | if exceeded **no peak is fitted**: raise the threshold |
| `npixels` | 0 | removes peaks near module gaps | 2–5 on sCMOS/EIGER |
| `blacklist_file`, `maxPixelDistanceRejection` | null, 10 | spots of a file removed (e.g. substrate) | |
| `exclusion_boxes` | [] | rectangles excluded `[[Xc, Yc, hw, hh]]` | beamstop, gaps, shadow |

**Examples**
- *Single crystal / large grains, sCMOS*: method 0, `background: auto`, `IntensityThreshold: 300`, `boxsize: 3`,
  `PeakSizeRange: [0.65, 3]` → 50–200 peaks per image.
- *Deformed metal (streaked spots)*: `PixelNearRadius: 10`, `boxsize: 7`, `FitPixelDev: 8`, `PeakSizeRange: [0.65, 6]`;
  accept that positions of streaks are less precise (lower weight of these spots in the strain, §12).
- *Thin film on single-crystal substrate*: `blacklist_file:` the `.fit` (or `.dat`) of the substrate pattern,
  `maxPixelDistanceRejection: 3`; or keep all spots and use the substrate sequence (§9.3).
- *Fluorescent sample (high, smooth background)*: `background: auto` is essential (Figure 7.1); method 2 also works.

### 9.2 Indexing and refinement

How indexing works (`indexingSpotsSet`): for each pair (spot of set A, spot of set B), the angle between their **q**
vectors is looked up in the LUT of angles between reciprocal lattice directions up to index `nlutmax`
(tolerance `AngleTolLUT`). Each hkl assignment gives a candidate UB; its **matching rate** (percentage of simulated
spots up to `e_max_MR` that have an experimental spot within `MATCHINGRATE_ANGLE_TOL`) is computed; the best
candidates (`MinimumNumberMatches`, `MinimumMatchingRate`; exploration stops at `stop_Nb_Matches`) are **refined**:
spots are linked within the tolerances of `list matching tol angles` (decreasing), orientation and 5 strain parameters
are fitted by least squares on the pixel positions, the links are rebuilt, and so on. Indexed spots are removed and
the next grain is searched (`nbGrainstoFind`).

| Parameter | Default | Role / effect | Advice |
|---|---|---|---|
| `key_material` | — | reference cell, extinctions | exact phase; for alloys/solid solutions give approximate a, b, c (ratios matter) |
| `e_min`, `e_max` | 5, 22 keV | band pass of the simulation for refinement | detector/beam band pass; larger e_max = more (high hkl) spots linked |
| `e_max_MR` | 19 | band pass for matching rate & first refinement step | a bit below e_max: fewer, more reliable (low hkl) spots |
| `nbGrainstoFind` | 1 | grains per image | expected nb + 1; extra searches cost time |
| **`central spots indices`** (set A) | 10 | spots tried as the first of a pair: `n`→0…n−1, `'to12'`, `'80to90'`, list; or `zones`, `triplets`, `zones+triplets`, `neighbours`, `intense+neighbours`, `hklclassifier` | most intense spots (`10`), or `zones` for many-grain images, `hklclassifier` for speed |
| **`MAXINDEXPROBED`** (set B) | 25 | partners 0…n (or `spots set B`) | 20–40; larger if many grains/spurious spots |
| **`nlutmax`** | 4 | max Miller index in the LUT | 3–4 cubic; 5–6 for large cells (many spots of high hkl); larger = slower and more false candidates |
| **`AngleTolLUT`** | 0.2° | tolerance of angle recognition | 0.1–0.5; increase for distorted/strained or poorly calibrated data |
| `MATCHINGRATE_ANGLE_TOL` | 0.2° | tolerance for the matching rate | 0.2–0.5 |
| `MinimumMatchingRate` | 5 % | candidates (or previous UB) below are dropped | 5–20 |
| `MinimumNumberMatches` | 10 | minimum links to keep a candidate | ≥ 8–15 (§11) |
| `stop_Nb_Matches` | 40 | stop exploring when a solution reaches it (speed) | ~1/3 of the expected nb of spots |
| **`list matching tol angles`** | [0.2, 0.15, 0.1] | tolerance of each refinement step | decreasing; last 0.05–0.1 for sharp spots, 0.2 for broad ones |
| `MatchingRate_List` | [2, 2, …] | min matching rate to go on refining at each step | |
| `refinement_steps` | null | `[[e_max, tol, min nb], …]` ramp, e.g. `IB.refinement_ramp(19, 27, 3, (0.3, 0.1), (10, 15))` | low symmetry, large cells, high strain |
| `solution_criteria`, `solution_max_pixdev`, `solution_reject` | null, 1.0, false | after indexing, the solution must pass steps `[e_max, tol, min nb]` and a max pixdev (§11) | recommended for maps |
| `UseIntensityWeights` | false | weight residuals by intensity | true for weak noisy spots; false for strain precision on saturated/streaky data |
| `blacklist`, `blacklist_tolerance` | null, 2 px | spots removed before indexing | substrate spots |
| `depth` | 0 µm | parallax correction of a source below the surface (top geometry) | DAXM / known depth |
| `usepreviousUB` | false | `fromfitfile`, names of `ub_matrices`, `neighbours`: try known orientations first | maps of large grains, re-refinement |
| `skipindexing` | false | only refine `usepreviousUB` matrices | re-refinement with other parameters |
| `ignorefitfileresults`, `fit_acceptance` | true, — | resume a batch, re-index only poor results | |

**Example configurations**

```yaml
# (a) large-grain cubic metal (Al), 1-3 grains per point
material: {key_material: Al}
indexing:
  e_max_MR: 19
  e_max: 22
  nbGrainstoFind: 3
  solution_criteria: [[19, 0.2, 15], [22, 0.1, 20]]
  dict_indexrefine: {central spots indices: 10, MAXINDEXPROBED: 30, nlutmax: 4, AngleTolLUT: 0.2,
                     list matching tol angles: [0.2, 0.15, 0.1], MinimumNumberMatches: 12}
run: {usepreviousUB: neighbours}      # or notebook 1d
```

```yaml
# (b) low symmetry / large cell (monoclinic ZrO2, NiMnGa martensite...)
indexing:
  refinement_steps: [[19, 0.3, 10], [23, 0.2, 12], [27, 0.1, 15]]
  dict_indexrefine: {central spots indices: zones, proposal nb spots: 10, nlutmax: 5, AngleTolLUT: 0.3,
                     MAXINDEXPROBED: 40}
```

```yaml
# (c) film (Al) on a sapphire substrate, sequence: substrate first, then the film
sequence:
  strategy: ordered
  steps:
  - {name: substrate, key_material: Al2O3, folder: substrate, nbGrainstoFind: 1, usepreviousUB: [Al2O3_ref],
     accept: {min_nb_indexed: 20, min_matching_rate: 20, max_pixdev: 1.}}
  - {name: film, key_material: Al, nbGrainstoFind: 3, e_max_MR: 19, e_max: 27}
ub_matrices: {Al2O3_ref: [[...], [...], [...]]}
```

### 9.3 Sequences (substrate, several materials)
`sequence: strategy`: `ordered` (steps in order; `next: always | if_found | if_not_found`), `round_robin` (one grain of
each material per round), `best_of` (the material that indexes most, `best_of_criterion: nb_indexed | matching_rate`);
`max_grains`, `max_grains_per_material`, `min_gain_indexed_spots`; per step: `key_material`, `folder`,
`nbGrainstoFind`, `usepreviousUB`, `dict_indexrefine` changes, `accept: {min_nb_indexed, min_matching_rate, max_pixdev}`.

### 9.4 Indexing guided by neighbours (`run: neighbours:`)
`seed_step` (or `seed_spacing` in µm, `seed_grid` rectangular/hexagonal): seeds indexed from scratch; every other point
first tries the UB of indexed points within `radius`, then the `library_size` most frequent orientations;
accepted with `min_nb_matches` (30) indexed spots (and `min_matching_rate`), else indexed from scratch.
`dispatch: front` (from the seeds outwards). `reference_UBs`: orientations tried everywhere (e.g. substrate).

### 9.5 Post-processing and segmentation

| Parameter | Default | Meaning |
|---|---|---|
| `MinimumNbIndexedSpots` | 20 | mask points with fewer indexed spots |
| `LargestMeanPixelResidue` | 0.6 px | mask points with larger mean pixel deviation |
| `grainindex` | 0 | which `_g<n>.fit` file |
| `symmetry`, `laue_group` | auto | misorientation symmetry; IPF colour key |
| `threshold` (segmentation) | 1° | max misorientation between neighbours of a grain: 0.5° for nearly perfect crystals, 2–5° for deformed metals |
| `min_cluster_size` | 10 | grains smaller (points) are discarded |
| KAM `max_angle`, `connectivity` | 2°, 8 | neighbours above `max_angle` (boundaries) ignored |

---

# Part III — Practical guide

## 10. Handling, reducing, analysing and visualising your data

### 10.1 Before and during the beamtime
1. **Calibrate** the detector with a Ge (or Si) single crystal at the sample position, and **again each time the
   detector, the beam or the sample height reference changes**. Record a calibration pattern at the start and at the
   end of the beamtime (drift check). Several calibration images at slightly different positions give an estimate of
   the calibration uncertainty (§12.2, §12.3 recipe 4).
2. Record a **reference** where possible: unstrained region, powder or annealed piece of the same material, substrate
   far from the film — it gives the "zero" of strain under your exact conditions (§12.3, recipe 3).
3. Note the sample tilt (40° on BM32), motor conventions, temperature (lattice parameters), composition.
4. During a map: browse images live (`Auto index+1` in the PeakSearch board, or the quickstart browser), check one
   indexing per map.

### 10.2 Data organisation (ESRF)
`/data/visitor/<proposal>/bm32/<date>/RAW_DATA/<sample>/<dataset>/scan0001/img_####.tif` + BLISS `.h5` per dataset.
Results: `PROCESSED_DATA/<sample>/<dataset>/scan0001/` with `configs/`, `corfiles/`, `fitfiles/`, `grainimaging/`,
`daxm/`. Never write into `RAW_DATA`.

### 10.3 Reduction: from images to peak lists
1. Open a typical image (main GUI or quickstart browser); check the detector label, the intensity scale (`ShowHisto`),
   saturated spots, background.
2. Tune the peak search on **a few representative images** (strong grain, weak grain, edge of the sample, empty
   point). Aim for *all visible spots and very few false ones*; more is not better.
3. Save the `.psp` (GUI) and import it in `peaksearch.yaml`, or tune `params_test` in the notebook.
4. Run the batch; check the **number of peaks per image map** (a sudden drop = beam lost, sample edge, threshold
   issue).
5. Convert to `.cor` with the right `.det` (done by the batch when `scan: detfile` is set).

### 10.4 Analysis: from peak lists to orientations and strain
1. Index one image in the GUI (Autoindexation) or `IB.index_refine` on `test_image_index`; look at the overlay
   (simulated circles on experimental spots, checklist of §11.2).
2. Choose the parameters of §9.2 for your case; set `solution_criteria`.
3. Test 5–10 images of different kinds, then the batch.
4. For maps of large grains, re-run with `usepreviousUB: neighbours` (notebook 1d) or `fromfitfile` + `skipindexing`
   to refine all points of a grain with the same parameters.
5. For strain: optionally refine again each grain with a fixed set of reliable reflections
   (`IB.grain_spots_selection`, `reference_reflections`, `spot_quality`) — removes artefacts due to spots appearing
   and disappearing from one point to the next (§12.7).

### 10.5 Visualisation
| What | Tool |
|---|---|
| Raw pattern, spots, ROI profiles | PeakSearch board, quickstart browser |
| Spot intensity maps (no indexing) | Mosaic & Monitor, `mosaic_grainimaging`, `plotmeshGUI` |
| Quality (nb spots, pixdev, matching rate) | `MW.quality_maps`, notebook 2 |
| Orientation | IPF maps along sample x, y, z, pole figures (`MW.orientation_maps`, `MW.pole_figures`) |
| Misorientation, grains | notebook 3: cluster map, KAM, GROD, boundaries, interactive grain browser |
| Strain / stress / lattice parameters | notebook 2 maps (choose a symmetric colour scale centred on 0, clip at 2–98 % percentiles); `plotmap` (summary files) |
| Unit cell of a grain in the lab | `unitcellview.CellBrowser` |
| 3D grains (DAXM) | `grains3d` browsers |

Plotting advice: always show the **masked points** (black) and the **mask criteria**; for strain use a diverging
colour map centred on 0 and indicate the unit (10⁻³ or 10⁻⁴) and the **frame**; show the histogram next to the map;
give the error bar of §12 in the caption.

### 10.6 Reproducibility and sharing
Keep the YAML files (they contain every decision parameter), the `.det`, the material definition (`mymaterials`) and
the LaueTools version (`python -c "import LaueTools; print(LaueTools.__version__)"`) with the results. Notebooks can
be exported to HTML with anonymisation (`python -m LaueTools.scripts.notebook_to_html nb.ipynb --anonymize`).

---

# Part IV — Quality

## 11. Evaluating the reliability of indexing and refinement

An indexing is a hypothesis: "these spots are the (hkl) reflections of this crystal with this orientation". Several
independent indicators must agree.

### 11.1 Indicators

| Indicator | Where | Good | Suspicious |
|---|---|---|---|
| **Nb of indexed spots** N | `.fit` header, quality maps | ≥ 20–30 (cubic, sCMOS); large fraction of the strong spots | < 10–12: any orientation can match a few spots by chance |
| **Mean pixel deviation** (pixdev) | `#Mean Deviation(pixel)` | 0.1–0.3 px sharp spots; < 0.5 px deformed | > 0.6–1 px: wrong hkl, wrong calibration, mixed grains, streaks |
| **Matching rate** (%) | Autoindexation, `.fit`, results | high compared to other candidates; stable when tolerance decreases (Figure 11.2) | rate increasing steadily with tolerance; several candidates with similar rates |
| Strongest spots indexed | overlay | the 10 most intense spots are indexed (or belong to another grain) | intense spots left unindexed |
| Low-index spots | hkl list | low hkl at zone intersections, energies within band pass | many high hkl only, energies at the band limits |
| `solution_criteria` | result info (`g0 criteria pass [18keV/0.2deg:123, ...]`) | passes all steps | fails the last (tight) step |
| Spatial consistency | orientation map | smooth within grains, same UB as neighbours | isolated points with random orientation ("salt and pepper") |
| Strain magnitude | `.fit`, maps | physically plausible (≲ few 10⁻³ elastic) | > 10⁻² usually means wrong indexing / wrong material / pseudo-symmetry |
| Residuals pattern | pixel residual vectors X−X<sub>theo</sub> | random | systematic (radial, rotational): calibration or source position error |

![Matching rate vs tolerance](figures/matchingrate_tolerance.png)

*Figure 11.2 — Matching rate of the true orientation (simulated Ge, 70 % of spots detected + 30 spurious spots) and of
an orientation 4° off. The true solution reaches its plateau already at 0.1°; a wrong one gains matches only by chance
when the tolerance grows. Always judge a matching rate at a small tolerance (≤ 0.2°).*

### 11.2 Checklist for one image
1. Overlay simulated spots on the **image** (PlotRefine: `Load Image`), not only on the peak list.
2. Are all strong spots explained (by this grain or another one)? Unexplained strong spots → missing grain or phase.
3. pixdev and N within the ranges above; pixdev spread uniform over the detector (no region with large residuals).
4. Change the indexing parameters (set A, `AngleTolLUT`, `nlutmax`): **the same UB must come back** (modulo symmetry).
5. Re-refine with tighter tolerance and higher e_max (`solution_criteria`): N should *increase* (more high-energy
   spots matched) and pixdev stay low.
6. **Pseudo-symmetry**: for nearly cubic tetragonal/orthorhombic cells (c/a ≈ 1), hexagonal with c/a ≈ √(8/3), twins
   and superstructures, two (or more) hkl assignments fit nearly equally: compare their N and pixdev, check
   extinctions-sensitive spots, use the right `extinction rules`, and look at the strain (a wrong variant gives a
   large, systematic fake strain ≈ the cell distortion).
7. **Wrong material** gives few matches with large strain; test the alternatives (several `key_material`, notebook 1c).
8. **Two grains with close orientations** (sub-grains, < 0.5°) may be merged in one solution: spot doublets, large
   pixdev on some spots; reduce tolerances, use `nbGrainstoFind` > 1.

### 11.3 For a map
- Quality maps (N, pixdev, matching rate), with histograms; choose `MinimumNbIndexedSpots` and
  `LargestMeanPixelResidue` from the histograms (the bimodal valley between good and bad points).
- `IB.verify_solution()` on a sample of points; `IB.central_spots_statistics()` tells which spots of sets A/B
  produce the solutions (tune set A/B for speed).
- Indexing guided by neighbours + re-indexing from scratch on a subset: compare.
- Grain segmentation: isolated one-point grains, very high KAM at random points = indexing noise.
- Grain boundaries: misorientation axis/angle consistent with known relations (twins Σ3 = 60°<111> in fcc…).

### 11.4 Reliability of the refinement (strain) itself
- Degrees of freedom: 8 parameters (3 rotations + 5 strain) fitted to 2N coordinates: N ≥ 20 is a minimum for strain,
  N ≥ 40 recommended; spots must be **spread over the detector** (small angular coverage → correlated parameters).
- Watch for spots with large individual pixdev (doublets, streaks, overlap with another grain, near detector gaps,
  saturated): remove them (`spot_quality`) and refine again; the strain should not change by more than its error bar.
- Strain components with poor sensitivity (geometry-dependent) show larger scatter in maps: compare the standard
  deviation of each component in a homogeneous region.

## 12. Uncertainty and error bars of strain and lattice parameters

Strain from Laue patterns is a small difference of angles: ε ≈ 10⁻⁴ corresponds to ≈ 0.006° ≈ 0.1 pixel at 77 mm
with 73 µm pixels. Uncertainty has a **random** part (noise of spot positions, decreasing with the number of spots)
and a **systematic** part (calibration, source position, reference lattice parameters, model), which is usually
dominant for absolute values but **cancels largely in relative values** (strain variations within a map measured with
the same calibration).

### 12.1 Sources of uncertainty

| Source | Type | Order of magnitude | How to reduce / evaluate |
|---|---|---|---|
| Spot position noise (fit, counting statistics, spot shape) | random | σ = 0.05–0.3 px → 0.3–2 ×10⁻⁴ with 20–40 spots (Fig. 12.1) | longer exposure, better fit (`boxsize`), discard bad spots; Monte Carlo/bootstrap |
| Number and angular spread of spots | random (scales the above) | ∝ 1/√N; poor coverage inflates some components | larger e_max, more grains on detector centre, more spots |
| Asymmetric / streaked / split spots | systematic per spot | up to several px | `spot_quality(max_dev, max_elongation, min_isolation)`, fixed reference reflections |
| Overlapping spots of other grains, harmonics | outliers | px | reduce tolerance, isolation criterion |
| **Detector calibration** (dd, xcen, ycen, xbet, xgam) | systematic (bias common to a map) | 0.1 mm on dd → ≈ 8×10⁻⁴; 1 px on xcen/ycen → ≈ 7×10⁻⁴; 0.01° on xbet/xgam → ≈ 0.8×10⁻⁴ (Fig. 12.2) | many spots spread on the detector, several calibration images, check residual strain of the reference |
| **Source position** (depth, sample height, surface roughness, sample ≠ calibration position) | systematic | a shift s along the beam moves spots by ≈ s/pixel along Y: 73 µm ≈ 1 px ≈ 7×10⁻⁴; 10 µm depth (normal to surface, 40° tilt) ≈ 0.2 px ≈ 1.4×10⁻⁴ | calibrate at the sample height; DAXM depth; `depth` parameter; same height for reference and sample |
| Pixel size, detector distortion, module gaps | systematic | depends on detector | use the pixel size of the `.cor` file (3.2.22 fix: a wrong pixel size gave up to 1.3 % fake strain!), distortion correction |
| Reference lattice parameters (temperature, composition, alloying) | systematic, only on the *reference* | Δ(c/a)/(c/a) directly enters the deviatoric strain | use a reference measured under the same conditions; report c/a variations relative to it |
| Wrong material symmetry / extinctions | systematic or failure | — | §11.2 |
| Hydrostatic part (σ<sub>zz</sub> = 0 assumption, elastic constants) | model | can exceed the measured deviatoric part | state the assumption, compare with an energy measurement where available |
| Depth averaging (penetration 10–100 µm, gradients) | physical | — | DAXM, compare low/high energy spots |

![Random error](figures/strain_error_montecarlo.png)

*Figure 12.1 — Random error of the deviatoric strain (Monte Carlo: simulated strain-free Ge grain, random gaussian
noise σ on the X and Y positions of N spots, orientation + 5 strain parameters refined). Left: mean standard deviation
of the six components ∝ σ/√N — 10 spots at σ = 0.2 px: 2.4×10⁻⁴; 40 spots: 0.8×10⁻⁴; 80 spots: 0.4×10⁻⁴. Right: 300
trials, σ = 0.2 px, 40 spots: normal components scatter about twice as much as shear components.*

![Systematic error](figures/strain_bias_calibration.png)

*Figure 12.2 — Systematic error: a strain-free Ge pattern refined with one wrong calibration parameter gives a fake
equivalent strain, linear in the error and nearly independent of the orientation: about 8.5×10⁻⁴ per 0.1 mm on dd,
7×10⁻⁴ per pixel on xcen or ycen, 0.8×10⁻⁴ per 0.01° on xbet or xgam (sCMOS, dd = 77 mm). An error on ycen is
equivalent to the source moving along the beam (depth, sample height).*

### 12.2 Error bars from the covariance of the refinement (`strain_uncertainty`)

The strain refinement does not fit strain components: it fits 8 parameters (5 terms of an upper triangular distortion
V and 3 small rotations, UB = R(θ₃)R(θ₂)R(θ₁)·UB_start·V). Their covariance comes from the jacobian J of the residues
(dx, dy) of the N spots, Cov_p = s²(JᵀJ)⁻¹ with s² = Σr²/(2N − 8), and is propagated to every result by the jacobian
G of the LaueTools functions that write the `.fit` file (Cov_f = G·Cov_p·Gᵀ): deviatoric strain in the crystal frame
(x ∥ a, z ∥ c*) and in the sample frame, equivalent strain, b/a, c/a, α, β, γ, orientation, and, with σ_zz = 0, full
strain, hydrostatic strain and stress.

Sample frame (`sample2` of the `.fit` files), written in the LaueTools frame (x_LT ∥ incoming beam, z_LT up):
X_s = (cos 40°, 0, sin 40°) lies in the sample surface and projects on the incoming beam (y_beam of the BM32 frame);
Y_s = y_LT, horizontal and perpendicular to the beam; Z_s = (−sin 40°, 0, cos 40°) is the outward surface normal.
Motors: yech = X_s, xech = −Y_s, zech = Z_s.

```python
from LaueTools import strain_uncertainty as SU
res = SU.fitfile_uncertainty('fitfiles_Cu/img_0468_g0.fit')        # random part, ~20 ms
SU.print_uncertainty(res)
cal = SU.calibration_covariance('calib_Ge.fit', key_material='Ge')  # 5x5 covariance of dd, xcen, ycen, xbet, xgam
res = SU.fitfile_uncertainty('fitfiles_Cu/img_0468_g0.fit', calib_cov=cal['cov'], depth_sigma=10.)  # + systematic
table = SU.fitfolder_uncertainty('fitfiles_Cu', nb_cpus=8)          # one row per .fit file, <quantity>_err columns
SU.misorientation_noise(res['random']['rotation'])                  # noise floor of KAM / misorientations (deg)
```

The **calibration part** is a systematic error, common to all the points refined with the same calibration: its
covariance (from the calibration spots, `calibration_covariance()`) is propagated through the sensitivity
S = −(JᵀJ)⁻¹JᵀJ_c of the refined parameters to the calibration; `depth_sigma` (µm) adds the uncertainty of the source
depth. Report it apart from the random part: it shifts a whole map, it does not blur it.

Checks (Cu grain, EIGER at 100 mm, 38 spots): the error bars agree within 5 % with 300 Monte Carlo refinements with
gaussian noise on the positions, for every component in both frames and for the stress; the linear calibration
sensitivities agree with refinements made with a shifted calibration to 10⁻⁷. With 38 spots and 0.36 px residues: in-plane
components (11, 22, 33, 12 in the sample frame) ±0.08–0.09×10⁻³; out-of-plane shears 13 and 23 ±0.18–0.19×10⁻³
(two times worse: the spots constrain poorly the shears with the normal Z_s in reflection geometry); orientation
±0.006–0.010°; calibration from a Ge pattern of 94 spots (dd ±8 µm, xcen, ycen ±0.2 px, xbet, xgam ±0.008°): ±0.04–0.12×10⁻³.
An error on xcen goes mainly to ε₂₃ (sample frame), an error on ycen or on the depth (both along the beam) mainly to ε₁₃.

**Dependence on the orientation and on the strain.** Random error bars (1σ, 10⁻³, deviatoric tensor components, not
engineering shears) of 60 simulated Cu grains of random orientations, same detector geometry (EIGER at 100 mm),
gaussian noise 0.4 px on the positions, all the spots between 5 keV and e_max (median, [10 %–90 %] over the
orientations):

| component | sample frame, 22 keV (~28 spots) | crystal frame, 22 keV | sample frame, 27 keV (~54 spots) | crystal frame, 27 keV | measured Cu grain (38 spots, 0.36 px) |
|---|---|---|---|---|---|
| ε₁₁ | 0.13 [0.11–0.16] | 0.18 [0.11–0.25] | 0.09 | 0.12 | 0.09 |
| ε₂₂ | 0.10 [0.09–0.12] | 0.18 [0.12–0.25] | 0.07 | 0.13 | 0.09 |
| ε₃₃ | 0.11 [0.10–0.13] | 0.21 [0.11–0.28] | 0.08 | 0.14 | 0.08 |
| ε₂₃ | 0.20 [0.18–0.24] | 0.15 [0.11–0.22] | 0.15 | 0.11 | 0.18 |
| ε₁₃ | 0.27 [0.24–0.31] | 0.16 [0.11–0.23] | 0.19 | 0.11 | 0.19 |
| ε₁₂ | 0.11 [0.10–0.12] | 0.16 [0.12–0.24] | 0.075 | 0.12 | 0.08 |
| rotation about X_s / Y_s / Z_s (°) | 0.009 / 0.015 / 0.007 | | 0.007 / 0.010 / 0.005 | | 0.006–0.010 |

- **Sample frame: almost independent of the orientation** (±15 %, mostly through the number of spots on the
  detector). The ranking is set by the geometry: ε₁₃ worst, then ε₂₃, the 4 others equal. ε₁₃ is nearly
  indistinguishable from a rotation about Y_s (correlation 0.99) and ε₂₃ from a rotation about X_s (−0.94).
- **Crystal frame: depends on the orientation** (factor 2–2.5 between orientations): it is the same covariance
  rotated into the crystal axes; the worst crystal component is the one closest to the X_s–Z_s shear.
- **Independent of the strain value**: < 3 % change from 0 to 5×10⁻³, 10–20 % at 2×10⁻² (only because the spots
  move). The error bars scale as σ_px/√N: more spots (higher e_max) and smaller residues are what reduce them.

The grain tables of the grain-cluster refinement (`grains_<material>.csv`) carry these random error bars as columns
`exx_err` ... `eyz_err`, `eq_vm_err`, `b_err`, `c_err`, `alpha_err`, `beta_err`, `gamma_err`, `rot_err`
(`LAUETOOLS_GRAIN_ERROR_BARS=0` skips them). Limits: linear propagation (the error bar of the equivalent strain near
0 is only indicative), gaussian independent position errors of equal variance (outliers: remove them first, e.g.
spot rejection `lmeds+rls`; correlated errors such as a wrong reference lattice are not included).

### 12.3 Practical recipes for error bars

**(1) Monte Carlo / bootstrap on one pattern (random error).** Resample the indexed spots (bootstrap) or add noise of
the size of the residuals, refine again, take the standard deviation of each component:

```python
import numpy as np, LaueTools.IOLaueTools as IOLT, LaueTools.CrystalParameters as CP, LaueTools.dict_LaueTools as DictLT
# spots of a .fit file: hkl, Xexp, Yexp; UB; calibration (see make_figures.refine_strain for the refinement call)
# refine_strain(): copy it from doc/userguide/make_figures.py (calls FitOrient.fit_on_demand_strain as the indexing does)
rng = np.random.default_rng(0)
devs = []
for _ in range(200):
    sel = rng.choice(len(X), len(X), replace=True)       # bootstrap of the spots
    dev, *_ = refine_strain(miller[sel], X[sel], Y[sel], UB, key_material, detparams)
    devs.append(dev)
err = np.std(devs, axis=0) * 1e3      # 10^-3 unit, per component
```
The bootstrap also captures spot-specific errors (outliers, streaks) that a pure gaussian noise model misses. For a
first guess without computation, read Figure 12.1 with σ ≈ the mean pixel deviation of the `.fit` file and N its number
of indexed spots, then scale by (0.0734/77)/(pixelsize/dd) for another detector or distance.

**(2) Repeatability.** Several images at the same point (or a time series) → standard deviation of the strain: random
error including beam/sample instabilities.

**(3) Strain-free reference map.** Map of a Ge/Si wafer or of an annealed region under the same conditions:
mean = systematic offset (calibration + reference cell), standard deviation = total random error. This is the most
honest single number to quote.

**(4) Calibration uncertainty propagation.** Calibrate on several Ge images (or bootstrap the calibration spots);
refine the *same* sample pattern with each calibration; the spread of the results is the calibration contribution
(absolute values). For relative variations within a map, this contribution is mostly a constant offset.

**(5) Homogeneous region.** Standard deviation of strain within a grain region where the strain is expected uniform
(or within one point of a grain interior) gives an upper bound of the random error at the actual counting statistics.

**(6) Parameter sensitivity.** Re-run with other reasonable decision parameters (tolerances, e_max, set of
reflections, with/without intensity weights): the change of the result is an estimate of the analysis-dependent
error. A result that changes more than its random error bar is not robust.

**(7) Source position.** Refine with `depth` (or ycen) shifted by the uncertainty of the source position (e.g. ±10 µm
depth, ±20 µm sample height); the change is the corresponding systematic error. Example from
`notebooks/calibration_ycen_covera.ipynb` (alumina): an uncertainty of ±150 µm on the mean source position along the
beam gives ±1×10⁻³ on c (0.1 %).

### 12.4 Lattice parameters
- Measured: ratios b/a, c/a and angles α, β, γ (deviatoric). Their relative error equals the strain error:
  δ(c/a)/(c/a) ≈ δ(ε<sub>zz</sub> − ε<sub>xx</sub>) in the crystal frame; δα (rad) ≈ 2 δε<sub>yz</sub>.
- Absolute a, b, c need the volume: from an energy measurement (monochromatic scan of one spot; δE/E ≈ 10⁻⁴ gives
  δa/a ≈ 10⁻⁴) or from the σ<sub>zz</sub> = 0 model (error dominated by the validity of the assumption and by the
  elastic constants).
- When following lattice parameters vs temperature or composition, use ratios relative to a reference state recorded
  with the same calibration and the same source position: compare the expected change of c/a (from thermal expansion
  coefficients or Vegard's law) with the error bar of §12.3 *before* the experiment, and keep the source position
  constant (a source moving with temperature, e.g. by thermal expansion of the holder, looks like a c/a change).

### 12.5 Stress
Stress = C : ε, with C from `dict_Stiffness` (or `.stf`). Error: ‖C‖ × δε (≈ 100–200 GPa × 10⁻⁴ ≈ 10–20 MPa per
10⁻⁴ of strain) **plus** the error of the σ<sub>zz</sub> = 0 hypothesis and of the elastic constants (a few %).

### 12.6 How to report
"Deviatoric strain in the sample frame (x ∥ …), unit 10⁻³; random error ±0.1 (bootstrap, 40 spots, pixdev 0.2 px);
systematic offset ±0.5 (calibration on Ge, ±0.5 px on xcen/ycen); reference: unstrained Al2O3 lattice parameters at
300 K (a = …, c = …); points with < 20 indexed spots or pixdev > 0.6 px masked."

### 12.7 Rules of thumb
- Relative strain within a map: 1–2×10⁻⁴ is routinely achieved; absolute strain: 5–10×10⁻⁴ unless the calibration and
  source position are controlled as carefully as for a reference.
- 0.1 px of position error ≈ 0.7×10⁻⁴ strain (sCMOS at 77 mm): scale with pixelsize/dd for other detectors.
- Halve the error: four times as many good spots, or half the position noise.
- Spot selection changes from point to point create fake strain steps: refine all points of a grain with the same
  reflections (`grain_spots_selection`).

## 13. Tips, troubleshooting and FAQ

| Symptom | Likely cause | What to do |
|---|---|---|
| No peak found, message *TOO MUCH peaks to handle … NumberMaxofFits* | threshold too low for the raw image | raise `IntensityThreshold`, use `background: auto`, or raise `NumberMaxofFits` |
| Thousands of peaks in the centre of the detector | high diffuse background / fluorescence | background removal, method 2 (convolution) |
| Peaks on hot pixels, detector gaps | `PeakSizeRange` lower bound, gaps | `PeakSizeRange: [0.65, …]`, `npixels`, `exclusion_boxes` |
| Nothing indexed | wrong material, wrong `.det` (other detector position), wrong pixel size, too few spots in set A/B, `AngleTolLUT` too small | check `.det` used for the `.cor`; index one image in the GUI; increase set B, `AngleTolLUT` 0.3–0.5, `nlutmax` |
| Indexed with N ≈ 10 and large strain | random match | raise `MinimumNumberMatches`, add `solution_criteria`, check material |
| Same strain offset everywhere (~10⁻³) | calibration or reference cell | §12; calibrate at the sample height; check lattice parameters (temperature, composition) |
| pixdev large in one part of the detector only | detector tilt/distortion, wrong `xbet/xgam`, source position | recalibrate with spots over the whole detector |
| Strain maps with stripes along the fast axis | beam/sample drift, scan synchronisation, changing spot sets | reference reflections, check monitor and images |
| Indexing very slow | large set A × set B × `nlutmax`, many grains | reduce sets, `stop_Nb_Matches`, `zones`/`hklclassifier` proposal, neighbours-guided indexing, SLURM |
| Two `.fit` files overwrite each other | (fixed in 3.2.22) dots in file names | update LaueTools |
| ~1 % fake strain on unstrained MgO | (fixed in 3.2.22) pixel size taken from the detector table instead of the `.cor` file | update; check `pixelsize` in `.cor` headers |
| GUI does not open on macOS | non-framework Python | see §6 |
| Hexagonal/trigonal/monoclinic strain in sample frame differs from old results | Oct. 2026 correction | new values are correct; `fitfile_strainfix.py` |

**FAQ**
- *Can LaueTools measure the full strain tensor?* Only the deviatoric part from spot positions; the full tensor needs
  an energy measurement or the σ<sub>zz</sub> = 0 model (§4.3).
- *Which calibration file for my map?* The one recorded at the same detector position, last before the map
  (`DETFILE = 'auto'` in the quickstart picks it; check it).
- *How many grains per image can be indexed?* Typically up to 5–10 with enough spots each; beyond, use
  zones/hklclassifier proposals and neighbours-guided indexing.
- *Can I index a phase not in the list?* Add it (`mymaterials`, Materials Editor, `lauetools-add-material`) with
  approximate lattice parameters and extinction rules (`'no'` if unknown).
- *GUI parameters to batch?* Save `.psp` (peak search) and `.irp` (indexing) from the GUIs and import them
  (`PB.import_pspfile`, `IB.config_from_irp`).

---

# Part V — Reference

## 14. For AI assistants and script writers

### 14.1 Module map

| Module | Role | Key functions / classes |
|---|---|---|
| `dict_LaueTools` | constants: `dict_CCD`, `dict_Materials`, `dict_Extinc`, `dict_Stiffness`, default detector | |
| `CrystalParameters` (`CP`) | cells, B0, UB, strain, stress | `calc_B_RR`, `Prepare_Grain`, `compute_deviatoricstrain`, `DeviatoricStrain_LatticeParams`, `strain_from_crystal_to_sample_frame2`, `fullstrain_from_deviatoricstrain`, `equivalent_strain` |
| `lauecore` (`LT`) | Laue pattern simulation | `SimulateLaue_full_np(grain, emin, emax, detectorparameters, ...)` |
| `LaueGeometry` | pixel ↔ 2θ, χ, calibration | `calc_uflab`, `calc_xycam`, `convert2corfile`, `pixelshift_from_sourceoffset`, `readlt_fit` |
| `readmccd`, `IOimagefile` | images, peak search | `IOimagefile.readCCDimage`, `readmccd.PeakSearch` |
| `IOLaueTools` (`IOLT`) | file I/O | `read_Peaklist`, `readfitfile_multigrains`, `writefitfile`, `get_pixelsize` |
| `indexingAnglesLUT`, `findorient`, `matchingrate` | angle LUT, candidate UB, matching rate | `getMatchingRate` |
| `indexingSpotsSet` (`ISS`) | indexing & refinement of one peak list | class `spotsset` (`importdatafromfile`, `IndexSpotsSet`), `refineUBSpotsFamily`, `propose_spots_setA`, `parse_spots_set` |
| `FitOrient` | least squares | `fit_on_demand_calibration`, `fit_on_demand_strain`, `error_function_on_demand_strain` |
| `peaksearch_batch` (`PB`) | YAML peak search of a map | `new_config`, `load_config`, `check_config`, `import_pspfile`, `save_config`, `indexing_config` |
| `indexing_batch` (`IB`) | YAML indexing of a map | `new_config`, `load_config`, `params_from_config`, `index_refine`, `run_multiprocessing`, `verify_solution`, `refinement_ramp`, `refine_grains`, `grain_spots_selection`, `quality_masks`, `config_from_irp`, SLURM helpers |
| `indexing_sequence`, `indexing_neighbours` | substrate/multi-material sequences; neighbours-guided indexing | `run_sequence`, `phase_map`; `DEFAULT_NEIGHBOURS` |
| `map_workflow` (`MW`) | quickstart orchestration | `list_maps`, `scan_info`, `make_configs`, `run_step`, `load_grains`, `quality_maps`, `orientation_maps`, `pole_figures`, `segmentation`, `process_maps` |
| `orientationclustering` (`OC`) | grains, misorientation | `analyze_ub_matrices`, `cluster_matrices_with_connectivity`, `compute_kam`, `compute_grod_map`, `misorientation` |
| `grainimaging` (`GI`) | ROI counters over maps | `run`, `plot_mosaics`, `plot_grain_overview`, `GrainBrowser` |
| `daxm_workflow` (`DW`), `Daxm/quickdaxm`, `Daxm/daxmrec`, `Daxm/grains3d` | depth-resolved Laue | `list_wire_scans`, `config_for_scan`, `run_quickdaxm`, `run_reconstructions` |
| `ipfmap`, `unitcellview`, `plotmap`, `LaueDataResultsPlots` | visualisation | |
| `GUI/*` | wxPython GUIs (§7) | `mainGUI.start` |

### 14.2 Minimal scripts

```python
# peak search of one image
import LaueTools.readmccd as RMCCD
peaks = RMCCD.PeakSearch('img_0000.tif', CCDLabel='sCMOS', IntensityThreshold=300, PixelNearRadius=5,
                         boxsize=3, local_maxima_search_method=0, fit_peaks_gaussian=1, FitPixelDev=4,
                         PeakSizeRange=(0.65, 3))[0]        # array: X, Y, Itot, Isub, fwhm1, fwhm2, tilt, Xdev, Ydev, bkg, Ipixmax

# simulation of a grain
import numpy as np, LaueTools.CrystalParameters as CP, LaueTools.lauecore as LT
grain = CP.Prepare_Grain('Ge', np.eye(3))
tth, chi, hkl, X, Y, E = LT.SimulateLaue_full_np(grain, 5, 22, [77., 1012., 1049., 0.4, 0.2],
                                                 pixelsize=0.0734, dim=(2018, 2016), removeharmonics=1)

# batch indexing of a map from a YAML file
import LaueTools.indexing_batch as IB
cfg = IB.load_config('configs/indexing.yaml'); IB.check_config(cfg)
params = IB.params_from_config(cfg)
result = IB.index_refine(IB.corfile_path(cfg, 0), params)      # one image (see notebook 1 for the batch call)
```

### 14.3 Conventions and pitfalls (check these first)
1. `q = UB · B0 · G*`; UB columns are not a\*, b\*, c\* — **UB·B0** columns are. Exchange UB, not Euler angles.
2. Pixel origin (1, 1); `framedim` order and `fliprot` per `CCDLabel`; `.cor` header pixel size wins over the table.
3. Strain in `.fit` files is ×1000 (10⁻³); deviatoric only unless the `full strain … stress_zz=0` block is present.
4. "sample2" frame = sample frame with 40° tilt; BM32 motors: `xech = −Y_sample`, `yech = X_sample`.
5. In YAML, a bare integer set A `10` means spots 0…9; in Python changes use `'to9'` or a list (`IB._spots_set_change`).
6. `MAXINDEXPROBED` was formerly `NBMAXPROBED`; `boxsize_probe` was `coresize` (old names still read).
7. `mapdims = [fast, slow] = [nbsteps1 + 1, nbsteps2 + 1]` of the BLISS `dmesh/amesh` command.
8. A material key must exist in `dict_Materials`, `materials.yaml` or `mymaterials`; extinction `'no'` unquoted in
   YAML is read as `False` (handled by `load_config`).
9. Never write into `RAW_DATA`; results under `PROCESSED_DATA` (or `OUTPUT_ROOT`).
10. Long batches: SLURM (`EXECUTION='slurm'`), `OMP_NUM_THREADS=1` with multiprocessing.

## 15. Glossary

| Term | Definition |
|---|---|
| **amesh / dmesh** | BLISS 2D raster scan commands producing a map of images |
| **AngleTolLUT** | tolerance (deg) to recognise an experimental inter-spot angle in the LUT |
| **B0** | matrix of the reference reciprocal basis (upper triangular), from lattice parameters |
| **Band pass** | energy range of the white beam (e_min–e_max) used in simulations |
| **BLISS** | ESRF beamline control system; writes one `.h5` per dataset |
| **Calibration** | determination of `dd, xcen, ycen, xbet, xgam` (`.det` file) |
| **CCDLabel** | detector key in `dict_CCD` (frame, pixel size, format) |
| **χ (chi)** | azimuthal angle of the scattered beam around the incident beam |
| **Cluster / grain** | set of neighbouring map points with misorientation below a threshold |
| **`.cor` file** | peak list with 2θ, χ (calibrated) |
| **DAXM** | Differential-Aperture X-ray Microscopy: depth resolution by scanning a wire |
| **dd** | sample–detector distance (mm) along the detector normal |
| **Deviatoric strain** | strain minus its hydrostatic part (trace 0); what Laue spot positions give |
| **e_max_MR** | maximum energy for the matching rate and the first refinement step |
| **Equivalent (von Mises) strain** | √(2/3 ε':ε'), scalar, frame independent |
| **Extinction rules** | systematic absences of reflections due to lattice centring / space group |
| **`.fit` file** | result of a refinement: indexed spots, UB, strain, lattice parameters |
| **Full strain** | deviatoric + hydrostatic; needs energy or the σ<sub>zz</sub> = 0 assumption |
| **G\*** | reciprocal lattice vector (h, k, l) |
| **Gnomonic projection** | central projection on a plane tangent to the sphere; zones become lines |
| **Grain imaging** | maps of the intensity of each Laue spot (ROI) over a scan, without indexing |
| **GROD** | Grain Reference Orientation Deviation: misorientation of a point to its grain reference |
| **Harmonics** | reflections n·(hkl) at n× the energy, superimposed on the same spot |
| **hklclassifier** | neural network proposing spots of low hkl class for set A |
| **Hydrostatic strain** | trace of the strain (relative volume change) |
| **Indexing** | finding the orientation and the hkl of spots |
| **IPF** | Inverse Pole Figure colouring of the crystal direction along a sample axis |
| **`.irp` / `.psp`** | GUI parameter files of index & refine / peak search |
| **KAM** | Kernel Average Misorientation: mean misorientation with neighbours (local lattice curvature) |
| **kf_direction** | geometry: `Z>0` top reflection, `X>0` transmission, `X<0` back reflection, `Y>0/Y<0` side |
| **Laue group** | point group + inversion, sets the symmetry of IPF colours and misorientations |
| **LUT** | look-up table of angles between low-index lattice directions (up to `nlutmax`) |
| **Matching rate** | % of simulated spots having an experimental spot within a tolerance angle |
| **MAXINDEXPROBED** | last index of spots set B (pairs partners) |
| **Mosaic** | ROI pixels of every image of a map arranged as the map |
| **nlutmax** | maximum Miller index of the LUT |
| **pixdev** | mean distance (pixel) between experimental and refined simulated spot positions |
| **PROCESSED_DATA / RAW_DATA** | ESRF folders for results / raw data |
| **Pseudo-symmetry** | lattice nearly of higher symmetry: several indexings fit nearly equally |
| **q** | scattering vector **k**<sub>f</sub> − **k**<sub>i</sub>, parallel to G\* for a Laue spot |
| **Refinement** | least-squares fit of orientation + 5 strain parameters to linked spots |
| **ROI** | region of interest on the detector (box around a spot) |
| **sample2 frame** | sample frame: Z normal to surface, X in the beam plane, Y horizontal |
| **Set A / Set B** | spots tried as first / second spot of the pairs during indexing |
| **σ<sub>zz</sub> = 0** | plane-stress assumption at a free surface, used for full strain and stress |
| **SLURM** | ESRF cluster scheduler (partitions magnifix, hpc6/7/8, nice) |
| **solution_criteria** | steps [e_max, tol, min nb] that a solution must pass to be considered correct |
| **UB** | orientation (+ distortion) matrix in q = UB B0 G\* |
| **xbet, xgam** | detector plane tilt and in-plane rotation angles (deg) |
| **xcen, ycen** | pixel coordinates of the foot of the normal from the source to the detector |
| **ybeam** | (DAXM) position of the source along the beam (µm) |
| **Zone axis** | lattice direction common to several planes; their spots lie on a cone (a line in gnomonic) |

## 16. Alphabetical index

| Keyword | Section |
|---|---|
| AngleTolLUT | [§9.2](#92-indexing-and-refinement) |
| Autoindexation GUI | [§7.4](#74-autoindexation-board-indexation--automatic-indexation) |
| Background removal | [§7.2](#72-peaksearch-board-image-viewer-and-peak-search), [§9.1](#91-peak-search) |
| Bootstrap, Monte Carlo | [§12.3](#123-practical-recipes-for-error-bars) |
| Error bars, covariance, jacobian | [§12.2](#122-error-bars-from-the-covariance-of-the-refinement-strain_uncertainty) |
| Calibration (detector) | [§2.3](#23-detector-geometry-the-5-calibration-parameters), [§7.3](#73-detector-calibration-board) |
| Calibration errors → strain | [§12.1](#121-sources-of-uncertainty) |
| CCDLabel | [§2.3](#23-detector-geometry-the-5-calibration-parameters) |
| Commands | [§6](#6-installation-and-commands) |
| Configuration files (YAML) | [§8](#8-notebook-and-batch-workflows), [§9](#9-decision-parameters-reference-effects-and-examples) |
| DAXM | [§8.6](#86-depth-resolved-laue-daxm-notebooksdaxm) |
| Deviatoric strain | [§4.1](#41-deviatoric-strain-what-laue-gives) |
| Error bars | [§12](#12-uncertainty-and-error-bars-of-strain-and-lattice-parameters) |
| Extinction rules | [§3](#3-crystal-description-materials-b0-ub-extinctions) |
| File formats | [§5](#5-file-formats) |
| FileSeries GUIs | [§7.9](#79-fileseries-guis-legacy-batch-peaksearch-indexrefine-buildsummary-plotmap-mapanalyzer) |
| Frames (lab, sample) | [§2.1](#21-laboratory-frame-lauetools-frame-lt), [§2.2](#22-sample-frame-sample2-in-fit-files) |
| Gnomonic projection | [§2.4](#24-gnomonic-projection) |
| Grain imaging, mosaic | [§8.5](#85-mosaic-and-grain-imaging-without-indexation-notebooksmosaicgrainimaging) |
| Indexing advisor, records | [§8.3.1](#831-indexing-advisor-and-its-records-of-previous-analyses-indexing_advisorpy) |
| Indexing algorithm | [§9.2](#92-indexing-and-refinement) |
| IntensityThreshold | [§9.1](#91-peak-search) |
| KAM, GROD, segmentation | [§8.4](#84-post-processing-02_postprocess_maps-and-segmentation-03_segmentation_grains), [§9.5](#95-post-processing-and-segmentation) |
| Lattice parameters | [§4.2](#42-lattice-parameters), [§12.4](#124-lattice-parameters) |
| Main GUI menus | [§7.1](#71-main-window-lauetools--menus) |
| Matching rate | [§9.2](#92-indexing-and-refinement), [§11.1](#111-indicators) |
| Materials | [§3](#3-crystal-description-materials-b0-ub-extinctions), [§7.8](#78-editors) |
| Neighbours-guided indexing | [§9.4](#94-indexing-guided-by-neighbours-run-neighbours) |
| nlutmax | [§9.2](#92-indexing-and-refinement) |
| Peak search | [§7.2](#72-peaksearch-board-image-viewer-and-peak-search), [§9.1](#91-peak-search) |
| pixdev | [§11.1](#111-indicators) |
| Pseudo-symmetry | [§11.2](#112-checklist-for-one-image) |
| Quickstart notebook | [§8.1](#81-quickstart-notebooksquickstartlaue_maps_quickstartipynb) |
| Refinement | [§7.5](#75-refinement-board-plotrefinegui), [§9.2](#92-indexing-and-refinement), [§11.4](#114-reliability-of-the-refinement-strain-itself) |
| Reliability | [§11](#11-evaluating-the-reliability-of-indexing-and-refinement) |
| Sequences (substrate, multi-phase) | [§9.3](#93-sequences-substrate-several-materials) |
| Simulation | [§7.7](#77-laue-simulator-simulation--polygrains-simulation) |
| SLURM, papermill | [§8](#8-notebook-and-batch-workflows) |
| solution_criteria | [§9.2](#92-indexing-and-refinement), [§11.1](#111-indicators) |
| Source position, depth | [§12.1](#121-sources-of-uncertainty) |
| Stress, σzz = 0 | [§4](#4-strain-and-stress-in-lauetools), [§12.5](#125-stress) |
| Troubleshooting | [§13](#13-tips-troubleshooting-and-faq) |
| UB matrix | [§3](#3-crystal-description-materials-b0-ub-extinctions) |
| Visualisation | [§10.5](#105-visualisation) |
