# Peak search

## Principle

The background of the image is estimated and subtracted (`background: auto`: minimum filter), local maxima are searched with one of three methods, then each is fitted by a 2D gaussian or lorentzian with its widths and inclination. Each test that removes a peak has its parameter.

:::fig f_peaks

## Inputs and outputs

| | Content |
|---|---|
| Input | images; `CCDLabel`; `.det` file for angles; optional `.psp`; optional blacklist |
| Output | `.cor` files (and `.dat` if `write_dat` or without calibration); `peaksearch_{stamp}.pickle` |
| Code | `peaksearch_batch` (`PB`), `readmccd.PeakSearch()`, `imageprocessing` |
| Notebook | `2_peaksearch/peaksearch_map`; step 3 of the quickstart |

## Choosing the decision parameters

- `IntensityThreshold` is the first one to set, from the histogram of the background-subtracted image. Too low, the number of candidates exceeds `NumberMaxofFits` and the image gives **no** peak.
- `PixelNearRadius` and `boxsize` follow the spot size: 5 and 3 for sharp spots, 10 and 7 or more for streaks.
- `PeakSizeRange` removes hot pixels (lower bound) and diffuse blobs (upper bound).
- `FitPixelDev` rejects fits that move away from their maximum: doublets and streaks.
- `npixels` and `exclusion_boxes` remove peaks at the gaps of the detector, or on the edges of the shadow of a wire left in the field during a 2D map.

Stacked images (several frames per file) are processed frame by frame (`detect_stack()`, `nbframes_per_file`). `MW.recalibrate_peaksearch()` writes the `.cor` files again with another calibration from the peak lists, without reading an image.
