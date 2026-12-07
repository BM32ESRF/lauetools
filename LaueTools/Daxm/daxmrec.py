#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
daxmrec: DAXM reconstruction around the Laue spots of a wire scan: intensity of each pixel of a box around each spot
as a function of the position of its source along the beam (ybeam), then peak lists of depth slices.

Principle (as the legacy reconstruction, LaueTools.Daxm.classes.reconstruction, by L. Renversade)
------------------------------------------------------------------------------------------------
The intensity of a pixel at image i (wire position p_i) is the sum over the sources along the beam of their
intensity x(y) times the transmission of the wires between the source and the pixel:

    S_i = sum_j T(p_i, y_j) x_j          T = product over the wires of exp(-mu * chord length in the wire)

T comes from the wires calibration (CircularWire geometry), x >= 0 is solved by non negative least squares (NNLS)
for each pixel. The background of each image is linear along X in each row of the box (border columns), images are
normalised by the monitor.

Differences with the legacy code
--------------------------------
- the boxes are around the spots of the quick daxm (quickdaxm.run()): either squares of fixed size, or (boxsize
  'blob', default) rectangles fitted to the extent of each spot in the max projection of the scan, as the legacy blob
  search (Daxm.modules.segmentation2: threshold above the background, bounding box + margin): broad spots (NiTi ...)
  are reconstructed entirely. Only the pixels of the spot (above blob_fraction of its maximum, dilated by blob_margin)
  are reconstructed, each pixel belonging to the nearest spot (no pixel reconstructed twice); the gaps of the detector
  and the dead pixels (0 in the max projection) are left out;
- background of each pixel (each image, linear along X in its row, as the legacy code) from the nearest pixels free of
  any spot on each side of the spot in that row (background 'clean'): in an archipelago of broad spots the neighbours
  are skipped (legacy: boxes merged), instead of the columns just outside the box;
- the shadows of all the wires are used together (product of their transmissions; legacy: one wire per spot, the
  others giving no equation), each depth seen up to 4 times;
- images where no wire masks the box are summed into one equation (same result, faster);
- reconstruction in parallel over the spots (legacy: one spot after the other);
- option to correct the wire positions with the measured advance of the shadows (quickdaxm.wire_motion()), or to
  leave out the first images of the scan (skip_images).

Units: pixels (X, Y LaueTools convention), image index, mm for the wire positions, microns for ybeam (position along
the beam with the wires calibration, as quickdaxm).

Storage: the reconstructed pixels of all the spots one after the other: 'rec' (nb pixels, nb depths), 'pixels' (X, Y
of each), 'offsets' (pixels of spot k: offsets[k]:offsets[k + 1]), 'boxes' (x0, x1, y0, y1 of each spot); rec.h5 of
former versions (square boxes, 'rec' (nb spots, box, box, nb depths)) are converted by load_rec().

Main functions: spot_boxes(), reconstruct(), save_rec(), load_rec(), spot_profiles(), compare_quickdaxm(),
plot_spot(), write_depth_peaklists(), depth_image(), slice_image(), gnomonic_image().
"""
__author__ = "Jean-Sebastien Micha, CRG-IF BM32 @ ESRF"

import json
import multiprocessing
import os
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from scipy import ndimage
from scipy.optimize import nnls

from LaueTools.Daxm import quickdaxm as QD
from LaueTools import IOLaueTools as IOLT
from LaueTools import dict_LaueTools as DictLT

DEFAULT_PARAMS = {
    'boxsize': 'blob',           # 'blob': box fitted to the extent of each spot in the max projection of the scan
                                 # (see spot_boxes()), or half size (pixels) of square boxes: 4 -> 9 x 9 pixels.
                                 # Quick daxm results with ROIs (quickdaxm parameter 'rois': one box per spot common
                                 # to a map, map_rois()): these boxes ('rois'), unless boxsize is a number
    'box_min': 4,                # [blob] min half size (pixels) of a box around its spot
    'box_max': 25,               # [blob] max half size (pixels): 51 x 51 pixels
    'blob_fraction': 0.1,        # [blob] pixels of a spot: above this fraction of its maximum (max projection, above
    'blob_min_signal': 20.,      #   the local background) and above blob_min_signal (counts),
    'blob_margin': 2,            #   dilated by blob_margin pixels (halo: pixels around the spot reconstructed too, a
                                 #   baseline of its reconstructed intensity)
    'blob_extend': 6.,           # [rois with the mask of the spots] pixels of the spot at the point: signal smoothed
                                 #   over 3 x 3 pixels above blob_fraction x its maximum and blob_extend x its noise,
                                 #   + its tails (connected pixels above blob_extend x noise), in the mask of the spot
    'blob_background': 41,       # [blob] median filter (pixels) of the local background of the max projection
    'background': 'clean',       # background of each pixel, in each image, linear along X in its row between pixels of
                                 # the row on each side of the spot: 'clean': the nearest pixels free of any spot (not in
                                 # the signal of the max projection: neighbouring spots of an archipelago skipped, as the
                                 # merged boxes of the legacy blob search); 'border': the columns just outside the box
    'roi_pixels': 'signal',      # [rois] reconstructed pixels of a ROI of the map: 'signal' (where the spot is at this
                                 # point: blob of the max projection of the point (+ tails, halo), inside the mask of
                                 # the spot of the map if any (<ROI file>_mask.npy)), 'all' (the whole ROI / mask:
                                 # its pixels of Cu fluorescence only add a positive bias of the noise)
    'bg_columns': 2,             # pixels of each side of a row (legacy: 2)
    'bg_rows': 0,                # rows +- bg_rows averaged with the row (0, legacy: the same row only, Y constant: the
                                 # wire shadows on the fluorescence are bands along the rows, sharp along Y)
    'bg_search': 80,             # [clean] max distance (pixels) of the background pixels from the spot
    'ybeam_range': 'auto',       # [min, max] microns, or 'auto': quantiles 2 % and 98 % of ybeam of the quick daxm spots
    'ybeam_margin': 15.,         # [auto] microns added on each side
    'ybeam_step': 1.,            # microns: size of the depth bins (~ wire step: finer bins are not resolved)
    'oversampling': 4,           # sub-sources averaged in each depth bin for the transmission
    'energy': 15.,               # keV, absorption of the wires (spots of unknown energy)
    'skip_images': 0,            # first images of the scan left out (wire position not reliable, see quickdaxm)
    'wire_positions': 'motor',   # 'motor' (positions of the scan) or 'corrected' (+ advance of the shadows measured
                                 # by quickdaxm.wire_motion(), images; relative to the second half of the scan)
    'spots': None,               # indices of the quick daxm spots to reconstruct (None: all)
    'min_spot_intensity': 0.,    # spots with a lower intensity (quick daxm) left out
    'min_modulation': 0.02,      # depth bins whose transmission (for a pixel) changes by less than this over the scan
                                 # are not seen by the wires (sources never crossed by a shadow edge, e.g. upstream of
                                 # the range scanned): their intensity can not be localised and is put in one
                                 # 'unresolved' term of the pixel (rec['unresolved']), not in these depth bins
                                 # (former versions: in one of them, e.g. the first bin)
}


# --------------------------------------------------------------------------------------
#  GEOMETRY: transmission of the wires for many pixels, wire positions and sources
# --------------------------------------------------------------------------------------
def _chord_lengths(wire, pw: np.ndarray, ysrc: np.ndarray, pcam: np.ndarray) -> np.ndarray:
    """length (mm) of the path in the wire of rays from sources at ysrc (mm, shape (m,)) to pixels at pcam (shape
    (k, 3), mm), for wire positions pw (shape (n,)): shape (k, n, m). Same formula as CircularWire.calc_crosslength()
    for several pixels at once"""
    ox, oy, oz = wire.calc_position(np.asarray(pw, dtype=float))
    ox, oy, oz = ox[None, :, None], oy[None, :, None], oz[None, :, None]
    y = np.asarray(ysrc, dtype=float)[None, None, :]
    oyx, oyy, oyz = -ox, y - oy, -oz
    px, py, pz = (pcam[:, i][:, None, None] for i in range(3))
    vx, vy, vz = px + 0. * y, py - y, pz + 0. * y
    vn = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
    vx, vy, vz = vx / vn, vy / vn, vz / vn
    a = wire.axis
    vfx, vfy, vfz = vy * a[2] - vz * a[1], vz * a[0] - vx * a[2], vx * a[1] - vy * a[0]
    ofx, ofy, ofz = oyy * a[2] - oyz * a[1], oyz * a[0] - oyx * a[2], oyx * a[1] - oyy * a[0]
    aa = vfx ** 2 + vfy ** 2 + vfz ** 2
    bb = 2. * (ofx * vfx + ofy * vfy + ofz * vfz)
    cc = ofx ** 2 + ofy ** 2 + ofz ** 2 - wire.R ** 2
    return np.sqrt(np.maximum(bb ** 2 - 4. * aa * cc, 0.)) / aa


def depth_grid(results: Dict[str, Any], params: Dict[str, Any]) -> np.ndarray:
    """centers of the depth bins (microns of ybeam)"""
    step = float(params['ybeam_step'])
    yrange = params['ybeam_range']
    if isinstance(yrange, str):
        values = results['spots']['ybeam']
        values = values[np.isfinite(values)]
        if not len(values):
            raise ValueError("no spot with a depth in the quick daxm results: give ybeam_range")
        margin = float(params['ybeam_margin'])
        yrange = [np.quantile(values, 0.02) - margin, np.quantile(values, 0.98) + margin]
    start = np.floor(float(yrange[0]) / step) * step
    return np.arange(start, float(yrange[1]) + 0.5 * step, step)


def wire_positions(results: Dict[str, Any], params: Dict[str, Any], motion=None) -> np.ndarray:
    """wire positions (mm) of the images used for the reconstruction: those of the scan ('motor'), or corrected by
    the measured advance of the shadows ('corrected': motion = table of quickdaxm.wire_motion(), computed if None;
    advance from the widths of the Laue dips where available, else from the fluorescence edges)"""
    positions = np.asarray(results['wire_positions'], dtype=float)
    if params.get('wire_positions', 'motor') != 'corrected':
        return positions
    if motion is None:
        motion = QD.wire_motion(results)
    advance = np.full(len(motion), np.nan)
    for kind in ('fluo', 'widths'):   # widths last: preferred where both exist
        if f'advance_{kind}' in motion:
            ok = (motion[f'nb_{kind}'].values >= 3) & np.isfinite(motion[f'advance_{kind}'].values)
            advance[ok] = motion[f'advance_{kind}'].values[ok]
    ok = np.isfinite(advance)
    if not ok.any():
        return positions
    index = np.arange(len(positions), dtype=float)
    shift = np.interp(index, motion['image'].values[ok], advance[ok])
    step = np.median(np.diff(positions))
    # wire ahead (advance > 0): its real position is further in the scan direction
    return positions + shift * step


# --------------------------------------------------------------------------------------
#  DATA: boxes around the spots in all the images
# --------------------------------------------------------------------------------------
def spot_boxes(projection: np.ndarray, xy: np.ndarray, boxsize='blob', box_min: int = 4, box_max: int = 25,
               blob_fraction: float = 0.1, blob_min_signal: float = 20., blob_margin: int = 2,
               blob_background: int = 41, nb_cpus: Optional[int] = None,
               signal: Optional[np.ndarray] = None,
               rois: Optional[np.ndarray] = None, roi_pixels: str = 'signal', roi_mask: Optional[np.ndarray] = None,
               roi_labels: Optional[np.ndarray] = None, blob_extend: Optional[float] = 6.
               ) -> Tuple[np.ndarray, List[np.ndarray]]:
    """box and reconstructed pixels of each spot

    boxsize 'blob' (as the legacy blob search, Daxm.modules.segmentation2): signal = projection (max over the images
    of the scan) - local background (median filter of blob_background pixels, gaps of the detector filled); pixels of
    spot k = connected region of the signal above max(blob_fraction x its maximum, blob_min_signal) around the spot,
    dilated by blob_margin, within box_max pixels of the spot and nearer to spot k than to any other spot (each pixel
    reconstructed once); box = bounding rectangle of these pixels and of spot +- box_min.
    boxsize int: square box of half size boxsize, all its pixels reconstructed.
    boxsize 'rois' (rois: (nb spots, 4) x0, x1, y0, y1, e.g. quickdaxm.map_rois() of the superimposed pattern of a
    map), each pixel belonging to the nearest spot (overlapping ROIs): roi_pixels 'signal' (default): the pixels of
    the ROI where the spot is at this point: signal of the max projection of the point above max(blob_fraction x its
    maximum in the ROI, blob_min_signal) (all the blobs of the ROI), dilated by blob_margin (the other pixels of a
    large ROI hold only fluorescence: their noise would add a positive bias to the non negative reconstruction);
    'all': all the pixels of the ROI.
    roi_mask (labels image of the spots of the map, quickdaxm.map_rois()) and roi_labels (label of each spot): the
    pixels of a spot are those of its mask (not the rest of its box, not the other spots); 'signal': its pixels at this
    point = blob (above max(blob_fraction x maximum, blob_min_signal)) + its tails (connected signal smoothed over
    3 x 3 pixels above blob_extend x noise), dilated by blob_margin (halo: baseline), within the mask.
    Gaps and dead pixels (0 in the projection) are never reconstructed (the pixel of the spot always is).

    :param xy: (nb spots, 2) X, Y of the spots
    :return: boxes (nb spots, 4) int: x0, x1, y0, y1 (inclusive; columns x0 - 1 and x1 + 1: background),
        pixels: list of (n_k, 2) int arrays X, Y of the reconstructed pixels of each spot (row major)
    """
    image = np.asarray(projection, dtype=np.float32)
    height, width = image.shape
    dead = QD.dead_pixels(image)
    xy = np.asarray(xy, dtype=float)
    px = np.clip(np.rint(xy[:, 0]).astype(int), 1, width - 2)
    py = np.clip(np.rint(xy[:, 1]).astype(int), 0, height - 1)
    boxes = np.zeros((len(xy), 4), dtype=int)
    pixels = []
    if isinstance(boxsize, str) and boxsize.lower() == 'rois':
        if rois is None:
            raise ValueError("boxsize 'rois': the ROIs of the spots are needed (quick daxm with the parameter rois)")
        rois = np.asarray(rois, dtype=int)
        by_signal = str(roi_pixels).lower() == 'signal'
        if by_signal and signal is None:
            signal = projection_signal(image, blob_background, nb_cpus)
        structure = np.ones((3, 3), dtype=bool)
        seeds = np.ones(image.shape, dtype=bool)
        seeds[py, px] = False
        nearest = ndimage.distance_transform_edt(seeds, return_distances=False, return_indices=True)
        label_of_seed = np.full(image.shape, -1, dtype=np.int32)
        label_of_seed[py[::-1], px[::-1]] = np.arange(len(xy))[::-1]
        owner = label_of_seed[nearest[0], nearest[1]]
        del nearest, seeds
        noise = None
        if by_signal and roi_mask is not None and blob_extend is not None:
            values = ndimage.uniform_filter(signal, 3)[~dead]   # noise of the 3 x 3 smoothed signal (measured: the
            noise = 1.4826 * np.median(np.abs(values - np.median(values)))   # noise of neighbouring pixels correlates)
        for k, (x, y) in enumerate(zip(px, py)):
            x0, x1 = max(1, int(rois[k, 0])), min(width - 2, int(rois[k, 1]))
            y0, y1 = max(0, int(rois[k, 2])), min(height - 1, int(rois[k, 3]))
            gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
            if roi_mask is not None and roi_labels is not None and roi_labels[k] > 0:
                mine = (roi_mask[y0:y1 + 1, x0:x1 + 1] == roi_labels[k]) & ~dead[gy, gx]
            else:
                mine = (owner[gy, gx] == k) & ~dead[gy, gx]
            keep = mine.copy()
            if by_signal:
                win = signal[y0:y1 + 1, x0:x1 + 1]
                if noise is not None:   # smoothed signal: seeds above blob_fraction x peak and the noise, tails
                    smooth = ndimage.uniform_filter(signal[max(0, y0 - 1):y1 + 2, max(0, x0 - 1):x1 + 2], 3)[
                        y0 - max(0, y0 - 1):y0 - max(0, y0 - 1) + y1 - y0 + 1,
                        x0 - max(0, x0 - 1):x0 - max(0, x0 - 1) + x1 - x0 + 1]
                    floor = max(blob_extend * noise, blob_min_signal)
                    peak = float(np.max(np.where(mine, smooth, -np.inf))) if mine.any() else 0.
                    blob = mine & (smooth > max(blob_fraction * peak, floor))
                    if blob.any():   # tails of the spot at this point: connected smoothed signal above the floor
                        low = (mine & ndimage.binary_opening(smooth > floor, structure=structure)) | blob
                        low_labels, _ = ndimage.label(low, structure=structure)
                        blob = np.isin(low_labels, np.unique(low_labels[blob]))
                else:
                    peak = float(np.max(np.where(mine, win, -np.inf))) if mine.any() else 0.
                    blob = mine & (win > max(blob_fraction * peak, blob_min_signal))
                if blob_margin > 0 and blob.any():
                    blob = ndimage.binary_dilation(blob, structure=structure, iterations=int(blob_margin))
                keep = blob & mine
                if not keep.any() and mine.any():   # no signal at this point: its brightest pixel only
                    keep.flat[int(np.argmax(np.where(mine, win, -np.inf)))] = True
            keep |= (gx == x) & (gy == y)
            boxes[k] = x0, x1, y0, y1
            pixels.append(np.column_stack((gx[keep], gy[keep])))
        return boxes, pixels
    if not (isinstance(boxsize, str) and boxsize.lower() == 'blob'):
        b = int(boxsize)
        for k, (x, y) in enumerate(zip(px, py)):
            x0, x1 = max(1, x - b), min(width - 2, x + b)
            y0, y1 = max(0, y - b), min(height - 1, y + b)
            gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
            keep = ~dead[gy, gx] | ((gx == x) & (gy == y))
            boxes[k] = x0, x1, y0, y1
            pixels.append(np.column_stack((gx[keep], gy[keep])))
        return boxes, pixels
    if signal is None:
        signal = projection_signal(image, blob_background, nb_cpus)
    # nearest spot of each pixel
    seeds = np.ones(image.shape, dtype=bool)
    seeds[py, px] = False
    nearest = ndimage.distance_transform_edt(seeds, return_distances=False, return_indices=True)
    label_of_seed = np.full(image.shape, -1, dtype=np.int32)
    label_of_seed[py[::-1], px[::-1]] = np.arange(len(xy))[::-1]   # same pixel: the first spot (the strongest)
    owner = label_of_seed[nearest[0], nearest[1]]
    del nearest, seeds
    reach = int(box_max) + int(blob_margin)
    structure = np.ones((3, 3), dtype=bool)
    for k, (x, y) in enumerate(zip(px, py)):
        ya, yb, xa, xb = max(0, y - reach), min(height, y + reach + 1), max(1, x - reach), min(width - 1, x + reach + 1)
        cy, cx = y - ya, x - xa
        win = signal[ya:yb, xa:xb]
        mine = owner[ya:yb, xa:xb] == k
        peak = win[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2].max()
        mask = (win > max(blob_fraction * peak, blob_min_signal)) & mine
        labels, _ = ndimage.label(mask, structure=structure)
        near = labels[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3]
        region = np.zeros_like(mask)
        if near.any():
            region = labels == np.bincount(near[near > 0]).argmax()
        if blob_margin > 0:
            region = ndimage.binary_dilation(region, structure=structure, iterations=int(blob_margin))
        gy, gx = np.mgrid[ya:yb, xa:xb]
        region &= mine & ~dead[ya:yb, xa:xb] & (np.abs(gx - x) <= box_max) & (np.abs(gy - y) <= box_max)
        region[cy, cx] = True
        sx, sy = gx[region], gy[region]
        x0, x1 = max(1, min(sx.min(), x - box_min)), min(width - 2, max(sx.max(), x + box_min))
        y0, y1 = max(0, min(sy.min(), y - box_min)), min(height - 1, max(sy.max(), y + box_min))
        boxes[k] = x0, x1, y0, y1
        pixels.append(np.column_stack((sx, sy)))
    return boxes, pixels


def projection_signal(projection: np.ndarray, background_size: int = 41, nb_cpus: Optional[int] = None) -> np.ndarray:
    """signal of the max projection of a scan: projection - local background (median filter of background_size
    pixels, gaps of the detector filled), 0 on the gaps and dead pixels"""
    from LaueTools import generaltools as GT
    image = np.asarray(projection, dtype=np.float32)
    dead = QD.dead_pixels(image)
    background = QD.median_filter_strips(QD.fill_dead(image, dead), int(background_size), nb_cpus or GT.available_cpus())
    return np.where(dead, 0., image - background)


def background_mask(signal: np.ndarray, dead: np.ndarray, pixels: Sequence[np.ndarray], min_signal: float = 20.,
                    nsigma: float = 3., margin: int = 2) -> np.ndarray:
    """pixels usable as background (True): not dead, not a reconstructed pixel of any spot, not above max(nsigma x
    noise, min_signal) in the signal of the max projection (projection_signal(): weak spots, tails), all dilated by
    margin pixels"""
    values = signal[~dead]
    sigma = 1.4826 * np.median(np.abs(values - np.median(values))) if len(values) else 0.
    busy = signal > max(nsigma * sigma, min_signal)
    if len(pixels):
        allpix = np.concatenate(pixels)
        busy[allpix[:, 1], allpix[:, 0]] = True
    if margin > 0:
        busy = ndimage.binary_dilation(busy, structure=np.ones((3, 3), bool), iterations=int(margin))
    return ~busy & ~dead


def background_operator(pixels: np.ndarray, clean: np.ndarray, box: Optional[Sequence[int]] = None,
                        columns: int = 2, rows: int = 1, search: int = 80) -> Tuple[np.ndarray, np.ndarray]:
    """background of the pixels of a spot as a linear combination of background pixels: in each row y of the spot, the
    `columns` nearest usable pixels (clean) of rows y - rows .. y + rows on the left of the spot and on its right
    (within search pixels; box (x0, x1, y0, y1) given: from the columns just outside the box), averaged on each side,
    then linear along X between the two sides (one side only: constant; none: the background of the nearest row of
    the spot that has background pixels)

    :param pixels: (n, 2) X, Y of the pixels of the spot
    :return: background pixels (m, 2) X, Y, weights (n, m): background of pixel i = weights[i] . background pixels
    """
    height, width = clean.shape
    index, positions = {}, []

    def take(x, y):
        key = (int(x), int(y))
        if key not in index:
            index[key] = len(positions)
            positions.append(key)
        return index[key]

    sides = {}
    for y in np.unique(pixels[:, 1]):
        xs = pixels[pixels[:, 1] == y, 0]
        a, b = (xs.min(), xs.max()) if box is None else (box[0], box[1])
        left, right = [], []
        for yy in range(max(0, y - rows), min(height, y + rows + 1)):
            seg = clean[yy, max(0, a - search):a][::-1]
            left += [take(a - 1 - i, yy) for i in np.flatnonzero(seg)[:columns]]
            seg = clean[yy, b + 1:min(width, b + 1 + search)]
            right += [take(b + 1 + i, yy) for i in np.flatnonzero(seg)[:columns]]
        sides[int(y)] = (left, right)
    positions = np.array(positions, dtype=np.int32).reshape(-1, 2)
    weights = np.zeros((len(pixels), len(positions)), dtype=np.float32)
    if not len(positions):
        return positions, weights
    with_sides = np.array(sorted(y for y, (le, ri) in sides.items() if le or ri))
    for i, (x, y) in enumerate(pixels):
        left, right = sides[int(y)]
        if not left and not right and len(with_sides):   # no background pixel in this row: nearest row with some
            left, right = sides[int(with_sides[np.abs(with_sides - y).argmin()])]
        if left and right:
            xl, xr = positions[left, 0].mean(), positions[right, 0].mean()
            t = (x - xl) / (xr - xl)
            weights[i, left] += (1. - t) / len(left)
            weights[i, right] += t / len(right)
        elif left or right:
            side = left or right
            weights[i, side] += 1. / len(side)
        else:
            weights[i, :] = 1. / len(positions)
    return positions, weights


def _data_indices(pixels: Sequence[np.ndarray], bg_pixels: Sequence[np.ndarray]) -> Dict[str, np.ndarray]:
    """flat pixel indices read in the images: for each spot its pixels then its background pixels; offset of each
    spot"""
    iy, ix, offsets = [], [], [0]
    for p, q in zip(pixels, bg_pixels):
        both = np.concatenate((p, q.reshape(-1, 2)))
        ix.append(both[:, 0])
        iy.append(both[:, 1])
        offsets.append(offsets[-1] + len(both))
    return {'iy': np.concatenate(iy).astype(np.int64), 'ix': np.concatenate(ix).astype(np.int64),
            'offsets': np.array(offsets, dtype=np.int64)}


def _box_indices(boxes: np.ndarray) -> Dict[str, np.ndarray]:
    """flat pixel indices of the boxes (rows y0..y1, columns x0 - 1 .. x1 + 1: one background column on each side),
    one box after the other (row major), and the offset of each box"""
    iy, ix, offsets = [], [], [0]
    for x0, x1, y0, y1 in np.asarray(boxes, dtype=int):
        gy, gx = np.mgrid[y0:y1 + 1, x0 - 1:x1 + 2]
        iy.append(gy.ravel())
        ix.append(gx.ravel())
        offsets.append(offsets[-1] + gy.size)
    return {'iy': np.concatenate(iy), 'ix': np.concatenate(ix), 'offsets': np.array(offsets, dtype=np.int64)}


def _boxes_of_image(imageindex):
    try:
        data = QD.read_image(QD._WORKER['scan'], imageindex)
    except Exception:
        return None
    boxes = QD._WORKER['boxes']
    return data[boxes['iy'], boxes['ix']].astype(np.float32)


def collect_boxes(scan: Dict[str, Any], boxes, nb_cpus: Optional[int] = None, progress_callback=None):
    """pixels of the boxes (spot_boxes(), or indices of _data_indices()) in all the images of the scan (images read in
    parallel)

    :return: data (nb images, nb pixels) float32 (nan for missing images), indices (_box_indices() or boxes)
    """
    indices = boxes if isinstance(boxes, dict) else _box_indices(boxes)
    nb_images = int(scan['nb_images'])
    t0 = time.time()
    images = QD._pool_map(_boxes_of_image, list(range(nb_images)), scan, indices, nb_cpus, progress_callback)
    data = np.full((nb_images, len(indices['iy'])), np.nan, dtype=np.float32)
    for k, image in enumerate(images):
        if image is not None:
            data[k] = image
    print(f'{len(indices["offsets"]) - 1} spots ({len(indices["iy"])} pixels) in {nb_images} images read in '
          f'{time.time() - t0:.1f} s', flush=True)
    return data, indices


# --------------------------------------------------------------------------------------
#  RECONSTRUCTION of one spot (worker) and of a scan
# --------------------------------------------------------------------------------------
_REC = {}
GLITCH_COUNTS = 2. ** 31   # pixel values above: detector glitches (e.g. EIGER overflow 2^32 - 1 in single images)
_PIXEL_CHUNK = 48   # pixels of a spot whose transmissions are computed together (memory: chunk x images x depths)


def _shadow_window(geometry, wire, box: Sequence[int], ybeam: np.ndarray, positions: np.ndarray,
                   margin_images: float = 3.) -> Optional[slice]:
    """images where the wire may mask a pixel of the box (x0, x1, y0, y1) for a source in the ybeam range"""
    x0, x1, y0, y1 = box
    ends = []
    for cx in (x0, x1):
        for cy in (y0, y1):
            pcam = geometry.pixel_point(cx, cy)
            front, back = wire.intersect_ray_fronts(np.array([ybeam[0], ybeam[-1]]) * 1e-3, pcam)
            ends.extend(np.ravel(front).tolist() + np.ravel(back).tolist())
    ends = np.array(ends, dtype=float)
    if not np.isfinite(ends).any():
        return None
    index = np.sort(geometry.position_to_index(np.array([np.nanmin(ends), np.nanmax(ends)])))
    start = int(max(0, np.floor(index[0] - margin_images)))
    stop = int(min(len(positions), np.ceil(index[1] + margin_images) + 1))
    return slice(start, stop) if stop > start else None


def _box_signal(k: int) -> np.ndarray:
    """signal (nb images, reconstructed pixels of spot k): intensity normalised by the monitor minus the background
    (background_operator(): linear along X in each row between background pixels on each side of the spot)"""
    data, norm = _REC['data'], _REC['norm']
    o0, o1 = _REC['data_offsets'][k], _REC['data_offsets'][k + 1]
    n = int(_REC['offsets'][k + 1] - _REC['offsets'][k])
    values = data[:, o0:o1].astype(float) / norm[:, None]
    weights = _REC['bg_weights'][k]
    if not weights.shape[1]:
        return values[:, :n]
    return values[:, :n] - values[:, n:] @ weights.T.astype(float)


def _reconstruct_spot(k: int):
    """depth profile of each reconstructed pixel of spot k: (rec (nb pixels, nb depths) float32, relative residual)"""
    geometry, ybeam = _REC['geometry'], _REC['ybeam']
    params, positions, valid = _REC['params'], _REC['positions'], _REC['valid']
    box = [int(v) for v in _REC['boxes'][k]]
    pix = _REC['pixels'][_REC['offsets'][k]:_REC['offsets'][k + 1]]
    signal = _box_signal(k)   # (nb images, pixels)
    pcam = np.array(geometry.pixel_point(pix[:, 0].astype(float), pix[:, 1].astype(float)),
                    dtype=float).reshape(3, -1).T   # (pixels, 3)
    # sub-sources of each depth bin
    step = float(params['ybeam_step'])
    over = max(1, int(params['oversampling']))
    sub = (np.arange(over) + 0.5) / over - 0.5
    ysub = ((ybeam[:, None] + sub[None, :] * step) * 1e-3).ravel()
    masked = np.zeros(len(positions), dtype=bool)   # images masked by a wire somewhere
    excluded_rows = np.zeros(len(positions), dtype=bool)
    windows = []
    for iw, wire in enumerate(geometry.wires):
        window = _shadow_window(geometry, wire, box, ybeam, positions)
        if window is None:
            continue
        if iw in geometry.excluded_wires:   # badly calibrated wire: its images are left out
            excluded_rows[window] = True
            continue
        windows.append((wire, window, float(wire.calc_abscoeff(_REC['energy'][k]))))
        masked[window] = True
    rows = valid & ~excluded_rows & np.isfinite(signal).all(axis=1)
    shadow_rows = np.flatnonzero(rows & masked)
    free_rows = np.flatnonzero(rows & ~masked)
    rec = np.zeros((len(pcam), len(ybeam)), dtype=np.float32)
    unresolved = np.zeros(len(pcam), dtype=np.float32)
    min_modulation = float(params.get('min_modulation', 0.) or 0.)
    residuals = []
    for c0 in range(0, len(pcam), _PIXEL_CHUNK):
        chunk = slice(c0, min(len(pcam), c0 + _PIXEL_CHUNK))
        transmission = np.ones((chunk.stop - c0, len(shadow_rows), len(ybeam)), dtype=float)
        for wire, window, mu in windows:
            inside = (shadow_rows >= window.start) & (shadow_rows < window.stop)
            if not inside.any():
                continue
            length = _chord_lengths(wire, positions[shadow_rows[inside]], ysub, pcam[chunk])
            transmission[:, inside, :] *= np.exp(-mu * length).reshape(chunk.stop - c0, -1, len(ybeam), over).mean(axis=3)
        for j, p in enumerate(range(chunk.start, chunk.stop)):
            matrix = transmission[j]
            target = signal[shadow_rows, p]
            # depth bins seen by the wires (transmission modulated over the scan); the others: one unresolved term
            if not len(matrix):   # pixel never shadowed by a wire during the scan: nothing localised
                seen = np.zeros(len(ybeam), dtype=bool) if min_modulation > 0 else np.ones(len(ybeam), dtype=bool)
            elif min_modulation > 0:
                seen = np.ptp(matrix, axis=0) > min_modulation
            else:
                seen = np.ones(len(ybeam), dtype=bool)
            columns = np.flatnonzero(seen)
            if seen.all():
                design = matrix
            else:
                level = matrix[:, ~seen].mean(axis=1, keepdims=True) if len(matrix) else np.ones((0, 1))
                design = np.hstack((matrix[:, columns], level))
            ones = np.ones((1, design.shape[1]))
            if len(free_rows):   # images without shadow: one equation sum(x) = mean, weight sqrt(nb images)
                w = np.sqrt(len(free_rows))
                design = np.vstack((design, w * ones))
                target = np.append(target, w * np.mean(signal[free_rows, p]))
            if not len(target):
                continue
            x, rnorm = nnls(design, target, maxiter=50 * design.shape[1])
            rec[p, columns] = x[:len(columns)]
            if not seen.all():
                unresolved[p] = x[-1]
            residuals.append(rnorm / max(np.linalg.norm(target), 1e-12))
    return rec, float(np.median(residuals)) if residuals else np.nan, unresolved


def reconstruct(results: Dict[str, Any], params: Optional[Dict[str, Any]] = None, nb_cpus: Optional[int] = None,
                motion=None, energies: Optional[np.ndarray] = None, progress_callback=None) -> Dict[str, Any]:
    """reconstruction of the boxes around the spots of the quick daxm results of a wire scan (with a wires
    calibration): intensity of each pixel as a function of the position of its source along the beam

    :param params: see DEFAULT_PARAMS
    :param motion: table of quickdaxm.wire_motion() (wire_positions 'corrected'; computed if None)
    :param energies: energy (keV) of each spot of results (absorption of the wires; nan: params['energy'])
    :return: dict 'rec' (nb pixels, nb depths) float32, 'pixels' (nb pixels, 2) X, Y, 'offsets' (pixels of spot k:
        offsets[k]:offsets[k + 1]), 'boxes' (nb spots, 4: x0, x1, y0, y1), 'ybeam' (centers of the depth bins,
        microns), 'xy' (X, Y of the spots), 'spot' (index of the quick daxm spot), 'residual' (relative, per spot),
        'positions' (wire positions used, mm), 'params', 'scan', 'calibfile', 'detfile', 'qd_ybeam' (ybeam of the
        quick daxm)
    """
    params = {**DEFAULT_PARAMS, **(params or {})}
    geometry = QD.geometry_of_results(results)
    if geometry is None:
        raise ValueError('a wires calibration is needed (calibfile of the quick daxm results)')
    spots = results['spots']
    indices = np.arange(len(spots['X'])) if params['spots'] is None else np.asarray(params['spots'], dtype=int)
    indices = indices[np.nan_to_num(spots['intensity'][indices]) >= float(params['min_spot_intensity'])]
    ybeam = depth_grid(results, params)
    positions = wire_positions(results, params, motion)
    geometry = QD.WireGeometry(geometry.wires, geometry.ccd_params, positions, geometry.sample_tilt,
                               geometry.excluded_wires)
    scan = results['scan']
    xy = np.column_stack((spots['X'][indices], spots['Y'][indices])).astype(float)
    projection = results.get('max_projection')
    if projection is None:
        projection = QD.max_projection(scan, nb_cpus=nb_cpus)
    t0 = time.time()
    rois = results.get('rois')
    roi_mask = roi_labels = None
    if rois is not None and isinstance(params['boxsize'], str):   # boxes of the map (quick daxm with ROIs)
        params['boxsize'] = 'rois'
        rois = np.asarray(rois)[indices]
        roi_mask = QD.read_roi_mask(results.get('params', {}).get('rois'))
        if roi_mask is not None:
            roi_labels = QD.spot_labels(roi_mask, rois, xy)
    if roi_mask is not None:   # signal under spots of any size (as the segmentation of the map)
        dead_ = QD.dead_pixels(projection)
        filled = QD.fill_dead(np.asarray(projection, np.float32), dead_)
        signal = np.where(dead_, 0., filled - QD.coarse_background(filled)).astype(np.float32)
    else:
        signal = projection_signal(projection, int(params['blob_background']), nb_cpus)
    boxes, pixels = spot_boxes(projection, xy, params['boxsize'], int(params['box_min']), int(params['box_max']),
                               float(params['blob_fraction']), float(params['blob_min_signal']),
                               int(params['blob_margin']), int(params['blob_background']), nb_cpus, signal=signal,
                               rois=rois, roi_pixels=params['roi_pixels'], roi_mask=roi_mask, roi_labels=roi_labels,
                               blob_extend=params['blob_extend'])
    dead = QD.dead_pixels(projection)
    if params['background'] == 'border':   # columns just outside the boxes (former versions: 1 column, no row average)
        clean = ~dead
    else:
        clean = background_mask(signal, dead, pixels, float(params['blob_min_signal']), margin=int(params['blob_margin']))
    bg_pixels, bg_weights = [], []
    for k, p in enumerate(pixels):
        q, w = background_operator(p, clean, boxes[k] if params['background'] == 'border' else None,
                                   int(params['bg_columns']), int(params['bg_rows']), int(params['bg_search']))
        bg_pixels.append(q)
        bg_weights.append(w)
    nb_bg = np.array([len(q) for q in bg_pixels])
    sizes = np.array([len(p) for p in pixels])
    print(f"boxes of {len(xy)} spots ({params['boxsize']}): {sizes.sum()} pixels to reconstruct, median "
          f"{np.median(boxes[:, 1] - boxes[:, 0] + 1):.0f} x {np.median(boxes[:, 3] - boxes[:, 2] + 1):.0f} pixels "
          f"(X x Y), largest {sizes.max()} pixels; background ({params['background']}): {nb_bg.sum()} pixels"
          + (f", {int((nb_bg == 0).sum())} spots without background pixels" if (nb_bg == 0).any() else '')
          + f" ({time.time() - t0:.1f} s)", flush=True)
    offsets = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    data, data_indices = collect_boxes(scan, _data_indices(pixels, bg_pixels), nb_cpus)
    pixels = np.concatenate(pixels).astype(np.int32)
    try:
        _, monitor = QD.read_wire_positions(scan['hdf5_file'], scan['scan_number'], scan.get('wire_motor', 'zf'),
                                            scan.get('hdf5_node'))
        monitor = None if monitor is None else monitor[QD.point_slice(scan)]
    except (KeyError, OSError, TypeError):
        monitor = None
    norm = np.ones(len(positions)) if monitor is None else np.asarray(monitor, float) / np.median(monitor)
    valid = np.isfinite(data).all(axis=1)
    valid[:int(params['skip_images'])] = False
    glitches = data >= GLITCH_COUNTS   # detector glitches (overflow values in single images): left out per spot
    if glitches.any():
        print(f'{int(glitches.any(axis=1).sum())} images with glitches (pixels >= {GLITCH_COUNTS:.3g} counts): these '
              'pixel values are left out', flush=True)
        data[glitches] = np.nan
    energy = np.full(len(indices), float(params['energy']))
    if energies is not None:
        given = np.asarray(energies, dtype=float)[indices]
        energy = np.where(np.isfinite(given), given, energy)
    _REC.update(data=data, geometry=geometry, ybeam=ybeam, params=params, positions=positions, valid=valid,
                boxes=boxes, data_offsets=data_indices['offsets'], pixels=pixels, offsets=offsets, norm=norm,
                energy=energy, bg_weights=bg_weights)
    from LaueTools import generaltools as GT
    nb_cpus = max(1, min(nb_cpus or GT.available_cpus(), len(indices)))
    t0 = time.time()
    out = [None] * len(indices)
    order = np.argsort(sizes)[::-1]   # largest boxes first: balanced workers
    pool = None
    try:
        if nb_cpus == 1:
            iterator = ((k, _reconstruct_spot(k)) for k in order)
        else:   # fork: the workers share the data of _REC
            pool = multiprocessing.get_context('fork').Pool(nb_cpus)
            iterator = pool.imap_unordered(_reconstruct_indexed, order, chunksize=1)
        for n, (k, res) in enumerate(iterator):
            out[k] = res
            if progress_callback is not None:
                progress_callback(n + 1, len(indices))
        if pool is not None:
            pool.close()
    finally:
        if pool is not None:
            pool.terminate()
        _REC.clear()
    print(f'{len(indices)} spots ({len(pixels)} pixels) reconstructed ({len(ybeam)} depths from {ybeam[0]:.0f} to '
          f'{ybeam[-1]:.0f} µm) in {time.time() - t0:.1f} s on {nb_cpus} cpus', flush=True)
    return {'rec': np.concatenate([o[0] for o in out]).astype(np.float32), 'pixels': pixels, 'offsets': offsets,
            'unresolved': np.concatenate([o[2] for o in out]).astype(np.float32),
            'boxes': boxes.astype(np.int32), 'ybeam': ybeam, 'xy': xy, 'spot': indices,
            'residual': np.array([o[1] for o in out]), 'positions': positions, 'params': params,
            'scan': scan, 'calibfile': results['calibfile'], 'detfile': results['detfile'],
            'yref': results.get('yref', 0.), 'sample_tilt': results.get('sample_tilt', 40.),
            'qd_ybeam': np.asarray(spots['ybeam'], float)[indices],
            'detector_offset': results.get('detector_offset', 'auto')}


def _reconstruct_indexed(k):
    return k, _reconstruct_spot(k)


# --------------------------------------------------------------------------------------
#  FILES
# --------------------------------------------------------------------------------------
_ARRAYS = ('rec', 'pixels', 'offsets', 'boxes', 'ybeam', 'xy', 'spot', 'residual', 'positions', 'qd_ybeam',
           'unresolved')


def save_rec(rec: Dict[str, Any], path: str) -> str:
    """save the results of reconstruct() in a hdf5 file"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with h5py.File(path, 'w') as f:
        for key in _ARRAYS:
            if key in rec:   # ('unresolved': not in former versions)
                f.create_dataset(key, data=rec[key], compression='gzip' if key in ('rec', 'pixels') else None)
        meta = {key: rec[key] for key in rec if key not in _ARRAYS}
        f.attrs['meta'] = json.dumps(meta, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v))
    return path


def _from_square_boxes(rec: Dict[str, Any]) -> Dict[str, Any]:
    """rec of former versions ('rec' (nb spots, 2b+1, 2b+1, nb depths), 'xy': box centers) in the pixel storage"""
    data = rec['rec']
    nb, size = data.shape[0], data.shape[1]
    b = (size - 1) // 2
    centers = np.rint(rec['xy']).astype(int)
    oy, ox = np.mgrid[-b:b + 1, -b:b + 1]
    pixels = np.concatenate([np.column_stack(((x + ox).ravel(), (y + oy).ravel())) for x, y in centers]) \
        if nb else np.zeros((0, 2), int)
    rec.update(rec=data.reshape(nb * size * size, data.shape[3]), pixels=pixels.astype(np.int32),
               offsets=np.arange(nb + 1, dtype=np.int64) * size * size,
               boxes=np.column_stack((centers[:, 0] - b, centers[:, 0] + b, centers[:, 1] - b,
                                      centers[:, 1] + b)).astype(np.int32))
    return rec


def load_rec(path: str) -> Dict[str, Any]:
    """results of reconstruct() saved by save_rec() (former square boxes converted to the pixel storage)"""
    with h5py.File(path, 'r') as f:
        rec = {key: f[key][()] for key in _ARRAYS if key in f}
        rec.update(json.loads(f.attrs['meta']))
    if rec['rec'].ndim == 4:
        rec = _from_square_boxes(rec)
    return rec


def geometry_of_rec(rec: Dict[str, Any]) -> QD.WireGeometry:
    """quickdaxm.WireGeometry of a reconstruction dict rec (keys calibfile, detfile, positions, optional yref (mm),
    sample_tilt (degrees, default 40))"""
    return QD.WireGeometry.from_files(rec['calibfile'], rec['detfile'], rec['positions'], rec.get('yref', 0.),
                                      sample_tilt=rec.get('sample_tilt', 40.))


# --------------------------------------------------------------------------------------
#  ANALYSIS of the reconstruction
# --------------------------------------------------------------------------------------
def _per_spot(rec: Dict[str, Any], values: np.ndarray) -> np.ndarray:
    """sum over the pixels of each spot of values (nb pixels, ...)"""
    return np.add.reduceat(values, rec['offsets'][:-1], axis=0)


def spot_profiles(rec: Dict[str, Any]) -> np.ndarray:
    """intensity of each spot (sum over its pixels) as a function of ybeam: (nb spots, nb depths)"""
    return _per_spot(rec, rec['rec'])


def spot_unresolved(rec: Dict[str, Any]) -> np.ndarray:
    """intensity of each spot (sum over its pixels) not localised along the beam (sources never crossed by a wire
    shadow edge during the scan, see min_modulation); zeros for the reconstructions of former versions"""
    if rec.get('unresolved') is None:
        return np.zeros(len(rec['offsets']) - 1)
    return _per_spot(rec, np.asarray(rec['unresolved'], float)[:, None])[:, 0]


def box_stack(rec: Dict[str, Any], k: int) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """reconstruction of spot k as an array (box rows Y, columns X, nb depths) (0: pixels not reconstructed) and its
    box (x0, x1, y0, y1)"""
    x0, x1, y0, y1 = (int(v) for v in rec['boxes'][k])
    pix = rec['pixels'][rec['offsets'][k]:rec['offsets'][k + 1]]
    stack = np.zeros((y1 - y0 + 1, x1 - x0 + 1, rec['rec'].shape[1]), dtype=np.float32)
    stack[pix[:, 1] - y0, pix[:, 0] - x0] = rec['rec'][rec['offsets'][k]:rec['offsets'][k + 1]]
    return stack, (x0, x1, y0, y1)


def compare_quickdaxm(rec: Dict[str, Any], min_fraction: float = 0.5):
    """position along the beam of each spot from the reconstruction (centroid of the part of its profile above
    min_fraction of its maximum, and the maximum) compared with the quick daxm (ybeam of its dips)

    :return: pandas DataFrame: spot, X, Y, ybeam_qd, ybeam_max, ybeam_rec, width_rec (above min_fraction, microns),
        intensity, residual, diff (ybeam_rec - ybeam_qd), nb_pixels (reconstructed), box (size X x Y)
    """
    import pandas as pd
    profiles = spot_profiles(rec)
    ybeam = rec['ybeam']
    rows = []
    for k, profile in enumerate(profiles):
        top = profile.max()
        x0, x1, y0, y1 = (int(v) for v in rec['boxes'][k])
        row = {'spot': int(rec['spot'][k]), 'X': rec['xy'][k, 0], 'Y': rec['xy'][k, 1], 'ybeam_qd': rec['qd_ybeam'][k],
               'ybeam_max': np.nan, 'ybeam_rec': np.nan, 'width_rec': np.nan, 'intensity': float(profile.sum()),
               'residual': rec['residual'][k], 'nb_pixels': int(rec['offsets'][k + 1] - rec['offsets'][k]),
               'box': f'{x1 - x0 + 1}x{y1 - y0 + 1}'}
        if top > 0:
            above = profile >= min_fraction * top
            row.update(ybeam_max=float(ybeam[np.argmax(profile)]),
                       ybeam_rec=float(np.sum(ybeam[above] * profile[above]) / np.sum(profile[above])),
                       width_rec=float(np.ptp(ybeam[above]) + rec['params']['ybeam_step']))
        rows.append(row)
    table = pd.DataFrame(rows)
    table['diff'] = table['ybeam_rec'] - table['ybeam_qd']
    return table


def depth_selection(rec: Dict[str, Any], ybeam_range: Sequence[float]) -> np.ndarray:
    """depth bins of rec with their center in ybeam_range (microns)"""
    return (rec['ybeam'] >= ybeam_range[0] - 1e-9) & (rec['ybeam'] <= ybeam_range[1] + 1e-9)


def depth_image(rec: Dict[str, Any], ybeam_range: Sequence[float], framedim=None) -> np.ndarray:
    """detector image [Y, X] of the sources in ybeam_range (sum of the depth bins), zero outside the reconstructed
    pixels"""
    if framedim is None:
        framedim = DictLT.dict_CCD[rec['scan']['CCDLabel']][0]
    return slice_image(rec, rec['rec'][:, depth_selection(rec, ybeam_range)].sum(axis=1), framedim)


def slice_image(rec: Dict[str, Any], values: np.ndarray, framedim) -> np.ndarray:
    """detector image [Y, X] of values (one per reconstructed pixel)"""
    image = np.zeros(framedim, dtype=np.float32)
    np.add.at(image, (rec['pixels'][:, 1], rec['pixels'][:, 0]), values)
    return image


def gnomonic_coordinates(rec: Dict[str, Any], ybeam_um: float = 0., x=None, y=None,
                         geometry: Optional[QD.WireGeometry] = None) -> Tuple[np.ndarray, np.ndarray]:
    """gnomonic coordinates (LaueTools: indexingImageMatching.ComputeGnomon_2, center 2theta 90, chi 0) of the
    reconstructed pixels (or of pixels x, y) for a source at ybeam_um (+ detector offset, as the .cor files)"""
    from LaueTools.indexingImageMatching import ComputeGnomon_2
    geometry = geometry or geometry_of_rec(rec)
    if x is None:
        x, y = rec['pixels'][:, 0].astype(float), rec['pixels'][:, 1].astype(float)
    offset = QD.detector_offset_um({'calibfile': rec['calibfile'], 'detector_offset': rec.get('detector_offset')})
    twicetheta, chi = geometry.scattering_angles(np.asarray(x, float), np.asarray(y, float), ybeam_um + offset)
    gx, gy = ComputeGnomon_2((np.ravel(twicetheta), np.ravel(chi)))
    return gx, gy


def gnomonic_image(gx: np.ndarray, gy: np.ndarray, values: np.ndarray, extent: Sequence[float],
                   shape: Tuple[int, int]) -> np.ndarray:
    """image [rows: gnomonic Y, columns: gnomonic X] of values at gnomonic coordinates gx, gy, binned on a grid of
    shape (nb rows, nb columns) covering extent (gx min, gx max, gy min, gy max); a bin gets the sum of its pixels"""
    nr, nc = shape
    col = np.floor((gx - extent[0]) / (extent[1] - extent[0]) * nc).astype(int)
    row = np.floor((gy - extent[2]) / (extent[3] - extent[2]) * nr).astype(int)
    ok = (col >= 0) & (col < nc) & (row >= 0) & (row < nr)
    image = np.bincount(row[ok] * nc + col[ok], weights=np.asarray(values, float)[ok], minlength=nr * nc)
    return image.reshape(nr, nc).astype(np.float32)


def slice_spots(rec: Dict[str, Any], ybeam_range: Sequence[float], min_fraction: float = 0.2,
                min_intensity: float = 0., totals_best: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """spots of the depth slice ybeam_range (as write_depth_peaklists()): those whose reconstructed intensity in the
    slice is at least min_fraction of their intensity in their brightest slice (totals_best, default: brightest depth
    bin x nb of bins of the slice) and min_intensity; X, Y: centroid of the intensity of the slice

    :return: dict 'index' (in rec), 'X', 'Y', 'intensity', 'fraction'
    """
    sel = depth_selection(rec, ybeam_range)
    values = rec['rec'][:, sel].sum(axis=1)
    total = _per_spot(rec, values)
    if totals_best is None:
        totals_best = spot_profiles(rec).max(axis=1) * max(1, int(sel.sum()))
    keep = (total > 0) & (total >= min_fraction * totals_best) & (total >= min_intensity)
    sx = _per_spot(rec, values * rec['pixels'][:, 0])
    sy = _per_spot(rec, values * rec['pixels'][:, 1])
    index = np.flatnonzero(keep)
    return {'index': index, 'X': sx[keep] / total[keep], 'Y': sy[keep] / total[keep], 'intensity': total[keep],
            'fraction': total[keep] / np.maximum(totals_best[keep], 1e-12)}


def _write_cor(rec, geometry, x, y, intensity, ysource, folder, prefix, extra: Dict[str, np.ndarray], comment: str):
    offset = QD.detector_offset_um({'calibfile': rec['calibfile'], 'detector_offset': rec.get('detector_offset')})
    twicetheta, chi = geometry.scattering_angles(x, y, ysource + offset)
    detparams, _ = IOLT.readfile_det(rec['detfile'], nbCCDparameters=6, verbose=0)
    ccdlabel = rec['scan']['CCDLabel']
    pixelsize = geometry.ccd_params[5]
    param = {key: float(value) for key, value in zip(('dd', 'xcen', 'ycen', 'xbet', 'xgam'), detparams[:5])}
    param.update(pixelsize=pixelsize, xpixelsize=pixelsize, ypixelsize=pixelsize, CCDLabel=ccdlabel,
                 framedim=DictLT.dict_CCD[ccdlabel][0], kf_direction='Z>0')
    os.makedirs(folder, exist_ok=True)
    IOLT.writefile_cor(prefix, np.ravel(twicetheta), np.ravel(chi), x, y, intensity, param=param,
                       comments=[comment + f' (+ {offset:.2f} microns: depth zero relative to the detector calibration)'],
                       dirname_output=folder,
                       dict_data_spotsproperties={'columnsname': list(extra),
                                                  'data_spotsproperties': np.column_stack(list(extra.values()))})
    return os.path.join(folder, prefix + '.cor')


def sort_cor_by_intensity(path) -> bool:
    """rows of the spots of a .cor file by decreasing intensity (column I), header and footer comments kept: the
    indexation takes the first rows as the brightest spots (.cor files of write_depth_peaklists() written before
    2026-11-20 are in the order of the spots of the reconstruction). Returns True if the file was rewritten"""
    with open(path) as f:
        lines = f.readlines()
    header = next((k for k, line in enumerate(lines) if line.strip() and not line.startswith('#')), None)
    if header is None:
        return False
    names = lines[header].split()
    if 'I' not in names:
        return False
    col = names.index('I')
    k = header + 1
    rows = []
    while k < len(lines) and lines[k].strip() and not lines[k].startswith('#'):
        rows.append(lines[k])
        k += 1
    intensities = [float(r.split()[col]) for r in rows]
    if all(a >= b for a, b in zip(intensities, intensities[1:])):
        return False
    order = sorted(range(len(rows)), key=lambda i: -intensities[i])
    with open(path, 'w') as f:
        f.writelines(lines[:header + 1] + [rows[i] for i in order] + lines[k:])
    return True


def write_depth_peaklists(rec: Dict[str, Any], folder: str, prefix: str = 'rec', step: float = 2.,
                          thickness: Optional[float] = None, min_fraction: float = 0.2, min_intensity: float = 0.,
                          min_spots: int = 6) -> List[Dict[str, Any]]:
    """one .cor file per depth slice: <prefix>_0000.cor ... (index = slice index, as quickdaxm.write_depth_slices())
    with the spots whose reconstructed intensity in the slice is at least min_fraction of their intensity in their
    brightest slice and min_intensity; X, Y: centroid of the reconstructed intensity of the slice in the box; 2theta
    and chi computed for a source at the center of the slice. Also slices.yaml (list of the slices). The first and
    last depth bins (sources outside the range of the reconstruction) are not in any slice

    :param step: distance between slice centers (microns of ybeam); thickness: default step
    :return: list of dict (index, ybeam, depth, nb_spots, file)
    """
    import yaml
    thickness = step if thickness is None else thickness
    geometry = geometry_of_rec(rec)
    ybeam, data = rec['ybeam'], rec['rec']
    X, Y = rec['pixels'][:, 0].astype(float), rec['pixels'][:, 1].astype(float)
    # first and last depth bins left out: they collect the sources outside the range of the reconstruction
    centers = np.arange(ybeam[1] + 0.5 * thickness, ybeam[-2] - 0.5 * thickness + 1e-6, step)
    sums = []
    for center in centers:
        sel = np.abs(ybeam - center) <= 0.5 * thickness + 1e-9
        sums.append(data[:, sel].sum(axis=1))           # (nb pixels,)
    sums = np.array(sums)                                # (nb slices, nb pixels)
    totals = _per_spot(rec, sums.T).T                    # (nb slices, nb spots)
    best = totals.max(axis=0)
    slices = []
    for s, center in enumerate(centers):
        keep = (totals[s] > 0) & (totals[s] >= min_fraction * best) & (totals[s] >= min_intensity)
        info = {'index': s, 'ybeam': float(center), 'depth': float(geometry.depth(center)), 'nb_spots': int(keep.sum()),
                'file': None}
        if keep.sum() >= max(1, min_spots):
            total = totals[s][keep]
            x = _per_spot(rec, sums[s] * X)[keep] / total
            y = _per_spot(rec, sums[s] * Y)[keep] / total
            extra = {'spot': rec['spot'][keep].astype(float), 'fraction': totals[s][keep] / best[keep],
                     'ybeam_qd': rec['qd_ybeam'][keep]}
            # spots by decreasing intensity, as a peak search: the indexation starts from the first rows (central
            # spots, spots set B) taken as the brightest
            order = np.argsort(-total, kind='stable')
            total, x, y = total[order], x[order], y[order]
            extra = {key: value[order] for key, value in extra.items()}
            info['file'] = _write_cor(rec, geometry, x, y, total, center, folder, f'{prefix}_{s:04d}', extra,
                                      f'daxm reconstruction: slice ybeam {center:.1f} +- {0.5 * thickness:.1f} microns')
        slices.append(info)
    with open(os.path.join(folder, 'slices.yaml'), 'w') as f:
        yaml.safe_dump({'step': float(step), 'thickness': float(thickness), 'min_fraction': float(min_fraction),
                        'slices': slices}, f, sort_keys=False)
    return slices


# --------------------------------------------------------------------------------------
#  PLOTS
# --------------------------------------------------------------------------------------
def plot_spot(rec: Dict[str, Any], k: int, nb_images: int = 8, axes=None):
    """reconstruction of spot k (index in rec): its profile along the beam (with the quick daxm position) and its box
    at the nb_images brightest depths"""
    import matplotlib.pyplot as plt
    profile = spot_profiles(rec)[k]
    ybeam = rec['ybeam']
    if axes is None:
        fig = plt.figure(figsize=(12, 4.2), layout='constrained')
        grid = fig.add_gridspec(2, 1 + (nb_images + 1) // 2, width_ratios=[3] + [1] * ((nb_images + 1) // 2))
        axes = [fig.add_subplot(grid[:, 0])] + [fig.add_subplot(grid[i % 2, 1 + i // 2]) for i in range(nb_images)]
    axes[0].plot(ybeam, profile, '.-')
    if np.isfinite(rec['qd_ybeam'][k]):
        axes[0].axvline(rec['qd_ybeam'][k], color='tab:red', lw=1, label='quick daxm')
        axes[0].legend(fontsize=8)
    axes[0].set_xlabel('ybeam (µm)')
    axes[0].set_ylabel('intensity')
    axes[0].set_title(f"spot {int(rec['spot'][k])} X={rec['xy'][k, 0]:.0f} Y={rec['xy'][k, 1]:.0f}"
                      f"  residual {rec['residual'][k]:.2f}", fontsize=9)
    order = np.sort(np.argsort(profile)[::-1][:len(axes) - 1])
    stack, (x0, x1, y0, y1) = box_stack(rec, k)
    vmax = stack.max()
    for ax, j in zip(axes[1:], order):
        ax.imshow(stack[:, :, j], vmin=0, vmax=vmax, origin='upper', extent=(x0 - 0.5, x1 + 0.5, y1 + 0.5, y0 - 0.5))
        ax.set_title(f'{ybeam[j]:.0f} µm', fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    return axes


def plot_profiles_map(rec: Dict[str, Any], order: str = 'qd', ax=None, normalise: bool = True):
    """profiles along the beam of all the spots (one row per spot, sorted by quick daxm ybeam), normalised"""
    import matplotlib.pyplot as plt
    profiles = spot_profiles(rec)
    if normalise:
        profiles = profiles / np.maximum(profiles.max(axis=1, keepdims=True), 1e-12)
    keys = rec['qd_ybeam'] if order == 'qd' else np.argmax(profiles, axis=1)
    sort = np.argsort(np.nan_to_num(keys, nan=np.inf))
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5), layout='constrained')
    ybeam = rec['ybeam']
    ax.imshow(profiles[sort], aspect='auto', origin='lower', interpolation='nearest',
              extent=[ybeam[0], ybeam[-1], 0, len(sort)])
    ax.plot(rec['qd_ybeam'][sort], np.arange(len(sort)) + 0.5, 'r.', ms=2, label='ybeam of the dips (quickdaxm.h5)')
    ax.set_xlabel('ybeam (µm)')
    ax.set_ylabel('ROIs (sorted by the ybeam of their dips; top: no dip)')
    ax.set_title('reconstructed intensity of each ROI vs depth (normalised)', fontsize=9)
    ax.legend(fontsize=8, loc='lower right')
    return ax


# --------------------------------------------------------------------------------------
#  BROWSER of the reconstructed boxes (3D)
# --------------------------------------------------------------------------------------
def archipelago(rec: Dict[str, Any], k: int, margin: int = 2) -> np.ndarray:
    """spot k and the spots with a reconstructed pixel within margin pixels of its box (neighbours of an archipelago
    of broad spots), spot k first"""
    x0, x1, y0, y1 = (int(v) for v in rec['boxes'][k])
    px, py = rec['pixels'][:, 0], rec['pixels'][:, 1]
    near = (px >= x0 - margin) & (px <= x1 + margin) & (py >= y0 - margin) & (py <= y1 + margin)
    owners = np.searchsorted(rec['offsets'], np.flatnonzero(near), side='right') - 1
    others = [int(j) for j in np.unique(owners) if j != k]
    return np.array([k] + others, dtype=int)


def group_stack(rec: Dict[str, Any], spots: Sequence[int]):
    """reconstruction of a group of spots as one array (Y, X, depths) over their common bounding box, with the owner
    of each pixel (index in spots, -1: not reconstructed) and the box (x0, x1, y0, y1)"""
    parts = [(rec['pixels'][rec['offsets'][k]:rec['offsets'][k + 1]], rec['rec'][rec['offsets'][k]:rec['offsets'][k + 1]])
             for k in spots]
    allpix = np.concatenate([p for p, _ in parts])
    x0, y0 = allpix.min(axis=0)
    x1, y1 = allpix.max(axis=0)
    stack = np.zeros((y1 - y0 + 1, x1 - x0 + 1, rec['rec'].shape[1]), dtype=np.float32)
    owner = np.full(stack.shape[:2], -1, dtype=int)
    for j, (p, v) in enumerate(parts):
        stack[p[:, 1] - y0, p[:, 0] - x0] += v
        owner[p[:, 1] - y0, p[:, 0] - x0] = j
    return stack, owner, (int(x0), int(x1), int(y0), int(y1))


class BoxBrowser:
    """3D view of the reconstruction of one spot, or of an archipelago of touching spots (interactive backend
    %matplotlib widget and ipywidgets; the 3D view rotates with the mouse):
    - 3D: reconstructed voxels (pixel X, pixel Y, ybeam) above `threshold` x the maximum of the group, size and colour
      by intensity (or colour by spot: each spot of the archipelago its colour)
    - projections X - ybeam and Y - ybeam (sum over the other pixel axis): a grain is a band along the beam, grains
      at different depths are separated bands
    - image of the group at the ybeam of the slider (thickness: `thickness` µm), white lines: limits between the
      pixels of the spots (each pixel is reconstructed once, for its nearest spot), crosses: spot positions
    - intensity of each spot vs ybeam, line: ybeam of the slider; dashed: quick daxm ybeam of the spot
    Spot: index in rec (box 'spot'), 'prev' / 'next' in the order of the menu 'order' (intensity, box size, quick daxm
    ybeam), or set_spot(k), or a click on a spot in DW.RecBrowser (rec_browser.box_browser = this browser).

    rec: results of reconstruct() / load_rec(), or path of a rec.h5 file. Attributes: spot (current), group (spots
    shown), stack (Y, X, depths array of the group), box (x0, x1, y0, y1)"""

    ORDERS = ('intensity', 'box size', 'quick daxm ybeam', 'index')

    def __init__(self, rec, spot: Optional[int] = None, neighbours: bool = True, threshold: float = 0.05,
                 thickness: float = 2., color: str = 'intensity', max_points: int = 20000, figsize=(13, 8.5)):
        import matplotlib.pyplot as plt
        self.path = None
        self.set_rec(rec, redraw=False)
        self.neighbours, self.threshold, self.thickness = bool(neighbours), float(threshold), float(thickness)
        self.color, self.max_points = color, int(max_points)
        self.order = 'intensity'
        self.spot = int(spot) if spot is not None else int(self._ordered()[0])
        self.ybeam = None
        interactive = 'ipympl' in plt.get_backend() or 'widget' in plt.get_backend().lower()
        import contextlib
        with plt.ioff() if interactive else contextlib.nullcontext():
            self.fig = plt.figure(figsize=figsize, layout='constrained')
        grid = self.fig.add_gridspec(2, 3, width_ratios=[1.5, 1, 1])
        self.ax3d = self.fig.add_subplot(grid[:, 0], projection='3d')
        self.ax_xz = self.fig.add_subplot(grid[0, 1])
        self.ax_yz = self.fig.add_subplot(grid[1, 1])
        self.ax_img = self.fig.add_subplot(grid[0, 2])
        self.ax_prof = self.fig.add_subplot(grid[1, 2])
        self.w, self.out = {}, None
        try:
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError:
            self.update()
            print('ipywidgets not installed: .set_spot(k), .update()')
            return
        self.w['spot'] = widgets.BoundedIntText(value=self.spot, min=0, max=len(self.rec['spot']) - 1,
                                                description='spot', layout=widgets.Layout(width='150px'))
        self.w['prev'] = widgets.Button(description='prev', layout=widgets.Layout(width='60px'))
        self.w['next'] = widgets.Button(description='next', layout=widgets.Layout(width='60px'))
        self.w['order'] = widgets.Dropdown(options=list(self.ORDERS), value=self.order, description='order',
                                           layout=widgets.Layout(width='220px'))
        self.w['neighbours'] = widgets.Checkbox(value=self.neighbours, description='archipelago', indent=False,
                                                layout=widgets.Layout(width='110px'))
        self.w['color'] = widgets.ToggleButtons(options=['intensity', 'spot'], value=self.color,
                                                style={'button_width': '75px'})
        self.w['threshold'] = widgets.FloatLogSlider(value=self.threshold, base=10, min=-3, max=-0.3, step=0.05,
                                                     description='3D threshold', continuous_update=False,
                                                     style={'description_width': 'initial'})
        self.w['ybeam'] = widgets.FloatSlider(value=0., min=float(self.rec['ybeam'][0]), max=float(self.rec['ybeam'][-1]),
                                              step=float(np.median(np.diff(self.rec['ybeam']))) if len(self.rec['ybeam']) > 1 else 1.,
                                              description='ybeam (µm)', continuous_update=False, readout_format='.1f',
                                              layout=widgets.Layout(width='45%'), style={'description_width': 'initial'})
        self.w['thickness'] = widgets.BoundedFloatText(value=self.thickness, min=0.5, max=200., step=1.,
                                                       description='thickness (µm)', layout=widgets.Layout(width='190px'),
                                                       style={'description_width': 'initial'})
        self.info = widgets.HTML()
        self.w['prev'].on_click(lambda b: self._step(-1))
        self.w['next'].on_click(lambda b: self._step(1))
        for key in ('spot', 'order', 'neighbours', 'color', 'threshold', 'ybeam', 'thickness'):
            self.w[key].observe(lambda change, key=key: self._on_change(key, change['new']), names='value')
        if isinstance(self.fig.canvas, widgets.DOMWidget):
            self.fig.canvas.header_visible = False
            figure = self.fig.canvas
        else:
            self.out = figure = widgets.Output()
        display(widgets.VBox([widgets.HBox([self.w['spot'], self.w['prev'], self.w['next'], self.w['order'],
                                            self.w['neighbours'], self.w['color']]),
                              widgets.HBox([self.w['threshold'], self.w['ybeam'], self.w['thickness']]),
                              self.info, figure]))
        self.update()

    # --- data
    def set_rec(self, rec, redraw: bool = True):
        """reconstruction shown (results or path of rec.h5); the spot is kept if it exists"""
        if isinstance(rec, (str, os.PathLike)):
            if str(rec) != self.path:
                self.path, self.rec = str(rec), load_rec(str(rec))
        else:
            self.path, self.rec = None, rec
        self.profiles = spot_profiles(self.rec)
        if redraw:
            self.spot = min(self.spot, len(self.rec['spot']) - 1)
            if 'spot' in self.w:
                self.w['spot'].max = len(self.rec['spot']) - 1
            self.update()

    def _ordered(self) -> np.ndarray:
        order = getattr(self, 'order', 'intensity')
        if order == 'box size':
            return np.argsort(np.diff(self.rec['offsets']))[::-1]
        if order == 'quick daxm ybeam':
            return np.argsort(np.nan_to_num(self.rec['qd_ybeam'], nan=np.inf))
        if order == 'index':
            return np.arange(len(self.rec['spot']))
        return np.argsort(self.profiles.sum(axis=1))[::-1]

    def _step(self, direction: int):
        order = list(self._ordered())
        i = order.index(self.spot) if self.spot in order else 0
        self.set_spot(order[int(np.clip(i + direction, 0, len(order) - 1))])

    def set_spot(self, k: int):
        """show spot k (index in rec)"""
        self.spot = int(k)
        if 'spot' in self.w and self.w['spot'].value != self.spot:
            self.w['spot'].value = self.spot   # (calls update())
        else:
            self.update()

    def _on_change(self, key, value):
        try:
            if key == 'spot':
                self.spot = int(value)
            elif key == 'order':
                self.order = value
                return
            elif key == 'neighbours':
                self.neighbours = bool(value)
            elif key == 'color':
                self.color = value
            elif key == 'threshold':
                self.threshold = float(value)
            elif key == 'ybeam':
                self.ybeam = float(value)
            elif key == 'thickness':
                self.thickness = float(value)
            self.update(keep_ybeam=key != 'spot')
        except Exception as exc:   # errors of widget callbacks are not shown in the notebook otherwise
            self.info.value = f'<span style="color:red">{type(exc).__name__}: {exc}</span>'

    # --- display
    def update(self, keep_ybeam: bool = False):
        """redraw the 3D view and the slices of the spot (or of its archipelago of touching spots); keep_ybeam: keep
        the depth slider, else go to the brightest depth of the spot"""
        import matplotlib.pyplot as plt
        rec, k = self.rec, self.spot
        ybeam = rec['ybeam']
        self.group = archipelago(rec, k) if self.neighbours else np.array([k])
        self.stack, owner, self.box = group_stack(rec, self.group)
        x0, x1, y0, y1 = self.box
        top = float(self.stack.max()) if self.stack.size else 0.
        if not keep_ybeam or self.ybeam is None:   # brightest depth of the spot
            self.ybeam = float(ybeam[int(np.argmax(self.profiles[k]))])
            if 'ybeam' in self.w:
                with self.w['ybeam'].hold_trait_notifications():
                    self.w['ybeam'].value = self.ybeam
        colors = plt.get_cmap('tab10')
        # 3D
        ax = self.ax3d
        ax.cla()
        iy, ix, iz = np.nonzero(self.stack >= self.threshold * top) if top > 0 else (np.array([], int),) * 3
        values = self.stack[iy, ix, iz]
        if len(values) > self.max_points:
            keep = np.argsort(values)[::-1][:self.max_points]
            iy, ix, iz, values = iy[keep], ix[keep], iz[keep], values[keep]
        if len(values):
            sizes = 2 + 40 * np.sqrt(values / top)
            if self.color == 'spot':
                c = [colors(int(owner[a, b]) % 10) for a, b in zip(iy, ix)]
                ax.scatter(ix + x0, iy + y0, ybeam[iz], s=sizes, c=c, alpha=0.6, lw=0)
            else:
                sc = ax.scatter(ix + x0, iy + y0, ybeam[iz], s=sizes, c=np.log10(1 + values), cmap='viridis',
                                alpha=0.6, lw=0)
        ax.set_xlabel('X (pixel)'); ax.set_ylabel('Y (pixel)'); ax.set_zlabel('ybeam (µm)')
        ax.set_xlim(x0 - 0.5, x1 + 0.5); ax.set_ylim(y1 + 0.5, y0 - 0.5)
        ax.set_title(f'{len(values)} voxels >= {self.threshold:.3g} x max', fontsize=8)
        # projections
        extent_z = (ybeam[0] - 0.5 * (ybeam[1] - ybeam[0]) if len(ybeam) > 1 else ybeam[0] - 0.5,
                    ybeam[-1] + 0.5 * (ybeam[1] - ybeam[0]) if len(ybeam) > 1 else ybeam[-1] + 0.5)
        for axp, proj, lo, hi, label in ((self.ax_xz, self.stack.sum(axis=0), x0, x1, 'X (pixel)'),
                                         (self.ax_yz, self.stack.sum(axis=1), y0, y1, 'Y (pixel)')):
            axp.cla()
            axp.imshow(np.log10(1 + np.maximum(proj.T, 0)), origin='lower', aspect='auto', cmap='magma',
                       extent=(lo - 0.5, hi + 0.5, extent_z[0], extent_z[1]), interpolation='nearest')
            axp.axhline(self.ybeam, color='w', lw=0.6, ls=':')
            axp.set_xlabel(label); axp.set_ylabel('ybeam (µm)')
            axp.set_title(f'projection {label[0]} - ybeam (sum over {"Y" if label[0] == "X" else "X"}, log)', fontsize=8)
        # image at ybeam
        sel = np.abs(ybeam - self.ybeam) <= 0.5 * self.thickness + 1e-9
        image = self.stack[:, :, sel].sum(axis=2)
        axi = self.ax_img
        axi.cla()
        axi.imshow(image, origin='upper', cmap='magma', interpolation='nearest',
                   extent=(x0 - 0.5, x1 + 0.5, y1 + 0.5, y0 - 0.5), vmin=0, vmax=max(float(image.max()), 1e-9))
        if len(self.group) > 1:
            gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
            for j in range(len(self.group)):
                if (owner == j).any():
                    axi.contour(gx, gy, (owner == j).astype(float), levels=[0.5], colors=[colors(j % 10)],
                                linewidths=0.8)
        for j, s in enumerate(self.group):
            axi.plot(*rec['xy'][s], '+', color=colors(j % 10), ms=9, mew=1.5)
        axi.set_xlim(x0 - 0.5, x1 + 0.5); axi.set_ylim(y1 + 0.5, y0 - 0.5)
        axi.set_title(f'ybeam {self.ybeam - 0.5 * self.thickness:.1f} to {self.ybeam + 0.5 * self.thickness:.1f} µm',
                      fontsize=8)
        # profiles
        axr = self.ax_prof
        axr.cla()
        for j, s in enumerate(self.group[:10]):
            axr.plot(ybeam, self.profiles[s], '-', color=colors(j % 10), lw=1.6 if j == 0 else 0.9,
                     label=f"spot {s}" + (' (shown)' if j == 0 else ''))
            if np.isfinite(rec['qd_ybeam'][s]):
                axr.axvline(rec['qd_ybeam'][s], color=colors(j % 10), ls='--', lw=0.7)
        axr.axvspan(self.ybeam - 0.5 * self.thickness, self.ybeam + 0.5 * self.thickness, color='0.85', zorder=0)
        axr.set_xlabel('ybeam (µm)'); axr.set_ylabel('intensity of the spot')
        axr.legend(fontsize=7)
        n = int(rec['offsets'][k + 1] - rec['offsets'][k])
        title = (f"spot {k} (quick daxm spot {int(rec['spot'][k])}) X={rec['xy'][k, 0]:.1f} Y={rec['xy'][k, 1]:.1f}: "
                 f"{n} pixels, box {self.box[1] - self.box[0] + 1} x {self.box[3] - self.box[2] + 1}"
                 + (f" with {len(self.group) - 1} neighbours" if len(self.group) > 1 else '')
                 + f", residual {rec['residual'][k]:.2f}, quick daxm ybeam {rec['qd_ybeam'][k]:.1f} µm")
        self.fig.suptitle(title, fontsize=9)
        if hasattr(self, 'info'):
            self.info.value = (f"{len(rec['spot'])} spots; background {rec['params'].get('background', 'border')}, "
                               f"boxes {rec['params'].get('boxsize')}" + (f" ({self.path})" if self.path else ''))
        if self.out is None:
            self.fig.canvas.draw_idle()
        else:
            from IPython.display import display, clear_output
            with self.out:
                clear_output(wait=True)
                display(self.fig)


# --------------------------------------------------------------------------------------
#  BROWSER of the ROIs of a reconstructed point: raw images, intensity profile with dips, depth profile
# --------------------------------------------------------------------------------------
class RoiRecBrowser:
    """quality check of the reconstruction of one wire scan, ROI by ROI (ipywidgets; %matplotlib widget or inline):

    - top left: **intensity profile of the ROI** vs image index (top axis: wire position zf): mean of the raw pixels
      of the ROI minus, row by row, the median of the `margin` pixels left and right of it in the same row (black; red line: current image), and the
      profile of the quick daxm (`results`, scaled, grey) with its dips (grey bands, red / green: entry / exit edges);
      dotted magenta: the image of the slider
    - top right: **reconstructed intensity vs depth** (ybeam, beam from right to left; sum over the pixels of the
      ROI), dashed: position of the quick daxm; text: intensity not localised by the wires ('unresolved') and residual
    - bottom left: **raw image of the ROI** (+ margin) at the current image (slider image index; contrast slider
      log10): glitches, spot changing shape or leaving the ROI (red rectangle; dots: pixels reconstructed)
    - bottom right: **reconstructed ROI at the depth** of the slider (thickness: one depth bin)

    Static image by default (live False: always displayed), checkbox LIVE: interactive figure (zoom, hovering).
    ROI: menu (order: intensity, unresolved fraction, residual, no dip first), prev / next; its wire (the one whose
    dip gives its ybeam, and the wires of all its dips: menu, title, labels w<k> on the dips). Spin box 'wire' (-1:
    all; argument wire): only the ROIs with a dip of this wire; 'overlay': the depth profiles of all these ROIs
    normalised (grey) with the current one (blue): the ROIs of one grain masked by the same wire should agree.
    Reading (read_all False, default): only the image of the slider is read (cache of the ROIs of the last images:
    fast even on one cpu), the profile is the one of the quick daxm results (with the ROIs of the map: sum of the ROI
    pixels above the background of their row, computed from the raw images); button 'read all images' (or
    read_all True): the ROIs in all the images (collect_boxes(), parallel: ~2 s on a node, ~1 min on one cpu), profile
    = mean of the ROI pixels minus the background of their row, auto contrast over the whole scan."""

    ORDERS = ('intensity', 'unresolved fraction', 'residual', 'without dips first')

    def __init__(self, rec: Dict[str, Any], results: Optional[Dict[str, Any]] = None, margin: int = 5,
                 roi: Optional[int] = None, nb_cpus: Optional[int] = None, figsize=(15, 9), read_all: bool = False,
                 cache_images: int = 64, wire: int = -1, live: bool = False):
        import ipywidgets as widgets
        from IPython.display import display
        if results is not None:   # the quick daxm results of this reconstruction? (same spots at the same pixels)
            spot = np.asarray(rec['spot'], int)
            ok = spot.max(initial=-1) < len(results['spots']['X'])
            if ok:
                xy = np.column_stack((results['spots']['X'][spot], results['spots']['Y'][spot]))
                ok = np.nanmax(np.abs(xy - np.asarray(rec['xy'], float)[:, :2]), initial=0.) < 1.
            if not ok:
                from LaueTools import generaltools as GT
                GT.printyellow('the quick daxm results are not those of this reconstruction (spots computed again '
                               'since?): profiles and wires of the dips not shown; reconstruct the point again')
                results = None
        self.rec, self.results, self.margin, self.figsize = rec, results, int(margin), figsize
        self.profiles = spot_profiles(rec)
        self.unresolved = spot_unresolved(rec)
        total = self.profiles.sum(axis=1) + self.unresolved
        self.total = total
        self.positions = np.asarray(rec['positions'], float)
        framedim = DictLT.dict_CCD[rec['scan']['CCDLabel']][0]
        b = np.asarray(rec['boxes'], int)
        m = self.margin
        self.view_boxes = np.column_stack((np.maximum(1, b[:, 0] - m), np.minimum(framedim[1] - 2, b[:, 1] + m),
                                           np.maximum(0, b[:, 2] - m), np.minimum(framedim[0] - 1, b[:, 3] + m)))
        # raw pixels of the views (box + margin; _box_indices adds one column on each side)
        self.indices = _box_indices(self.view_boxes)
        # wires of each ROI (quick daxm results): the wire whose dip gives the ybeam of the spot, and the wires of all
        # its dips (not excluded)
        nb = len(b)
        self.used_wire = np.full(nb, -1, dtype=int)
        self.dip_wires = [set() for _ in range(nb)]
        nb_wires = 4
        if results is not None:
            spots_wire = np.asarray(results['spots'].get('wire', np.full(len(results['spots']['X']), -1)))
            dips = results['dips']
            excluded = np.asarray(dips.get('excluded', np.zeros(len(dips['spot']))), dtype=float)
            for k, spot in enumerate(np.asarray(rec['spot'], int)):
                if spot < len(spots_wire):
                    self.used_wire[k] = int(spots_wire[spot])
                for d in np.flatnonzero(dips['spot'] == spot):
                    if dips['wire'][d] >= 0 and not excluded[d] > 0:
                        self.dip_wires[k].add(int(dips['wire'][d]))
            if len(dips['wire']):
                nb_wires = max(nb_wires, int(np.nanmax(dips['wire'])) + 1)
        self.nb_cpus, self.cache_images = nb_cpus, int(cache_images)
        self.data, self.mean_profiles, self._cache = None, None, {}
        if read_all:
            self._read_all()
        self.w_order = widgets.Dropdown(options=self.ORDERS, value='intensity', description='order')
        self.w_wire = widgets.BoundedIntText(value=int(np.clip(wire, -1, nb_wires - 1)), min=-1, max=nb_wires - 1,
                                             description='wire (-1: all)',
                                             style={'description_width': 'initial'}, layout=widgets.Layout(width='150px'))
        self.w_overlay = widgets.Checkbox(value=True, description='overlay the ROIs of the wire (normalised)',
                                          indent=False)
        self.w_roi = widgets.Dropdown(options=self._options(), description='ROI', layout=widgets.Layout(width='520px'))
        if roi is not None:
            self.w_roi.value = int(roi)
        self.w_prev = widgets.Button(description='◀', layout=widgets.Layout(width='40px'))
        self.w_next = widgets.Button(description='▶', layout=widgets.Layout(width='40px'))
        nb_images = len(self.positions)
        self.w_read = widgets.Button(description='read all images', tooltip='the ROIs in all the images: profile of '
                                     'the raw pixels, contrast over the scan (parallel reading)')
        self.w_read.on_click(lambda *_: (self._read_all(), self._redraw()))
        self.w_image = widgets.IntSlider(value=0, min=0, max=nb_images - 1, description='image',
                                         continuous_update=False, layout=widgets.Layout(width='520px'))
        self.w_zf = widgets.HTML()
        ybeam = np.asarray(rec['ybeam'], float)
        self.w_depth = widgets.SelectionSlider(options=[(f'{y:g}', i) for i, y in enumerate(ybeam)],
                                               value=int(np.argmax(self.profiles.sum(axis=0))), description='ybeam (µm)',
                                               continuous_update=False, layout=widgets.Layout(width='420px'))
        self.w_contrast = widgets.FloatRangeSlider(value=(1., 4.), min=0., max=7., step=0.05, description='log10 I',
                                                   continuous_update=False, readout_format='.2f')
        self.w_auto = widgets.Checkbox(value=True, description='auto contrast per ROI', indent=False)
        self.out = widgets.Output()
        self.fig = None
        from LaueTools.Daxm.pillarbrowsers import can_be_live
        live_ok = can_be_live()
        self.w_live = widgets.Checkbox(value=bool(live) and live_ok, description='LIVE (zoom, hovering)',
                                       indent=False, disabled=not live_ok, layout=widgets.Layout(width='190px'))
        self.w_live.observe(self._redraw, names='value')
        for w in (self.w_roi, self.w_image, self.w_depth, self.w_contrast, self.w_auto):
            w.observe(self._redraw, names='value')
        self.w_order.observe(self._reorder, names='value')
        self.w_wire.observe(self._reorder, names='value')
        self.w_overlay.observe(self._redraw, names='value')
        self.w_prev.on_click(lambda *_: self._step(-1))
        self.w_next.on_click(lambda *_: self._step(1))
        display(widgets.VBox([widgets.HBox([self.w_order, self.w_roi, self.w_prev, self.w_next]),
                              widgets.HBox([self.w_wire, self.w_overlay, self.w_live]),
                              widgets.HBox([self.w_image, self.w_zf, self.w_read]),
                              widgets.HBox([self.w_depth, self.w_contrast, self.w_auto]), self.out]))
        self._redraw()

    # ---- data
    def _read_all(self):
        """the views of all the ROIs in all the images (parallel), profiles of the raw pixels"""
        if self.data is None:
            self.data, _ = collect_boxes(self.rec['scan'], self.indices, self.nb_cpus)
            self.data[self.data >= GLITCH_COUNTS] = np.nan
            self.mean_profiles = np.array([self._mean_profile(k) for k in range(len(self.view_boxes))])

    def _image_views(self, i: int) -> np.ndarray:
        """pixels of the views of all the ROIs in image i (one image read, cached)"""
        if self.data is not None:
            return self.data[i]
        if i not in self._cache:
            try:
                image = QD.read_image(self.rec['scan'], i)
                values = image[self.indices['iy'], self.indices['ix']].astype(np.float32)
                values[values >= GLITCH_COUNTS] = np.nan
            except Exception:   # missing image
                values = np.full(len(self.indices['iy']), np.nan, dtype=np.float32)
            if len(self._cache) >= self.cache_images:
                self._cache.pop(next(iter(self._cache)))
            self._cache[i] = values
        return self._cache[i]

    def _view_image(self, k: int, i: int) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """raw pixels of the view of ROI k in image i (rows, columns incl. the side columns), and its frame"""
        o0, o1 = self.indices['offsets'][k], self.indices['offsets'][k + 1]
        x0, x1, y0, y1 = self.view_boxes[k]
        return self._image_views(i)[o0:o1].reshape(y1 - y0 + 1, x1 - x0 + 3), (x0 - 1, x1 + 1, y0, y1)

    def _view(self, k: int) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """raw pixels of the view of ROI k in all the images (read_all): (nb images, rows, columns), and its frame"""
        o0, o1 = self.indices['offsets'][k], self.indices['offsets'][k + 1]
        x0, x1, y0, y1 = self.view_boxes[k]
        return self.data[:, o0:o1].reshape(len(self.data), y1 - y0 + 1, x1 - x0 + 3), (x0 - 1, x1 + 1, y0, y1)

    def _mean_profile(self, k: int) -> np.ndarray:
        stack, (vx0, _, vy0, _) = self._view(k)
        x0, x1, y0, y1 = (int(v) for v in self.rec['boxes'][k])
        gy, gx = np.mgrid[0:stack.shape[1], 0:stack.shape[2]]
        gx, gy = gx + vx0, gy + vy0
        inside = (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1)
        side = ((gx < x0) | (gx > x1)) & (gy >= y0) & (gy <= y1)   # same rows, left and right of the ROI
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            rows = np.nanmedian(np.where(side[None], stack, np.nan), axis=2)   # (nb images, rows): Y constant
            ok = np.isfinite(rows).any(axis=0)
            if ok.any() and not ok.all():   # rows without side pixels: nearest row with some
                good = np.flatnonzero(ok)
                rows = rows[:, good[np.abs(np.arange(len(ok))[:, None] - good[None, :]).argmin(axis=1)]]
            above = np.where(inside[None], stack - rows[:, :, None], np.nan)
            return np.nanmean(above.reshape(len(stack), -1), axis=1)

    def _options(self):
        n = len(self.rec['boxes'])
        qd = np.asarray(self.rec['qd_ybeam'], float)
        frac = self.unresolved / np.maximum(self.total, 1e-12)
        order = getattr(self, 'w_order', None)
        key = order.value if order is not None else 'intensity'
        if key == 'unresolved fraction':
            idx = np.argsort(-frac)
        elif key == 'residual':
            idx = np.argsort(-np.nan_to_num(np.asarray(self.rec['residual'], float)))
        elif key == 'without dips first':
            idx = np.lexsort((-self.total, np.isfinite(qd)))
        else:
            idx = np.argsort(-self.total)
        wire = getattr(self, 'w_wire', None)
        wire = -1 if wire is None else int(wire.value)
        if wire >= 0:
            idx = [k for k in idx if wire in self.dip_wires[k]]
        out = []
        for k in idx:
            x0, x1, y0, y1 = self.rec['boxes'][k]
            dips = f"ybeam {qd[k]:.1f} µm" if np.isfinite(qd[k]) else 'no dip'
            used = (f", wire {self.used_wire[k]}" if self.used_wire[k] >= 0 else '') + \
                (f" (dips: {','.join(map(str, sorted(self.dip_wires[k])))})" if len(self.dip_wires[k]) > 1 else '')
            out.append((f"{k}: X {self.rec['xy'][k][0]:.0f} Y {self.rec['xy'][k][1]:.0f}, {x1 - x0 + 1}x{y1 - y0 + 1} px, "
                        f"{dips}{used}, unresolved {100 * frac[k]:.0f} %", int(k)))
        if not out:
            out = [(f'no ROI with a dip of wire {wire}', -1)]
        return out

    def _reorder(self, *_):
        current = self.w_roi.value
        options = self._options()
        values = [v for _, v in options]
        self.w_roi.unobserve(self._redraw, names='value')
        self.w_roi.options = options
        self.w_roi.value = current if current in values else values[0]
        self.w_roi.observe(self._redraw, names='value')
        self._redraw()

    def wire_rois(self, wire: int):
        """ROIs with a dip of the wire (indices in rec)"""
        return [k for k in range(len(self.dip_wires)) if wire in self.dip_wires[k]]

    def _step(self, direction: int):
        values = [v for _, v in self.w_roi.options]
        i = values.index(self.w_roi.value)
        self.w_roi.value = values[(i + direction) % len(values)]

    # ---- figure
    def _redraw(self, *_):
        import io
        from IPython.display import Image, display
        import matplotlib.pyplot as plt
        with self.out:
            self.out.clear_output(wait=True)
            if self.fig is not None:
                plt.close(self.fig)
            self.fig = self._draw()
            if self.w_live.value:   # interactive figure (zoom, hovering): own ipympl canvas, whatever %matplotlib
                from LaueTools.Daxm.pillarbrowsers import live_canvas
                display(live_canvas(self.fig))
                self.fig.canvas.draw_idle()
            else:   # static image: always displayed by the frontend
                buffer = io.BytesIO()
                self.fig.savefig(buffer, format='png', dpi=90)
                display(Image(data=buffer.getvalue()))
                plt.close(self.fig)

    def _draw(self):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        rec, k, i = self.rec, int(self.w_roi.value), int(self.w_image.value)
        ybeam = np.asarray(rec['ybeam'], float)
        if k < 0:   # no ROI for this wire
            fig = plt.figure(figsize=(6, 1))
            fig.text(0.5, 0.5, f'no ROI with a dip of wire {self.w_wire.value}', ha='center')
            return fig
        self.w_zf.value = f'&nbsp; wire position {self.positions[i]:.4f} mm'
        fig, axes = plt.subplots(2, 2, figsize=self.figsize)
        # intensity profile of the ROI and the dips
        ax = axes[0, 0]
        spot = int(rec['spot'][k])
        has_results = self.results is not None and spot < len(self.results['signal'])
        profile = None
        if self.mean_profiles is not None:
            profile = self.mean_profiles[k]
            ax.plot(profile, 'k-', lw=1, label='ROI mean - background of each row (raw images, all read)')
        if has_results:
            qd = np.asarray(self.results['signal'][spot], float)
            same_rois = self.results.get('rois') is not None
            if profile is None:   # profile of the quick daxm results (with the ROIs of the map: from the raw ROI pixels)
                profile = qd
                ax.plot(qd, 'k-', lw=1, label=('ROI ' + str(rec['params'].get('roi_signal', 'sum'))
                                               if same_rois else 'probe box') + ' - background (quickdaxm.h5)')
            else:
                scale = np.nanmax(np.abs(profile)) / max(np.nanmax(np.abs(qd)), 1e-12)
                ax.plot(qd * scale, '-', color='0.6', lw=1, label='quickdaxm.h5 profile (scaled)')
            dips = self.results['dips']
            for d in np.flatnonzero(dips['spot'] == spot):
                ax.axvspan(dips['entry'][d], dips['exit'][d], color='0.88', zorder=0)
                ax.axvline(dips['entry'][d], color='r', lw=0.8)
                ax.axvline(dips['exit'][d], color='g', lw=0.8)
                if dips['wire'][d] >= 0:
                    ax.text(0.5 * (dips['entry'][d] + dips['exit'][d]), 0.97, f"w{int(dips['wire'][d])}",
                            transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=9,
                            color='k' if dips['wire'][d] == self.used_wire[k] else '0.5',
                            fontweight='bold' if dips['wire'][d] == self.used_wire[k] else 'normal')
        if profile is None:
            ax.text(0.5, 0.5, "no profile: give the quick daxm results, or press 'read all images'",
                    transform=ax.transAxes, ha='center')
        ax.axvline(i, color='m', lw=1.5, ls=':', label='current image')
        ax.set_xlabel('image index'); ax.set_ylabel('intensity (counts)')
        ax.set_xlim(0, len(self.positions) - 1)
        top = ax.secondary_xaxis('top', functions=(lambda x: np.interp(x, np.arange(len(self.positions)), self.positions),
                                                   lambda z: np.interp(z, self.positions, np.arange(len(self.positions)))))
        top.set_xlabel('wire position (mm)', fontsize=8)
        ax.legend(fontsize=7, loc='lower left')
        wires_text = (f", ybeam from wire {self.used_wire[k]}" if self.used_wire[k] >= 0 else ', no dip') + \
            (f" (dips of wires {', '.join(map(str, sorted(self.dip_wires[k])))})" if self.dip_wires[k] else '')
        ax.set_title(f'ROI {k}: intensity profile along the wire scan{wires_text}', fontsize=9)
        # depth profile
        ax = axes[0, 1]
        wire = int(self.w_wire.value)
        overlay = self.w_overlay.value and wire >= 0
        if overlay:   # all the ROIs masked by the wire, normalised: the same grain gives the same depth profile
            others = [j for j in self.wire_rois(wire) if j != k]
            for j in others:
                p = self.profiles[j]
                ax.plot(ybeam, p / max(p.max(), 1e-12), '-', color='0.6', lw=0.6, alpha=0.6)
            ax.plot([], [], '-', color='0.6', lw=0.8, label=f'{len(others)} other ROIs of wire {wire}')
            ax.plot(ybeam, self.profiles[k] / max(self.profiles[k].max(), 1e-12), '.-', color='tab:blue', lw=1.6,
                    label=f'ROI {k}')
        else:
            ax.plot(ybeam, self.profiles[k], '.-', color='tab:blue')
        ax.axvline(ybeam[self.w_depth.value], color='m', lw=1.2, ls=':', label='depth of the slider')
        if np.isfinite(rec['qd_ybeam'][k]):
            ax.axvline(rec['qd_ybeam'][k], color='0.4', ls='--', lw=1, label='ybeam of the dips (quickdaxm.h5)')
        ax.legend(fontsize=7, loc='upper right')
        frac = self.unresolved[k] / max(self.total[k], 1e-12)
        ax.text(0.02, 0.95, f"not localised by the wires: {100 * frac:.0f} %\nresidual {rec['residual'][k]:.2f}",
                transform=ax.transAxes, va='top', fontsize=8)
        ax.invert_xaxis()
        ax.set_xlabel('ybeam (µm, beam from right to left)')
        ax.set_ylabel('reconstructed intensity' + (' / max' if overlay else ''))
        ax.set_title('reconstructed scattering intensity vs depth' +
                     (f' (normalised, ROIs masked by wire {wire})' if overlay else ''), fontsize=9)
        # raw image of the ROI
        current, (vx0, vx1, vy0, vy1) = self._view_image(k, i)
        image = np.log10(np.clip(current, 1, None))
        if self.w_auto.value:   # over the whole scan if read, else over this image
            values = self._view(k)[0] if self.data is not None else current
            finite = np.log10(np.clip(values[np.isfinite(values)], 1, None))
            lo, hi = (np.percentile(finite, (5, 99.9)) if finite.size else (0., 1.))
            self.w_auto.unobserve(self._redraw, names='value')
            self.w_contrast.unobserve(self._redraw, names='value')
            self.w_contrast.value = (round(float(lo), 2), round(float(max(hi, lo + 0.5)), 2))
            self.w_contrast.observe(self._redraw, names='value')
            self.w_auto.observe(self._redraw, names='value')
        vmin, vmax = self.w_contrast.value
        ax = axes[1, 0]
        im = ax.imshow(image, cmap='viridis', vmin=vmin, vmax=vmax, origin='upper',
                       extent=(vx0 - 0.5, vx1 + 0.5, vy1 + 0.5, vy0 - 0.5), interpolation='nearest')
        x0, x1, y0, y1 = (int(v) for v in rec['boxes'][k])
        ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1, fill=False, ec='r', lw=1.2))
        pix = rec['pixels'][rec['offsets'][k]:rec['offsets'][k + 1]]
        ax.plot(pix[:, 0], pix[:, 1], 'w.', ms=1.5, alpha=0.5)
        plt.colorbar(im, ax=ax, fraction=0.046, label='log10 counts')
        bad = int(np.isnan(current).sum())
        ax.set_title(f'raw image {i} (wire {self.positions[i]:.4f} mm)' + (f', {bad} glitch / missing pixels' if bad else ''),
                     fontsize=9)
        ax.set_xlabel('X (pixel)'); ax.set_ylabel('Y (pixel)')
        # reconstructed ROI at the depth
        ax = axes[1, 1]
        box, (bx0, bx1, by0, by1) = box_stack(rec, k)
        j = int(self.w_depth.value)
        im = ax.imshow(box[:, :, j], cmap='magma', origin='upper', extent=(bx0 - 0.5, bx1 + 0.5, by1 + 0.5, by0 - 0.5),
                       interpolation='nearest', vmin=0, vmax=max(float(box.max()), 1e-12))
        ax.set_xlim(vx0 - 0.5, vx1 + 0.5); ax.set_ylim(vy1 + 0.5, vy0 - 0.5)
        ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1, fill=False, ec='c', lw=1))
        plt.colorbar(im, ax=ax, fraction=0.046, label='reconstructed intensity')
        ax.set_title(f'reconstructed ROI at ybeam {ybeam[j]:g} µm (colour scale: max over the depths)', fontsize=9)
        ax.set_xlabel('X (pixel)'); ax.set_ylabel('Y (pixel)')
        fig.tight_layout()
        return fig
