# -*- coding: utf-8 -*-
r"""
List of functions for Laue data (ASCII file and laue pattern image)  data visualization from laue analysis of large number of images during map
- PlotImage                : plot Laue pattern recorded in .tif file
- PlotPeakPos              : scatter plot of data in .dat or .cor file 
- PlotIndexedPeakPos       : scatter data in .fit file (indexed peaks position)
- PlotIndexedPeakPosWlabels: scatter data in .fit file (indexed peaks position) with hkl
- PeakShiftMap             : 2D plot of X and Y position of a reflection with given 'h k l'
- PeakIntensityMap
- EulerAngles              : 
- EulerAngles2D            : 
- StrainMap            : plot the 6 strain components for a scan
- StrainMapHistogram  : histograms of the 6 strain components (masked points excluded)
- LatticeParamsMap
- LatticeParamsHistogram : histograms of the 6 lattice parameters (masked points excluded)

this module has been originally written by S. Bongiornio, S. Tardif, and B. De Goes Foschiani
in 2024-2025

Revised by J.S. Micha March 2025
"""
import os, sys
import fabio
#import h5py
from scipy.optimize import curve_fit
from pathlib import Path

from typing import List, Tuple, Union
class HidePrint:
    """context manager silencing the prints (stdout sent to os.devnull)"""
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout

import matplotlib.pyplot as plt
import numpy as np
import numpy.ma as ma
import LaueTools.IOLaueTools as IOLT
import LaueTools.generaltools as GT
from LaueTools.fitfilereader import parsed_fitfile, parsed_fitfileseries

def __gaussian__(x, A, mu, sigma):
    return A*np.exp(-(x-mu)**2/(2*sigma**2))


def __valid_values__(data, maskingcondition=None) -> np.ndarray:
    """return 1D array of finite values of data where maskingcondition is False

    NB: matplotlib hist() ignores the mask of masked arrays (and counts NaN), so data must be filtered
    maskingcondition: bool array with the same number of elements as data (1D or 2D), True = rejected
    """
    data = np.ravel(np.asarray(ma.getdata(data), dtype=float))
    keep = np.isfinite(data)
    if maskingcondition is not None:
        mask = np.ravel(np.asarray(maskingcondition, dtype=bool))
        if mask.size != data.size:
            raise ValueError(f'maskingcondition has {mask.size} elements, expected {data.size}')
        keep &= np.logical_not(mask)
    return data[keep]


def __fit_gaussian__(counts: np.ndarray, bins: np.ndarray, values: np.ndarray) -> np.ndarray:
    """fit histogram (counts, bins edges) by a gaussian. Initial guess from data.
    return [A, mu, sigma] or [nan, nan, nan] if the fit fails"""
    bin_centers = bins[:-1] + np.diff(bins)/2
    sigma0 = np.std(values) if np.std(values) > 0 else np.diff(bins).mean()
    try:
        fit_params, _ = curve_fit(__gaussian__, bin_centers, counts, p0=(counts.max(), np.mean(values), sigma0))
        fit_params[2] = np.fabs(fit_params[2])
        return fit_params
    except (RuntimeError, ValueError, TypeError):
        return np.full(3, np.nan)


def __histograms_panel__(datasets, xlabels, maskingcondition, size, fit, suptitle,
                         percentile_range=None, fmt='.3f', **kwargs):
    """2x3 histograms of 6 datasets (only finite and unmasked values), optional gaussian fit

    kwargs['bins'] may be a list of 6 bins specifications (one per dataset)
    percentile_range: (low, high) histogram range from percentiles of each dataset when bins is an int
    """
    fig, ax = plt.subplots(2, 3)
    fig.subplots_adjust(hspace = 0.35, wspace = 0.25)
    if size is not None:
        fig.set_size_inches(size[0], size[1])

    bins_list = kwargs.pop('bins', 50)
    if not (isinstance(bins_list, (list, tuple)) and len(bins_list) == 6):
        bins_list = [bins_list] * 6

    fitgaussianresults = []
    for axidx, data, xlabel, bins in zip(np.ndindex(ax.shape), datasets, xlabels, bins_list):
        values = __valid_values__(data, maskingcondition)
        titleplot = xlabel + f'  (N = {len(values)})'
        if len(values) == 0:
            fitgaussianresults.append(np.full(3, np.nan))
            ax[axidx].set_title(titleplot + '\nno data')
            continue
        histkwargs = dict(kwargs)
        if np.ndim(bins) == 0 and 'range' not in histkwargs:
            if np.ptp(values) == 0:  # constant value: narrow range around it
                halfwidth = max(1e-4 * np.fabs(values[0]), 1e-6)
                histkwargs['range'] = (values[0] - halfwidth, values[0] + halfwidth)
            elif percentile_range is not None:
                low, high = np.percentile(values, percentile_range)
                if high > low:
                    histkwargs['range'] = (low, high)
        counts, edges, _ = ax[axidx].hist(values, bins=bins, **histkwargs)
        nb_out = len(values) - int(counts.sum())
        if nb_out:
            titleplot += f', {nb_out} out of range'

        if fit:
            if np.ptp(values) > 0:
                fit_params = __fit_gaussian__(counts, edges, values)
            else:  # constant value: nothing to fit
                fit_params = np.array([len(values), values[0], 0.])
            fitgaussianresults.append(fit_params)
            if np.all(np.isfinite(fit_params)) and fit_params[2] > 0:
                xvals = np.linspace(edges[0], edges[-1], 200)
                ax[axidx].plot(xvals, __gaussian__(xvals, *fit_params), color = 'red', linewidth = 2)
            titleplot += f'\nμ = {fit_params[1]:{fmt}}, σ = {fit_params[2]:{fmt}}'
        else:
            titleplot += f'\nmean = {np.mean(values):{fmt}}, std = {np.std(values):{fmt}}'

        ax[axidx].set_xlabel(xlabel)
        ax[axidx].set_ylabel('Counts')
        ax[axidx].set_title(titleplot)
        ax[axidx].title.set_size(10)

    fig.suptitle(suptitle)
    return fig, ax, fitgaussianresults



#with h5py.File('path/to/h5', 'r', locking=False) as f:
#    xech = f['scan_nb/measurement/xech'][:]
#    yech = f['scan_nb/measurement/yech'][:]
#    
#    xech = ((xech - xech[0]) * 1e3).reshape(nb_rows,nb_cols)
#    yech = ((yech - yech[0]) * 1e3).reshape(nb_rows,nb_cols)


def PlotImage(imagepath: str, ROI: tuple = None, **kwargs) -> None:
    # "ROI = (Xcen, Ycen, boxsizex, boxsizey)"
    """show a detector image, or its region ROI = (Xcen, Ycen, boxsizex, boxsizey)"""
    imdata = fabio.open(imagepath).data
    
    if ROI is not None:
        xindex1 = ROI[0] - (ROI[2] // 2)
        xindex2 = ROI[0] + (ROI[2] // 2)
        yindex1 = ROI[1] - (ROI[3] // 2)
        yindex2 = ROI[1] + (ROI[3] // 2)
                
        imdata = imdata[xindex1:xindex2, yindex1:yindex2]
    
    fig, ax = plt.subplots()
        
    im = ax.imshow(imdata, **kwargs)
    
    ax.set_xlabel('Pixel x')
    ax.set_ylabel('Pixel y')
    ax.set_title(imagepath.split('/')[-1])
    plt.colorbar(im)


def PlotPeakPos(filepath: str, size: tuple = None, frame:str='pixel', label='', showindex:bool=False, figax=None,  **kwargs) -> tuple:
    """plot the peak positions of a .dat, .cor or .fit file (frame 'pixel' or angles), with their indices if
    showindex"""
    DATFILE = False
    if Path(filepath).suffix == '.dat':
        with HidePrint():
            peaklist = IOLT.readfile_dat(filepath)
            DATFILE = True

    elif Path(filepath).suffix == '.cor':
        res = IOLT.readfile_cor(filepath, output_CCDparamsdict=False)
        if res is None:
            GT.printred(f'!! Empty file !!:\n')
            print(f'==> {filepath}')
            return None, None
        
        peaklist = res[0]

        
    if figax is None:
        fig, ax = plt.subplots()
    else:
        fig, ax = figax
        ax.invert_yaxis()
    if size is not None:
        fig.set_size_inches(size[0], size[1])

    if frame=='pixel':
        if DATFILE:
            x,y = peaklist[:,:2].T
        else:
            x,y = peaklist[:,2:4].T
        xlabel, ylabel = 'pixel X','pixel Y'
        ax.set_ylim(2050,-50)
    elif frame == 'angles' and not DATFILE:
        x,y = peaklist[:,:2].T
        xlabel, ylabel = r'2$\theta$ (deg)',r'$\chi$ (deg)'
    else:
        raise NameError("Invalid plot type. Accepted type arguments for 'frame' are either 'pixel' or 'angles'")
        
    ax.scatter(x,y, label=label, c=np.arange(len(x), 0,-1), **kwargs)
    if showindex:
        for _i, (_x, _y) in enumerate(zip(x,y)):
            #ax.annote(x + 1, y + 1, "%d" % _i)
            ax.annotate("%d" % _i, xy=(_x, _y), xycoords='data')
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    
    ax.set_aspect('equal')
    if label != '':
        ax.legend(loc = 'upper right')
    
    return fig, ax
    
def PlotIndexedPeakPos(filepathfit: str, ax = None, size: tuple = None, **kwargs) -> object:
    
    """plot the pixel positions of the indexed spots of a .fit file"""
    peak_dict =  parsed_fitfile(filepathfit).peak
    peak_pos  = np.array([[peak_dict[key][7], peak_dict[key][8]] for key in peak_dict.keys()], dtype = float)
    
    if ax is None:
        fig, ax = plt.subplots()
        if size is not None:
            fig.set_size_inches(size[0], size[1])
        # axis is to be inverted only when a new one is created
        # otherwise I expect the passed axis to be already inverted from PlotPeakPos function
        ax.invert_yaxis()
    
    ax.scatter(peak_pos[:,0], peak_pos[:,1], label = 'Indexed peak position', **kwargs)
    
    ax.set_xlabel('Pixel X')
    ax.set_ylabel('Pixel Y')
    ax.set_aspect('equal')
    ax.legend(loc = 'upper right')
    
    return ax

def PlotIndexedPeakPosWlabels(peaks: dict, fontsize: int = 6, size: tuple = (8, 8), **kwargs):
    """plot the pixel positions of the indexed spots of a .fit file (peak dict), labelled by their hkl"""
    fig, ax = plt.subplots()
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    
    for key in peaks.keys():
        idx_posx = float(peaks[key][7])
        idx_posy = float(peaks[key][8])
        
        ax.scatter(idx_posx, idx_posy, **kwargs)
        
        #TO DO: IMPROVE THE DECISION BASED ON THE FRAMESIZE FROM CCDlabel IN DICTLAUETOOLS
        bottom_left_quadrant  = idx_posx <  1024 and idx_posy >= 1024
        bottom_right_quadrant = idx_posx >= 1024 and idx_posy >= 1024
        top_left_quadrant     = idx_posx <  1024 and idx_posy <  1024
        top_right_quadrant    = idx_posx >= 1024 and idx_posy <  1024
        
        xshift, yshift = 0, 0
        
        if bottom_left_quadrant:
            ha, va = 'right', 'bottom'
            xshift = -5
            yshift = -5
        elif bottom_right_quadrant:
            ha, va = 'left', 'bottom'
            xshift =  5
            yshift = -5
        elif top_left_quadrant:
            ha, va = 'right', 'top'
            xshift = -5
            yshift = +5
        elif top_right_quadrant:
            ha, va = 'left', 'top'
            xshift =  5
            yshift = +5
        
        ax.text(idx_posx + xshift, idx_posy + yshift, f'[{key}]', ha = ha, va = va, fontsize = fontsize)
        #t.set_bbox(dict(facecolor='white', alpha=0, linewidth=0, boxstyle='square,pad=1'))
    ax.invert_yaxis()
    ax.set_aspect('equal')
    

def PeakShiftMap(xech: np.ndarray, yech: np.ndarray, 
                 indexed_fileseries: parsed_fitfileseries, 
                 miller_index: str, 
                 space: str = 'pixel',
                 rel_pos: bool = False,
                 size: tuple = (13, 5), **kwargs) -> tuple:

    """maps of the position (pixel or angles; rel_pos: relative to the mean) of reflection miller_index over a map
    of .fit files"""
    fig, ax = plt.subplots(1,2)
    
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    
    if space == 'pixel':
        data0 = indexed_fileseries.Xpos(miller_index).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
        data1 = indexed_fileseries.Ypos(miller_index).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
        
        title0, title1 = 'X pixel', 'Y pixel'
        
    elif space == 'twothetachi':
        data0 = indexed_fileseries.chi(miller_index).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
        data1 = indexed_fileseries.twotheta(miller_index).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
        
        title0, title1 = 'chi', '2theta'
    else:
        raise NameError("Invalid plot type. Accepted type arguments for 'space' are either 'pixel' or 'twothetachi'")
        
    if rel_pos:
        data0 -= np.nanmean(data0)
        data1 -= np.nanmean(data1)
        
    for axis, data, title in zip(ax, [data0, data1], [title0, title1]):
        im = axis.pcolormesh(xech, yech, data, **kwargs)
        axis.set_xlabel('Position [µm]')
        axis.set_ylabel('Position [µm]')
        axis.set_aspect('equal')
        axis.set_title(title)
        
        # create axis just for colorbar to give it the same height of the plot 
        cbarax = fig.add_axes([axis.get_position().x1 + 0.01, axis.get_position().y0, 0.025, axis.get_position().height])
        fig.colorbar(im, cax=cbarax)

    fig.suptitle(f'Peak shift map of the [{miller_index}] spot')
    
    return fig, ax

def PeakIntensityMap(xech: np.ndarray, yech: np.ndarray, 
                 indexed_fileseries: parsed_fitfileseries, 
                 miller_index: str, 
                 size: tuple = None, **kwargs) -> tuple:
    
    """map of the intensity of reflection miller_index over a map of .fit files"""
    fig, ax = plt.subplots()
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    
    data = indexed_fileseries.intensity(miller_index).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    
    im = ax.pcolormesh(xech, yech, data, **kwargs)
    ax.set_xlabel('Position [µm]')
    ax.set_ylabel('Position [µm]')
    ax.set_aspect('equal')
    ax.set_title(f'Intensity map of the [{miller_index}] peak')
    
    # create axis just for colorbar to give it the same height of the plot 
    cbarax = fig.add_axes([ax.get_position().x1 + 0.015, ax.get_position().y0, 0.025, ax.get_position().height])
    fig.colorbar(im, cax=cbarax)
    
    
def EulerAngles(indexed_fileseries: parsed_fitfileseries, size: tuple = (21,6), **kwargs) -> tuple:
    """histograms of the three Euler angles of the grains of a map of .fit files"""
    fig, ax = plt.subplots(1,3)
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    
    phi   = indexed_fileseries.EulerAngles[:,0]
    theta = indexed_fileseries.EulerAngles[:,1]
    psi   = indexed_fileseries.EulerAngles[:,2]
    
    titles = ['Phi', 'Theta', 'Psi']
    
    for axis, data, title in zip(ax, [phi, theta, psi], titles):
        axis.scatter(np.arange(0, indexed_fileseries.nb_files), data, **kwargs)
        axis.set_xlabel('Image index')
        axis.set_ylabel(title)
    
    fig.suptitle('Euler Angles')
    
    return fig, ax

def _tight_layout(fig):
    """fig.tight_layout(), skipped (figure kept as it is) if the layout cannot be computed"""
    try:
        fig.tight_layout()
    except Exception as error:   # e.g. text metrics errors: the figure is still drawn
        print("tight layout not applied:", str(error).strip().splitlines()[-1][:120])


def draw_map(ax, data, xech=None, yech=None, transposed=False, motors=None, fill_figure=False, **kwargs):
    """draw a 2D map data (shape (slow, fast): lines along the slow motor) on ax: pcolormesh with positions
    xech (fast motor), yech (slow motor) in microns, or imshow (map points) if xech is None.
    transposed: fast motor along the vertical axis (e.g. the y motor yech, yps, sy is the fast one, see
    generaltools.map_transposed()). motors: (fast motor, slow motor) names for the axes labels.
    fill_figure: False: real proportions of the map (equal aspect); True: the map fills the axes (e.g. long and
    narrow maps), the proportions are then lost. Also accepted by the map functions of this module (kwargs).
    Sets labels, aspect and hover text (image index, value). Returns the image"""
    nslow, nfast = np.shape(data)[:2]
    shown = data.T if transposed else data
    if xech is None:
        im = ax.imshow(shown, **kwargs)
        steps, unit = (1., 1.), 'map points'
    else:
        xstep = np.fabs(xech[1] - xech[0]) if len(xech) > 1 else 1.
        ystep = np.fabs(yech[1] - yech[0]) if len(yech) > 1 else 1.
        im = (ax.pcolormesh(yech, xech, shown, **kwargs) if transposed
              else ax.pcolormesh(xech, yech, shown, **kwargs))
        steps, unit = (xstep, ystep), 'µm'
    if motors is not None:
        xlabel, ylabel = GT.map_axes_labels(motors[0], motors[1], transposed)
        ax.set_xlabel(f'{xlabel} [{unit}]')
        ax.set_ylabel(f'{ylabel} [{unit}]')
    else:
        ax.set_xlabel(f'Position [{unit}]')
        ax.set_ylabel(f'Position [{unit}]')
    ax.set_aspect('auto' if fill_figure else 'equal')
    names = motors if motors is not None else ('fast', 'slow')
    ax.format_coord = GT.map_format_coord(names[0], names[1], (nfast, nslow), transposed, data2D=data, steps=steps)
    return im


def EulerAngles2D(xech: np.ndarray, yech: np.ndarray, 
                  indexed_fileseries: parsed_fitfileseries, 
                  size: tuple = (10,6), maskingcondition:bool=None,
                  vlimits=((None,None),(None,None),(None,None)), figuretitle=None, transposed=False,
                  motors=None, **kwargs) -> None:
    
    """maps of the three Euler angles of the grain over a map of .fit files"""
    txttitle = ''
    if figuretitle is None:
        if hasattr(indexed_fileseries, 'fitfilefolder'):
            txttitle = indexed_fileseries.fitfilefolder
    else:
        txttitle = figuretitle
    
    fig, ax = plt.subplots(1,3)
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    
    phi   = indexed_fileseries.EulerAngles[:,0].reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    theta = indexed_fileseries.EulerAngles[:,1].reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    psi   = indexed_fileseries.EulerAngles[:,2].reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    
    xechstep = np.fabs(xech[1]-xech[0])
    yechstep = np.fabs(yech[1]-yech[0])

    print('xechstep',xechstep)
    print('yechstep',yechstep)

    if maskingcondition is not None:
        phi = ma.masked_where(maskingcondition, phi)
        theta = ma.masked_where(maskingcondition, theta)
        psi = ma.masked_where(maskingcondition, psi)
    fmtcoordfuncs = []

    for kk, _data in enumerate([phi, theta, psi]):
        def make_fmtcoordfunc(data2D):  # function factory to ensure "early binding"
            def fmtcoord(x,y):
                return GT.format_getimageindex_pcolormesh(x, y, data2D=data2D, mapdims=data2D.shape,
                                                    xech_stepsize=xechstep,yech_stepsize=yechstep)
            return fmtcoord
        fmtcoordfuncs.append(make_fmtcoordfunc(_data))
    
    titles = ['Phi', 'Theta', 'Psi']
    kk=0
    for axis, data, title, vlimit in zip(ax, [phi, theta, psi], titles, vlimits):
        im = draw_map(axis, data, xech, yech, transposed, motors, vmin=vlimit[0], vmax=vlimit[1], **kwargs)
        axis.set_title(title)
        kk+=1
        
        # create axis just for colorbar to give it the same height of the plot 
        #cbarax = fig.add_axes([axis.get_position().x1 + 0.01, axis.get_position().y0, 0.025, axis.get_position().height])
        fig.colorbar(im)#, cax=cbarax)
    
    fig.suptitle(f'Euler Angles', fontsize=12)

    plt.text(x=0.5, y=0.94, s= txttitle, fontsize=6, ha="center", transform=fig.transFigure)

    return phi, theta, psi

def PlotNumberIndexedSpots(indexed_fileseries: parsed_fitfileseries, 
                  size: tuple = (10,6), maskingcondition=None, transposed=False, motors=None, **kwargs) -> None:
    
    """map of the number of indexed spots over a map of .fit files"""
    fig, ax = plt.subplots()
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    
    data = indexed_fileseries.NumberOfIndexedSpots.reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)

    if maskingcondition is not None:
        if maskingcondition.shape != data.shape:
            print("Be careful! maskingcondition shape does not match with data shape", maskingcondition.shape, data.shape)
            return None, None
        data = ma.masked_where(maskingcondition, data)
    
    im = draw_map(ax, data, None, None, transposed, motors, **kwargs)
    ax.set_title(f'Nb of indexed spots')
    
    # create axis just for colorbar to give it the same height of the plot 
    cbarax = fig.add_axes([ax.get_position().x1 + 0.015, ax.get_position().y0, 0.025, ax.get_position().height])
    fig.colorbar(im, cax=cbarax)
    return fig, ax


def PlotMeanDevPixel(indexed_fileseries: parsed_fitfileseries, 
                  size: tuple = (10,6), maskingcondition=None, transposed=False, motors=None, **kwargs) -> None:
    
    """map of the mean pixel deviation over a map of .fit files"""
    fig, ax = plt.subplots()
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    
    data = indexed_fileseries.MeanDevPixel.reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    
    if maskingcondition is not None:
        if maskingcondition.shape != data.shape:
            print("Be careful! maskingcondition shape does not match with data shape", maskingcondition.shape, data.shape)
            return None, None
        data = ma.masked_where(maskingcondition, data)

    im = draw_map(ax, data, None, None, transposed, motors, **kwargs)
    ax.set_title(f'Mean Deviation (pix)')
    
    # create axis just for colorbar to give it the same height of the plot 
    cbarax = fig.add_axes([ax.get_position().x1 + 0.015, ax.get_position().y0, 0.025, ax.get_position().height])
    fig.colorbar(im, cax=cbarax)

    return fig, ax

def StrainMap(xech: np.ndarray, yech: np.ndarray, indexed_fileseries: parsed_fitfileseries, frame:str='crystal',
              multiplier: float = 1e4, scale: str = 'default', size: tuple = (21,10), maskingcondition=None,
              transposed=False, motors=None, **kwargs) -> tuple:
    
    """maps of the 6 components of the deviatoric strain (crystal or sample frame, x multiplier) over a map of .fit
    files"""
    if frame == 'crystal':
        exx = indexed_fileseries.exx * multiplier
        eyy = indexed_fileseries.eyy * multiplier
        ezz = indexed_fileseries.ezz * multiplier
        exy = indexed_fileseries.exy * multiplier
        exz = indexed_fileseries.exz * multiplier
        eyz = indexed_fileseries.eyz * multiplier
    elif frame == 'sample':
        exx = indexed_fileseries.exx_sample * multiplier
        eyy = indexed_fileseries.eyy_sample * multiplier
        ezz = indexed_fileseries.ezz_sample * multiplier
        exy = indexed_fileseries.exy_sample * multiplier
        exz = indexed_fileseries.exz_sample * multiplier
        eyz = indexed_fileseries.eyz_sample * multiplier

    if maskingcondition is not None:
        if maskingcondition.shape != exx.shape:
            print('Be careful! maskingcondition has not the expected shape :', exx.shape)
            return None, None
        
        exx = ma.masked_where(maskingcondition, exx)
        eyy = ma.masked_where(maskingcondition, eyy)
        ezz = ma.masked_where(maskingcondition, ezz)
        exy = ma.masked_where(maskingcondition, exy)
        exz = ma.masked_where(maskingcondition, exz)
        eyz = ma.masked_where(maskingcondition, eyz)
    
    if scale == 'default':
        plotvmin = np.repeat(None, 6)
        plotvmax = np.repeat(None, 6)
    
    elif scale == 'mean3sigma':
        plotvmin = np.array([np.nanmean(exx) - 3*np.nanstd(exx),
                             np.nanmean(eyy) - 3*np.nanstd(eyy),
                             np.nanmean(ezz) - 3*np.nanstd(ezz),
                             np.nanmean(exy) - 3*np.nanstd(exy),
                             np.nanmean(exz) - 3*np.nanstd(exz),
                             np.nanmean(eyz) - 3*np.nanstd(eyz)])
        
        plotvmax = np.array([np.nanmean(exx) + 3*np.nanstd(exx),
                             np.nanmean(eyy) + 3*np.nanstd(eyy),
                             np.nanmean(ezz) + 3*np.nanstd(ezz),
                             np.nanmean(exy) + 3*np.nanstd(exy),
                             np.nanmean(exz) + 3*np.nanstd(exz),
                             np.nanmean(eyz) + 3*np.nanstd(eyz)])
        
    elif scale == 'uniform':
        plotvmin = np.nanmin([np.nanmin(exx), np.nanmin(eyy), np.nanmin(ezz), np.nanmin(exy), np.nanmin(exz), np.nanmin(eyz)])
        plotvmax = np.nanmax([np.nanmax(exx), np.nanmax(eyy), np.nanmax(ezz), np.nanmax(exy), np.nanmax(exz), np.nanmax(eyz)])
        
        plotvmax = np.max([np.abs(plotvmin), np.abs(plotvmax)])
        plotvmin = - plotvmax
        
        plotvmin = np.repeat(plotvmin, 6)
        plotvmax = np.repeat(plotvmax, 6)
    
    elif scale == 'other':
        try:
            plotvmin = kwargs.pop('vmin')
            plotvmax = kwargs.pop('vmax')
            
            plotvmin = np.repeat(plotvmin, 6)
            plotvmax = np.repeat(plotvmax, 6)
        except KeyError:
            raise KeyError("If you select scale = 'other' you must specify vmin and vmax")
    
    else:
        raise Exception("scale must be in the list ['default', 'mean3sigma', 'uniform', 'other']")
    
    # plain text (no mathtext: its parser may fail in some sessions, e.g. 'exception raised in parse action')
    titles = ['εxx', 'εyy', 'εzz', 'εxy', 'εxz', 'εyz']
    strain = [exx, eyy, ezz, exy, exz, eyz]
    
    fig, ax = plt.subplots(2, 3)
    if size is not None:
        fig.set_size_inches(size[0], size[1])
    if len(xech)>1:
        xechstep = np.fabs(xech[1]-xech[0])
    else:
        xechstep =0
    if len(yech)>1:
        yechstep = np.fabs(yech[1]-yech[0])
    else:
        yechstep =0

    print('xechstep',xechstep)
    print('yechstep',yechstep)
    print('deviatoric strain xx shape', exx.shape)
    fmtcoordfuncs = []
    for kk, _data in enumerate(strain):
        def make_fmtcoordfunc(data2D):  # function factory to ensure "early binding"
            def fmtcoord(x,y):
                return GT.format_getimageindex_pcolormesh(x, y, data2D=data2D, mapdims=data2D.shape,
                                                      xech_stepsize=xechstep,yech_stepsize=yechstep)
            return fmtcoord
        fmtcoordfuncs.append(make_fmtcoordfunc(_data))

    kk = 0
    for axidx, data, title, plotmin, plotmax in zip(np.ndindex(ax.shape), strain, titles, plotvmin, plotvmax):
        im = draw_map(ax[axidx], data, xech, yech, transposed, motors, vmin=plotmin, vmax=plotmax, **kwargs)
        ax[axidx].set_title(title+f' (x{1/multiplier:.0E})')
        ax[axidx].title.set_size(12)
        kk+=1
        plt.colorbar(im, ax=ax[axidx])
    fig.suptitle(f'Deviatoric strain components in {frame} frame')
    _tight_layout(fig)   # (axes labels do not overlap the titles of the next row)

    return fig, ax

def StrainMapHistogram(indexed_fileseries: parsed_fitfileseries, frame:str='crystal',
                       multiplier: float = 1e4, maskingcondition:bool=None, 
                       size: tuple = (18,10),
                       fit: bool = False, **kwargs) -> tuple:
    
    """histograms of the 6 components of the deviatoric strain over a map of .fit files (fit: Gaussian fits)"""
    if frame == 'crystal':
        exx = (indexed_fileseries.exx).reshape(indexed_fileseries.nb_files) * multiplier
        eyy = (indexed_fileseries.eyy).reshape(indexed_fileseries.nb_files) * multiplier
        ezz = (indexed_fileseries.ezz).reshape(indexed_fileseries.nb_files) * multiplier
        exy = (indexed_fileseries.exy).reshape(indexed_fileseries.nb_files) * multiplier
        exz = (indexed_fileseries.exz).reshape(indexed_fileseries.nb_files) * multiplier
        eyz = (indexed_fileseries.eyz).reshape(indexed_fileseries.nb_files) * multiplier
    if frame == 'sample':
        exx = (indexed_fileseries.exx_sample).reshape(indexed_fileseries.nb_files) * multiplier
        eyy = (indexed_fileseries.eyy_sample).reshape(indexed_fileseries.nb_files) * multiplier
        ezz = (indexed_fileseries.ezz_sample).reshape(indexed_fileseries.nb_files) * multiplier
        exy = (indexed_fileseries.exy_sample).reshape(indexed_fileseries.nb_files) * multiplier
        exz = (indexed_fileseries.exz_sample).reshape(indexed_fileseries.nb_files) * multiplier
        eyz = (indexed_fileseries.eyz_sample).reshape(indexed_fileseries.nb_files) * multiplier

    # maskingcondition: True = rejected point, 1D (nb_files) or 2D map with nb_files elements
    if maskingcondition is not None and np.size(maskingcondition) != exx.size:
        print('Be careful! maskingcondition has not the expected number of elements :', exx.size)
        return None, None, None

    strain  = [exx, eyy, ezz, exy, exz, eyz]
    xlabels = [f'ε{comp} (x{1/multiplier:.0E})' for comp in ('xx', 'yy', 'zz', 'xy', 'xz', 'yz')]

    return __histograms_panel__(strain, xlabels, maskingcondition, size, fit,
                                f'Distribution strain components in {frame} frame', **kwargs)


def LatticeParamsHistogram(indexed_fileseries: parsed_fitfileseries, maskingcondition: bool = None,
                           size: tuple = (18,10), fit: bool = False,
                           percentile_range: tuple = (0.5, 99.5), **kwargs) -> tuple:
    """histograms of the 6 lattice parameters a, b, c (Angstrom), alpha, beta, gamma (deg)

    maskingcondition: True = rejected point (1D or 2D with nb_files elements)
    bins: int (default 50) or list of 6 bins specifications
    percentile_range: histogram range from these percentiles of each parameter (when bins is an int)
                      to avoid outliers flattening the distribution. None: full range
    fit: gaussian fit of each histogram
    return fig, ax, list of 6 [A, mu, sigma] (if fit)
    """
    latparams = [indexed_fileseries.a, indexed_fileseries.b, indexed_fileseries.c,
                 indexed_fileseries.alpha, indexed_fileseries.beta, indexed_fileseries.gamma]
    if maskingcondition is not None and np.size(maskingcondition) != np.size(latparams[0]):
        print('Be careful! maskingcondition has not the expected number of elements :', np.size(latparams[0]))
        return None, None, None
    xlabels = ['a (Angst)', 'b (Angst)', 'c (Angst)', 'alpha (deg)', 'beta (deg)', 'gamma (deg)']
    return __histograms_panel__(latparams, xlabels, maskingcondition, size, fit,
                                'Distribution of lattice parameters', percentile_range=percentile_range,
                                fmt='.5f', **kwargs)

LATTICE_PARAMETERS_UNITS = {'a': 'Angst', 'b': 'Angst', 'c': 'Angst', 'alpha': 'deg', 'beta': 'deg', 'gamma': 'deg'}


def _single_map(data, xech, yech, maskingcondition, vmin, vmax, percentiles, size, transposed, motors, ax,
                fill_figure, name, unit, fmt='.5f', symmetric=False, **kwargs):
    """map of a single quantity data (shape (nb rows, nb cols)) with hover, color limits from percentiles of the
    unmasked values (symmetric: [-m, m] around 0), title with mean and std. Returns fig, ax"""
    data = np.asarray(data, dtype=float)
    mask = ~np.isfinite(data)
    if maskingcondition is not None:
        mask |= np.asarray(maskingcondition, dtype=bool)
    data = ma.masked_where(mask, data)
    values = np.ma.compressed(data)
    if len(values) and (vmin is None or vmax is None):
        low, high = np.percentile(values, percentiles)
        if symmetric:
            low, high = -max(abs(low), abs(high)), max(abs(low), abs(high))
        vmin = low if vmin is None else vmin
        vmax = high if vmax is None else vmax
    if ax is None:
        fig, ax = plt.subplots()
        if size is not None:
            fig.set_size_inches(size[0], size[1])
    else:
        fig = ax.figure
    im = draw_map(ax, data, xech, yech, transposed, motors, fill_figure=fill_figure, vmin=vmin, vmax=vmax, **kwargs)
    label = f'{name} ({unit})' if unit else name
    fig.colorbar(im, ax=ax, label=label)
    ax.set_title(f'{label}: mean {np.mean(values):{fmt}}, std {np.std(values):{fmt}} ({len(values)} points)'
                 if len(values) else f'{label}: no value', fontsize=10)
    return fig, ax


def LatticeParamMap(name: str, xech: np.ndarray, yech: np.ndarray, indexed_fileseries: parsed_fitfileseries,
                    maskingcondition=None, vmin=None, vmax=None, percentiles=(1, 99), size=(7, 6),
                    transposed=False, motors=None, ax=None, fill_figure=False, **kwargs) -> tuple:
    """map of a single lattice parameter name ('a', 'b', 'c', 'alpha', 'beta' or 'gamma') of the map, with hover
    (motor indices, image index, value) in interactive figures

    xech, yech: positions (micron) along the fast and slow motors
    maskingcondition: (True = masked) array of shape (nb rows, nb cols), e.g. IB.quality_masks()['combined']
    vmin, vmax: color limits, None: percentiles (%) of the unmasked values
    transposed, motors: see draw_map() (y motor vertical, axes labels)
    fill_figure: False: real proportions of the map; True: the map fills the figure (see draw_map())
    kwargs: of pcolormesh (cmap, norm, ...). Returns fig, ax"""
    if name not in LATTICE_PARAMETERS_UNITS:
        raise ValueError(f"name must be one of {list(LATTICE_PARAMETERS_UNITS)}, not {name}")
    data = np.asarray(getattr(indexed_fileseries, name), dtype=float).reshape(indexed_fileseries.nb_rows,
                                                                            indexed_fileseries.nb_cols)
    return _single_map(data, xech, yech, maskingcondition, vmin, vmax, percentiles, size, transposed, motors, ax,
                       fill_figure, name, LATTICE_PARAMETERS_UNITS[name], fmt='.5f', **kwargs)


STRAIN_COMPONENTS = ('xx', 'yy', 'zz', 'xy', 'xz', 'yz')


def StrainComponentMap(component: str, xech: np.ndarray, yech: np.ndarray, indexed_fileseries: parsed_fitfileseries,
                       frame: str = 'sample', multiplier: float = 1e4, maskingcondition=None, vmin=None, vmax=None,
                       percentiles=(1, 99), size=(7, 6), transposed=False, motors=None, ax=None,
                       fill_figure=False, **kwargs) -> tuple:
    """map of a single deviatoric strain component with hover (motor indices, image index, value), as
    LatticeParamMap()

    component: 'xx', 'yy', 'zz', 'xy', 'xz', 'yz' (in frame 'sample' or 'crystal'), or 'equivalent' (von Mises
        equivalent strain, frame independent)
    multiplier: values shown in 1/multiplier units (1e4: 1e-4 units)
    vmin, vmax: color limits, None: from percentiles (%) of the unmasked values, symmetric around 0 for the
        components (default colormap 'bwr', white = 0), [0, high percentile] for 'equivalent'
    Returns fig, ax"""
    nb = (indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    if component == 'equivalent':
        data = np.asarray(indexed_fileseries.equivalent_strain, dtype=float).reshape(nb)
        name, symmetric = 'equivalent strain', False
        kwargs.setdefault('cmap', 'viridis')
        if vmin is None:
            vmin = 0.
    elif component in STRAIN_COMPONENTS:
        if frame not in ('sample', 'crystal'):
            raise ValueError(f"frame must be 'sample' or 'crystal', not {frame}")
        attribute = 'e' + component + ('_sample' if frame == 'sample' else '')
        data = np.asarray(getattr(indexed_fileseries, attribute), dtype=float).reshape(nb)
        name, symmetric = f'ε{component} {frame} frame', True
        kwargs.setdefault('cmap', 'bwr')
    else:
        raise ValueError(f"component must be one of {list(STRAIN_COMPONENTS) + ['equivalent']}, not {component}")
    return _single_map(data * multiplier, xech, yech, maskingcondition, vmin, vmax, percentiles, size, transposed,
                       motors, ax, fill_figure, name, f'x{1 / multiplier:.0e}', fmt='.3f', symmetric=symmetric,
                       **kwargs)


def LatticeParamsMap(xech: np.ndarray, yech: np.ndarray, indexed_fileseries: parsed_fitfileseries, 
              scale: str = 'default', size = (21,10),
              vlimits=((None,None),(None,None),(None,None),(None,None),(None,None),(None,None)),
                     maskingcondition=None, transposed=False, motors=None,
                     **kwargs) -> tuple:
    
    """maps of the lattice parameters a, b, c, alpha, beta, gamma over a map of .fit files"""
    a = (indexed_fileseries.a).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    b = (indexed_fileseries.b).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    c = (indexed_fileseries.c).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    alpha = (indexed_fileseries.alpha).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    beta  = (indexed_fileseries.beta).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)
    gamma = (indexed_fileseries.gamma).reshape(indexed_fileseries.nb_rows, indexed_fileseries.nb_cols)

    if maskingcondition is not None:
        if maskingcondition.shape != a.shape:
            print('Be careful! maskingcondition has not the expected shape :', a.shape)
            return None, None
        
        a = ma.masked_where(maskingcondition, a)
        b = ma.masked_where(maskingcondition, b)
        c = ma.masked_where(maskingcondition, c)
        alpha = ma.masked_where(maskingcondition, alpha)
        beta = ma.masked_where(maskingcondition, beta)
        gamma = ma.masked_where(maskingcondition, gamma)
    
    if scale == 'default':
        plotvmin = np.repeat(None, 6)
        plotvmax = np.repeat(None, 6)

    elif scale == 'other':
        try:
            plotvmin = kwargs.pop('vmin')
            plotvmax = kwargs.pop('vmax')
            
            plotvmin = np.repeat(plotvmin, 6)
            plotvmax = np.repeat(plotvmax, 6)
            vlimits = list(zip(plotvmin, plotvmax))
        except KeyError:
            raise KeyError("If you select scale = 'other' you must specify vmin and vmax")

    else:
        raise Exception("scale must be in the list ['default', 'other']")

    #titles = ['$a$', '$b$', '$c$', '$\alpha$', '$\beta$', '$\gamma$']
    titles = ['a (Angst)', 'b (Angst)', 'c (Angst)', 'alpha (deg)', 'beta (deg)', 'gamma (deg)']
    
    latparams = [a,b,c, alpha, beta, gamma]

    if len(xech)>1:
        xechstep = np.fabs(xech[1]-xech[0])
    else:
        xechstep =0
    if len(yech)>1:
        yechstep = np.fabs(yech[1]-yech[0])
    else:
        yechstep =0
    
    print('xechstep',xechstep)
    print('yechstep',yechstep)
    print('alpha angle shape', alpha.shape)

    fmtcoordfuncs = []
    for kk, _data in enumerate(latparams):
        def make_fmtcoordfunc(data2D):  # function factory to ensure "early binding"
            def fmtcoord(x,y):
                return GT.format_getimageindex_pcolormesh(x, y, data2D=data2D, mapdims=data2D.shape,
                                                      xech_stepsize=xechstep,yech_stepsize=yechstep)
            return fmtcoord
        fmtcoordfuncs.append(make_fmtcoordfunc(_data))
    
    fig, ax = plt.subplots(2, 3)
    if size is not None:
        fig.set_size_inches(size[0], size[1])

    kk=0
    for axidx, data, title, vlimit in zip(np.ndindex(ax.shape), latparams, titles, vlimits):
        im = draw_map(ax[axidx], data, xech, yech, transposed, motors, vmin=vlimit[0], vmax=vlimit[1], **kwargs)
        ax[axidx].set_title(title)
        ax[axidx].title.set_size(16)
        kk+=1
        plt.colorbar(im, ax=ax[axidx])

    fig.suptitle(f'Distribution of lattice parameters')
    _tight_layout(fig)   # (axes labels do not overlap the titles of the next row)
    return fig, ax