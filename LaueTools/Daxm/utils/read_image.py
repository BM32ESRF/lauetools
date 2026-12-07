# -*- coding: utf-8 -*-
"""Reading of DAXM images: file names (prefix + zero-padded index + extension), line subfolders of mesh
scans, rectangles of images."""

__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'


import os
import re

import numpy as np

import LaueTools.IOimagefile as ioimage
import LaueTools.dict_LaueTools as dlt

from LaueTools.Daxm.utils.num import is_int

from typing import List, Dict, Tuple, Union

class tuple_2int(Tuple[int, int]):
    """type hint: tuple of two int"""
    pass

def split_filename(filename:str)->str:
    """Parts of an image file name: (prefix, index, extension) as strings, e.g. 'img_0012.tif' gives
    ('img_', '0012', 'tif')."""
    rule = re.compile(u'([a-zA-Z_0-9]+)\.(\d+)(\S+)')#,add argument flags=re.LOCALE  for python2!!

    parts = rule.findall(filename[::-1])[0]

    return str(parts[2][::-1]), str(parts[1][::-1]), str(parts[0][::-1])


def sprintf_filename(prefix:str, idx:int, extension:str, ndigits:int=4)->str:

    """image file name prefix + idx zero-padded to ndigits + '.' + extension (str)"""
    return prefix + str(idx).zfill(ndigits) + '.' + extension


def test_filename(prefix:str, idx:int, extension:str='tif', ndigits=4, folder:str='')->str:

    """True if the image file prefix + idx (ndigits) + '.' + extension exists in folder"""
    filename = sprintf_filename(prefix, idx, extension, ndigits)

    return os.path.isfile(os.path.join(folder, filename))


def ccd_to_extension(CCDLabel:str)->str:

    """file extension (str) of the images of detector CCDLabel (dict_LaueTools.dict_CCD)"""
    return dlt.dict_CCD[CCDLabel][-1]


def split_linesubfolder(folder:str)->tuple:
    """folder  must contain the str   'line' or 'row'
    """

    ##MODIF ROBIN##

    subfolder = os.path.basename(os.path.split(folder)[0])
    print(subfolder)

    rule = re.compile("(\d+)(\S+)")#, flags=re.LOCALE)

    parts = rule.findall(subfolder[::-1])

    result = None

    if len(parts) and len(parts[0]) == 2 and is_int(parts[0][0]) and 'line' in parts[0][1][::-1]:

        subname = parts[0][1][::-1]
        subindx = int(parts[0][0][::-1])
        result = subname, subindx, os.path.dirname(os.path.split(folder)[0])

    return result

def read_image_rectangle(
    filename: str,
    xlim: tuple,
    ylim: tuple,
    dirname: Union[str, None] = None,
    CCDLabel: str = "MARCCD165",
) -> np.ndarray:
    """
    Returns a 2D array of integers from a binary image file.
    Data are taken only from a rectangle defined by xlim, ylim.

    This function now calls readrectangle_in_image() internally,
    deriving pixx, pixy, halfboxx, halfboxy from xlim and ylim.

    Parameters
    ----------
    filename : str
        Name of the image file.
    xlim : tuple of 2 ints
        (xmin, xmax) for the rectangular region.
    ylim : tuple of 2 ints
        (ymin, ymax) for the rectangular region.
    dirname : str, optional
        Directory containing the file. Defaults to current directory.
    CCDLabel : str
        Label for the detector (e.g., "MARCCD165", "EIGER_4MCdTe").

    Returns
    -------
    rectangle2D : np.ndarray
        2D array of the extracted rectangular region.
    """
    xmin, xmax = xlim
    ymin, ymax = ylim

    # Derive halfboxx and halfboxy (must be odd integers)
    halfboxx = (xmax - xmin + 1) // 2
    halfboxy = (ymax - ymin + 1) // 2

    # Derive pixx and pixy (center of the box)
    pixx = xmin + halfboxx
    pixy = ymin + halfboxy

    # Call readrectangle_in_image
    return ioimage.readrectangle_in_image(
        filename=filename,
        pixx=pixx,
        pixy=pixy,
        halfboxx=halfboxx,
        halfboxy=halfboxy,
        dirname=dirname,
        CCDLabel=CCDLabel,
        verbose=0,
        stackimageindex=-1,
    )



# def read_image_rectangle(filename:str,  xlim:tuple_2int, ylim:tuple_2int, dirname:Union[str, None]=None, CCDLabel:str='MARCCD165')->np.ndarray:
#     """
#     returns a 2d array of integers from a binary image file. 
#     Data are taken only from a rectangle defined by xlim, ylim

    
#     Returns
#     ----------
#     dataimage : 2D array
#                 image data pixel intensity
#     """
#     (framedim,
#      pixelsize,
#     saturationvalue,
#     fliprot,
#     offsetheader,
#     formatdata,
#     comments,
#     extension) = dlt.dict_CCD[CCDLabel]
    
#     #print "framedim read from DictLT.dict_CCD in readrectangle_in_image()",framedim
#     #print "formatdata",formatdata
#     #print 'offsetheader',offsetheader
#     # recompute headersize
#     if dirname is not None:
#         fullpathfilename = os.path.join(dirname,filename)
#     else:
#         dirname = os.curdir
#         fullpathfilename = filename
        
#     if formatdata in ("uint16",):
#         nbBytesPerElement=2
#     if formatdata in ("uint32",):
#         nbBytesPerElement=4
    
#     try:
#         filesize = os.path.getsize(fullpathfilename)
#     except OSError:
#         print('missing file %s'%fullpathfilename)
#         return None

#     # uint16
#     offsetheader = filesize-(framedim[0]*framedim[1])*nbBytesPerElement
    
#     #print 'calculated offset of header from file size...',offsetheader
     
#     xpixmin, xpixmax = xlim
#     ypixmin, ypixmax = ylim
    
#     lineFirstElemIndex = ypixmin
#     lineLastElemIndex = ypixmax
    
#     band = rmccd.readoneimage_band(fullpathfilename, framedim=framedim, dirname=None,
#                  offset=offsetheader,
#                  line_startindex=lineFirstElemIndex,
#                  line_finalindex=lineLastElemIndex,
#                  formatdata="uint16",
#                  CCDLabel=CCDLabel)
    
#     nblines = lineLastElemIndex-lineFirstElemIndex+1
    
#     band2D=np.reshape(band,(nblines,framedim[1]))    
    
#     rectangle2D = band2D[:,xpixmin:xpixmax+1]
    
#     return rectangle2D
