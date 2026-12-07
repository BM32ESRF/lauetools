#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Wire scan of one sample point (DAXM): images versus wire position, monitor correction, detector and wire
geometry.

``StaticPointScan`` reads the scan (SPEC file, BLISS HDF5 file, or a custom command for simulations), the
detector calibration, the wires and the image file names; ``PointScan`` adds the methods that modify it
and save it to a .scan file (json). ``LineScan`` and ``MeshScan`` (line.py, mesh.py) add a position on a
1D or 2D map of such scans.

Conventions:

- images are returned transposed with respect to the file: array[x, y], shape (framedim[0], framedim[1]),
  first index along the detector X pixel axis, second along Y (LaueTools convention for the Laue pattern);
- frame: index 0 ... number_images - 1 of an image in the scan; image index: frame + imageFirstIndex,
  the number in the file name;
- wire positions: motor positions in mm (wire_position, 1D array of length number_images);
- detector_params: distance (mm), xcen, ycen (pixels), xbet, xgam (radians), pixelsize (mm);
- intensities: counts, pedestal img_offset included unless stated."""
__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'

# general imports
import os, copy
import json

import math
import numpy as np
import scipy.interpolate as spi

from multiprocessing import Pool

import matplotlib.pylab as mplp

from concurrent.futures import ThreadPoolExecutor
import cProfile
import pstats
from io import StringIO

# # LaueTools imports
# from dict_LaueTools import dict_CCD
# import readwriteASCII as rwa
# import readmccd as rmccd

# LaueTools imports
from LaueTools.dict_LaueTools import dict_CCD
import LaueTools.IOLaueTools as rwa
import LaueTools.IOimagefile as rmccd

# daxm imports
import LaueTools.Daxm.utils.read_image as rimg
import LaueTools.Daxm.contrib.spec_reader as rspec
import LaueTools.logfile_reader as logfiler
import LaueTools.Daxm.modules.geometry as geom
import LaueTools.Daxm.modules.calibration as calib

import LaueTools.Daxm.classes.wire as mywire

from typing import Dict, Tuple, Union, List, Iterable
radian = float
class tuple_2int(Tuple[int, int]):
    """type hint: tuple of two int"""
    pass


from concurrent.futures import ThreadPoolExecutor



def new_scan_dict(scan_dict:Dict=None):
    """Return a default scan as dict."""

    new_dict = {'type': 'point',
                'size':0,
                'skipFrame':0,
                'lineSubFolder':None,
                'specFile': None,
                'scanNumber': 0,
                'hdf5scanId': '',
                'scanCmd': [],
                'CCDType': 'sCMOS',
                'detCalib': '',
                'wire': ['W'],
                'wireTrajAngle': 0.,
                'imageFolder': '',
                'imagePrefix': '',
                'imageFirstIndex': 0,
                'imageDigits': 4,
                'imageOffset': 1000,
                'monitor': 'spec',
                'monitorROI': (1024, 1024, -1, -1),
                'monitorOffset': 25,  # since April 2024 it 25 approx, before this date 10000
                # wire scan of one point of a map (fscan2d <sample motor> ... zf ...): its frames frameOffset ...
                # frameOffset + frameNumber - 1 of the BLISS scan (wire positions and monitor of these frames)
                'frameOffset': None,
                'frameNumber': None}

                # we may add scantype and fullcommand

    if scan_dict is not None:
        new_dict.update(scan_dict)
    return new_dict


def save_scan_dict(scan_dict:dict, filename:str, directory:str=""):
    """Write the dict in a [.scan] file (json format)."""
    filedir = os.path.join(directory, filename)

    with open(filedir, 'w') as pfile:
        pfile.write(json.dumps(scan_dict, indent=1))


def load_scan_dict(filename:str, directory:str="")->Dict:
    """Load .scan file (json format) and return it as dict."""
    filedir = os.path.join(directory, filename)
    import codecs
    print('#######     read .scan file  ############')
    with open(filedir, 'rb') as pfile:
        scan_dict = json.load(pfile)
        # scan_dict = json.load(codecs.open(pfile, 'r', 'utf-8'))

    return new_scan_dict(scan_dict)


# Class definitions
class ScanError(Exception):
    """error raised by StaticPointScan.print_msg(..., mode='F')"""
    pass


def scan_cmd_from_command(fullcommand: str):
    """scan command [start, end, nb steps, exposure] (ascan convention: nb of images = nb steps + 1) and wire motor
    from a BLISS command of a wire scan:
    'ascan zf <start> <end> <nb steps> <exposure>' or 'fscan zf <start> <step> <nb points> <exposure> [latency]'
    (fscan: nb of images = nb points, end = start + (nb points - 1) * step)"""
    parts = fullcommand.split()
    scantype, motor = parts[0], parts[1]
    if scantype == 'ascan':
        start, end, nbsteps, expo = float(parts[2]), float(parts[3]), int(parts[4]), float(parts[5])
    elif scantype == 'fscan':
        start, step, nbpoints, expo = float(parts[2]), float(parts[3]), int(parts[4]), float(parts[5])
        nbsteps = nbpoints - 1
        end = start + nbsteps * step
    else:
        raise ValueError(f'scan command not handled (ascan or fscan of the wire motor): {fullcommand}')
    return [start, end, nbsteps, expo], motor


class StaticPointScan(object):
    """General scan class"""
    # Constructors and initialization
    def __init__(self, inp:Union[str, Dict], verbose:bool=True):
        self.verbose = verbose
        self.print_msg("Creating class instance...")
        
        if verbose:
            print("Creating class instance... (init StaticPointScan)")
            print('input "inp"', inp)

        if isinstance(inp, str):
            self.print_msg(" from file: " + inp)
            inp = load_scan_dict(inp)
        elif isinstance(inp, dict):
            self.print_msg(" from dict.")
            inp = new_scan_dict(inp)

        self.input = inp  # dictionnary relative to a scan  

        # attributes related to spec or hdf5 file
        self.spec_file: str = None   # str, filename
        self.spec = None
        self.spec_scan_num = None # for hdf5, it can correspond to several scans located in different folders
        self.hdf5scanId = None  # specific to hdf5 file
        self.spec_scan = None
        self.spec_expo = None

        self.scan_cmd_fastscan = None
        self.scan_cmd = None  # scan command
        self.localhdf5file = None  # hdf5 file of the dataset (None: spec file or no file, e.g. simulation)
        self.scantype = None  # ascan or fscan, mesh ?
        self.scan_fullcommand = None

        self.spec_data = None
        self.spec_motor = None
        self.spec_monitor = None
        self.wire_position = None
        self.wire_step = None
        self.number_images:int = None   # nb of images collected (nb of points of scan = nb of steps +1)

        # open file and set self.filetype
        if verbose: print('lauching init_spec()')
        
        self.init_spec(verbose=verbose)

        # attributes related to detector and geometry
        self.ccd_type:str = None
        self.det_calib: Union[str, Iterable[float]] = None  # filepath to .det or 6 elements
        self.img_params: Dict = None
        self.detector_params: Dict = None

        if verbose: print('lauching init_detector()')
        self.init_detector()

        # attributes related the wire(s)
        self.wire_ini = None
        self.wire_traj_angle: radian = None
        self.wire_traj: Dict = None
        self.wire_qty: int = None
        self.wire_params: List[Dict] = None
        self.wire: List[mywire.CircularWire] = None

        if verbose: print('lauching init_wire()')
        self.init_wire()

        # attributes related to the data
        self.img_folder = None
        self.img_pref: str = None  # image prefix
        self.img_idx0: int = None  # imageFirstIndex
        self.img_nbdigits: int = None  # minimal nb of digits for zero padding of image index
        self.img_offset: float = None  # pixel intensity pedestal (offset)
        self.img_idx: np.ndarray = None
        self.img_filenames:List[str] = None
        self.img_idx_use: Tuple = None   # tuple of image indices used
        self.img_exist: np.ndarray = None

        self._image_cache = {}

        if not hasattr(self, "disable_data") or not getattr(self, "disable_data"):
            if verbose: print('lauching init_data()')
            self.init_data()

        # attributes relate to the monitor
        self.monitor_ready: bool = False
        self.monitor: str = None  # 'spec', 'detector'
        self.monitor_roi: Tuple = None  # roi box parameters (pixel): xcentter, ycenter, xhalfbox, yhalfbox
        self.monitor_offset : float = None
        self.monitor_val: np.ndarray = None
        self.monitor_corrcoeff = None

        if not hasattr(self, "disable_mon") or not getattr(self, "disable_mon"):
            if verbose: print('lauching init_mon()')
            self.init_mon()

        self.print_msg("Ready to work.")
        if verbose:
            print('self.filetype', self.filetype)
            print('end of StaticPointScan init')
        # End of __init__

    def init_spec(self,verbose=False):
        """
        Initialize scan parameters from a log file (SPEC or BLISS made in HDF5 format) or use custom defaults.

        This method reads the log file (SPEC or HDF5), determines the scan type,
        and configures attributes like wire positions, exposure time, and scan commands.
        If no spec file is provided, it falls back to custom defaults.

        Parameters
        ----------
        verbose : bool, optional
            If True, prints additional debug information (default: False).

        Attributes Set
        --------------
        spec_file : str
            Path to the spec or HDF5 file, taken from `self.input['specFile']`.
        filetype : str
            Type of file, either 'spec' (default) or 'hdf5' (if file ends with '.h5').
        hdf5scanId : str
            Scan ID for HDF5 files. Extracted from `self.input['hdf5scanId']` or deduced
            from the image folder path if not provided.
        spec_scan_num : int or str
            Scan number, taken from `self.input['scanNumber']`.
        spec_data : object or None
            Placeholder for spec data (initialized as None).
        spec_motor : list
            Placeholder for motor names (initialized as empty list).
        spec_monitor : list
            Placeholder for monitor values (initialized as empty list).
        number_images : int
            Number of images, computed as `scan_cmd[2] + 1`.
        wire_step : float
            Mean step size between wire positions (in mm), computed from `wire_position`.
        exposuretime : float
            Exposure time (in seconds), taken from `scan_cmd[3]`.

        Notes
        -----
        - For HDF5 files, the `hdf5scanId` is deduced from the image folder path if not
        explicitly provided in the input.
        - Calls `init_spec_file(verbose)` if a spec file is provided, otherwise calls
        `init_spec_custom()`.
        - Logs the wire step (converted to micrometers), exposure time, scan command,
        and number of images.
        - Commented-out logic for `fscan` suggests future support for fast scans.
        """

        self.print_msg("- Reading hdf5 or spec file...")
        print('Reading hdf5 or spec file in StaticPointScan')

        self.spec_file = self.input['specFile']  # can be hdf5 file
        self.filetype ='spec'  #default
        
        if self.spec_file is not None and self.spec_file.endswith('.h5'):
            self.filetype = 'hdf5'
            if 'hdf5scanId' not in self.input or self.input['hdf5scanId'] is None:
                print('deducing hdf5 scan location... from imageFolder')
                imfolder=self.input['imageFolder']
                print('imfolder',imfolder)
                hh, tt = os.path.split(os.path.dirname(imfolder))
                self.hdf5scanId = 'tobeimplemented'
            else:
                self.hdf5scanId = self.input['hdf5scanId']

        self.spec_scan_num = self.input['scanNumber']
        
        self.spec_data = None
        self.spec_motor = []
        self.spec_monitor = []

        # In case we can use the spec file,
        if self.spec_file is not None:
            self.init_spec_file(verbose)
        # Otherwise a default scan parameters are loaded
        else:
            self.init_spec_custom()

        if self.verbose:
            print('in init_spec() after self.init_spec_file()')
            print('self.scantype',self.scantype)
            print('self.scan_cmd',self.scan_cmd)
            print('self.scan_fullcommand',self.scan_fullcommand)
        # default ascan type
        self.number_images = self.scan_cmd[2] + 1
        exposuretime = float(self.scan_cmd[3])

        print('self.wire_position.shape',self.wire_position.shape)
        print('self.number_images',self.number_images)
        self.wire_step = np.diff(self.wire_position[0:self.number_images]).mean()

        # if self.scantype == 'fscan':  # because fscan as the number of images directly as input
        #     if self.verbose:
        #         print('in init_spec() fscan !!!')
        #         print('self.scan_cmd',self.scan_cmd)
        #     self.number_images=int(self.scan_cmd[2])
        #     self.wire_step = self.scan_cmd[1]
        #     if self.scan_fullcommand.startswith('fscan'):
        #         exposuretime = float(self.scan_fullcommand.split(' ')[-2])

        #     else:
        #         exposuretime = self.scan_cmd[3] 
        #     nbsteps = self.number_images-1
        #     motormin = self.scan_cmd[0]
        #     motormax = self.scan_cmd[0] + nbsteps*self.wire_step
        #     self.scan_cmd_fastscan = [motormin, motormax, nbsteps, exposuretime]
        
        self.print_msg("   scanning step is {:.2f} um", fmt=(1000*self.wire_step,))
        self.print_msg("   exposure time is {:.3f} s", fmt=(exposuretime,))
        self.print_msg("   with command: ",self.scan_fullcommand)
        self.print_msg("   nb of images: ", fmt=(self.number_images,))
        

    def init_spec_file(self, verbose=False):
        """
        Initialize parameters from the log file (SPEC or BLISS made in HDF5 format) and parse scan metadata.
        
        spec must be meant as a log file where all scans (metadata and many data) are stored.

        This method loads the spec file, extracts scan data, and configures attributes
        such as scan commands, motor positions, monitor values, and exposure times.
        Supports both traditional SPEC files and HDF5-based logs.

        Parameters
        ----------
        verbose : bool, optional
            If True, prints debug information during initialization (default: False).

        Attributes Set
        --------------
        spec : SpecFile or logfiler.SpecFile
            The loaded spec file object.
        spec_data : Scan or Scan_hdf5
            The scan data extracted from the spec file.
        scan_cmd : list
            The parsed scan command (e.g., [start, end, steps, exposure]).
        spec_monitor : str or float
            Monitor value (e.g., "Monitor" for SPEC, "mon" for HDF5).
        spec_motor : str
            Motor name (e.g., 'yf', 'zf', or from SPEC command).
        scantype : str or None
            Type of scan (e.g., 'ascan', 'fscan'). Inferred from input or file if not set.
        spec_expo : float
            Exposure time (extracted from scan_cmd[3]).
        wire_position : array-like
            Position of the wire motor (from spec_data).
        scan_cmd_fastscan : list, optional
            Reconstructed scan command for fast scans (fscan).
        number_images : int, optional
            Number of images for fast scans (fscan).
        wire_step : float, optional
            Step size for wire motor (mm) for fast scans.

        Raises
        ------
        ValueError
            If the scan type is not recognized (neither 'ascan' nor 'fscan').

        Notes
        -----
        - For HDF5 files, the motor is inferred from the command parts (e.g., 'yf' or 'zf').
        - For fast scans (fscan), the number of images and wire step are derived from the command.
        - The scan command is converted to [float, float, int, float] for consistency.
        - Debug prints are controlled by the `verbose` flag.
        """
        
        if verbose:
            print('At the beginning of init_spec_file() self.filetype of StaticPointScan ==>', self.filetype)

        self.localhdf5file = None
        if self.filetype == 'spec':
            self.spec = rspec.SpecFile(self.spec_file)
            self.spec_data = rspec.Scan(self.spec, self.spec_scan_num)
            self.scan_cmd = self.spec.cmd_list[self.spec_scan_num].split()[3:]
            self.spec_monitor = getattr(self.spec_data, "Monitor")
            self.spec_motor = self.spec.cmd_list[self.spec_scan_num].split()[2]

            self.wire_position = getattr(self.spec_data, self.spec_motor)
            self.spec_monitor = getattr(self.spec_data, "mon")
            exposuretime = float(self.spec_data.command.split(' ')[-2])

        elif self.filetype == 'hdf5':
            if isinstance(self.input, dict) and 'localhdf5file' in self.input:
                # get spec_data rapidly from the scan node of localhdf5file 
                self.localhdf5file = self.input["localhdf5file"]

                self.scan_cmd = self.input['scanCmd']
                self.scan_fullcommand = self.input.get('fullcommand', 'unknown')
                if self.scantype is None:
                    self.scantype = self.input.get('scantype', None)
                cmd_parts = self.scan_fullcommand.split(' ')
                self.spec_motor = cmd_parts[1]

                import h5py

                localhdf5file = self.input["localhdf5file"]
                with h5py.File(localhdf5file, 'r', locking=False) as ff:

                    scanindex = self.input["scanNumber"]
                    
                    scannode = ff[f'{scanindex}.1']
                    data = scannode['measurement']
                    self.spec_monitor = scannode['measurement/mon'][()]
                    self.wire_position = scannode[f'instrument/positioners/{self.spec_motor}'][()]
                    offset = self.input.get('frameOffset')
                    if offset is not None:   # one point of a map: its frames only
                        nframes = int(self.input.get('frameNumber') or 0) or None
                        frames = slice(int(offset), None if nframes is None else int(offset) + nframes)
                        self.spec_monitor = self.spec_monitor[frames]
                        if self.spec_motor in data:   # wire positions of these frames (fscan2d: measurement)
                            self.wire_position = data[self.spec_motor][frames]

            else:
            
                self.spec = logfiler.SpecFile(self.spec_file, filetype='hdf5',
                                        onlywirescan=True, collectallscans=False,
                                        onlymesh=False, verbose=verbose)
                
                if verbose:
                    print('\nself.hdf5scanId',self.hdf5scanId)
                    print('self.spec_file (hdf5)', self.spec_file)

                # read single key scan (for the moment)
                self.spec_data = logfiler.Scan_hdf5(self.spec, self.hdf5scanId, verbose=verbose)

                self.scan_cmd = self.input['scanCmd']
                self.scan_fullcommand = self.input.get('fullcommand', 'unknown')

                if self.scantype is None:
                    self.scantype = self.input.get('scantype', None)
                if self.scantype is None:
                    self.scantype = self.spec_data.command.split(' ')[0]

                if verbose:
                    print('self.scantype',self.scantype)
                    print('self.spec.cmd_list[self.hdf5scanId]',self.spec.cmd_list[self.hdf5scanId])
            
                cmd_parts = self.spec.cmd_list[self.hdf5scanId].split()

                # wire motor of the scan command (needed to read the wire positions)
                self.spec_motor = next((mot for mot in ('yf', 'zf') if mot in cmd_parts), self.spec_motor)
                self.wire_position = getattr(self.spec_data, self.spec_motor)
                self.spec_monitor = getattr(self.spec_data, "mon")
                exposuretime = float(self.spec_data.command.split(' ')[-2])
                
            
            if verbose:
                print('cmd_parts',cmd_parts)
            for mot in ['yf','zf']:
                if mot in cmd_parts:
                    self.spec_motor = mot
                    if verbose:
                        print('self.spec_motor  !!! ====> ',self.spec_motor)
                    imot = cmd_parts.index(mot)
                    params = cmd_parts[imot+1:imot+4] # wiremin, wiremax, nbsteps
                    params.append(cmd_parts[-1]) # expo
                    break

            if self.scantype == 'ascan':
                self.scan_cmd = params
                exposuretime = float(params[3])

            elif self.scantype == 'fscan' and self.scan_cmd_fastscan is None:  # because fscan has the number of images directly as input
                if verbose:
                    print('in init_spec_file() fscan !!!')
                    print('self.scan_cmd',self.scan_cmd)
                self.number_images=int(params[2])
                self.wire_step = float(params[1])  # mm
                exposuretime = cmd_parts[-2]
                    
                nbsteps = self.number_images-1
                motormin = float(params[0])
                motormax = motormin + nbsteps*self.wire_step
                # reconstruct scan command
                self.scan_cmd_fastscan = [motormin, motormax, nbsteps, exposuretime]
                self.scan_cmd = copy.copy(self.scan_cmd_fastscan)

            else:
                raise ValueError('scantype not recognized')
            
    
            if verbose:
                print('in init_spec_file() self.scan_cmd',self.scan_cmd)

            
            if verbose:
                print('self.spec_monitor',self.spec_monitor)
            
        for i, dtype in enumerate([float, float, int, float]):
            self.scan_cmd[i] = dtype(self.scan_cmd[i])
        
        if verbose: print('self.scan_cmd',self.scan_cmd)
        
        self.spec_expo = float(self.scan_cmd[3])

        

        if verbose: print('\nself.wire_position  ===>=>=>',self.wire_position)

        # Printing stuff
        self.print_msg("   from file: " + self.spec_file)
        self.print_msg('   retrieving scan #{}', fmt=(self.spec_scan_num,))
        

    def init_spec_custom(self):
        """
        Initialize a custom scan configuration with default values.

        This method sets up a synthetic scan when no spec file is provided,
        using the values from `self.scan_cmd` to define the motor, monitor,
        exposure time, and wire positions.

        Attributes Set
        --------------
        spec_motor : str
            Motor name, hardcoded to "yf".
        spec_monitor : numpy.ndarray
            Array of ones with length `scan_cmd[2] + 1` (number of steps + 1).
        spec_expo : float
            Exposure time, taken from `scan_cmd[3]`.
        wire_position : numpy.ndarray
            Linearly spaced wire positions between `scan_cmd[0]` (start) and
            `scan_cmd[1]` (end), with `scan_cmd[2] + 1` points.

        Notes
        -----
        - Assumes `self.scan_cmd` is a list/tuple of the form:
        `[start, end, num_steps, exposure_time]`.
        - The monitor array is initialized to ones, simulating a constant monitor value.
        - The wire positions are generated using `numpy.linspace`.
        - Logs the custom command in the format:
        `"ascan yf {start} {end} {num_steps} {exposure_time}"`.
        """
        # no spec or hdf5 file (e.g. simulation): scan command [start, end, nb steps, exposure] (ascan convention)
        # from the BLISS command of the input if any (ascan or fscan), else from input['scanCmd']
        fullcommand = self.input.get('fullcommand')
        motor = 'yf'
        if fullcommand and fullcommand.split()[0] in ('ascan', 'fscan'):
            self.scan_cmd, motor = scan_cmd_from_command(fullcommand)
            self.scantype = fullcommand.split()[0]
            self.scan_fullcommand = fullcommand
        else:
            cmd = self.input['scanCmd']
            if cmd is None or len(cmd) < 4:
                raise ValueError(f"no spec/hdf5 file: scanCmd [start, end, nb steps, exposure] or 'fullcommand' needed, not {cmd}")
            self.scan_cmd = [float(cmd[0]), float(cmd[1]), int(cmd[2]), float(cmd[3])]
            self.scantype = self.scantype or 'ascan'
        self.spec_motor = motor
        self.spec_monitor = np.ones(self.scan_cmd[2] + 1)
        self.spec_expo = self.scan_cmd[3]

        self.wire_position = np.linspace(self.scan_cmd[0], self.scan_cmd[1], self.scan_cmd[2] + 1)

        # Printing stuff
        self.print_msg("   custom command: ascan " + self.spec_motor + " {:f} {:f} {:d} {:f}", fmt=self.scan_cmd)

    def init_detector(self):

        """Read the detector from self.input: 'CCDType' (key of dict_LaueTools.dict_CCD) and 'detCalib'.

        Sets self.img_params (dict: framedim (nx, ny) pixels, i.e. transposed LaueTools dim, pixelsize (mm),
        saturation, fliprot, header, formatdata, description, file_extension, offset) and
        self.detector_params (dict: distance (mm), xcen, ycen (pixel), xbet, xgam (radians), pixelsize (mm)).
        'detCalib' is either the path of a .det file (str) or 6 numbers [distance, xcen, ycen, xbet, xgam,
        pixelsize] with angles in degrees."""
        self.ccd_type = self.input['CCDType']
        self.det_calib = self.input['detCalib']

        # CCD from LaueTools dictionary
        self.print_msg("- Retrieving image properties...")

        self.img_params = {'framedim': dict_CCD[self.ccd_type][0][::-1],  # transpose of LaueTools convention
                           'pixelsize': dict_CCD[self.ccd_type][1],
                           'saturation': dict_CCD[self.ccd_type][2],
                           'fliprot': dict_CCD[self.ccd_type][3],
                           'header': dict_CCD[self.ccd_type][4],
                           'formatdata': dict_CCD[self.ccd_type][5],
                           'description': dict_CCD[self.ccd_type][6],
                           'file_extension': dict_CCD[self.ccd_type][7],
                           'offset': self.input['imageOffset']}

        for key in self.img_params:
            self.print_msg("   {:<14s}: {}", fmt=(key, self.img_params[key]))

        # params from detfile
        self.print_msg("- Loading geometry parameters...")

        if isinstance(self.det_calib, str):
            params, _ = rwa.readfile_det(self.det_calib, nbCCDparameters=6, verbose=0)
        else:
            params = self.det_calib
        self.detector_params = {'distance': params[0],
                                'xcen': params[1],
                                'ycen': params[2],
                                'xbet': math.radians(params[3]),
                                'xgam': math.radians(params[4]),
                                'pixelsize': params[5]}

        for key in self.detector_params:
            if key in ('xbet', 'xgam'):
                val = math.degrees(self.detector_params[key])
            else:
                val = self.detector_params[key]
            self.print_msg("   {:<9s}: {}", fmt=(key, val))

    def init_wire(self, verbose=False):
        """
        Initialize wire configurations for the scan, including trajectory and parameters.

        This method processes the input wire definitions, creates wire objects,
        and configures their trajectories. It supports multiple input formats for
        wire specifications and logs the resulting wire properties.

        Parameters
        ----------
        verbose : bool, optional
            If True, prints additional debug information for wire initialization (default: False).

        Attributes Set
        --------------
        wire_traj_angle : float
            Wire trajectory angle in radians, converted from `self.input['wireTrajAngle']`.
        wire_ini : list
            Initial wire definitions from `self.input['wire']`.
        wire_traj : dict
            Trajectory dictionary created using `mywire.new_dict_traj(u2=self.wire_traj_angle)`.
        wire_qty : int
            Number of wires, determined by the length of `self.wire_ini`.
        wire_params : list of dict
            List of wire parameter dictionaries for each wire.
        wire : list of mywire.CircularWire
            List of `CircularWire` objects created from the wire parameters and trajectory.

        Notes
        -----
        - Supports multiple input formats for wire definitions:
        - **String**: Interpreted as the wire material (e.g., "ZrCr").
        - **Dictionary**: Passed directly to `mywire.new_dict`.
        - **4-element list**: Interpreted as `[material, R, h, p0]`.
        - **6-element list**: Interpreted as `[material, R, h, p0, f1, f2]`.
        - For invalid wire definitions, logs an error message and appends an empty dictionary to `wire_params`.
        - Logs the material and diameter (in micrometers) for each wire.
        - Logs the wire trajectory angle in degrees relative to the beam.

        Raises
        ------
        ValueError (implicitly)
            If a wire definition is invalid, an error message is logged, but the method continues.
        """
        self.print_msg("- Preparing wires...")

        self.wire_traj_angle = math.radians(self.input['wireTrajAngle'])
        self.wire_ini = self.input['wire']

        self.wire_traj = mywire.new_dict_traj(u2=self.wire_traj_angle)
        self.wire_qty = len(self.wire_ini)
        self.wire_params = []
        self.wire = []

        for ini in self.wire_ini:

            if isinstance(ini, str):
                dict_wire = mywire.new_dict(material=ini)
            elif isinstance(ini, dict):
                dict_wire = mywire.new_dict(**ini)
            elif hasattr(ini, '__len__') and len(ini)==4:
                dict_wire = mywire.new_dict(material=ini[0], R=ini[1], h=ini[2], p0=ini[3])
                if verbose: print('ini has got 4 elements',ini)
            elif hasattr(ini, '__len__') and len(ini)==6:
                if verbose: print('ini has got 6 elements',ini)
                dict_wire = mywire.new_dict(material=ini[0], R=ini[1], h=ini[2], p0=ini[3], f1=ini[4], f2=ini[5])
            else:
                dict_wire = []
                self.print_msg("Invalid wire argument! {}", fmt=ini, mode="F")

            self.wire_params.append(dict_wire)
            dict_wire.update(self.wire_traj)
            self.wire.append(mywire.CircularWire(**dict_wire))

        # Printing stuff
        if self.wire_qty == 1:
            w = self.wire[0]
            self.print_msg("   a single wire of {}, diameter {} um", fmt=(w.get_material(), w.get_radius()*2000))
        else:
            for i, w in enumerate(self.wire):
                self.print_msg("   wire {}: {}, diameter {} um", fmt=(i, w.get_material(), w.get_radius()*2000))

        self.print_msg("   moving at {:.2f} deg wrt the beam", fmt=(math.degrees(self.wire_traj_angle),))

    def init_data(self):

        """Image files of the scan from self.input: 'imageFolder', 'imagePrefix', 'imageFirstIndex',
        'imageDigits', 'imageOffset'.

        Sets img_idx (1D int array, length number_images, image indices), img_filenames (list of str),
        img_exist (1D bool array) and img_idx_use (1D int array of the frames whose file exists)."""
        self.print_msg("- Examining dataset...")

        self.img_folder = self.input['imageFolder']
        self.img_pref = self.input['imagePrefix']
        self.img_idx0 = self.input['imageFirstIndex']
        self.img_nbdigits = self.input['imageDigits']
        self.img_offset = float(self.input['imageOffset'])
        self.img_params['offset'] = self.img_offset

        self.img_idx = np.array(range(self.number_images)) + self.img_idx0
        self.img_filenames = [rimg.sprintf_filename(self.img_pref, i, self.img_params['file_extension'],
                                                    self.img_nbdigits) for i in self.img_idx]

        self.check_images_missing(self.verbose)

        self.print_msg("   images in: " + self.img_folder)
        self.print_msg("   named as: " + self.img_pref + "X"*self.img_nbdigits + "."
                       + self.img_params['file_extension'])
        self.print_msg("   found {} images out of {}", fmt=(sum(self.img_exist), self.number_images))

    def init_mon(self):

        """Monitor settings from self.input: 'monitor' (None, 'spec' or 'detector'), 'monitorROI'
        (xcen, ycen, xhalfbox, yhalfbox in pixels, used by 'detector'), 'monitorOffset' (counts per second
        subtracted from the 'spec' counter) and 'imageOffset' (pedestal, counts). The monitor itself is loaded
        at the first get_monitor()."""
        self.print_msg("- Loading monitor...")

        self.monitor = self.input['monitor']
        self.monitor_roi = self.input['monitorROI']
        self.monitor_offset = self.input['monitorOffset']
        self.img_offset = float(self.input['imageOffset'])
        self.img_params['offset'] = self.img_offset

        self.monitor_ready = False

        self.set_monitor_none()

        self.set_monitor_offset(self.monitor_offset)

    def set_verbosity(self, verbose:bool=True):
        """print messages (True) or not (False)"""
        self.verbose = verbose

    def get_type(self)->str:
        """kind of scan: 'point' (LineScan: 'line', MeshScan: 'mesh')"""
        return "point"

    # Methods to get setup parameters
    def get_ccd_dict(self):

        """dict of the detector geometry: distance (mm), xcen, ycen (pixel), xbet, xgam (radians), pixelsize (mm)"""
        return self.detector_params

    def get_ccd_params(self, keys:List[str]=None)->List[float]:

        """Detector geometry values.

        Parameters
        ----------
        keys : list of str, optional
            among 'distance', 'xcen', 'ycen', 'xbet', 'xgam', 'pixelsize' (default: all six, in this order).

        Returns
        -------
        list of float, or float if one key
            distance and pixelsize in mm, xcen and ycen in pixels, xbet and xgam in radians."""
        if keys is None:
            keys = ['distance', 'xcen', 'ycen', 'xbet', 'xgam', 'pixelsize']

        res = [self.detector_params[k] for k in keys]

        if len(res) == 1:
            res = res[0]

        return res

    def get_ccd_params_deg(self, keys:Iterable[str]=None):
        """Not used fortunately since angles xbet and xgam are in degrees"""

        if keys is None:
            keys = ['distance', 'xcen', 'ycen', 'xbet', 'xgam', 'pixelsize']

        res = []

        for k in keys:

            res.append(self.detector_params[k])

            if k in ('xbet', 'xgam'):
                res[-1] = math.degrees(res[-1])

        if len(res) == 1:
            res = res[0]

        return res

    # Methods to get or set the parameters of the wires
    def get_wires_dict(self)->List[Dict]:
        """
        Return a list of dictionaries, each containing the parameters of a wire.
        
        The returned dictionaries will contain the keys 'material', 'R', 'h', 'p0', 'f1', 'f2', and 'u1', 'u2'.
        The values of 'f1', 'f2', 'u1', and 'u2' will be in degrees.
        
        Returns
        -------
        List[Dict]
            A list of dictionaries, each containing the parameters of a wire.
        """
        return [self.get_wire_dict(i) for i in range(self.wire_qty)]

    def get_wire_dict(self, wire)->Dict:

        """dict of the parameters of wire number ``wire`` (int): material, R, h, p0, f1, f2, u1, u2 (mm, radians)"""
        dic = self.wire_params[wire]

        dic.update(self.wire_traj)

        return dic

    def get_wires_params(self, keys:List[str]=None):

        """list (one item per wire) of the values of ``keys`` (default material, R, h, p0, f1, f2); see get_wire_params"""
        if keys is None:
            keys = ['material', 'R', 'h', 'p0','f1','f2']

        return [self.get_wire_params(i, keys) for i in range(self.wire_qty)]

    def get_wire_params(self, wire:int=0, keys:List[str]=None):
        """
        Retrieve parameters of a specified wire.

        Parameters
        ----------
        wire : int, optional
            The index of the wire to retrieve parameters for. Default is 0.
        keys : List[str], optional
            A list of parameter names to retrieve. Default is 
            ['material', 'R', 'h', 'p0']].

        Returns
        -------
        List or single value
            A list of parameter values corresponding to the provided keys.
            If only a single parameter is requested, the value is returned directly.
        """

        if keys is None:
            keys = ['material', 'R', 'h', 'p0']

        par = self.wire_params[wire]

        par.update(self.wire_traj)

        res = [par[k] for k in keys]

        if len(res) == 1:
            res = res[0]

        return res

    def get_wires_params_deg(self, keys=None):

        """as get_wires_params, angles f1, f2, u1, u2 in degrees (default keys: material, R, h, p0)"""
        if keys is None:
            keys = ['material', 'R', 'h', 'p0']

        return [self.get_wire_params_deg(i, keys) for i in range(self.wire_qty)]

    def get_wire_params_deg(self, wire=0, keys=None):

        """as get_wire_params for wire number ``wire`` (int), angles f1, f2, u1, u2 in degrees"""
        if keys is None:
            keys = ['material', 'R', 'h', 'p0']

        par = self.wire_params[wire]

        par.update(self.wire_traj)

        res = []

        for k in keys:

            res.append(par[k])

            if k in ('f1', 'f2', 'u1', 'u2'):
                res[-1] = math.degrees(res[-1])

        if len(res) == 1:
            res = res[0]

        return res

    def get_wire_traj_angle(self):

        """angle (float, radians) of the wire trajectory with respect to the beam (input 'wireTrajAngle')"""
        return self.wire_traj_angle

    def get_wire_traj_angle_deg(self):

        """angle (float, degrees) of the wire trajectory with respect to the beam"""
        return math.degrees(self.get_wire_traj_angle())

    def set_wires(self, wires_dict):

        """set the parameters of all wires: wires_dict, list of dict (one per wire, keys as in wire.new_dict, radians)"""
        for i, wdict in enumerate(wires_dict):
            self.set_wire(i, wdict)

    def set_wires_deg(self, wires_dict):

        """as set_wires, with the angles f1, f2 of each dict in degrees (the dicts are copied)"""
        for i in range(len(wires_dict)):
            wires_dict[i] = dict(wires_dict[i])
            wires_dict[i]['f1'] = math.radians(wires_dict[i]['f1'])
            wires_dict[i]['f2'] = math.radians(wires_dict[i]['f2'])

        self.set_wires(wires_dict)

    def set_wires_fromfile(self, wire_files):

        """Set the wires from files.

        wire_files: str, path of one json file {'traj': {'u1', 'u2'}, 'wires': [dict, ...]} with angles in
        degrees; or list of str, one wire file per wire (see wire.load_dict). Other types: nothing done."""
        if isinstance(wire_files, str):

            with open(wire_files, 'r') as pfile:
                tmp = json.load(pfile)
            traj_dict, wires_dict = tmp['traj'], tmp['wires']

            self.set_wires_deg(wires_dict)
            self.set_wire_traj_deg(traj_dict)

        elif isinstance(wire_files, list):

            for wid, fn in enumerate(wire_files):
                self.set_wire_fromfile(wid, fn)

        else:
            pass

    def set_wire(self, wid:int, wire_dict:dict, verbose:int=0):

        """
        Set the parameters of a wire.

        Parameters
        ----------
        wid : int
            The index of the wire to set parameters for.
        wire_dict : dict
            A dictionary containing the parameters to set.
        verbose : int, optional
            The verbosity level (default is 0).

        Notes
        -----
        This function updates the wire parameters and calls `set_par` on the wire object to apply the new parameters.
        Numbers (numpy scalars, one-element arrays from the optimizer) are stored as python floats.
        """
        wire_dict = mywire.float_params(wire_dict)

        self.wire_params[wid].update(wire_dict)

        new_dict = self.get_wire_dict(wid)

        new_dict.update(wire_dict)
        if verbose>0:
            print('In set_wire(), wire_dict', wire_dict)
            print('new_dict', new_dict)

        self.wire[wid].set_par(**new_dict, verbose=verbose-1)

        if 'material' in wire_dict:

            self.wire[wid].set_material(wire_dict['material'])

    def set_wire_fromfile(self, wid, wire_file):

        """set wire number wid (int) from a wire file (str, json or plain text, see wire.load_dict)"""
        self.set_wire(wid, mywire.load_dict(wire_file))

    def set_wire_traj(self, traj_dict):

        """set the trajectory of all wires: traj_dict {'u1': float, 'u2': float} (radians)"""
        traj_dict = mywire.float_params(traj_dict)

        self.wire_traj.update(traj_dict)

        for wire in self.wire:
            wire.set_traj(**traj_dict)

    def set_wire_traj_deg(self, traj_dict):

        """set the trajectory of all wires: traj_dict {'u1', 'u2'} in degrees"""
        traj_dict = dict(traj_dict)
        traj_dict['u1'] = math.radians(traj_dict['u1'])
        traj_dict['u2'] = math.radians(traj_dict['u2'])

        self.set_wire_traj(traj_dict)

    # Methods to get imaging parameters and raw/corrected images
    def get_img_dict(self):

        """dict of the image properties (framedim, pixelsize, saturation, ..., offset), see init_detector"""
        return self.img_params

    def get_img_params(self, keys=None):

        """Image properties.

        Parameters
        ----------
        keys : list of str, optional
            among 'framedim', 'pixelsize', 'saturation', 'fliprot', 'header', 'formatdata', 'description',
            'file_extension', 'offset' (default: all).

        Returns
        -------
        list, or a single value if one key
            framedim is (nx, ny): numbers of pixels along X and Y (transposed LaueTools framedim)."""
        if keys is None:
            keys = ['framedim', 'pixelsize', 'saturation',
                    'fliprot', 'header', 'formatdata',
                    'description', 'file_extension', 'offset']

        res = [self.img_params[k] for k in keys]

        if len(res) == 1:
            res = res[0]

        return res

    def load_image(self, idx: int, exist: bool = False) -> np.ndarray:
        """image of frame idx (int), array[x, y] (see get_image); used by preload_images_parallel"""
        print(f"Loading image {idx} in parallel")  # Debug line
        return self.get_image(idx, exist)

    def preload_images_parallel(self, indices: list, exist: bool = False) -> list:
        """list of images (2D arrays [x, y]) of the frames in indices (list of int), read with threads"""
        with ThreadPoolExecutor() as executor:
            images = list(executor.map(self.load_image, indices))
        return images

    def get_images_corr_batch(self, indices: list, exist: bool = False) -> list:
        """
        Load a batch of images in parallel and apply monitor-based correction.

        This method loads images for the specified indices, retrieves cached monitor
        coefficients, and applies a linear correction to each image to account for
        variations in monitor readings (e.g., beam intensity). The correction is of
        the form: `corrected_image = monitor[frame] * (image - offset) + offset`.

        Parameters
        ----------
        indices : list
            List of indices corresponding to the images to load and correct.
        exist : bool, optional
            Flag indicating whether the images already exist (default: False).
            Passed to `preload_images_parallel`.

        Returns
        -------
        list
            List of corrected images, one for each index in `indices`. Each image is
            corrected using the formula: `monitor[frame] * (img - self.img_offset) + self.img_offset`.

        Notes
        -----
        - Uses `preload_images_parallel` for parallel loading of images.
        - The monitor coefficients are assumed to be cached and retrieved via `get_monitor()`.
        - The correction preserves the offset (`self.img_offset`) while scaling the image
        by the monitor value for the corresponding frame.
        - This is useful for normalizing images against fluctuations in experimental
        conditions (e.g., beam intensity, detector sensitivity).
        """
        # Load all images in parallel
        images = self.preload_images_parallel(indices, exist)

        # Get the monitor coefficients (cached)
        monitor = self.get_monitor()

        # Apply the correction to each image
        corrected_images = [
            monitor[frame] * (img - self.img_offset) + self.img_offset
            for frame, img in zip(indices, images)
        ]

        return corrected_images
    
    def get_image(self, idx:int, exist:bool=False)->np.ndarray:
        """
        Retrieve an image by index, either from cache or by loading from disk.

        This method fetches an image for the given index, using a cached version if available.
        If the image is not cached, it loads the image from disk (or creates a zero-filled array
        if the image does not exist) and caches it for future use. The returned image is always
        transposed from the provided image read by `rmccd.readCCDimage`. So here first dimension is the pixel X axis and second dimension is the pixel Y axis in the Lauetools convention for laue pattern orientation.

        Parameters
        ----------
        idx : int
            Index of the image to retrieve. If `exist=True`, this is mapped to the actual frame
            index using `self.img_idx_use`.
        exist : bool, optional
            If True, `idx` is treated as an index into `self.img_idx_use` to resolve the actual
            frame index (default: False).

        Returns
        -------
        np.ndarray
            The image as a NumPy array, transposed. If the image does not exist, returns a
            zero-filled array with dimensions from `get_img_params(['framedim'])`.

        Notes
        -----
        - Uses `self._image_cache` to store and retrieve images for efficiency.
        - If the image file exists, it is loaded using `rmccd.readCCDimage` with the CCD type
        specified by `self.ccd_type`.
        - If the image does not exist, a zero-filled array is created with dimensions reversed
        (e.g., `[height, width]` becomes `[width, height]` after transposition).
        - The transposition is applied to match the expected image orientation.
        """

        if exist:
            frame = self.img_idx_use[idx]
            
        else:
            frame = idx
            
        if frame in self._image_cache:
            
            return self._image_cache[frame].transpose()
        else:
            
            fn = self.get_image_filedir(frame)
            if self.img_exist[frame]:
                img, _, _ = rmccd.readCCDimage(fn, self.ccd_type, verbose=False)
            else:
                img = np.zeros(self.get_img_params(['framedim'])[::-1])
            self._image_cache[frame] = img
           
            return img.transpose()

    def get_image_corr(self, idx: int, exist: bool = False) -> np.ndarray:
        """Image corrected by the monitor.

        Parameters
        ----------
        idx : int
            frame (or index in img_idx_use if exist is True).
        exist : bool

        Returns
        -------
        ndarray, shape (framedim[0], framedim[1]), [x, y]
            monitor_coeff[frame] * (image - img_offset) + img_offset (counts, pedestal kept)."""
        if exist:
            frame = self.img_idx_use[idx]
        else:
            frame = idx

        img = self.get_image(frame, exist)
        monitor = self.get_monitor()
        return monitor[frame] * (img - self.img_offset) + self.img_offset

    def get_image_corr_old(self, idx:int, exist=False)->np.ndarray:

        """former version of get_image_corr (no image cache), kept for comparison"""
        if exist:
            frame = self.img_idx_use[idx]
        else:
            frame = idx

        return self.get_monitor()[frame] * (self.get_image(frame) - self.img_offset) + self.img_offset

    def get_image_index(self, frame:int):

        """image index (int) in the file name of a frame (int): imageFirstIndex + frame"""
        return self.img_idx0 + frame

    def get_image_filedir(self, frame:int):

        """full path (str) of the image file of a frame (int)"""
        return os.path.join(self.img_folder, self.img_filenames[frame])

    def gen_image_filename(self, idx:int, relative=True, fullpath=True):

        """Image file name.

        idx: int, frame if relative is True, else image index of the file name. fullpath: True gives the path in
        the image folder. Returns str."""
        if relative:
            idx = self.img_idx0 + idx

        fn = rimg.sprintf_filename(self.img_pref, idx, self.img_params['file_extension'], self.img_nbdigits)

        if fullpath:
            fn = os.path.join(self.img_folder, fn)

        return fn

    def get_image_rect(self, i:int, xlim, ylim, xy:bool=True)->np.ndarray:
        """
        Return a single 2d array of small image pixel intensity data in the rectangle defined by xlim and ylim
        for image located at index 'i' in self.img_filenames

        If xy is True, transpose image

        If image is missing, return roi imagelet with no signal value (pedestal or offset)
        """
        fdir = self.img_folder

        if i >= self.number_images or not self.img_exist[i]:
            res = np.ones((ylim[1] - ylim[0] + 1, xlim[1] - xlim[0] + 1)) * self.img_offset
        else:
            res = rimg.read_image_rectangle(os.path.join(fdir, self.img_filenames[i]),
                                            xlim, ylim, CCDLabel=self.ccd_type)
        if xy:
            res = res.transpose()

        return np.array(res, dtype=float)

    def get_images_rect(self, xlim, ylim, xy=True):
        """return a list of 2d array of image data in the rectangle defined by xlim and ylim for all images
        
        if image is missing, return roi imagelet with no signal value (pedestal or offset)
        if xy is True, transpose image
        """
        return [self.get_image_rect(i, xlim, ylim, xy) for i in range(self.number_images)]

    def get_images_rect_corr(self, xlim, ylim, xy=True, verbose=0):
        """return 2d array of image data in the rectangle defined by xlim and ylim for all images and corrected by monitor value
        
        if image is missing, return roi imagelet with no signal value (pedestal or offset)
        if xy is True, transpose image
        """
        if verbose>0:
            print('In get_images_rect_corr()')
        return [corr * (self.get_image_rect(i, xlim, ylim, xy) - self.img_offset)
                + self.img_offset for i, corr in enumerate(self.get_monitor())]

    def get_image_roi(self, i:int, xcam:int, ycam:int, halfboxsize:Tuple, xy=True)->np.ndarray:
        """return single roi imagelet (small pixel intensity array) centered on xcam ycam for image located at index 'i' in self..img_filenames
        
        if image is missing, return roi imagelet with no signal value (pedestal or offset)
        if xy is True, transpose image
        """
        fdir = self.img_folder

        if self.img_exist[i]:

            res = rmccd.readrectangle_in_image(os.path.join(fdir, self.img_filenames[i]), xcam, ycam,
                                               halfboxsize[0], halfboxsize[1], CCDLabel=self.ccd_type, verbose=False)

        else:

            res = np.ones((2 * halfboxsize[1] + 1, 2 * halfboxsize[0] + 1)) * self.img_offset

        if xy:
            res = res.transpose()

        return np.array(res, dtype=float)

    def get_images_roi(self, xcam:int, ycam:int, halfboxsize:Tuple=(1, 1), xy=True)->List:

        """
        return a list of roi imagelets (small pixel intensity arrays) centered on xcam ycam for all images

        if image is missing, return roi imagelet with no signal value (pedestal or offset)
        if xy is True, transpose image

        Parameters:
        ----------
        xcam : int
            x coordinate of the ROI center
        ycam : int
            y coordinate of the ROI center
        halfboxsize : tuple
            half size of the box in pixels along x and y; default is (1, 1)
        xy : bool
            if True, transpose image; default is True

        Returns:
        -------
        list
            list of 2D arrays of intensity values
        """
        return [self.get_image_roi(i, xcam, ycam, halfboxsize, xy) for i in range(self.number_images)]

    def get_images_roi_corr(self, xcam:int, ycam:int, halfboxsize=(1, 1), xy=True)->List:

        """
        return a list of roi imagelets (small pixel intensity arrays) centered on xcam ycam 
        for all images and CORRECTED BY MONITOR VALUE

        if image is missing, return roi imagelet with no signal value (pedestal or offset)
        if xy is True, transpose image

        Parameters:
        ----------
        xcam : int
            x coordinate of the ROI center
        ycam : int
            y coordinate of the ROI center
        halfboxsize : tuple
            half size of the box in pixels along x and y; default is (1, 1)
        xy : bool
            if True, transpose image; default is True

        Returns:
        -------
        list
            list of 2D arrays of intensity values
        """
        return [corr * (self.get_image_roi(i, xcam, ycam, halfboxsize, xy) - self.img_offset)
                + self.img_offset for i, corr in enumerate(self.get_monitor())]

    def get_images_pixel(self, xcam:int, ycam:int, halfboxsize=(1, 1), fun:str='mean'):
        """return 1D array of scalar derived from a roi over all images
        
        fun='mean' : scalar by default is the pixel intensity mean value 
        """

        tmp = self.get_images_roi(xcam, ycam, halfboxsize)

        if fun == "median":
            return np.array(np.median(tmp, axis=(1, 2)), dtype=np.double)

        elif fun == "gmean":
            tmp = np.array(tmp, dtype=np.double)
            return np.exp(np.sum(np.log(tmp + 1), axis=(1, 2)) / np.size(tmp[0])) - 1

        else:  # mean by default in any case
            tmp = np.array(tmp, dtype=np.double)
            return np.mean(tmp, axis=(1, 2))

    def get_images_pixel_corr(self, xcam:int, ycam:int, halfboxsize=(1, 1), fun='mean'):

        """as get_images_pixel, corrected by the monitor: 1D array (number_images,) of counts, pedestal kept"""
        return self.get_monitor() * (self.get_images_pixel(xcam=xcam,
                                                           ycam=ycam,
                                                           halfboxsize=halfboxsize,
                                                           fun=fun) - self.img_offset) + self.img_offset

    def get_images_tophat(self, step:int=1, verbose=0):

        """Maximum over the frames 0, step, 2*step, ... of the monitor-corrected images.

        Returns
        -------
        ndarray, shape (framedim[0], framedim[1]), [x, y]
            pixel-wise maximum: every spot seen at any wire position (a 'top hat' image to find the spots)."""
        if verbose>0:
            print(f'In get_images_tophat with step={step}')

        img0 = self.get_image_corr(0)

        for i in range(0, self.number_images, step):
            img0 = np.maximum(img0, self.get_image_corr(i))

        if verbose>0:
            print(f'integrated image calculated')
        return img0

    def preload_all_images(self):
        """read all monitor-corrected images into self._all_images (dict frame -> 2D array [x, y]); memory: number_images full
        frames"""
        self._all_images = {}
        for i in range(self.number_images):
            self._all_images[i] = self.get_image_corr(i)

    def get_images_tophat_allimages(self, step: int = 1, verbose: int = 0):
        """as get_images_tophat, from the images kept in memory by preload_all_images"""
        if verbose > 0:
            print(f'In get_images_tophat with step={step}')
        if not hasattr(self, '_all_images'):
            self.preload_all_images()

        img0 = self._all_images[0]
        for i in range(0, self.number_images, step):
            img0 = np.maximum(img0, self._all_images[i])

        if verbose > 0:
            print(f'integrated image calculated')
        return img0

    def profile_get_images_tophat(self, step: int = 1, verbose: int = 0):
        """run get_images_tophat under cProfile, print the 20 most expensive calls, return its result"""
        pr = cProfile.Profile()
        pr.enable()

        # Run the function you want to profile
        result = self.get_images_tophat(step=step, verbose=verbose)

        pr.disable()

        # Print the profiling results
        s = StringIO()
        ps = pstats.Stats(pr, stream=s).sort_stats('cumulative')
        ps.print_stats(20)  # Print the top 20 functions by cumulative time
        print(s.getvalue())

        return result
    def get_images_tophat_threaded(self, step: int = 1, verbose: int = 0):
        """as get_images_tophat, images read with threads (all selected frames kept in memory)"""
        if verbose > 0:
            print(f'In get_images_tophat with step={step}')

        def load_image(i):
            return self.get_image_corr(i * step)

        with ThreadPoolExecutor() as executor:
            images = list(executor.map(load_image, range(0, self.number_images, step)))

        img0 = np.maximum.reduce(images)

        if verbose > 0:
            print(f'integrated image calculated')
        return img0

    def check_images_missing(self, verbose:bool=True):
        """set self.img_exist 1D array of existing images indices"""

        self.img_exist = []

        for i in range(self.number_images):

            self.img_exist.append(os.path.isfile(self.gen_image_filename(i)))

            if verbose and not self.img_exist[-1]:
                self.print_msg("Frame {}/{} is missing! ({})",
                               fmt=(i + 1, self.number_images, self.gen_image_filename(i)),
                               mode="W")

        self.img_idx_use = np.nonzero(self.img_exist)[0]

        self.img_exist = np.array(self.img_exist, dtype=np.bool_)

    def clip_bbox(self, xy, hbs:Tuple[int]):

        """Box of half size hbs = (hx, hy) pixels around xy = (x, y), clipped to the detector.

        Returns
        -------
        xmin, xmax, ymin, ymax : int
            slice limits (max excluded) on the axes of an image array [x, y]."""
        x, y = int(xy[0]), int(xy[1])
        hx, hy = hbs

        xmin = max(x - hx, 0)
        xmax = min(x + hx + 1, self.get_img_params(['framedim'])[0])
        ymin = max(y - hy, 0)
        ymax = min(y + hy + 1, self.get_img_params(['framedim'])[1])

        return xmin, xmax, ymin, ymax

    # Methods to manipulate the monitor
    def load_monitor(self):

        """Compute the monitor according to self.monitor (None: ones; 'spec': counter of the scan file;
        'detector': mean intensity in monitorROI) and the correction coefficients (update_img_corrcoeff)."""
        if self.monitor is None:
            self.print_msg("   no correction.")
            self.set_monitor_none()

        elif self.monitor == "spec":
            self.print_msg("   from spec counter.")
            self.set_monitor_spec()

        elif self.monitor == "detector":
            self.print_msg("   estimated from detector.")
            self.set_monitor_dtt()

        else:
            self.print_msg("Unknown monitor argument... using None instead.", mode="W")
            self.set_monitor_none()

        self.update_img_corrcoeff()

        self.monitor_ready = True

    def get_monitor(self):

        """correction coefficients of the frames (1D array, length number_images): image intensities above the
        pedestal are multiplied by them; computed at the first call"""
        if not self.monitor_ready:
            self.load_monitor()

        return self.monitor_corrcoeff

    def set_monitor_none(self):

        """no monitor: monitor_val = ones (1D array, length number_images)"""
        self.monitor_val = np.ones(self.number_images)

    def set_monitor_spec(self):

        """monitor_val from the scan file counter: counts / exposure (s) - monitor_offset (1D array, length number_images)"""
        expo = self.spec_expo if self.spec_expo > 0 else 1.0

        self.monitor_val = np.array(self.spec_monitor, dtype=np.double) / expo - self.monitor_offset

    def set_monitor_dtt(self):
        """set self.monitor_val"""

        xcam, ycam, sx, sy = self.monitor_roi

        sx, sy = max(sx, 0), max(sy, 0)

        self.monitor_val = self.get_images_pixel(xcam, ycam, (sx, sy), "mean") - self.img_offset

    def set_monitor_offset(self, value):

        """set the monitor offset (float, counts per second) and update the correction coefficients"""
        self.monitor_offset = value

        self.update_img_corrcoeff()

    def update_img_corrcoeff(self):
        """set self.monitor_corrcoeff"""

        self.monitor_corrcoeff = np.divide(np.mean(self.monitor_val[self.img_idx_use] + 1E-6),
                                           (self.monitor_val + 1E-6))

    def fit_monitor_offset(self, nb_iter:int=10, setvalue:bool=False, plot:bool=False):

        """Fit the monitor offset so that the monitor follows the mean detector intensity.

        Parameters
        ----------
        nb_iter : int
            iterations of calibration.fit_monitor_offset.
        setvalue : bool
            if True and the fit succeeds, use the fitted offset.
        plot : bool
            plot the detector intensity and the monitor.

        Returns
        -------
        offset : float
            fitted monitor offset (same unit as the counter values).
        success : bool"""
        if not self.monitor_ready:
            self.load_monitor()

        # monitor profile
        mspec = self.spec_monitor

        # total intensity measured on detector
        xcam, ycam, sx, sy = self.monitor_roi

        if (sx < 0) or (sy < 0):

            img_exp = np.zeros(self.number_images)

            for i in range(self.number_images):
                img = self.get_image(i)

                img_exp[i] = np.mean(img[img > 0].flat)

        else:
            img_exp = self.get_images_pixel(xcam, ycam, (sx, sy), "mean") - self.img_offset

        img_dat = img_exp / img_exp.mean()

        # fit Mspec to Idat with offset as variable
        result, success = calib.fit_monitor_offset(mspec, img_dat, nb_iter)

        if setvalue:
            if success:
                self.set_monitor_offset(result)

        if plot:
            fig = mplp.figure()

            ax1 = fig.add_subplot(111)

            ax1.plot(img_exp, 'b')

            ax1.set_ylabel('Average intensity', color='b', fontsize=14)

            ax1.tick_params('y', colors='b')

            ax2 = ax1.twinx()

            ax2.plot(mspec, 'r')

            coeff = (mspec.mean() - result) / img_exp.mean()

            ax2.set_ylim(np.array(ax1.get_ylim()) * coeff + result)

            ax2.set_ylabel('Monitor', color='r', fontsize=14)

            ax2.tick_params('y', colors='r')

            ax1.set_xlabel('Image index', fontsize=14)

            fig.suptitle('Fit of the monitor offset', fontsize=16)

            mplp.show(True)

        return result, success

    # Methods to get scan profiles
    def get_profile_pixel_full(self, xycam:Iterable[int], halfboxsize:Tuple):

        """Monitor-corrected intensity profile of one pixel over the whole scan.

        xycam: (x, y) pixel; halfboxsize: (hx, hy), mean over the box (2*hx+1) x (2*hy+1).

        Returns
        -------
        intensity : ndarray, shape (n_used,)
            counts above the pedestal, for the frames whose image exists (img_idx_use).
        positions : ndarray, shape (n_used,)
            wire motor positions (mm) of these frames."""
        img = self.get_images_pixel_corr(xycam[0], xycam[1], halfboxsize) - self.img_offset

        return img[self.img_idx_use], self.wire_position[self.img_idx_use]

    def get_profile_pixel_centred(self, wire, xycam:Iterable[int], halfboxsize:Tuple, span=3):

        """As get_profile_pixel_full, restricted to the wire positions around the shadow of wire ``wire`` (int)
        on the pixel: from (first tangent - span * R) to (last tangent + span * R). Returns (intensity, positions),
        1D arrays."""
        img, pw = self.get_profile_pixel_full(xycam, halfboxsize)

        p0 = self.calc_wire_intersect_ray(wire, *xycam)

        pinf = np.min(p0) - span * self.get_wire_params(wire, ['R']),
        psup = np.max(p0) + span * self.get_wire_params(wire, ['R'])

        idx = np.logical_and(pw >= pinf, pw <= psup)

        return img[idx], pw[idx]

    def get_profile_manypixels_full(self, xycam, halfboxsize):
        """
        Compute pixel intensity profiles for multiple wire positions across all images in parallel.

        This method extracts intensity values for each wire position for all pixels located in `xycam` from every image in the scan,
        using parallel processing for efficiency. The results are organized into a 2D array of intensities
        and a corresponding array of wire positions, both indexed by `self.img_idx_use`.

        Parameters
        ----------
        xycam : array-like
            List or array of pixels 2D positions for which to extract intensity values.
        halfboxsize : int or float
            Half the size of the box (in pixels) around each camera position from which to extract pixel values.
            Used by `extract_pixels_for_image`.

        Returns
        -------
        tuple of numpy.ndarray
            - **I**: 2D array of shape `(number of pixels, number images used)` containing the extracted pixel intensities.
            
            - **pw**: 2D array of shape `(number of pixels, number images used)` containing the wire positions.
            
        Notes
        -----
        - Uses `multiprocessing.Pool.starmap` to parallelize the extraction of pixel values across images.
        - The worker function `extract_pixels_for_image` is called with arguments `(i, xycam, halfboxsize, self)` for each image index `i`.
        - The returned arrays `I` and `pw` are filtered to only include indices specified in `self.img_idx_use`.
        - This method is optimized for performance when processing large numbers of images.
        """
        pw = np.array([np.array(self.wire_position) for _ in xycam])

        # Prepare arguments for the worker function
        args = [(i, xycam, halfboxsize, self) for i in range(self.number_images)]

        # Use multiprocessing.Pool.starmap to process images in parallel
        with Pool() as pool:
            results = pool.starmap(extract_pixels_for_image, args)

        # Organize results: results is a list of (idx, pixel_values) tuples
        I = np.zeros((len(xycam), self.number_images))
        for idx, pixel_values in results:
            for k in range(len(xycam)):
                I[k, idx] = pixel_values[k]

        return I[:, np.array(self.img_idx_use)], pw[:, np.array(self.img_idx_use)]

    def get_profile_manypixels_full_old(self, xycam, halfboxsize):

        """former version of get_profile_manypixels_full (sequential): returns I, pw, arrays of shape
        (n_pixels, n_used)"""
        pw = np.array([np.array(self.wire_position) for _ in xycam])

        # Initialize the output array
        I = np.zeros((len(xycam), self.number_images, 2*halfboxsize[0]+1, 2*halfboxsize[1]+1))

        # prepare region indices
        xlims, ylims = [], []

        for xy in xycam:

            xmin, xmax, ymin, ymax = self.clip_bbox(xy, halfboxsize)

            xlims.append([xmin, xmax])
            ylims.append([ymin, ymax])

        # OLD WAY # extract profiles
        # for i in range(self.number_images):

        #     img = self.get_image_corr(i) #self.get_monitor()[i] *( - self.img_offset) + self.img_offset

        #     for k in range(len(xycam)):
        #         I[k, i, :, :] = img[xlims[k][0]:xlims[k][1], ylims[k][0]:ylims[k][1]]

        # Get all corrected images in a batch
        indices = list(range(self.number_images))
        corrected_images = self.get_images_corr_batch(indices, exist=False)

        # Extract profiles from the batch of corrected images
        for i, img in enumerate(corrected_images):
            for k in range(len(xycam)):
                I[k, i, :, :] = img[xlims[k][0]:xlims[k][1], ylims[k][0]:ylims[k][1]]

        I = np.mean(I, axis=(2, 3))

        return I[:, np.array(self.img_idx_use)], pw[:, np.array(self.img_idx_use)]

    def get_profile_manypixels_centred(self, wire, xycam, halfboxsize, span=3, verbose=0):

        """
        Return the intensity profile at xycam pixels position as a function of the position of all the wires 

        Parameters
        ----------
        wire : int or list of int
            The index of the wire(s)
        xycam : iterable of tuples
            The coordinates of the detector pixels 
        halfboxsize : tuple
            The half-size of the box
        span : int, optional
            The span of the wire to consider, in pixels. Default is 3

        Returns
        -------
        I : list of 1D arrays
            The intensity profile of the wire(s)
        pw : list of 1D arrays
            The position of the wire(s)
        Note: len(I) = len(pw) = number of wires in input wire (which is a list!)
        """
        I_full, pw_full = self.get_profile_manypixels_full(xycam, halfboxsize)

        I, pw = [], []
        
        if verbose>0:
            print('nb of wires: ',len(wire))
        for i, wire_id in enumerate(wire):
            if verbose>1:
                print('wire ... ',wire_id, type(wire_id))

            p0 = self.calc_wire_intersect_ray(wire_id, *xycam[i])

            pinf = np.min(p0) - span * self.get_wire_params(wire_id, ['R']),
            psup = np.max(p0) + span * self.get_wire_params(wire_id, ['R'])

            idx = np.logical_and(pw_full[i] >= pinf, pw_full[i] <= psup)

            I.append(I_full[i, idx])
            pw.append(pw_full[i, idx])

        return I, pw


    def calc_wires_range_scan(self, ysrc=0, wire=None, span="outer"):
        """
        Calculate the range of wire positions for a daxm scan.

        For each wire in the provided list (or `self.wire` if None), computes the range of
        positions (e.g., start and end points) where the wire intersects the scattered beam path from source at `ysrc` to detector (for a given pixel? or set of pixels?).
        This is useful for determining the valid depth range in which we can perform reconstruction of scattering intensity.

        Parameters
        ----------
        ysrc : float, optional
            Depth position (along the beam direction) where the wire range is calculated.
            Default is 0.
        wire : list of CircularWire or CircularWire, optional
            List of wire objects to compute ranges for. If None, uses `self.wire`.
            Default is None.
        span : str, optional
            Specifies the span of the wire to consider for the range calculation.
            Options:
            - "outer": Uses the outermost edges of the wire (default).
            - Other values depend on the implementation of `calc_wire_range_scan`.

        Returns
        -------
        list of tuple or list of list
            A list where each element is the range (e.g., [start, end]) of the corresponding wire
            at depth `ysrc`. The format of each range depends on the output of
            `calc_wire_range_scan`.

        Examples
        --------
        >>> # Assuming self.wire is a list of CircularWire objects
        >>> ranges = obj.calc_wires_range_scan(ysrc=5.0, span="outer")
        >>> # ranges is a list of [start, end] for each wire at ysrc=5.0

        Notes
        -----
        - This method delegates the actual range calculation to `calc_wire_range_scan` for each wire.
        - If `wire` is a single `CircularWire` object (not a list), it will be treated as a list with one element.
        - The output format depends on the implementation of `calc_wire_range_scan`.
        """

        if wire is None:
            wire = self.wire

        return [self.calc_wire_range_scan(w, ysrc, span) for i, w in enumerate(wire)]

    def calc_wire_range_scan(self, wire=0, ysrc=0, span='outer'):

        """Range of detector rows covered by the shadow of a wire during the scan, at the central column.

        Parameters
        ----------
        wire : int or CircularWire
        ysrc : float
            depth of the source along the beam (mm).
        span : str
            'outer': rows shadowed at some time of the scan; 'inner': rows shadowed by the whole wire
            (both tangents) at some time.

        Returns
        -------
        y0, y1 : float
            Ycam limits (pixels)."""
        if isinstance(wire, int):
            wire = self.wire[wire]

        xcam = self.get_img_params(['framedim'])[0] / 2

        ycam = range(0, self.get_img_params(['framedim'])[1], 10)

        pw = [self.calc_wire_intersect_ray(wire, xcam, y, ysrc=ysrc) for y in ycam]

        pf, pb = [t[1] for t in pw], [t[2] for t in pw]

        p0 = self.wire_position[0]
        p1 = self.wire_position[-1]
        p0, p1 = min(p0, p1), max(p0, p1)

        args = {'fill_value': (ycam[0], ycam[-1]),
                'bounds_error': False}
        if span == 'inner':
            y0 = spi.interp1d(pf, ycam, **args)(p0)
            y1 = spi.interp1d(pb, ycam, **args)(p1)
        else:
            y0 = spi.interp1d(pb, ycam, **args)(p0)
            y1 = spi.interp1d(pf, ycam, **args)(p1)

        return y0, y1

    def calc_wire_range_scan_int(self, wire=0, ysrc=0):

        """calc_wire_range_scan with span='inner'"""
        return self.calc_wire_range_scan(wire, ysrc, span='inner')

    def calc_wire_range_scan_ext(self, wire=0, ysrc=0):

        """calc_wire_range_scan with span='outer'"""
        return self.calc_wire_range_scan(wire, ysrc, span='outer')

    def calc_wires_range_shadow(self, frame, ysrc=0, xcam=None):

        """
        For a given image frame of the scan, calculate the ycam limits for all wires of the scan, i.e. the limits of the shadow made by each wire during the travel of the scan.
        :param frame: int, index of the image frame (starting from 1)
        :param ysrc: float, depth of the source
        :param xcam: float, x-coordinate at which the ycam limits are calculated
        :return: list of (ya, yb, yf) coordinates for each wire
        """
        return [self.calc_wire_range_shadow(i, frame, ysrc, xcam) for i in range(self.wire_qty)]

    def calc_wire_range_shadow(self, wire, frame, ysrc=0, xcam=None):
        """
        For a given single wire, calculate the ycam pixel coordinates of the limits at a given position `xcam` and depth `ysrc` of the shadow made by the wire during the travel of the scan at a given frame.

        :param wire: int, index of the wire (starting from 0)
        :param frame: int, index of the image frame (starting from 1)
        :param ysrc: float, depth of the source
        :param xcam: float, x-coordinate at which the ycam limits are calculated. If None, set to the middle of the detector (default is None)
        :return: tuple of (ya, yb, yf) pixel Ycam coordinates, where ya is the y-coordinate of the intersection of the wire axis with the detector plane, yb is the y-coordinate of the intersection of the wire tangent (back) with the detector plane, and yf is the y-coordinate of the intersection of the wire tangent (front) with the detector plane
        """
        if xcam is None:
            xcam = self.get_img_params(['framedim'])[0] / 2

        ycam_list = range(0, self.get_img_params(['framedim'])[1], 10)

        pw = [self.calc_wire_intersect_ray(wire, xcam, y, ysrc=ysrc) for y in ycam_list]

        pa, pf, pb = [t[0] for t in pw], [t[1] for t in pw], [t[2] for t in pw]

        p0 = self.wire_position[frame]

        args = {'fill_value': (ycam_list[0], ycam_list[-1]),
                'bounds_error': False}

        ya = spi.interp1d(pa, ycam_list, **args)(p0)
        yb = spi.interp1d(pb, ycam_list, **args)(p0)
        yf = spi.interp1d(pf, ycam_list, **args)(p0)

        return ya, yb, yf

    def calc_wires_position(self, frame, offset=0):

        """list (one per wire) of the coordinates (x, y, z) (mm) of the wire axis reference point at frame (int);
        offset (mm) is added to the motor position"""
        return [self.calc_wire_position(i_w, frame, offset) for i_w in range(self.wire_qty)]

    def calc_wire_position(self, i_wire:int, frame:int, offset=0):

        """coordinates (x, y, z) (floats, mm) of the axis reference point of wire i_wire (int) at frame (int),
        motor position + offset (mm)"""
        return self.wire[i_wire].calc_position(self.wire_position[frame] + offset)

    def calc_wire_intersect_ray(self, wire, xcam:int, ycam:int, ysrc=0):
        """For a given pixel at xcam, ycam (point pcam), and given a depth under the surface along the beam (ysrc in mm), defining a pt source,
        
        Return 3 wires positions (in mm) corresponding to :
        [0] wire alignement with pt source
        [1] wire first (front) tangent contact with ray going from pt source to pixel pcam
        [1] wire last (back) tangent contact with ray going from pt source to pixel pcam"""
        # print('wire', wire)
        # print('xcam',xcam)
        # print('ycam',ycam)
        # print('ysrc',ysrc)

        if isinstance(wire, (int, np.int32, np.int64)):
            thewire = self.wire[wire]
        else:
            thewire = wire

        # 3D pt lying on X-ray detector plane
        pcam = geom.transf_pix_to_coo(self.get_ccd_params(), xcam, ycam)

        pf, pb = thewire.intersect_ray_fronts(ysrc, pcam)
        pa = thewire.intersect_ray_axis(ysrc, pcam)

        return pa, pf, pb

    # Methods to print and plot
    def print_msg(self, msg, fmt=None, mode='I'):
        """Print '[scan] ' + msg if verbose; fmt: tuple of values for msg.format; mode 'F' raises ScanError instead"""
        if self.verbose:

            if type == 'F':
                pref = ''
            elif type == 'E':
                pref = 'Error: '
            elif type == 'W':
                pref = 'Warning: '
            else:
                pref = ''

            if fmt is not None:
                msg = msg.format(*fmt)

            msg = "[scan] " + pref + msg

            if mode == 'F':
                raise ScanError(msg)

            else:
                print(msg)

    def plot_image(self, idx, img=None):
        """matplotlib figure of an image (frame idx, or the 2D array img [x, y]); colour scale from the
        pedestal to mean + 4 std of the first image"""
        print('in plot_image in point.py')
        if img is None:
            img = self.get_image(idx)

        img0 = self.get_image(0)

        c1 = int(np.mean(img0, axis=(0, 1))) + 4 * int(np.std(img0, axis=(0, 1)))
        c0, c1 = self.img_offset, int(c1)

        fig = mplp.figure()

        mplp.imshow(img.transpose(), origin='upper')

        # mplp.xlim([0, self.get_img_params(['framedim'])[0]])
        # mplp.ylim([0, self.get_img_params(['framedim'])[1]])

        mplp.xlabel("Xcam")
        mplp.ylabel("Ycam")

        mplp.clim(c0, c1)

        return fig

    def plot_monitor(self, fig=None, fontsize=14):

        """plot the monitor values and the correction coefficients - 1 versus image index (in fig, or a new figure)"""
        if not self.monitor_ready:
            self.load_monitor()

        if fig is None:
            fig = mplp.figure()

        ax1 = fig.add_subplot(121)

        ax1.plot(self.img_idx_use, self.monitor_val[self.img_idx_use])

        ax1.set_xlabel("Image index", fontsize=fontsize)

        ax1.set_ylabel("Monitor (from %s)" % self.monitor, fontsize=fontsize)

        ax2 = fig.add_subplot(122)

        ax2.plot(self.img_idx_use, self.monitor_corrcoeff[self.img_idx_use] - 1.)

        ax2.plot(ax2.get_xlim(), [0, 0], 'k-.')

        ax2.set_xlabel("Image index", fontsize=fontsize)

        ax2.set_ylabel("Intensity correction factor - 1", fontsize=fontsize)

        fig.suptitle('Selected monitor and resulting correction', fontsize=fontsize + 2)

        fig.tight_layout()

        fig.show(True)

    def plot_monitor_corrected(self, fig=None, fontsize:int=14):

        """plot raw and corrected intensity profiles of 9 pixels (x, y in 500, 1000, 1500) versus image index"""
        if not self.monitor_ready:
            self.load_monitor()

        if fig is None:
            fig = mplp.figure()

        xs = [500, 1000, 1500]
        ys = [500, 1000, 1500]

        ylim = 1
        ax = []
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                k = 1 + i + len(xs) * j
                ax.append(fig.add_subplot(len(ys), len(xs), k))
                prof_raw = self.get_images_pixel(x, y, (5, 0))
                prof_cor = self.get_images_pixel_corr(x, y, (5, 0))
                ax[-1].plot(self.img_idx_use, prof_raw[self.img_idx_use], 'kx')
                ax[-1].plot(self.img_idx_use, prof_cor[self.img_idx_use], 'r')
                ax[-1].set_xlabel("Image index", fontsize=fontsize)
                ax[-1].set_ylabel("Intensity", fontsize=fontsize)
                ax[-1].set_title("X={}, Y={}".format(x, y), fontsize=fontsize)
                ylim = max(ylim, ax[-1].get_ylim()[1])

        print('ax : ', ax)
        for a in ax:
            a.set_ylim(self.img_offset, ylim)

        ax[len(ax) / 2].legend(["raw profile", "corrected profile"], loc=0)

        fig.suptitle('Raw and corrected intensity profiles', fontsize=fontsize + 2)

        fig.tight_layout()

        fig.show(True)


class PointScan(StaticPointScan):
    """Editable scan class"""
    def __init__(self, inp, verbose=True):

        StaticPointScan.__init__(self, inp, verbose)

    # Methods to safely and cleanly modify the scan
    def update(self, scan_dict, part:str):
        """update dict of PointScan"""

        if part in ("setup", "all"):
            self.update_setup(scan_dict)

        if part in ("wire", "all"):
            self.update_wire(scan_dict)

        if part in ("spec", "all"):
            self.update_spec(scan_dict)

        if part in ("data", "all"):
            self.update_data(scan_dict)

        if part in ("mon", "all"):
            self.update_mon(scan_dict)

    def update_setup(self, scan_dict:Dict):

        """update 'CCDType' and 'detCalib' from scan_dict (dict) and reload the detector and the images"""
        self.update_input(scan_dict, ['CCDType', 'detCalib'])

        self.init_detector()
        self.init_data()

    def update_wire(self, scan_dict:Dict):

        """update 'wire' and 'wireTrajAngle' (degrees) from scan_dict (dict) and rebuild the wires"""
        self.update_input(scan_dict, ['wire', 'wireTrajAngle'])

        self.init_wire()

    def update_spec(self, scan_dict:Dict):

        """update the scan file keys ('specFile', 'scanNumber', 'scanCmd', 'filetype', 'hdf5scanId') from
        scan_dict (dict), then reload scan, images and monitor"""
        self.update_input(scan_dict, ['specFile', 'scanNumber', 'scanCmd', 'filetype', 'hdf5scanId'])

        self.init_spec()
        self.init_data()
        self.init_mon()

    def update_data(self, scan_dict:Dict):

        """update the image keys ('imageFolder', 'imagePrefix', 'imageFirstIndex', 'imageDigits') from
        scan_dict (dict), then reload images and monitor"""
        self.update_input(scan_dict, ['imageFolder', 'imagePrefix', 'imageFirstIndex', 'imageDigits'])

        self.init_data()
        self.init_mon()

    def update_mon(self, scan_dict):

        """update the monitor keys ('monitor', 'monitorROI', 'monitorOffset', 'imageOffset') from scan_dict (dict)"""
        self.update_input(scan_dict, ['monitor', 'monitorROI', 'monitorOffset', 'imageOffset'])

        self.init_mon()

    def update_input(self, scan_dict:Dict, keys=None):

        """copy the keys (list of str; all if None) of scan_dict (dict) into self.input"""
        if keys is None:

            self.input.update(scan_dict)

        else:
            for key in keys:

                self.input[key] = scan_dict[key]

    # overloaded functions
    def goto_centre(self):
        """nothing for a single point (LineScan and MeshScan move to the central point)"""
        pass

    # Methods to load from file and save to file
    def load(self, fname, directory=""):

        """read a .scan file (json; fname str, in directory) and update everything; returns the dict read"""
        self.print_msg("Loading scan from: {}", fmt=fname)

        dat = load_scan_dict(fname, directory)

        self.update(dat, "all")

        return dat

    def save(self, fname, directory=""):

        """write the scan (to_dict()) to a .scan file (json; fname str, in directory)"""
        self.print_msg("Saving scan to: {}", fmt=fname)

        dat = self.to_dict()

        save_scan_dict(dat, fname, directory)

    def to_dict(self, part="all"):

        """Scan as a dict, the format of the .scan files.

        part: 'setup', 'wire', 'spec', 'data', 'mon' or 'all' (keys of new_scan_dict, plus 'localhdf5file',
        'fullcommand', 'scantype', 'filetype'). Wire angle in degrees."""
        dict_res = {'type':"point"}

        if part in ("setup", "all"):
            dict_setup = {'CCDType': self.ccd_type,
                          'detCalib': self.det_calib}
            dict_res.update(dict_setup)

        if part in ("wire", "all"):
            dict_wire = {'wire': self.wire_ini,
                         'wireTrajAngle': self.get_wire_traj_angle_deg()}
            dict_res.update(dict_wire)

        if part in ("spec", "all"):
            dict_spec = {'specFile': self.spec_file,
                        'localhdf5file': self.localhdf5file,
                         'scanNumber': self.spec_scan_num,
                         'hdf5scanId': self.hdf5scanId,
                         'scanCmd': self.scan_cmd,
                         'fullcommand': self.scan_fullcommand,
                         'scantype': self.scantype,
                         'filetype': self.filetype}
            dict_res.update(dict_spec)

        if part in ("data", "all"):
            dict_dat = {'imageFolder': self.img_folder,
                        'imagePrefix': self.img_pref,
                        'imageFirstIndex': self.img_idx0,
                        'imageDigits': self.img_nbdigits,
                        'imageOffset': self.img_offset,
                        'size': 0,
                        'skipFrame': 0,
                        'lineSubFolder': False}
            dict_res.update(dict_dat)

        if part in ("mon", "all"):
            dict_mon = {'monitor': self.monitor,
                        'monitorROI': self.monitor_roi,
                        'monitorOffset': self.monitor_offset,
                        'imageOffset': self.img_offset}
            dict_res.update(dict_mon)

        return dict_res

def extract_pixels_for_image(idx, xycam, halfboxsize, self_ref):

    # Load the image
    """Worker of get_profile_manypixels_full (multiprocessing).

    Parameters
    ----------
    idx : int
        frame.
    xycam : sequence of (x, y)
        pixels, length n_pixels.
    halfboxsize : (hx, hy)
        box half sizes (pixels).
    self_ref : StaticPointScan

    Returns
    -------
    idx : int
    values : list of float, length n_pixels
        mean monitor-corrected intensity in the box of each pixel."""
    img = self_ref.get_image_corr(idx)

    # Prepare region indices for all xycam positions
    xlims, ylims = [], []
    for xy in xycam:
        xmin, xmax, ymin, ymax = self_ref.clip_bbox(xy, halfboxsize)
        xlims.append([xmin, xmax])
        ylims.append([ymin, ymax])

    # Extract pixel values for all xycam positions
    pixel_values = []
    for k in range(len(xycam)):
        pixels = img[xlims[k][0]:xlims[k][1], ylims[k][0]:ylims[k][1]]
        pixel_values.append(np.mean(pixels))

    return idx, pixel_values

# End of scan module.
if __name__ == "__main__":

    # save_scan_dict(new_scan_dict(), "example.wscan")

    #s = SimScan("example.wscan")

    #s.get_image(0)

    pass
