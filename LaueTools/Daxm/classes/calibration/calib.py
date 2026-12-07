#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Wire calibration of DAXM: factory (new_calib) and CalibManager, which gives wire parameters of a
calibration file for another sample position."""
__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'


import os
import json

import math
import numpy as np

from LaueTools.Daxm.classes.wire import CircularWire

from LaueTools.Daxm.classes.calibration.diffraction import CalibDiff
from LaueTools.Daxm.classes.calibration.fluorescence import CalibFluo


def new_calib(scan, sample, kind="fluo", verbose=True):

    """Calibration object.

    scan, sample: see generic.Calib. kind: 'fluo' (or any prefix of 'fluorescence') gives a CalibFluo, a
    prefix of 'diffraction' a CalibDiff; other values return None."""
    calib = None

    if "fluorescence".startswith(kind):

        calib = CalibFluo(scan, sample, verbose)

    elif "diffraction".startswith(kind):

        calib = CalibDiff(scan, sample, verbose)

    else:
        # TODO : choose kind from sample
        pass

    return calib


class CalibManager:
    # Constructors
    """Wire parameters of a calibration file, corrected for the sample height.

    Parameters
    ----------
    filename : str
        json file {'traj': {'u1', 'u2'}, 'wires': [{R, h, p0, f1, f2, ...}, ...]}, angles in degrees.
    yref : float
        sample position (mm) at which the calibration was made.
    directory : str"""
    def __init__(self, filename, yref, directory=""):

        self.wires_dict = []

        self.yref = float(yref)

        self.load_calib(filename, directory)

    # Getters
    def get_wires_dict(self, y=None):

        """List (one per wire) of dicts of parameters (mm, radians) at sample position y (float, mm; default
        yref): h is shifted by (yref - y) * sin(40 deg) (40 deg: sample surface inclination)."""
        if y is None:
            y = self.yref
        else:
            y = float(y)

        tmp_dict = [dict(wdict) for wdict in self.wires_dict]

        for i in range(len(tmp_dict)):

            for key in ['R', 'h', 'p0', 'u1', 'u2', 'f1', 'f2']:
                tmp_dict[i][key] = float(tmp_dict[i][key])

            tmp_dict[i]['h'] = float(tmp_dict[i]['h'] + (self.yref - y) * np.sin(np.deg2rad(40.)))

        return tmp_dict

    def get_wires(self, y=None):

        """list of CircularWire at sample position y (mm), see get_wires_dict"""
        return [CircularWire(**wdict) for wdict in self.get_wires_dict(y)]

    # Setters
    def set_yref(self, yref):
        """set the reference sample position yref (float, mm)"""
        self.yref = float(yref)

    # File IO
    def load_calib(self, filename, directory=""):

        # load wires from json file
        """read the calibration json file (filename, directory: str); angles converted to radians"""
        fn = os.path.join(directory, filename)

        with open(fn, 'r') as pfile:
            tmp = json.load(pfile)

        traj_dict, wires_dict = tmp['traj'], tmp['wires']

        traj_dict['u1'] = math.radians(traj_dict['u1'])
        traj_dict['u2'] = math.radians(traj_dict['u2'])

        for i in range(len(wires_dict)):
            wires_dict[i]['f1'] = math.radians(wires_dict[i]['f1'])
            wires_dict[i]['f2'] = math.radians(wires_dict[i]['f2'])

        for i in range(len(wires_dict)):
            wires_dict[i].update(traj_dict)

        self.wires_dict = wires_dict


# Test
if __name__ == '__main__':

    testfile = "/home/user/my_project/calibration/calibtest.calib"

    CM = CalibManager(testfile, 0.)

    for d in CM.get_wires_dict():
        print(d)

    for d in CM.get_wires_dict(0.010):
        print(d)
