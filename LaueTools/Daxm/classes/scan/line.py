#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Line of DAXM wire scans (a 1D map of sample points, one wire scan per point): LineScan."""
__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'


from LaueTools.Daxm.utils.num import is_within

from LaueTools.Daxm.classes.scan.point import PointScan, save_scan_dict, load_scan_dict


class LineScan(PointScan):

    """Wire scans of a line of sample points. Extra input keys: 'size' (int, number of points) and
    'skipFrame' (int). The current point (index ix, 0 ... size-1) is selected with goto(); the PointScan
    methods then act on its images."""
    def __init__(self, inp, verbose=True):
        PointScan.__init__(self, inp, verbose)

        self.ix = 0
        self.size = 1
        self.skip = 0

        self.init_line()

    def init_line(self, pos=None):

        """read 'size' and 'skipFrame' from self.input and go to point pos (int, optional)"""
        self.size = self.input['size']
        self.skip = self.input['skipFrame']
        self.ix = min(self.ix, self.size-1)

        self.goto(pos)

    # Getters
    def get_type(self):
        """'line'"""
        return "line"

    def get_current(self):
        """index (int) of the current point of the line"""
        return self.ix

    def get_size(self):
        """number of points (int) of the line"""
        return self.size

    # Methods to safely and cleanly modify the scan
    def update(self, scan_dict, part):

        """update part of the scan from scan_dict (dict; part as PointScan.update, or 'line'), keeping the current point"""
        pos = self.get_current()

        self.goto(0)

        PointScan.update(self, scan_dict, part)

        if part in ("data", "line", "all"):
            self.update_line(scan_dict)

        self.goto(pos)

    def update_line(self, scan_dict):

        """update 'size' and 'skipFrame' from scan_dict (dict)"""
        self.update_input(scan_dict, ['size', 'skipFrame'])

        self.init_line()

    # Methods to navigate through scan serie
    def goto(self, ix=None):
        """? need to add  argument to addscan0001  ???"""

        if ix is None:
            ix = self.ix

        if is_within(ix, 0, self.size):

            idx0 = self.img_idx0 + (ix - self.ix) * (self.number_images + self.skip)

            scan_dict = {'imageFolder': self.img_folder,
                         'imagePrefix': self.img_pref,
                         'imageFirstIndex': idx0,
                         'imageDigits': self.img_nbdigits}

            PointScan.update(self, scan_dict, part="data")

            self.ix = ix
        else:
            self.print_msg("Reached line limit...", mode="W")

    def goto_centre(self):
        """go to the central point of the line"""
        self.goto(int(self.size)/2)

    def next(self, count=1):
        """go count (int) points forward"""
        self.goto(self.ix + count)

    def previous(self, count=1):
        """go count (int) points backward"""
        self.goto(self.ix - count)

    # Methods to load from file and save to file
    def save(self, filename, directory=""):

        """write the scan to a .scan file (json): filename (str) in directory (str)"""
        save_scan_dict(self.to_dict(), filename, directory)

    def load(self, filename, directory=""):

        """read a .scan file (json): filename (str) in directory (str), and update everything"""
        scan_dict = load_scan_dict(filename, directory)

        self.update(scan_dict, "all")

    def to_dict(self, part="all"):

        """as PointScan.to_dict, with type 'line', 'size' and 'skipFrame' (values of point 0)"""
        pos = self.get_current()

        self.goto(0)

        scan_dict = PointScan.to_dict(self, part)

        self.goto(pos)

        scan_dict.update({'type': 'line',
                          'size':self.size,
                          'skipFrame':self.skip})

        return scan_dict

