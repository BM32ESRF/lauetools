#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Dialog of the DAXM GUI to open a scan: a .scan file, or a scan file (SPEC or BLISS HDF5), an image and a
detector calibration."""
__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'


import os
__path__ = os.path.dirname(__file__)

import wx

if wx.__version__ < "4.":
    WXPYTHON4 = False
else:
    WXPYTHON4 = True
    wx.OPEN = wx.FD_OPEN

    def sttip(argself, strtip):
        return wx.Window.SetToolTip(argself, wx.ToolTip(strtip))

    wx.Window.SetToolTipString = sttip

import LaueTools.readmccd as rmccd

from LaueTools.Daxm.gui.icons import icon_manager as mycons
from LaueTools.Daxm.gui.widgets.file import FileSelectOpen
from LaueTools.Daxm.gui.boxes.input_detector import InputDetector
from LaueTools.Daxm.gui.boxes.input_spec import InputSpec2
from LaueTools.Daxm.utils.read_image import split_filename
from LaueTools.Daxm.classes.scan.point import new_scan_dict, load_scan_dict


SET_FROMFILE = False
SET_MANUAL = True

class LoadScan(wx.Dialog):
    """ class of scan """
    def __init__(self, parent, workdir=None):
        wx.Dialog.__init__(self, parent, wx.ID_ANY, 
                           "Load 3DLaue Scan",
                           style=wx.RESIZE_BORDER)

        self._parent = parent
        self._mainbox = None
        self._workdir = ""
        self._mode = SET_FROMFILE

        self.wgt_file = None
        self.ckb_manual = None
        self.inp_dtt = None
        self.inp_spc2 = None  # gui load
        self.btn_ok = None
        self.bnt_cl = None

        self.Create()
        self.Init(workdir)

    def Create(self):

        """build the widgets of the dialog"""
        self.SetIcon(mycons.get_icon("logo_IF.png"))

        DEFAULTFILE='/home/user/my_project/DAXM/calib0_calib_ok.scan'
        # widgets
        self.wgt_file = FileSelectOpen(self, "From file: ", "",
                                       wildcard="(*.scan)|*.scan",
                                       tip='Load already built DAXM summary file .scan\n%s'%DEFAULTFILE)

        self.ckb_manual = wx.CheckBox(self, wx.ID_ANY, label="Manually:")

        self.inp_dtt = InputDetector(self, label="Detector information")

        self.inp_spc2 = InputSpec2(self, label="Scan information")

        self.btn_ok = wx.Button(self, wx.ID_OK)
        self.btn_cl = wx.Button(self, wx.ID_CANCEL)

        # assemble
        vbox = wx.BoxSizer(wx.VERTICAL)
        hbox = wx.BoxSizer(wx.HORIZONTAL)
        hbox.Add(self.btn_ok, 0, wx.ALL, 5)
        hbox.Add(self.btn_cl, 0, wx.ALL, 5)
        vbox.Add(hbox, 0, wx.EXPAND)

        self._mainbox = wx.BoxSizer(wx.VERTICAL)
        self._mainbox.Add(wx.StaticLine(self, wx.ID_ANY, style=wx.LI_HORIZONTAL), 0, wx.EXPAND | wx.ALL, 10)
        self._mainbox.Add(self.wgt_file, 0, wx.EXPAND | wx.ALL, 5)
        self._mainbox.Add(self.ckb_manual, 0, wx.EXPAND | wx.ALL, 5)
        self._mainbox.Add(self.inp_dtt, 0, wx.EXPAND | wx.ALL, 5)
        self._mainbox.Add(self.inp_spc2, 0, wx.EXPAND | wx.ALL, 5)
        self._mainbox.Add(vbox, 1, wx.ALL | wx.ALIGN_CENTER_HORIZONTAL, 5)


        # bindings
        self.ckb_manual.Bind(wx.EVT_CHECKBOX, self.OnCheckBox)
        self.wgt_file.Bind_to(self.OnOpenInputFile)

    def Init(self, workdir=None):

        # values
        """initial values: working directory workdir (str, default current), scan from file"""
        self._workdir = os.getcwd() if workdir is None else workdir

        self.inp_spc2.SetManual(False)
        self.inp_dtt.SetManual(False)

        self.SetCCDType()
        self.SetMode() # at last !

        # Layout
        self.SetSizer(self._mainbox)
        self.Layout()
        self._mainbox.Layout()
        self._mainbox.Fit(self)
        self.Fit()

    # Setters
    def SetMode(self, mode=None):
        """from a .scan file (SET_FROMFILE) or user-defined (SET_MANUAL); None: from the check box"""
        if mode is None:
            mode = self.GetMode()

        self.wgt_file.Enable(not mode)
        self.inp_spc2.Enable(mode)
        self.inp_dtt.Enable(mode)

    def SetWorkDir(self, workdir=None):

        """default folder (str) of the file dialogs"""
        if workdir is not None:
            self.inp_spc2.SetDefaultDir(workdir)
            self.inp_dtt.SetDefaultDir(workdir)

    def SetCCDType(self, ccd_type=None):

        """image wildcard of detector ccd_type (str; None: from the detector box)"""
        if ccd_type is None:
            ccd_type = self.inp_dtt.GetValue()[0]

        wildcard = rmccd.getwildcardstring(ccd_type)

        self.inp_spc2.SetWildCard(wildcard)

    # Getters
    def GetScan(self):
        """dict of the scan (point.new_scan_dict keys) from the .scan file or from the inputs"""
        filetype = self.inp_spc2.filetype

        if self.GetMode() == SET_FROMFILE:

            scan_dict = load_scan_dict(self.wgt_file.GetValue())

        else:

            ccd_label, det_calib = self.inp_dtt.GetValue()

            if filetype=='spec':
                spec_file, scan_num, comm, img_file = self.inp_spc2.GetValue()
                scan_id = None
            elif filetype=='hdf5':
                spec_file, scan_id, comm, img_file = self.inp_spc2.GetValue()
                
                scan_num = int(scan_id.rsplit('_',1)[-1])

            print('img_file',img_file)

            filedir, filename = os.path.split(img_file)
            pref, idx, _ = split_filename(filename)

            # filedir, fname = os.path.split(img_file)
            # pref, remaining = fname.split('_')
            # pref += '_'
            # idx = remaining.split('.')[0]

            new_dict = {'specFile': spec_file,
                        'scanNumber': scan_num,
                        'hdf5scanId': scan_id,
                        'scanCmd': comm,
                        'CCDType': ccd_label,
                        'detCalib': det_calib,
                        'imageFolder': filedir,
                        'imagePrefix': pref,
                        'imageFirstIndex': int(idx),
                        'imageDigits': len(idx),
                        'filetype': filetype
                        }

            scan_dict = new_scan_dict(new_dict)

        return scan_dict

    def GetMode(self):
        """SET_FROMFILE or SET_MANUAL"""
        return SET_MANUAL if self.ckb_manual.IsChecked() else SET_FROMFILE

    def GetFilename(self):

        """path (str) of the .scan file (from file mode) or a name for the new scan"""
        if self.GetMode() == SET_FROMFILE:

            fn =  self.wgt_file.GetValue()

        else:

            scan = self.GetScan()

            fn = os.path.join(scan['imageFolder'], scan['imagePrefix']+"LT3D.scan")

        return fn

    # Event Handlers
    def OnOpenInputFile(self, event):
        """use the folder of the chosen .scan file as working directory"""
        self.SetWorkDir(self.wgt_file.GetDefaultDir())

    def OnCheckBox(self, event):
        """switch between the modes"""
        self.SetMode()


# test$
if __name__ == "__main__":

    app = wx.App(False)
    frame = LoadScan(parent=None)

    frame.Show(True)

    res = frame.ShowModal() == wx.ID_OK

    if res:
        print(frame.GetScan())

    frame.Destroy()
