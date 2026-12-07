#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Page of an experimental DAXM scan in the GUI: controls (left) and image viewer (right)."""
__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'

import wx

from LaueTools.Daxm.classes.scan.scan import new_scan
from LaueTools.Daxm.classes.scan.point import load_scan_dict, save_scan_dict


from LaueTools.Daxm.gui.panels.data.figure import PanelDataFigure
from LaueTools.Daxm.gui.panels.data.controls import PanelDataControls


class PanelData(wx.Panel):

    # Constructors
    """page of an experimental scan. parent: wx window; scan_dict: dict of a scan (point.new_scan_dict)"""
    def __init__(self, parent, scan_dict):
        wx.Panel.__init__(self, parent)

        self.parent = parent
        self.mainbox = None
        self.fig_panel = None
        self.ctrl_panel = None

        self.scan = new_scan(scan_dict, verbose=False)

        self.Create()  #layout
        self.Init()

    def Create(self):

        # create panels
        """build the figure and control panels"""
        self.fig_panel = PanelDataFigure(self)

        self.ctrl_panel = PanelDataControls(self)

        # create sizer
        self.mainbox = wx.BoxSizer(wx.HORIZONTAL)

        self.mainbox.Add(self.fig_panel, 3, wx.EXPAND|wx.ALL, 5)
        self.mainbox.Add(self.ctrl_panel, 4, wx.EXPAND|wx.ALL, 5)

        self.SetSizer(self.mainbox)
        self.Layout()
        self.mainbox.Layout()
        self.mainbox.Fit(self)
        self.Fit()

        #binding
        self.ctrl_panel.Bind_to(self.OnControlEvent)
        self.fig_panel.Bind_to(self.OnFigureEvent)

    def Init(self):
        # run it
        """fill the controls and draw the first image"""
        self.ctrl_panel.Update()
        self.fig_panel.Update()

    # Setters
    def SetFilename(self, filepath):
        """show the .scan file path (str)"""
        self.ctrl_panel.SetFilename(filepath)

    # Getters
    def GetScan(self):
        """of PanelData, return self.scan   obj"""
        return self.scan

    # Event handlers
    def OnControlEvent(self, event):
        """apply a ControlEvent to the scan (new scan object if its type changes; 'move': go to the position) and redraw"""
        if event.GetPart() == "move":
            self.scan.goto(*event.GetArgs()['position'])
        else:
            if event.GetPart() == "data" and (self.scan.get_type() != event.GetArgs()['type']):
                scan_dict = self.scan.to_dict()
                scan_dict.update(event.GetArgs())
                self.scan = new_scan(scan_dict, verbose=False)
            else:
                pass

            self.scan.update(scan_dict=event.GetArgs(), part=event.GetPart())

        self.fig_panel.Update(part=event.GetPart())

    def OnFigureEvent(self, event):
        """apply a FigureEvent (e.g. monitor region moved on the image) to the scan and update the controls"""
        self.scan.update(scan_dict=event.GetArgs(), part=event.GetPart())
        self.ctrl_panel.Update(part=event.GetPart())

    def OnOpen(self, event):

        """load the scan from the .scan file of the event and update the page"""
        print("In PanelData: Loading scan from file: %s"%event.GetPath())

        self.scan.load(event.GetPath())
        self.ctrl_panel.Update()
        self.fig_panel.Update()

    def OnSave(self, event):

        """save the scan to the .scan file of the event"""
        print("Saving scan to file: %s"%event.GetPath())

        self.scan.save(event.GetPath())
