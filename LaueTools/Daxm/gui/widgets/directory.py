#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""wxPython widgets to choose a directory (DAXM GUI)."""

__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'

import os
import wx

from LaueTools.Daxm.utils.list import unique_order


class DirPickerButton(wx.Button):

    # Constructor
    """'...' button opening a directory dialog; callbacks get a wx.CommandEvent whose GetString() is the path"""
    def __init__(self, parent, default):
        wx.Button.__init__(self, parent, label="...", style=wx.BU_EXACTFIT)

        self.parent = parent
        self.default = default
        self._observers = []

        self.Bind(wx.EVT_BUTTON, self.OnPushButton)

    # Event handlers
    def OnPushButton(self, event):

        """open the directory dialog and notify the chosen path"""
        dlg = wx.DirDialog(self.parent, message="Select directory",
                           defaultPath=self.default,
                           style=wx.DD_CHANGE_DIR)

        if dlg.ShowModal() == wx.ID_OK:
            path = dlg.GetPath()
            self.default = path
            self.Notify(path)

        dlg.Destroy()

    # Outside binding and notifying
    def Bind_to(self, callback):
        """register callback, called at each change made by the user (callback(event))"""
        self._observers.append(callback)

    def Notify(self, path):

        """call the callbacks with a wx.CommandEvent carrying path (str)"""
        event = wx.CommandEvent()
        event.SetString(path)

        for callback in self._observers:
            callback(event)

class DirSelect(wx.BoxSizer):

    """label, text field and '...' button to choose an existing directory. label (str), value: initial path"""
    def __init__(self, parent, label, value):
        wx.BoxSizer.__init__(self, wx.HORIZONTAL)

        self.parent = parent
        self.value = value
        self._observers = []

        self.label = wx.StaticText(self.parent, label=label)
        self.text = wx.TextCtrl(self.parent, style=wx.TE_PROCESS_ENTER)
        self.button = DirPickerButton(self.parent, value)

        self.Add(self.label, 0, wx.CENTER)
        self.Add(self.text, 1, wx.LEFT | wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 10)
        self.Add(self.button, 0)

        self.text.SetValue(value)

        # bindings
        self.button.Bind_to(self.OnPushButton)
        self.text.Bind(wx.EVT_TEXT_ENTER, self.OnTextEnter)

    # Set and get current directory
    def SetValue(self, fn):

        """set the path fn (str) if it exists (else keep the previous one)"""
        if os.path.exists(fn):
            self.value = fn

        else:
            pass

        self.text.ChangeValue(self.value)

    def _SetValue(self, fn):

        if os.path.exists(fn):
            self.value = fn
            self.Notify()
        else:
            pass

        self.text.ChangeValue(self.value)

    def GetValue(self):

        """path (str)"""
        return self.value

    # Event handlers
    def OnPushButton(self, event):

        """take the path chosen in the dialog"""
        self._SetValue(event.GetString())

    def OnTextEnter(self, event):

        """take the path typed in the text field"""
        fn = self.text.GetValue()

        self._SetValue(fn)

    # Outside binding and notifying
    def Bind_to(self, callback):

        """register callback, called at each change made by the user (callback(widget))"""
        self._observers.append(callback)

    def Notify(self):

        """call the callbacks with the widget"""
        for callback in self._observers:
            callback(self)

    # Display methods
    def Enable(self, status=True):

        """enable (True) or disable (False) the widget"""
        self.text.Enable(status)

        self.button.Enable(status)

class DirSelectHistory(wx.BoxSizer):

    # Constructor
    """combo box of recent directories (most recent first) with a '...' button"""
    def __init__(self, parent, label, value="", size=(-1, -1)):
        wx.BoxSizer.__init__(self, wx.HORIZONTAL)

        self.parent = parent
        self._observers = []

        self.label = wx.StaticText(self.parent, label=label)
        self.cbx = wx.ComboBox(self.parent, wx.ID_ANY, style=wx.CB_READONLY | wx.CB_DROPDOWN,
                               value="", choices=[], size=size)
        self.btn = DirPickerButton(self.parent, value)

        self.Add(self.label, 0, wx.ALIGN_CENTER_VERTICAL)
        self.Add(self.cbx, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT | wx.LEFT | wx.EXPAND, 5)
        self.Add(self.btn, 0, wx.ALIGN_CENTER_VERTICAL)

        if len(value):
           self.SetValue(value)

        self.cbx.Bind(wx.EVT_COMBOBOX, self.OnSelect)
        self.btn.Bind_to(self.OnPickDir)

    # Method to manipulate the list of directories
    def SetValue(self, item):

        """put item (str path) first in the history (no duplicates)"""
        self.cbx.Insert(item, 0)

        self.UniqueChoices()

    def SetChoices(self, choices):

        """replace the history (list of str) and select the first"""
        self.ClearChoices()

        for item in choices:
            self.cbx.Append(item)

        self.SetSelection(0)

    def GetValue(self):

        """selected path (str)"""
        return self.cbx.GetStringSelection()

    def GetChoices(self):

        """history (list of str)"""
        return [self.cbx.GetString(i) for i in range(self.cbx.GetCount())]

    def ClearChoices(self):

        """empty the history"""
        self.cbx.Clear()

        self.cbx.Append("")

        self.cbx.SetSelection(0)

        self.cbx.Clear()

    def UniqueChoices(self):

        """remove duplicates of the history (order kept)"""
        choices = self.GetChoices()

        choices = unique_order(choices)

        self.SetChoices(choices)

    def SetSelection(self, idx):

        """select item idx (int)"""
        self.cbx.SetSelection(idx)

    # Event handlers
    def OnSelect(self, event):

        """move the selected path first, notify"""
        choices = self.GetChoices()

        choices.insert(0, choices.pop(event.GetSelection()))

        self.SetChoices(choices)

        self.cbx.SetSelection(0)

        self.Notify()

    def OnPickDir(self, event):

        """add the path chosen in the dialog first, notify"""
        self.SetValue(event.GetString())

        self.Notify()

    # Display method
    def SetFocus(self):

        """give the focus to the combo box"""
        self.cbx.SetFocus()

    def Enable(self, status=True):

        """enable (True) or disable (False) the widget"""
        self.cbx.Enable(status)

        self.btn.Enable(status)

    # Outside binding and notifying
    def Bind_to(self, callback):

        """register callback, called at each change made by the user (callback(widget))"""
        self._observers.append(callback)

    def Notify(self):

        """call the callbacks with the widget"""
        for callback in self._observers:
            callback(self)


if __name__ == "__main__":
    app = wx.App(False)
    frame = wx.Frame(parent=None, title="Test")
    bb = DirSelectHistory(frame, "Folder: ", "/home/user")

    frame.SetSizer(bb)
    frame.Layout()
    bb.Layout()
    bb.Fit(frame)
    frame.Fit()

    frame.Show(True)
    app.MainLoop()