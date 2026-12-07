#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Message dialogs of the DAXM GUI."""

__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'

import wx

def YesNo(parent, question, caption = 'Yes or no?'):
    """modal yes/no question (str) in window parent; True if Yes"""
    dlg = wx.MessageDialog(parent, question, caption, wx.YES_NO | wx.ICON_QUESTION)
    result = dlg.ShowModal() == wx.ID_YES
    dlg.Destroy()
    return result

def Info(parent, message, caption = 'Information'):
    """modal information message (str)"""
    dlg = wx.MessageDialog(parent, message, caption, wx.OK | wx.ICON_INFORMATION)
    dlg.ShowModal()
    dlg.Destroy()
    
def Warn(parent, message, caption = 'Warning!'):
    """modal warning message (str)"""
    dlg = wx.MessageDialog(parent, message, caption, wx.OK | wx.ICON_WARNING)
    dlg.ShowModal()
    dlg.Destroy()