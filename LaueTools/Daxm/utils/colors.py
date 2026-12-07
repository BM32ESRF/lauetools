#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Colour lists for the DAXM plots."""

__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'


import numpy as np

import matplotlib.pyplot as mplp


def gen_colormap(qty, name="rainbow"):
    """list of qty RGBA tuples evenly spaced in the matplotlib colormap name (default 'rainbow')"""
    cmap = getattr(mplp.cm, name)
    return [cmap(i) for i in np.linspace(0, 1, qty)]


