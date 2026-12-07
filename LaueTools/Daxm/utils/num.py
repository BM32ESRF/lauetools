#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Numerical helpers (grid of subplots, clamp, crop of a curve)."""

__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'


import numpy as np

# should be used for low values only
def find_closest_product(val):

    """Grid (n, m) of about val cells, n <= m, nearly square with few empty cells (for subplots). Returns [n, m] (floats)."""
    n = np.floor(np.sqrt(val))
    m = np.ceil(val / n)

    fun = lambda n, m: 0.7*(n*m - val) + 0.3*(m - n)

    res = [n, m]
    obj = fun(n, m)

    while n > m/2 and obj > 0:
        n = n - 1
        m = np.ceil(val / n)

        if fun(n, m) < obj:
            res = [n, m]
            obj = fun(n, m)

    return res

def clamp(val, minval, maxval):
    """val limited to [minval, maxval]"""
    return max(minval, min(val, maxval))


def crop_curve(x, y, xmin, xmax):
    """points of the curve (x, y) (array-like, same length) with xmin <= x <= xmax: (x, y) 1D arrays"""
    x, y = np.array(x), np.array(y)

    idx = np.logical_and(x >= xmin, x <= xmax)

    return x[idx], y[idx]


def is_within(val, a, b):
    """True if a <= val < b"""
    return val >= a and val < b


def is_float(value):
    """True if float(value) works"""
    try:
        float(value)
        return True
    except ValueError:
        return False


def is_int(value):
    """True if int(value) works"""
    try:
        int(value)
        return True
    except ValueError:
        return False


if __name__ == "__main__":

    pass