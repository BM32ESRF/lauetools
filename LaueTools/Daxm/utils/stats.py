#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Statistics helpers."""

__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'

import scipy.stats as stats


def trimmean(x, limits=0.05, axis=None):
    """Mean without the lowest and highest fractions limits (default 5 % each side).

    x: array-like; axis: int or None (all values). Returns float or array (scipy.stats.mstats.trimmed_mean)."""
    return stats.mstats.trimmed_mean(x, limits=limits, inclusive=(0, 0), relative=True, axis=axis)