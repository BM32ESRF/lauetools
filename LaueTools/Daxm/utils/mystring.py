#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tests of strings."""

__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'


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