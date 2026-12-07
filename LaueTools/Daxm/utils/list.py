#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Helpers for lists (type tests, uniqueness, closest value, chunks)."""

__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'

import math

import numpy as np


from LaueTools.Daxm.classes.wire import CircularWire  # Import your CircularWire class

def is_list_of(obj, type_=None):
    """
    Check if `obj` is a list or NumPy array of objects of type `type_`.
    Special handling for CircularWire objects:
    - Returns True if `obj` is a list/array of CircularWire objects.
    - Returns False if `obj` is a single CircularWire object.

    Parameters
    ----------
    obj : object
        Object to check.
    type_ : type, optional
        Expected type of elements in the list/array.

    Returns
    -------
    bool
        True if `obj` is a list or NumPy array of objects of type `type_`.
    """
    # Explicitly check for list or np.ndarray (not subclasses)
    if type(obj) is list or type(obj) is np.ndarray:
        if type_ is None:
            return True
        # Special case: If type_ is CircularWire, check if all elements are CircularWire
        if type_ is CircularWire:
            return all(isinstance(x, CircularWire) for x in obj)
        return all(isinstance(x, type_) for x in obj)
    return False


def is_list_of(obj, type_=None):
    """
    Check if `obj` is a list or NumPy array of objects of type `type_`.
    Explicitly excludes custom objects (e.g., CircularWire) even if they inherit from list/array.

    Parameters
    ----------
    obj : object
        Object to check.
    type_ : type, optional
        Expected type of elements in the list/array.

    Returns
    -------
    bool
        True if `obj` is a list or NumPy array of objects of type `type_`.
    """
    # Explicitly check for list or np.ndarray, but not subclasses (e.g., custom objects)
    if type(obj) is list or type(obj) is np.ndarray:
        if type_ is None:
            return True
        return all(isinstance(x, type_) for x in obj)
    return False

def is_list_of_old(obj, thetype):
    # This if statement makes sure input is a list that is not empty
    """former is_list_of (prints obj): True if obj is a non-empty list whose items are all of type thetype"""
    if 1: #verbose>0:
        print(obj)
    if obj and isinstance(obj, list):
        return all(isinstance(s, thetype) for s in obj)
    else:
        return False


def allequal_float(a, eps=1E-8):
    """True if all numbers of a (sequence) are within eps of the first"""
    for i in range(len(a)):
        if math.fabs(a[i] - a[0]) > eps:
            return False
    return True


def allequal_str(a):
    """True if all items of a (sequence) are equal to the first"""
    for i in range(len(a)):
        if a[i] != a[0]:
            return False
    return True


def unique_order(a):
    """items of a (iterable of hashables) without repetition, in their first order of appearance (list)"""
    used = set()
    return [x for x in a if x not in used and (used.add(x) or True)]


def array_indices(a, idx):
    """list [a[i] for i in idx]"""
    return [a[i] for i in idx]


def closest_value_idx(mylist, value):
    """index (int) of the item of mylist (sequence of numbers) closest to value"""
    cval = min(mylist, key=lambda x: abs(x - value))
    return list(mylist).index(cval)


def chunks(l, n):
    """split the list l into at most n consecutive chunks of equal length (the last may be shorter); list of lists"""
    m = int(math.ceil( len(l) * 1./ n ))
    return [l[i:i+m] for i in range(0, len(l), m)]