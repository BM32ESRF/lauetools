#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""K fluorescence of elements (yield, edge and line energies from dict_datamat) excited by a polychromatic beam."""
__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'

import numpy as np

# np.trapz was renamed np.trapezoid in numpy 2.0 (np.trapz removed later)
trapezoid = getattr(np, "trapezoid", None) or np.trapz

import LaueTools.Daxm.material.dict_datamat as dm
import LaueTools.Daxm.material.absorption as abso


def calc_fluorescence(element, energy, intensity, vmass=-1, abs_coeff=None):
    
    """Fluorescence intensity emitted by an element for incident spectra.

    Parameters
    ----------
    element : str
    energy : ndarray, shape (n_energy,)
        energies (keV).
    intensity : ndarray, shape (n_energy,) or (n, n_energy)
        incident spectra.
    vmass : float or array-like (n,), optional
        mass per volume (g/cm3); -1: density of the pure element.
    abs_coeff : ndarray, optional
        absorption coefficient versus energy (computed if None).

    Returns
    -------
    ndarray, shape (1,) or (n,)
        fluorescence yield * integral over the energies above the K edge of vmass * mu * intensity."""
    if not hasattr(vmass, "__len__") and vmass == -1:
            
        vmass = dm.dict_density[element]
        
    else:
        vmass = np.array(vmass)[:, np.newaxis]
              
    if abs_coeff is None:
        
        abs_coeff, _, _ = abso.calc_absorption(element, energy)

    fluo_yield, energy_edge, energy_fluo = get_fluorescence_data(element)
    
    mask = np.interp(energy, [energy_edge, energy.max()], [1., 1.], left=0)

    abs_coeff = np.atleast_2d(abs_coeff)
    
    mask = np.atleast_2d(mask)
    
    return fluo_yield * trapezoid(vmass * mask * abs_coeff * intensity, energy, axis=1)


def get_fluorescence_data(element):
    """
    Return fluorescence data for a given element.

    Parameters
    ----------
    element : str
        Element symbol.

    Returns
    -------
    fluo_yield : float
        Fluorescence yield.
    energy of the absorption K-edge (keV) : float
        Energy K- edge of the line.
    energy of the fluorescence line (keV) : float
        Energy of the fluorescence line.

    Notes
    -----
    Data are taken from X-ray Data Booklet, LBNL, 2009.
    """
    return dm.dict_fluo_yield[element], dm.dict_fluo_K[element][1], dm.dict_fluo_K[element][2]  


def is_fluorescent(element):
    
    """True if a K line is tabulated for element (str) in dict_datamat.dict_fluo_K"""
    return dm.dict_fluo_K[element][0]
