#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""X-ray absorption of elements and predefined mixtures (data files material/data/{element}.txt:
energy (keV), mass attenuation coefficient (cm2/g)). Coefficients returned in 1/mm."""
__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'

import os, sys

import numpy as np

import LaueTools.Daxm.material.dict_datamat as dm

__path__ = os.path.dirname(__file__)

if sys.version_info < (3,8):
    print("WARNING. Could you better use a python version >= 3.8 please!")

if np.__version__>='1.20':
    from numpy.typing import NDArray
else:
    NDArray={float: float, int: int}

from typing import List, Tuple, Union


class MaterialDataError(Exception):
    """raised when no absorption data exist for a material"""
    pass


def calc_absorption(material, energy=None, absolute=False):

    # energy scale
    """Absorption coefficient of a material versus energy.

    Parameters
    ----------
    material : str
        element symbol with a data file, or a mixture name of dict_datamat.dict_mat.
    energy : array-like of float, optional
        energies (keV); default 1 to 30 keV by 0.01 keV.
    absolute : bool
        for an element: True gives the linear coefficient mu (1/mm, mass coefficient times density),
        False the mass coefficient / 10. Mixtures are always linear (weight fraction * density).

    Returns
    -------
    abscoeff : ndarray, shape (n_energy,)
    energy : ndarray, shape (n_energy,)
    abscoeff_p : list of ndarray
        contribution of each element (one item for an element)."""
    if energy is None:
        energy = np.arange(1, 30, 0.01)

    else:
        energy = np.array(energy)

    # load or calculate data
    if is_available_absorption(material):

        abscoeff, energy = load_absorption_coeff(material, energy, absolute)

        abscoeff_p = [abscoeff]

    elif material in dm.dict_mat:
        
        abscoeff, energy, abscoeff_p = calc_absorption_mix(dm.dict_mat[material][0],
                                                           np.array(dm.dict_mat[material][1])*dm.dict_mat[material][2],
                                                           energy)

    else:
        raise(MaterialDataError("Absorption of " + material + " is not implemeted!"))

    return abscoeff, energy, abscoeff_p


def calc_absorption_mix(element: Union[str,List], vmass, energy:Union["np.array",list]=None, abscoeff_p=None)->Tuple:

    """Absorption coefficient of a mixture.

    Parameters
    ----------
    element : list of str
        element symbols.
    vmass : array-like, same length
        mass per volume of each element (g/cm3: weight fraction * density).
    energy : array-like, optional
        energies (keV), default 1 to 30 keV by 0.01 keV.
    abscoeff_p : list of ndarray, optional
        mass coefficients of the elements (read if None).

    Returns
    -------
    abscoeff : ndarray (n_energy,)
        linear coefficient (1/mm).
    energy : ndarray (n_energy,)
    abscoeff_p : list of ndarray (n_energy,)"""
    if energy is None:
        energy = np.arange(1, 30, 0.01)
        
    else:
        energy = np.array(energy)

    if abscoeff_p is None:
        
        abscoeff_p = []
        
        for elt in element:
            
            coeff, _ = load_absorption_coeff(elt, energy, absolute=False)
            
            abscoeff_p.append(coeff) 

    abscoeff = np.array([c*coeff for c, coeff in zip(vmass, abscoeff_p)])
    
    return np.sum(abscoeff, axis=0), energy, abscoeff_p


def load_absorption_coeff(element:str, energy:"np.array[float]", absolute:bool=False)->Tuple["np.array","np.array"]:
    """read and return absorption coeff and energy from database"""
    filename = os.path.join(__path__, "data", element + ".txt")

    abs_energy = np.loadtxt(filename, usecols=(0,))  # keV

    abs_coeff = np.loadtxt(filename, usecols=(1,))

    if absolute:
        abs_coeff = abs_coeff * dm.dict_density[element]

    abs_coeff = np.interp(energy, abs_energy, abs_coeff) / 10.  # from 1/cm to 1/mm

    abs_energy = energy

    return np.atleast_1d(abs_coeff), np.atleast_1d(abs_energy)


def list_available_element():
    """list of str: element symbols with an absorption data file"""
    elt = []

    for fn in os.listdir(os.path.join(__path__, "data")):

        if len(fn) < 7 and fn.endswith(".txt"):
            elt.append(fn.split(".")[0])

    return elt


def is_available_absorption(element:str):
    
    """True if element (str) has an absorption data file"""
    return element in list_available_element()
