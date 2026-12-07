#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Model of the sample as a secondary source for the DAXM wire calibration (SecondarySource).

The sample is made of components (element, depth range, mass per volume). The incident polychromatic beam
enters at ``angle`` (degrees, default 40) to the surface; depths are converted to distances along the beam
(y, mm) and the sample is meshed along y with step ystep (mm). For each mesh point and energy (1 to 30 keV by
1 eV), the model gives the transmitted beam (Beer-Lambert) and the K fluorescence of each element.

Main arrays: mesh_y (n_y,) positions along the beam (mm); energy (n_E,) keV; source_I (n_y, n_E)
transmitted intensity; source_fluo_I list (one per fluorescent element) of (n_y,) arrays."""
__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'

import os,sys

import numpy as np
import scipy

try:
    from scipy.integrate import cumtrapz
    #print("Using 'cumtrapz' from scipy.integrate (older SciPy version)")
except ImportError:
    try:
        from scipy.integrate import cumulative_trapezoid as cumtrapz
        #print("Using 'cumulative_trapezoid' as 'cumtrapz' (newer SciPy version)")
    except ImportError:
        pass
        #print("Failed to import 'cumtrapz' or 'cumulative_trapezoid' from scipy.integrate")

import matplotlib as mpl
import matplotlib.pylab as mplp

from LaueTools.Daxm.utils.list import closest_value_idx, array_indices
from LaueTools.Daxm.utils.num import crop_curve

import LaueTools.Daxm.material.absorption as abso
import LaueTools.Daxm.material.fluorescence as fluo
import LaueTools.Daxm.material.dict_datamat as dm

print('sys.version in source.py', sys.version)
if sys.version_info < (3,8):
    print("WARNING. Could you better use a python version >= 3.8 please!")

if np.__version__ >= '1.20':
    from numpy.typing import NDArray
else:
    NDArray={float: float, int: int}

from typing import List, Tuple, Union
deg = float
mm = float

# Main source class
class SecondarySource:
    # Constructors
    """Sample model for the wire calibration.

    Parameters
    ----------
    arg : str or list, optional
        material name (element or mixture of dict_datamat.dict_mat, 0.3 mm thick), or list of components
        [material, [y_start, y_end], density]: depth range below the surface (mm) and mass per volume
        (g/cm3, None: tabulated density).
    ystep : float
        mesh step along the beam (mm), default 0.001.
    angle : float
        angle between the incident beam and the sample surface (degrees), default 40."""
    def __init__(self, arg=None, ystep:mm=0.001, angle:deg=40.):

        self.ystep = ystep
        self.angle = np.radians(angle)

        # components
        self.cmpnt_qty = 0  # nb of components
        self.cmpnt_elt = []  # list (len = nb of components) of element symbols
        self.cmpnt_yrange = [] # list (len = nb of components) of list or array of y values (depth) in mm
        self.cmpnt_vmass = []

        # component properties
        self.energy = None
        self.cmpnt_abscoeff = []
        self.cmpnt_fluo = []
        self.cmpnt_Kedge = [] # list (len = nb of components) of K-edge energies
        self.cmpnt_yield = [] # list (len = nb of components) of fluorescence yields
        self.cmpnt_Kfluo = [] # list (len = nb of components) of fluorescence emission line energies

        # phases
        self.phase_cmpnt = []
        self.phase_cmpnt_vmass = []
        self.phase_yrange = []
        self.phase_abscoeff = []
        self.phase_cmpnt_there = []

        # sample mesh
        self.mesh_y = []
        self.mesh_dy = []

        self.mesh_phase = []

        self.mesh_cmpnt_there = []
        self.mesh_cmpnt_vmass = []

        self.mesh_sam_there = []
        self.mesh_sam_vmass = []
        self.mesh_sam_abscoeff = []

        # secondary source
        self.source_ysrc = []
        self.source_energy = []
        self.source_I = []

        self.source_fluo_elt = []
        self.source_fluo_I = []
        self.source_fluo_E = []
        self.source_fluo_mu = []
        self.source_fluo_dy = []

        # initialize
        if arg is not None:

            self.initialize(arg)

    def initialize(self, arg):
        
        """add the components of arg (str material or list, see the class), convert depths to the beam path, mesh, find
        phases"""
        print("arg in  initialize SecondarySource",arg)
        print("arg",type(arg))
        if isinstance(arg, str):

            arg = get_compo_from_mat(arg, 0.3)

        for item in arg:

            self.add_component(*item)

        self.make_incline()

        self.make_mesh()

        self.make_phases()

    # Methods to add components
    def add_component(self, material, yi, vi=None):
        """Add a component.

        material: str, element or mixture (its elements are added with mass fractions); yi: [y_start, y_end]
        depth range (mm); vi: mass per volume (g/cm3), None for the tabulated density. Raises ValueError for an
        unknown material or vi <= 0."""
        if vi is not None and vi <= 0:
            raise ValueError(f"Negative density value ({vi}) for '{material}'.")

        if is_available_element(material):

            if vi is None:
                vi = dm.dict_density[material]

            self.add_element(material, yi, vi)

        elif is_available_material(material):

            if vi is None:
                vi = dm.dict_mat[material][2]

            elt = dm.dict_mat[material][0]
            vi = vi * np.array(dm.dict_mat[material][1])

            for e, v in zip(elt, vi):
                self.add_element(e, yi, v)

        else:
            raise ValueError("Unknown element or material '{}'.".format(material))

    def add_element(self, element, yi, vi):

        """add element (str) over depth range yi ([start, end], mm) with mass per volume vi (g/cm3)"""
        if is_available_element(element):

            if element in self.cmpnt_elt:
                self.add_element_prev(element, yi, vi)
            else:
                self.add_element_new(element, yi, vi)

    def add_element_new(self, element:str, yi, vi):

        # append new component
        
        """add a new component: element (str), depth range yi (mm), mass per volume vi (g/cm3); reads its
        fluorescence data and absorption"""
        self.cmpnt_qty = self.cmpnt_qty + 1

        self.cmpnt_elt.append(element)

        self.cmpnt_yrange.append([np.array(yi)])  

        self.cmpnt_vmass.append([vi])

        # get component properties for fluorescence
        self.cmpnt_fluo.append(fluo.is_fluorescent(element))

        fyield, Eedge, Efluo = fluo.get_fluorescence_data(element)
        
        self.cmpnt_yield.append(fyield)
        
        self.cmpnt_Kedge.append(Eedge)
        
        self.cmpnt_Kfluo.append(Efluo)
        
        # get component properties for absorption
        abscoeff, _, _ = abso.calc_absorption(element, self.energy)
        
        self.cmpnt_abscoeff.append(abscoeff)
    
    def add_element_prev(self, element:str, yi, vi):
    
        """add another depth range yi (mm) with mass per volume vi (g/cm3) to an existing component element (str)"""
        idx = self.cmpnt_elt.index(element)
    
        self.cmpnt_yrange[idx].append(np.array(yi))   
        
        self.cmpnt_vmass[idx].append(vi)
    
    # Other internal constructors
    def make_incline(self):

        """convert the depth ranges below the surface into distances along the beam: y / sin(angle)"""
        self.cmpnt_yrange = [[yi/np.sin(self.angle) for yi in yrange] for yrange in self.cmpnt_yrange]

    def make_energy(self):
        
        """energy grid: 1 to 30 keV by 1 eV plus the K edges and lines of the components (1D array, keV);
        absorption of each component on it"""
        energy = np.arange(1, 30, 0.001)
        
        energy = np.concatenate((energy, 
                                 np.array(self.cmpnt_Kedge), 
                                 np.array(self.cmpnt_Kfluo)))    
        
        self.energy = np.unique(energy)
        
        self.cmpnt_abscoeff = []
        
        for element in self.cmpnt_elt:
            
            abscoeff, _, _ = abso.calc_absorption(element, self.energy)
  
            self.cmpnt_abscoeff.append(abscoeff)
    
    def make_mesh(self):
    
        """build the energy grid and the mesh along the beam (composition, absorption of each mesh point)"""
        self.make_energy()
    
        self.make_mesh_y()
        
        self.make_mesh_composition()
        
        self.make_mesh_sample()
    
    def make_mesh_y(self):
    
        """mesh_y: 1D array of positions along the beam (mm), step ystep plus the component limits; mesh_dy: steps"""
        yi = [item for sublist in self.cmpnt_yrange for item in sublist]
        
        yi = [[item.min(), item.max()] for item in yi]
        
        yi = np.array(yi).flatten()

        ymesh = np.arange(np.amin(yi), np.amax(yi), self.ystep)
        
        self.mesh_y = np.unique(np.append(yi, ymesh))
        
        self.mesh_dy = np.ediff1d(self.mesh_y, to_begin=0)
            
    def make_mesh_composition(self):    
        
        """mesh_cmpnt_there (n_y, n_cmpnt) bool and mesh_cmpnt_vmass (n_y, n_cmpnt) mass per volume (g/cm3) of each
        component"""
        self.mesh_cmpnt_there = []
        
        self.mesh_cmpnt_vmass = []
        
        for yrange, vmass in zip(self.cmpnt_yrange, self.cmpnt_vmass):
            
            self.mesh_cmpnt_there.append(np.zeros(len(self.mesh_y), dtype=bool))
            
            self.mesh_cmpnt_vmass.append(np.zeros(len(self.mesh_y)))
            
            for y, v in zip(yrange, vmass):
            
                there = np.logical_and(self.mesh_y > y.min(),
                                       self.mesh_y <= y.max())
                
                vmass = np.interp(self.mesh_y, y, [v, v], left=0, right=0)
                
                vmass[np.logical_not(there)] = 0
                
                self.mesh_cmpnt_there[-1] = np.logical_or(self.mesh_cmpnt_there[-1], there)
                
                self.mesh_cmpnt_vmass[-1] = self.mesh_cmpnt_vmass[-1] + vmass

        self.mesh_cmpnt_there = np.array(self.mesh_cmpnt_there).transpose()
        
        self.mesh_cmpnt_vmass = np.array(self.mesh_cmpnt_vmass).transpose()
    
    def make_mesh_sample(self):
        
        """mesh_sam_there (n_y,) bool, mesh_sam_vmass (n_y,) total mass per volume, mesh_sam_abscoeff list of n_y arrays
        (n_E,) linear absorption (1/mm)"""
        self.mesh_sam_there = np.any(self.mesh_cmpnt_there, axis=1)
        
        self.mesh_sam_vmass = np.sum(self.mesh_cmpnt_vmass, axis=1)
        
        self.mesh_sam_abscoeff = []
        
        for i, compo in enumerate(self.mesh_cmpnt_vmass):
            
            if self.mesh_sam_there[i]:
                
                coeff, _, _ = abso.calc_absorption_mix(self.cmpnt_elt,
                                                       compo,
                                                       self.energy,
                                                       self.cmpnt_abscoeff)
            
            else:
                
                coeff = np.zeros(len(self.energy))
                
            self.mesh_sam_abscoeff.append(coeff)    

    def make_phases(self):
        
        """Group consecutive mesh points of the same composition into phases: mesh_phase (n_y,) phase index
        (-1: no sample), phase_yrange [y_start, y_end] (mm), phase_cmpnt_there, phase_cmpnt_vmass, phase_abscoeff
        (one item per phase)."""
        nb_phase = 0
         
        for i, there in enumerate(self.mesh_sam_there):
                
            if there:
                
                if not (nb_phase and
                        np.array_equal(self.mesh_cmpnt_there[i-1],
                                       self.mesh_cmpnt_there[i]) and
                        np.array_equal(self.mesh_cmpnt_vmass[i-1],
                                       self.mesh_cmpnt_vmass[i])):
                    
                    nb_phase = nb_phase + 1
                
                self.mesh_phase.append(nb_phase-1)
                
            else:
                self.mesh_phase.append(-1)

        phase, index0 = np.unique(np.array(self.mesh_phase), 
                                  return_index=True)
        _, index1 = np.unique(np.array(self.mesh_phase[::-1]),
                              return_index=True)
        
        index1 = len(self.mesh_phase) - 1 - index1
          
        if phase[0] == -1:  # -1 for none phase
            
            phase, index0, index1 = phase[1:], index0[1:], index1[1:]
            
        self.phase_cmpnt_there = array_indices(self.mesh_cmpnt_there, index0)
        self.phase_cmpnt_vmass = array_indices(self.mesh_cmpnt_vmass, index0)
        self.phase_abscoeff = array_indices(self.mesh_sam_abscoeff, index0)
        self.phase_yrange = [array_indices(self.mesh_y, [i, j]) for i, j in zip(index0, index1)]
        
    # Getters
    def get_absorption(self, Elims=None):

        """Absorption of each phase between energies Elims (keV, default [4, 26]).

        Returns
        -------
        abscoeff : list of 1D arrays (n_E,)
            linear absorption coefficients (1/mm), one per phase.
        energy : 1D array (n_E,)
            keV.
        yrange : list of (y_start, y_end)
            positions along the beam (mm) of the phases."""
        if Elims is None:
            Elims = [4, 26]

        yrange = [(y[0]-self.ystep, y[1]) for y in self.phase_yrange]
        
        abscoeff = [crop_curve(self.energy, c, *Elims)[1] for c in self.phase_abscoeff]
        
        energy, _ = crop_curve(self.energy, self.energy, *Elims)
        
        return abscoeff, energy, yrange
    
    def get_source_trans(self, Ei):
        
        """Transmitted beam versus position along the beam at energies Ei.

        Ei: list of float (keV), n energies. Returns (I, ysrc): I array (n, n_y), intensity at the energy of the
        grid closest to each Ei; ysrc array (n_y,) (mm). Computes the source (calc_source) if needed."""
        if not len(self.source_I):
         
            self.calc_source()
         
        res = []
         
        for E in Ei:
            idx = closest_value_idx(self.energy, E)
            res.append(self.source_I[:, idx])
             
        return np.array(res), self.source_ysrc      
    
    def get_source_fluo(self):
            
        """Fluorescence sources.

        Returns
        -------
        I : list of 1D arrays (n_y,)
            fluorescence intensity versus position along the beam, one per fluorescent element.
        ysrc : 1D array (n_y,), mm
        E : list of float
            energies of the K lines (keV).
        elements : list of str"""
        if not len(self.source_fluo_I):
         
            self.calc_source()
            
        return self.source_fluo_I, self.source_ysrc, self.source_fluo_E, self.source_fluo_elt
    
    def get_fluo_edges(self):
        
        """(K edge energies (keV), element symbols) of the fluorescent components: two lists"""
        Kedge = [e for i, e in enumerate(self.cmpnt_Kedge) if self.cmpnt_fluo[i]]
        
        Kelt = [e for i, e in enumerate(self.cmpnt_elt) if self.cmpnt_fluo[i]]
        
        return Kedge, Kelt
    
    # Core methods to model source profiles
    def calc_absorption(self, E):

        """linear absorption coefficient (1/mm) of the first phase at energy E (float or array, keV)"""
        abscoeff, energy, _ = self.get_absorption()

        return np.interp(E, energy, abscoeff[0])

    def calc_source(self, Esrc=None, Isrc=None):

        """Compute the transmitted beam and the fluorescence.

        Esrc, Isrc: incident spectrum as points (energies keV, intensities), linearly interpolated, 0 outside;
        default flat between 5 and 25 keV."""
        if Esrc is None:
            Esrc = [4.999, 25.001]

        if Isrc is None:
            Isrc = [1., 1.]

        self.source_ysrc = self.mesh_y
        
        self.source_energy = self.energy
        
        self.calc_source_trans(Esrc, Isrc)
        
        self.calc_source_fluo(Esrc, Isrc)
    
    def calc_source_trans(self, Esrc, Isrc):
        
        """source_I (n_y, n_E): incident spectrum (Esrc, Isrc) attenuated along the beam path in the sample (Beer-Lambert)"""
        I0 = np.interp(self.source_energy, Esrc, Isrc, left=0, right=0)
         
        arg = cumtrapz(np.array(self.mesh_sam_abscoeff), self.source_ysrc, axis=0, initial=0)

        # fixed depreciation proposed by R Freville
        # arg = spi.cumulative_trapezoid(np.array(self.mesh_sam_abscoeff), self.source_ysrc, axis=0, initial=0)
        
        # beer-lambert law: I = I0*exp(-rho.mu.length)
        self.source_I = np.array([I0])*np.exp(-arg)
    
    def calc_source_fluo(self, Esrc, Irsc):
        # /!\ must have computed first the transmitted source
        
        # calculate fluoresced intensity for each single component
        """K fluorescence of each fluorescent component versus position (source_fluo_I, source_fluo_E, source_fluo_elt),
        absorption of the phases at the line energies (source_fluo_mu, n_lines x n_phases) and phase thicknesses
        (source_fluo_dy, mm). Needs calc_source_trans first."""
        Ifluo, Efluo, cmpnt = [], [], []
         
        for i, elt in enumerate(self.cmpnt_elt):
             
            if self.cmpnt_fluo[i]:
                 
                Ifluo.append(fluo.calc_fluorescence(elt,
                                                    self.source_energy,
                                                    self.source_I,
                                                    self.mesh_cmpnt_vmass[:, i],
                                                    self.cmpnt_abscoeff[i]))
                Efluo.append(self.cmpnt_Kfluo[i])
                cmpnt.append(self.cmpnt_elt[i])
    
        self.source_fluo_elt = cmpnt  # list of fluorescent elements
        self.source_fluo_I = Ifluo   # list of fluorescence intensity
        self.source_fluo_E = Efluo  # list of K edge energies
        
        # TODO: dy as a function of position y in sample...
        # pre-compute absorption coeffs and lengths through sample
        self.source_fluo_mu = []
        
        for abscoeff in self.phase_abscoeff:
            
            mu = np.interp(self.source_fluo_E, self.energy, abscoeff)
            
            self.source_fluo_mu.append(mu)
            
        self.source_fluo_mu = np.transpose(self.source_fluo_mu)
            
        self.source_fluo_dy = [np.abs(y[1]-y[0]) for y in self.phase_yrange]

    # Plotting methods
    def plot_absorption(self, energy_lims=None, fontsize=14, show=True):

        """plot the absorption coefficient (1/mm) of the phases versus energy (energy_lims keV) with the K edges"""
        if energy_lims is None:
            energy_lims = [5., 25.]

        abscoeff, energy, yrange = self.get_absorption([energy_lims[0]-0.1,
                                                        energy_lims[1]+0.1])
        K_energy, K_elt = self.get_fluo_edges()
        
        fig = mplp.figure()
        ax = fig.add_subplot(111)
        
        # plot absorption
       
        ax.plot(energy, np.transpose(abscoeff), 'o-', linewidth=2)          
    
        ax.set_xlim(energy_lims)
        
        # plot K edges
        for E in K_energy:
            ax.plot([E, E], ax.get_ylim(), '--', linewidth=1)
    
        # labels
        xlabel = 'Energy (keV)'
        ylabel = 'Absorption coefficient (1/mm)'
        title = f'Absorption profile(s) of the sample \n number o'
        ax.set_xlabel(xlabel, fontsize=fontsize)
        ax.set_ylabel(ylabel, fontsize=fontsize)
        fig.suptitle(title, fontsize=fontsize+2)
        
        # legend
        lgd = []
        lgd.extend(["Absorption in y = [{}, {}]".format(*y) for y in yrange])
        lgd.extend(["K edge of {} at E = {} keV".format(e, E) for e, E in zip(K_elt, K_energy)])
        
        mplp.legend(lgd, loc='upper right', fontsize=fontsize)
    
        fig.show(show)
    
    def plot_source(self, Ei=None, fontsize=14, show=True):

        """plot the transmitted beam versus depth (mm) at energies Ei (keV, default 5 to 25 by 5)"""
        if Ei is None:
            Ei = [5, 10, 15, 20, 25]

        Isrc, ysrc = self.get_source_trans(Ei)
        
        fig = mplp.figure()
        
        # 2D plot
        ax1 = fig.add_subplot(111)
         
        ax1.plot(ysrc, Isrc.transpose())
        
        ax1.set_xlim(left=np.min(ysrc), right=np.max(ysrc))

        xlabel = 'depth (mm)'
        ylabel = 'Intensity'
        title = f'Secondary source profile `\n Npts {len(ysrc)}'
        
        ax1.set_xlabel(xlabel, fontsize=fontsize)
        ax1.set_ylabel(ylabel, fontsize=fontsize)

        ax1.legend(["E = {} keV".format(E) for E in Ei], 
                   loc='upper right', fontsize=fontsize)

        fig.suptitle(title, fontsize=fontsize+2)
    
        fig.show(show)

    def plot_source_3d(self, Ei=None, fontsize=14, show=True):

        """3D surface of the transmitted beam versus depth (mm) and energy (keV)"""
        if Ei is None:
            Ei = [5, 10, 15, 20, 25]

        # 3D plot
        fig = mplp.figure()
        
        ax2 = fig.add_subplot(111, projection='3d')
        
        E, ysrc = np.meshgrid(self.source_energy, self.source_ysrc)
        
        ax2.plot_surface(ysrc, E, self.source_I, linewidth=0, 
                         antialiased=False, cm=mpl.cm.coolwarm)
        
        xlabel = 'depth (mm)'
        ylabel = 'energy (keV)'
        zlabel = 'Intensity'
        title = 'Secondary source profile'
        
        ax2.set_xlabel(xlabel, fontsize=fontsize)
        ax2.set_ylabel(ylabel, fontsize=fontsize)
        ax2.set_zlabel(zlabel, fontsize=fontsize)
        
        fig.suptitle(title,   fontsize=fontsize+2)
    
        fig.show(show)

    def plot_source_fluo(self, fontsize=14, show=True):
        
        """plot the fluorescence intensity of each element versus depth (mm), normalized"""
        Ifluo, ysrc, Kfluo, Kelt = self.get_source_fluo()
            
        I0 = np.sum(Ifluo, axis=0).max()
        
        xlabel = 'Depth (mm)'
        ylabel = 'Intensity'
        title = 'Fluorescence profile(s) of the sample'
     
        fig = mplp.figure()
        ax = fig.add_subplot(111)
         
        ysrc_plot = np.append(np.array(ysrc), ysrc[-1]+1E-8)
        Ifluo_plot = [np.append(I, 0) for I in np.array(Ifluo)/I0] 
         
        ax.plot(ysrc_plot, np.transpose(Ifluo_plot), linewidth=2)
         
        ax.set_xlim(left=np.min(ysrc)-0.005, right=np.max(ysrc)+0.005)
         
        ax.set_xlabel(xlabel, fontsize=fontsize)
        ax.set_ylabel(ylabel, fontsize=fontsize)
        fig.suptitle(title,   fontsize=fontsize+2)
         
        mplp.legend(["{} - E = {} keV".format(elt, E) for elt, E in zip(Kelt, Kfluo)],
                    loc='upper right', fontsize=fontsize)
        
        fig.show(show)

# fast source creator
def new_source(material:str, thickness=None, ystep=0.001, angle=40.)->SecondarySource:

    """SecondarySource of one material (str) of the given thickness (mm, default 0.3), mesh step ystep (mm), beam angle
    (degrees)"""
    return SecondarySource(get_compo_from_mat(material, thickness), ystep, angle)

# Composition
def list_available_material()->List[str]:

    """names (list of str) of the predefined mixtures of dict_datamat.dict_mat"""
    return list(dm.dict_mat.keys())


def list_available_element():

    """element symbols (list of str) with absorption data"""
    return abso.list_available_element()


def list_available_all()->List[str]:

    """mixtures and elements (list of str) usable as sample components"""
    mat = list_available_material()

    for item in list_available_element():

        mat.append(item)

    return mat


def is_available_material(material:str)->bool:

    """True if material (str) is a predefined mixture"""
    return material in dm.dict_mat


def is_available_element(element:str)->bool:

    """True if element (str) has absorption data"""
    return abso.is_available_absorption(element)


def get_compo_from_mat(material:str, thickness:float=None, detail:bool=True):

    """Components of a sample made of one material.

    material: str; thickness: float (mm, default 0.3); detail: for a mixture, one component per element
    (True) or one for the mixture (False). Returns list of [name, [0, thickness], mass per volume g/cm3]."""
    if thickness is None:
        thickness = 0.3
    else:
        thickness = float(thickness)

    if is_available_element(material):

        compo = [[material, [0, thickness], dm.dict_density[material]]]

    elif is_available_material(material):

        mat = dm.dict_mat[material]

        if detail:

            compo = [[elt, [0, thickness], mat[1][i]*mat[2]] for i, elt in enumerate(mat[0])]

        else:

            compo = [[material, [0, thickness], mat[2]]]

    else:
        raise ValueError("Unknown element or material '{}'.".format(material))
        # compo = []

    print('results compo in get_compo_from_mat()', compo)
    return compo  


def get_density_from_mat(material:str)->float:

    """density (g/cm3, float) of an element or predefined mixture (str); ValueError if unknown"""
    if is_available_element(material):

        density = dm.dict_density[material]

    elif is_available_material(material):

        density = dm.dict_mat[material][2]

    else:
        raise ValueError("Unknown element or material '{}'.".format(material))
        # density = 0

    return density

# Test
if __name__ == '__main__':
      
    ini = [("Ge", [-0.2, -0.1], None),
           ("Ni", [0, 0.1], None),
           ("316L", [0.1, 0.3], None)]
    
    # ini = [("316L", [0, 0.3], None)]
    test = SecondarySource(arg=ini)
    
    test.calc_source()
    
    test.plot_source()

    mplp.show()
