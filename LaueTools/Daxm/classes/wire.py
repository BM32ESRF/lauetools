#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Circular wire of a DAXM scan: geometry (radius, axis, trajectory, height, offset), material
absorption, and the ray-wire calculations used by calibration and depth reconstruction.

Laboratory frame (mm): x horizontal, perpendicular to the incident beam; y along the incident beam;
z vertical, towards the detector (top detector geometry). Source points lie on the beam: (0, ysrc, 0).
Wire parameters: R radius (mm); f1, f2 angles of the wire axis (rad); u1, u2 angles of the trajectory (rad);
h height of the wire axis above the beam at motor position p0 (mm); p0 reference motor position (mm).
At motor position p the wire axis passes through ((p - p0) * traj + (0, 0, h))."""
__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'

import os, sys

import math
import numpy as np
import json

from scipy import optimize as spo
from numba import jit, prange
from typing import Optional



import matplotlib.pylab as mplp

import LaueTools.Daxm.material.absorption as abso
import LaueTools.Daxm.material.dict_datamat as dm
import LaueTools.Daxm.modules.geometry as geom

if sys.version_info < (3,8):
    print("WARNING. Could you better use a python version >= 3.8 please!")

if np.__version__ >= '1.20':
    from numpy.typing import NDArray
else:
    NDArray={float: float, int: int}

from typing import List, Tuple, Union, Dict, Iterable

keV=float


def to_float(value)->float:
    """plain python float of a number, a numpy scalar or a one-element array"""
    return float(np.asarray(value).item())


def float_params(params:Dict)->Dict:
    """copy of a dict of wire parameters with plain python floats for its numbers ('material' kept)"""
    return {key: (val if key == 'material' or isinstance(val, str) else to_float(val))
            for key, val in params.items()}


def new_dict(material="W", R=0.025, h=1., p0=0., f1=0., f2=0., u1=0., u2=0., include_material=True)->Dict:
    """create dict of input parameters including of not the item of key 'material' """
    R, h, p0, f1, f2, u1, u2 = (to_float(v) for v in (R, h, p0, f1, f2, u1, u2))
    if include_material:
        return {'material': material,
                'R': R,
                'h': h,
                'p0': p0,
                'f1': f1,
                'f2': f2,
                'u1': u1,
                'u2': u2}
    else:
        return {'R': R,
                'h': h,
                'p0': p0,
                'f1': f1,
                'f2': f2,
                'u1': u1,
                'u2': u2}


def new_dict_traj(u1=0., u2=0.)->Dict:
    """dict of the wire trajectory angles {'u1': float, 'u2': float} (radians), values as plain floats"""
    return {'u1': to_float(u1),
            'u2': to_float(u2)}


def load_dict(filename, directory="", material:str=None)->Dict:
    """
    Load a dict of input parameters from a [ .calib ] file (either json or plain text)

    Parameters
    ----------
    filename : str
        name of the file to be loaded 
    directory : str
        directory where the file is located. default is current directory
    material : str, optional
        if the file is a plain text, the material name. default is None

    Notes
    -----
    In the file, the angles paramters (f1 f2 u1 u2) are  in degrees

    Returns
    -------
    wire_dict : dict
        dict of input parameters
    """
    filedir = os.path.join(directory, filename)

    try:
        with open(filedir, 'r') as pfile:
            wire_dict = new_dict(**json.load(pfile))

    except ValueError:
        par = np.loadtxt(filedir)
        wire_dict = new_dict(R=par[0], h=par[2], p0=par[1],
                             f1=math.radians(par[3]), f2=math.radians(par[4]),
                             u1=math.radians(par[5]), u2=math.radians(par[6]),
                             material=material)

    return wire_dict


def save_dict(wire_dict:dict, filename, directory=""):
    """Write the dict scan to file (json)."""
    filedir = os.path.join(directory, filename)

    with open(filedir, 'w') as pfile:
        pfile.write(json.dumps(wire_dict, indent=1))


def list_available_material():
    """list of str: names of materials with absorption data (predefined mixtures of dict_datamat.dict_mat
    and elements of material/data/*.txt)"""
    mat = list(dm.dict_mat.keys())

    for item in abso.list_available_element():
        mat.append(item)

    return mat


def gen_wires_grid(material:str, qty:int, incl:float, spacing:float,
                   traj:float, radius:float, height:float, offset:float)->List:
    """
    Generate a list of wire parameters for a grid of circular wires.

    Parameters
    ----------
    material : str
        material name
    qty : int
        number of wires
    incl : float
        inclination angle of the wires (degrees) wrt to horizontal direction
    spacing : float
        spacing between the wires (mm)
    traj : float
        angle of the trajectory (degrees) wrt to horizontal direction
    radius : float
        radius of the wires (mm)
    height : float
        height of the wire (mm)
    offset : float
        offset of the wire (mm) along the trajectory

    Returns
    -------
    wires : list of lists
        list of wire parameters (material, radius, height, offset)
    """
    
    assert qty > 0

    sinIncl = math.sin(math.radians(float(incl)))
    cosIncl = math.cos(math.radians(float(incl)))

    sinTraj = math.sin(math.radians(float(traj)))
    cosTraj = math.cos(math.radians(float(traj)))

    if int(incl) == int(traj):
        h = [0.] * qty
        p0 = [-spacing * i for i in range(qty)]
    elif int(incl) == 0 and int(traj) == 40:
        h = [-spacing * i * sinTraj / cosTraj for i in range(qty)]
        p0 = [-spacing * i / cosTraj for i in range(qty)]
    else:
        h = [spacing * i * sinIncl for i in range(qty)]
        p0 = [-spacing * i * cosIncl for i in range(qty)]

    p0 = p0 - np.mean(p0) + offset
    h = h - np.mean(h) + height

    wires = [[material, float(radius), float(hi), float(p0i)] for p0i, hi in zip(p0, h)]

    return wires


class CircularWire:
    """Circular wire class"""
    # Constructors
    def __init__(self, material='W', R=0.025, f1=0., f2=0., u1=0., u2=0., h=1., p0=0.):

        # Attributes related to the material
        self.material = None
        self.absfun_coeff = None
        self.absfun_energy = None

        self.set_material(material)

        # Attributes describing geometry
        self.R:float = None
        self.f1:float = None
        self.f2:float = None
        self.u1:float = None
        self.u2:float = None
        self.h:float = None
        self.p0:float = None
        self.axis = None
        self.traj = None

        self.set_par(R, f1, f2, u1, u2, h, p0)

    @classmethod
    def load(cls, filename, directory=""):

        """CircularWire built from a wire file (json or plain text, see ``load_dict``)"""
        return cls(**load_dict(filename, directory=directory))

    # Methods to set and modify properties of the wire
    def set(self, R, f1, f2, u1, u2, h, p0, material):

        """set all geometrical parameters (see ``set_par``, radians and mm) and, if not None, the material (str)"""
        self.set_par(R, f1, f2, u1, u2, h, p0)

        if material is not None:
            self.set_material(material)

    def set_fromfile(self, filename, directory=""):

        """set the parameters from a wire file (json or plain text, see ``load_dict``)"""
        self.set(**load_dict(filename, directory=directory))

    def set_par(self, R:float, f1:float, f2:float, u1:float, u2:float, h:float, p0:float, material=None, verbose=0):
        """Set the geometry of the wire.

        Parameters
        ----------
        R : float
            radius (mm).
        f1, f2 : float
            angles of the wire axis (radians).
        u1, u2 : float
            angles of the wire trajectory (radians).
        h : float
            height of the wire axis above the beam at motor position p0 (mm).
        p0 : float
            reference motor position (mm).
        material : str, optional
            ignored here (see ``set_material``).
        verbose : int
            > 0 prints the values.

        Numbers may be python floats, numpy scalars or one-element arrays (converted to float)."""
        if verbose>0:
            print('In set_par(), R, f1, f2, u1, u2, h, p0', R, f1, f2, u1, u2, h, p0)
        R, f1, f2, u1, u2, h, p0 = (to_float(v) for v in (R, f1, f2, u1, u2, h, p0))
        self.set_radius(R)

        self.set_axis(f1, f2)

        self.set_traj(u1, u2)

        self.set_pos(h, p0)

    def set_material(self, material:str):

        """Set the wire material (str: element symbol such as 'W', or a mixture of dict_datamat.dict_mat)
        and load its linear absorption coefficient (1/mm) versus energy (keV) in absfun_coeff, absfun_energy
        (1D arrays of the same length, 1 to 30 keV by 0.01 keV)."""
        self.material = material

        abscoeff, energy, _ = abso.calc_absorption(material, absolute=True)

        self.absfun_coeff = abscoeff

        self.absfun_energy = energy

    def set_radius(self, R:float):

        """set the wire radius R (float, mm)"""
        self.R = R

    def set_axis(self, f1=0., f2=0.):

        """set the wire axis from angles f1, f2 (radians); self.axis: ndarray shape (3,), unit vector"""
        self.f1, self.f2 = f1, f2

        self.axis = geom.calc_axis(f1, f2)

    def set_axis_deg(self, f1=0., f2=0.):

        """set the wire axis from angles f1, f2 in degrees"""
        self.set_axis(math.radians(f1), math.radians(f2))

    def set_traj(self, u1=0., u2=0.):

        """set the wire trajectory from angles u1, u2 (radians); self.traj: ndarray shape (3,), unit vector"""
        self.u1, self.u2 = u1, u2

        self.traj = geom.calc_traj(u1, u2)

    def set_traj_deg(self, u1=0., u2=0.):

        """set the wire trajectory from angles u1, u2 in degrees"""
        self.set_traj(math.radians(u1), math.radians(u2))

    def set_height(self, h:float):

        """set h (float, mm): height of the wire axis above the beam at motor position p0"""
        self.h = h

    def set_offset(self, p0:float=0.):

        """set p0 (float, mm): motor position at which the wire axis is at height h above the beam"""
        self.p0 = p0

    def set_pos(self, h:float, p0=0.):

        """set the height h and the reference motor position p0 (floats, mm)"""
        self.set_height(h)

        self.set_offset(p0)

    # Methods to get attribute values
    def get_radius(self):

        """wire radius R (float, mm)"""
        return self.R

    def get_material(self):

        """wire material name (str)"""
        return self.material

    # Methods for geometry calculations
    def calc_position(self, p):
        """Calculate the reference point coordinates at motor position p"""
        dp = (p - self.p0)

        Ox = dp * self.traj[0]
        Oy = dp * self.traj[1]
        Oz = self.h + dp * self.traj[2]

        return Ox, Oy, Oz


    
    def calc_crosslength(self, pw, ysrc:float, Pcam):


        #Calculate the length of the segment travelled in the wire by a given X-ray
        # wire positions
        """
        Calculate the length of the segment travelled in the wire by a given X-ray as function of 

        Parameters
        ----------
        pw : np.array[float]
            Wire positions
        ysrc : float, Depth position
        Pcam  : pixel coordinates on detector

        Returns
        -------
        abslength : np.array[float]
            Length travelled in the wire by the X-ray
        """
        pw = np.reshape(pw, (-1, 1))
        # depth positions
        ysrc = np.reshape(ysrc, (1, -1))

        # components of OwY vector
        OYx, OYy, OYz = self.calc_position(pw)
        OYx, OYy, OYz = -OYx, ysrc - OYy, -OYz

        # components of v = YP / |YP| 
        vx, vy, vz = Pcam[0], Pcam[1] - ysrc, Pcam[2]
        vn = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
        vx, vy, vz = vx / vn, vy / vn, vz / vn

        # cross product v.wire axis
        vfx = vy * self.axis[2] - vz * self.axis[1]
        vfy = vz * self.axis[0] - vx * self.axis[2]
        vfz = vx * self.axis[1] - vy * self.axis[0]
        vf2 = vfx ** 2 + vfy ** 2 + vfz ** 2

        # cross product OY.wire axis
        Ofx = OYy * self.axis[2] - OYz * self.axis[1]
        Ofy = OYz * self.axis[0] - OYx * self.axis[2]
        Ofz = OYx * self.axis[1] - OYy * self.axis[0]
        Of2 = Ofx ** 2 + Ofy ** 2 + Ofz ** 2

        # calculate A, B, C and Delta  in  A*d^2 + B*d + C = 0
        A = vf2

        B = 2. * (Ofx * vfx + Ofy * vfy + Ofz * vfz)

        C = Of2 - self.R ** 2

        Delta = B ** 2 - 4. * A * C

        # traveled distance in the wire = difference between solutions = sqrt(delta)/a
        abslength = np.divide(np.sqrt(np.maximum(Delta, 0)), A)

        return abslength

    def calc_distance_to(self, p, ysrc:"np.array[float]", Pcam:"np.array[float]"):
        """Calculate the shortest distance between the wire axis and a given incoming X-ray beam"""
        # wire positions
        p = np.reshape(p, (-1, 1))
        # depth positions array
        ysrc = np.reshape(ysrc, (1, -1))

        # components of OwY vector
        OYx, OYy, OYz = self.calc_position(p)
        OYx, OYy, OYz = -OYx, ysrc - OYy, -OYz

        # components of v = YP / |YP| 
        vx, vy, vz = Pcam[0], Pcam[1] - ysrc, Pcam[2]
        vn = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
        vx, vy, vz = vx / vn, vy / vn, vz / vn

        # cross product v.f
        vfx = vy * self.axis[2] - vz * self.axis[1]
        vfy = vz * self.axis[0] - vx * self.axis[2]
        vfz = vx * self.axis[1] - vy * self.axis[0]
        vf2 = vfx ** 2 + vfy ** 2 + vfz ** 2

        # distance rays and wire axis
        return np.divide(np.fabs(OYx * vfx + OYy * vfy + OYz * vfz), np.sqrt(vf2)) - self.R

    # intersect_ray_axis
    def intersect_ray_axis(self, ysrc:float, Pcam: "np.array[float]"):
        """Calculate the physical motor position (from SPEC of BLISS command) at which a given X-ray [from sample (at `ysrc`) to 3D pt on detector plane (`Pcam`)],intersect the wire center
        
        :param Pcam: np.array, 3 elements
        """
        Y = np.array([0, ysrc, 0])
        Oh = np.array([0, 0, self.h])

        # solve Y + e1*v = Ow + e2*f
        # as A*x = B
        # with e1, e2, p as unknowns

        # write A
        v = Pcam - Y
        v = v / np.linalg.norm(v)

        A = np.array([v, -self.axis, -self.traj])

        # write B
        B = Oh - Y - self.p0 * self.traj

        # result [tmp1, tmp2, p]
        x = np.linalg.solve(A.transpose(), B)

        return x[2]

    # intersect_ray_frontback
    def intersect_ray_fronts(self, ysrc, Pcam):
        """Calculate the 2 motor positions at which a given X-ray will intersect tangently the wire surface
        
        :param ysrc: array of distance from sample surface to a pt in sample depth (along the beam)
        """
        # depth positions vectors (// to [0., 1., 0.] )
        ysrc = np.reshape(ysrc, (-1, 1))
        Y = ysrc * np.array([[0., 1., 0.]])

        # ray vectors
        v = np.array([Pcam]) - Y
        v = v / np.linalg.norm(v, axis=1, keepdims=True)

        # prepare calculations
        fv = np.cross(np.array([self.axis]), v)
        fvu = np.sum(fv * np.array([self.traj]), axis=1, keepdims=True)

        H = Y - np.array([self.calc_position(0)])
        fvH = np.sum(fv * H, axis=1, keepdims=True)

        # equation coefficients A*p^2 + B*p + C = 0
        A = fvu ** 2
        B = -2. * np.sum(fvH * fvu, axis=1, keepdims=True)
        C = fvH * fvH - np.sum(fv * fv, axis=1, keepdims=True) * self.R ** 2

        A, B, C = np.sign(A) * A, np.sign(A) * B, np.sign(A) * C

        # solutions
        Delta = B ** 2 - 4. * A * C

        pback = 0.5 * (-B + np.sqrt(Delta)) / A
        pfront = 0.5 * (-B - np.sqrt(Delta)) / A

        return pfront.squeeze(), pback.squeeze()

    def mask_fronts(self, p, Pcam):
        """Calculate yfront and yback along the beam (ybeam) in sample depth unit where the two lines from a given pixel are tangent to the circualr wire"""
        # wire positions
        p = np.reshape(p, (-1, 1))

        Ow = self.calc_position(p.squeeze())
        Ow = np.array(Ow).transpose()

        OwP = np.array([Pcam]) - Ow

        # cross products
        fey = np.cross(self.axis, np.array([0, 1., 0]))
        fP = np.cross(self.axis, np.array(Pcam))

        # mixed products
        feyOwP = np.sum(np.array([fey]) * OwP, axis=1, keepdims=True)
        fPOwP = np.sum(np.array([fP]) * OwP, axis=1, keepdims=True)

        # equation coefficients A*p^2 + B*p + C = 0
        R2 = self.R ** 2
        A = feyOwP ** 2 - np.sum(fey * fey) * R2
        B = -2. * fPOwP * feyOwP + 2. * np.dot(fey, fP) * R2
        C = fPOwP ** 2 - np.sum(fP * fP) * R2

        A, B, C = np.sign(A) * A, np.sign(A) * B, np.sign(A) * C

        # solutions
        Delta = B ** 2 - 4. * A * C

        yfront = 0.5 * (-B + np.sqrt(Delta)) / A
        yback = 0.5 * (-B - np.sqrt(Delta)) / A

        return yfront.squeeze(), yback.squeeze()

    def is_crossed(self, p, ysrc, Pcam):
        """Test if the wire is crossed by a given X-ray"""
        return self.calc_distance_to(p, ysrc, Pcam) > self.R

    # Methods related to material absorption and transmission
    def calc_abscoeff(self, energy):
        """Calculate and interpolate the energy-absorption function of the constituent material"""
        return np.interp(energy, self.absfun_energy, self.absfun_coeff)

    def calc_transmission(self, pw: np.ndarray, ysrc: float, Pcam: "pt3D", energy: keV = None, abscoeff: float = None) -> float:
        """
        Calculate the transmission rate of an X-ray through the wire.

        Parameters
        ----------
        pw : np.ndarray
            Wire positions.
        ysrc : float
            single depth position.
        Pcam : pt3D
            Single 3D coordinates of a pixel on the detector.
        energy : float, optional
            Energy of the X-ray. If None, default energy is used.
        abscoeff : float, optional
            Absorption coefficient of the X-ray. If None, it is calculated based on energy.

        Returns
        -------
        float
            Transmission rate of the X-ray.
        """
        if abscoeff is None:
            abscoeff = self.calc_abscoeff(energy)

        length = self.calc_crosslength(pw, ysrc, Pcam)

        return np.exp(-abscoeff * length)

    # Methods used to plot stuff
    def plot_transmission(self, energy=None, fontsize=14, label=None, fig=None, show=True):

        """Plot the transmission exp(-mu * chord) across the wire versus the distance from its axis (um).

        Parameters
        ----------
        energy : list of float, optional
            energies (keV), default [5, 10, 15, 20, 25].
        fontsize : int
        label : str, optional
            name of the wire in the title.
        fig : matplotlib Figure, optional
            figure to draw in (new one if None).
        show : bool
            call fig.show()."""
        if energy is None:
            energy = [5., 10., 15., 20., 25.]

        # data
        coeff = self.calc_abscoeff(energy)

        R = self.get_radius()

        x = np.arange(0, R + 0.0001, 0.0001)

        yy = [np.exp(-c * 2. * np.sqrt(R ** 2 - x ** 2)) for c in coeff]

        # plot
        if fig is None:
            fig = mplp.figure()
            ax = fig.add_subplot(111)
        else:
            ax = fig.gca()

        if label is None:
            label = 'the ' + self.get_material() + ' wire'

        title = 'Transmission profile of ' + label

        xlabel = 'Distance from wire axis (um)'

        ylabel = 'Transmitted intensity I/I0'

        lgd = ["%d keV" % e for e in energy]

        ax.plot(x * 1000, np.transpose(yy), linewidth=2)

        ax.set_xlim(0, 1000 * R + 5)

        ax.set_xlabel(xlabel, fontsize=fontsize)
        ax.set_ylabel(ylabel, fontsize=fontsize)

        fig.suptitle(title, fontsize=fontsize + 2)
        mplp.legend(lgd, loc='upper left', fontsize=fontsize)

        if show:
            fig.show()

# End of class wire

# --- Numba-optimized calc_crosslength ---


@jit(nogil=True, fastmath=True)
def calc_crosslength_optimized(pw: np.ndarray, ysrc: float, Pcam: np.ndarray, wire_axis: np.ndarray, wire_R: float) -> float:
    """
    Numba-optimized version of calc_crosslength.
    Assumes pw is a 1D array of shape (3,), Pcam is a 1D array of shape (3,),
    and wire_axis is a 1D array of shape (3,).
    """
    # Extract components of pw (no reshape needed)
    pw_x, pw_y, pw_z = pw[0], pw[1], pw[2]

    # OY = Ysrc - pw (vector from pw to ysrc)
    OYx, OYy, OYz = -pw_x, ysrc - pw_y, -pw_z

    # Components of v = YP / |YP|
    vx, vy, vz = Pcam[0], Pcam[1] - ysrc, Pcam[2]
    vn = np.sqrt(vx**2 + vy**2 + vz**2)
    vx, vy, vz = vx / vn, vy / vn, vz / vn

    # Cross product v × wire_axis
    vfx = vy * wire_axis[2] - vz * wire_axis[1]
    vfy = vz * wire_axis[0] - vx * wire_axis[2]
    vfz = vx * wire_axis[1] - vy * wire_axis[0]
    vf2 = vfx**2 + vfy**2 + vfz**2

    # Cross product OY × wire_axis
    Ofx = OYy * wire_axis[2] - OYz * wire_axis[1]
    Ofy = OYz * wire_axis[0] - OYx * wire_axis[2]
    Ofz = OYx * wire_axis[1] - OYy * wire_axis[0]
    Of2 = Ofx**2 + Ofy**2 + Ofz**2

    # Quadratic equation: A*d² + B*d + C = 0
    A = vf2
    B = 2.0 * (Ofx * vfx + Ofy * vfy + Ofz * vfz)
    C = Of2 - wire_R**2
    Delta = B**2 - 4.0 * A * C

    # Traveled distance in the wire
    if A == 0:
        return 0.0
    abslength = np.sqrt(np.maximum(Delta, 0.0)) / A
    return abslength


# --- Numba-optimized calc_transmission ---
@jit(nogil=True, fastmath=True)
def calc_transmission_optimized(pw: np.ndarray, ysrc: float, Pcam: np.ndarray, wire_axis: np.ndarray, wire_R: float, abscoeff: float) -> float:
    """
    Numba-optimized version of calc_transmission.
    """
    length = calc_crosslength_optimized(pw, ysrc, Pcam, wire_axis, wire_R)
    return np.exp(-abscoeff * length)
