#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Geometry of DAXM: detector pixels in the laboratory frame, wire axis and trajectory, path lengths of
the diffracted rays in the wire and in the sample.

Laboratory frame (mm): x horizontal, perpendicular to the incident beam; y along the incident beam;
z vertical, towards the detector (top detector geometry). Source points lie on the beam: (0, ysrc, 0).
Angles are in radians, lengths in mm. The numba kernels take 2D arrays laid out as (wire positions, depths)."""

__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'

import math, os, sys

import numpy as np
import numba as nb

radians = float

if sys.version_info < (3,8):
    print("WARNING. Could you better use a python version >= 3.8 please!")

if np.__version__ >= '1.20':
    from numpy.typing import NDArray
else:
    NDArray={float: float, int: int}

from typing import List, Tuple, Union, Iterable
class Iterable6float(Iterable[float]):
    """type hint: 6 floats (detector parameters distance, xcen, ycen, xbet, xgam, pixelsize)"""
    pass

class numpyArrayORList_N_float(Iterable[float]):
    """type hint: N floats (array or list)"""
    pass

class numpyArrayNx3(Iterable[float]):
    """type hint: array of 3D points"""
    pass

class numpyArray3float(Iterable[float]):
    """type hint: array of 3 floats (a 3D vector)"""
    pass

def transf_pix_to_coo(ccd_parameters: Iterable6float,
                       xcam:numpyArrayORList_N_float,
                       ycam:numpyArrayORList_N_float)->numpyArrayNx3:
    """Transform image pixel coordinates to laboratory coordinates

    ccd_parameters: 6 parameters describing geometry of detector:
    distance_detector_sample (mm), xcen (pix), ycen (pix), xbet (radians), xgam (radians), pixelsize (mm)
    (as StaticPointScan.get_ccd_params(); the angles of a .det file are in degrees: convert them)

    xcam, ycam: pixel coordinates, scalars or 1D arrays of the same length N

    laboratory frame is defined as:
    x perp to incoming beam,
    y // incoming beam,
    z pointing towards detector and perp to incimoing beam

    Returns ndarray of shape (3,) for scalar inputs, (3, N) for arrays: x, y, z (mm) of the pixels"""
    if len(ccd_parameters)<6:
        raise ValueError(f'ccd_parameters "{ccd_parameters}" must have at least 6 elements')

    # if not isinstance(xcam, (int, np.int64, float)):
    #     if len(xcam)!=len(ycam):
    #         raise ValueError(f'xcam and ycam don t have the same nb of elements: {len(xcam)},{len(ycam)}')
    
    detect, xcen, ycen, xbet, xgam, pixelsize = ccd_parameters

    cosbeta = np.cos(math.pi / 2. - xbet)
    sinbeta = np.sin(math.pi / 2. - xbet)

    cosgam = np.cos(- xgam )
    singam = np.sin(- xgam )

    xcam1 = (xcam - xcen) * pixelsize
    ycam1 = (ycam - ycen) * pixelsize

    xca0 = cosgam * xcam1 - singam * ycam1
    yca0 = singam * xcam1 + cosgam * ycam1

    xO = 0.
    yO = detect * cosbeta
    zO = detect * sinbeta

    xOM = xca0
    yOM = yca0 * sinbeta
    zOM = -yca0 * cosbeta

    # IMlab = IOlab + OMlab
    xlab = xO + xOM
    ylab = yO + yOM
    zlab = zO + zOM

    return np.array([xlab, ylab, zlab])


def transf_vect_to_pix(ccd_parameters, vect, ysrc=0):
    """Calculate the pixel coordinates where a given X-ray would hit the detector
    
    NOT USED"""
    detect, xcen, ycen, xbet, xgam, pixelsize = ccd_parameters

    cosbeta = np.cos(math.pi / 2. - xbet)
    sinbeta = np.sin(math.pi / 2. - xbet)

    cosgam = np.cos( -xgam )
    singam = np.sin( -xgam )

    n  = np.array([0., cosbeta, sinbeta])
    Dc = detect * n

    Y = np.array([0, ysrc, 0])

    ksi = np.divide( np.dot(Dc -Y, n) , np.dot(vect, n))

    xOM = Y[0] + ksi * vect[0] - Dc[0]
    yOM = Y[1] + ksi * vect[1] - Dc[1]
    zOM = Y[2] + ksi * vect[2] - Dc[2]

    xca0 = xOM
    yca0 = (yOM + zOM) / (sinbeta - cosbeta)

    xcam1 = cosgam * xca0 + singam * yca0
    ycam1 = -singam * xca0 + cosgam * yca0

    return xcam1 / pixelsize + xcen, ycam1 / pixelsize + ycen


def calc_ray_length(ccd_parameters, ysrc, xcam, ycam):
    """Calculate the length of a given X-ray from sample to detector
    
    NOT USED"""
    detect, xcen, ycen, _, _, pixelsize = ccd_parameters

    dx = (xcam-xcen)*pixelsize
    dy = ysrc-(ycam-ycen)*pixelsize
    dz = detect

    lray = np.sqrt(dy**2 + dz**2 + dx**2)

    return lray


def calc_solid_angle_coeff(ccd_parameters, xcam, ycam):
    """Evaluate the solid angle correction for a detector pixel
    
    NOT USED"""
    detect = ccd_parameters[0]

    lray = calc_ray_length(ccd_parameters, 0, xcam, ycam)

    return (detect/lray)**3 # 2 for spherical wave + 1 for plane detector


# Wire geometry
def calc_axis(f1:radians, f2:radians)->numpyArray3float:
    """Return the 3D axis vector of a wire"""
    return  np.array([np.cos(f1) * np.cos(f2), np.sin(f1)  * np.cos(f2), -np.sin(f2)])


def calc_traj(u1:radians, u2:radians)->numpyArray3float:
    """Return the translation vector of a wire"""
    return np.array([ -np.sin(u1) * np.cos(u2), np.cos(u1) * np.cos(u2), np.sin(u2)])  


@nb.jit(nb.float64[:, :](nb.float64, nb.float64, nb.float64, nb.float64[:],
                         nb.float64[:], nb.float64[:, :], nb.float64[:, :], nb.float64[:]),
        nopython=True, cache=True)
def calc_wire_abslength(R, h, p0, axis, traj, p, ysrc, Pcam):
    # components of OwY vector
    """Length (mm) of the path of diffracted rays inside a circular wire (numba kernel).

    Parameters
    ----------
    R, h, p0 : float
        wire radius, height of the wire axis above the beam at motor position p0, and that reference
        motor position (mm).
    axis : ndarray, shape (3,)
        unit vector of the wire axis (see ``calc_axis``).
    traj : ndarray, shape (3,)
        unit vector of the wire translation (see ``calc_traj``).
    p : ndarray of float64, shape (n_p, 1)
        wire motor positions (mm).
    ysrc : ndarray of float64, shape (1, n_y)
        depths of the source points along the beam (mm).
    Pcam : ndarray of float64, shape (3,)
        point of the detector pixel in the laboratory frame (mm), from ``transf_pix_to_coo``.

    Returns
    -------
    ndarray, shape (n_p, n_y)
        chord length in the wire of the ray from (0, ysrc, 0) to Pcam, for each wire position and depth;
        0 where the ray misses the wire."""
    dp = (p - p0)
    Ox = dp * traj[0]
    Oy = dp * traj[1]
    Oz = h + dp * traj[2]
    OYx, OYy, OYz = -Ox, ysrc - Oy, -Oz

    # components of v = YP / |YP|
    vx, vy, vz = Pcam[0], Pcam[1] - ysrc, Pcam[2]
    vn = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
    vx, vy, vz = vx / vn, vy / vn, vz / vn

    # cross product v.f
    vfx = vy * axis[2] - vz * axis[1]
    vfy = vz * axis[0] - vx * axis[2]
    vfz = vx * axis[1] - vy * axis[0]
    vf2 = vfx ** 2 + vfy ** 2 + vfz ** 2

    # cross product OY.f
    Ofx = OYy * axis[2] - OYz * axis[1]
    Ofy = OYz * axis[0] - OYx * axis[2]
    Ofz = OYx * axis[1] - OYy * axis[0]
    Of2 = Ofx ** 2 + Ofy ** 2 + Ofz ** 2

    # calculate A, B, C and Delta  in  A*d^2 + B*d + C = 0
    A = vf2

    B = 2. * (Ofx * vfx + Ofy * vfy + Ofz * vfz)

    C = Of2 - R ** 2

    Delta = B ** 2 - 4. * A * C

    # traveled distance in the wire = difference between solutions = sqrt(delta)/a
    abslength = np.divide(np.sqrt(np.maximum(Delta, 0.)), A)

    return abslength


# Sample geometry
@nb.jit(nb.float64[:, :](nb.float64, nb.float64[:, :], nb.float64[:], nb.boolean),
        nopython=True, cache=True)
def calc_sample_abslength(surface_angle, ysrc, pcam, relative=False):
    """Calculate the distance traveled in the sample by a given X-ray"""
    tmp1 = np.sqrt(pcam[0] ** 2 + pcam[2] ** 2 + (pcam[1] - ysrc) ** 2)
    tmp2 = pcam[2] * math.cos(surface_angle) + math.sin(surface_angle) * (ysrc - pcam[1])

    if relative:
        return math.sin(surface_angle) * np.divide(tmp1, tmp2)

    else:
        return math.sin(surface_angle) * ysrc * np.divide(tmp1, tmp2)
