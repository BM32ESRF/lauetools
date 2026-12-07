#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Wire calibration of DAXM (base class Calib): fit of the wire parameters (radius, height, offset, axis
and trajectory angles) so that simulated wire-scan profiles of selected pixels match the measured ones.

Model of a profile of pixel i: I_sim(p) = kM_i * sum over energy components k of the integral over the
source depth y of I0_k(y) * exp(-mu_k * chord(p, y)) + km_i, with chord the path length in the wire
(geometry.calc_wire_abslength), I0_k(y) given by the sample model (source.SecondarySource) and kM_i,
km_i a scale and an offset per pixel, fitted too.

Variables of the fit (keys): 'R' radius of each wire, 'Re' one radius for all wires, 'h', 'p0' (mm), 'f1',
'f2' (axis angles), 'u1', 'u2' (trajectory angles, shared by the wires), 'dm' depth limit of the source
(mm). Angles are in radians inside, in degrees in files, bounds and reports. Subclasses: CalibFluo
(fluorescence of the sample), CalibDiff (Laue spots, one energy per spot)."""
__author__ = "Loic Renversade, CRG-IF BM32 @ ESRF"
__version__ = '$Revision$'

import os
import json

try:
    from typing import Union, Dict, List, Tuple
except ImportError:
    pass

import math
import numpy as np

# np.trapz was renamed np.trapezoid in numpy 2.0 (np.trapz removed later)
trapezoid = getattr(np, "trapezoid", None) or np.trapz
import scipy.optimize as spo
from pathlib import Path

import LaueTools.Daxm.classes.scan as myscan
import LaueTools.Daxm.classes.source as mysrc
import LaueTools.Daxm.classes.wire as mywire

import LaueTools.Daxm.modules.geometry as geom
import LaueTools.Daxm.material.absorption as abso
import LaueTools.Daxm.modules.calibration as calib

from LaueTools.Daxm.utils.path import add_extension
from LaueTools.Daxm.utils.colors import gen_colormap


# Class definitions
class CalibError(Exception):
    """error raised by Calib.print_msg(..., mode='F')"""
    pass


class Calib:
    """General calibration class"""

    # Constructors and initialization
    def __init__(self, scan, sample, verbose=True):

        self.verbose = verbose

        self.print_msg("Creating class instance...")

        # input
        self.arg_scan = scan
        self.arg_src = sample

        # calibration model
        self.scan = None  # type: Union[myscan.PointScan, myscan.LineScan, myscan.MeshScan]
        self.model_src = None  # type: mysrc.SecondarySource
        self.model_geo = []
        self.model_wire = []

        # experimental data
        self.data_XYcam = []
        self.data_qty = 0
        self.data_pw = []
        self.data_I = []
        self.data_span = 5
        self.data_hbs = [2, 0]

        # pre-compute
        self.exp_Pcam = []
        self.exp_wire = []
        self.exp_pw = []
        self.exp_I = []
        self.exp_size = 0
        self.exp_qty = 0
        self.sim_I0 = []
        self.sim_I = []
        self.src_y = []
        self.src_I = []
        self.src_E = []
        self.src_mu = []
        self.wire_par = []
        self.wire_mu = []

        # optimization stuff
        self.opt_wire = []
        self.opt_var = []
        self.opt_bnd = []
        self.opt_fun = []
        self.opt_algo = []
        self.opt_residuals = []
        self.opt_objfun = None

        self.var_ini = []
        self.var_cur = []
        self.var_lut = []
        self.var_x0 = []  # absolute values for refinement
        self.var_lb = []  # absolute lower boundaries values for refinement
        self.var_ub = []  # absolute upper boundaries values
        self.var_key = []
        self.var_kM = []
        self.var_km = []
        self.var_dm = 0.
        self.var_bnd = {'Re': [-0.010, 0.010],
                        'R': [-0.010, 0.010],
                        'p0': [-0.5, 0.5],
                        'h': [-0.5, 0.5],
                        'f1': [-5., 5.],
                        'f2': [-5., 5.],
                        'u1': [-5., 5.],
                        'u2': [-5., 5.], }

        self.inp_wire = ''
        self.inp_sam = ''
        self.inp_data = ''

        # history and results

        self.log_qty = 0
        self.log_select = -1

        self.log_opt = []
        self.log_var = []
        self.log_wdict = []
        self.log_wlist = []
        self.log_err = []
        self.log_dm = []
        self.log_err_dm = []
        self.log_sim_I = []
        self.log_sim_kM = []
        self.log_sim_km = []
        self.log_fval = []
        self.log_gof = []

    # --- ~~~~~~~ initializers ~~~~~~~
    def init(self):

        # init from args
        """read the arguments (scan, sample), set up the geometrical model and the log; called by the subclasses"""
        self.treat_args()

        self.init_model()

        self.init_log()

        self.print_msg("Ready to work.")
        # End of __init__

    def treat_args(self):

        """load the scan (moved to its central point) and the sample model from the constructor arguments"""
        self.print_msg("- Reading arguments...")
        # scan
        self.print_msg("  loading and centering scan...", mode='I')

        self.scan = myscan.new_scan(self.arg_scan, verbose=False)

        self.scan.goto_centre()

        if self.scan is None:

            self.print_msg("   failed to load scan!", mode='F')

        # source/sample
        self.print_msg("  loading sample...", mode='I')

        self.set_sample(self.arg_src)

    def init_model(self):

        """model_geo: detector parameters (list of 6 floats, see get_ccd_params); model_wire: list of CircularWire"""
        self.print_msg("- Loading geometrical model...")

        self.model_geo = self.scan.get_ccd_params()

        self.model_wire = [mywire.CircularWire(**par) for par in self.scan.get_wires_dict()]

    def init_data(self, verbose=0):

        """Read the measured profiles of the calibration pixels (data_XYcam).

        Sets data_pw and data_I: lists (one item per wire) of lists (one per pixel) of 1D arrays: wire motor
        positions (mm) and monitor-corrected intensities above the pedestal, limited to data_span radii around
        the shadow of the wire on the pixel."""
        self.data_pw = [[] for _ in self.data_XYcam]
        self.data_I = [[] for _ in self.data_XYcam]

        if verbose>0:
            if isinstance(wire, list):
                print('nb of wires: ',len(wire))

        if len(self.data_XYcam):

            self.print_msg(f"- Loading experimental intensity profiles...")

            XYcam = np.concatenate(self.data_XYcam)

            wire = np.concatenate([[i] * len(xy) for i, xy in enumerate(self.data_XYcam)])

            data_I, data_pw = self.scan.get_profile_manypixels_centred(wire, XYcam, self.data_hbs, self.data_span)

            for i, wid in enumerate(wire):
                self.data_pw[wid].append(data_pw[i])

                self.data_I[wid].append(data_I[i])

            self.print_msg("   loaded {} profiles / {} data points.", (len(data_I),
                                                                       sum(len(I) for I in data_I)))

    def init_log(self):

        """start the log of the calibrations with the current wire parameters and print them"""
        self.print_msg("- Initialize log...")

        self.log_append(self.scan.get_wires_dict())

        self.log_report()

    # Setters (angles in radians)
    def set_points(self, XYcam, halfboxsize=None):

        """Set the calibration pixels and read their profiles.

        Parameters
        ----------
        XYcam : list (one item per wire) of lists of (x, y)
            pixels (detector pixel coordinates) used to calibrate each wire.
        halfboxsize : [hx, hy], optional
            half size of the box averaged around each pixel (default [2, 0])."""
        if halfboxsize is None:
            halfboxsize = [2, 0]

        self.data_XYcam = XYcam

        self.data_hbs = halfboxsize

        self.data_qty = np.sum([1 for XY in self.data_XYcam for xy in XY])

        self.init_data()

    def set_wires(self, wires_dict, traj_dict=None):

        """set the parameters of all wires (list of dict, radians and mm) and, if given, the trajectory {'u1', 'u2'}
        (radians)"""
        self.scan.set_wires(wires_dict)

        if traj_dict is not None:
            self.scan.set_wire_traj(traj_dict)

    def set_wire(self, wid, wire_dict):

        """set the parameters of wire wid (int) from wire_dict (dict, radians and mm)"""
        self.scan.set_wire(wid, wire_dict)

    def set_wire_traj(self, traj_dict):

        """set the trajectory of all wires from traj_dict (dict with 'u1', 'u2' in radians; other keys ignored)"""
        self.scan.set_wire_traj({k: traj_dict[k] for k in ('u1', 'u2')})

    def set_span(self, span=5):

        """set data_span (number of wire radii kept on each side of the shadow in the profiles, default 5)"""
        self.data_span = span

    def set_sample(self, sample):
        """set the sample model (model_src) from the constructor argument: a SecondarySource is used as it is,
        anything else is passed to SecondarySource()"""
        print("self.arg_src as input of SecondarySource", self.arg_src)
        print("type of self.arg_src as input of SecondarySource", type(self.arg_src))
        if isinstance(self.arg_src, mysrc.SecondarySource):
            print('I go there  !   works  !!!')
            self.model_src = self.arg_src
        else:
            print('I go HERRRRRRE  !   Bad !')
            self.model_src = mysrc.SecondarySource(self.arg_src)

    # getters (angles in radians)
    def get_wires(self, keys=None):

        """list (one per wire) of dicts of the wire parameters keys (default R, p0, h, f1, f2, u1, u2; mm, radians) as
        floats"""
        if keys is None:
            keys = ['R', 'p0', 'h', 'f1', 'f2', 'u1', 'u2']

        wires_par = self.scan.get_wires_params(keys)

        return [{key: float(val) if not isinstance(val, str) else val for key, val in zip(keys, wire)} for wire in wires_par]

    def get_wires_traj(self):

        """trajectory of the wires: dict {'u1': float, 'u2': float} (radians), from wire 0"""
        keys = ['u1', 'u2']

        wire0_par = self.scan.get_wire_params(0, keys)

        return {key: float(val) if not isinstance(val, str) else val for key, val in zip(keys, wire0_par)}

    def get_wire(self, wid, keys=None):

        """dict of the parameters keys (default R, p0, h, f1, f2, u1, u2; mm, radians) of wire wid (int)"""
        if keys is None:
            keys = ['R', 'p0', 'h', 'f1', 'f2', 'u1', 'u2']

        wire_par = self.scan.get_wire_params(wid, keys)

        return {key: float(val) if not isinstance(val, str) else val for key, val in zip(keys, wire_par)}

    # Saving/Loading wire parameters
    def save_wires(self, filename, directory=""):
        """ save a json file of wire(s) parameters.
        Output file has .calib extension"""
        if directory == "" or os.path.isdir(directory):

            fn = os.path.join(directory, add_extension(filename, "calib"))

            traj_dict = self.get_wires_traj()

            wires_dict = self.get_wires(keys=['material', 'R', 'p0', 'h', 'f1', 'f2'])

            traj_dict['u1'] = math.degrees(traj_dict['u1'])
            traj_dict['u2'] = math.degrees(traj_dict['u2'])

            for i in range(len(wires_dict)):
                wires_dict[i] = mywire.float_params(wires_dict[i])
                wires_dict[i]['f1'] = math.degrees(wires_dict[i]['f1'])
                wires_dict[i]['f2'] = math.degrees(wires_dict[i]['f2'])

            self.print_msg("Saving wire parameters to: {}", fmt=(fn,))

            with open(fn, 'w') as pfile:
                pfile.write(json.dumps({'traj': traj_dict,
                                        'wires': wires_dict}, indent=1))

        else:
            
            self.print_msg("   directory is not valid or does not exist! ({})", (directory,), "E")
            Path(directory).mkdir(parents=True, exist_ok=True)

    def load_wires(self, filename, directory="", verbose=0):

        """Load wire parameters from a json file {'traj': {'u1', 'u2'}, 'wires': [{...}, ...]} (angles in degrees,
        as written by save_wires) and apply them to the scan; the log records them.

        filename, directory: str. verbose: print the values read."""
        fn = os.path.join(directory, filename)

        if os.path.isfile(fn):

            self.print_msg("Loading wire parameters from: {}", fmt=(fn,))

            with open(fn, 'r') as pfile:
                tmp = json.load(pfile)

            traj_dict, wires_dict = tmp['traj'], tmp['wires']

            traj_dict['u1'] = math.radians(traj_dict['u1'])
            traj_dict['u2'] = math.radians(traj_dict['u2'])

            for i in range(len(wires_dict)):
                wires_dict[i]['f1'] = math.radians(wires_dict[i]['f1'])
                wires_dict[i]['f2'] = math.radians(wires_dict[i]['f2'])

            if verbose:
                self.print_msg("Loaded parameters: ")
                self.print_msg("Trajectory: {}", fmt=(traj_dict,))
                self.print_msg("Wires: {}", fmt=(wires_dict,))

            self.set_wires(wires_dict, traj_dict)

            self.log_append(self.get_wires())

            self.log_report()

        else:
            self.print_msg(" file does not exit! ({})", (fn,), "E")

    # Calibration solver
    def run(self, wire=None, var=None, bounds=None, verbose:int=0):
        """ Bounds are difference value from current value. bounds = [ [relative_min, relative_max]var0, [relative_min, relative_max]var1, ..., [relative_min, relative_max]varn-1] """

        self.run_arg(wire, var, bounds, verbose-1)

        self.print_msg("Calibration of {} on wires {}...", (var, wire))

        # prepare calibration
        self.print_msg("- Initializing:")
        self.run_init(verbose=verbose-1) 

        # run calibration
        self.print_msg("- Running...")
        res = self.run_optim()

        # get results
        self.print_msg("- Getting results...")
        self.run_result(res)

        # print report
        self.log_report()

    def run_arg(self, wire, var, bounds, verbose=0):

        """Store the wires to calibrate (opt_wire) and the fitted variables and bounds (opt_var, opt_bnd).

        Parameters
        ----------
        wire : list of int, optional
            wire indices (default: all).
        var : list of str, 'all' or None
            among 'R', 'Re', 'h', 'p0', 'f1', 'f2', 'u1', 'u2', 'dm'; 'axis' or 'f' means f1 and f2, 'traj' or 'u'
            means u1 and u2. Default ['Re', 'h', 'p0', 'f1', 'f2', 'u2']; 'all' adds u1. 'R' is ignored with 'Re'.
        bounds : list, optional
            one [low, high] per item of var, relative to the current value (mm, or degrees for angles), or None
            for the default (var_bnd)."""
        if verbose>0:
            print('In run_arg ----------generic.py-----')
            print('wire:', wire)
            print('var:', var)
            print('bounds:', bounds)

        # wires to calibrate
        if wire is None:
            wire = range(self.scan.wire_qty)

        self.opt_wire = wire

        # variables and boundaries
        if var is None:
            var = ['Re', 'h', 'p0', 'f1', 'f2', 'u2']
        elif var == 'all' or 'all' in var:
            var = ['Re', 'h', 'p0', 'f1', 'f2', 'u1', 'u2']

        if bounds is None:
            bounds = [None] * len(var)

        opt_var = []
        opt_bnd = []
        for key, bound in zip(var, bounds):
            if key in ['Re', 'h', 'p0', 'f1', 'f2', 'u1', 'u2']:
                opt_var.append(key)
                opt_bnd.append(bound)
            elif key == 'R' and 'Re' not in var:
                opt_var.append(key)
                opt_bnd.append(bound)
            elif key in ['axis', 'f']:
                opt_var.extend(['f1', 'f2'])
                opt_bnd.append(bound)
                opt_bnd.append(bound)
            elif key in ['traj', 'u']:
                opt_var.extend(['u1', 'u2'])
                opt_bnd.append(bound)
                opt_bnd.append(bound)
            elif key == 'dm':
                opt_var.append('dm')
                opt_bnd.append(None)
            else:
                pass

        self.opt_var = []
        self.opt_bnd = []
        for var, bnd in zip(opt_var, opt_bnd):
            if var not in self.opt_var:
                self.opt_var.append(var)
                self.opt_bnd.append(bnd)

        if verbose>0:
            print('self.opt_var:', self.opt_var)
            print('self.opt_bnd:', self.opt_bnd)

    def run_init(self, verbose=0):

        """prepare a fit: data (run_init_data), initial values (run_init_var), bounds (run_init_bounds), objective function"""
        self.print_msg("- preparing data...")
        self.run_init_data()

        self.print_msg("- guessing parameters...")
        self.run_init_var(self.opt_var)

        self.print_msg("- setting bounds...")
        self.run_init_bounds(self.opt_bnd)

        self.print_msg("- objective function...")
        self.run_init_objfun(self.opt_var)

    def run_init_data(self):
        #print('self.src_y',self.src_y)
        # Pcam
        """Gather the profiles of the wires to calibrate: exp_Pcam (n_pix, 3) detector points (mm), exp_wire (n_pix,)
        wire indices, exp_pw and exp_I lists of n_pix 1D arrays (positions mm, intensities), exp_size total number
        of points; and the absorption of the wires at the source energies (wire_mu)."""
        self.exp_Pcam = []
        self.exp_wire = []
        self.exp_pw = []
        self.exp_I = []
        detpar = self.scan.get_ccd_params()
        for w, XYcam_wire in enumerate(self.data_XYcam):
            if w in self.opt_wire:
                for k, XYcam in enumerate(XYcam_wire):
                    self.exp_wire.append(w)
                    self.exp_Pcam.append(geom.transf_pix_to_coo(detpar, *XYcam))
                    self.exp_pw.append(self.data_pw[w][k])
                    self.exp_I.append(self.data_I[w][k])

        self.exp_Pcam = np.array(self.exp_Pcam)
        self.exp_wire = np.array(self.exp_wire, dtype=np.int16)
        self.exp_qty = len(self.exp_Pcam)
        self.exp_size = np.sum([len(I) for I in self.exp_I])

        # wires
        self.wire_par = [self.scan.get_wire_params(i, ['R', 'p0', 'h', 'f1', 'f2', 'u1', 'u2']) for i in self.opt_wire]

        # absorption
        coeff, energy, _ = abso.calc_absorption(self.scan.get_wire_params(0, ['material']), absolute=True)
        self.wire_mu = np.interp(self.src_E, energy, coeff)

        abscoeff, energy, _ = self.model_src.get_absorption()
        self.src_mu = np.interp(self.src_E, energy, abscoeff[0])

        # simu
        self.sim_I0 = []
        for i, Pcam in enumerate(self.exp_Pcam):
            d1 = geom.calc_sample_abslength(self.model_src.angle, self.src_y[np.newaxis, :], Pcam, relative=False)
            I0 = [np.array([Isrc]) * np.exp(-d1 * self.src_mu[i][k]) for k, Isrc in enumerate(self.src_I[i])]
            I0_integ = np.sum(trapezoid(I0, self.src_y, axis=2), axis=(0, 1))
            self.sim_I0.append(I0 / I0_integ)

        self.sim_I = [np.zeros(len(Iexp)) for Iexp in self.exp_I]

        # reshape
        self.src_y = np.array(self.src_y)[np.newaxis, :]
        self.exp_pw = [np.array(arr)[:, np.newaxis] for arr in self.exp_pw]

    def run_init_sample(self):

        """prepare the source intensities of the sample model (src_I, src_y, src_E); implemented by the subclasses"""
        pass

    def run_init_var(self, var):

        """Initial values of the fit.

        var: list of str (fitted variables). Sets var_ini and var_cur (one dict per wire), var_lut (index in the
        vector x of each fitted value, None if fixed), var_key and var_x0: the vector x0 is [wire variables ...,
        'Re', 'u1', 'u2', 'dm' if fitted, then kM, km of each profile] (kM: max - min of the profile, km: its min)."""
        self.var_ini = [{'R': par[0],
                         'p0': par[1],
                         'h': par[2],
                         'f1': par[3],
                         'f2': par[4],
                         'u1': par[5],
                         'u2': par[6]} for par in self.wire_par]

        self.var_lut = [{'R': None,
                         'p0': None,
                         'h': None,
                         'f1': None,
                         'f2': None,
                         'u1': None,
                         'u2': None} for _ in self.wire_par]

        self.var_cur = [dict(ini) for ini in self.var_ini]

        x0 = []
        keys = []
        dof = 0

        for i, par0 in enumerate(self.var_ini):
            for k in ['R', 'p0', 'h', 'f1', 'f2']:
                if k in var:
                    keys.append(k)
                    x0.append(par0[k])
                    self.var_lut[i][k] = dof
                    dof = dof + 1

        if 'Re' in var:
            keys.append('Re')
            x0.append(self.var_ini[0]['R'])
            for i in range(len(self.var_ini)):
                self.var_lut[i]['R'] = dof
            dof = dof + 1

        if 'u1' in var:
            keys.append('u1')
            x0.append(self.var_ini[0]['u1'])
            for i in range(len(self.var_ini)):
                self.var_lut[i]['u1'] = dof
            dof = dof + 1

        if 'u2' in var:
            keys.append('u2')
            x0.append(self.var_ini[0]['u2'])
            for i in range(len(self.var_ini)):
                self.var_lut[i]['u2'] = dof
            dof = dof + 1

        if 'dm' in var:
            keys.append('dm')
            # previous fitted depth, if any (none after load_wires(): start from half the source depth)
            if self.log_select and self.log_dm[self.log_select] is not None:
                dm0 = self.log_dm[self.log_select]
            else:
                dm0 = np.max(self.model_src.source_ysrc)*0.5
            x0.append(dm0)

        for Iexp in self.exp_I:
            if len(Iexp) > 1:
            #if Iexp != []:
                keys.extend(['kM', 'km'])
                x0.append(np.max(Iexp) - np.min(Iexp))
                x0.append(np.min(Iexp))

        self.var_x0 = x0
        self.var_key = keys

    def run_init_bounds(self, bounds):

        """ f1 f2 u1 u2 bounds in DEGREES in self.var_bnd from self.opt_bnd or bounds arguments
        but values are in RADIANS !!"""

        # build LUT
        for key, bnd in zip(self.opt_var, self.opt_bnd):
            if bnd is not None:
                self.var_bnd[key] = np.array(bnd)

        for key in ['f1', 'f2', 'u1', 'u2']:
            self.var_bnd[key] = np.deg2rad(self.var_bnd[key])

        # init boundaries ABSOLUTE values
        self.var_lb = []
        self.var_ub = []

        for i, key in enumerate(self.var_key):

            if key in ['R', 'Re', 'h']:

                lb = np.maximum(self.var_x0[i] + self.var_bnd[key][0], 0.001)
                ub = self.var_x0[i] + self.var_bnd[key][1]

            elif key in ['p0', 'u1', 'u2', 'f1', 'f2']:

                lb = self.var_x0[i] + self.var_bnd[key][0]
                ub = self.var_x0[i] + self.var_bnd[key][1]

            elif key == 'kM':

                lb = 0.1 * self.var_x0[i]
                ub = 3. * self.var_x0[i]

            elif key == 'km':

                lb = 0.
                ub = self.var_x0[i] + self.var_x0[i - 1]

            elif key == 'dm':

                lb = 0.002
                ub = np.max(self.model_src.source_ysrc)-0.001

            else:
                # should not happen
                continue

            self.var_lb.append(lb)
            self.var_ub.append(ub)

    def run_init_objfun(self, opt_var):

        """objective function: calibration.objfun_depth_residuals if 'dm' is fitted, else calibration.objfun_residuals"""
        if 'dm' in self.opt_var:

            self.opt_objfun = calib.objfun_depth_residuals

        else:

            self.opt_objfun = calib.objfun_residuals

    def run_optim(self, verbose=False):

        """Run scipy.optimize.least_squares (trf, ftol = xtol = 1e-8) from var_x0 within [var_lb, var_ub]
        (fixed variables: bounds widened by 1e-10). Returns the scipy OptimizeResult."""
        self.opt_residuals = np.zeros(self.exp_size)
        if verbose:
            print('In run_optim ----------------')
            print('self.var_lb',self.var_lb)
            print('self.var_ub',self.var_ub)
            print('self.var_x0',self.var_x0)
            print('len(self.var_x0)',len(self.var_x0))
            print('len(self.var_lb)',len(self.var_lb))
            print('len(self.var_ub)',len(self.var_ub))

        # For python 3.12 (or > 3.8) # scipy >=1.19 -------------------
        # Find indices where lb == ub ------------- -------------------
        # Ensure first var_lb and var_ub are 1D arrays
        var_lb = np.atleast_1d(self.var_lb)
        var_ub = np.atleast_1d(self.var_ub)
        fixed_indices = np.where(var_lb == var_ub)[0]

        if len(fixed_indices)>0:
            print('fixed_indices',fixed_indices)
            for i in fixed_indices:
                print('i, self.var_key[i], self.var_x0[i]: ', i, self.var_key[i], self.var_x0[i])
        
        # Adjust bounds for fixed parameters
        for i in fixed_indices:
            var_lb[i] -= 1e-10
            var_ub[i] += 1e-10

        res = spo.least_squares(self.run_optim_fun,
                                self.var_x0, bounds=(var_lb, var_ub),
                                method='trf', ftol=1e-08, xtol=1e-08, verbose=2)

        return res

    def run_optim_fun(self, x):

        """Residuals for the parameter vector x (1D array): unpack x, compute all simulated profiles and return
        the 1D array (exp_size,) of sim * kM + km - measured, profiles concatenated."""
        self.run_optim_unpack(x)

        R = np.array([var['R'] for var in self.var_cur])
        h = np.array([var['h'] for var in self.var_cur])
        p0 = np.array([var['p0'] for var in self.var_cur])
        axis = np.array([geom.calc_axis(var['f1'], var['f2']) for var in self.var_cur])
        traj = np.array([geom.calc_traj(var['u1'], var['u2']) for var in self.var_cur])

        # self.exp_pw, self.sim_I0, self.sim_I, self.exp_I

        #print('self.exp_pw', self.exp_pw)
        #print('traj', traj)
        # self.opt_objfun(R, h, p0, axis, traj, self.var_dm, self.var_kM, self.var_km,
        #                         self.exp_Pcam, self.exp_pw, self.exp_wire, self.src_y, self.wire_mu,
        #                         self.sim_I0, self.sim_I, self.exp_I, self.opt_residuals)

        self.opt_objfun(R, h, p0, axis, traj, self.var_dm, self.var_kM, self.var_km,
                                self.exp_Pcam, self.exp_pw, self.exp_wire, self.src_y, self.wire_mu,
                                self.sim_I0, self.sim_I, self.exp_I, self.opt_residuals)

        return np.array(self.opt_residuals)

    def run_optim_sim(self, x)->List:

        """Simulated profiles for the parameter vector x.

        Returns
        -------
        list of n_pix 1D arrays
            kM * (integral over depth of I0 * wire transmission, summed over energy components) + km, at the
            wire positions of each measured profile."""
        self.run_optim_unpack(x)

        axis = [geom.calc_axis(var['f1'], var['f2']) for var in self.var_cur]
        traj = [geom.calc_traj(var['u1'], var['u2']) for var in self.var_cur]

        Isim = []

        if 'dm' in self.opt_var:
            dmask = calib.objfun_depth_mask(self.src_y[0], self.var_dm)
        else:
            dmask = np.ones(len(self.src_y[0]))

        for i, wire in enumerate(self.exp_wire):
            dist = geom.calc_wire_abslength(self.var_cur[wire]['R'], self.var_cur[wire]['h'], self.var_cur[wire]['p0'],
                                            axis[wire], traj[wire],
                                            self.exp_pw[i], self.src_y, self.exp_Pcam[i])

            Iabs = [np.exp(-dist * mu) for mu in self.wire_mu[i]]

            Isim.append(
                self.var_kM[i] * np.sum(trapezoid(self.sim_I0[i] * Iabs * dmask, self.src_y[0], axis=2), axis=0)
                + self.var_km[i])

        return Isim

    def run_optim_unpack(self, x):

        """Write the values of the vector x (1D array) into var_cur (wire parameters, via var_lut), var_dm, and
        var_kM, var_km (the last 2 * n_pix values: kM, km of each profile)."""
        for i, lut in enumerate(self.var_lut):
            for key in lut.keys():
                if lut[key] is not None:
                    self.var_cur[i][key] = float(x[lut[key]])

        if 'dm' in self.opt_var:
            if abs(-2 * self.exp_qty - 1) < len(x): 
                self.var_dm = float(x[-2 * self.exp_qty - 1])

        kMkm = x[-2 * self.exp_qty:]

        self.var_kM = np.array(kMkm[::2])
        self.var_km = np.array(kMkm[1::2])

    def run_result(self, res):

        """from a least_squares result res: apply the fitted parameters, compute their errors and the simulated profiles, add
        them to the log"""
        params, kM, km, dm = self.run_result_params(res.x)

        errors, error_dm, fval, gof = self.run_result_errors(res.fun, res.cost, res.jac)

        sim_I = self.run_result_simu(res.x)

        self.log_append(params, self.opt_wire, self.opt_var, errors,  dm, error_dm, kM, km, sim_I, fval, gof)

    def run_result_params(self, x):

        """apply the fitted vector x to the wires of the scan; returns (list of dicts of wire parameters, kM (n_pix,), km
        (n_pix,), dm)"""
        self.run_optim_unpack(x)

        for i, wid in enumerate(self.opt_wire):

            self.set_wire(wid, self.var_cur[i])

            self.set_wire_traj(self.var_cur[i])

        return [var.copy() for var in self.var_cur], np.array(self.var_kM), np.array(self.var_km), self.var_dm

    def run_result_errors(self, residuals, chisq, jac):

        """Errors and quality of the fit.

        Parameters
        ----------
        residuals : ndarray (exp_size,)
        chisq : float
            least_squares cost.
        jac : ndarray (exp_size, n_var)
            jacobian at the solution.

        Returns
        -------
        errors : list of dict
            standard errors of the wire parameters (sqrt(fval * diag((J^T J)^-1))).
        error_dm : float
        fval : float
            cost / (n_points - n_var).
        gof : float
            goodness of fit: mean of residual^2 / max(intensity, 1) times the box size (Poisson-like)."""
        nvar, ndat = len(self.var_x0), self.exp_size

        nu = ndat - nvar

        # min fval
        fval = chisq / nu

        # goodness of fit
        boxsize = np.prod(np.array(self.data_hbs) * 2 + 1)

        gof = np.divide(np.square(residuals),
                        np.clip(np.concatenate(self.exp_I), 1., None))

        gof = 1. / nu * np.sum(gof) * boxsize

        # std errors
        hessian = np.matmul(np.transpose(jac), jac)

        covar = np.linalg.inv(hessian)

        err = np.sqrt(fval * np.diag(covar))

        self.run_optim_unpack(err)

        errors = [var.copy() for var in self.var_cur]

        error_dm = self.var_dm

        return errors, error_dm, fval, gof

    def run_result_simu(self, x):

        """simulated profiles for the vector x, grouped by wire: list (one item per wire) of lists of 1D arrays"""
        result = [[] for _ in self.opt_wire]

        Isim = self.run_optim_sim(x)

        for i, wire in enumerate(self.exp_wire):
            result[wire].append(Isim[i])

        return result

    # Calibration log
    def log_append(self, wdict, wlist=None, var=None, errors=None, dm=None, error_dm=None, kM=None, km=None, sim_I=None, fval=None, gof=None, verbose=1):

        """Add an entry to the calibration log: wire parameters wdict (list of dict), calibrated wires wlist,
        fitted variables var, errors, dm and its error, kM, km, simulated profiles sim_I, fval, gof (None when the
        parameters come from a file or are the initial ones)."""
        self.log_qty = self.log_qty + 1
        self.log_select = self.log_qty - 1

        if verbose>0:
            print('In log_append() of generic.py')
            print('wdict:', wdict)
        self.log_wdict.append([dict(w) for w in wdict])
        self.log_wlist.append(wlist)
        self.log_var.append(var)
        self.log_err.append(errors)
        self.log_dm.append(dm)
        self.log_err_dm.append(error_dm)
        self.log_sim_I.append(sim_I)
        self.log_sim_kM.append(kM)
        self.log_sim_km.append(km)
        self.log_fval.append(fval)
        self.log_gof.append(gof)

    def log_restart(self):

        """clear the log and start it again with the current wire parameters"""
        self.print_msg("- Clearing calibration log...", mode="W")

        self.log_qty = 0
        self.log_select = -1

        self.log_var = []
        self.log_wdict = []
        self.log_wlist = []
        self.log_err = []
        self.log_dm = []
        self.log_err_dm = []
        self.log_sim_I = []
        self.log_sim_kM = []
        self.log_sim_km = []
        self.log_fval = []
        self.log_gof = []

        self.log_append(self.scan.get_wires_dict())

        self.log_report()

    def log_report(self, i=None):

        """print log entry i (default: the selected one): initial values, a fit result, or current parameters"""
        if i is None:
            i = self.log_select

        if i == 0:  # initial values

            self.log_report_ini()

        else:
            if self.log_wlist[i] is not None:  # result of a fit

                self.log_report_calib(i)

            else:  # applied from file, etc.

                self.log_report_current()

    def log_report_ini(self):

        """print the initial wire parameters (R, h, p0 in mm; f1, f2, u1, u2 in degrees)"""
        var = ['R', 'h', 'p0', 'f1', 'f2', 'u1', 'u2']
        header = [key for key in var]

        self.print_msg("Initial parameters:")

        self.print_msg("wire\\" + "{:^10}" * 7, header)

        for wireindex in range(self.scan.wire_qty):
            par = self.log_wdict[0][wireindex]
            par = [np.rad2deg(par[key]) if key in ('u1', 'u2', 'f1', 'f2') else par[key] for key in var]

            self.print_msg(" #{} |".format(wireindex + 1) + " {:>8f} " * 7, par)

    def log_report_current(self, verbose:int=1):

        """print the current wire parameters (R, h, p0 in mm; angles in degrees)"""
        var = ['R', 'h', 'p0', 'f1', 'f2', 'u1', 'u2']
        header = [key for key in var]

        self.print_msg("Current parameters:")

        self.print_msg("wire\\" + "{:^10}" * 7, header)

        if verbose>0:
            print('In log_report_current ----------generic.py-----')
            print('CURRENT self.log_wdict[0]:', self.log_wdict[0])
        for wid in range(self.scan.wire_qty):
            par = self.log_wdict[0][wid]
            par = [np.rad2deg(par[key]) if key in ('u1', 'u2', 'f1', 'f2') else par[key] for key in var]

            self.print_msg(" #{} |".format(wid + 1) + " {:>8f} " * 7, par)

    def log_report_calib(self, i=None):

        """print the fit of log entry i: variables, fval, goodness of fit, parameters with errors (angles in degrees)"""
        if i is None:
            i = self.log_select

        self.print_msg("Calibrated parameters:")
        self.print_msg("optimized ({}) on wires {}", (','.join(self.log_var[i]),
                                                      self.log_wlist[i]))
        self.print_msg("resulting in fval = {:.2f} and GoF = {:.2f}", (self.log_fval[i],
                                                                       self.log_gof[i]))
        self.print_msg("with parameter values and errors as:")

        var = ['R', 'h', 'p0', 'f1', 'f2', 'u1', 'u2']
        header = ['* ' + key + ' *' if (key in self.log_var[i]) or (key + 'e' in self.log_var[i]) else key for key
                  in var]
        self.print_msg("wire\\" + "{:^10}" * 7, header)

        for j, wid in enumerate(self.log_wlist[i]):
            par = self.log_wdict[i][wid]
            par = [np.rad2deg(par[key]) if key in ('u1', 'u2', 'f1', 'f2') else par[key] for key in var]

            err = self.log_err[i][j]
            err = [err[key] for key in var]  # angles are already in degrees

            self.print_msg(" #{} |".format(wid + 1) + " {:>8f} " * 7, par)
            self.print_msg("    |" + " {:>8f} " * 7, err)

        if 'dm' in self.log_var[i]:
            self.print_msg("and fitted depth = {:>8f} +- {:>8f}", (self.log_dm[i], self.log_err_dm[i]))

    def log_plot(self, i=-1):

        """plot measured and simulated profiles of log entry i (default: the selected one)"""
        if i == -1:
            i = self.log_select

        self.plot_calib(self.log_wlist[i], self.log_sim_I[i])

    # Plotting functions
    def plot_points(self):

        """plot the first image of the scan with the calibration pixels, one colour per wire"""
        fig = self.scan.plot_image(0)

        fig.suptitle("Calibration points.")

        ax = fig.gca()

        ax.set_prop_cycle('markerfacecolor', gen_colormap(self.scan.wire_qty))

        handles = []

        for XY in self.data_XYcam:
            h = ax.plot([x for x, _ in XY],
                        [y for _, y in XY],
                        's', mec='w', mew=1, ms=7)

            handles.extend(h)

        fig.legend(handles,
                   ["wire #{}".format(i + 1) for i in range(self.scan.wire_qty)])

    def plot_exp(self, wlist=None):

        """plot the measured profiles of the wires in wlist (list of int, default all)"""
        if wlist is None:
            wlist = range(self.scan.wire_qty)

        for wid in wlist:
            self.plot_exp_wire(wid)

    def plot_exp_wire(self, wid):

        """plot the measured profiles of wire wid (int); implemented by the subclasses"""
        pass

    def plot_calib(self, wlist=None, sim_I=None):

        """plot measured and simulated profiles (sim_I: list per wire of lists of 1D arrays; default: the selected log
        entry)"""
        if wlist is None:
            wlist = range(self.scan.wire_qty)

        if sim_I is None:
            sim_I = self.log_sim_I[self.log_select]

        for wid in wlist:
            self.plot_calib_wire(wid, sim_I[wid])

    def plot_calib_wire(self, wid, sim_I):

        """plot measured and simulated profiles of wire wid (int); implemented by the subclasses"""
        pass

    # Miscellaneous
    def calc_nvar(self, wlist, var, algo):

        """
        Calculate the number of variables to be optimized in a given calibration.

        Parameters
        ----------
        wlist : list
            List of wire indices to consider for optimization.
        var : dict
            Dictionary of variables to be optimized.
        algo : str
            Optimization algorithm to use.

        Returns
        -------
        nvar_wire : int
            Number of variables related to the wire in the optimization.
        nvar_prof : int
            Number of variables related to the profile in the optimization.
        """
        nvar_prof = sum([len(self.data_XYcam[i]) for i in wlist])

        nvar_wire = 0

        for key in ['R', 'p0', 'h', 'f1', 'f2']:

            if key in var:
                nvar_wire = nvar_wire + len(wlist)

        for key in ['Re', 'u1', 'u2']:

            if key in var:
                nvar_wire = nvar_wire + 1

        return nvar_wire, nvar_prof

    # Methods to print and plot
    def print_msg(self, msg, fmt=None, mode='I'):
        """print '[calib] ' + msg if verbose; fmt: tuple of values for msg.format; mode 'F' raises CalibError instead"""
        if self.verbose:

            if type == 'F':
                pref = ''
            elif type == 'E':
                pref = 'Error: '
            elif type == 'W':
                pref = 'Warning: '
            else:
                pref = ''

            if fmt is not None:
                msg = msg.format(*fmt)

            msg = "[calib] " + pref + msg

            if mode == 'F':
                raise CalibError(msg)

            else:
                print(msg)
