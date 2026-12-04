r"""
GUI: lattice rotations, rotation axes and slip systems from the 2D shapes of Laue spots (peak shape analysis).

- open a Laue pattern image and a .fit file (orientation matrix UB, material, detector), or receive them from the
  refinement window (Plot_RefineFrame, button "Peak shapes")
- **simulation** of the rotation-induced shapes of the spots (elongation, archipelagos) for a microstructure given as a
  table of components (bending about an axis, subgrains), e.g. the rotation axes of slip systems; comparison with the
  measured spots of the same hkl
- **analysis** of the measured (or simulated) spots: mean rotation and covariance (moments, fast), tomography of the
  density of the lattice rotations, islands / misorientations, rotation axes, slip systems
  (module :mod:`LaueTools.spotshape_rotations`)

Standalone: python -m LaueTools.GUI.SpotShapeRotationsGUI [IMAGEFILE] [FITFILE]
"""
import os
import sys
import threading
import contextlib
import traceback
from pathlib import Path

import numpy as np
import wx
import wx.grid

from matplotlib.figure import Figure
from matplotlib.backends.backend_wxagg import (FigureCanvasWxAgg as FigCanvas,
                                               NavigationToolbar2WxAgg as NavigationToolbar)

if sys.version_info.major == 3:
    from .. import spotshape_rotations as SR
    from .. import dict_LaueTools as DictLT
    from .. import CrystalParameters as CP
    from .MaterialsEditor import MaterialComboBox
else:
    import spotshape_rotations as SR
    import dict_LaueTools as DictLT
    import CrystalParameters as CP
    from MaterialsEditor import MaterialComboBox

SLIP_KINDS = ['none', 'fcc', 'bcc', 'bcc112', 'rocksalt']
AXIS_RULES = ['n_x_b', 'n', 'b']
COMPONENT_COLUMNS = ['type', 'axis', 'frame', 'angle', 'weight', 'from', 'spread']
DEFAULT_COMPONENTS = [['bend', 's3', 'uvw', '1.0', '1', '', ''],
                      ['bend', 's9', 'uvw', '0.6', '0.5', '', '']]
NB_COMPONENT_ROWS = 8
SPOTS_PER_ROW = 6

HELP_COMPONENTS = """Microstructure model (one row per component; empty rows ignored; angles in deg):
  type    'bend': rotations about the axis, angles uniform in [0, angle] (continuous streak)
          'island': subgrain rotated by angle about the axis (archipelago component), gaussian spread
  axis    's3' (or '3'): rotation axis of slip system 3 (see 'List slip systems', axis rule);
          '1 1 -2': direction [uvw] (frame uvw) or plane normal (hkl) (frame hkl)
  angle   deg (sign = sense of rotation); weight: volume fraction (relative)
  from    row number of an island: the component starts from its rotation (chains of subgrains);
          empty: from the reference orientation (UB)
  spread  rms (deg) of the islands (default 0.02)"""


class _LogWriter:
    """file-like object writing to a wx.TextCtrl from any thread"""
    def __init__(self, ctrl):
        self.ctrl = ctrl

    def write(self, text):
        if text:
            wx.CallAfter(self.ctrl.AppendText, text)

    def flush(self):
        pass


class FigurePage(wx.Panel):
    """notebook page: matplotlib figure + toolbar"""
    def __init__(self, parent, figsize=(8, 6)):
        wx.Panel.__init__(self, parent)
        self.fig = Figure(figsize)
        self.canvas = FigCanvas(self, -1, self.fig)
        self.toolbar = NavigationToolbar(self.canvas)
        self.toolbar.Realize()
        s = wx.BoxSizer(wx.VERTICAL)
        s.Add(self.canvas, 1, wx.EXPAND)
        s.Add(self.toolbar, 0, wx.EXPAND)
        self.SetSizer(s)

    def draw(self):
        self.canvas.draw_idle()


class SpotShapeRotationsFrame(wx.Frame):
    """peak shape analysis: rotation-induced spot shapes (simulation), rotation axes and slip systems (analysis)

    :param imagefile: Laue pattern image (read only)
    :param fitfile: .fit file of the grain (UB, material, detector); the .fit files of the other grains of the same
        image ({stem}_g{k}.fit) give the spots to avoid
    :param UB: orientation matrix (overrides the one of fitfile, e.g. from the refinement window)
    :param key_material: material (overrides the one of fitfile)
    :param detector: dict with 'calib' (5 values), 'pixelsize', 'framedim', 'kf_direction', 'CCDLabel' (used when no
        .fit / .det file gives them)
    :param image: image array (used when imagefile is None)
    :param autoload: load the data (and extract the spots) at opening when image and orientation are given
    """
    def __init__(self, parent, _id=-1, title='Peak shape analysis: lattice rotations and slip systems',
                 imagefile=None, fitfile=None, UB=None, key_material=None, detector=None, image=None,
                 emin=5., emax=27., other_UBs=None, autoload=True):
        wx.Frame.__init__(self, parent, _id, title, size=(1650, 1050))
        self.given_UB = None if UB is None else np.asarray(UB, float)
        self.given_other_UBs = other_UBs
        self.given_detector = detector or {}
        self.given_image = image
        self.image = self.UB = self.det = self.B0 = self.slip = None
        self.other_UBs = []
        self.spots = self.sim_spots = self.mom = self.tomo = self.res = None
        self.sim_centres = None
        self._busy = False

        self._build(imagefile, fitfile, key_material, emin, emax)
        self.CreateStatusBar()
        self.SetStatusText('Open an image and a .fit file, then Load')
        self.Bind(wx.EVT_CLOSE, self.OnClose)
        if autoload and (imagefile or image is not None) and (fitfile or UB is not None):
            wx.CallAfter(self.OnLoad, None, True)

    # ---------------------------------------------------------------------------------------------- layout
    def _build(self, imagefile, fitfile, key_material, emin, emax):
        split = wx.SplitterWindow(self, style=wx.SP_LIVE_UPDATE)
        left = wx.ScrolledWindow(split, style=wx.VSCROLL)
        left.SetScrollRate(0, 20)
        right = wx.SplitterWindow(split, style=wx.SP_LIVE_UPDATE)
        self.nb = wx.Notebook(right)
        self.pages = {}
        for key, label in (('image', 'Image'), ('spots', 'Spots'), ('density', 'Rotation density'),
                           ('axes', 'Rotation axes')):
            self.pages[key] = FigurePage(self.nb)
            self.nb.AddPage(self.pages[key], label)
        self.log = wx.TextCtrl(right, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.HSCROLL)
        self.log.SetFont(wx.Font(9, wx.FONTFAMILY_TELETYPE, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_NORMAL))
        right.SplitHorizontally(self.nb, self.log, -260)
        right.SetSashGravity(1.0)

        p = left
        vs = wx.BoxSizer(wx.VERTICAL)

        def box(label):
            sb = wx.StaticBoxSizer(wx.VERTICAL, p, label)
            vs.Add(sb, 0, wx.EXPAND | wx.ALL, 4)
            return sb

        def row(sizer, *items):
            h = wx.BoxSizer(wx.HORIZONTAL)
            for it in items:
                if isinstance(it, str):
                    h.Add(wx.StaticText(p, -1, it), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
                elif isinstance(it, tuple):
                    h.Add(it[0], it[1], wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
                else:
                    h.Add(it, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
            sizer.Add(h, 0, wx.EXPAND | wx.ALL, 2)

        def text(value, width=60, tip=None):
            t = wx.TextCtrl(p, -1, str(value), size=(width, -1))
            if tip:
                t.SetToolTip(tip)
            return t

        def button(label, handler, tip=None):
            b = wx.Button(p, -1, label)
            b.Bind(wx.EVT_BUTTON, handler)
            if tip:
                b.SetToolTip(tip)
            return b

        # --- data
        sb = box('Data (images are only read)')
        self.imagectrl = text(imagefile or '', 330, 'Laue pattern image')
        row(sb, 'Image', (self.imagectrl, 1), button('...', self.OnBrowseImage))
        ccds = sorted(DictLT.dict_CCD.keys())
        ccd0 = self.given_detector.get('CCDLabel') or 'EIGER_4MCdTe'
        self.ccdctrl = wx.ComboBox(p, -1, ccd0, choices=ccds, style=wx.CB_READONLY)
        row(sb, 'CCD label', self.ccdctrl)
        self.fitctrl = text(fitfile or '', 330, '.fit file of the grain: orientation matrix UB, material, detector')
        row(sb, '.fit', (self.fitctrl, 1), button('...', self.OnBrowseFit))
        self.detctrl = text('', 330, 'optional .det calibration file; empty: detector of the .fit file')
        row(sb, '.det', (self.detctrl, 1), button('...', self.OnBrowseDet))
        mats = sorted(DictLT.dict_Materials.keys())
        self.matctrl = MaterialComboBox(p, -1, key_material or '', choices=mats, size=(110, -1))
        self.eminctrl, self.emaxctrl = text(emin, 45), text(emax, 45)
        row(sb, 'Material', self.matctrl, 'E (keV)', self.eminctrl, self.emaxctrl)
        self.othersctrl = wx.CheckBox(p, -1, 'avoid the spots of the other grains (_g*.fit of the same image)')
        self.othersctrl.SetValue(True)
        sb.Add(self.othersctrl, 0, wx.ALL, 2)
        self.ubinfo = wx.StaticText(p, -1, '')
        sb.Add(self.ubinfo, 0, wx.ALL, 2)
        self.btnload = button('Load', self.OnLoad, 'read image, orientation, detector; plot the simulated spots')
        sb.Add(self.btnload, 0, wx.EXPAND | wx.ALL, 2)

        # --- spots
        sb = box('Spots')
        self.nbspotsctrl, self.hwctrl, self.snrctrl = text(12, 40), text(70, 45), text(10, 40)
        row(sb, 'nb spots', self.nbspotsctrl, 'half width (px)', self.hwctrl, 'min S/N', self.snrctrl)
        self.hklctrl = text('', 330, 'hkl of the spots to use, e.g. "1 1 1; 2 0 0"; empty: the brightest '
                            'isolated spots, chosen so that all the rotations are seen')
        row(sb, 'hkl', (self.hklctrl, 1))
        self.btnextract = button('Extract spots', self.OnExtract,
                                 'regions of the spots around the positions predicted by UB (the whole streak must be inside)')
        sb.Add(self.btnextract, 0, wx.EXPAND | wx.ALL, 2)

        # --- slip systems
        sb = box('Slip systems (option)')
        self.slipctrl = wx.ComboBox(p, -1, 'fcc', choices=SLIP_KINDS, style=wx.CB_READONLY)
        self.rulectrl = wx.ComboBox(p, -1, 'n_x_b', choices=AXIS_RULES, style=wx.CB_READONLY)
        self.rulectrl.SetToolTip("rotation axis of a slip system: n x b (edge dislocations: bending, tilt walls; "
                                 "as the polygrains simulator), n (twist walls), b")
        row(sb, 'kind', self.slipctrl, 'axis rule', self.rulectrl, button('List slip systems', self.OnListSlip))

        # --- simulation
        sb = box('Simulation of rotation-induced spot shapes')
        self.grid = wx.grid.Grid(p, -1, size=(-1, 215))
        self.grid.CreateGrid(NB_COMPONENT_ROWS, len(COMPONENT_COLUMNS))
        self.grid.SetRowLabelSize(30)
        widths = (60, 80, 50, 60, 60, 50, 60)
        for k, (c, w) in enumerate(zip(COMPONENT_COLUMNS, widths)):
            self.grid.SetColLabelValue(k, c)
            self.grid.SetColSize(k, w)
        self.grid.SetColLabelSize(22)
        for r in range(NB_COMPONENT_ROWS):
            self.grid.SetRowLabelValue(r, str(r))
            self.grid.SetCellEditor(r, 0, wx.grid.GridCellChoiceEditor(['', 'bend', 'island']))
            self.grid.SetCellEditor(r, 2, wx.grid.GridCellChoiceEditor(['uvw', 'hkl']))
        for r, vals in enumerate(DEFAULT_COMPONENTS):
            for c, v in enumerate(vals):
                self.grid.SetCellValue(r, c, v)
        self.grid.SetToolTip(HELP_COMPONENTS)
        sb.Add(self.grid, 0, wx.EXPAND | wx.ALL, 2)
        self.peakctrl, self.bkgctrl, self.blurctrl = text(300, 50), text(30, 45), text(0, 40)
        row(sb, 'peak counts', self.peakctrl, 'background', self.bkgctrl, 'extra spread (deg)', self.blurctrl)
        self.convctrl = text('1, 0.4', 60, 'beam convergence (mrad) horizontal, vertical (top hat)')
        self.useSimctrl = wx.CheckBox(p, -1, 'analyse the simulated spots')
        row(sb, 'convergence (mrad)', self.convctrl, self.useSimctrl)
        row(sb, button('Simulate', self.OnSimulate, 'simulate the spots of the same hkl as the extracted spots '
                       '(or chosen spots if none) and compare'),
            button('Clear table', self.OnClearTable), button('Help', self.OnHelpComponents))

        # --- analysis
        sb = box('Analysis')
        self.psfctrl, self.niterctrl, self.stepctrl, self.thrctrl = text(1.0, 40), text(300, 45), text('auto', 45), text(0.05, 45)
        self.stepctrl.SetToolTip('voxel of the rotation density (deg); auto: 2 x rotation of q per pixel')
        row(sb, 'PSF (px)', self.psfctrl, 'iterations', self.niterctrl, 'step (deg)', self.stepctrl)
        row(sb, 'island threshold', self.thrctrl)
        self.btnmom = button('Moments (fast)', self.OnMoments, 'mean rotation, covariance, principal axes (ms)')
        self.btntomo = button('Tomography + rotation axes', self.OnTomography,
                              'rotation density (maximum likelihood), islands, rotation axes, slip systems (a few s)')
        row(sb, self.btnmom, (self.btntomo, 1))
        self.btnsave = button('Save results', self.OnSave, 'log + figures in a folder (PROCESSED_DATA mirror proposed)')
        sb.Add(self.btnsave, 0, wx.EXPAND | wx.ALL, 2)

        p.SetSizer(vs)
        vs.FitInside(p)
        split.SplitVertically(left, right, 520)
        split.SetMinimumPaneSize(300)
        self.buttons = [self.btnload, self.btnextract, self.btnmom, self.btntomo]
        self.fitctrl.Bind(wx.EVT_TEXT, self._onfitchanged)

    # ---------------------------------------------------------------------------------------------- helpers
    def _onfitchanged(self, _):
        self.given_UB = None            # a new .fit file was given: its UB is used

    def _float(self, ctrl, default=None):
        try:
            return float(ctrl.GetValue())
        except ValueError:
            return default

    def _browse(self, ctrl, message, wildcard):
        cur = ctrl.GetValue()
        d = os.path.dirname(cur) if cur else os.getcwd()
        with wx.FileDialog(self, message, defaultDir=d, wildcard=wildcard,
                           style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                ctrl.SetValue(dlg.GetPath())
                return True
        return False

    def OnBrowseImage(self, _):
        self._browse(self.imagectrl, 'Laue pattern image', 'images|*.h5;*.tif;*.tiff;*.mccd;*.edf;*.cbf|all|*')

    def OnBrowseFit(self, _):
        if self._browse(self.fitctrl, '.fit file of the grain', '.fit|*.fit|all|*'):
            info = SR.read_fit_info(self.fitctrl.GetValue())
            if info['key_material'] in DictLT.dict_Materials:
                self.matctrl.SetValue(info['key_material'])
            if info['CCDLabel'] in DictLT.dict_CCD:
                self.ccdctrl.SetValue(info['CCDLabel'])
            if not self.imagectrl.GetValue():
                img = SR.guess_image_file(self.fitctrl.GetValue(), info['peaklist'])
                if img:
                    self.imagectrl.SetValue(img)

    def OnBrowseDet(self, _):
        self._browse(self.detctrl, 'detector calibration', '.det|*.det|all|*')

    def _slip(self):
        kind = self.slipctrl.GetValue()
        if kind == 'none' or self.B0 is None:
            return None
        return SR.slip_systems(kind, self.B0, self.rulectrl.GetValue())

    def _components(self):
        comps = []
        for r in range(self.grid.GetNumberRows()):
            v = [self.grid.GetCellValue(r, c).strip() for c in range(len(COMPONENT_COLUMNS))]
            if not v[0] or not v[1]:
                continue
            comps.append({'type': v[0], 'axis': v[1], 'frame': v[2] or 'uvw', 'angle': float(v[3] or 0),
                          'weight': float(v[4] or 1), 'from': (int(v[5]) if v[5] else None),
                          'spread': float(v[6] or 0.02), 'row': r})
        # 'from' refers to grid rows: convert to indices in comps
        rows = [c['row'] for c in comps]
        for c in comps:
            if c['from'] is not None:
                if c['from'] not in rows or rows.index(c['from']) >= rows.index(c['row']):
                    raise ValueError(f"row {c['row']}: 'from row' must be an earlier filled row")
                c['from'] = rows.index(c['from'])
        return comps

    def _run(self, label, work, done=None):
        """work() in a thread (stdout -> log), then done(result) in the GUI thread"""
        if self._busy:
            wx.MessageBox('A computation is running', 'Busy')
            return
        self._busy = True
        for b in self.buttons:
            b.Disable()
        self.SetStatusText(label + ' ...')
        wx.BeginBusyCursor()
        writer = _LogWriter(self.log)

        def target():
            result, err = None, None
            try:
                with contextlib.redirect_stdout(writer):
                    result = work()
            except Exception as e:       # reported in the log
                err = e
                writer.write(''.join(traceback.format_exception(type(e), e, e.__traceback__)))
            wx.CallAfter(finish, result, err)

        def finish(result, err):
            self._busy = False
            for b in self.buttons:
                b.Enable()
            if wx.IsBusy():
                wx.EndBusyCursor()
            if err is not None:
                self.SetStatusText(f'{label}: ERROR {err}')
                return
            self.SetStatusText(label + ': done')
            if done is not None:
                try:
                    done(result)
                except Exception as e:
                    self.log.AppendText(''.join(traceback.format_exception(type(e), e, e.__traceback__)))

        threading.Thread(target=target, daemon=True).start()

    def _need(self, what='orientation'):
        if self.UB is None:
            wx.MessageBox('Load the data first (image, .fit file)', 'Peak shape analysis')
            return False
        if what == 'image' and self.image is None:
            wx.MessageBox('No image loaded', 'Peak shape analysis')
            return False
        return True

    def _analysed_spots(self):
        if self.useSimctrl.GetValue():
            return self.sim_spots
        return self.spots

    # ---------------------------------------------------------------------------------------------- load
    def OnLoad(self, _, extract=False):
        imagefile = self.imagectrl.GetValue().strip()
        fitfile = self.fitctrl.GetValue().strip()
        detfile = self.detctrl.GetValue().strip()
        ccd = self.ccdctrl.GetValue()
        use_others = self.othersctrl.GetValue()
        given_UB = self.given_UB

        def work():
            info = SR.read_fit_info(fitfile) if fitfile else {}
            if given_UB is not None:
                UB, src = given_UB, 'refinement window'
            elif fitfile:
                UB, src = info['UB'], os.path.basename(fitfile)
            else:
                raise ValueError('no orientation: give a .fit file')
            gd = self.given_detector
            if detfile:
                det = SR.Detector.from_detfile(detfile, info.get('kf_direction') or gd.get('kf_direction', 'Z>0'))
            elif info.get('calib') is not None:
                det = SR.Detector(info['calib'], info['pixelsize'], info['framedim'], info.get('kf_direction', 'Z>0'))
            elif gd.get('calib') is not None:
                det = SR.Detector(list(gd['calib'])[:5], gd['pixelsize'], tuple(gd['framedim']),
                                  gd.get('kf_direction', 'Z>0'))
            else:
                raise ValueError('no detector parameters: give a .det file')
            others = []
            if self.given_other_UBs is not None:
                others = [np.asarray(u, float) for u in self.given_other_UBs]
            elif fitfile and use_others:
                for f in SR.sibling_fit_files(fitfile):
                    try:
                        others.append(SR.read_fit_UB(f))
                        print('other grain:', f.name)
                    except Exception:
                        pass
            if imagefile:
                image = SR.read_image(imagefile, ccd)
            elif self.given_image is not None:
                image = np.array(self.given_image, dtype=float)
            else:
                image = None
            return dict(UB=UB, src=src, det=det, others=others, image=image, info=info)

        def done(r):
            mat = r['info'].get('key_material')
            if mat in DictLT.dict_Materials and (r['src'] != 'refinement window' or not self.matctrl.GetValue()):
                self.matctrl.SetValue(mat)
            if r['info'].get('CCDLabel') in DictLT.dict_CCD:
                self.ccdctrl.SetValue(r['info']['CCDLabel'])
            key = self.matctrl.GetValue()
            if key not in DictLT.dict_Materials:
                wx.MessageBox(f'unknown material {key!r}', 'Peak shape analysis')
                return
            self.UB, self.det, self.other_UBs, self.image = r['UB'], r['det'], r['others'], r['image']
            self.B0 = CP.calc_B_RR(DictLT.dict_Materials[key][1])
            self.spots = self.sim_spots = self.mom = self.tomo = self.res = None
            self.ubinfo.SetLabel(f"UB from {r['src']}; {key}; {len(self.other_UBs)} other grain(s)")
            self.log.AppendText(f"\n=== {imagefile or '(image array)'}\nUB ({r['src']}):\n{np.round(self.UB, 6)}\n"
                                f"detector {[round(float(x), 4) for x in self.det.calib]}, pixel {self.det.pixelsize} mm, frame {self.det.framedim}\n")
            if self.image is not None and tuple(self.image.shape) != tuple(self.det.framedim):
                self.log.AppendText(f'WARNING: image shape {self.image.shape} != detector frame {self.det.framedim}\n')
            self._plot_image()
            if extract and self.image is not None:
                self.OnExtract(None)

        self._run('Loading', work, done)

    def _plot_image(self):
        emin, emax = self._float(self.eminctrl, 5.), self._float(self.emaxctrl, 27.)
        title = os.path.basename(self.imagectrl.GetValue()) or 'simulated spots'
        SR.plot_image(self.image, self.UB, self.matctrl.GetValue(), self.det, self.other_UBs,
                      spots=self.spots or self.sim_spots, emin=emin, emax=emax, fig=self.pages['image'].fig,
                      title=title)
        self.pages['image'].draw()

    # ---------------------------------------------------------------------------------------------- spots
    def _hkl_list(self):
        t = self.hklctrl.GetValue().strip()
        if not t:
            return None
        out = []
        for part in t.replace(',', ' ').split(';'):
            w = part.split()
            if w:
                if len(w) != 3:
                    raise ValueError(f'hkl {part!r}: 3 integers expected')
                out.append([int(x) for x in w])
        return out

    def OnExtract(self, _):
        if not self._need('image'):
            return
        try:
            hkl = self._hkl_list()
        except ValueError as e:
            wx.MessageBox(str(e), 'hkl')
            return
        key = self.matctrl.GetValue()
        kw = dict(half_width=int(self._float(self.hwctrl, 70)), emin=self._float(self.eminctrl, 5.),
                  emax=self._float(self.emaxctrl, 27.), hkl_list=hkl, nb_spots=int(self._float(self.nbspotsctrl, 12)),
                  other_UBs=self.other_UBs, min_snr=self._float(self.snrctrl, 10.))

        def work():
            spots = SR.extract_spots(self.image, self.UB, self.B0, key, self.det, **kw)
            if spots:
                ev = np.linalg.eigvalsh(SR.visibility_tensor([s.G for s in spots]))
                print(f'visibility of the rotations (eigenvalues, 1 = all seen): {np.round(ev, 2).tolist()}')
            return spots

        def done(spots):
            self.spots = spots
            self.sim_spots = self.mom = self.tomo = self.res = None
            if not spots:
                wx.MessageBox('No spot selected (lower min S/N, change half width or hkl)', 'Spots')
                return
            self._plot_image()
            self._plot_spots()
            self.nb.SetSelection(1)

        self._run('Extracting spots', work, done)

    def _plot_spots(self):
        page = self.pages['spots']
        spots = self._analysed_spots()
        if self.tomo is not None and spots is not None and len(self.tomo.spots) == len(spots):
            SR.plot_spots(self.tomo.spots, self.tomo, fig=page.fig, ncols=SPOTS_PER_ROW)
        elif self.spots and self.sim_spots and len(self.spots) == len(self.sim_spots):
            SR.plot_spots(self.spots, compare=self.sim_spots, fig=page.fig, labels=('data (net)', 'simulation'),
                          ncols=SPOTS_PER_ROW)
        elif spots:
            SR.plot_spots(spots, fig=page.fig, labels=('simulation',) if spots is self.sim_spots else None,
                          ncols=SPOTS_PER_ROW)
        page.draw()

    # ---------------------------------------------------------------------------------------------- slip systems
    def OnListSlip(self, _):
        if self.B0 is None:
            key = self.matctrl.GetValue()
            if key not in DictLT.dict_Materials:
                wx.MessageBox('Choose a material', 'Slip systems')
                return
            self.B0 = CP.calc_B_RR(DictLT.dict_Materials[key][1])
        slip = self._slip()
        if slip is None:
            self.log.AppendText('no slip systems (kind none)\n')
            return
        self.log.AppendText(f"\n{len(slip['axes'])} slip systems {slip['kind']}, rotation axis rule {slip['axis_rule']} "
                            f"(index sK in the simulation table):\n")
        for k, (lab, u) in enumerate(zip(slip['labels'], slip['uvw'])):
            self.log.AppendText(f"  s{k:<3d}{lab:>16s}  axis [uvw] {np.round(u, 2).tolist()}\n")

    # ---------------------------------------------------------------------------------------------- simulation
    def OnClearTable(self, _):
        self.grid.ClearGrid()

    def OnHelpComponents(self, _):
        wx.MessageBox(HELP_COMPONENTS, 'Simulation: microstructure model')

    def OnSimulate(self, _):
        if not self._need():
            return
        try:
            comps = self._components()
            conv = tuple(float(x) for x in self.convctrl.GetValue().replace(',', ' ').split()[:2])
            hkl_user = self._hkl_list()
        except ValueError as e:
            wx.MessageBox(str(e), 'Simulation')
            return
        if not comps:
            wx.MessageBox('Fill at least one row of the table (type, axis, angle)', 'Simulation')
            return
        slip = self._slip()
        key = self.matctrl.GetValue()
        hw = int(self._float(self.hwctrl, 70))
        emin, emax = self._float(self.eminctrl, 5.), self._float(self.emaxctrl, 27.)
        peak, bkg = self._float(self.peakctrl, 300.), self._float(self.bkgctrl, 30.)
        blur, psf = self._float(self.blurctrl, 0.), self._float(self.psfctrl, 1.)
        nbs = int(self._float(self.nbspotsctrl, 12))
        data_spots = self.spots

        def work():
            rng = np.random.default_rng(0)
            omega, centres = SR.omega_model(comps, 200000, rng, self.B0, slip, blur=blur)
            if data_spots:
                hkls = [s.hkl for s in data_spots]
                half = (data_spots[0].roi.shape[0] - 1) // 2
            else:
                hkls = hkl_user or SR.choose_hkl(self.UB, self.B0, key, self.det, nbs, hw, emin, emax, self.other_UBs)
                half = hw
            spots = SR.synthetic_spots(self.UB, self.B0, key, self.det, omega, hkls, rng, half_width=half,
                                       peak_counts=peak, background=bkg, psf_px=psf,
                                       convergence_mrad=conv if len(conv) == 2 else (0., 0.))
            print(f'\nsimulation: {len(comps)} component(s), {len(spots)} spots')
            for c, ce in zip(comps, centres):
                ax_ = SR.axis_from_spec(c['axis'], self.B0, slip, c['frame'])
                lab = f" = {slip['labels'][int(str(c['axis']).strip().lstrip('sS'))]}" if (
                    slip is not None and len(str(c['axis']).split()) == 1) else ''
                print(f"  row {c['row']}: {c['type']} {c['angle']:+.3f} deg about [uvw] "
                      f"{np.round(SR.axis_to_uvw(ax_, self.B0)[0], 2).tolist()}{lab}, weight {c['weight']}"
                      f" -> end rotation {np.round(ce, 3).tolist()} deg")
            return spots, centres

        def done(r):
            self.sim_spots, self.sim_centres = r
            if self.useSimctrl.GetValue():
                self.mom = self.tomo = self.res = None
            self._plot_spots()
            if self.image is None:
                self._plot_image()
            self.nb.SetSelection(1)

        self._run('Simulating', work, done)

    # ---------------------------------------------------------------------------------------------- analysis
    def OnMoments(self, _):
        spots = self._analysed_spots()
        if not spots:
            wx.MessageBox('Extract (or simulate) spots first', 'Moments')
            return
        slip, psf = self._slip(), self._float(self.psfctrl, 1.)

        def work():
            import time
            t0 = time.time()
            mom = SR.rotation_moments(spots, slip, psf_px=psf)
            print(f'\n--- moments ({1e3 * (time.time() - t0):.0f} ms, '
                  f"{'simulated' if spots is self.sim_spots else 'measured'} spots)")
            SR.print_moments(mom, self.B0, slip)
            return mom

        def done(mom):
            self.mom = mom

        self._run('Moments', work, done)

    def OnTomography(self, _):
        spots = self._analysed_spots()
        if not spots:
            wx.MessageBox('Extract (or simulate) spots first', 'Tomography')
            return
        if len(spots) < 3:
            wx.MessageBox('At least 3 spots are needed', 'Tomography')
            return
        slip = self._slip()
        psf = self._float(self.psfctrl, 1.)
        n_iter = int(self._float(self.niterctrl, 300))
        step = self._float(self.stepctrl, None)
        thr = self._float(self.thrctrl, 0.05)

        def work():
            import time
            t0 = time.time()
            print(f"\n--- tomography of the rotation density ({len(spots)} "
                  f"{'simulated' if spots is self.sim_spots else 'measured'} spots)")
            tomo = SR.RotationTomography(spots, step_deg=step, psf_px=psf).run(n_iter, verbose=False)
            print(f'tomography {time.time() - t0:.1f} s')
            t0 = time.time()
            res = SR.analyse_density(tomo, slip, threshold=thr)
            print(f'analysis {time.time() - t0:.1f} s\n')
            SR.print_analysis(res, self.B0, slip)
            if spots is self.sim_spots and self.sim_centres is not None:
                print('simulation truth (end rotations of the components, deg):',
                      [np.round(c, 3).tolist() for c in self.sim_centres])
            return tomo, res

        def done(r):
            self.tomo, self.res = r
            slip_ = self._slip()
            self._plot_spots()
            SR.plot_density(self.tomo, self.res, slip_, self.B0, fig=self.pages['density'].fig)
            self.pages['density'].draw()
            SR.plot_axes(self.res, slip_, self.B0, self.tomo.spots, fig=self.pages['axes'].fig)
            self.pages['axes'].draw()
            self.nb.SetSelection(3)

        self._run('Tomography', work, done)

    # ---------------------------------------------------------------------------------------------- save
    def _default_save_folder(self):
        src = self.fitctrl.GetValue().strip() or self.imagectrl.GetValue().strip()
        d = os.path.dirname(src) if src else os.getcwd()
        d = d.replace('/RAW_DATA/', '/PROCESSED_DATA/')        # RAW_DATA is read only
        return os.path.join(d, 'spotshape')

    def OnSave(self, _):
        if self.UB is None:
            wx.MessageBox('Nothing to save', 'Save')
            return
        stem = Path(self.fitctrl.GetValue().strip() or self.imagectrl.GetValue().strip() or 'spotshape').stem
        with wx.TextEntryDialog(self, 'Folder for the results (log, figures)', 'Save results',
                                self._default_save_folder()) as dlg:
            if dlg.ShowModal() != wx.ID_OK:
                return
            folder = Path(dlg.GetValue().strip())
        if '/RAW_DATA/' in str(folder) + '/':
            wx.MessageBox('RAW_DATA is read only: choose a folder in PROCESSED_DATA', 'Save')
            return
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'{stem}_spotshape_log.txt').write_text(self.log.GetValue())
        saved = []
        for key, page in self.pages.items():
            if page.fig.axes:
                f = folder / f'{stem}_spotshape_{key}.png'
                page.fig.savefig(f, dpi=120)
                saved.append(f.name)
        if self.res is not None:
            np.savez_compressed(folder / f'{stem}_spotshape_density.npz', density=self.tomo.density_grid(0.),
                                axis_values=self.tomo.axis_values, center=self.tomo.center,
                                lines_axes=np.array([l['axis'] for l in self.res['lines']]).reshape(-1, 3),
                                lines_fraction=np.array([l['fraction'] for l in self.res['lines']]),
                                UB=self.UB, hkl=np.array([s.hkl for s in self.tomo.spots]))
            saved.append(f'{stem}_spotshape_density.npz')
        self.log.AppendText(f'\nsaved in {folder}: {stem}_spotshape_log.txt, ' + ', '.join(saved) + '\n')
        self.SetStatusText(f'saved in {folder}')

    def OnClose(self, event):
        self.Destroy()


def open_spotshape_gui(parent=None, **kwargs):
    """open the peak shape analysis window (see SpotShapeRotationsFrame for the arguments)"""
    frame = SpotShapeRotationsFrame(parent, **kwargs)
    frame.Show(True)
    return frame


def main():
    import argparse
    ap = argparse.ArgumentParser(description='LaueTools peak shape analysis: lattice rotations and slip systems')
    ap.add_argument('imagefile', nargs='?', default=None)
    ap.add_argument('fitfile', nargs='?', default=None)
    a = ap.parse_args()
    app = wx.App(False)
    open_spotshape_gui(None, imagefile=a.imagefile, fitfile=a.fitfile)
    app.MainLoop()


if __name__ == '__main__':
    main()
