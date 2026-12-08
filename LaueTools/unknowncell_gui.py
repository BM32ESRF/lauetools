# -*- coding: utf-8 -*-
"""
Notebook GUI (ipywidgets) to test the four-spot indexing of a Laue pattern of unknown cell (LaueTools.unknowncell) on
simulated patterns: see notebooks/3_indexing/x12_unknown_cell_four_spots.ipynb

Live figure (zoom, hover) with `%matplotlib widget`, static one otherwise.

Lauetools project
"""
import io
import time
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

from LaueTools import dict_LaueTools as DictLT
from LaueTools import spotintensity as SI
from LaueTools import unknowncell as UC

GREY, BLUE, RED, ORANGE, PURPLE = '#8a8a8a', '#1f6fb4', '#d62728', '#f28e2b', '#7b2cbf'
GREEN = '#2ca02c'


class UnknownCellGUI:
    """simulate a Laue pattern of a chosen cell with a random orientation, start the indexer, compare with the truth

    detector: unknowncell.DetectorMap (default EIGER_4MCdTe at 100 mm); nb_threads: threads of the indexer
    spots: chosen by the indexer, or 4 spots chosen by the user (clicks in one of the plots, live figure; or their numbers)
    seed: first random seed. After a run: .pattern (simulation), .result (index_unknown()), .comparison, .matrices (UB, B0, cell)
    """
    def __init__(self, detector: Optional[UC.DetectorMap] = None, nb_threads: int = 8, seed: int = 0,
                 lattice=(4.2, 5.6, 7.1, 90., 105., 90.), emax: float = UC.EMAX_DEFAULT):
        import ipywidgets as w
        self.detector = detector if detector is not None else UC.DetectorMap(**UC.EIGER4M)
        self.nb_threads, self.seed = nb_threads, int(seed)
        self.pattern, self.result, self.comparison = None, None, None
        self._hover, self.selected, self._points, self.matrices = None, [], (), {}
        small = w.Layout(width='150px')
        names = ('a (Å)', 'b (Å)', 'c (Å)', 'alpha (°)', 'beta (°)', 'gamma (°)')
        self.w_cell = [w.FloatText(value=v, description=n, step=0.1 if i < 3 else 1., layout=small,
                                   style={'description_width': '62px'}) for i, (n, v) in enumerate(zip(names, lattice))]
        st = {'description_width': 'initial'}
        names = [('none (P)', 'no'), ('bcc', 'bcc'), ('fcc (and zinc blende, SG 216)', 'fcc'), ('diamond (SG 227)', 'dia')]
        for rule in DictLT.dict_Extinc.values():            # the other rules of LaueTools (satellites left out)
            try:
                UC.primitive_hkl(rule)
            except ValueError:
                continue
            if rule not in [n[1] for n in names]:
                names.append((rule, rule))
        self.w_ext = w.Dropdown(options=names, value='no', description='extinctions', style=st,
                                layout=w.Layout(width='290px'))
        rules = [n[1] for n in names]
        self._materials = {k: v for k, v in DictLT.dict_Materials.items()
                           if len(v) > 2 and v[2] in rules and not UC.check_cell(v[1]) and 1.5 < min(v[1][:3])
                           and max(v[1][:3]) < 60}
        self.w_material = w.Dropdown(options=[('(cell below)', '')] + [(k, k) for k in sorted(self._materials, key=str.lower)],
                                     value='', description='LaueTools material', style=st, layout=w.Layout(width='330px'))
        self.w_material.observe(self._on_material, names='value')
        self.w_ranker = w.Dropdown(options=[k for k, f in UC.RANKERS.items() if f.exists()], value=UC.RANKER,
                                   description='network ranking the spots', style=st, layout=w.Layout(width='310px'))
        self.w_scoring = w.Dropdown(options=[('intensity-aware', 'intensity'), ('Jaccard index (former, faster)', 'jaccard')],
                                    value='intensity', description='score', style=st, layout=w.Layout(width='290px'))
        self.w_emax = w.BoundedFloatText(value=emax, min=8., max=UC.EMAX_LIMIT, step=1., description='energy max (keV)', style=st,
                                         layout=w.Layout(width='190px'))
        self.w_noise = w.BoundedFloatText(value=0.3, min=0., max=5., step=0.1, description='noise (pixel)', style=st,
                                          layout=w.Layout(width='160px'))
        self.w_strong = w.BoundedIntText(value=0, min=0, max=5000, step=10, description='strongest spots kept (0: all)',
                                         style=st, layout=w.Layout(width='260px'))
        self.w_missing = w.BoundedFloatText(value=0., min=0., max=90., step=5., description='missing (%)', style=st,
                                            layout=w.Layout(width='150px'))
        self.w_false = w.BoundedIntText(value=0, min=0, max=500, step=5, description='false spots', style=st,
                                        layout=w.Layout(width='150px'))
        self.w_protect = w.Checkbox(value=True, description='never remove important spots', indent=False,
                                    layout=w.Layout(width='220px'))
        self.w_model = w.Checkbox(value=True, description='intensity model (measured-like spots)', indent=False,
                                  layout=w.Layout(width='270px'))
        self.w_element = w.Dropdown(options=SI.ELEMENTS, value='Cu', description='atoms', style=st,
                                    layout=w.Layout(width='120px'))
        self.w_depth = w.BoundedFloatText(value=SI.DEPTHS[1], min=0.1, max=1000., step=1., description='thickness (µm)',
                                          style=st, layout=w.Layout(width='180px'))
        self.w_limit = w.BoundedFloatText(value=100 * SI.DETECTION_LIMIT, min=0., max=50., step=0.1, style=st,
                                          description='detection limit (% of the brightest)', layout=w.Layout(width='310px'))
        self.w_block = w.BoundedFloatText(value=0., min=0., max=100., step=0.5, description='mosaic blocks (µm, 0: no extinction)',
                                          style=st, layout=w.Layout(width='310px'))
        self.w_top = w.BoundedIntText(value=10, min=5, max=14, step=1, description='spots of the quadruplets', style=st,
                                      layout=w.Layout(width='220px'))
        self.b_new = w.Button(description='New random orientation', icon='refresh', layout=w.Layout(width='200px'))
        self.b_run = w.Button(description='Start the indexer', icon='play', button_style='primary',
                              layout=w.Layout(width='180px'))
        self.w_pred = w.Checkbox(value=True, description='show predicted spots', indent=False,
                                 layout=w.Layout(width='180px'))
        self.w_mode = w.ToggleButtons(options=[('chosen by the indexer', 'auto'), ('my own 4 spots', 'mine')], value='auto',
                                      description='4 spots', style={'description_width': 'initial', 'button_width': '170px'})
        self.w_spots = w.Text(value='', placeholder='click 4 spots, or type 4 spot numbers', continuous_update=False,
                              description='my spots', style=st, layout=w.Layout(width='330px'))
        self.b_clear = w.Button(description='Clear', icon='trash', layout=w.Layout(width='90px'))
        self.w_hide = w.Checkbox(value=False, description='hide hkl before the run (quiz)', indent=False,
                                 layout=w.Layout(width='230px'))
        self.w_info = w.HTML()
        self._sync = False
        self.w_mode.observe(self._on_mode, names='value')
        self.w_spots.observe(self._on_text, names='value')
        self.b_clear.on_click(lambda _: self.select([]))
        self.w_status, self.w_report = w.HTML(), w.HTML()
        for c in self.w_cell + [self.w_ext, self.w_emax, self.w_noise, self.w_strong, self.w_missing, self.w_false, self.w_protect,
                                self.w_model, self.w_element, self.w_depth, self.w_limit, self.w_block]:
            c.observe(self._on_parameter, names='value')
        self.w_pred.observe(lambda _: self.draw(), names='value')
        self.b_new.on_click(self._on_new)
        self.b_run.on_click(self._on_run)
        with plt.ioff():
            self.fig, (self.ax, self.axg) = plt.subplots(1, 2, figsize=(13.5, 6.6), layout='constrained')
        live = isinstance(self.fig.canvas, w.DOMWidget)
        if live:
            self._image, view = None, self.fig.canvas
            self.fig.canvas.mpl_connect('motion_notify_event', self._on_move)
            self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        else:
            self._image = view = w.Image(format='png')
        self.box = w.VBox([w.HBox([self.w_material, self.w_ext]), w.HBox(self.w_cell + [self.w_emax]),
                           w.HBox([self.w_noise, self.w_strong, self.w_missing, self.w_false, self.w_protect]),
                           w.HBox([self.w_model, self.w_element, self.w_depth, self.w_limit]),
                           w.HBox([self.w_block, self.w_ranker, self.w_scoring]),
                           w.HBox([self.b_new, self.b_run, self.w_top, self.w_pred]),
                           w.HBox([self.w_mode, self.w_spots, self.b_clear, self.w_hide]), self.w_info, self.w_status, view, self.w_report])
        self.simulate()

    def _ipython_display_(self):
        from IPython.display import display
        display(self.box)

    # --- actions
    @property
    def lattice(self):
        """lattice parameters (a, b, c, alpha, beta, gamma) typed in the widgets"""
        return [float(c.value) for c in self.w_cell]

    @property
    def intensity_model(self):
        """options of the intensity model (unknowncell.simulate()), None if not checked"""
        for c in (self.w_element, self.w_depth, self.w_limit, self.w_block):
            c.disabled = not self.w_model.value
        if not self.w_model.value:
            return None
        return dict(element=self.w_element.value, depths=(0., float(self.w_depth.value)), limit=self.w_limit.value / 100.,
                    block=float(self.w_block.value))

    def simulate(self):
        """pattern of the current parameters (same orientation for the same seed)"""
        kept = [tuple(self.pattern['hkl'][i]) for i in self.selected] if self.pattern is not None else []
        self.result = self.comparison = self.pattern = None
        self.matrices = {}
        self.w_report.value = ''
        reason = UC.check_cell(self.lattice)
        if reason is None:
            lat = self.lattice
            if self.w_ext.value != 'no' and (max(lat[:3]) - min(lat[:3]) > 1e-6 or max(abs(v - 90) for v in lat[3:]) > 1e-6) \
                    and self.w_ext.value == 'dia':
                reason = 'the diamond extinctions need a cubic cell'
        if reason:
            self._status('Not simulated: %s.' % reason, RED)
            self._set_selection([])
            self.draw()
            return
        rng = np.random.default_rng(self.seed)
        self.orientation = Rotation.random(random_state=self.seed).as_matrix()
        self.pattern = UC.simulate(self.lattice, self.orientation, self.detector, emax=float(self.w_emax.value),
                                   extinction=self.w_ext.value, noise=float(self.w_noise.value),
                                   nb_strongest=int(self.w_strong.value), missing=self.w_missing.value / 100.,
                                   nb_false=int(self.w_false.value), protect_important=self.w_protect.value, rng=rng,
                                   intensity_model=self.intensity_model)
        p = self.pattern
        where = {tuple(h): i for i, h in enumerate(p['hkl']) if h.any()}
        self._set_selection([where[h] for h in kept if h in where])      # same reflections, e.g. new energy max
        tol = min(0.2, np.sqrt(0.06 * self.detector.solid_angle / UC.DEG ** 2 / (np.pi * max(len(p['q']), 1))))
        self._status('Orientation no. %d: %d spots given to the indexer (complete pattern up to %.0f keV: %d; in the gaps of the detector: %d; %sfalse spots: %d), primitive cell %.1f Å³, matching '
                     'tolerance %.2f°.' % (self.seed, len(p['q']), self.w_emax.value, p['nb_all'], p['nb_gaps'],
                        'below the detection limit: %d; ' % p['nb_undetected'] if self.w_model.value else '', int((~p['hkl'].any(axis=1)).sum()) if len(p['q']) else 0,
                        p['V'], tol), '#333')
        self.draw()

    def run(self):
        """start the indexer on the current pattern and compare its prediction with the truth"""
        if self.pattern is None or self.b_run.disabled:
            return
        mine = self.w_mode.value == 'mine'
        if mine and len(self.selected) != 4:
            self._status('Choose 4 spots first (%d chosen).' % len(self.selected), RED)
            return
        self.b_run.disabled = True
        self.result = self.comparison = None
        self.matrices = {}
        t0 = time.time()
        try:
            self.result = UC.index_unknown(self.pattern['q'], self.detector, emax=float(self.w_emax.value),
                                           nb_top=int(self.w_top.value), nb_threads=self.nb_threads,
                                           spots=list(self.selected) if mine else None, ranker=self.w_ranker.value, scoring=self.w_scoring.value,
                                           progress=lambda t: self._status('Indexing: %s (%.0f s)' % (t, time.time() - t0),
                                                                           BLUE))
            self._seconds = time.time() - t0
            if self.result['M'] is not None:
                self.comparison = UC.compare_lattices(self.result['M'], self.pattern['Mprim'])
            self._report()
        except Exception as err:
            self.result = None
            self._status('The indexer failed: %s: %s' % (type(err).__name__, err), RED)
            raise
        finally:
            self.b_run.disabled = False
            self.draw()

    def _on_parameter(self, _):
        if not self._sync:
            self.simulate()

    def _on_material(self, change):
        """cell and extinctions of a material of LaueTools"""
        if not change['new']:
            return
        v = self._materials[change['new']]
        self._sync = True                                   # only one simulation
        for c, x in zip(self.w_cell, v[1]):
            c.value = float(x)
        self.w_ext.value = v[2]
        self._sync = False
        self._set_selection([])
        self.simulate()

    def _on_new(self, _):
        self.seed += 1
        self._set_selection([])
        self.simulate()

    def _on_run(self, _):
        self.run()

    # --- 4 spots of the user
    def _set_selection(self, spots):
        self.selected = list(spots)
        self._sync = True
        self.w_spots.value = ', '.join(str(i) for i in self.selected)
        self._sync = False
        self._selection_info()

    def select(self, spots):
        """choose the spots of the indexer (numbers, 4 to start the indexer); previous prediction cleared"""
        self._set_selection(spots)
        self.result = self.comparison = None
        self.w_report.value = ''
        if self.w_mode.value != 'mine':
            self.w_mode.value = 'mine'                      # draws
        else:
            self.draw(keep_view=True)

    def toggle(self, spot):
        """select, or deselect, a spot"""
        if spot in self.selected:
            self.select([i for i in self.selected if i != spot])
        elif len(self.selected) < 4:
            self.select(self.selected + [spot])
        else:
            self._status('4 spots are already chosen: click one of them to deselect it first.', RED)

    def _on_mode(self, _):
        self.result = self.comparison = None
        self.w_report.value = ''
        self._selection_info()
        self.draw(keep_view=True)

    def _on_text(self, change):
        if self._sync or self.pattern is None:
            return
        n = len(self.pattern['q'])
        try:
            spots = [int(t) for t in change['new'].replace(',', ' ').split()]
        except ValueError:
            self._status('Spot numbers expected, e.g. 0, 4, 14, 81.', RED)
            return
        if len(set(spots)) != len(spots) or len(spots) > 4 or any(i < 0 or i >= n for i in spots):
            self._status('At most 4 different spot numbers from 0 to %d are expected.' % (n - 1), RED)
            return
        self.select(spots)

    def _on_click(self, event):
        toolbar = getattr(self.fig.canvas, 'toolbar', None)
        if getattr(toolbar, 'mode', '') or event.button != 1 or self.w_mode.value != 'mine' or self.b_run.disabled:
            return                                          # zoom or pan active, or spots chosen by the indexer
        i = self._spot_under(event)[1]
        if i is not None:
            self.toggle(i)

    def _selection_info(self):
        """geometry of the chosen spots (no hkl): angles, spots of the same zone"""
        if self.w_mode.value != 'mine' or self.pattern is None:
            self.w_info.value = ''
            return
        sel = self.selected
        txt = '%d / 4 spots chosen' % len(sel) + (': ' + ', '.join('%s = %d' % z for z in zip('ABCD', sel)) if sel else
                                                   ' (click them in one of the plots, or type their numbers)')
        if len(sel) == 4:
            q = self.pattern['q'][sel]
            ang = np.degrees(np.arccos(np.clip(q @ q.T, -1, 1)))[np.triu_indices(4, 1)]
            txt += '. Mutual angles %.1f to %.1f°.' % (ang.min(), ang.max())
            for k in range(4):
                tri = [i for i in range(4) if i != k]
                if abs(np.linalg.det(q[tri])) < UC.MIN_DET:
                    txt += ' <b style="color:%s">%s are (nearly) on the same zone line: no unique lattice, change one of ' \
                           'them.</b>' % (RED, ', '.join('ABCD'[i] for i in tri))
        self.w_info.value = '<div style="font-size:13px;color:%s">%s</div>' % (PURPLE, txt)

    def explain_selection(self):
        """true indices of the 4 chosen spots (primitive basis): det(A B C) and D on A, B, C; ranks given by rank_spots()"""
        p, sel = self.pattern, self.selected
        if len(sel) != 4:
            return ''
        if not p['hkl'][sel].any(axis=1).all():
            return 'Your choice contains a false spot: it cannot give the true lattice.'
        T = np.linalg.inv(p['Mprim']) @ p['M']              # indices on the primitive basis
        H = np.array([np.round(T @ h * 2) / 2 for h in p['hkl'][sel]])
        H = np.array([np.round(h * (2 if np.abs(h - np.round(h)).max() > .1 else 1)) for h in H]).astype(int)
        H = H // np.gcd.reduce(np.abs(H), axis=1)[:, None]
        det = int(round(np.linalg.det(H[:3].T)))
        txt = 'Your 4 spots: largest index %d (primitive basis), det(A B C) = %d' % (np.abs(H).max(), det)
        if det == 0:
            return txt + ': A, B, C are on the same zone.'
        co = np.linalg.solve(H[:3].T.astype(float), H[3].astype(float))
        txt += ', D = %s' % ' '.join('%+.4g %s' % z for z in zip(co, 'ABC'))
        if self.result is not None and 'proba' in self.result:
            pr = self.result['proba']
            order = np.argsort(-pr, kind='stable')
            txt += '. Ranks of the automatic choice: ' + ', '.join(
                '%s %s' % (n, int(np.where(order == i)[0][0]) + 1 if i < len(pr) else '> %d' % len(pr))
                for n, i in zip('ABCD', sel))
        return txt + '.'

    # --- texts
    def _status(self, text, color):
        self.w_status.value = '<div style="font-size:15px;color:%s"><b>%s</b></div>' % (color, text)

    def _report(self):
        r, c = self.result, self.comparison
        if r['M'] is None:
            self._status('WRONG: no lattice found (%s).' % r.get('message', ''), RED)
            if self.w_mode.value == 'mine':
                self.w_report.value = '<div>%s</div>' % self.explain_selection()
            return
        warn = '' if r['trust'] == 'reliable' else ' The indexer itself says: %s.' % r['trust']
        if c['same']:
            self._status('CORRECT lattice, score %.2f, %.1f s.%s' % (r['score'], self._seconds, warn), '#2a8c3c')
        else:
            self._status('WRONG prediction: %s. Score %.2f, %.1f s.%s' % (c['relation'], r['score'], self._seconds, warn), RED)

        def row(name, cell, color=None):
            vals = list(cell) + [cell[1] / cell[0], cell[2] / cell[0]]
            fmt = ['%.4f'] * 3 + ['%.3f'] * 3 + ['%.5f'] * 2
            return '<tr%s><td style="text-align:left;padding-right:16px">%s</td>%s</tr>' % (
                ' style="font-weight:bold;color:%s"' % color if color else '', name,
                ''.join('<td style="padding:0 8px;text-align:right">%s</td>' % (f % v) for f, v in zip(fmt, vals)))
        cell = r['cell']
        rows = row('true cell', self.lattice)
        n4, nref = '1. rough: exact solution of the 4 spots', '2. refined on %d spots' % r['nb_refined']
        if c['same']:
            rough, fine = [UC.cell_in_setting(m, c['X'], self.pattern['Mprim'], self.pattern['M'])
                           for m in (r['M_rough'], r['M'])]
            rows += row(n4, rough, ORANGE) + row(nref, fine, GREEN)
            t = np.array(self.lattice)

            def errors(v):
                e = [abs(v[k] / v[0] / (t[k] / t[0]) - 1) * 100 for k in (1, 2)]
                return 'b/a, c/a within %.3f %%, angles within %.3f°' % (max(e), np.abs(v[3:] - t[3:]).max())
            head = 'setting of the true cell'
        rows += row('1. rough, conventional (%s %s)' % (cell['system'], cell['centring']),
                    UC.rough_conventional_cell(r['M'], r['M_rough'], cell['A']), None if c['same'] else ORANGE)
        rows += row('2. refined, conventional (%s %s)' % (cell['system'], cell['centring']), cell['cell'],
                    None if c['same'] else GREEN)
        rows += row('refined, reduced primitive', cell['primitive'])
        txt = ('<table style="font-size:13px"><tr><th style="text-align:left">%s</th><th>a</th><th>b</th><th>c</th>'
               '<th>alpha</th><th>beta</th><th>gamma</th><th>b/a</th><th>c/a</th></tr>%s</table>' % (
                   '(1 and 2: %s)' % head if c['same'] else '', rows))
        txt += '<div>rms deviation of the same %d spots: rough %.3f°, refined %.4f°.' % (
            r['nb_refined'], r['rms_rough'], r['rms_refined'])
        if c['same']:
            txt += ' Errors on the true cell: rough %s; refined %s.' % (errors(rough), errors(fine))
        else:
            txt += ' <b style="color:%s">Cells of a wrong lattice.</b>' % RED
        txt += ' Rough and refined cells have the same volume (directions give no size).</div>'
        txt += '<div>matched %d of %d observed spots, %d predicted up to the cutoff; %d trial lattices, tolerance %.2f°.' % (
            r['nb_matched'], len(self.pattern['q']), r['nb_predicted'], r['nb_lattices'], r['tolerance'])
        if c['same']:
            txt += ' Size error %+.1f %% (from %s%s).' % (100 * (c['scale'] - 1), r['size_from'], '; other estimate %+.1f %%' % (
                100 * (c['scale'] * r['size_other'] - 1)) if 'size_other' in r else '')
        if r['completeness'] < 0.6 and r['size_from'] == 'clear gaps':
            txt += (' <b>Only %.0f %% of the predicted spots are seen up to the end of the pattern: the true cell is larger '
                    '(lower limit).</b>' % (100 * r['completeness']))
        hkl = self.pattern['hkl']
        txt += '</div><div>Spots which gave the prediction: ' + ', '.join(
            '%s = spot %d (true hkl %s)' % (n, s, 'false spot' if not hkl[s].any() else '%d %d %d' % tuple(hkl[s]))
            for n, s in zip('ABCD', r['quad'])) + '</div>'
        if self.w_mode.value == 'mine':
            txt += '<div style="color:%s">%s</div>' % (PURPLE, self.explain_selection())
        self.w_report.value = txt + self._matrices_report()

    def _matrices_report(self):
        """UB (pure rotation) and B0 of the prediction (conventional cell found; setting of the simulated cell if the lattice
        is correct) and of the simulation, kept in .matrices"""
        r, c, p = self.result, self.comparison, self.pattern
        self.matrices = {'conventional': UC.result_matrices(r)}
        cols = [('predicted, conventional cell found', self.matrices['conventional'])]
        note = ''
        if c['same']:
            found = UC.result_matrices(r, UC.basis_in_setting(r['M'], c['X'], p['Mprim'], p['M']))
            true = dict(UB=np.array(self.orientation), B0=np.linalg.inv(self.orientation) @ p['M'],
                        cell=np.array(self.lattice))
            self.matrices.update(setting=found, simulated=true)
            cols = [('simulated', true), ('predicted, setting of the simulated cell', found)] + cols
            R = found['UB'] @ true['UB'].T
            ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
            note = ('<div>Misorientation between predicted and simulated UB: %.4f°. B0: largest relative difference %.2f %% '
                    '(includes the size).</div>' % (
                        ang, 100 * np.abs(found['B0'] - true['B0']).max() / np.abs(true['B0']).max()))

        def mat(m):
            return '<pre style="margin:0;font-size:12px;line-height:1.3">%s</pre>' % '\n'.join(
                ' '.join('%10.6f' % (v + 0.) for v in line) for line in m)
        html = ('<div style="margin-top:8px"><b>Orientation matrix UB (pure rotation) and material matrix B0 '
                '(q = UB B0 hkl)</b></div><table style="font-size:13px"><tr><th></th>%s</tr>' % ''.join(
                    '<th style="text-align:left;padding-right:24px">%s</th>' % n for n, _ in cols))
        for key in ('UB', 'B0'):
            html += '<tr><td style="padding-right:10px"><b>%s</b></td>%s</tr>' % (key, ''.join(
                '<td style="padding-right:24px;vertical-align:top">%s</td>' % mat(m[key]) for _, m in cols))
        html += '</table>'
        for n, m in cols:
            html += ('<div style="margin-top:6px"><b>%s</b>, to copy (one click selects all):</div>' % n) + ''.join(
                '<pre style="margin:2px 0;font-size:12px;user-select:all;white-space:pre-wrap">%s</pre>' % t
                for t in ('UB = ' + UC.matrix_text(m['UB']), 'B0 = ' + UC.matrix_text(m['B0'])))
        return html + note + ('' if c['same'] else '<div style="color:%s"><b>Matrices of a wrong lattice.</b>'
                                           '</div>' % RED)

    # --- figure
    def draw(self, keep_view=False):
        """draw the measured pattern and the simulation of the current solution (keep_view: keep the zoom)"""
        view = [(a.get_xlim(), a.get_ylim()) for a in (self.ax, self.axg)] if keep_view else None
        for ax in (self.ax, self.axg):
            ax.clear()
        self._points = ()
        self._hover, p, d = None, self.pattern, self.detector
        ax, axg = self.ax, self.axg
        ax.set(xlim=(0, d.nx), ylim=(d.ny, 0), xlabel='X (pixel)', ylabel='Y (pixel)', aspect='equal')
        ax.set_title('detector frame')
        bx = np.r_[np.linspace(0, d.nx, 40), np.full(40, d.nx), np.linspace(d.nx, 0, 40), np.zeros(40)]
        by = np.r_[np.zeros(40), np.linspace(0, d.ny, 40), np.full(40, d.ny), np.linspace(d.ny, 0, 40)]
        if d.gaps:
            for lo, hi in d.gaps['x']:
                ax.axvspan(lo, hi + 1, color='0.9', lw=0, zorder=0)
            for lo, hi in d.gaps['y']:
                ax.axhspan(lo, hi + 1, color='0.9', lw=0, zorder=0)
        axg.plot(*d.gnomonic(d.q_from_xy(bx, by)), '-', color='0.7', lw=1)
        axg.set(xlabel='gnomonic X', ylabel='gnomonic Y', aspect='equal')
        axg.set_title('gnomonic plane (tangent at the centre of the detector)')
        if p is not None and len(p['q']):
            gx, gy = d.gnomonic(p['q'])
            xy = ((ax, p['x'], p['y']), (axg, gx, gy))
            n = len(gx)
            size = np.clip(34 - 28 * np.arange(n) / max(n, 60), 5, None)
            if self.w_model.value:                                  # area of the markers: ln of the intensity
                low = np.log(max(self.w_limit.value / 100., 1e-4)) - 1.
                size = 3 + 75 * np.clip(1 - p['logi'] / low, 0, 1) ** 2
            false = ~p['hkl'].any(axis=1)
            if len(p.get('x_removed', ())):
                rx, ry = p['x_removed'], p['y_removed']
                for a, x, y in ((ax, rx, ry), (axg, *d.gnomonic(d.q_from_xy(rx, ry)))):
                    a.scatter(x, y, s=9, facecolors='none', edgecolors='0.72', lw=.6, label='removed (not given to the indexer)')
            for a, x, y in xy:
                a.scatter(x[~false], y[~false], s=size[~false], color=GREY, lw=0, label='observed (simulated)')
                if false.any():
                    a.scatter(x[false], y[false], s=24, marker='s', facecolors='none', edgecolors='k', lw=.8,
                              label='false spot')
            r = self.result
            if r is not None and len(r['top']) and self.w_mode.value == 'auto':
                for a, x, y in xy:
                    a.scatter(x[r['top']], y[r['top']], s=110, facecolors='none', edgecolors=ORANGE, lw=1.3,
                              label='best ranked spots')
            if r is not None and r['M'] is not None:
                if self.w_pred.value:
                    s = UC.predicted_spots(r['M'], d, float(self.w_emax.value))
                    if len(s['x']):
                        for a, x, y in ((ax, s['x'], s['y']), (axg, *d.gnomonic(s['q']))):
                            a.scatter(x, y, s=48, marker='+', color=BLUE, lw=1.1, label='predicted lattice', zorder=3)
                for a, x, y in xy:
                    a.scatter(x[r['quad']], y[r['quad']], s=210, marker='*', color=RED, edgecolors='k', lw=.6, zorder=5,
                              label='4 spots of the prediction')
                    for name, s in zip('ABCD', r['quad']):
                        t = name + ('' if not p['hkl'][s].any() else ' (%d %d %d)' % tuple(p['hkl'][s]))
                        a.annotate(t, (x[s], y[s]), xytext=(9, 7), textcoords='offset points', color=RED, weight='bold',
                                   fontsize=10, zorder=6, bbox=dict(boxstyle='round,pad=.1', fc='white', ec='none', alpha=.75))
            if self.w_mode.value == 'mine' and self.selected:
                sel, done = self.selected, r is not None and r['M'] is not None
                for a, x, y in xy:
                    a.scatter(x[sel], y[sel], s=150, marker='D', facecolors='none', edgecolors=PURPLE, lw=2, zorder=4,
                              label='my 4 spots')
                    for name, i in zip('ABCD', sel):
                        if not done:
                            a.annotate(name, (x[i], y[i]), xytext=(9, 7), textcoords='offset points', color=PURPLE,
                                       weight='bold', fontsize=11, zorder=6)
            handles, labels = ax.get_legend_handles_labels()
            self.fig.legends.clear()
            self.fig.legend(handles, labels, loc='outside lower center', ncol=6, frameon=False, fontsize=9)
            self._points = xy
        if view is not None:
            for a, (xl, yl) in zip((ax, axg), view):
                a.set(xlim=xl, ylim=yl)
        if self.result is not None:
            ok = bool(self.comparison and self.comparison['same'])
            self.fig.suptitle('CORRECT PREDICTION' if ok else 'WRONG PREDICTION', color='#2a8c3c' if ok else RED,
                              weight='bold', fontsize=15)
            for a in (ax, axg):
                for sp in a.spines.values():
                    sp.set(color='#2a8c3c' if ok else RED, linewidth=2.5)
        else:
            self.fig.suptitle('')
            for a in (ax, axg):
                for sp in a.spines.values():
                    sp.set(color='k', linewidth=.8)
        if self._image is not None:
            png = io.BytesIO()
            self.fig.savefig(png, format='png', dpi=80)
            self._image.value = png.getvalue()
        else:
            self.fig.canvas.draw_idle()

    def _spot_under(self, event):
        """axes and number of the spot closest to the mouse (None if farther than 10 screen pixels)"""
        if self.pattern is not None and event.inaxes is not None:
            for a, x, y in self._points:
                if event.inaxes is a:
                    pix = a.transData.transform(np.c_[x, y])
                    dist = np.hypot(pix[:, 0] - event.x, pix[:, 1] - event.y)
                    return (a, int(dist.argmin())) if dist.min() < 10 else (a, None)
        return None, None

    def _on_move(self, event):
        """number, hkl and energy of the spot under the mouse (number only in quiz mode, before the run)"""
        a, i = self._spot_under(event)
        if i is None or (a, i) == self._hover:
            return
        h = self.pattern['hkl'][i]
        t = 'spot %d' % i
        if self.result is not None or not self.w_hide.value:
            t += ': false spot' if not h.any() else ': (%d %d %d) %.2f keV' % (*h, self.pattern['energy'][i])
        if self.w_model.value:
            t += ', I / brightest %.2g' % np.exp(self.pattern['logi'][i])
        a.set_title(t)
        self._hover = (a, i)
        self.fig.canvas.draw_idle()
