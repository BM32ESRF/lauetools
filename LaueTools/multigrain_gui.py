# -*- coding: utf-8 -*-
"""
Notebook GUI (ipywidgets) to test the indexing of Laue patterns of SEVERAL grains of a KNOWN cell (twins, variants,
random grains) on simulated patterns (LaueTools.multigrain_sim): see
notebooks/3_indexing/x15_multigrain_indexing_test.ipynb

Lauetools project
"""
import ast
import html
import io
import time
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

from LaueTools import dict_LaueTools as DictLT
from LaueTools import multigrain_sim as MS
from LaueTools import unknowncell as UC

COLORS = ('#1f6fb4', '#d62728', '#2ca02c', '#7b2cbf')
GOOD, BAD = '#2a8c3c', '#d62728'                 # frame and verdict: all grains found without false grain, or not
GREY = '#8a8a8a'
NIMNGA_5M = dict(lattice=(4.26, 5.6266, 21.171, 90., 90.3, 90.), extinction='no',
                 parent='[[0.5, 0.5, 0], [0, 0, 1], [2.5, -2.5, 0]]')
STRUCTURES = [('random atoms of one element', 'random'), ('NiMnGa 5M (40 atoms, modulated)', 'NiMnGa_5M')]


class MultigrainTestGUI:
    """simulate a pattern of 1 to 4 grains of one material, index it (LaueTools with spot removal, and without spot
    removal: multigrain), compare with the truth. After a run: .pattern, .results ({method: dict(grains, comparison,
    time)}). figsize (inches) and dpi of the figure: smaller values shrink the plots"""
    MAX_GRAINS = 4

    def __init__(self, detector: Optional[UC.DetectorMap] = None, seed: int = 0, indexing: Optional[dict] = None,
                 figsize=(13.5, 6.4), dpi: int = 70):
        import ipywidgets as w
        self.detector = detector if detector is not None else UC.DetectorMap(**UC.EIGER4M)
        self.seed = int(seed)
        self.dpi = int(dpi)
        self.pattern, self.results, self.variants = None, {}, None
        st = {'description_width': 'initial'}
        small = w.Layout(width='150px')
        names = ('a (Å)', 'b (Å)', 'c (Å)', 'alpha (°)', 'beta (°)', 'gamma (°)')
        self.w_cell = [w.FloatText(value=v, description=n, step=0.01 if i < 3 else 0.1, layout=small,
                                   style={'description_width': '62px'})
                       for i, (n, v) in enumerate(zip(names, (3.6, 3.6, 3.6, 90., 90., 90.)))]
        rules = sorted(set(v for v in DictLT.dict_Extinc.values() if isinstance(v, str)))
        self.w_ext = w.Dropdown(options=rules, value='fcc' if 'fcc' in rules else rules[0], description='extinctions',
                                style=st, layout=w.Layout(width='240px'))
        mats = sorted((k for k, v in DictLT.dict_Materials.items() if len(v) > 2 and v[2] in rules
                       and not UC.check_cell(v[1])), key=str.lower)
        self.w_material = w.Dropdown(options=[('(cell below)', ''), ('NiMnGa 5M (preset)', '_NiMnGa_5M')] +
                                     [(k, k) for k in mats], value='', description='LaueTools material', style=st,
                                     layout=w.Layout(width='330px'))
        self.w_structure = w.Dropdown(options=STRUCTURES, value='random', description='intensities', style=st,
                                      layout=w.Layout(width='370px'))
        from LaueTools import spotintensity as SI
        self.w_element = w.Dropdown(options=SI.ELEMENTS, value='Cu', description='atoms', style=st,
                                    layout=w.Layout(width='120px'))
        self.w_parent = w.Text(value='', placeholder='e.g. [[0.5,0.5,0],[0,0,1],[2.5,-2.5,0]]',
                               description='cubic parent: a, b, c of the cell (rows)', style=st,
                               layout=w.Layout(width='560px'))
        self.w_rel, self.w_frac, self.w_on = [], [], []
        for k in range(self.MAX_GRAINS):
            self.w_rel.append(w.Text(value='reference' if k == 0 else ('60 [1 1 1]' if k == 1 else 'random'),
                                     disabled=k == 0, description='grain %d' % k, style=st, layout=w.Layout(width='260px')))
            self.w_frac.append(w.BoundedFloatText(value=1. if k == 0 else 0.5, min=0.001, max=10., step=0.1,
                                                  description='fraction', style=st, layout=w.Layout(width='150px')))
            self.w_on.append(w.Checkbox(value=k < 2, description='on', indent=False, disabled=k == 0,
                                        layout=w.Layout(width='60px')))
        self.w_emax = w.BoundedFloatText(value=20., min=8., max=UC.EMAX_LIMIT, step=1., description='energy max (keV)',
                                         style=st, layout=w.Layout(width='190px'))
        self.w_emaxmr = w.BoundedFloatText(value=18., min=8., max=UC.EMAX_LIMIT, step=1.,
                                           description='energy max of indexing (keV)', style=st, layout=w.Layout(width='240px'))
        self.w_noise = w.BoundedFloatText(value=0.3, min=0., max=5., step=0.1, description='noise (pixel)', style=st,
                                          layout=w.Layout(width='160px'))
        self.w_limit = w.BoundedFloatText(value=0.2, min=0., max=50., step=0.05,
                                          description='detection limit (% of brightest)', style=st,
                                          layout=w.Layout(width='270px'))
        self.w_merge = w.BoundedFloatText(value=1.5, min=0., max=10., step=0.5, description='unresolved (pixel)',
                                          style=st, layout=w.Layout(width='190px'))
        self.w_missing = w.BoundedFloatText(value=0., min=0., max=90., step=5., description='missing (%)', style=st,
                                            layout=w.Layout(width='150px'))
        self.w_false = w.BoundedIntText(value=0, min=0, max=500, step=5, description='false spots', style=st,
                                        layout=w.Layout(width='150px'))
        self.w_methods = w.SelectMultiple(options=[('LaueTools (spots of each grain removed)', 'lauetools'),
                                                   ('without spot removal (multigrain)', 'no removal')],
                                          value=('lauetools', 'no removal'), description='methods', style=st,
                                          layout=w.Layout(width='420px', height='48px'))
        self.w_laws = w.Dropdown(options=[('generic (2-, 3-, 4-fold, low indices)', 'generic'),
                                          ('generic + parent variants', 'both'), ('parent variants only', 'variants')],
                                 value='generic', description='laws tried (no removal)', style=st,
                                 layout=w.Layout(width='420px'))
        import yaml
        self.w_indexing = w.Textarea(value=yaml.safe_dump(indexing or {}, default_flow_style=None),
                                     placeholder="options of the section 'indexing' of a configuration (YAML), e.g. "
                                                 "dict_indexrefine: {central spots indices: zones, nlutmax: 4}",
                                     description='LaueTools options', style=st, layout=w.Layout(width='700px', height='60px'))
        self.w_minnew = w.BoundedIntText(value=8, min=3, max=100, step=1, description='min own spots of a grain',
                                         style=st, layout=w.Layout(width='220px'))
        self.b_new = w.Button(description='New random orientation', icon='refresh', layout=w.Layout(width='200px'))
        self.b_run = w.Button(description='Index', icon='play', button_style='primary', layout=w.Layout(width='120px'))
        self.w_status, self.w_report = w.HTML(), w.HTML()
        self.w_material.observe(self._on_material, names='value')
        for c in (self.w_cell + [self.w_ext, self.w_structure, self.w_element, self.w_parent, self.w_emax, self.w_noise,
                                 self.w_limit, self.w_merge, self.w_missing, self.w_false] + self.w_rel + self.w_frac + self.w_on):
            c.observe(lambda _: self.simulate(), names='value')
        self.b_new.on_click(self._on_new)
        self.b_run.on_click(lambda _: self.run())
        with plt.ioff():
            self.fig, self.axes = plt.subplots(1, 2, figsize=tuple(figsize), layout='constrained')
        self._image = w.Image(format='png')
        self.box = w.VBox([w.HBox([self.w_material, self.w_ext, self.w_structure, self.w_element]),
                           w.HBox(self.w_cell), self.w_parent] +
                          [w.HBox([self.w_on[k], self.w_rel[k], self.w_frac[k]]) for k in range(self.MAX_GRAINS)] +
                          [w.HBox([self.w_emax, self.w_noise, self.w_limit, self.w_merge]),
                           w.HBox([self.w_missing, self.w_false, self.w_emaxmr]),
                           w.HBox([self.w_methods, w.VBox([self.w_laws, self.w_minnew])]), self.w_indexing,
                           w.HBox([self.b_new, self.b_run]), self.w_status, self._image, self.w_report])
        self.simulate()

    def _ipython_display_(self):
        from IPython.display import display
        display(self.box)

    # --- parameters
    @property
    def lattice(self):
        """lattice parameters (a, b, c, alpha, beta, gamma) typed in the widgets"""
        return [float(c.value) for c in self.w_cell]

    @property
    def atoms(self):
        """atoms of the structure chosen in the menu (for the intensities), None for the default structure factor"""
        if self.w_structure.value == 'NiMnGa_5M':
            from LaueTools import compound_intensity as CI
            return CI.ni2mnga_5m_atoms(self.lattice, amplitude=0.27)
        return None

    @property
    def indexing(self) -> dict:
        """indexing parameters typed in the YAML text widget (dict)"""
        import yaml
        return yaml.safe_load(self.w_indexing.value) or {}

    def _on_material(self, change):
        key = change['new']
        if not key:
            return
        if key == '_NiMnGa_5M':
            lat, ext, parent, structure = NIMNGA_5M['lattice'], NIMNGA_5M['extinction'], NIMNGA_5M['parent'], 'NiMnGa_5M'
        else:
            v = DictLT.dict_Materials[key]
            lat, ext, parent, structure = v[1], v[2], '', 'random'
        for c, x in zip(self.w_cell, lat):
            c.value = float(x)
        self.w_ext.value = ext if ext in self.w_ext.options else self.w_ext.value
        self.w_parent.value = parent
        self.w_structure.value = structure
        if parent:                      # measured twin relations of a NiMnGa 5M map (domains D0 -> D1, D0 -> needle)
            self.w_rel[1].value = '86.35 [1 0 -0.2]'
            self.w_rel[2].value = '179.9 [1 0 -0.2]'
        self.simulate()

    def _on_new(self, _):
        self.seed += 1
        self.simulate()

    def _status(self, text, color=None):
        """status line; no colour given: colour of the notebook theme (readable on light and dark backgrounds)"""
        style = 'font-size:14px' + (';color:%s' % color if color else '')
        self.w_status.value = '<div style="%s"><b>%s</b></div>' % (style, html.escape(text))

    # --- actions
    def simulate(self):
        """pattern of the current parameters (same orientation of grain 0 for the same seed)"""
        self.results, self.pattern = {}, None
        self.w_report.value = ''
        lat = self.lattice
        reason = UC.check_cell(lat)
        try:
            if reason:
                raise ValueError(reason)
            self.variants = MS.parent_variants(lat, np.array(ast.literal_eval(self.w_parent.value), float))\
                if self.w_parent.value.strip() else None
            rng = np.random.default_rng(self.seed)
            U0 = Rotation.random(random_state=self.seed).as_matrix()
            rots, fracs, self.relations = [U0], [self.w_frac[0].value], ['reference']
            for k in range(1, self.MAX_GRAINS):
                if self.w_on[k].value:
                    G = MS.relation(self.w_rel[k].value, lat, rng, self.variants)
                    rots.append(U0 @ G if G is not None else Rotation.random(random_state=rng.integers(1 << 30)).as_matrix())
                    fracs.append(self.w_frac[k].value)
                    self.relations.append(self.w_rel[k].value)
            self.pattern = MS.simulate_grains(lat, self.w_ext.value, rots, fracs, self.detector,
                                              emax=float(self.w_emax.value), noise=float(self.w_noise.value),
                                              missing=self.w_missing.value / 100., nb_false=int(self.w_false.value),
                                              merge=float(self.w_merge.value),
                                              intensity_model=dict(element=self.w_element.value,
                                                                   limit=self.w_limit.value / 100.),
                                              atoms=self.atoms, rng=rng)
        except Exception as err:
            self._status('Not simulated: %s' % err, BAD)
            self.draw()
            return
        p = self.pattern
        self._status('Orientation no. %d: %d spots (%s), %.0f %% of the spots of a grain within 3 px of a spot of '
                     'another grain%s.' % (self.seed, len(p['x']), ', '.join('grain %d: %d (own %d)' % (k, g['nb'], g['nb_own'])
                                                                              for k, g in enumerate(p['grains'])),
                                           100 * p['shared'].mean() if len(p['x']) else 0,
                                           '. Variants of the parent: %s' % '; '.join(
                                               '%d: %s' % (k, MS.describe_rotation(G, lat)) for k, G in enumerate(self.variants))
                                           if self.variants else ''))
        self.draw()

    def run(self):
        """index the current pattern with the chosen methods and compare with the truth"""
        if self.pattern is None or self.b_run.disabled:
            return
        self.b_run.disabled = True
        t0 = time.time()
        self._status('Indexing ... (first run for a cell: LaueTools builds its angular look-up table)')
        try:
            lat = self.lattice
            laws = []
            if self.w_laws.value in ('generic', 'both'):
                laws += MS.generic_laws(lat)
            if self.w_laws.value in ('variants', 'both') and self.variants:
                laws += self.variants[1:]
            self.results = MS.run_test(self.pattern, self.detector, methods=self.w_methods.value or ('lauetools',),
                                       laws=laws, emax_MR=float(self.w_emaxmr.value), indexing=self.indexing,
                                       options=dict(min_new=int(self.w_minnew.value)))
            ok, verdict = self.verdict()
            self._status('%s, %.0f s.' % (verdict, time.time() - t0), GOOD if ok else BAD)
        except Exception as err:
            self._status('Indexing failed: %s' % err, BAD)
        finally:
            self.b_run.disabled = False
        self.report()
        self.draw()

    # --- display
    def verdict(self):
        """(True if every method found every simulated grain without false grain, text per method)"""
        parts, ok = [], bool(self.results)
        for m, r in self.results.items():
            c = r['comparison']
            good = c['found_all'] and c['false'] == 0
            ok &= good
            miss = [k for k, g in enumerate(c['grains']) if not g['found']]
            parts.append('%s: %s' % (m, 'CORRECT' if good else 'WRONG (%s)' % ', '.join(
                (['grain %s missed' % ', '.join(map(str, miss))] if miss else []) +
                (['%d false grain(s)' % c['false']] if c['false'] else []))))
        return ok, ' | '.join(parts)

    def report(self):
        """HTML table comparing, for each method, the grains found with the simulated ones"""
        rows = []
        for m, r in self.results.items():
            c = r['comparison']
            for k, g in enumerate(c['grains']):
                rows.append('<tr><td>%s</td><td style="color:%s">grain %d (%s)</td><td>%s</td><td>%s</td><td>%s</td>'
                            '<td>%s</td><td>%s</td><td>%s</td></tr>' % (
                                m if k == 0 else '', COLORS[k % 4], k, html.escape(self.relations[k]),
                                'yes' if g['found'] else ('<b style="color:#f28e2b">wrong setting</b>'
                                                          if g.get('wrong_setting') else '<b style="color:#d62728">no</b>'),
                                '%.3f' % g['misorientation'] if g['found'] else '-',
                                g['nb'] if g['found'] else '-', g['pixdev'] if g['found'] else '-',
                                g['von_mises'] if g['found'] else '-',
                                ('%d false, %.1f s' % (c['false'], r['time'])) if k == 0 else ''))
        self.w_report.value = ('<table style="border-collapse:collapse"><tr><th>method</th><th>simulated grain</th>'
                               '<th>found</th><th>misorientation (°)</th><th>refined spots</th><th>pixdev</th>'
                               '<th>strain error (von Mises, 1e-3)</th><th>false grains, time</th></tr>%s</table>'
                               % ''.join(rows)) if rows else ''

    def draw(self):
        """draw the simulated pattern and the spots of the grains found"""
        ax, axr = self.axes
        for a in self.axes:
            a.clear()
            a.set_xlim(0, self.detector.nx)
            a.set_ylim(self.detector.ny, 0)
            a.set_aspect('equal')
            a.set_xlabel('X (pixel)')
            a.set_ylabel('Y (pixel)')
        p = self.pattern
        if p is not None and len(p['x']):
            s = 4 + 40 * np.exp(np.clip(p['logi'], -8, 0) / 3)
            for k in range(len(p['grains'])):
                m = p['owner'] == k
                ax.scatter(p['x'][m], p['y'][m], s=s[m], c=COLORS[k % 4], label='grain %d (%s)' % (k, self.relations[k]))
            m = p['owner'] < 0
            if m.any():
                ax.scatter(p['x'][m], p['y'][m], s=10, c=GREY, marker='x', label='false spots')
            m = p['shared']
            ax.scatter(p['x'][m], p['y'][m], s=60, facecolors='none', edgecolors='k', lw=.8,
                       label='within 3 px of another grain')
            ax.legend(fontsize=8, loc='lower right')
            ax.set_title('simulated (size ~ intensity)', fontsize=10)
            axr.scatter(p['x'], p['y'], s=6, c='0.6')
            markers = {'lauetools': ('o', 70), 'no removal': ('s', 30)}
            for meth, r in self.results.items():
                mk, sz = markers.get(meth, ('o', 50))
                for g in r['grains']:
                    from scipy.linalg import polar
                    sim = UC.simulate(self.lattice, polar(np.asarray(g['UB'], float))[0], self.detector,
                                      emax=float(self.w_emax.value), extinction=self.w_ext.value, noise=0.,
                                      intensity_model=None)
                    c = self._grain_color(meth, g)
                    axr.scatter(sim['x'], sim['y'], s=sz, marker=mk, facecolors='none', edgecolors=c, lw=.7,
                                label='%s: %s' % (meth, self._grain_name(meth, g)))
            if self.results:
                axr.legend(fontsize=7, loc='lower right')
            axr.set_title('grains found (o LaueTools, □ no removal)', fontsize=10)
        if self.results:                   # coloured frame around the 2 plots: green = good prediction, red else
            ok, verdict = self.verdict()
            col = GOOD if ok else BAD
            self.fig.suptitle(verdict, color=col, weight='bold', fontsize=12)
            self.fig.patch.set(edgecolor=col, linewidth=6)
            for a in self.axes:
                for sp in a.spines.values():
                    sp.set(color=col, linewidth=2.5)
        else:
            self.fig.suptitle('')
            self.fig.patch.set(edgecolor='white', linewidth=0)
            for a in self.axes:
                for sp in a.spines.values():
                    sp.set(color='k', linewidth=.8)
        buf = io.BytesIO()
        self.fig.savefig(buf, format='png', dpi=self.dpi, edgecolor=self.fig.get_edgecolor())
        self._image.value = buf.getvalue()

    def _match(self, meth, g):
        from LaueTools import multigrain as MG
        B = MS.B_matrix(self.lattice)
        ops = MG.lattice_operations(self.lattice)
        m = [MG.misorientation(np.asarray(g['UB'], float), t['U'], B, ops) for t in self.pattern['grains']]
        k = int(np.argmin(m))
        return k if m[k] < 0.3 else -1

    def _grain_color(self, meth, g):
        k = self._match(meth, g)
        return COLORS[k % 4] if k >= 0 else 'k'

    def _grain_name(self, meth, g):
        k = self._match(meth, g)
        return ('grain %d' % k) if k >= 0 else 'false grain'
