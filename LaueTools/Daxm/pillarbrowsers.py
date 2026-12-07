"""Interactive browsers (ipywidgets) of a pillar measured by DAXM wire scans at a grid of sample points
(fscan2d xps ... zf ...: lines of points along xps, lines along yps):

- SpotSectionBrowser: sections of the cloud of the spots placed in the pillar (daxm_workflow.points_spots()):
  at a given xb (side view as the sketch of the set-up: yb along the beam, zb vertical), at a given yb (view along
  the beam) and at a given z (plane parallel to the pillar axis yps and to xps), quantity per bin from a menu
  (nb of spots by default)
- RoiPresenceBrowser: existence of each spot (ROI of the map) over the points (daxm_workflow.points_roi_presence())
- VoxelBrowser: voxel chosen with sliders (line = yps, point = xps, position along the beam), its position in 3D,
  its Laue pattern and the spots of the point along the beam; .cor file of the voxel on demand

Frames (daxm_workflow.sample_coordinates(), beam_coordinates()): beam frame yb along the beam, zb vertical, xb along
xps; sample frame x along xps, y along yps (pillar axis, tilted by tilt from the beam), z normal to the sample
holder surface. Works with %matplotlib widget (ipympl) and %matplotlib inline (figures drawn again).
"""
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt

from LaueTools import daxm_workflow as DW
from LaueTools.Daxm import quickdaxm as QD

# columns of spots.csv offered in the menu of the quantities (mean per bin), if present
SPOT_QUANTITIES = ('intensity', 'ybeam', 'depth', 'extent', 'nb_dips', 'wire', 'ybeam_onset', 'ybeam_end', 'X', 'Y')


def _robust_range(values, percentiles=(0.5, 99.5), margin: float = 1.) -> Tuple[float, float]:
    """range of values without the outliers (spots far from the pillar), widened by margin"""
    values = np.asarray(values, dtype=float)
    lo, hi = np.nanpercentile(values, percentiles)
    return float(lo - margin), float(hi + margin)


def _edges(values: np.ndarray, step: float) -> np.ndarray:
    """bin edges of a coordinate: midpoints between its discrete values (positions of the points or of the lines, at
    most ~60 values), else regular bins of step microns"""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.array([0., 1.])
    unique = np.unique(np.round(values, 2))
    if 1 < len(unique) <= 60 and np.min(np.diff(unique)) > 0.2:
        mid = 0.5 * (unique[1:] + unique[:-1])
        first, last = unique[0] - (mid[0] - unique[0]), unique[-1] + (unique[-1] - mid[-1])
        return np.concatenate([[first], mid, [last]])
    lo, hi = np.floor(values.min() / step) * step, np.ceil(values.max() / step) * step
    return np.arange(lo, hi + step * 1.001, step)


def _binned(data, u: str, v: str, quantity: str, edges_u, edges_v) -> np.ndarray:
    """2D map (v rows, u columns) of a quantity of the spots of data: 'nb of spots', 'intensity (sum)' or the mean of
    a column"""
    if quantity == 'nb of spots':
        h, _, _ = np.histogram2d(data[v], data[u], bins=(edges_v, edges_u))
        return np.where(h > 0, h, np.nan)
    if quantity == 'intensity (sum)':
        h, _, _ = np.histogram2d(data[v], data[u], bins=(edges_v, edges_u), weights=data['intensity'])
        n, _, _ = np.histogram2d(data[v], data[u], bins=(edges_v, edges_u))
        return np.where(n > 0, h, np.nan)
    ok = np.isfinite(data[quantity].astype(float))
    d = data[ok]
    s, _, _ = np.histogram2d(d[v], d[u], bins=(edges_v, edges_u), weights=d[quantity].astype(float))
    n, _, _ = np.histogram2d(d[v], d[u], bins=(edges_v, edges_u))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(n > 0, s / n, np.nan)


def _arrows_side_view(ax, tilt: float):
    """beam (red) and pillar axis yps (black, at tilt from the beam) in a (yb, zb) plot"""
    t = np.radians(tilt)
    lo, hi = sorted(ax.get_xlim())
    z0, z1 = sorted(ax.get_ylim())
    length = min(0.15 * (hi - lo), 0.8 * (z1 - z0) / np.sin(t))
    ox, oz = lo + 0.05 * (hi - lo), z0 + 0.08 * (z1 - z0)
    ax.annotate('', xy=(ox + length * np.cos(t), oz + length * np.sin(t)), xytext=(ox, oz),
                arrowprops=dict(arrowstyle='->', lw=1.5))
    ax.text(ox + length * np.cos(t), oz + length * np.sin(t), ' yps (pillar axis)', fontsize=7, va='bottom')
    ax.annotate('', xy=(ox + length, oz), xytext=(ox, oz), arrowprops=dict(arrowstyle='->', color='C3', lw=1.5))
    ax.text(ox + length, oz, 'beam ', color='C3', fontsize=7, va='top', ha='right')


def can_be_live() -> bool:
    """interactive figures possible: ipympl installed (whatever %matplotlib: inline is fine, the live figures get
    their own ipympl canvas)"""
    try:
        import ipympl.backend_nbagg  # noqa: F401
        return True
    except Exception:
        return False


def live_canvas(fig):
    """interactive ipympl canvas (widget) of a figure made with pyplot, independent of the backend of %matplotlib
    (figure removed from pyplot: not drawn again by the inline backend, not closed by plt.close('all')); opaque white
    background (JupyterLab dark themes: no black figure)"""
    from ipympl.backend_nbagg import Canvas, FigureManager
    plt.close(fig)
    fig.patch.set_facecolor('white')
    fig.patch.set_alpha(1.)
    FigureManager(Canvas(fig), 0)
    fig.canvas.header_visible = False
    fig.canvas.toolbar_position = 'left'
    return fig.canvas


_CELL_WIDGETS: Dict[str, list] = {}


def _cell_key(key: Optional[str] = None) -> str:
    """key of the notebook cell being run (JupyterLab sends its id with each execution), else the given key"""
    if key is not None:
        return str(key)
    try:
        from IPython import get_ipython
        parent = get_ipython().kernel.get_parent()
        return str(parent.get('metadata', {}).get('cellId') or 'default')
    except Exception:
        return 'default'


def release(key: Optional[str] = None):
    """close the widgets displayed by the previous run of this cell (figure canvases, images, plotly figures,
    controls): their figures leave the kernel memory and the browser drops their views (memory, WebGL contexts),
    which otherwise pile up at each run of a heavy cell"""
    for w in _CELL_WIDGETS.pop(_cell_key(key), []):
        try:
            fig = getattr(w, 'figure', None)
            w.close()
            if fig is not None:
                plt.close(fig)
        except Exception:
            pass


def keep(*ws, key: Optional[str] = None):
    """widgets displayed by this cell: closed by release() at its next run"""
    _CELL_WIDGETS.setdefault(_cell_key(key), []).extend(ws)
    return ws[0] if len(ws) == 1 else ws


class FigureView:
    """area of a matplotlib figure (made with matplotlib.figure.Figure or pyplot) in a widget box, the figure being
    replaced in place: static image (ipywidgets.Image: no Output widget, always drawn by the frontend) or, live,
    interactive ipympl canvas (zoom, pan, hovering, 3D rotation) fully redrawn after its display. The previous
    canvas is closed at each change (no figures piling up in memory)"""

    def __init__(self, dpi: int = 90, key: Optional[str] = None):
        import ipywidgets as widgets
        self.dpi, self.key, self.canvas = dpi, key, None
        self.box = keep(widgets.Box(layout=widgets.Layout(width='100%')), key=key)

    def _close_old(self, keep_canvas=None):
        for w in self.box.children:
            if w is keep_canvas:
                continue
            try:
                fig = getattr(w, 'figure', None)
                w.close()
                if fig is not None:
                    plt.close(fig)
            except Exception:
                pass

    def show(self, fig, live: bool = False):
        """Show the matplotlib figure fig in the box, replacing the previous one.

        live: False draws a static png image (ipywidgets.Image); True an interactive ipympl canvas (reused when it
        already shows fig). Returns the widget shown."""
        import io
        import ipywidgets as widgets
        plt.close(fig)   # out of pyplot: not drawn again by the inline backend
        if live:
            canvas = self.canvas if self.canvas is not None and self.canvas.figure is fig else live_canvas(fig)
            self._close_old(keep_canvas=canvas)
            self.box.children = (canvas,)
            keep(canvas, key=self.key)
            self.canvas = canvas
            canvas._force_full = True
            canvas.draw_idle()
            return canvas
        png = io.BytesIO()
        fig.savefig(png, format='png', dpi=self.dpi, facecolor='white')
        image = keep(widgets.Image(value=png.getvalue(), format='png',
                                   layout=widgets.Layout(max_width='100%', height='auto')), key=self.key)
        self._close_old()
        self.box.children = (image,)
        self.canvas = None
        return image


def show_figure(fig, live: bool = False, dpi: int = 90, key: Optional[str] = None):
    """display a figure made with pyplot whatever %matplotlib, with a checkbox LIVE above it: unchecked, static image
    (always displayed by the frontend); checked, interactive figure on its own ipympl canvas (zoom, pan, hovering),
    fully redrawn after its display (no black first display of the widget backend). The figure leaves pyplot (no
    second display by plt.show() or the inline backend). The widgets of the previous run of the cell are closed
    first (memory)"""
    import ipywidgets as widgets
    from IPython.display import display
    release(key)
    live_ok = can_be_live()
    view = FigureView(dpi=dpi, key=key)
    w_live = keep(widgets.Checkbox(value=bool(live) and live_ok, description='LIVE (zoom, pan, hovering)',
                                   indent=False, disabled=not live_ok, layout=widgets.Layout(width='220px')), key=key)
    w_live.observe(lambda change: view.show(fig, live=w_live.value), names='value')
    display(keep(widgets.VBox([w_live, view.box]), key=key))
    view.show(fig, live=w_live.value)
    return w_live


class _Browser:
    """common part: widgets on top, figure drawn again in an Output widget at each change; checkbox LIVE: interactive
    figure (%matplotlib widget: zoom, mouse hovering), else static image (always displayed by the frontend)"""

    def _setup_output(self, live: bool = False):
        import ipywidgets as widgets
        self.out = widgets.Output()
        self.fig = None
        live_ok = can_be_live()
        self.w_live = widgets.Checkbox(value=bool(live) and live_ok, description='LIVE (zoom, hovering)',
                                       indent=False, disabled=not live_ok, layout=widgets.Layout(width='190px'),
                                       tooltip='interactive figure (ipympl)' if live_ok else 'ipympl not installed')
        self.w_live.observe(self._redraw, names='value')

    def _redraw(self, *_):
        import io
        from IPython.display import Image, display
        with self.out:
            self.out.clear_output(wait=True)
            if self.fig is not None:
                plt.close(self.fig)
            self.fig = self._draw()
            if self.w_live.value:   # own ipympl canvas, whatever %matplotlib
                display(live_canvas(self.fig))
                self.fig.canvas.draw_idle()
            else:   # static image
                buffer = io.BytesIO()
                self.fig.savefig(buffer, format='png', dpi=100)
                display(Image(data=buffer.getvalue()))
                plt.close(self.fig)


class SpotSectionBrowser(_Browser):
    """sections of the spots of all the points placed in the pillar (table of daxm_workflow.points_spots(), columns
    x, y, z, xb, yb, zb), three panels:

    - left: section at a given xb (thickness: one column of points), plane (yb, zb): side view as the sketch of the
      set-up (beam from right to left, zb up, xps into the page)
    - middle: section at a given yb (± bin / 2), plane (xb, zb): view along the beam
    - right: section at a given z (± bin / 2), plane (x, y): parallel to the pillar axis (yps) and to xps, i.e.
      perpendicular to zps = xps ^ yps

    Quantity per bin (menu): 'nb of spots' (default), 'intensity (sum)', or the mean of a column of the table
    (intensity, ybeam, extent, nb_dips ...). Dashed lines: positions of the two other sections. figsize: (width,
    height) of the figure, inches.
    """

    def __init__(self, spots, tilt: float = 40., bin_size: float = 1., quantity: str = 'nb of spots',
                 sections: Optional[Dict[str, float]] = None, cmap: str = 'viridis',
                 figsize: Tuple[float, float] = (19, 5.5), live: bool = False):
        import ipywidgets as widgets
        from IPython.display import display
        s = spots[np.isfinite(spots['yb'])]
        for c in ('yb', 'y', 'z'):   # outliers (spots far from the pillar) out of the sections
            lo, hi = _robust_range(s[c])
            s = s[s[c].between(lo, hi)]
        self.spots = s.copy()
        self.tilt, self.bin, self.cmap, self.figsize = float(tilt), float(bin_size), cmap, tuple(figsize)
        self.edges = {c: _edges(s[c].values, self.bin) for c in ('xb', 'yb', 'zb', 'x', 'y')}
        options = ['nb of spots', 'intensity (sum)'] + [c for c in SPOT_QUANTITIES if c in s.columns]
        sections = dict(sections or {})
        xbs = np.unique(np.round(s['xb'], 2))
        step_xb = float(np.median(np.diff(xbs))) if len(xbs) > 1 else 0.5
        self.w_quantity = widgets.Dropdown(options=options, value=quantity if quantity in options else options[0],
                                           description='quantity')
        self.w_log = widgets.Checkbox(value=False, description='log10', indent=False)
        snap = lambda value, step: float(np.round(value / step) * step)
        self.w_xb = widgets.FloatSlider(value=sections.get('xb', float(xbs[len(xbs) // 2])), min=float(xbs.min()),
                                        max=float(xbs.max()), step=step_xb, description='xb (µm)',
                                        continuous_update=False, readout_format='.2f')
        self.w_yb = widgets.FloatSlider(value=sections.get('yb', snap(np.median(s['yb']), self.bin)),
                                        min=float(np.floor(s['yb'].min())), max=float(np.ceil(s['yb'].max())),
                                        step=self.bin, description='yb (µm)', continuous_update=False)
        self.w_z = widgets.FloatSlider(value=sections.get('z', snap(np.median(s['z']), self.bin)),
                                       min=float(np.floor(s['z'].min())), max=float(np.ceil(s['z'].max())),
                                       step=self.bin, description='z (µm)', continuous_update=False)
        self._setup_output(live)
        for w in (self.w_quantity, self.w_log, self.w_xb, self.w_yb, self.w_z):
            w.observe(self._redraw, names='value')
        display(widgets.VBox([widgets.HBox([self.w_quantity, self.w_log, self.w_live]),
                              widgets.HBox([self.w_xb, self.w_yb, self.w_z]), self.out]))
        self._redraw()

    def section(self, which: str):
        """spots of a section: 'xb', 'yb' or 'z' (current slider value)"""
        s = self.spots
        if which == 'xb':
            half = 0.5 * float(np.min(np.diff(self.edges['xb']))) if len(self.edges['xb']) > 1 else 0.25
            return s[np.abs(s['xb'] - self.w_xb.value) <= half]
        if which == 'yb':
            return s[np.abs(s['yb'] - self.w_yb.value) <= 0.5 * self.bin]
        return s[np.abs(s['z'] - self.w_z.value) <= 0.5 * self.bin]

    def _panel(self, ax, data, u, v, title):
        quantity = self.w_quantity.value
        grid = _binned(data, u, v, quantity, self.edges[u], self.edges[v]) if len(data) else \
            np.full((len(self.edges[v]) - 1, len(self.edges[u]) - 1), np.nan)
        if self.w_log.value:
            grid = np.log10(np.where(grid > 0, grid, np.nan))
        im = ax.pcolormesh(self.edges[u], self.edges[v], grid, cmap=self.cmap, shading='flat')
        cb = plt.colorbar(im, ax=ax, fraction=0.046)
        cb.set_label(('log10 ' if self.w_log.value else '') + quantity, fontsize=8)
        ax.set_aspect('equal')
        ax.set_title(f'{title}: {len(data)} spots', fontsize=9)

    def _draw(self):
        t = np.radians(self.tilt)
        xb, yb, z = self.w_xb.value, self.w_yb.value, self.w_z.value
        fig, axes = plt.subplots(1, 3, figsize=self.figsize, gridspec_kw={'width_ratios': [2.2, 1, 1]})
        # left: side view at xb
        ax = axes[0]
        self._panel(ax, self.section('xb'), 'yb', 'zb', f'section at xb = {xb:.2f} µm (side view as the sketch)')
        ax.invert_xaxis()
        ax.set_xlabel('yb (µm, along the beam)'); ax.set_ylabel('zb (µm, vertical)')
        ax.axvline(yb, color='w', ls='--', lw=1)
        ybs = np.array(sorted(ax.get_xlim()))   # plane z = const: zb = (z + yb sin t) / cos t (parallel to yps)
        ax.plot(ybs, (z + ybs * np.sin(t)) / np.cos(t), 'm--', lw=1)
        ax.set_ylim(self.edges['zb'][0], self.edges['zb'][-1])
        _arrows_side_view(ax, self.tilt)
        # middle: view along the beam at yb
        ax = axes[1]
        self._panel(ax, self.section('yb'), 'xb', 'zb', f'section at yb = {yb:.1f} µm (along the beam)')
        ax.set_xlabel('xb (µm, along the lines, xps)'); ax.set_ylabel('zb (µm, vertical)')
        ax.axvline(xb, color='w', ls='--', lw=1)
        ax.axhline((z + yb * np.sin(t)) / np.cos(t), color='m', ls='--', lw=1)   # plane z at this yb
        # right: plane parallel to the pillar axis at z
        ax = axes[2]
        self._panel(ax, self.section('z'), 'x', 'y', f'section at z = {z:.1f} µm (plane xps, yps)')
        ax.set_xlabel('x (µm, xps)'); ax.set_ylabel('y (µm, yps = pillar axis)')
        ax.axvline(xb, color='w', ls='--', lw=1)
        ax.axhline((yb + z * np.sin(t)) / np.cos(t), color='w', ls=':', lw=1)
        fig.suptitle('dashed: positions of the other sections (white: xb / yb, magenta: z)', fontsize=8)
        fig.tight_layout()
        return fig


class VoxelBrowser(_Browser):
    """voxel of the pillar chosen with sliders: line (yps), point of the line (xps) and position along the beam
    (ybeam, steps of size / sin(tilt)... shown in microns of ybeam): its spots are those of the point with a source
    within size / sin(tilt) / 2 of ybeam (mode 'center' or 'range', as daxm_workflow.voxel_pattern()).

    Panels: 3D position of the voxel (red) among the spots of all the points (grey, beam frame as the sketch: yb along
    the beam from right to left, xb along the lines, zb up; red line: beam of the point), Laue pattern of the point
    (max of its images, checkbox 'image') with the spots of the voxel (red circles), spots of the point vs ybeam
    (band: the voxel). Button 'write .cor': .cor file of the voxel in folder (2theta, chi for a source at the voxel).
    self.voxel: dict of daxm_workflow.voxel_pattern() of the current voxel ('index', 'dataset', 'ybeam', 'x', 'y',
    'z', 'results', 'indices', 'cor')
    """

    def __init__(self, summary, spots, reference: Tuple[float, float], tilt: float = 40.,
                 signs: Tuple[float, float] = (-1., -1.), size: float = 1., mode: str = 'center',
                 folder: Optional[Path] = None, start: Optional[Dict[str, Any]] = None, show_image: bool = True,
                 nb_cpus: Optional[int] = None, view: Tuple[float, float] = (15, -70), max_cloud: int = 6000,
                 figsize: Tuple[float, float] = (20, 6), clusters: Optional[Dict[str, Any]] = None,
                 cluster_bin: float = 2., live: bool = False):
        import ipywidgets as widgets
        from IPython.display import display
        ok = summary['error'].isna() if 'error' in summary else np.ones(len(summary), bool)
        self.summary = summary[ok & summary['xps'].notna()].copy()
        self.spots, self.ref, self.tilt, self.signs = spots, reference, float(tilt), signs
        self.size, self.mode, self.folder, self.nb_cpus, self.view = float(size), mode, folder, nb_cpus, view
        self.figsize = tuple(figsize)
        # grain-clusters of the Laue spots (spotclusters.points_microstructure()): 3D view of the left panel
        self.clusters, self.cluster_bin = clusters, float(cluster_bin)
        self._cluster_of_voxel = {}
        if clusters is not None and len(clusters.get('voxels', [])):
            seg = clusters['segments'].drop_duplicates('dataset').set_index('dataset')['position']
            self._position_of = seg.to_dict()
            vox = clusters['voxels']
            self._cluster_of_voxel = {(int(p), int(b)): (int(c), float(f)) for p, b, c, f in
                                      zip(vox['position'], vox['bin'], vox['cluster'], vox['completeness'])}
        self._results, self._projections = {}, {}
        rng = np.random.default_rng(0)
        for c in ('yb', 'xb', 'zb'):
            lo_, hi_ = _robust_range(spots[c])
            spots = spots[spots[c].between(lo_, hi_)]
        self.cloud = spots if len(spots) <= max_cloud else spots.iloc[rng.choice(len(spots), max_cloud, replace=False)]
        self.lines = (self.summary.groupby('line')['yps'].mean().sort_values().index.tolist())
        line_opts = [(f"{k}: {line.split('_')[-2]}  (yps {self.summary.loc[self.summary['line'] == line, 'yps'].mean():.5f})",
                      line) for k, line in enumerate(self.lines)]
        start = dict(start or {})
        first = self.summary.loc[start['index']] if 'index' in start and start['index'] in self.summary.index \
            else self.summary.iloc[len(self.summary) // 2]
        self.w_line = widgets.Dropdown(options=line_opts, value=first['line'], description='line (yps)',
                                       layout=widgets.Layout(width='420px'))
        self.w_point = widgets.IntSlider(value=int(first['point']), min=int(self.summary['point'].min()),
                                         max=int(self.summary['point'].max()), description='point (xps)',
                                         continuous_update=False)
        ybeam0 = float(start.get('ybeam', first.get('ybeam_median', 0.) if np.isfinite(first.get('ybeam_median', np.nan)) else 0.))
        lo, hi = _robust_range(spots['ybeam'], margin=2.)
        lo, hi = float(np.floor(lo)), float(np.ceil(hi))
        ybeam0 = float(np.round(ybeam0 / self.size) * self.size)
        self.w_ybeam = widgets.FloatSlider(value=min(max(ybeam0, lo), hi), min=lo, max=hi, step=self.size,
                                           description='ybeam (µm)', continuous_update=False)
        self.w_image = widgets.Checkbox(value=show_image, description='image (max of the images of the point)',
                                        indent=False)
        self.w_contrast = widgets.FloatRangeSlider(value=(2.5, 4.5), min=0., max=7., step=0.05,
                                                   description='log10 I', readout_format='.2f',
                                                   continuous_update=False, layout=widgets.Layout(width='420px'),
                                                   tooltip='vmin, vmax of the image (log10 of the counts)')
        self.w_full = widgets.Button(description='full detector', tooltip='zoom out on the whole detector')
        self.w_write = widgets.Button(description='write .cor', tooltip='.cor file of the voxel (in folder)')
        self.w_info = widgets.HTML()
        self._setup_output(live)
        self._auto_contrast = True    # vmin, vmax from the first image (percentiles), then the slider
        self._quiet = False           # slider set by the program: no redraw
        self._laue_limits = None      # zoom on the Laue pattern, kept whatever the sliders
        self._view = tuple(view)      # 3D view angles, kept (rotation with the mouse)
        self.ax_laue = self.ax_3d = None
        self.w_contrast.observe(self._contrast_moved, names='value')   # before the redraw (user's choice kept)
        for w in (self.w_line, self.w_point, self.w_ybeam, self.w_image, self.w_contrast):
            w.observe(self._redraw, names='value')
        self.w_write.on_click(self._write)
        self.w_full.on_click(self._full_detector)
        display(widgets.VBox([widgets.HBox([self.w_line, self.w_point, self.w_ybeam, self.w_live]),
                              widgets.HBox([self.w_image, self.w_contrast, self.w_full, self.w_write]),
                              self.w_info, self.out]))
        self.voxel = None
        self._redraw()

    # ---- zoom and contrast kept between the redraws
    def _contrast_moved(self, *_):
        if not self._quiet:
            self._auto_contrast = False

    def _full_detector(self, *_):
        self._laue_limits = None
        self._redraw(keep=False)

    def _redraw(self, *args, keep: bool = True):
        if self._quiet:
            return
        if keep and self.ax_laue is not None:   # zoom of the user (toolbar) on the Laue pattern, 3D view angles
            self._laue_limits = (self.ax_laue.get_xlim(), self.ax_laue.get_ylim())
        if self.ax_3d is not None:
            self._view = (self.ax_3d.elev, self.ax_3d.azim)
        super()._redraw(*args)

    # ---- data of the current voxel
    def _row(self):
        rows = self.summary[(self.summary['line'] == self.w_line.value) & (self.summary['point'] == self.w_point.value)]
        return None if not len(rows) else rows.iloc[0], (rows.index[0] if len(rows) else None)

    def _results_of(self, index):
        if index not in self._results:
            self._results[index] = QD.load_results(str(Path(self.summary.loc[index, 'workdir']) / 'quickdaxm.h5'))
        return self._results[index]

    def _projection_of(self, index, results):
        if index not in self._projections:
            projection = results.get('max_projection')
            self._projections[index] = projection if projection is not None else \
                QD.max_projection(results['scan'], nb_cpus=self.nb_cpus)
        return self._projections[index]

    def current(self) -> Optional[Dict[str, Any]]:
        """Voxel selected by the sliders: dict with index, dataset, ybeam (mm), sample coordinates x, y, z and beam
        coordinates xb, yb, zb (floats), results of the point, indices of its spots within half the voxel size of
        ybeam, mode, half; None when no point is selected."""
        row, index = self._row()
        if row is None:
            return None
        ybeam = float(self.w_ybeam.value)
        x, y, z = DW.sample_coordinates(row['xps'], row['yps'], ybeam, self.ref, self.tilt, self.signs)
        xb, yb, zb = DW.beam_coordinates(x, y, z, self.tilt)
        results = self._results_of(index)
        half = 0.5 * self.size / np.sin(np.radians(self.tilt))
        indices = QD.spots_in_range(results, (ybeam - half, ybeam + half), self.mode)
        return {'index': index, 'dataset': row['dataset'], 'ybeam': ybeam, 'distance': 0.,
                'x': float(x), 'y': float(y), 'z': float(z), 'xb': float(xb), 'yb': float(yb), 'zb': float(zb),
                'results': results, 'indices': indices, 'cor': None, 'mode': self.mode, 'half': half}

    def _write(self, *_):
        if self.voxel is None or not len(self.voxel['indices']) or self.folder is None:
            self.w_info.value = '<span style="color:red">no spot in the voxel (or no folder): nothing written</span>'
            return
        v = DW.voxel_pattern(self.summary, self.voxel['x'], self.voxel['y'], self.voxel['z'], self.ref, self.size,
                             self.tilt, self.signs, folder=self.folder, mode=self.mode)
        self.voxel['cor'] = v['cor']
        self.w_info.value = f'written: {v["cor"]}'

    # ---- figure
    def _draw(self):
        self.voxel = v = self.current()
        fig = plt.figure(figsize=self.figsize)
        if v is None:
            self.w_info.value = '<span style="color:red">no result for this point (line, point)</span>'
            return fig
        cluster_text = ''
        if self.clusters is not None:
            position = self._position_of.get(v['dataset']) if self._cluster_of_voxel else None
            found = self._cluster_of_voxel.get((int(position), int(np.floor(v['ybeam'] / self.cluster_bin)))) \
                if position is not None else None
            cluster_text = (f" | <b>grain-cluster {found[0]}</b> (completeness {found[1]:.2f})" if found
                            else ' | no grain-cluster')
        self.w_info.value = (f"{v['dataset']}: voxel ybeam {v['ybeam']:.1f} µm, {len(v['indices'])} spots | sample "
                             f"x {v['x']:.1f} y {v['y']:.1f} z {v['z']:.1f} µm | beam xb {v['xb']:.1f} "
                             f"yb {v['yb']:.1f} zb {v['zb']:.1f} µm" + cluster_text)
        res, idx = v['results'], v['indices']
        spots = res['spots']
        gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1])
        row = self.summary.loc[v['index']]
        if self.clusters is not None and self.clusters.get('obs') is not None and len(self.clusters['obs']):
            self._draw_clusters(fig.add_subplot(gs[0], projection='3d'), v, row)
        else:
            self._draw_cloud(fig.add_subplot(gs[0], projection='3d'), v, row)
        self._draw_pattern(fig.add_subplot(gs[1]), v)
        self._draw_profile(fig.add_subplot(gs[2]), v)
        fig.tight_layout()
        return fig

    def _beam_ends(self, row):
        ybs = np.array([np.nanmin(self.spots['ybeam']), np.nanmax(self.spots['ybeam'])])
        return DW.sample_coordinates(np.full(2, row['xps']), np.full(2, row['yps']), ybs, self.ref, self.tilt,
                                     self.signs)

    def _draw_clusters(self, ax, v, row):
        # grain-clusters of the Laue spots in 3D (as STEP 8 of 3_quick_daxm_grid: grains3d frame X, Y, depth down)
        from LaueTools.Daxm import grains3d as G3
        ax.computed_zorder = False   # the voxel drawn on top of the clusters
        G3.plot_cores_3d(self.clusters['obs'], 'grain3d', ax=ax, tilt=self.tilt, beam_sign=1, linewidth=2.)
        for c in ax.collections:
            c.set_alpha(0.5)
        x, y, z = self._beam_ends(row)
        ax.plot(x, y, -z, 'k-', lw=1.2, label='beam of the point', zorder=5)
        ax.scatter([v['x']], [v['y']], [-v['z']], s=260, c='r', edgecolors='k', linewidths=1.5, depthshade=False,
                   label='voxel', zorder=10)
        ax.set_xlabel('x (µm, xps)'); ax.set_ylabel('y (µm, yps = pillar axis)'); ax.set_zlabel('depth (µm)')
        ax.view_init(*self._view)
        self.ax_3d = ax
        ax.legend(fontsize=7, loc='upper left')
        ax.set_title('voxel among the grain-clusters of the Laue spots (colour: cluster)', fontsize=9)

    def _draw_cloud(self, ax, v, row):
        # 3D position (beam frame as the sketch) among the mean positions of the spots (no grain-clusters given)
        c = self.cloud
        ax.scatter(c['yb'], c['xb'], c['zb'], s=2, c='0.6', alpha=0.25, depthshade=False)
        x, y, z = self._beam_ends(row)
        bx, by, bz = DW.beam_coordinates(x, y, z, self.tilt)
        ax.plot(by, bx, bz, 'r-', lw=1, label='beam of the point')
        ax.scatter([v['yb']], [v['xb']], [v['zb']], s=120, c='r', depthshade=False, label='voxel')
        ax.set_xlabel('yb (µm, beam)'); ax.set_ylabel('xb (µm, xps)'); ax.set_zlabel('zb (µm, vertical)')
        try:   # zb stretched (the lines cover a few microns of height only): position, not to scale
            ax.set_box_aspect((2.2, 1., 0.7))
        except Exception:
            pass
        ax.view_init(*self._view)
        ax.invert_xaxis()   # as the sketch: beam from right to left
        self.ax_3d = ax
        ax.legend(fontsize=7, loc='upper left')
        ax.set_title('position of the voxel (grey: spots of all the points; zb stretched)', fontsize=9)

    def _draw_pattern(self, ax, v):
        res, idx = v['results'], v['indices']
        spots = res['spots']
        if self.w_image.value:
            projection = self._projection_of(v['index'], res)
            image = np.log10(np.clip(projection, 1, None))
            if self._auto_contrast and np.any(image > 0):   # first image: percentiles, then the slider
                vmin, vmax = np.percentile(image[image > 0], (90, 99.95))
                vmax = max(vmax, vmin + 1.)   # at least a decade (the diffuse background fills most pixels)
                self._quiet = True
                self.w_contrast.max = max(self.w_contrast.max, float(np.ceil(image.max())))
                self.w_contrast.value = (round(float(vmin), 2), round(float(vmax), 2))
                self._quiet = False
            vmin, vmax = self.w_contrast.value
            ax.imshow(image, cmap='gray_r', vmin=vmin, vmax=vmax)
        ax.scatter(spots['X'], spots['Y'], s=6, c='0.5')
        ax.scatter(spots['X'][idx], spots['Y'][idx], s=90, facecolors='none', edgecolors='r', lw=1.3)
        ax.set_aspect('equal')
        if self._laue_limits is not None:   # zoom kept whatever the sliders ('full detector': zoom out)
            ax.set_xlim(*self._laue_limits[0]); ax.set_ylim(*self._laue_limits[1])
        else:
            ax.set_xlim(0, 2068); ax.set_ylim(2162, 0)
        self.ax_laue = ax
        ax.set_xlabel('X (pixel)'); ax.set_ylabel('Y (pixel)')
        ax.set_title(f"Laue pattern of the voxel: {len(idx)} spots (red)", fontsize=9)

    def _draw_profile(self, ax, v):
        # spots of the point along the beam
        res, idx = v['results'], v['indices']
        spots = res['spots']
        ok = np.isfinite(spots['ybeam'])
        ax.scatter(spots['ybeam'][ok], spots['intensity'][ok], s=12, c='0.4')
        ax.scatter(spots['ybeam'][idx], spots['intensity'][idx], s=25, c='r')
        ax.axvspan(v['ybeam'] - v['half'], v['ybeam'] + v['half'], color='r', alpha=0.15)
        ax.set_yscale('log'); ax.set_xlabel('ybeam (µm, beam from right to left)'); ax.set_ylabel('intensity')
        ax.invert_xaxis()   # as the sketch: beam from right to left
        ax.set_title(f"spots of the point {v['dataset']} along the beam", fontsize=9)


class RoiPresenceBrowser(_Browser):
    """existence of each spot (ROI of the map) over the 2D set of points (table of
    daxm_workflow.points_roi_presence()), ROI chosen with the slider (or typed number), three panels:

    - left: the ROI (red) on the superimposed Laue pattern of the map (log10), the other ROIs around it (grey)
    - middle: map over the points of the quantity (menu: 'level' plateau of the ROI above its background, 'snr' level /
      noise of the profile, 'fraction' of the largest level of the ROI, 'ybeam', 'nb_dips'); points where the spot is
      not present (snr < min_snr or fraction < min_fraction of points_roi_presence()): grey crosses
    - right: all the ROIs, nb of points where each is present (current ROI in red)

    x, y: sample frame (x along xps, y along yps = pillar axis) at the depth zero, microns.
    """

    QUANTITIES = ('level', 'snr', 'fraction', 'ybeam', 'nb_dips', 'background')

    def __init__(self, presence, pattern: Optional[np.ndarray] = None, rois: Optional[np.ndarray] = None,
                 roi: int = 0, quantity: str = 'level', margin: int = 40, cmap: str = 'viridis',
                 figsize: Tuple[float, float] = (17, 5.5), live: bool = False):
        import ipywidgets as widgets
        from IPython.display import display
        self.table, self.pattern, self.margin, self.cmap = presence, pattern, int(margin), cmap
        self.rois = None if rois is None else np.asarray(rois, dtype=float).reshape(-1, 7)
        self.figsize = tuple(figsize)
        self.nb_rois = int(presence['roi'].max()) + 1
        self.counts = presence.groupby('roi')['present'].sum().reindex(range(self.nb_rois), fill_value=0).values
        options = [q for q in self.QUANTITIES if q in presence.columns]
        self.w_roi = widgets.IntSlider(value=int(roi), min=0, max=self.nb_rois - 1, description='ROI',
                                       continuous_update=False)
        self.w_text = widgets.BoundedIntText(value=int(roi), min=0, max=self.nb_rois - 1, layout=widgets.Layout(
            width='80px'))
        widgets.jslink((self.w_roi, 'value'), (self.w_text, 'value'))
        self.w_quantity = widgets.Dropdown(options=options, value=quantity if quantity in options else options[0],
                                           description='quantity')
        self.w_log = widgets.Checkbox(value=quantity == 'level', description='log10', indent=False)
        self._setup_output(live)
        for w in (self.w_roi, self.w_quantity, self.w_log):
            w.observe(self._redraw, names='value')
        display(widgets.VBox([widgets.HBox([self.w_roi, self.w_text, self.w_quantity, self.w_log, self.w_live]),
                              self.out]))
        self._redraw()

    def of_roi(self, roi: Optional[int] = None):
        """rows of the table for one ROI (current one by default)"""
        return self.table[self.table['roi'] == (self.w_roi.value if roi is None else int(roi))]

    def _draw(self):
        k, quantity = self.w_roi.value, self.w_quantity.value
        t = self.of_roi(k)
        fig, axes = plt.subplots(1, 3, figsize=self.figsize, gridspec_kw={'width_ratios': [1, 1.3, 1.3]})
        # left: the ROI on the superimposed pattern
        ax = axes[0]
        if self.pattern is not None and self.rois is not None:
            x0, x1, y0, y1 = self.rois[k, 3:7]
            m = self.margin
            ya, yb_ = int(max(0, y0 - m)), int(min(self.pattern.shape[0], y1 + m + 1))
            xa, xb_ = int(max(0, x0 - m)), int(min(self.pattern.shape[1], x1 + m + 1))
            crop = np.asarray(self.pattern[ya:yb_, xa:xb_], dtype=float)
            crop = np.log10(np.clip(crop, 1, None))
            ax.imshow(crop, origin='upper', cmap='gray_r', extent=[xa - 0.5, xb_ - 0.5, yb_ - 0.5, ya - 0.5],
                      vmin=np.percentile(crop, 5), vmax=np.percentile(crop, 99.9))
            for j, (_, _, _, a0, a1, b0, b1) in enumerate(self.rois):
                if a1 < xa or a0 > xb_ or b1 < ya or b0 > yb_:
                    continue
                ax.add_patch(plt.Rectangle((a0 - 0.5, b0 - 0.5), a1 - a0 + 1, b1 - b0 + 1, fill=False,
                                           ec='r' if j == k else '0.5', lw=1.5 if j == k else 0.8))
                if j != k:
                    ax.text(a0, b0, str(j), color='b', fontsize=7, va='bottom')
            ax.set_xlim(xa - 0.5, xb_ - 0.5); ax.set_ylim(yb_ - 0.5, ya - 0.5)
            ax.set_title(f'ROI {k}: X {x0:.0f}-{x1:.0f}, Y {y0:.0f}-{y1:.0f} '
                         f'({int(x1 - x0 + 1)} x {int(y1 - y0 + 1)} px)', fontsize=9)
        else:
            ax.set_title(f'ROI {k}', fontsize=9)
        ax.set_xlabel('X (pixel)'); ax.set_ylabel('Y (pixel)')
        # middle: map over the points
        ax = axes[1]
        values = t[quantity].astype(float)
        if self.w_log.value:
            values = np.log10(values.where(values > 0))
        grid, xs, ys = DW.points_grid(t.assign(_q=values), '_q', x='x', y='y')
        dx = 0.5 * (xs[1] - xs[0]) if len(xs) > 1 else 0.25
        dy = 0.5 * (ys[1] - ys[0]) if len(ys) > 1 else 0.5
        im = ax.imshow(grid, origin='lower', cmap=self.cmap, interpolation='nearest', aspect='equal',
                       extent=[xs[0] - dx, xs[-1] + dx, ys[0] - dy, ys[-1] + dy])
        cb = plt.colorbar(im, ax=ax, fraction=0.046)
        cb.set_label(('log10 ' if self.w_log.value else '') + quantity, fontsize=8)
        absent = t[~t['present'].astype(bool)]
        ax.plot(absent['x'], absent['y'], 'x', color='0.6', ms=4, mew=0.8)
        ax.set_xlabel('x (µm, xps)'); ax.set_ylabel('y (µm, yps = pillar axis)')
        ax.set_title(f'{quantity} of ROI {k} at the points: present at {int(t["present"].sum())} / {len(t)} points '
                     '(grey x: absent)', fontsize=9)
        # right: all the ROIs
        ax = axes[2]
        colors = np.where(np.arange(self.nb_rois) == k, 'r', 'C0')
        ax.bar(np.arange(self.nb_rois), self.counts, color=colors, width=0.9)
        ax.set_xlabel('ROI'); ax.set_ylabel('nb of points where present')
        ax.set_title(f'{self.nb_rois} ROIs; {int((self.counts == 0).sum())} present at no point', fontsize=9)
        fig.tight_layout()
        return fig


# quantities of the .fit files (points_voxels(), assign_grains(), parent_rotations()) shown by VoxelBrowser3D, in this
# order (the other numeric columns of the table after them)
FIT_QUANTITIES = ('grain_id', 'misorientation', 'eps_vm',
                  'eps_sample_xx', 'eps_sample_yy', 'eps_sample_zz', 'eps_sample_yz', 'eps_sample_xz', 'eps_sample_xy',
                  'eps_xx', 'eps_yy', 'eps_zz', 'eps_yz', 'eps_xz', 'eps_xy',
                  'a', 'b', 'c', 'alpha', 'beta', 'gamma', 'euler1', 'euler2', 'euler3',
                  'rot_angle', 'rot_yps', 'rot_normal', 'rot_xps', 'bend', 'parent',
                  'indexed', 'pixdev', 'slice_intensity', 'rel_intensity')
_NOT_QUANTITIES = {'line', 'point', 'xps', 'yps', 'slice', 'grain', 'x', 'y', 'z', 'xb', 'yb', 'zb', 'ybeam'}


def _quantity_label(q: str) -> str:
    if q.startswith('eps_'):
        return f'{q} (1e-3)'
    if q in ('a', 'b', 'c'):
        return f'{q} (Å)'
    if q in ('alpha', 'beta', 'gamma', 'euler1', 'euler2', 'euler3', 'misorientation', 'bend') or q.startswith('rot_'):
        return f'{q} (deg)'
    if q == 'pixdev':
        return 'pixdev (pixels)'
    return q


def _diverging(q: str) -> bool:
    return q.startswith(('eps_', 'rot_')) and q not in ('rot_angle', 'eps_vm')


def voxel_quantities(voxels) -> list:
    """structural quantities of a voxel table (columns of the .fit files and derived), in the order of FIT_QUANTITIES"""
    numeric = [c for c in voxels.columns if c not in _NOT_QUANTITIES and c != '_main'
               and voxels[c].dtype.kind in 'fiub' and voxels[c].notna().any()]
    return [q for q in FIT_QUANTITIES if q in numeric] + [q for q in numeric if q not in FIT_QUANTITIES]


def main_grain_mask(voxels) -> np.ndarray:
    """True for the main grain of each voxel (point x slice): where 2 grains are indexed in the same voxel, their 2
    markers are at the same place (the last drawn hides the other): keep the one with the most indexed spots"""
    if 'indexed' not in voxels or not {'dataset', 'slice'} <= set(voxels.columns):
        return np.ones(len(voxels), bool)
    order = np.lexsort((-voxels['pixdev'].to_numpy(float) if 'pixdev' in voxels else np.zeros(len(voxels)),
                        voxels['indexed'].to_numpy(float)))
    ranked = voxels.iloc[order]
    main = ~ranked.duplicated(['dataset', 'slice'], keep='last').to_numpy()
    mask = np.zeros(len(voxels), bool)
    mask[order[main]] = True
    return mask


def pixdev_slider(voxels, value: Optional[float] = None):
    """slider of the maximum pixel deviation of the voxels drawn (large: all the voxels; small: the reliable fits,
    for the strains), from the smallest to the largest pixel deviation of the table"""
    import ipywidgets as widgets
    pix = voxels['pixdev'].to_numpy(float) if 'pixdev' in voxels else np.array([1.])
    lo, hi = float(np.floor(np.nanmin(pix) * 20) / 20), float(np.ceil(np.nanmax(pix) * 20) / 20)
    return widgets.FloatSlider(value=hi if value is None else min(max(value, lo), hi), min=lo, max=max(hi, lo + 0.05),
                               step=0.05, description='max pixdev', continuous_update=False, readout_format='.2f',
                               layout=widgets.Layout(width='300px'),
                               tooltip='voxels with a larger pixel deviation of the fit hidden')


def select_voxels(voxels, max_pixdev: Optional[float] = None, main_only: bool = False):
    """voxels with a pixel deviation <= max_pixdev, then (main_only) one grain per voxel among them: the one with the
    most indexed spots (a voxel whose main grain is cut keeps its other grain)"""
    d = voxels
    if max_pixdev is not None and 'pixdev' in d:
        d = d[d['pixdev'].to_numpy(float) <= max_pixdev + 1e-9]
    if main_only:
        d = d[main_grain_mask(d)]
    return d


def quantity_range(values, q: str) -> Tuple[float, float]:
    """default colour range of a quantity: percentiles 2-98 (symmetric for strains and rotation components), whole
    range +- 0.5 for the grain numbers"""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return 0., 1.
    if q in ('grain_id', 'parent'):
        return float(v.min()) - 0.5, float(v.max()) + 0.5
    lo, hi = np.percentile(v, [2, 98])
    if _diverging(q):
        m = max(abs(lo), abs(hi), 1e-9)
        lo, hi = -m, m
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5
    return float(lo), float(hi)


def grain_colors(values) -> list:
    """colours of grain numbers: C0, C1 ... for grains 1, 2 ...; grey for 0 / not indexed"""
    from matplotlib.colors import to_hex
    return [to_hex(f'C{(int(v) - 1) % 10}') if v > 0 else to_hex('0.7') for v in np.asarray(values, float)]


def _spot_rows(path) -> np.ndarray:
    """numeric rows of the first block of spots of a .cor or .fit file (comment and header lines skipped)"""
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                if rows and line.startswith('#'):
                    break
                continue
            try:
                rows.append([float(x) for x in line.split()])
            except ValueError:   # header line of the columns
                continue
    return np.array(rows, dtype=float).reshape(-1, len(rows[0]) if rows else 0)


def _gnomonic(twicetheta, chi) -> np.ndarray:
    """gnomonic coordinates (n, 2) of spots of given 2theta, chi (deg): LaueTools ComputeGnomon_2"""
    from LaueTools.indexingImageMatching import ComputeGnomon_2
    if not len(twicetheta):
        return np.zeros((0, 2))
    return np.array(ComputeGnomon_2([np.asarray(twicetheta, float), np.asarray(chi, float)])).T


class LaueVoxelPanel:
    """Laue pattern of one voxel (point x slice along the beam) of points_voxels(): reconstructed detector image of
    the slice (rec.h5 of the point, depth bins of the slice summed: the pattern of the voxel alone) with its spots
    (.cor file of the slice: grey circles) and the spots indexed in each .fit file of the slice (grain colours as the
    3D views, transparent, size scaled by the spot intensity); right: the same spots in gnomonic coordinates (from
    their 2theta, chi in the .cor / .fit files: a few tens of spots, not the pixels), the spots of a grain on lines
    (zone axes).

    Interactive ipympl canvas (zoom, pan) drawn once: show() only replaces the image data and the markers, the zoom
    of both plots is kept whatever the voxel shown or the changes elsewhere (toolbar 'home': whole detector)."""

    def __init__(self, voxels, figsize=(13., 5.6), max_marker: float = 500., key: Optional[str] = None):
        import ipywidgets as widgets
        from matplotlib.figure import Figure
        self.voxels, self.max_marker, self._recs = voxels, max_marker, {}
        self.fig = Figure(figsize=figsize)
        self.ax_img, self.ax_gno = self.fig.subplots(1, 2, gridspec_kw={'width_ratios': [1.15, 1]})
        self.im = None
        self.markers = {'img': [], 'gno': []}
        self.title = widgets.HTML('click a voxel in the 3D view: its Laue pattern here')
        self.live = can_be_live()
        if self.live:
            self.canvas = keep(live_canvas(self.fig), key=key)
            self.view = None
            body = self.canvas
        else:   # no ipympl: static image (no zoom)
            self.canvas, self.view = None, FigureView(dpi=80, key=key)
            body = self.view.box
        self.widget = keep(widgets.VBox([self.title, body]), key=key)

    # ------------------------------------------------------------------ data of a voxel
    def _rec(self, folder: Path):
        from LaueTools.Daxm import daxmrec as DR
        if folder not in self._recs:
            if len(self._recs) > 6:
                self._recs.pop(next(iter(self._recs)))
            self._recs[folder] = DR.load_rec(str(folder / 'rec.h5'))
        return self._recs[folder]

    def voxel_data(self, row) -> Dict[str, Any]:
        """image, spots of the .cor and of each .fit file of the voxel (dataset, slice) of a row of the voxel table"""
        import yaml
        from LaueTools.Daxm import daxmrec as DR
        fitfile = Path(row['fitfile'])
        recfolder = fitfile.parents[2]                         # <point>/reconstruction
        sl = int(row['slice'])
        rec = self._rec(recfolder)
        info = yaml.safe_load(open(recfolder / 'slices' / 'slices.yaml'))
        half = 0.5 * float(info.get('thickness') or info.get('step') or 1.)
        ybeam = float(row['ybeam']) if 'ybeam' in row and np.isfinite(row['ybeam']) else \
            float(next(x['ybeam'] for x in info['slices'] if int(x['index']) == sl))
        image = DR.depth_image(rec, (ybeam - half, ybeam + half))
        cor = recfolder / 'slices' / f'rec_{sl:04d}.cor'
        c = _spot_rows(cor) if cor.exists() else np.zeros((0, 5))
        same = self.voxels[(self.voxels['dataset'] == row['dataset']) & (self.voxels['slice'] == sl)]
        grain_of = {str(Path(f)): g for f, g in zip(same['fitfile'], same['grain_id'])} if 'grain_id' in same else {}
        fits = []
        for f in sorted(fitfile.parent.parent.rglob(f'rec_{sl:04d}_g*.fit')):
            a = _spot_rows(f)
            if not len(a):
                continue
            # columns: spot_index Intensity h k l pixDev energy Xexp Yexp 2theta_exp chi_exp ...
            fits.append({'file': f, 'grain_id': grain_of.get(str(f)), 'X': a[:, 7], 'Y': a[:, 8], 'I': a[:, 1],
                         'tth': a[:, 9], 'chi': a[:, 10], 'pixdev': float(np.mean(a[:, 5]))})
        return {'image': image, 'cor': cor, 'X': c[:, 2] if len(c) else c, 'Y': c[:, 3] if len(c) else c,
                'I': c[:, 4] if len(c) else c, 'tth': c[:, 0] if len(c) else c, 'chi': c[:, 1] if len(c) else c,
                'fits': fits, 'ybeam': ybeam, 'half': half}

    # ------------------------------------------------------------------ drawing
    def _first_draw(self, d):
        """image and axes limits set once (detector frame; gnomonic range of the detector border): kept afterwards"""
        from LaueTools import grainimaging as GI
        ny, nx = d['image'].shape
        self.im = self.ax_img.imshow(np.zeros((ny, nx), np.float32), cmap='gray_r', interpolation='nearest',
                                     origin='upper')
        self.ax_img.set_xlim(-0.5, nx - 0.5); self.ax_img.set_ylim(ny - 0.5, -0.5)
        self.ax_img.set_xlabel('X (pixels)'); self.ax_img.set_ylabel('Y (pixels)')
        border = np.concatenate([np.column_stack([np.linspace(0, nx - 1, 60), np.full(60, y)]) for y in (0, ny - 1)] +
                                [np.column_stack([np.full(60, x), np.linspace(0, ny - 1, 60)]) for x in (0, nx - 1)])
        try:
            g = GI.gnomonic_coordinates(border, d['cor'])
            lo, hi = np.nanmin(g, axis=0), np.nanmax(g, axis=0)
            pad = 0.03 * (hi - lo)
            self.ax_gno.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); self.ax_gno.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
            self.ax_gno.plot(*np.vstack([g[:60], g[180:240], g[60:120][::-1], g[120:180][::-1], g[:1]]).T, color='0.8',
                             lw=0.8)   # detector border (approximately: source at the calibration depth)
        except Exception:
            pass
        self.ax_gno.set_aspect('equal', adjustable='box')
        self.ax_gno.set_xlabel('gnomonic X'); self.ax_gno.set_ylabel('gnomonic Y')
        self.fig.tight_layout()

    def _size(self, intensity, imax):
        return 15. + self.max_marker * np.sqrt(np.clip(np.asarray(intensity, float) / max(imax, 1e-12), 0, 1))

    def show(self, row):
        """draw the voxel of a row of the voxel table (zoom kept)"""
        try:
            d = self.voxel_data(row)
        except Exception as error:
            self.title.value = f'<b>{row.get("dataset")} slice {row.get("slice")}</b>: no Laue pattern ({error})'
            return
        if self.im is None:
            self._first_draw(d)
        img = np.log10(1. + np.clip(d['image'], 0, None))
        nz = img[img > 0]
        self.im.set_data(img)
        self.im.set_clim(0, float(np.percentile(nz, 99.9)) if len(nz) else 1.)
        for m in self.markers['img'] + self.markers['gno']:
            m.remove()
        self.markers = {'img': [], 'gno': []}
        imax = float(np.max(d['I'])) if len(d['I']) else 1.
        if len(d['X']):   # all the spots of the slice (.cor): grey circles
            g = _gnomonic(d['tth'], d['chi'])
            self.markers['img'].append(self.ax_img.scatter(d['X'], d['Y'], s=self._size(d['I'], imax), facecolors='none',
                                                           edgecolors='0.45', linewidths=0.8, label='spots (.cor)'))
            self.markers['gno'].append(self.ax_gno.scatter(g[:, 0], g[:, 1], s=self._size(d['I'], imax),
                                                           facecolors='none', edgecolors='0.45', linewidths=0.8))
        lines = []
        for fit in d['fits']:
            gid = fit['grain_id']
            color = grain_colors([gid])[0] if gid is not None and np.isfinite(gid) else 'k'
            name = f'grain {int(gid)}' if gid is not None and np.isfinite(gid) else f'{fit["file"].name} (not kept)'
            g = _gnomonic(fit['tth'], fit['chi'])
            kw = dict(s=self._size(fit['I'], imax), c=color, alpha=0.45, edgecolors=color, linewidths=1.2)
            self.markers['img'].append(self.ax_img.scatter(fit['X'], fit['Y'], label=name, **kw))
            self.markers['gno'].append(self.ax_gno.scatter(g[:, 0], g[:, 1], **kw))
            lines.append(f'<span style="color:{color}">&#9632;</span> {name}: {len(fit["X"])} spots, '
                         f'pixdev {fit["pixdev"]:.2f}')
        legend = self.ax_img.get_legend()
        if legend is not None:
            legend.remove()
        if self.markers['img']:
            self.ax_img.legend(loc='upper right', fontsize=7, markerscale=0.4)
        self.title.value = (f"<b>{row['dataset']}, slice {int(row['slice'])}</b> (ybeam {d['ybeam']:.1f} ± "
                            f"{d['half']:.1f} µm), {len(d['X'])} spots in the slice; "
                            + ('; '.join(lines) if lines else 'no .fit file'))
        self.ax_img.set_title(f"{row['dataset']} slice {int(row['slice'])}", fontsize=9)
        if self.live:
            self.canvas.draw_idle()
        else:
            self.view.show(self.fig, live=False)


class VoxelBrowser3D:
    """3D view of the voxels of points_voxels() (one marker per .fit file: voxel = point x slice along the beam, and
    grain indexed in it) with plotly (WebGL, live in the page whatever %matplotlib: turn with the mouse, zoom with the
    wheel, hover: point, slice, grain, nb of indexed spots, pixel deviation, value), coloured with any structural
    quantity of the .fit files (menu: strains crystal / sample frames, von Mises, lattice parameters, Euler angles,
    misorientation, lattice rotations if computed, nb of indexed spots, pixel deviation ...).

    - max pixdev: slider (initial max_pixdev, None: all): large, all the voxels; small, the reliable fits (strains)
    - grain: all, or one grain_id; 'main grain only': where 2 grains are indexed in a voxel (same place: the markers
      hide each other), the one with the most indexed spots among those under max pixdev
    - cuts: range sliders along the 3 axes of the plot (the view is kept: fixed axes)
    - colour range: slider (default: percentiles 2-98, symmetric for strains and rotation components)
    - marker size; block: edges of the pillar (segments given, e.g. pillar_block() of notebook 4), checkbox
    - axes: columns (cx, cy, cz) of the table, labels names; reverse_x: x axis reversed (beam from right to left)

    laue: click a voxel (FigureWidget): its Laue pattern below (LaueVoxelPanel: reconstructed image of the slice, spots
    of the .cor and .fit files coloured by grain, gnomonic coordinates; zoom kept); also show_laue(dataset, slice)

    widget: True: plotly FigureWidget (anywidget); False or no anywidget: HTML redrawn at each change (view of the
    mouse not kept)"""

    def __init__(self, voxels, cx: str = 'yb', cy: str = 'xb', cz: str = 'zb',
                 names: Optional[Dict[str, str]] = None, quantity: str = 'grain_id', size: float = 4.,
                 block: Optional[Sequence[np.ndarray]] = None, show_block: bool = True, reverse_x: bool = False,
                 height: int = 750, widget: bool = True, plotlyjs='cdn', main_only: bool = True,
                 max_pixdev: Optional[float] = None, laue: bool = True):
        import ipywidgets as widgets
        from IPython.display import display
        import plotly.graph_objects as go
        release()   # plotly figure (WebGL context), Laue panel and controls of the previous run of this cell closed
        data = voxels.copy()
        self.data, self.axes = data, (cx, cy, cz)
        names = dict(names or {})
        self.quantities = voxel_quantities(data)
        others = data.groupby(['dataset', 'slice'])['grain_id'].transform('nunique') \
            if {'dataset', 'slice', 'grain_id'} <= set(data.columns) else 1
        data['ngrains_voxel'] = others   # (after the quantities: not one of them)
        self.w_quantity = widgets.Dropdown(options=self.quantities,
                                           value=quantity if quantity in self.quantities else self.quantities[0],
                                           description='quantity', layout=widgets.Layout(width='300px'))
        grains = sorted(int(g) for g in data['grain_id'].dropna().unique()) if 'grain_id' in data else []
        self.w_grain = widgets.Dropdown(options=['all'] + grains, value='all', description='grain',
                                        layout=widgets.Layout(width='170px'))
        self.w_main = widgets.Checkbox(value=bool(main_only), description='main grain only', indent=False,
                                       layout=widgets.Layout(width='140px'),
                                       tooltip='2 grains indexed in a voxel: same place; keep the one with the most '
                                               'indexed spots (else the markers hide each other at random)')
        self.w_size = widgets.FloatSlider(value=float(size), min=1., max=15., step=0.5, description='size',
                                          continuous_update=False, layout=widgets.Layout(width='240px'))
        self.w_block = widgets.Checkbox(value=bool(show_block) and block is not None, description='pillar block',
                                        indent=False, disabled=block is None, layout=widgets.Layout(width='110px'))
        self.w_range = widgets.FloatRangeSlider(description='colour', continuous_update=False, readout_format='.4g',
                                                layout=widgets.Layout(width='480px'))
        self.w_pixdev = pixdev_slider(data, max_pixdev)   # initial value: all the voxels if None

        def limits(col):
            lo, hi = float(np.nanmin(data[col])), float(np.nanmax(data[col]))
            return widgets.FloatRangeSlider(value=(lo, hi), min=lo, max=hi, step=max((hi - lo) / 200, 0.01),
                                            description=names.get(col, col)[:22], continuous_update=False,
                                            readout_format='.1f', style={'description_width': '150px'},
                                            layout=widgets.Layout(width='33%'))
        self.w_lims = [limits(c) for c in (cx, cy, cz)]
        self.text = widgets.HTML()
        self._names, self._reverse_x, self._block = names, reverse_x, block
        layout = go.Layout(height=height, margin=dict(l=0, r=0, t=30, b=0), uirevision='keep',
                           scene=self._scene(with_block=self.w_block.value))
        self.plotlyjs, self.out = plotlyjs, None
        if widget:
            try:
                self.fig = go.FigureWidget(layout=layout)
            except Exception:   # no anywidget
                widget = False
        if not widget:
            self.fig = go.Figure(layout=layout)
            self.out = widgets.Output()
        self.fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode='markers', hoverinfo='text', name='voxels',
                                        marker=dict(size=size, symbol='square', line=dict(width=0))))
        bx, by, bz = [], [], []
        for seg in (block or []):   # block edges: one trace, segments separated by None
            for d, lst in enumerate((bx, by, bz)):
                lst.extend([float(seg[0, d]), float(seg[1, d]), None])
        self.fig.add_trace(go.Scatter3d(x=bx, y=by, z=bz, mode='lines', hoverinfo='skip', name='pillar block',
                                        line=dict(color='black', width=3), showlegend=False))
        self.fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode='markers', hoverinfo='skip', name='voxel clicked',
                                        showlegend=False, marker=dict(size=10, symbol='diamond-open', color='black',
                                                                      line=dict(width=3))))
        self._shown = data.iloc[:0]
        self.laue = None
        if laue:
            self.laue = LaueVoxelPanel(data)
            if self.out is None:
                self.fig.data[0].on_click(self._on_click)
        self.w_quantity.observe(lambda change: self.update(reset_range=True), names='value')
        for w in (self.w_grain, self.w_main, self.w_pixdev, self.w_size, self.w_block, self.w_range, *self.w_lims):
            w.observe(lambda change: self.update(), names='value')
        rows = [widgets.HBox([self.w_quantity, self.w_grain, self.w_main, self.w_block, self.w_size]),
                widgets.HBox([self.w_pixdev, self.w_range, self.text]), widgets.HBox(self.w_lims)]
        keep(*rows, *rows[0].children, *rows[1].children, *rows[2].children,
             self.fig if self.out is None else self.out)
        display(keep(widgets.VBox(rows + [self.fig if self.out is None else self.out]
                                  + ([self.laue.widget] if self.laue is not None else []))))
        self._busy = False
        self.update(reset_range=True)

    def _scene(self, with_block: bool) -> dict:
        """fixed axes (true aspect) on the voxels, enlarged to the pillar block when it is shown"""
        cx, cy, cz = self.axes
        span = [(float(np.nanmin(self.data[c])), float(np.nanmax(self.data[c]))) for c in (cx, cy, cz)]
        if with_block and self._block is not None:
            pts = np.vstack(self._block)
            span = [(min(lo, float(pts[:, d].min())), max(hi, float(pts[:, d].max()))) for d, (lo, hi) in enumerate(span)]
        pad = [max(0.5, 0.03 * (hi - lo)) for lo, hi in span]
        ranges = [(lo - p, hi + p) for (lo, hi), p in zip(span, pad)]
        spans = np.array([hi - lo for lo, hi in ranges])
        ratio = spans / spans.max()
        names = self._names
        return dict(xaxis=dict(title=names.get(cx, cx), range=ranges[0][::-1] if self._reverse_x else ranges[0],
                               autorange=False),
                    yaxis=dict(title=names.get(cy, cy), range=ranges[1], autorange=False),
                    zaxis=dict(title=names.get(cz, cz), range=ranges[2], autorange=False),
                    aspectmode='manual', aspectratio=dict(x=ratio[0], y=ratio[1], z=ratio[2]))

    def _on_click(self, trace, points, selector=None):
        if not points.point_inds:
            return
        try:
            self.show_row(self._shown.iloc[points.point_inds[0]])
        except Exception as error:   # errors of widget callbacks are not printed: shown in the title
            self.laue.title.value = f'click: {error!r}'

    def show_row(self, row):
        """Laue pattern of the voxel of a row of the table, voxel marked in the 3D view"""
        cx, cy, cz = self.axes
        mark = self.fig.data[2]
        mark.x, mark.y, mark.z = [row[cx]], [row[cy]], [row[cz]]
        if self.out is not None:
            self.update()
        if self.laue is not None:
            self.laue.show(row)

    def show_laue(self, dataset: str, slice_index: int, grain_id=None):
        """Laue pattern of a voxel given by its point (dataset) and slice (as hovering shows them)"""
        d = self.data[(self.data['dataset'] == dataset) & (self.data['slice'] == int(slice_index))]
        if grain_id is not None:
            d = d[d['grain_id'] == grain_id]
        if not len(d):
            raise ValueError(f'no voxel {dataset} slice {slice_index} in the table')
        self.show_row(d.sort_values('indexed').iloc[-1])

    def selection(self):
        """rows of the table drawn (max pixel deviation, main grain among the voxels kept, grain, cuts)"""
        d = select_voxels(self.data, max_pixdev=self.w_pixdev.value, main_only=self.w_main.value)
        keep = np.ones(len(d), bool)
        if self.w_grain.value != 'all':
            keep &= (d['grain_id'] == self.w_grain.value).to_numpy()
        for col, w in zip(self.axes, self.w_lims):
            lo, hi = w.value
            keep &= d[col].between(lo - 1e-6, hi + 1e-6).to_numpy()
        return d[keep]

    def update(self, reset_range: bool = False):
        """redraw the 3D scatter of the selected voxels coloured with the chosen quantity; reset_range: set the
        colour range from the whole table"""
        if self._busy:
            return
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_hex
        q = self.w_quantity.value
        sel = self.selection()
        values = sel[q].to_numpy(dtype=float)
        if reset_range:   # colour range of the quantity (whole table)
            allv = self.data[q].to_numpy(dtype=float)
            allv = allv[np.isfinite(allv)]
            lo, hi = quantity_range(allv, q)
            full = (float(np.min(allv)) if len(allv) else lo, float(np.max(allv)) if len(allv) else hi)
            self._busy = True
            w = self.w_range
            w.min, w.max = -1e12, 1e12   # avoid clipping while changing the bounds
            w.min, w.max = min(full[0], lo), max(full[1], hi)
            w.step = max((w.max - w.min) / 500, 1e-9)
            w.value = (lo, hi)
            self._busy = False
        vmin, vmax = self.w_range.value
        if q in ('grain_id', 'parent'):
            colorscale, showscale = None, False
            marker_color = grain_colors(values)
        else:
            cmap = plt.get_cmap('RdBu_r' if _diverging(q) else 'viridis')
            colorscale = [[t, to_hex(cmap(t))] for t in np.linspace(0, 1, 64)]
            showscale, marker_color = True, np.nan_to_num(values, nan=vmin)
        cx, cy, cz = self.axes
        hover = [f"{r.dataset} slice {int(r.slice)}<br>grain {r.grain_id if 'grain_id' in sel else r.grain}"
                 f" ({int(r.indexed)} spots, pixdev {r.pixdev:.2f}){' - 2 grains in this voxel' if r.ngrains_voxel > 1 else ''}"
                 f"<br>{q} = {v:.5g}"
                 for r, v in zip(sel.itertuples(), values)]
        self._shown = sel
        trace, block = self.fig.data[0], self.fig.data[1]
        with self.fig.batch_update():
            trace.x, trace.y, trace.z = sel[cx].to_numpy(), sel[cy].to_numpy(), sel[cz].to_numpy()
            trace.hovertext = hover
            trace.marker.size = float(self.w_size.value)
            trace.marker.color = marker_color
            if colorscale is not None:
                trace.marker.colorscale, trace.marker.cmin, trace.marker.cmax = colorscale, vmin, vmax
            trace.marker.showscale = showscale
            if showscale:
                trace.marker.colorbar = dict(title=_quantity_label(q), len=0.6)
            block.visible = bool(self.w_block.value)
            self.fig.layout.scene.update(self._scene(with_block=bool(self.w_block.value)))
            self.fig.layout.title = dict(text=f'{_quantity_label(q)}: {len(sel)} voxels', font=dict(size=12))
        finite = values[np.isfinite(values)]
        self.text.value = (f'&nbsp;{len(sel)} / {len(self.data)} voxels drawn; {q}: median {np.median(finite):.4g}, '
                           f'2-98 %: {np.percentile(finite, 2):.4g} … {np.percentile(finite, 98):.4g}'
                           if len(finite) else f'&nbsp;{len(sel)} voxels drawn, no value of {q}')
        if self.out is not None:
            from IPython.display import HTML, display
            self.out.clear_output(wait=True)
            with self.out:
                display(HTML(self.fig.to_html(include_plotlyjs=self.plotlyjs, full_html=False)))
