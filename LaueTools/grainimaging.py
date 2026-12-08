"""
Mosaic and grain imaging of 2D maps of Laue patterns (no indexation): pixel intensities in ROIs of the detector
monitored over all the images of a map

- browser of the datasets of an experiment (folders of RAW_DATA, filter on the dataset name: fast for experiments
  with thousands of datasets) and of the scans of a dataset (its own small BLISS .h5 file)
- one Laue pattern of the map: peak search, positions picked with the mouse, regular grid of ROI centers
- computation of the ROI counters (LaueTools.scripts.workflows.ROICountersWorkflow) in this kernel or as a job
  (this machine, SLURM partition), results reloaded when computed before with the same parameters
- mosaic: pixels of a ROI in every image of the map, arranged as the map (one big image)
- grain imaging: map of the intensity of each Laue spot (a grain lights its spots where it is), overview of the
  ROIs lit at each map point
- grains without indexation: groups of ROIs lit at the same map points (find_grains(), plot_grains(),
  plot_grain_segmentation(), grains_table(), brightest_rois(), GrainBrowser: map of a grain, its ROIs on the Laue pattern and in gnomonic
  coordinates), spots of a grain fitted in one image and written as a .dat/.cor file to index it (grain_peaks())

Used by notebooks/1_optional_mosaicgrainimaging/mosaic_grainimaging.ipynb and notebooks/0_quickstart/laue_maps_quickstart.ipynb

ROI centers (X, Y) are pixel indices of the image array, image[Y, X] (first pixel at (0, 0)), as in
LaueTools.scripts.workflows.read_rois(). Peak positions of the peak search start at (1, 1): X - 1, Y - 1
"""
import os
import re
import time
from pathlib import Path
from contextlib import nullcontext as _nullcontext
from typing import Any, Dict, List, Optional, Union

import numpy as np

from LaueTools import generaltools as GT
import LaueTools.scripts.workflows as wf

# default detector (H5file of a dataset) when it is not found from the image files
DEFAULT_CCDLABEL = 'EIGER_4MCdTe'
# max nb of datasets in the menu of DatasetSelector (filter to see the others)
MAX_MENU_DATASETS = 1000


# --------------------------------------------------------------------------------------
#  BROWSER OF THE DATASETS OF AN EXPERIMENT (RAW_DATA folders)
# --------------------------------------------------------------------------------------
def raw_data_folders(exp_id: Optional[str] = None, parent: Union[str, Path] = '/data/visitor',
                     beamline: str = 'bm32', dates=None, raw_data_folder=None) -> List[tuple]:
    """[(date, RAW_DATA folder)] of an experiment: <parent>/<exp_id>/<beamline>/<date>/RAW_DATA for the dates
    (session folders) of dates (None: all), or [('', raw_data_folder)] if raw_data_folder is given"""
    if raw_data_folder is not None:
        return [('', Path(raw_data_folder))]
    if not exp_id:
        raise ValueError('exp_id (experiment: proposal id) or raw_data_folder is needed')
    base = Path(parent) / exp_id / beamline
    if not base.is_dir() and (Path(parent) / exp_id.lower() / beamline).is_dir():
        base = Path(parent) / exp_id.lower() / beamline
    if not base.is_dir():
        raise FileNotFoundError(f'no folder {base}')
    dates = [dates] if isinstance(dates, (str, int)) else dates
    sessions = sorted(d for d in base.iterdir() if d.is_dir() and (dates is None or d.name in map(str, dates)))
    folders = [(d.name, d / 'RAW_DATA') for d in sessions if (d / 'RAW_DATA').is_dir()]
    if dates is not None and len(folders) < len(dates):
        GT.printyellow(f"date(s) without RAW_DATA in {base}: {sorted(set(map(str, dates)) - {f[0] for f in folders})}")
    if not folders:
        raise FileNotFoundError(f'no RAW_DATA folder in {base}/<date>')
    return folders


def _matches(text: str, pattern: Optional[str]) -> bool:
    """all the words of pattern are in text (case insensitive); a word starting with '-' must not be in it"""
    text = text.lower()
    for word in (pattern or '').lower().split():
        if word.startswith('-') and len(word) > 1:
            if word[1:] in text:
                return False
        elif word not in text:
            return False
    return True


def find_datasets(exp_id: Optional[str] = None, parent: Union[str, Path] = '/data/visitor', beamline: str = 'bm32',
                  dates=None, raw_data_folder=None, contains: Optional[str] = None, verbose: bool = True):
    """datasets of an experiment: folders RAW_DATA/<sample>/<dataset> (BLISS), listed without reading any .h5 file
    (fast, also for thousands of datasets)

    exp_id, parent, beamline, dates: experiment folders (see raw_data_folders()), or raw_data_folder
    contains: keep the datasets whose name contains all the words of this text (case insensitive; '-word':
        without this word), e.g. 'map2D -align'
    Returns a table (pandas DataFrame) with the columns 'date', 'sample', 'dataset', 'path' (dataset folder),
    'h5file' (.h5 file of the dataset, its scans), 'modified', for DatasetSelector()"""
    import datetime
    import pandas as pd
    t0 = time.time()
    rows = []
    for date, raw in raw_data_folders(exp_id, parent, beamline, dates, raw_data_folder):
        with os.scandir(raw) as samples:
            samples = sorted(e.path for e in samples if e.is_dir() and not e.name.startswith(('_', '.')))
        for sample in samples:
            try:
                with os.scandir(sample) as entries:
                    datasets = sorted((e.name, e.path, e.stat().st_mtime) for e in entries if e.is_dir())
            except OSError:
                continue
            for name, path, mtime in datasets:
                if not _matches(name, contains):
                    continue
                rows.append({'date': date, 'sample': Path(sample).name, 'dataset': name, 'path': path,
                             'h5file': os.path.join(path, f'{name}.h5'),
                             'modified': datetime.datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M')})
    datasets = pd.DataFrame(rows, columns=['date', 'sample', 'dataset', 'path', 'h5file', 'modified'])
    if verbose:
        print(f"{len(datasets)} datasets{f' containing {contains!r}' if contains else ''} "
              f"({time.time() - t0:.1f} s)")
    return datasets


def _nbdigits(folder, prefix: str, suffix: str, default: int = 4) -> int:
    try:
        with os.scandir(folder) as entries:
            name = next(e.name for e in entries if e.name.startswith(prefix) and e.name.endswith(suffix))
        return len(name[len(prefix):-len(suffix)])
    except (StopIteration, OSError):
        return default


def list_scans(h5file, CCDLabel: Optional[str] = None, count_images: bool = True):
    """scans of the .h5 file of a dataset (maps, line scans ...): table (pandas DataFrame) with the columns
    'scantype', 'command', 'end', 'images' (found / expected), 'imagefolder'; index: scan index of
    scan_params()"""
    import pandas as pd
    from LaueTools import logfile_reader as iohdf5
    from LaueTools import map_workflow as MW
    lf = iohdf5.H5file(str(h5file), CCDLabel or DEFAULT_CCDLABEL)
    lf.getscans(verbose=0)
    rows = []
    for idx, row in lf.dfallscans.iterrows():
        try:
            dc = iohdf5.read_fullcommand(row['fullcommand'])
            npts = (dc['fmotnbsteps'] + 1) * (dc['smotnbsteps'] + 1 if dc.get('smotnbsteps') is not None else 1)
        except Exception:
            npts = None
        images = f"?/{npts or '?'}"
        if count_images:
            _, prefix, suffix = MW.guess_detector(row['imagefolder'])
            if prefix:
                try:
                    with os.scandir(row['imagefolder']) as entries:
                        names = sorted(e.name for e in entries if e.name.startswith(prefix) and e.name.endswith(suffix))
                except OSError:
                    names = []
                images = f"{len(names)}/{npts or '?'}"
                if names and suffix == '.h5':   # stacked EIGER files (e.g. fscan2d: one file per line)
                    from LaueTools import IOimagefile as IOimage
                    nbframes = IOimage.get_eiger_h5_nbframes(os.path.join(row['imagefolder'], names[0]))
                    if nbframes and nbframes > 1:
                        images = f"{len(names)} files x {nbframes} frames/{npts or '?'}"
        rows.append({'index': int(idx), 'scantype': row['scantype'], 'command': row['fullcommand'],
                     'end': row['endreason'], 'images': images,
                     'imagefolder': str(row['imagefolder'])})
    return pd.DataFrame(rows, columns=['index', 'scantype', 'command', 'end', 'images', 'imagefolder']
                        ).set_index('index')


def _detect_stack(params: Dict[str, Any]) -> Dict[str, Any]:
    """EIGER images saved as stacked files (several frames per .h5 file, e.g. fscan2d: one file per line of the
    map): CCDLabel 'EIGER_4MCdTestack', 'nbframes_per_file' and 'filename_representative' set in params"""
    from LaueTools import IOimagefile as IOimage
    if params['CCDLabel'] not in IOimage.EIGER_SINGLE_STACK_LABELS:
        return params
    first = os.path.join(params['folder'], f"{params['prefix']}{0:0{params['nbdigits']}d}.{params['suffix']}")
    if not os.path.exists(first):
        return params
    label, nbframes = IOimage.autodetect_eiger_stack_label(params['CCDLabel'], first)
    if label in IOimage.STACK_CCDLABELS:
        params.update(CCDLabel=label, nbframes_per_file=int(IOimage.get_stack_nbframes_per_file(first) or nbframes),
                      filename_representative=os.path.basename(first))
    return params


def scan_params(h5file, scan_index: int, CCDLabel: Optional[str] = None) -> Dict[str, Any]:
    """parameters of the images of a scan (scan_index of list_scans()) for the ROI counters workflow:
    'folder', 'CCDLabel', 'prefix', 'suffix', 'nbdigits', 'listindices', 'mapdimensions' (fast, slow),
    'fastaxis', 'slowaxis', 'fullcommand', 'dataset', 'h5file', 'scan_index'.
    CCDLabel: None: found from the image files of the scan"""
    from LaueTools import logfile_reader as iohdf5
    from LaueTools import map_workflow as MW
    lf = iohdf5.H5file(str(h5file), CCDLabel or DEFAULT_CCDLABEL)
    lf.getscans(verbose=0)
    d = lf.build_dict_scan(scan_index, verbose=False)
    if d.get('scantype') is None:
        raise ValueError(f"scan {scan_index} of {h5file} is not a map or a line scan: {d.get('fullcommand')}")
    folder = str(d['imagefolder'])
    found, prefix, suffix = MW.guess_detector(folder)
    if CCDLabel is not None and CCDLabel != found:
        prefix, suffix = MW.DETECTOR_FILES.get(CCDLabel, (d['prefix'], '.' + d['suffix'].lstrip('.')))
    ccdlabel = CCDLabel or found
    if ccdlabel is None:
        raise FileNotFoundError(f'no image (eiger4m_*.h5, img_*.tif) in {folder}: set CCDLabel')
    mapdims = [int(v) for v in d['mapdimensions']]
    return _detect_stack({'folder': folder, 'CCDLabel': ccdlabel, 'prefix': prefix, 'suffix': suffix.lstrip('.'),
            'nbdigits': _nbdigits(folder, prefix, suffix), 'listindices': list(range(mapdims[0] * mapdims[1])),
            'mapdimensions': mapdims, 'fastaxis': d.get('fastaxis'), 'slowaxis': d.get('slowaxis'),
            'fullcommand': d['fullcommand'], 'dataset': d['sample_dataset_scanindex'], 'h5file': str(h5file),
            'scan_index': int(scan_index)})


def scan_params_from_info(info: dict) -> Dict[str, Any]:
    """parameters of the images of a map for the ROI counters workflow (see scan_params()) from the map chosen in
    the quickstart notebook (map_workflow.scan_info())"""
    nfast, nslow = info['mapdims']
    return _detect_stack({'folder': str(info['image_folder']), 'CCDLabel': info['CCDLabel'], 'prefix': info['prefix'],
            'suffix': info['suffix'].lstrip('.'), 'nbdigits': info['nbdigits'],
            'listindices': list(range(nfast * nslow)), 'mapdimensions': [nfast, nslow],
            'fastaxis': info['fast_motor'], 'slowaxis': info['slow_motor'], 'fullcommand': info['command'],
            'dataset': info['name'], 'h5file': str(info.get('hdf5_file')), 'scan_index': info['index']})


def print_scan(params: Dict[str, Any]):
    """summary of the scan of scan_params()"""
    nfast, nslow = params['mapdimensions']
    print(f"{params['dataset']}: {params['fullcommand']}")
    print(f"  map      : {nfast} x {nslow} points (fast motor {params['fastaxis']}, slow motor {params['slowaxis']})")
    stack = (f", {params['nbframes_per_file']} frames per file" if params.get('nbframes_per_file') else '')
    print(f"  images   : {params['folder']}/{params['prefix']}{'#' * params['nbdigits']}.{params['suffix']} "
          f"({params['CCDLabel']}{stack})")
    status, folder = results_status(params)
    if folder is not None:
        print(f"  results  : {status or 'none'} (in {folder})")
        filtered = [f for f in ('corfiles_intermittent', 'corfiles_spotgrains') if (folder / f).is_dir()]
        if filtered:
            GT.printgreen(f"  filtering data exists: {', '.join(filtered)} (spots of STEP 2b of mosaic_grainimaging: "
                          f".cor files without the constant spots / per grain)")


def results_status(params: Dict[str, Any], count_files: bool = True):
    """(results of the scan already in its PROCESSED_DATA folder, e.g. 'peaks (441 .cor), purged (441 .cor),
    spotgrains (34 grains)' (see map_workflow._status()), PROCESSED_DATA folder or None)"""
    from LaueTools import map_workflow as MW
    try:
        folder = Path(MW.processed_folder(params['folder']))
    except (ValueError, KeyError):
        return '', None
    return MW._status(folder, count_files), folder


class DatasetSelector:
    """menus to choose a dataset of find_datasets() (filter on the dataset name: all the words, '-word': without
    it) and one of its scans (read from the .h5 file of the dataset). Selection: DatasetSelector.h5file,
    DatasetSelector.scan_index; DatasetSelector.scan_params(): parameters of the images of the scan"""

    def __init__(self, datasets, CCDLabel: Optional[str] = None, contains: str = ''):
        self.datasets = datasets
        self.CCDLabel = CCDLabel
        self.h5file, self.scan_index, self.scans = None, None, None
        try:
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError:
            print('ipywidgets not installed: set H5FILE and SCAN_INDEX in SETTINGS (table: datasets)')
            return
        w_sample = max([len(s) for s in datasets['sample']] + [6])
        self.labels = [(f"{r['date']} | {r['sample']:<{w_sample}} | {r['dataset']}", i) for i, r in datasets.iterrows()]
        self.filter = widgets.Text(value=contains, description='filter:', continuous_update=False,
                                   placeholder="words of the dataset name, '-word': without it",
                                   layout=widgets.Layout(width='60%'))
        self.count = widgets.HTML()
        self.menu = widgets.Select(options=[], rows=12, layout=widgets.Layout(width='98%'))
        self.scanmenu = widgets.Select(options=[], rows=6, layout=widgets.Layout(width='98%'))
        self.info = widgets.HTML()
        for w in (self.menu, self.scanmenu):
            w.add_class('lt-dataset-menu')
        style = widgets.HTML('<style>.lt-dataset-menu select {font-family: monospace; font-size: 12px}</style>')
        self.filter.observe(lambda change: self._apply_filter(change['new']), names='value')
        self.menu.observe(self._on_dataset, names='value')
        self.scanmenu.observe(self._on_scan, names='value')
        self._apply_filter(contains)
        display(widgets.VBox([style, widgets.HBox([self.filter, self.count]), self.menu,
                              widgets.HTML('<b>scans of the dataset</b> (maps: amesh, fscan2d, ...)'),
                              self.scanmenu, self.info]))

    def _apply_filter(self, text):
        options = [o for o in self.labels if _matches(self.datasets.loc[o[1], 'dataset'], text)]
        self.count.value = (f'&nbsp;{len(options)} datasets'
                            + (f' (first {MAX_MENU_DATASETS} shown)' if len(options) > MAX_MENU_DATASETS else ''))
        current = self.menu.value
        self.menu.options = options[:MAX_MENU_DATASETS]
        if current in [o[1] for o in self.menu.options]:
            self.menu.value = current

    def _on_dataset(self, change):
        if self.menu.value is None:
            return
        row = self.datasets.loc[self.menu.value]
        self.h5file, self.scan_index = row['h5file'], None
        if not Path(row['h5file']).exists():
            self.scanmenu.options = []
            self.info.value = f"<span style='color:red'>no .h5 file {row['h5file']}</span>"
            return
        try:
            self.scans = list_scans(row['h5file'], self.CCDLabel)
        except Exception as err:
            self.scanmenu.options = []
            self.info.value = f"<span style='color:red'>{row['h5file']}: {type(err).__name__} {err}</span>"
            return
        self.scanmenu.options = [(f"{i:3d} | {r['scantype']} | {r['command']} | {r['end']} | images {r['images']}", int(i))
                                 for i, r in self.scans.iterrows()]
        if not len(self.scans):
            self.info.value = f"no map (or line scan) in {row['h5file']}"
        else:
            self.scanmenu.value = int(self.scans.index[0])

    def _on_scan(self, change):
        if self.scanmenu.value is None:
            return
        self.scan_index = int(self.scanmenu.value)
        r = self.scans.loc[self.scan_index]
        status, folder = results_status({'folder': r['imagefolder']}) if r['imagefolder'] else ('', None)
        filtered = ('corfiles_intermittent' in status or 'purged' in status or 'spotgrains' in status)
        done = (f"<br>results in PROCESSED_DATA: <b>{status}</b>"
                + (" <span style='color:green'>(filtering data exists: corfiles_intermittent / corfiles_spotgrains)"
                   "</span>" if filtered else '') if status else '')
        self.info.value = (f"<b>H5FILE = '{self.h5file}', SCAN_INDEX = {self.scan_index}</b><br>"
                           f"<code>{r['command']}</code> ({r['end']}, images {r['images']})<br>{r['imagefolder']}"
                           f"{done}<br>then run the next cell")

    def scan_params(self) -> Dict[str, Any]:
        """parameters of the scan chosen in the menus (see scan_params()); error if no dataset and scan chosen"""
        if self.h5file is None or self.scan_index is None:
            raise ValueError('choose a dataset and a scan in the menus first')
        return scan_params(self.h5file, self.scan_index, self.CCDLabel)


# --------------------------------------------------------------------------------------
#  ONE LAUE PATTERN: image, peak search, ROI centers
# --------------------------------------------------------------------------------------
def image_path(params: Dict[str, Any], imageindex: Optional[int] = None):
    """(path of the image file, frame index, image index) of an image of the scan (None: middle of the map, or the
    first image if this one is missing, e.g. scan aborted)"""
    if imageindex is None:
        for imageindex in (params['listindices'][len(params['listindices']) // 2], params['listindices'][0]):
            path, frame = wf.image_filepath(params, int(imageindex))
            if os.path.exists(path):
                break
    path, frame = wf.image_filepath(params, int(imageindex))
    if not os.path.exists(path):
        raise FileNotFoundError(f'image {imageindex} not recorded: no file {path}')
    return path, frame, int(imageindex)


def read_image(params: Dict[str, Any], imageindex: Optional[int] = None) -> np.ndarray:
    """2D array of the pixel intensities of an image of the scan (None: middle of the map)"""
    from LaueTools import IOimagefile as IOimage
    path, frame, _ = image_path(params, imageindex)
    return IOimage.readCCDimage(path, CCDLabel=params['CCDLabel'], stackimageindex=frame)[0]


class TooManyPeaksError(ValueError):
    """peak search given up: more local maxima than NumberMaxofFits (readmccd.PeakSearch() returns no peak)"""


def peaksearch(params: Dict[str, Any], imageindex: Optional[int] = None, verbose: bool = True,
               **changes) -> Optional[np.ndarray]:
    """peak search of an image of the scan (no file written) with the default parameters of the detector and
    changes (names of the peaksearch section of peaksearch.yaml, e.g. IntensityThreshold=300).
    Returns the peak list (nb peaks, 10 columns: X, Y (first pixel at (1, 1)), I, fwhm ...), most intense first.
    Raises TooManyPeaksError if the image has more local maxima than NumberMaxofFits (no peak fitted)"""
    import tempfile
    from LaueTools import peaksearch_batch as PB
    from LaueTools import map_workflow as MW
    from LaueTools import readmccd as RMCCD
    path, frame, imageindex = image_path(params, imageindex)
    if verbose:
        print(f'peak search of image {imageindex} running ...', flush=True)
    detector = params['CCDLabel'].replace('stack', '')   # peak search parameters of the detector
    ps = {**PB.DEFAULT_CONFIG['peaksearch'], **MW.DETECTOR_PEAKSEARCH.get(detector, {}), **changes}
    unknown = set(changes) - set(PB.DEFAULT_CONFIG['peaksearch'])
    if unknown:
        raise ValueError(f'unknown peak search parameters {sorted(unknown)}: see PB.DEFAULT_CONFIG["peaksearch"]')
    psparams = PB.PeakSearchParams(CCDLabel=params['CCDLabel'], prefix=params['prefix'],
                                   nbdigits=params['nbdigits'], dat_folder=tempfile.gettempdir(), peaksearch=ps,
                                   writefiles=False, write_dat=False)
    kwargs = psparams.peaksearch_kwargs()
    try:
        res = RMCCD.PeakSearch(path, stackimageindex=frame, raise_too_many=True, **kwargs)
    except RMCCD.TooManyLocalMaximaError as err:
        raise TooManyPeaksError(f'image {imageindex}: {err}') from None
    peaks = None if res is None else res[0]
    if verbose:
        print(f"peak search done: image {imageindex}, {0 if peaks is None else len(peaks)} peaks "
              f"(IntensityThreshold {ps['IntensityThreshold']})")
    if peaks is not None and len(peaks):
        peaks = peaks[np.argsort(-peaks[:, 2], kind='stable')]
    return peaks


def roicenters_from_peaks(peaks: Optional[np.ndarray], nbmax: Optional[int] = None) -> List[List[int]]:
    """ROI centers (X, Y) of the nbmax first (most intense) peaks of a peak list (peak positions start at (1, 1))"""
    if peaks is None or not len(peaks):
        return []
    XY = np.rint(np.asarray(peaks)[:nbmax, :2] - 1).astype(int)
    return [[int(x), int(y)] for x, y in XY]


def grid_roicenters(CCDLabel: str, step, boxsize=(8, 8), xlim=None, ylim=None, around=None,
                    margin: int = 100) -> List[List[int]]:
    """regular grid of ROI centers (X, Y) on the detector, step (pixel) or (stepX, stepY)

    xlim, ylim: (min, max) pixel ranges (default: whole detector, ROIs inside)
    around: list of (X, Y) (e.g. picked positions): grid in the rectangle around them (+- margin pixel)"""
    from LaueTools import dict_LaueTools as DictLT
    bx, by = boxsize
    if around is not None and len(around):
        framedim = DictLT.dict_CCD[CCDLabel][0]
        XY = np.asarray(around, dtype=float).reshape(-1, 2)
        xlim = (max(bx, int(XY[:, 0].min() - margin)), min(framedim[1] - 1 - bx, int(XY[:, 0].max() + margin)))
        ylim = (max(by, int(XY[:, 1].min() - margin)), min(framedim[0] - 1 - by, int(XY[:, 1].max() + margin)))
    return wf.roicenters_grid(CCDLabel, step, bx, by, xlim, ylim)


class RoiPicker:
    """Laue pattern with peaks, grid of ROI centers and the positions picked with the mouse (interactive backend
    %matplotlib widget):
    - click: picks the position (snap 'peak': nearest peak within snap_radius pixel, 'max': pixel of max intensity
      in the ROI around the click, None: clicked pixel). Not while zoom or pan is active in the toolbar
    - right click (or key 'd'): removes the nearest picked position
    RoiPicker.picked: list of (X, Y) picked. picker.add(X, Y), picker.remove(k): same by program"""

    def __init__(self, image: np.ndarray, peaks: Optional[np.ndarray] = None, grid=None, boxsize=(8, 8),
                 picked=None, snap: Optional[str] = 'peak', snap_radius: float = 15, percentiles=(1, 99.9),
                 title: str = '', figsize=(8, 8)):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        self._Rectangle = Rectangle
        self.image = np.asarray(image)
        self.peaks, self.grid = [], []
        self.boxsize = tuple(boxsize)
        self.snap, self.snap_radius = snap, snap_radius
        self.picked = []
        self._patches = []
        self.title = title
        self.fig, self.ax = plt.subplots(figsize=figsize)
        vmin, vmax = np.percentile(self.image, percentiles)
        self._im = self.ax.imshow(self.image, cmap='gray_r', vmin=vmin, vmax=vmax, interpolation='nearest')
        self._peaks_artist = self.ax.scatter([], [], marker='+', color='limegreen', s=40, lw=1, label='peaks')
        self._grid_artist = self.ax.scatter([], [], marker='.', color='tab:blue', s=6, label='grid')
        self.set_peaks(peaks, draw=False)
        self.set_grid(grid, draw=False)
        self.ax.set_xlim(-0.5, self.image.shape[1] - 0.5)
        self.ax.set_ylim(self.image.shape[0] - 0.5, -0.5)
        self.ax.format_coord = self._format_coord
        for xy in picked or []:
            self.add(*xy)
        self._update_title()
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)
        self._mouse = None

    def _legend(self):
        handles = [a for a, n in ((self._peaks_artist, len(self.peaks)), (self._grid_artist, len(self.grid))) if n]
        legend = self.ax.get_legend()
        if legend is not None:
            legend.remove()
        if handles:
            self.ax.legend(handles=handles, loc='upper right', fontsize=8)

    def set_image(self, image: np.ndarray, title: Optional[str] = None, draw: bool = True):
        """change the image (zoom and contrast kept)"""
        self.image = np.asarray(image)
        self._im.set_data(self.image)
        if title is not None:
            self.title = title
        if draw:
            self._update_title()

    def set_peaks(self, peaks: Optional[np.ndarray], draw: bool = True):
        """change the peaks (peak list of the peak search, positions starting at (1, 1)), None: no peak"""
        self.peaks = roicenters_from_peaks(peaks) if peaks is not None else []
        self._peaks_artist.set_offsets(np.array(self.peaks, dtype=float).reshape(-1, 2))
        self._peaks_artist.set_label(f'{len(self.peaks)} peaks')
        self._legend()
        if draw:
            self.fig.canvas.draw_idle()

    def set_grid(self, grid, draw: bool = True):
        """change the grid of ROI centers (list of (X, Y)), None: no grid"""
        self.grid = [list(map(int, g)) for g in (grid or [])]
        self._grid_artist.set_offsets(np.array(self.grid, dtype=float).reshape(-1, 2))
        self._grid_artist.set_label(f'grid {len(self.grid)} ROIs')
        self._legend()
        if draw:
            self.fig.canvas.draw_idle()

    def set_clim(self, vmin: float, vmax: float):
        """contrast of the image"""
        self._im.set_clim(vmin, vmax)
        self.fig.canvas.draw_idle()

    def _format_coord(self, x, y):
        X, Y = int(round(x)), int(round(y))
        if 0 <= X < self.image.shape[1] and 0 <= Y < self.image.shape[0]:
            return f'X {X}, Y {Y}, I {self.image[Y, X]:.0f}'
        return f'X {x:.0f}, Y {y:.0f}'

    def _snapped(self, x, y):
        X, Y = int(round(x)), int(round(y))
        if self.snap == 'peak' and self.peaks:
            P = np.array(self.peaks)
            d = np.hypot(P[:, 0] - x, P[:, 1] - y)
            k = int(np.argmin(d))
            if d[k] <= self.snap_radius:
                return int(P[k, 0]), int(P[k, 1])
        if self.snap in ('max', 'peak'):
            bx, by = self.boxsize
            y0, x0 = max(Y - by, 0), max(X - bx, 0)
            sub = self.image[y0:Y + by + 1, x0:X + bx + 1]
            if sub.size:
                j, i = np.unravel_index(int(np.argmax(sub)), sub.shape)
                return x0 + int(i), y0 + int(j)
        return X, Y

    def add(self, X, Y, snap: bool = False):
        """pick (X, Y) (snapped as a click if snap)"""
        X, Y = self._snapped(X, Y) if snap else (int(X), int(Y))
        bx, by = self.boxsize
        k = len(self.picked)
        self.picked.append([X, Y])
        rect = self.ax.add_patch(self._Rectangle((X - bx - 0.5, Y - by - 0.5), 2 * bx + 1, 2 * by + 1, fill=False,
                                                 ec='r', lw=1.5))
        text = self.ax.annotate(str(k), (X + bx + 2, Y - by - 2), color='r', fontsize=9)
        self._patches.append((rect, text))
        self._update_title()

    def remove(self, k: int):
        """remove the picked position k"""
        self.picked.pop(k)
        for artist in self._patches.pop(k):
            artist.remove()
        for j, (_, text) in enumerate(self._patches):
            text.set_text(str(j))
        self._update_title()

    def _update_title(self):
        self.ax.set_title(f"{self.title}\n{len(self.picked)} picked position(s): {self.picked[:6]}"
                          + (' ...' if len(self.picked) > 6 else ''), fontsize=9)
        self.fig.canvas.draw_idle()

    def _nearest_picked(self, x, y):
        if not self.picked:
            return None
        P = np.array(self.picked)
        return int(np.argmin(np.hypot(P[:, 0] - x, P[:, 1] - y)))

    def _on_click(self, event):
        toolbar = getattr(self.fig.canvas, 'toolbar', None)
        if event.inaxes is not self.ax or (toolbar is not None and getattr(toolbar, 'mode', '')):
            return
        if event.button == 3:
            k = self._nearest_picked(event.xdata, event.ydata)
            if k is not None:
                self.remove(k)
        elif event.button == 1:
            self.add(event.xdata, event.ydata, snap=True)

    def _on_key(self, event):
        if event.key == 'd' and event.inaxes is self.ax:
            k = self._nearest_picked(event.xdata, event.ydata)
            if k is not None:
                self.remove(k)


ROI_SOURCES = ('picked', 'peaks', 'grid', 'intermittent', 'free')


def select_roicenters(source='peaks', browser: Optional['LaueImageBrowser'] = None,
                      spots: Optional[Dict[str, Any]] = None, grid=None, nb_peaks: Optional[int] = None,
                      nb_spots: Optional[int] = None, free_step=None, boxsize=(8, 8)) -> List[List[int]]:
    """ROI centers (X, Y) of the mosaic or of the grain imaging, from one of two kinds of sources:

    - spots of the Laue patterns:
        'peaks': nb_peaks most intense peaks of the last peak search of the browser (None: all), 'picked':
        positions picked with the mouse in the browser (both need browser = LaueImageBrowser);
        'intermittent': nb_spots brightest intermittent spots (None: all), 'free': grid of step free_step between
        the constant spots (both need spots = spot_classes(): peak lists of the whole map)
    - 'grid': regular grid of ROIs on the detector: grid (e.g. grid_roicenters()), else the grid of the browser.
      Needs neither the browser nor spots
    or several of them: 'picked+peaks', 'peaks+grid', ['intermittent', 'free']. Duplicates removed.
    A source whose input is missing (browser or spots None, no grid) raises ValueError saying what to run or set"""
    sources = source.replace(' ', '').split('+') if isinstance(source, str) else list(source)
    unknown = set(sources) - set(ROI_SOURCES)
    if unknown:
        raise ValueError(f"unknown ROI source(s) {sorted(unknown)}: 'picked', 'peaks', 'grid', 'intermittent', "
                         f"'free' (e.g. 'picked+peaks')")
    if {'picked', 'peaks'} & set(sources) and browser is None:
        raise ValueError(f"ROI source(s) {sorted({'picked', 'peaks'} & set(sources))} need the browser of the Laue "
                         "patterns (run its cell, and its peak search for 'peaks'); or 'grid' (GRID_STEP) without it")
    if {'intermittent', 'free'} & set(sources) and spots is None:
        raise ValueError(f"ROI source(s) {sorted({'intermittent', 'free'} & set(sources))} need the spots of the map "
                         "(STEP 2b, SPOT_CLASSES = True: .cor files of a peak search of the map); or 'grid' (GRID_STEP)")
    centers = []
    for src in sources:
        if src == 'intermittent':
            centers += intermittent_roicenters(spots, nb_spots, boxsize)
        elif src == 'free':
            if not free_step:
                raise ValueError("ROI source 'free': give free_step (pixel), e.g. FREE_STEP = 50")
            centers += free_roicenters(spots, free_step, boxsize)
        elif src == 'picked':
            if not browser.picked:
                GT.printyellow('no picked position: click on the Laue pattern of the browser')
            centers += browser.picked
        elif src == 'peaks':
            if browser.peaks is None:
                GT.printyellow("no peak: press the 'peak search' button of the browser")
            centers += roicenters_from_peaks(browser.peaks, nb_peaks)
        else:   # grid
            g = grid if grid is not None else (getattr(browser.picker, 'grid', None) if browser is not None else None)
            if not g:
                raise ValueError("ROI source 'grid': no grid of ROIs, set GRID_STEP (pixel), e.g. 100")
            centers += [list(map(int, c)) for c in g]
    unique = list(dict.fromkeys(tuple(map(int, c)) for c in centers))
    peaks_of = (f' (peaks of image {browser.peaks_imageindex})'
                if 'peaks' in sources and browser is not None and browser.peaks is not None else '')
    print(f"{len(unique)} ROIs from {'+'.join(sources)}{peaks_of}")
    return [list(c) for c in unique]


class LaueImageBrowser:
    """browser of the Laue patterns of a scan (interactive backend %matplotlib widget and ipywidgets):
    - image index: slider or box; the zoom is kept when the image changes
    - contrast: one range slider (vmin, vmax), kept when the image changes
    - 'peak search' button: peak search of the current image (see peaksearch(), changes of its parameters:
      peaksearch dict, e.g. {'IntensityThreshold': 300}), peaks shown as green +; checkbox: peak search of each
      new image. No peak search before the button is pressed (run_peaksearch=True: peak search of the first image)
    - positions picked with the mouse as in RoiPicker: click (snapped on the nearest peak, or on the brightest
      pixel of the ROI around the click), right click or key 'd' removes the nearest one
    Attributes: picked (picked positions (X, Y)), peaks (peak list of the last peak search) of the image
    peaks_imageindex, imageindex (current image), picker (RoiPicker: figure)"""

    def __init__(self, params: Dict[str, Any], imageindex: Optional[int] = None, peaksearch: Optional[dict] = None,
                 boxsize=(8, 8), grid=None, picked=None, snap: Optional[str] = 'peak', snap_radius: float = 15,
                 run_peaksearch: bool = False, figsize=(8, 8)):
        import matplotlib.pyplot as plt
        self.params = params
        self.peaksearch_params = dict(peaksearch or {})
        self.peaks, self.peaks_imageindex = None, None
        _, _, self.imageindex = image_path(params, imageindex)
        image = read_image(params, self.imageindex)
        lo, hi = (float(v) for v in np.percentile(image, (1, 99.9)))
        try:
            import ipywidgets as widgets
            from IPython.display import display
            interactive = 'inline' not in plt.get_backend().lower()
        except ImportError:
            interactive = False
        with plt.ioff() if interactive else _nullcontext():
            self.picker = RoiPicker(image, None, grid, boxsize, picked, snap, snap_radius, title=self._title(),
                                    figsize=figsize)
        self.picker.set_clim(lo, hi)
        if not interactive:
            GT.printyellow('no interactive figure (%matplotlib widget, ipywidgets): no slider nor picking with the '
                           'mouse; browser.show_image(index), browser.run_peaksearch(), browser.picker.add(X, Y)')
            if run_peaksearch:
                self.run_peaksearch()
            return
        indices = params['listindices']
        top = float(max(hi * 10, np.percentile(image, 99.99), lo + 1))
        self.w_index = widgets.IntSlider(value=self.imageindex, min=int(min(indices)), max=int(max(indices)),
                                         description='image', continuous_update=False,
                                         layout=widgets.Layout(width='60%'))
        self.w_indexbox = widgets.BoundedIntText(value=self.imageindex, min=int(min(indices)), max=int(max(indices)),
                                                 layout=widgets.Layout(width='110px'))
        widgets.jslink((self.w_index, 'value'), (self.w_indexbox, 'value'))
        self.w_contrast = widgets.FloatRangeSlider(value=[lo, hi], min=float(min(0., lo)), max=top,
                                                   step=max(top / 2000, 0.01), description='vmin, vmax',
                                                   readout_format='.0f', continuous_update=False,
                                                   layout=widgets.Layout(width='60%'))
        self.w_peaksearch = widgets.Button(description='peak search', tooltip='peak search of the current image')
        self.w_auto = widgets.Checkbox(value=False, description='peak search of each new image', indent=False)
        self.w_info = widgets.HTML()
        self.w_index.observe(lambda change: self.show_image(change['new']), names='value')
        self.w_contrast.observe(lambda change: self.picker.set_clim(*change['new']), names='value')
        self.w_peaksearch.on_click(lambda _: self.run_peaksearch())
        self.picker.fig.canvas.header_visible = False
        display(widgets.VBox([self.picker.fig.canvas, widgets.HBox([self.w_index, self.w_indexbox]),
                              self.w_contrast, widgets.HBox([self.w_peaksearch, self.w_auto, self.w_info])]))
        if run_peaksearch:
            self.run_peaksearch()
        else:
            self._message("press 'peak search' for the peaks of the current image")

    @property
    def picked(self) -> List[List[int]]:
        """pixel positions [x, y] picked on the image"""
        return self.picker.picked

    def roicenters(self, source='picked', nb_peaks: Optional[int] = None, grid=None,
                   spots: Optional[Dict[str, Any]] = None, nb_spots: Optional[int] = None,
                   free_step=None) -> List[List[int]]:
        """ROI centers (X, Y) from source, see select_roicenters() (this browser: picked positions, peaks, grid)"""
        box = tuple(self.picker.boxsize) if hasattr(self.picker, 'boxsize') else (8, 8)
        return select_roicenters(source, browser=self, spots=spots, grid=grid, nb_peaks=nb_peaks, nb_spots=nb_spots,
                                 free_step=free_step, boxsize=box)

    def _title(self) -> str:
        peaks = ('' if self.peaks_imageindex is None else
                 f", {0 if self.peaks is None else len(self.peaks)} peaks of image {self.peaks_imageindex}")
        return f"{self.params.get('dataset', '')} image {self.imageindex}{peaks}"

    def _message(self, text: str, color: str = 'black'):
        if hasattr(self, 'w_info'):
            self.w_info.value = f"<span style='color:{color}'>{text}</span>"
        elif color == 'red':
            GT.printred(text)

    def show_image(self, imageindex: int):
        """show the image imageindex (zoom and contrast kept)"""
        try:
            image = read_image(self.params, imageindex)
        except (OSError, ValueError, IndexError) as err:
            self._message(f'image {imageindex}: {err}', 'red')
            return
        self.imageindex = int(imageindex)
        if hasattr(self, 'w_contrast') and np.percentile(image, 99.9) > self.w_contrast.max:
            self.w_contrast.max = float(np.percentile(image, 99.99))
        if hasattr(self, 'w_auto') and self.w_auto.value:
            self.picker.set_image(image, draw=False)
            self.run_peaksearch()
        else:
            self.picker.set_image(image, self._title())
            self._message('')

    def run_peaksearch(self):
        """peak search of the current image (parameters: peaksearch of the browser). While it runs: button
        'running...' (disabled) and message"""
        button = getattr(self, 'w_peaksearch', None)
        if button is not None:
            button.disabled, button.description, button.icon = True, 'running...', 'spinner'
        try:
            self._peaksearch()
        finally:
            if button is not None:
                button.disabled, button.description, button.icon = False, 'peak search', ''

    def _peaksearch(self):
        t0 = time.time()
        self._message(f'peak search of image {self.imageindex} running ...', 'darkorange')
        if not hasattr(self, 'w_info'):
            print(f'peak search of image {self.imageindex} running ...', flush=True)
        try:
            self.peaks = peaksearch(self.params, self.imageindex, verbose=False, **self.peaksearch_params)
        except TooManyPeaksError as err:   # no peak: markers of a previous peak search removed
            self.peaks, self.peaks_imageindex = None, self.imageindex
            self.picker.set_peaks(None, draw=False)
            self.picker.title = self._title()
            self.picker._update_title()
            self._message(str(err), 'red')
            return
        except Exception as err:
            self._message(f'peak search: {type(err).__name__} {err}', 'red')
            return
        self.peaks_imageindex = self.imageindex
        self.picker.set_peaks(self.peaks, draw=False)
        self.picker.title = self._title()
        self.picker._update_title()
        threshold = self.peaksearch_params.get('IntensityThreshold')
        text = (f"peak search done: image {self.imageindex}, {0 if self.peaks is None else len(self.peaks)} peaks"
                + (f' (IntensityThreshold {threshold})' if threshold is not None else '')
                + f', {time.time() - t0:.1f} s')
        self._message(text, 'green')
        if not hasattr(self, 'w_info'):
            GT.printgreen(text)


# --------------------------------------------------------------------------------------
#  CONSTANT AND INTERMITTENT LAUE SPOTS from the peak lists (.cor / .dat files) of all the images of the map
#  (idea of graintools, S. Bongiorno, github.com/BM32ESRF/graintools: look-up table of the peak positions, spot
#  families, appearance maps; here vectorized: whole map in ~1 s for 4e5 peaks, no image read)
# --------------------------------------------------------------------------------------
def peaklist_folder(params: Dict[str, Any], corfolder=None) -> Path:
    """folder of the peak lists of the map: corfolder, else <PROCESSED_DATA mirror of the images>/corfiles"""
    if corfolder is not None:
        return Path(corfolder)
    from LaueTools import map_workflow as MW
    return Path(MW.processed_folder(params['folder'])) / 'corfiles'


def read_map_peaklists(params: Dict[str, Any], corfolder=None, nb_cpus: Optional[int] = None):
    """peak lists of all the images of the map (.cor files, else .dat, in corfolder (see peaklist_folder()) or its
    subfolders). Returns (list in the order of params['listindices'] of arrays (nb peaks, 3): X, Y (first pixel at
    (1, 1)), intensity; folder; nb of images without peak list; list of the paths of the files (None: no file))"""
    from LaueTools import map_workflow as MW
    folder = peaklist_folder(params, corfolder)
    if not folder.is_dir():
        raise FileNotFoundError(f'no folder of peak lists {folder}: peak search of the map first '
                                f'(notebooks/2_peaksearch), or give corfolder')
    prefix, nbdigits = params['prefix'], params.get('nbdigits', 4)
    files = {}
    folders = [folder] + sorted(d for d in folder.iterdir() if d.is_dir() and '_previous_' not in d.name)
    for ext in ('.dat', '.cor'):   # .cor preferred
        for d in folders:
            for path in d.glob(f'{prefix}*{ext}'):
                files[path.stem] = str(path)
    tasks, missing = [], 0
    for k, i in enumerate(params['listindices']):
        path = files.get(f'{prefix}{int(i):0{nbdigits}d}')
        if path is None:
            missing += 1
        else:
            tasks.append((k, path))
    peaklists = [np.zeros((0, 3))] * len(params['listindices'])
    for k, nb, peaklist in MW._read_peaklists(tasks, nb_cpus):
        if nb > 0:
            peaklists[k] = np.nan_to_num(peaklist[:, :3])
    if missing:
        GT.printyellow(f'{missing} / {len(peaklists)} images without peak list in {folder}')
    if not tasks:
        raise FileNotFoundError(f'no peak list {prefix}####.cor (.dat) in {folder}')
    paths = [None] * len(peaklists)
    for k, path in tasks:
        paths[k] = path
    return peaklists, folder, missing, paths


def _map_coherence(amaps: np.ndarray, mapdimensions) -> np.ndarray:
    """spatial coherence of appearance maps (nb, nb map points) bool: excess probability that a (4-)neighbour of a
    lit point is lit, compared with lit points at random: 0 random (e.g. weak spot flickering at the peak search
    threshold), 1 compact region (a grain)"""
    nfast, nslow = mapdimensions
    nb, npts = amaps.shape
    M = np.zeros((nb, nslow * nfast), np.float32)
    M[:, :min(npts, nslow * nfast)] = amaps[:, :nslow * nfast]
    M = M.reshape(nb, nslow, nfast)
    neigh = np.zeros_like(M)
    neigh[:, 1:] += M[:, :-1]
    neigh[:, :-1] += M[:, 1:]
    neigh[:, :, 1:] += M[:, :, :-1]
    neigh[:, :, :-1] += M[:, :, 1:]
    ones = np.ones((nslow, nfast), np.float32)
    nbneigh = np.zeros_like(ones)
    nbneigh[1:] += 1; nbneigh[:-1] += 1; nbneigh[:, 1:] += 1; nbneigh[:, :-1] += 1
    nlit = M.sum(axis=(1, 2))
    p = nlit / M[0].size
    with np.errstate(invalid='ignore', divide='ignore'):
        c = (neigh * M).sum(axis=(1, 2)) / (M * nbneigh).sum(axis=(1, 2))
        coh = (c - p) / (1 - p)
    return np.where((nlit > 0) & (p < 1), coh, 0.)


def spot_classes(params: Dict[str, Any], peaklists=None, corfolder=None, tol: int = 2,
                 constant_occupancy: float = 0.8, min_images: int = 3, min_coherence: float = 0.15,
                 constant_margin: int = 4, nb_cpus: Optional[int] = None, verbose: bool = True) -> Dict[str, Any]:
    """Laue spots of the map from the peak lists of all its images (read_map_peaklists(), no image read): the
    peaks of all the images are accumulated on the detector; a spot = a cluster of peak positions (pixels closer
    than tol). Occupancy of a spot = fraction of the map points where it has a peak:
    - 'constant': occupancy > constant_occupancy (substrate, grain larger than the map): constant_mask (dilated by
      constant_margin pixel) = where not to put ROIs
    - 'intermittent': lit at >= min_images map points, not constant, and spatially coherent in the map (coherence >
      min_coherence: lit at neighbouring points): spots of grains, ROI candidates for mosaic and grain imaging
    - 'flickering': not constant, lit at random points (weak spot at the peak search threshold); others: lit at
      < min_images points (noise, zingers)

    Returns dict: occurrence (nb of peaks per detector pixel), labels (spot label of each pixel, 0: none), center
    ((nb spots + 1, 2) X, Y intensity-weighted, pixel index from 0, as ROI centers), occupancy, nlit (nb of map
    points), intensity (mean peak intensity where lit), constant, intermittent, flickering (spot labels),
    amaps (bool (nb intermittent, nb map points): appearance maps of the intermittent spots, map order),
    coherence (of the intermittent spots), constant_pixels, constant_mask, params, folder, peaks (all the peaks: X,
    Y, I), peak_image (map position of each peak), peak_label (its spot), peak_row (its row in its file), peakfiles
    (path of the peak list file of each map position) ..."""
    from scipy import ndimage as ndi
    from LaueTools import dict_LaueTools as DictLT
    t0 = time.time()
    folder, missing, paths = None, 0, None
    if peaklists is None:
        peaklists, folder, missing, paths = read_map_peaklists(params, corfolder, nb_cpus)
    t1 = time.time()
    nimg = len(peaklists)
    framedim = tuple(DictLT.dict_CCD[params['CCDLabel']][0])   # (nb rows, nb columns)
    img = np.repeat(np.arange(nimg), [len(p) for p in peaklists])
    P = np.vstack([np.asarray(p)[:, :3] for p in peaklists if len(p)] or [np.zeros((0, 3))])
    ix = np.clip(np.rint(P[:, 0] - 1).astype(int), 0, framedim[1] - 1)
    iy = np.clip(np.rint(P[:, 1] - 1).astype(int), 0, framedim[0] - 1)
    occurrence = np.zeros(framedim, np.int32)
    np.add.at(occurrence, (iy, ix), 1)
    labels, nb = ndi.label(ndi.binary_dilation(occurrence > 0, iterations=tol) if tol > 0 else occurrence > 0)
    lab = labels[iy, ix]
    pairs = np.unique(lab.astype(np.int64) * nimg + img)        # (spot, image) with a peak, each once
    nlit = np.bincount(pairs // nimg, minlength=nb + 1)
    occupancy = nlit / max(nimg, 1)
    weight = np.bincount(lab, weights=P[:, 2], minlength=nb + 1)
    npeaks = np.bincount(lab, minlength=nb + 1)
    w = np.where(weight > 0, weight, 1.)
    center = np.c_[np.bincount(lab, weights=P[:, 0] * P[:, 2], minlength=nb + 1) / w,
                   np.bincount(lab, weights=P[:, 1] * P[:, 2], minlength=nb + 1) / w] - 1.
    center[weight <= 0] = np.c_[np.bincount(lab, weights=P[:, 0], minlength=nb + 1),
                                np.bincount(lab, weights=P[:, 1], minlength=nb + 1)][weight <= 0] \
        / np.maximum(npeaks[weight <= 0], 1)[:, None] - 1.
    allspots = np.arange(1, nb + 1)
    constant = allspots[occupancy[1:] > constant_occupancy]
    candidates = allspots[(nlit[1:] >= min_images) & (occupancy[1:] <= constant_occupancy)]
    rank = np.full(nb + 1, -1)
    rank[candidates] = np.arange(len(candidates))
    keep = rank[pairs // nimg] >= 0
    amaps = np.zeros((len(candidates), nimg), bool)
    amaps[rank[pairs[keep] // nimg], pairs[keep] % nimg] = True
    coherence = np.concatenate([_map_coherence(amaps[s:s + 2000], params['mapdimensions'])
                                for s in range(0, len(candidates), 2000)] or [np.zeros(0)])
    good = coherence > min_coherence
    constant_pixels = np.isin(labels, constant)
    constant_mask = (ndi.binary_dilation(constant_pixels, iterations=constant_margin)
                     if constant_margin > 0 and constant_pixels.any() else constant_pixels)
    spots = {'occurrence': occurrence, 'labels': labels, 'center': center, 'occupancy': occupancy, 'nlit': nlit,
             'intensity': weight / np.maximum(npeaks, 1), 'constant': constant, 'intermittent': candidates[good],
             'flickering': candidates[~good], 'amaps': amaps[good], 'coherence': coherence[good],
             'constant_pixels': constant_pixels, 'constant_mask': constant_mask, 'params': params,
             'imageindices': np.asarray(params['listindices']), 'folder': None if folder is None else str(folder),
             'missing': missing, 'nbpeaks': len(P), 'peaks': P, 'peak_image': img, 'peak_label': lab.astype(np.int32),
             'peak_row': (np.arange(len(P)) - np.repeat(np.cumsum([0] + [len(p) for p in peaklists])[:-1],
                                                         [len(p) for p in peaklists])).astype(np.int32),
             'peakfiles': paths,
             'settings': dict(tol=tol, constant_occupancy=constant_occupancy, min_images=min_images,
                              min_coherence=min_coherence, constant_margin=constant_margin)}
    if verbose:
        print(f'{len(P)} peaks of {nimg} images ({t1 - t0:.1f} s to read) -> {nb} spots ({time.time() - t1:.1f} s): '
              f'{len(constant)} constant (occupancy > {constant_occupancy}, mask {constant_mask.mean() * 100:.1f}% '
              f'of the detector), {good.sum()} intermittent, {(~good).sum()} flickering, '
              f'{nb - len(constant) - len(candidates)} lit at < {min_images} points')
    return spots


def intermittent_roicenters(spots: Dict[str, Any], nbmax: Optional[int] = None, boxsize=(8, 8),
                            avoid_constant: bool = True, order: str = 'intensity') -> List[List[int]]:
    """ROI centers (X, Y) of the intermittent spots of spot_classes(), order: 'intensity' (mean peak intensity,
    brightest first) or 'occupancy' (most often lit first), nbmax first ones. avoid_constant: without the spots whose
    ROI box contains pixels of a constant spot (their map would be the constant spot)"""
    from scipy import ndimage as ndi
    ids = np.asarray(spots['intermittent'])
    if not len(ids):
        return []
    xy = np.rint(spots['center'][ids]).astype(int)
    bx, by = boxsize
    if avoid_constant and spots['constant_pixels'].any():
        near = ndi.maximum_filter(spots['constant_pixels'], size=(2 * by + 1, 2 * bx + 1))
        ny, nx = near.shape
        ok = ~near[np.clip(xy[:, 1], 0, ny - 1), np.clip(xy[:, 0], 0, nx - 1)]
        ids, xy = ids[ok], xy[ok]
    key = spots['intensity'][ids] if order == 'intensity' else spots['occupancy'][ids]
    sel = np.argsort(-key, kind='stable')[:nbmax]
    return [[int(x), int(y)] for x, y in xy[sel]]


def free_roicenters(spots: Dict[str, Any], step, boxsize=(8, 8), clearance: float = 2., xlim=None, ylim=None,
                    around=None, margin: int = 100) -> List[List[int]]:
    """regular grid of ROI centers (see grid_roicenters()) in the regions between the constant spots: ROI boxes
    farther than clearance pixel from the constant_mask of spot_classes()"""
    from scipy import ndimage as ndi
    grid = grid_roicenters(spots['params']['CCDLabel'], step, boxsize, xlim, ylim, around, margin)
    if not grid:
        return []
    dist = ndi.distance_transform_edt(~spots['constant_mask'])
    bx, by = boxsize
    XY = np.asarray(grid)
    ok = dist[XY[:, 1], XY[:, 0]] > np.hypot(bx, by) + clearance
    return [list(map(int, c)) for c in XY[ok]]


def spot_grains(spots: Dict[str, Any], min_jaccard: float = 0.5, min_spots: int = 5,
                max_spots: int = 5000) -> Dict[str, Any]:
    """grains from the intermittent spots of spot_classes() (no ROI counter: quick preview): groups of spots lit at
    the same map points (Jaccard index of the appearance maps, average linkage, as find_grains(method='rois')).
    Returns dict: grains (list of arrays of spot labels, largest group first), maps ((nb grains, nb map points):
    fraction of the spots of the grain lit at each point), matrix (bool per grain: lit at more than half of the map,
    e.g. matrix around particles), label (grain of highest value >= 0.3 at each point, the matrix grains only where
    no other grain, -1: none)"""
    amaps = spots['amaps']
    npts = amaps.shape[1]
    if not len(amaps):
        return {'grains': [], 'maps': np.zeros((0, npts)), 'matrix': np.zeros(0, bool), 'label': np.full(npts, -1)}
    members, _ = _grains_from_rois(amaps.T.astype(np.float32), min_jaccard, min_spots, spots['settings']['min_images'],
                                   0.5, 1.0, max_spots)
    ids = np.asarray(spots['intermittent'])
    grains = [ids[sorted(m)] for m in members]
    maps = np.array([amaps[sorted(m)].mean(axis=0) for m in members]) if members else np.zeros((0, npts))
    label = np.full(npts, -1)
    matrix = (maps >= 0.3).mean(axis=1) > 0.5 if len(maps) else np.zeros(0, bool)
    for sel in (matrix, ~matrix):   # matrix grains first, overwritten by the other grains
        if sel.any():
            sub = np.where(sel[:, None], maps, -1.)
            best = sub.argmax(axis=0)
            lit = sub.max(axis=0) >= 0.3
            label[lit] = best[lit]
    return {'grains': grains, 'maps': maps, 'matrix': matrix, 'label': label}


def show_static(fig, dpi: int = 100):
    """show a figure as a static image in the notebook (as with %matplotlib inline) whatever the backend, and close
    it: for large figures not displayed (blank) by the interactive backend (%matplotlib widget, ipympl) of some
    frontends. No zoom nor mouse hovering"""
    import io
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    try:
        from IPython.display import Image, display
        display(Image(buf.getvalue()))
    except ImportError:
        pass


def _read_cor_lines(path):
    """(header line, data lines, comment lines '#') of a .cor file, data lines in the order of the peak list"""
    with open(path) as f:
        lines = f.readlines()
    data = [l if l.endswith('\n') else l + '\n' for l in lines[1:] if l.strip() and not l.lstrip().startswith('#')]
    comments = [l if l.endswith('\n') else l + '\n' for l in lines[1:] if l.lstrip().startswith('#')]
    return lines[0], data, comments


def _dedicated_folder(outdir: Path, marker: str) -> Path:
    """create outdir, or check that it was written by the same function (marker file), not an other folder"""
    if outdir.is_dir() and any(outdir.iterdir()) and not (outdir / marker).exists():
        raise FileExistsError(f'{outdir} exists and was not written by this function (no {marker}): give another '
                              f'outdir')
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir


def write_purged_corfiles(spots: Dict[str, Any], outdir=None, keep: str = 'nonconstant', blacklist: bool = True,
                          blacklist_step: float = 1.5, verbose: bool = True) -> Dict[str, Any]:
    """.cor files of the map without the peaks of the constant spots of spot_classes() (substrate ...):
    <outdir>/<prefix>purged_<imageindex>.cor (e.g. eiger4m_purged_0130.cor), header, columns and calibration of the
    original .cor files kept. keep: 'nonconstant' (all the peaks but those of the constant spots) or 'intermittent'
    (only the peaks of the intermittent spots: no flickering nor rare spots)
    blacklist: also <outdir>/constant_blacklisted_spots_<dataset>.cor: positions of the constant spots (all the
    positions where they have a peak, merged on a grid of blacklist_step pixel: drifting spots covered), to remove
    them from other peak lists (indexation: blacklist: <this file>, blacklist_tolerance 2 pixel)
    outdir: default <PROCESSED_DATA mirror of the map>/corfiles_intermittent (files of a previous run replaced)
    Returns summary (also <outdir>/purged_summary.json)"""
    import json
    from datetime import datetime
    from LaueTools import map_workflow as MW
    params = spots['params']
    if spots.get('peakfiles') is None:
        raise ValueError('no peak list files in spots: spot_classes() from the files (peaklists=None)')
    if keep not in ('nonconstant', 'intermittent'):
        raise ValueError("keep: 'nonconstant' or 'intermittent'")
    outdir = Path(outdir) if outdir is not None else Path(MW.processed_folder(params['folder'])) / 'corfiles_intermittent'
    marker = 'purged_summary.json'
    _dedicated_folder(outdir, marker)
    for old in list(outdir.glob(f"{params['prefix']}purged_*.cor")) + list(outdir.glob('constant_blacklisted_spots_*.cor')):
        old.unlink()   # previous run
    stamp = datetime.now().strftime('%Y-%m-%d %Hh%M')   # no ':' in the .cor comments
    lab = spots['peak_label']
    keepspot = np.zeros(len(spots['occupancy']), bool)
    if keep == 'intermittent':
        keepspot[np.asarray(spots['intermittent'])] = True
    else:
        keepspot[:] = True
        keepspot[np.asarray(spots['constant'])] = False
    kept = keepspot[lab]
    nbdigits = params.get('nbdigits', 4)
    nfiles, nkept, ntotal, skipped = 0, 0, 0, 0
    calibfile = None
    for i, path in enumerate(spots['peakfiles']):
        if path is None:
            continue
        header, data, comments = _read_cor_lines(path)
        here = spots['peak_image'] == i
        if len(data) != here.sum():   # file changed since spot_classes()
            skipped += 1
            continue
        calibfile = calibfile or path
        rows = np.sort(spots['peak_row'][here & kept])
        imageindex = int(spots['imageindices'][i])
        out = outdir / f"{params['prefix']}purged_{imageindex:0{nbdigits}d}.cor"
        with open(out, 'w') as f:
            f.write(header)
            f.writelines(data[r] for r in rows)
            f.write(f"# purged peak list ({keep} spots, without the {len(spots['constant'])} constant spots of the "
                    f"map, LaueTools grainimaging.write_purged_corfiles, {stamp}), {len(rows)} of the {len(data)} "
                    f"peaks of {path}\n")
            f.writelines(comments)
        nfiles, nkept, ntotal = nfiles + 1, nkept + len(rows), ntotal + len(data)
    summary = {'source_folder': spots.get('folder'), 'outdir': str(outdir), 'date': stamp, 'keep': keep,
               'nbfiles': nfiles, 'nbpeaks_kept': int(nkept), 'nbpeaks_total': int(ntotal),
               'nbconstant_spots': int(len(spots['constant'])), 'spot_settings': spots['settings'],
               'skipped_changed_files': skipped}
    if blacklist and calibfile is not None and len(spots['constant']):
        path, nbpos = _write_constant_blacklist(spots, outdir, calibfile, blacklist_step, stamp)
        summary['blacklist'], summary['nbblacklisted'] = str(path), int(nbpos)
    with open(outdir / marker, 'w') as f:
        json.dump(summary, f, indent=1)
    if verbose:
        print(f"{nfiles} purged .cor files ({keep}: {nkept} of {ntotal} peaks kept, "
              f"{len(spots['constant'])} constant spots removed) in {outdir}"
              + (f', {skipped} files changed since spot_classes() skipped' if skipped else ''))
        if 'blacklist' in summary:
            print(f"blacklist of the constant spots: {summary['blacklist']} ({summary['nbblacklisted']} positions)")
    return summary


def _write_constant_blacklist(spots: Dict[str, Any], outdir: Path, calibfile, step: float, stamp: str):
    """(path, nb of positions) of the .cor file of the positions of the constant spots (all the positions of their peaks merged on a grid of step
    pixel), columns 2theta chi X Y I (X, Y from 1 as in the .cor files), calibration of calibfile"""
    from LaueTools import LaueGeometry as LaueGeo
    P, lab = spots['peaks'], spots['peak_label']
    isc = np.isin(lab, np.asarray(spots['constant']))
    xy, inten, sl = P[isc, :2], P[isc, 2], lab[isc]
    cell = np.rint(xy / step).astype(np.int64)
    key = (cell[:, 0] * 100003 + cell[:, 1]) * (len(spots['occupancy']) + 1) + sl   # grid cell and spot
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    pos = np.c_[np.bincount(inv, xy[:, 0]), np.bincount(inv, xy[:, 1])] / counts[:, None]
    imean = np.bincount(inv, inten) / counts
    order = np.argsort(-imean, kind='stable')
    pos, imean = pos[order], imean[order]
    calib = detector_calibration(calibfile)
    tth, chi = LaueGeo.calc_uflab(pos[:, 0], pos[:, 1], calib['CCDCalibParameters'], pixelsize=calib['pixelsize'],
                                  kf_direction=calib.get('kf_direction', 'Z>0'))
    _, _, comments = _read_cor_lines(calibfile)
    calib_lines = comments[next((k for k, c in enumerate(comments) if 'Calibration parameters' in c), len(comments)):]
    params = spots['params']
    out = outdir / f"constant_blacklisted_spots_{params.get('dataset') or Path(params['folder']).name}.cor"
    with open(out, 'w') as f:
        f.write('2theta chi X Y I\n')
        for t, c, (x, y), i in zip(np.atleast_1d(tth), np.atleast_1d(chi), pos, imean):
            f.write(f'{t:.5f}   {c:.5f}   {x:.2f}   {y:.2f}   {i:.2f}\n')
        f.write(f"# constant spots of the map (occupancy > {spots['settings']['constant_occupancy']}), "
                f"{len(spots['constant'])} spots, {len(pos)} positions (peaks merged on a grid of {step} pixel), "
                f"LaueTools grainimaging.write_purged_corfiles, {stamp}, from the peak lists of {spots.get('folder')}\n")
        f.writelines(calib_lines)
    return out, len(pos)


def grain_corfiles_folder(params: Dict[str, Any], name: str = 'corfiles_spotgrains') -> Path:
    """dedicated folder of the .cor files of the grains of spot_grains(): <PROCESSED_DATA mirror of the map>/<name>"""
    from LaueTools import map_workflow as MW
    return Path(MW.processed_folder(params['folder'])) / name


def write_grain_corfiles(spots: Dict[str, Any], grains: Dict[str, Any], outdir=None, min_peaks: int = 6,
                         include_matrix: bool = True, grainindices=None, verbose: bool = True) -> Dict[str, Any]:
    """.cor files with only the peaks of each grain of spot_grains() (peaks of the spots of the grain), to index the
    grains separately: <outdir>/grain_<k>/<name of the .cor file of the image>, one file for each image where the
    grain has at least min_peaks peaks. Header, columns (2theta, chi, X, Y, I ...) and calibration of the original
    .cor files of the map are kept (rows of the grain peaks only)
    outdir: default grain_corfiles_folder(params) (dedicated subfolder of PROCESSED_DATA, its grain_* subfolders of a
      previous run are replaced). grainindices: grains to write (default: all; matrix grains if include_matrix)
    Returns summary (also written as <outdir>/spotgrains_summary.json): per grain: nb spots, spot centers, files"""
    import json
    import shutil
    from datetime import datetime
    if spots.get('peakfiles') is None:
        raise ValueError('no peak list files in spots: spot_classes() from the files (peaklists=None)')
    outdir = Path(outdir) if outdir is not None else grain_corfiles_folder(spots['params'])
    marker = outdir / 'spotgrains_summary.json'
    if outdir.is_dir() and any(outdir.iterdir()) and not marker.exists():
        raise FileExistsError(f'{outdir} exists and was not written by write_grain_corfiles(): give another outdir')
    outdir.mkdir(parents=True, exist_ok=True)
    for old in outdir.glob('grain_*'):   # previous run
        if old.is_dir():
            shutil.rmtree(old)
    matrix = np.asarray(grains.get('matrix', np.zeros(len(grains['grains']), bool)))
    todo = [k for k in (range(len(grains['grains'])) if grainindices is None else grainindices)
            if include_matrix or not matrix[k]]
    label_grain = np.full(len(spots['occupancy']), -1)   # grain of each spot (the grains are disjoint)
    for k in todo:
        label_grain[np.asarray(grains['grains'][k])] = k
    pgrain = label_grain[spots['peak_label']]
    sel = pgrain >= 0
    pimg, prow, pgr = spots['peak_image'][sel], spots['peak_row'][sel], pgrain[sel]
    nimg = len(spots['peakfiles'])
    counts = np.zeros((len(grains['grains']), nimg), int)
    np.add.at(counts, (pgr, pimg), 1)
    write = counts >= min_peaks                                # (grain, image) files to write
    stamp = datetime.now().strftime('%Y-%m-%d %Hh%M')   # no ':' in the .cor comments
    files = {k: [] for k in todo}
    skipped = 0
    for i in np.flatnonzero(write.any(axis=0)):
        path = spots['peakfiles'][i]
        with open(path) as f:
            lines = f.readlines()
        header = lines[0]
        data = [l for l in lines[1:] if l.strip() and not l.lstrip().startswith('#')]
        comments = [l for l in lines[1:] if l.lstrip().startswith('#')]
        if len(data) != np.sum(spots['peak_image'] == i):   # file changed since spot_classes()
            skipped += 1
            continue
        here = pimg == i
        for k in np.flatnonzero(write[:, i]):
            rows = np.sort(prow[here & (pgr == k)])
            folder = outdir / f'grain_{k:03d}'
            folder.mkdir(exist_ok=True)
            out = folder / Path(path).name
            with open(out, 'w') as f:
                f.write(header)
                f.writelines(data[r] if data[r].endswith('\n') else data[r] + '\n' for r in rows)
                # note before the original comments (calibration block read as 'key : value' lines up to the end)
                f.write(f'# peaks of grain {k} only (spot_grains of the map, LaueTools grainimaging.'
                        f'write_grain_corfiles, {stamp}), {len(rows)} of the {len(data)} peaks of {path}\n')
                f.writelines(c if c.endswith('\n') else c + '\n' for c in comments)
            files[int(k)].append({'imageindex': int(spots['imageindices'][i]), 'nbpeaks': int(len(rows)),
                                  'file': str(out)})
    summary = {'source_folder': spots.get('folder'), 'outdir': str(outdir), 'date': stamp, 'min_peaks': min_peaks,
               'spot_settings': spots['settings'],
               'grains': {f'grain_{k:03d}': {'nbspots': int(len(grains['grains'][k])), 'matrix': bool(matrix[k]),
                                             'spot_centers': [[round(float(x), 2), round(float(y), 2)] for x, y in
                                                              spots['center'][np.asarray(grains['grains'][k])]],
                                             'nbfiles': len(files[k]), 'files': files[k]} for k in todo}}
    with open(marker, 'w') as f:
        json.dump(summary, f, indent=1)
    if verbose:
        nfiles = sum(len(v) for v in files.values())
        print(f"{nfiles} .cor files of {sum(1 for v in files.values() if v)} grains (>= {min_peaks} peaks of the grain "
              f"in the image) written in {outdir}/grain_<k>/" + (f', {skipped} files changed since spot_classes() '
                                                                  f'skipped' if skipped else ''))
        for k in todo:
            if files[k]:
                best = max(files[k], key=lambda d: d['nbpeaks'])
                print(f"  grain_{k:03d}: {len(grains['grains'][k])} spots, {len(files[k])} files, max "
                      f"{best['nbpeaks']} peaks (image {best['imageindex']})" + (' [matrix]' if matrix[k] else ''))
    return summary


def _figure_png(fig, dpi: int = 100) -> bytes:
    """PNG image (bytes) of a figure"""
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    return buf.getvalue()


def _can_be_live(fig) -> bool:
    """True if the figure can be interactive in the notebook (canvas is an ipympl widget: %matplotlib widget)"""
    try:
        import ipywidgets as widgets
        return isinstance(fig.canvas, widgets.DOMWidget)
    except ImportError:
        return False


class FigureToggle:
    """figure in the notebook with a checkbox LIVE: interactive figure (zoom, pan, mouse hovering; %matplotlib widget,
    ipympl) or static image (as %matplotlib inline: lighter for the frontend, always displayed). The zoom of the live
    figure is kept in the static image. With a non interactive backend (inline): static image only"""

    def __init__(self, fig, live: bool = False, dpi: int = 100):
        self.fig, self.dpi = fig, dpi
        try:
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError:
            show_static(fig, dpi)
            return
        if not _can_be_live(fig):
            show_static(fig, dpi)
            return
        fig.canvas.header_visible = False
        self.w_live = widgets.Checkbox(value=bool(live), description='LIVE (zoom, pan, mouse hovering)', indent=False)
        self.w_redraw = widgets.Button(description='redraw', tooltip='LIVE figure blank: draw it again',
                                       layout=widgets.Layout(width='80px'))
        self.w_msg = widgets.HTML()
        self.w_out = widgets.Output()
        self.w_live.observe(lambda change: self.render(), names='value')
        self.w_redraw.on_click(lambda _: self.redraw())
        sliders = []   # marker sizes (fig._size_controls: [(label, collections, value)], e.g. plot_spot_classes())
        for label, collections, value in getattr(fig, '_size_controls', []):
            w = widgets.FloatSlider(value=value, min=0.5, max=60, step=0.5, description=label,
                                    continuous_update=False, style={'description_width': '160px'},
                                    layout=widgets.Layout(width='420px'))
            w.observe(lambda change, cs=collections: self.set_sizes(cs, change['new']), names='value')
            sliders.append(w)
        display(widgets.VBox([widgets.HBox([self.w_live, self.w_redraw, *sliders, self.w_msg]), self.w_out]))
        self.render()

    def set_sizes(self, collections, size: float):
        """marker size (points^2) of scatter collections, figure updated"""
        for c in collections:
            c.set_sizes([float(size)])
        if self.w_live.value:
            self.fig.canvas.draw_idle()
        else:
            self.render()

    def redraw(self):
        """LIVE: full redraw of the interactive figure (as done by the browsers after their display)"""
        if self.w_live.value:
            self.fig.canvas._force_full = True
            self.fig.canvas.draw_idle()

    def render(self):
        """show the figure: interactive (LIVE) or as a static PNG image in the notebook"""
        import matplotlib.pyplot as plt
        from IPython.display import Image, display
        live = self.w_live.value
        if live and not plt.fignum_exists(self.fig.number):   # closed since (plt.close('all') of another cell)
            self.w_msg.value = ("<span style='color:red'>figure closed (plt.close('all') of another cell): run "
                                "this cell again for LIVE</span>")
            live = False
        else:
            self.w_msg.value = ''
        with self.w_out:
            self.w_out.clear_output(wait=True)
            display(self.fig.canvas if live else Image(_figure_png(self.fig, self.dpi)))
        if live:
            self.redraw()


class SpotGrainBrowser:
    """browser of the grains of spot_grains() (STEP 2b: groups of intermittent spots of the peak lists of the map):
    - left: map of the grain (fraction of its spots with a peak at each map point); white +: map point of the Laue
      pattern shown. LIVE: click on a map point: its Laue pattern
    - middle: detector (X, Y pixel, Y downwards as in the images): Laue pattern (checkbox), spots of the grain (red
      circles, numbered), peaks of the .cor file of the image (green +), other intermittent spots (blue dots, size:
      slider), constant spots (transparent yellow squares with a black cross). Gnomonic projection: all the spots
      small (constant light blue, intermittent grey), spots of the grain red circles. Zoom (LIVE: toolbar; or boxes X, Y, half size): kept when the grain or the image changes;
      contrast from the percentiles of the zoomed region (small zoom: up to its max, peak shapes), log intensity.
      Laue pattern off (default): only the spots of the grains and the peaks of the .cor files (fast); on: image
      read (last cache_size images kept), drawn binned by 3 (max) for a wide view and at full resolution for a zoom
    - right: gnomonic projection of the same spots (the spots of a grain lie on lines: zone axes), calibration of
      calibfile (.det, or .cor file), default: header of a .cor file of the map
    - grain: slider, previous / next; image: index box, 'most lit' (map point where the grain is most lit)
    - LIVE checkbox: interactive figure (%matplotlib widget: toolbar zoom, pan, clicks, mouse hovering), else static
      image (lighter, always displayed by the frontend)
    Without widgets: show(k), show_image(imageindex), zoom(X, Y, halfsize), full_detector(), roicenters(k)"""

    def __init__(self, spots: Dict[str, Any], grains: Dict[str, Any], grain: int = 0, show_image: bool = False,
                 live: bool = False, calibfile: Optional[Union[str, Path]] = None, max_labels: int = 40,
                 figsize=(15, 5.4), dpi: int = 90, percentiles=(1, 99.9), log: bool = False,
                 intermittent_size: float = 6., intermittent_color='tab:blue'):
        import matplotlib.pyplot as plt
        from LaueTools.scripts import roicountersplot as RCP
        if not len(grains['grains']):
            raise ValueError('no grain: change the settings of spot_grains() (min_spots, min_jaccard)')
        self.spots, self.grains, self.params = spots, grains, spots['params']
        self.display = RCP.MapDisplay(spots)
        self.with_image, self.max_labels, self.dpi, self.percentiles = show_image, max_labels, dpi, percentiles
        self.log = bool(log)
        self.inter_size, self.inter_color = float(intermittent_size), intermittent_color
        self.intergno = None
        self.grain, self.imageindex, self._image = None, None, (None, None)
        self._busy, self._shown_live, self._in_limits = False, False, False
        from collections import OrderedDict
        self._cache = OrderedDict()   # image index: (image, image binned by self.bin (max)), last ones
        self.bin, self.cache_size, self.full_res_span = 3, 8, 800
        self.const = np.asarray(spots['constant'])
        self.inter = np.asarray(spots['intermittent'])
        center = spots['center']
        if calibfile is None and spots.get('folder'):
            calibfile = next(iter(sorted(Path(spots['folder']).glob(f"{self.params['prefix']}*.cor"))), None)
        self.calibfile = calibfile
        self.gnomonic = None   # gnomonic coordinates of all the spots (nb spots + 1, 2), nan: not computed
        if calibfile is not None:
            try:
                ids = np.concatenate([self.const, self.inter])
                self.gnomonic = np.full((len(center), 2), np.nan)
                self.gnomonic[ids] = gnomonic_coordinates(center[ids], calibfile)
            except Exception as err:
                GT.printyellow(f'no gnomonic projection (calibration of {calibfile}): {err}')
                self.gnomonic = None
        else:
            GT.printyellow('no gnomonic projection: no .cor file in the folder of the peak lists, give calibfile')
        ncols = 3 if self.gnomonic is not None else 2
        with plt.ioff():
            self.fig, axes = plt.subplots(1, ncols, figsize=figsize if ncols == 3 else (figsize[0] * 0.7, figsize[1]),
                                          gridspec_kw={'width_ratios': [1, 1.25, 1.25][:ncols]})
        self.axmap, self.axdet = axes[0], axes[1]
        self.axgno = axes[2] if ncols == 3 else None
        # map of the grain
        self.immap = self.axmap.imshow(self.display.data(self.grains['maps'][0]), origin='lower', cmap='magma',
                                       vmin=0, vmax=1, interpolation='nearest')
        self.fig.colorbar(self.immap, ax=self.axmap, fraction=0.05, pad=0.02, label='fraction of its spots lit')
        self.mark, = self.axmap.plot([], [], '+', color='w', ms=12, mew=2)
        self.axmap.set_xlabel(self.display.xlabel, fontsize=8)
        self.axmap.set_ylabel(self.display.ylabel, fontsize=8)
        self.axmap.format_coord = self.display.format_coord_function(lambda: self.grains['maps'][self.grain])
        # detector
        ny, nx = spots['labels'].shape
        self.detsize = (nx, ny)
        self.imdet = self.axdet.imshow(np.zeros((ny, nx), np.float32), cmap='gray_r', interpolation='nearest',
                                       extent=(-0.5, nx - 0.5, ny - 0.5, -0.5))
        const_sq, const_cross = self._constant_markers(self.axdet, center[self.const])
        self.interdet = self.axdet.scatter(*center[self.inter].T, s=self.inter_size, c=self.inter_color, alpha=0.7,
                                           lw=0)
        self.peakmarks = self.axdet.scatter(np.zeros(0), np.zeros(0), marker='+', s=40, c='tab:green', lw=0.8,
                                            label='peaks of the image')
        self.gdet = self.axdet.scatter(np.zeros(0), np.zeros(0), s=60, facecolor='none', edgecolor='red', lw=1.3,
                                       label='grain')
        self.texts = []
        self.axdet.set_xlim(-0.5, nx - 0.5)
        self.axdet.set_ylim(ny - 0.5, -0.5)
        self.axdet.set_aspect('equal')
        self.axdet.set_xlabel('X (pixel)', fontsize=8)
        self.axdet.set_ylabel('Y (pixel)', fontsize=8)
        from matplotlib.legend_handler import HandlerTuple
        self.axdet.legend([(const_sq, const_cross), self.interdet, self.peakmarks, self.gdet],
                          ['constant', 'intermittent', 'peaks of the image', 'grain'],
                          handler_map={tuple: HandlerTuple(ndivide=None)}, loc='lower left', fontsize=7,
                          framealpha=0.7)
        # gnomonic projection
        if self.axgno is not None:
            G = self.gnomonic
            # first presentation kept for the gnomonic projection: all spots small and pale, grain: red circles
            self.axgno.scatter(*G[self.const].T, s=4, c='tab:cyan', alpha=0.5, lw=0)
            self.axgno.scatter(*G[self.inter].T, s=3, c='0.6', alpha=0.6, lw=0)
            self.ggno = self.axgno.scatter(np.zeros(0), np.zeros(0), s=60, facecolor='none', edgecolor='red', lw=1.3)
            self.axgno.set_aspect('equal')
            self.axgno.set_xlabel('gnomonic X', fontsize=8)
            self.axgno.set_ylabel('gnomonic Y', fontsize=8)
            self.axgno.set_title(f'gnomonic projection ({Path(self.calibfile).name})', fontsize=10)
        self.fig.tight_layout()
        self.axdet.callbacks.connect('xlim_changed', lambda ax: self._on_limits())
        self.axdet.callbacks.connect('ylim_changed', lambda ax: self._on_limits())
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.can_live = _can_be_live(self.fig)
        try:
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError:
            widgets = None
        self.interactive = widgets is not None
        if self.interactive:
            if self.can_live:
                self.fig.canvas.header_visible = False
            n = len(grains['grains'])
            indices = self.display.imageindices
            lay = widgets.Layout
            self.w_grain = widgets.IntSlider(value=grain, min=0, max=n - 1, description='grain',
                                             continuous_update=False, layout=lay(width='40%'))
            self.w_prev = widgets.Button(description='◀', layout=lay(width='40px'))
            self.w_next = widgets.Button(description='▶', layout=lay(width='40px'))
            self.w_image = widgets.Checkbox(value=show_image, description='Laue pattern', indent=False,
                                            layout=lay(width='120px'))
            self.w_live = widgets.Checkbox(value=bool(live) and self.can_live, disabled=not self.can_live,
                                           description='LIVE (toolbar zoom, clicks, hovering)', indent=False,
                                           tooltip='needs %matplotlib widget' if not self.can_live else '')
            self.w_index = widgets.BoundedIntText(value=int(indices[0]), min=int(indices.min()),
                                                  max=int(indices.max()), description='image',
                                                  layout=lay(width='170px'))
            self.w_best = widgets.Button(description='most lit', tooltip='map point where the grain is most lit',
                                         layout=lay(width='80px'))
            dstyle = {'description_width': '50px'}
            self.w_zx = widgets.BoundedIntText(value=nx // 2, min=0, max=nx - 1, description='zoom X',
                                               style=dstyle, layout=lay(width='140px'))
            self.w_zy = widgets.BoundedIntText(value=ny // 2, min=0, max=ny - 1, description='zoom Y',
                                               style=dstyle, layout=lay(width='140px'))
            self.w_zhalf = widgets.BoundedIntText(value=25, min=3, max=max(nx, ny), description='half size',
                                                  layout=lay(width='160px'))
            self.w_zoom = widgets.Button(description='zoom', layout=lay(width='60px'))
            self.w_spot = widgets.BoundedIntText(value=0, min=0, max=10000, description='on spot',
                                                 tooltip='zoom on the spot of this number of the grain',
                                                 layout=lay(width='140px'))
            self.w_onspot = widgets.Button(description='zoom on spot', layout=lay(width='100px'))
            self.w_full = widgets.Button(description='full detector', layout=lay(width='100px'))
            self.w_log = widgets.Checkbox(value=self.log, description='log intensity', indent=False,
                                          layout=lay(width='110px'))
            self.w_isize = widgets.FloatSlider(value=self.inter_size, min=0.5, max=60, step=0.5,
                                               description='intermittent marker size', continuous_update=False,
                                               style={'description_width': '160px'}, layout=lay(width='420px'))
            self.w_out = widgets.Output()
            self.w_info = widgets.HTML()
            self.w_isize.observe(lambda change: self.set_intermittent_size(change['new']), names='value')
            self.w_grain.observe(lambda change: self.show(change['new']), names='value')
            self.w_prev.on_click(lambda _: setattr(self.w_grain, 'value', max(self.w_grain.value - 1, 0)))
            self.w_next.on_click(lambda _: setattr(self.w_grain, 'value', min(self.w_grain.value + 1, n - 1)))
            self.w_image.observe(lambda change: self._set_image(change['new']), names='value')
            self.w_live.observe(lambda change: self._set_live(), names='value')
            self.w_index.observe(lambda change: None if self._busy else self.show_image(change['new']), names='value')
            self.w_best.on_click(lambda _: self.show_image(self._best_image()))
            self.w_zoom.on_click(lambda _: self.zoom(self.w_zx.value, self.w_zy.value, self.w_zhalf.value))
            self.w_onspot.on_click(lambda _: self.zoom_on_spot(self.w_spot.value, self.w_zhalf.value))
            self.w_full.on_click(lambda _: self.full_detector())
            self.w_log.observe(lambda change: self.set_log(change['new']), names='value')
            display(widgets.VBox([widgets.HBox([self.w_prev, self.w_grain, self.w_next, self.w_image, self.w_live]),
                                  widgets.HBox([self.w_index, self.w_best, self.w_zx, self.w_zy, self.w_zhalf,
                                                self.w_zoom]),
                                  widgets.HBox([self.w_spot, self.w_onspot, self.w_full, self.w_log, self.w_isize]),
                                  self.w_out, self.w_info]))
        self.show(grain)

    # ------------------------------------------------------------------ display
    @property
    def live(self) -> bool:
        """True if the figure is interactive (LIVE checkbox, ipympl backend, figure still open)"""
        if not (self.interactive and self.can_live and self.w_live.value):
            return False
        import matplotlib.pyplot as plt
        if not plt.fignum_exists(self.fig.number):   # closed since (plt.close('all') of another cell)
            self.w_info.value = ("<span style='color:red'>figure closed (plt.close('all') of another cell): static "
                                 "image; run the cell of the browser again for LIVE</span>")
            return False
        return True

    def render(self):
        """update the figure in the notebook: LIVE: redraw of the interactive figure, else new static image"""
        if not self.interactive:
            show_static_keep(self.fig, self.dpi)
            return
        if self.live:
            if not self._shown_live:
                from IPython.display import display
                with self.w_out:
                    self.w_out.clear_output(wait=True)
                    display(self.fig.canvas)
                self._shown_live = True
            self.fig.canvas.draw_idle()
        else:
            from IPython.display import Image, display
            self._shown_live = False
            with self.w_out:
                self.w_out.clear_output(wait=True)
                display(Image(_figure_png(self.fig, self.dpi)))

    def _set_live(self):
        self._shown_live = False
        self.render()

    def _set_image(self, flag: bool):
        self.with_image = bool(flag)
        self.show_image(self.imageindex)

    def _on_click(self, event):
        toolbar = getattr(self.fig.canvas, 'toolbar', None)
        if event.button != 1 or (toolbar is not None and getattr(toolbar, 'mode', '') != ''):
            return
        if event.inaxes is self.axmap:
            imageindex = self.display.imageindex(event.xdata, event.ydata)
            if imageindex is not None:
                self.show_image(imageindex)
        elif event.inaxes is self.axdet and self.interactive:   # zoom center for the zoom button
            self.w_zx.value, self.w_zy.value = int(round(event.xdata)), int(round(event.ydata))

    def _load(self, imageindex: int):
        """(image, image binned by self.bin keeping the max of each block) of an image of the map, cached"""
        if imageindex in self._cache:
            self._cache.move_to_end(imageindex)
            return self._cache[imageindex]
        image = np.asarray(read_image(self.params, imageindex), np.float32)
        b = self.bin
        ny, nx = image.shape
        padded = np.full((-(-ny // b) * b, -(-nx // b) * b), image.min(), np.float32)
        padded[:ny, :nx] = image
        binned = padded.reshape(padded.shape[0] // b, b, padded.shape[1] // b, b).max(axis=(1, 3))
        self._cache[imageindex] = (image, binned)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return image, binned

    def _update_imdata(self):
        """Laue pattern drawn: binned image for a wide view, visible region at full resolution for a zoom (fast
        redraws); the axes limits are kept"""
        image = self._image[1]
        if image is None or not self.imdet.get_visible():
            return
        xlim, ylim = self.axdet.get_xlim(), self.axdet.get_ylim()
        x0, x1 = sorted(xlim)
        y0, y1 = sorted(ylim)
        ny, nx = image.shape
        if max(x1 - x0, y1 - y0) > self.full_res_span:
            binned = self._cache[self._image[0]][1] if self._image[0] in self._cache else image
            b = self.bin if binned is not image else 1
            data, extent = binned, (-0.5, binned.shape[1] * b - 0.5, binned.shape[0] * b - 0.5, -0.5)
        else:
            m = 0.25 * max(x1 - x0, y1 - y0)
            xa, xb = max(int(x0 - m), 0), min(int(x1 + m) + 2, nx)
            ya, yb = max(int(y0 - m), 0), min(int(y1 + m) + 2, ny)
            data, extent = image[ya:yb, xa:xb], (xa - 0.5, xb - 0.5, yb - 0.5, ya - 0.5)
        self.imdet.set_data(data)
        self.imdet.set_extent(extent)
        self.axdet.set_xlim(xlim, emit=False)
        self.axdet.set_ylim(ylim, emit=False)

    def _on_limits(self):
        """zoom changed (toolbar, zoom boxes): image data of the region, contrast"""
        if self._in_limits:
            return
        self._in_limits = True
        try:
            self._update_imdata()
            self._autocontrast()
        finally:
            self._in_limits = False

    def _autocontrast(self):
        """contrast of the Laue pattern from the percentiles of the region shown (zoom)"""
        image = self._image[1]
        if image is None or not self.imdet.get_visible():
            return
        x0, x1 = sorted(self.axdet.get_xlim())
        y0, y1 = sorted(self.axdet.get_ylim())
        ny, nx = image.shape
        region = image[max(int(y0 + 0.5), 0):min(int(y1 + 0.5) + 1, ny), max(int(x0 + 0.5), 0):min(int(x1 + 0.5) + 1, nx)]
        if region.size < 4:
            return
        from matplotlib.colors import LogNorm, Normalize
        top = self.percentiles[1] if region.size > 300 * 300 else 100.   # zoom: up to the max (peak shape)
        lo, hi = (float(v) for v in np.percentile(region, (self.percentiles[0], top)))
        if self.log:
            lo = max(lo, 1.)
            self.imdet.set_norm(LogNorm(vmin=lo, vmax=max(hi, lo * 1.5)))
        else:
            self.imdet.set_norm(Normalize(vmin=lo, vmax=max(hi, lo + 1)))

    def _best_image(self, k: Optional[int] = None) -> int:
        gmap = self.grains['maps'][self.grain if k is None else int(k)]
        return int(self.display.imageindices[int(np.argmax(gmap))])

    # ------------------------------------------------------------------ actions
    def roicenters(self, k: Optional[int] = None) -> List[List[int]]:
        """ROI centers (X, Y) of the spots of grain k (default: grain shown)"""
        g = self.grains['grains'][self.grain if k is None else int(k)]
        return [[int(x), int(y)] for x, y in np.rint(self.spots['center'][g]).astype(int)]

    def zoom(self, x: float, y: float, halfsize: float = 25):
        """zoom of the detector on (X, Y) +- halfsize pixel (kept when the grain or the image changes)"""
        self.axdet.set_xlim(x - halfsize - 0.5, x + halfsize + 0.5)
        self.axdet.set_ylim(y + halfsize + 0.5, y - halfsize - 0.5)
        self.render()

    def zoom_on_spot(self, i: int, halfsize: float = 25):
        """zoom on the spot number i (numbers of the figure) of the grain shown"""
        g = self.grains['grains'][self.grain]
        if not 0 <= int(i) < len(g):
            if self.interactive:
                self.w_info.value = f"<span style='color:red'>no spot {i}: grain {self.grain} has {len(g)} spots</span>"
            return
        x, y = self.spots['center'][g[int(i)]]
        self.zoom(x, y, halfsize)

    @staticmethod
    def _constant_markers(ax, xy, size: float = 30.):
        """constant spots: transparent yellow squares with a black cross. Returns (squares, crosses)"""
        squares = ax.scatter(*np.asarray(xy).T, s=size, marker='s', facecolor=(1., 0.85, 0., 0.35),
                             edgecolor=(0.75, 0.6, 0., 0.8), lw=0.5)
        crosses = ax.scatter(*np.asarray(xy).T, s=size * 0.6, marker='+', c='k', lw=0.6)
        return squares, crosses

    def set_intermittent_size(self, size: float):
        """size (points^2) of the markers of the intermittent spots on the detector"""
        self.inter_size = float(size)
        for sc in (self.interdet, self.intergno):
            if sc is not None:
                sc.set_sizes([self.inter_size])
        self.render()

    def set_log(self, flag: bool):
        """log scale of the intensity of the Laue pattern"""
        self.log = bool(flag)
        self._autocontrast()
        self.render()

    def full_detector(self):
        """zoom out the detector view to the whole detector"""
        nx, ny = self.detsize
        self.axdet.set_xlim(-0.5, nx - 0.5)
        self.axdet.set_ylim(ny - 0.5, -0.5)
        self.render()

    def show(self, k: int, imageindex: Optional[int] = None):
        """grain k: map, its spots on the detector and in gnomonic projection (zoom kept), Laue pattern of imageindex
        (default: map point where the grain is most lit)"""
        self.grain = int(k)
        g = np.asarray(self.grains['grains'][self.grain])
        gmap = self.grains['maps'][self.grain]
        self.immap.set_data(self.display.data(gmap))
        matrix = bool(self.grains.get('matrix', np.zeros(len(self.grains['grains']), bool))[self.grain])
        self.axmap.set_title(f"grain {self.grain}{' (matrix)' if matrix else ''}: {len(g)} spots, "
                             f"{int((gmap >= 0.3).sum())} points", fontsize=10)
        center = self.spots['center'][g]
        self.gdet.set_offsets(center)
        for t in self.texts:
            t.remove()
        self.texts = []
        labels = len(g) <= self.max_labels
        if labels:
            self.texts += [self.axdet.annotate(str(i), (x, y), xytext=(4, 4), textcoords='offset points', fontsize=7,
                                               color='red', clip_on=True) for i, (x, y) in enumerate(center)]
        if self.axgno is not None:
            G = self.gnomonic[g]
            self.ggno.set_offsets(G)
            if labels:
                self.texts += [self.axgno.annotate(str(i), (x, y), xytext=(4, 4), textcoords='offset points',
                                                   fontsize=7, color='red', clip_on=True) for i, (x, y) in enumerate(G)]
        if self.interactive:
            self.w_spot.max = max(len(g) - 1, 0)
        self.show_image(self._best_image() if imageindex is None else imageindex)

    def show_image(self, imageindex: int):
        """Laue pattern of an image of the map (if shown), peaks of its .cor file, with the current grain (zoom kept)"""
        self.imageindex = int(imageindex)
        pos = np.flatnonzero(self.display.imageindices == self.imageindex)
        k = int(pos[0]) if len(pos) else None
        title = f'image {self.imageindex}'
        if self.with_image:
            if self._image[0] != self.imageindex:
                try:
                    self._image = (self.imageindex, self._load(self.imageindex)[0])
                except (OSError, ValueError, IndexError) as err:
                    self._image = (None, None)
                    title = f'image {self.imageindex}: {err}'
            self.imdet.set_visible(self._image[1] is not None)
            self._on_limits()
        else:
            self.imdet.set_visible(False)
        if k is not None:
            dimfast = self.display.mapdimensions[0]
            ifast, islow = k % dimfast, k // dimfast
            self.mark.set_data(*(([islow], [ifast]) if self.display.transposed else ([ifast], [islow])))
            peaks = self.spots.get('peaks')
            self.peakmarks.set_offsets(peaks[self.spots['peak_image'] == k, :2] - 1. if peaks is not None
                                       else np.zeros((0, 2)))
            value = f", {self.grains['maps'][self.grain][k]:.2f} of its spots"
        else:
            self.mark.set_data([], [])
            self.peakmarks.set_offsets(np.zeros((0, 2)))
            value = ''
        best = ' (most lit)' if self.imageindex == self._best_image() else ''
        self.axdet.set_title(f'{title}{best}{value}: grain {self.grain} (red)', fontsize=10)
        if self.interactive:
            self._busy = True
            try:
                self.w_index.value = self.imageindex
            finally:
                self._busy = False
            g = self.grains['grains'][self.grain]
            gmap = self.grains['maps'][self.grain]
            occ = self.spots['occupancy'][g]
            self.w_info.value = (f"<b>grain {self.grain}</b> / {len(self.grains['grains'])}: <b>{len(g)} spots</b>, "
                                 f"lit (>= 30% of its spots) at {int((gmap >= 0.3).sum())} / {len(gmap)} map points, "
                                 f"most lit at image {self._best_image()}; occupancy of its spots {occ.min():.2f} - "
                                 f"{occ.max():.2f}. Image shown: {self.imageindex}<br>ROI centers of its spots "
                                 f"(numbers of the figure), e.g. for MOSAIC_ROIS:<br>"
                                 f"<code style='user-select: all'>{self.roicenters()}</code>")
        self.render()


def show_static_keep(fig, dpi: int = 100):
    """show a figure as a static image in the notebook without closing it (see show_static())"""
    try:
        from IPython.display import Image, display
        display(Image(_figure_png(fig, dpi)))
    except ImportError:
        pass


def plot_spot_classes(spots: Dict[str, Any], grains: Optional[Dict[str, Any]] = None, rois=None, free=None,
                      boxsize=(8, 8), nbgrains: int = 12, figsize=(14, 5.5), enlarge: int = 7, bin: int = 2,
                      spot_style: str = 'markers', intermittent_size: float = 6., intermittent_color='tab:blue'):
    """figure (not displayed: plt.show(), show_static() or FigureToggle(fig)) of the spots of spot_classes().
    Left: detector, spot_style 'markers' (as SpotGrainBrowser): constant spots as transparent yellow squares with a
    black cross, intermittent spots as dots (intermittent_size, intermittent_color; slider of FigureToggle); or
    'occupancy': spots colored by their occupancy (fraction of the map points where lit; enlarged by enlarge pixel,
    binned by bin pixels: lighter interactive figure), constant mask (blue contour). Spots of the grains (squares of
    the color of their grain), rois (e.g. intermittent_roicenters(), orange boxes) and free
    (free_roicenters(), green dots); middle: occupancy of the spots; right (grains of spot_grains()): grain of
    highest value at each map point. Returns fig, axes"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle
    from matplotlib.collections import PatchCollection
    from scipy import ndimage as ndi
    from LaueTools.scripts import roicountersplot as RCP
    ngr = 0 if grains is None else len(grains['grains'])
    with plt.ioff():
        fig, axes = plt.subplots(1, 3 if ngr else 2, figsize=figsize,
                                 gridspec_kw={'width_ratios': [1.3, 1, 1] if ngr else [1.3, 1]})
    ax = axes[0]
    inter = np.asarray(spots['intermittent'])
    ny, nx = spots['labels'].shape
    if spot_style == 'markers':   # as SpotGrainBrowser: constant yellow squares + black cross, intermittent dots
        const_sq, const_cross = SpotGrainBrowser._constant_markers(ax, spots['center'][np.asarray(spots['constant'])])
        isc = ax.scatter(*spots['center'][inter].T, s=intermittent_size, c=intermittent_color, alpha=0.7, lw=0)
        fig._size_controls = [('intermittent marker size', [isc], float(intermittent_size))]   # FigureToggle slider
        marker_handles = ([(const_sq, const_cross), isc], ['constant', 'intermittent'])
    else:   # 'occupancy': spots colored by occupancy (enlarged), constant mask contour
        shown = np.zeros(len(spots['occupancy']))   # occupancy of the constant and intermittent spots, 0: not shown
        for ids in (spots['constant'], inter):
            shown[ids] = np.maximum(spots['occupancy'][ids], 1e-3)
        occ = shown[spots['labels']]
        bin = max(int(bin), 1)
        if (enlarge and enlarge > 1) or bin > 1:
            occ = ndi.maximum_filter(occ, size=max(enlarge or 1, bin))
        occ = occ[bin // 2::bin, bin // 2::bin]
        cmap_occ = plt.get_cmap('viridis').copy()
        cmap_occ.set_bad('white')
        im = ax.imshow(np.ma.masked_equal(occ, 0.), cmap=cmap_occ, vmin=0, vmax=1, interpolation='nearest',
                       extent=(-0.5, nx - 0.5, ny - 0.5, -0.5))
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01, label='occupancy')
        mask = spots['constant_mask']
        if bin > 1:
            mask = ndi.maximum_filter(mask, size=bin)[bin // 2::bin, bin // 2::bin]
        ax.contour(np.arange(mask.shape[1]) * bin + bin // 2, np.arange(mask.shape[0]) * bin + bin // 2,
                   mask.astype(np.uint8), [0.5], colors='tab:blue', linewidths=0.5)
        marker_handles = ([], [])
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(ny - 0.5, -0.5)
    colors = grain_colors(max(ngr, 1))
    for k, g in enumerate((grains or {}).get('grains', [])[:nbgrains]):
        ax.plot(*spots['center'][g].T, 's', mfc='none', mec=colors[k], ms=5, mew=1,
                label=f'grain {k} ({len(g)})' if k < 6 else None)
    if free:
        ax.plot(*np.asarray(free).T, '.', color='tab:red', ms=1.5, label=f'free grid ({len(free)})')
    if rois:
        bx, by = boxsize
        ax.add_collection(PatchCollection([Rectangle((x - bx - .5, y - by - .5), 2 * bx + 1, 2 * by + 1)
                                           for x, y in rois], facecolor='none', edgecolor='tab:orange', lw=0.8))
        ax.plot([], [], 's', mfc='none', mec='tab:orange', label=f'ROIs ({len(rois)})')
    if spot_style == 'markers':
        ax.set_title(f"{len(spots['constant'])} constant (yellow squares) and {len(inter)} intermittent spots (dots)",
                     fontsize=9)
    else:
        ax.set_title(f"{len(spots['constant'])} constant (yellow, blue contour) and {len(inter)} intermittent "
                     f"spots,\ncolored by occupancy (spots enlarged x{enlarge})", fontsize=9)
    from matplotlib.legend_handler import HandlerTuple
    handles, labs = ax.get_legend_handles_labels()
    ax.legend(marker_handles[0] + handles, marker_handles[1] + labs, handler_map={tuple: HandlerTuple(ndivide=None)},
              loc='lower left', fontsize=6, markerscale=1.2, framealpha=0.7)
    ax.set_aspect('equal')
    labels = spots['labels']

    def format_coord(x, y):
        col, row = int(round(x)), int(round(y))
        if not (0 <= row < labels.shape[0] and 0 <= col < labels.shape[1]):
            return ''
        s = labels[row, col]
        if s == 0:
            return f'X {col}, Y {row}: no peak'
        kind = ('constant' if s in set(spots['constant']) else 'intermittent' if s in set(inter) else
                'flickering' if s in set(spots['flickering']) else 'rare')
        return (f"X {col}, Y {row}: spot {s} {kind}, lit at {spots['nlit'][s]} points "
                f"(occupancy {spots['occupancy'][s]:.2f}), mean I {spots['intensity'][s]:.0f}")
    ax.format_coord = format_coord
    ax = axes[1]
    lit = spots['nlit'][1:] >= spots['settings']['min_images']
    ax.hist(spots['occupancy'][1:][lit], bins=50, log=True, color='0.5')
    from matplotlib.ticker import FuncFormatter, NullFormatter   # plain tick labels: no mathtext (10^n)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.axvline(spots['settings']['constant_occupancy'], color='tab:blue', ls='--', label='constant')
    ax.set_xlabel('occupancy (fraction of the map points where the spot has a peak)')
    ax.set_ylabel('nb of spots')
    ax.set_title(f"spots lit at >= {spots['settings']['min_images']} map points", fontsize=9)
    ax.legend(fontsize=8)
    if ngr:
        ax = axes[2]
        display = RCP.MapDisplay(spots)
        mapcolors = np.array(colors, float)
        matrix = np.asarray(grains.get('matrix', np.zeros(ngr, bool)))
        mapcolors[matrix, :3] = 0.8
        cmap = ListedColormap(mapcolors)
        cmap.set_bad('black')
        lab = grains['label']
        ax.imshow(display.data(np.where(lab >= 0, lab, np.nan).astype(float)), origin='lower', cmap=cmap,
                  vmin=-0.5, vmax=ngr - 0.5, interpolation='nearest')
        ax.set_xlabel(display.xlabel)
        ax.set_ylabel(display.ylabel)
        ax.set_title(f'{ngr} grains of intermittent spots\n(grey: matrix, lit at > half of the map; black: none)',
                     fontsize=9)
        ax.format_coord = display.format_coord_function(lambda: lab)
    fig.tight_layout()
    return fig, axes


# --------------------------------------------------------------------------------------
#  COMPUTATION of the ROI counters
# --------------------------------------------------------------------------------------
def results_folder(params: Dict[str, Any], output: str = 'mirror') -> str:
    """folder of the results: 'image' (folder of the images, if writable), 'mirror' (PROCESSED_DATA folder of the
    images) or path of a folder (created)"""
    import LaueTools.scripts.workflowlauncher as WL
    if output in ('image', 'mirror'):
        return WL.output_folder(params['folder'], output)
    os.makedirs(output, exist_ok=True)
    return str(output)


def run(params: Dict[str, Any], roicenters, counters=('max',), boxsize=(8, 8), output: str = 'mirror',
        resource: str = 'kernel', nb_cpus: Optional[int] = None, recompute: bool = False,
        time_limit: str = '01:00:00', prefix: str = 'roicounters', **extra) -> Dict[str, Any]:
    """ROI counters (e.g. 'mosaic', 'max', 'XYcentroid', see workflows.ROI_COUNTERS) of roicenters in all the images
    of the scan. Results file <results folder>/<prefix>_<hash of the parameters>.h5: reloaded if computed before
    with the same parameters (recompute=True: computed again)

    output: results folder (see results_folder())
    resource: 'kernel' (in this notebook, blocking), or a computing resource of
        workflowlauncher.COMPUTING_RESOURCES: 'local' (background process on this machine), 'magnifix', 'magnifix2', 'magnifix3'
        (3 nodes), 'nice-hpc7' ... (SLURM job, the notebook waits for its end)
    extra: other parameters of the workflow, e.g. fitparameters={'peaksizeStart': 2.} for the counter 'fit'"""
    import LaueTools.scripts.workflowlauncher as WL
    p = {**params, **extra, 'roicenters': [list(map(int, c)) for c in roicenters], 'counters': list(counters),
         'boxsize_X': int(boxsize[0]), 'boxsize_Y': int(boxsize[1])}
    if not p['roicenters']:
        raise ValueError('no ROI center')
    folder = results_folder(params, output)
    if resource == 'kernel':
        return wf.run_roi_counters_cached(p, folder, nb_cpus=nb_cpus, progressbar=True, recompute=recompute,
                                          prefix=prefix)
    workflow = wf.ROICountersWorkflow(p)
    path = os.path.join(folder, f'{prefix}_{wf.params_hash(workflow.params)}.h5')   # as run_roi_counters_cached()
    if os.path.exists(path) and not recompute:
        try:
            results = wf.load_results(path)
            if not np.any(results['missing']):
                print(f'results loaded (same parameters) from {path}')
                results['resultsfile'] = path
                return results
        except Exception as err:
            print(f'cannot read results file {path}: {err}')
    job = WL.launch(WL.make_config(workflow.params, path), resource=resource, nbcpus=nb_cpus, time_limit=time_limit)
    status = job.wait()
    if status['state'] != 'COMPLETED':
        raise RuntimeError(f"job {status['state']}: see the log {job.files['log']}")
    results = job.results()
    results['resultsfile'] = path
    return results


# --------------------------------------------------------------------------------------
#  PLOTS: mosaics and grain imaging
# --------------------------------------------------------------------------------------
def mosaic_image(rois: np.ndarray, mapdimensions, transposed: bool = False) -> np.ndarray:
    """single 2D array of the ROIs pixels (nb images, boxY, boxX) of the images of a map, to display with
    origin='lower': map rows from bottom to top (slow axis, or fast axis if transposed, i.e. fast axis vertical),
    and each ROI with its pixel orientation in the image (pixelX from left to right, pixelY from top to bottom)"""
    nfast, nslow = mapdimensions
    _, boxY, boxX = rois.shape
    grid = wf.arrange_mosaic2D(rois, (nfast, nslow))['mosaicdata']   # (slow, fast, boxY, boxX)
    if transposed:
        grid = grid.transpose((1, 0, 2, 3))   # (fast, slow, boxY, boxX)
    nrows, ncols = grid.shape[:2]
    return grid[:, :, ::-1, :].transpose((0, 2, 1, 3)).reshape((nrows * boxY, ncols * boxX))


def plot_mosaics(results: Dict[str, Any], roiindices=None, nbcols: int = 3, percentiles=(1, 99.5),
                 width: float = 5.):
    """mosaic of each ROI (counter 'mosaic'): its pixels in every image arranged as the map, y motor (yech, yps,
    sy) always along the vertical axis whatever fast or slow (see GT.map_transposed()), origin at the bottom; each
    ROI keeps its orientation in the image (pixelX from left to right, pixelY from top to bottom). Axes in map
    points. Hover: image index, map position, pixel, intensity. Returns fig, axes"""
    import matplotlib.pyplot as plt
    if 'mosaic' not in results:
        raise ValueError("no counter 'mosaic' in the results")
    params = results['params']
    nfast, nslow = params['mapdimensions']
    fastaxis, slowaxis = params.get('fastaxis'), params.get('slowaxis')
    transposed = GT.map_transposed(fastaxis, slowaxis)
    (ncols, xaxis), (nrows, yaxis) = (((nslow, f'slow axis {slowaxis}'), (nfast, f'fast axis {fastaxis}'))
                                      if transposed else
                                      ((nfast, f'fast axis {fastaxis}'), (nslow, f'slow axis {slowaxis}')))
    roicenters = params['roicenters']
    roiindices = list(range(len(roicenters)) if roiindices is None else roiindices)
    nbcols = max(1, min(nbcols, len(roiindices)))
    nbrows = -(-len(roiindices) // nbcols)
    boxY, boxX = results['mosaic'].shape[2:]
    ratio = (nrows * boxY) / (ncols * boxX)
    fig, axes = plt.subplots(nbrows, nbcols, squeeze=False,
                             figsize=(width * nbcols, width * nbrows * min(2., max(0.3, ratio)) + 0.5))
    imageindices = np.asarray(results['imageindices'])
    # map point i (along x or y) spans [i - 0.5, i + 0.5]
    extent = (-0.5, ncols - 0.5, -0.5, nrows - 0.5)
    aspect = 'auto' if ratio > 3 or ratio < 1 / 3 else boxY / boxX   # square pixels
    for ax, iroi in zip(axes.flat, roiindices):
        mosaic = mosaic_image(results['mosaic'][:, iroi], (nfast, nslow), transposed)
        finite = mosaic[np.isfinite(mosaic)]
        vmin, vmax = np.percentile(finite, percentiles) if finite.size else (None, None)
        ax.imshow(mosaic, origin='lower', vmin=vmin, vmax=vmax, interpolation='nearest', aspect=aspect,
                  extent=extent)
        ax.set_title(f'mosaic ROI {iroi} {list(roicenters[iroi])}', fontsize=9)
        ax.set_xlabel(f"{xaxis} ({boxX} pixels per point)", fontsize=8)
        ax.set_ylabel(f"{yaxis} ({boxY} pixels per point)", fontsize=8)

        def format_coord(x, y, mosaic=mosaic):
            col, row = int(np.floor((x + 0.5) * boxX)), int(np.floor((y + 0.5) * boxY))
            if not (0 <= col < mosaic.shape[1] and 0 <= row < mosaic.shape[0]):
                return ''
            ix, iy = col // boxX, row // boxY
            ifast, islow = (iy, ix) if transposed else (ix, iy)
            k = islow * nfast + ifast
            image = f'image {int(imageindices[k])}' if k < len(imageindices) else 'no image'
            pixel = f'ROI pixel ({col % boxX}, {boxY - 1 - row % boxY})'
            return f'{image} (fast {ifast}, slow {islow}) {pixel} I {mosaic[row, col]:.0f}'
        ax.format_coord = format_coord
    for ax in axes.flat[len(roiindices):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig, axes


def _scan_h5_node(params: Dict[str, Any]):
    """(.h5 file, scan node) of the scan of params (scan_params()): .h5 file of the dataset <dataset folder>/
    <dataset>.h5 and node '<n>.1' of the image folder scan000n, else params['h5file'] (if it has this node)"""
    folder = Path(str(params.get('folder', '')))
    m = re.match(r'scan(\d+)$', folder.name)
    node = f'{int(m.group(1))}.1' if m else None
    candidates = [folder.parent / f'{folder.parent.name}.h5']
    if params.get('h5file') and str(params['h5file']) != 'None':
        candidates.append(Path(str(params['h5file'])))
    for h5file in candidates:
        if node and h5file.is_file():
            return str(h5file), node
    return None, node


def read_monitor(params: Dict[str, Any], counter: str = 'mon', verbose: bool = True) -> Optional[np.ndarray]:
    """values of the monitor counter at each point of the scan of params (scan_params()): BLISS counter
    measurement/<counter> of the scan ('mon': intensity of the incoming beam, follows the current of the storage
    ring; 'auto': 'mon', 'i0', 'io' or a counter whose name contains 'mon'), read in the .h5 file of the dataset.
    None if not found (printed)"""
    import h5py
    from LaueTools import logfile_reader as iohdf5
    h5file, node = _scan_h5_node(params)
    if h5file is None:
        if verbose:
            GT.printyellow(f"monitor '{counter}': no .h5 file of the scan of {params.get('folder')}: no normalization")
        return None
    try:
        with h5py.File(h5file, 'r', locking=False) as f:
            if node not in f or 'measurement' not in f[node]:
                raise KeyError(f'no scan {node} in {h5file}')
            measurement = f[node]['measurement']
            name = iohdf5.find_monitor_counter(list(measurement)) if counter == 'auto' else counter
            if name is None or name not in measurement:
                raise KeyError(f"no counter '{counter}' in scan {node} of {h5file}")
            return np.asarray(measurement[name][()], dtype=float)
    except (OSError, KeyError) as err:
        if verbose:
            GT.printyellow(f'monitor: {err}: no normalization')
        return None


def monitor_factors(results: Dict[str, Any], monitor: str = 'mon', verbose: bool = True) -> Optional[np.ndarray]:
    """normalization factor of each image of grain imaging results (shape nb images): monitor value / median of
    the monitor over the scan (values of the counters divided by it: intensities at the median incoming beam).
    NaN where the monitor is <= 0 (beam lost: no intensity to correct); 1 (not corrected, printed) for the images
    without a recorded monitor value (e.g. counter recorded on fewer points than the images). None: no monitor
    found. Kept in results['monitor_<monitor>']"""
    key = f'monitor_{monitor}'
    if key not in results:
        values = read_monitor(results.get('params', {}), monitor, verbose)
        if values is None:
            results[key] = None
        else:
            imageindices = np.asarray(results['imageindices'], dtype=int)
            inside = (imageindices >= 0) & (imageindices < len(values))
            factors = np.full(len(imageindices), np.nan)
            factors[inside] = values[imageindices[inside]]
            factors[inside & ~(factors > 0)] = np.nan   # beam lost
            median = np.nanmedian(factors) if np.any(np.isfinite(factors)) else np.nan
            if not np.isfinite(median):
                if verbose:
                    GT.printyellow(f"monitor '{monitor}': no positive value: no normalization")
                results[key] = None
            else:
                factors = factors / median
                factors[~inside] = 1.   # no monitor value: not corrected
                results[key] = factors
                if verbose:
                    lo, hi = np.nanmin(factors), np.nanmax(factors)
                    print(f"intensities normalized by the monitor '{monitor}' (median {median:.6g}, factors "
                          f"{lo:.3f} - {hi:.3f})")
                    nolost, nomissing = int(np.sum(inside & ~np.isfinite(factors))), int(np.sum(~inside))
                    if nolost:
                        GT.printyellow(f"   {nolost} images with monitor <= 0 (beam lost): NaN")
                    if nomissing:
                        GT.printyellow(f"   {nomissing} / {len(factors)} images without monitor value (only "
                                       f"{len(values)} values recorded): not corrected")
    return results[key]


def normalized_maps(results: Dict[str, Any], counter: str = 'max', percentiles=(5, 99.5),
                    monitor: Optional[str] = None) -> np.ndarray:
    """values of a counter of each ROI (nb images, nb ROIs) scaled to [0, 1] between its percentiles (background
    of the ROI -> 0, brightest points -> 1)
    monitor: name of the monitor counter of the scan (e.g. 'mon'): values divided first by the monitor (relative
        to its median, see monitor_factors()), i.e. corrected for the changes of the incoming beam intensity
        (current of the storage ring, refills); None: raw values"""
    from LaueTools.scripts import roicountersplot as RCP
    values = RCP.counter_values(results, counter, 0)
    if monitor:
        factors = monitor_factors(results, monitor)
        if factors is not None:
            values = values / factors[:, None]
    lo = np.nanpercentile(values, percentiles[0], axis=0)
    hi = np.nanpercentile(values, percentiles[1], axis=0)
    return np.clip((values - lo) / np.where(hi > lo, hi - lo, 1.), 0, 1)


def plot_grain_overview(results: Dict[str, Any], counter: str = 'max', threshold: float = 0.5,
                        percentiles=(5, 99.5), figsize=(15, 4.5), monitor: Optional[str] = 'mon'):
    """grain imaging overview: intensities of each ROI scaled to [0, 1] (normalized_maps()), then at each map point
    the nb of lit ROIs (scaled intensity > threshold), the sum of the scaled intensities, and the brightest ROI
    (points lit by the same spots, i.e. the same grain, have the same color). Hover: image index, value (and the
    brightest ROI). Returns fig, axes
    monitor: monitor counter of the scan ('mon', default): intensities divided by the monitor (relative to its
        median) to correct the changes of the incoming beam intensity (current of the storage ring); None: raw
        intensities (also when the scan has no such counter)"""
    import matplotlib.pyplot as plt
    from LaueTools.scripts import roicountersplot as RCP
    norm = normalized_maps(results, counter, percentiles, monitor=monitor)
    if monitor and monitor_factors(results, monitor, verbose=False) is not None:
        counter = f'{counter} / {monitor}'
    display = RCP.MapDisplay(results)
    nblit = np.sum(norm > threshold, axis=1).astype(float)
    total = np.nansum(norm, axis=1)
    brightest = np.where(np.nanmax(norm, axis=1) > threshold, np.nanargmax(np.nan_to_num(norm, nan=-1), axis=1), np.nan)
    fig, axes = plt.subplots(1, 3, figsize=figsize, sharex=True, sharey=True)
    for ax, values, title, cmap in ((axes[0], nblit, f'nb of ROIs lit (> {threshold})', 'viridis'),
                                    (axes[1], total, f'sum of the scaled {counter}', 'magma'),
                                    (axes[2], brightest, 'brightest ROI (index)', 'tab20')):
        im = display.imshow(ax, values, cmap=cmap, interpolation='nearest')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(display.xlabel, fontsize=8)
    axes[0].set_ylabel(display.ylabel, fontsize=8)
    roicenters = results['params']['roicenters']

    def format_coord(x, y):
        pos = display.position(x, y)
        if pos is None or pos[0] is None:
            return ''
        k, ifast, islow = pos
        kb = brightest[k]
        best = '-' if np.isnan(kb) else f'ROI {int(kb)} {list(roicenters[int(kb)])}'
        return (f'image {int(display.imageindices[k])} (fast {ifast}, slow {islow}) | {int(nblit[k])} lit, '
                f'sum {total[k]:.2f}, brightest {best}')
    for ax in axes:
        ax.format_coord = format_coord
    fig.tight_layout()
    return fig, axes


# --------------------------------------------------------------------------------------
#  GRAINS: groups of ROIs lit at the same map points (no indexation)
# --------------------------------------------------------------------------------------
def select_rois(results: Dict[str, Any], xlim=None, ylim=None, every: int = 1) -> np.ndarray:
    """indices of a subset of the ROIs of grain imaging results (e.g. for find_grains(rois=...)): ROI centers with
    xlim[0] <= X <= xlim[1] and ylim[0] <= Y <= ylim[1] (pixel), and for a grid of ROIs one grid line out of every
    along X and Y (every=2: 4 times fewer ROIs, e.g. step 30 instead of 15 pixels: ROIs no longer overlapping)"""
    centers = np.asarray(results['params']['roicenters'])
    keep = np.ones(len(centers), bool)
    if xlim is not None:
        keep &= (centers[:, 0] >= xlim[0]) & (centers[:, 0] <= xlim[1])
    if ylim is not None:
        keep &= (centers[:, 1] >= ylim[0]) & (centers[:, 1] <= ylim[1])
    if every > 1:
        for axis in (0, 1):
            levels = np.unique(centers[:, axis])
            keep &= np.isin(centers[:, axis], levels[::every])
    return np.flatnonzero(keep)


def find_grains(results: Dict[str, Any], counter: str = 'max', method: str = 'regions', min_jaccard: float = 0.5,
                min_rois: int = 5, min_points: int = 2, nsigma: float = 10., min_level: float = 0.15,
                merge_correlation: float = 0.8, threshold: float = 0.5, max_fraction: float = 0.8,
                percentiles=(5, 99.5), max_rois: Optional[int] = None, min_area: int = 1,
                max_area: Optional[int] = None, rois=None, max_dense: int = 4000,
                progress: bool = True) -> Dict[str, Any]:
    """grains of the map from grain imaging results: groups of ROIs (Laue spots) lit at the same map points

    method 'regions' (default): a ROI map may show several grains, at different places and intensity levels
    1. points of a ROI lit: intensity above its background by nsigma x its noise (median, robust spread over the
       map) and by min_level x its range (5th to 99.5th percentile): weak grains are kept. ROIs without signal are
       left out
    2. regions: connected groups (8 neighbours) of at least min_points lit points of each ROI map: a ROI lighting
       two places of the map gives two regions, which may belong to two grains
    3. similarity of two regions: Jaccard index of their points (common points / points of either); hierarchical
       clustering (average linkage) cut at min_jaccard (computed only between overlapping regions: sparse, fast);
       grains: groups of regions of at least min_rois different ROIs
    4. merge of two grains with nested regions (90 % of the points of one in the other) and intensity maps
       correlated (Pearson >= merge_correlation on their points): one grain split by the size of its weak and strong
       spots (uncorrelated nested grains: different grains, e.g. in depth)
    5. map of a grain: mean scaled intensity (normalized_maps()) of its ROIs, each ROI only in its regions of the
       grain; grain lit at a point: at least half of its ROIs have a region there; segmentation: at each lit point
       the grain of highest value
    6. grains lit at fewer than min_area points or more than max_area points of the map (area: nb of points, each
       point = 1 image) left out. With max_area, regions of more than max_area / min_jaccard points are left out
       before step 3 (they cannot be similar enough to the regions of such a grain): faster with many ROIs
    Size of the problem (memory, time; large sets of ROIs, e.g. a grid of 20000 ROIs): rois: indices of the ROIs used
    (None: all); max_rois: only the max_rois ROIs of strongest signal (peak above background / noise); min_points
    or nsigma larger: fewer regions (small regions of noise). A group of more than max_dense overlapping regions is
    split by increasing similarity before its clustering (approximation; memory 4 bytes x max_dense^2).
    progress: steps and progress bars
    method 'rois': one level per ROI (scaled intensity > threshold), Jaccard of the lit points of the ROIs, a ROI
       belongs to one grain at most (ROIs lit at more than max_fraction of the map left out; max_rois: largest nb
       of ROIs clustered (default 15000), memory ~ 12 bytes x nb ROIs^2); grain lit where its map > threshold

    Returns dict: 'grains' (list of dicts sorted by decreasing nb of ROIs: 'rois' indices of the ROIs,
    'roicenters', 'nbrois', 'regions' {ROI: indices of its points (map order) in the grain}, 'area' nb of points
    where the grain is lit, 'centroid' (fast, slow) index, 'best_image' image index where it is brightest),
    'score' (nb images, nb grains), 'lit' (nb images, nb grains) bool, 'label' (grain index at each point, -1:
    none), 'nblit' (nb of grains lit at each point), 'imageindices', 'settings'
    """
    if method not in ('regions', 'rois'):
        raise ValueError("method must be 'regions' or 'rois'")
    norm = normalized_maps(results, counter, percentiles)   # (nb images, nb ROIs) in [0, 1]
    nbimages = norm.shape[0]
    roicenters = np.asarray(results['params']['roicenters'])
    settings = dict(counter=counter, method=method, min_jaccard=min_jaccard, min_rois=min_rois,
                    min_points=min_points, percentiles=percentiles, min_area=min_area, max_area=max_area,
                    max_rois=max_rois,
                    rois=None if rois is None else len(rois))
    if method == 'regions':
        settings.update(nsigma=nsigma, min_level=min_level, merge_correlation=merge_correlation)
        members, nbregions, nblitrois, nsplit = _grains_from_regions(
            results, counter, min_jaccard, min_rois, min_points, nsigma, min_level, percentiles, rois=rois,
            max_rois=max_rois, max_dense=max_dense, progress=progress,
            max_region=None if max_area is None else int(max_area / min_jaccard))
        t0 = time.time()
        score, lit = _grain_maps(norm, members)
        members, score, lit, nmerged = _merge_grains(members, score, lit, norm, merge_correlation)
        if progress:
            print(f'maps of {len(members)} grains, {nmerged} merges ({time.time() - t0:.1f} s)')
        origin = (f"{nbregions} regions of {nblitrois} ROIs with signal ({norm.shape[1]} in all), "
                  f"{nmerged} merges" + (f", {nsplit} large groups split" if nsplit else ''))
    else:
        settings.update(threshold=threshold, max_fraction=max_fraction)
        if rois is not None:   # only these ROIs: the others never lit
            mask = np.zeros(norm.shape[1], bool)
            mask[np.asarray(rois, dtype=int)] = True
            norm = np.where(mask, norm, 0.)
        members, ncandidates = _grains_from_rois(norm, min_jaccard, min_rois, min_points, threshold, max_fraction,
                                                 15000 if max_rois is None else max_rois)
        score = np.stack([norm[:, list(m)].mean(axis=1) for m in members], axis=1) if members \
            else np.zeros((nbimages, 0))
        lit = score > threshold
        origin = f"{ncandidates} ROIs ({norm.shape[1]} in all)"
    if (min_area > 1 or max_area is not None) and members:   # small (and large) grains left out
        area = lit.sum(axis=0)
        keep = (area >= min_area) & (area <= (max_area if max_area is not None else np.inf))
        origin += (f", {int(np.sum(~keep))} grains of fewer than {min_area}"
                   + (f" or more than {max_area}" if max_area is not None else '') + " points left out")
        members =[m for m, k in zip(members, keep) if k]
        score, lit = score[:, keep], lit[:, keep]
    nblit = lit.sum(axis=1)
    label = np.where(nblit > 0, np.argmax(np.where(lit, score, -1.), axis=1), -1) if members \
        else -np.ones(nbimages, int)
    imageindices = np.asarray(results['imageindices'])
    dimfast = results['params']['mapdimensions'][0]
    grains = []
    for k, m in enumerate(members):
        rois = np.array(sorted(m), dtype=int)
        points = np.flatnonzero(lit[:, k])
        grains.append({'rois': rois, 'roicenters': roicenters[rois].tolist(), 'nbrois': len(rois),
                       'regions': {int(roi): np.asarray(m[roi], dtype=int) for roi in rois},
                       'area': len(points),
                       'centroid': ((float(np.mean(points % dimfast)), float(np.mean(points // dimfast)))
                                    if len(points) else (np.nan, np.nan)),
                       'best_image': int(imageindices[np.argmax(score[:, k])])})
    print(f"{len(grains)} grains (method '{method}': >= {min_rois} ROIs lit together, Jaccard >= {min_jaccard}) from "
          f"{origin}; {np.sum(label >= 0)} / {nbimages} points with a grain, {np.sum(nblit > 1)} with several")
    return {'grains': grains, 'score': score, 'lit': lit, 'label': label, 'nblit': nblit,
            'imageindices': imageindices, 'settings': settings}


def _grains_from_rois(norm: np.ndarray, min_jaccard, min_rois, min_points, threshold, max_fraction, max_rois):
    """method 'rois' of find_grains(): ([{ROI: indices of all the points}, ...] sorted by decreasing nb of ROIs,
    nb of ROIs clustered)"""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    nbimages = len(norm)
    lit = norm > threshold
    nlit = lit.sum(axis=0)
    candidates = np.flatnonzero((nlit >= min_points) & (nlit <= max_fraction * nbimages))
    if len(candidates) > max_rois:   # memory: the ROIs lit at the most points
        candidates = np.sort(candidates[np.argsort(-nlit[candidates], kind='stable')[:max_rois]])
        GT.printyellow(f'{max_rois} ROIs clustered (max_rois), the most often lit')
    members = []
    if len(candidates) >= max(2, min_rois):
        L = lit[:, candidates].astype(np.float32)
        inter = L.T @ L                                            # common lit points of each pair of ROIs
        n = nlit[candidates].astype(np.float32)
        dist = 1. - inter / np.maximum(n[:, None] + n[None, :] - inter, 1.)   # 1 - Jaccard
        del inter, L
        np.fill_diagonal(dist, 0.)
        groups = fcluster(linkage(squareform(dist, checks=False), 'average'), 1. - min_jaccard, 'distance')
        del dist
        ids, counts = np.unique(groups, return_counts=True)
        allpoints = np.arange(nbimages)
        for gid in ids[np.argsort(-counts, kind='stable')]:
            rois = candidates[groups == gid]
            if len(rois) < min_rois:
                break
            members.append({int(roi): allpoints for roi in rois})
    return members, len(candidates)


def _split_large_group(graph, nodes, threshold: float, max_dense: int, step: float = 0.05):
    """pieces of at most max_dense nodes of a group of connected regions: groups connected by pairs of similarity >=
    threshold, threshold raised by step until the pieces are small enough (approximation of the clustering of the
    whole group). Returns [(nodes, too_large)] (too_large: still larger than max_dense with similarities ~1)"""
    from scipy.sparse.csgraph import connected_components
    pieces, stack = [], [(np.asarray(nodes), threshold)]
    while stack:
        part, thr = stack.pop()
        if len(part) <= max_dense:
            pieces.append((part, False))
            continue
        if thr >= 0.99:   # nearly identical regions: one cluster
            pieces.append((part, True))
            continue
        sub = graph[part][:, part]
        sub.data[sub.data < thr + step] = 0.
        sub.eliminate_zeros()
        ncomp, comp = connected_components(sub, directed=False)
        order = np.argsort(comp, kind='stable')
        bounds = np.flatnonzero(np.diff(comp[order])) + 1
        stack += [(part[g], thr + step) for g in np.split(order, bounds)]
    return pieces


def _grains_from_regions(results, counter, min_jaccard, min_rois, min_points, nsigma, min_level, percentiles,
                         rois=None, max_rois=None, max_dense=4000, progress=True, max_region=None):
    """steps 1-3 of method 'regions' of find_grains(): ([{ROI: indices of the points of its regions in the grain},
    ...] sorted by decreasing nb of ROIs, nb of regions, nb of ROIs with signal, nb of groups split)"""
    from scipy import ndimage, sparse
    from scipy.sparse.csgraph import connected_components
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    from LaueTools.scripts import roicountersplot as RCP
    tqdm = _progressbar(progress)
    t0 = time.time()
    values = RCP.counter_values(results, counter, 0)   # (nb images, nb ROIs)
    nbimages, nbrois = values.shape
    selected = np.arange(nbrois) if rois is None else np.unique(np.asarray(rois, dtype=int))
    values = values[:, selected]
    dimfast, dimslow = results['params']['mapdimensions']
    med = np.nanmedian(values, axis=0)
    noise = np.maximum(1.4826 * np.nanmedian(np.abs(values - med), axis=0), 1e-9)   # robust std (MAD)
    top = np.nanpercentile(values, percentiles[1], axis=0)
    level = np.maximum(med + nsigma * noise, med + min_level * (top - med))
    lit = np.nan_to_num(values, nan=-np.inf) > level
    withsignal = np.flatnonzero(lit.sum(axis=0) >= min_points)
    if max_rois is not None and len(withsignal) > max_rois:   # strongest signal: peak above background / noise
        snr = (top - med)[withsignal] / noise[withsignal]
        withsignal = np.sort(withsignal[np.argsort(-snr, kind='stable')[:max_rois]])
        if progress:
            print(f'{max_rois} ROIs of strongest signal kept (max_rois)')
    if progress:
        print(f'1/4 noise levels of {len(selected)} ROIs: {len(withsignal)} with signal ({time.time() - t0:.1f} s)')
    region_roi, region_points = [], []
    padded = dimfast * dimslow
    for j in tqdm(withsignal, desc='2/4 regions of the ROI maps', unit='ROI'):
        mask = np.zeros(padded, bool)
        mask[:nbimages] = lit[:, j]
        labels, nbl = ndimage.label(mask.reshape(dimslow, dimfast), structure=np.ones((3, 3)))
        labels = labels.ravel()[:nbimages]
        sizes = np.bincount(labels, minlength=nbl + 1)
        order = np.argsort(labels, kind='stable')
        bounds = np.cumsum(sizes)
        large = np.inf if max_region is None else max_region
        for k in np.flatnonzero((sizes[1:] >= min_points) & (sizes[1:] <= large)) + 1:
            region_roi.append(int(selected[j]))
            region_points.append(order[bounds[k - 1]:bounds[k]])
    del lit, values
    nregions = len(region_roi)
    if nregions == 0:
        return [], 0, 0, 0
    t1 = time.time()
    region_roi = np.asarray(region_roi)
    sizes = np.array([len(p) for p in region_points], dtype=np.float32)
    U = sparse.csr_matrix((np.ones(int(sizes.sum()), np.float32),
                           (np.repeat(np.arange(nregions), sizes.astype(int)), np.concatenate(region_points))),
                          shape=(nregions, nbimages))
    inter = (U @ U.T).tocoo()   # common points of the overlapping regions only
    jac = inter.data / (sizes[inter.row] + sizes[inter.col] - inter.data)
    # pairs with Jaccard < min_jaccard / 2 cannot be in the same cluster (average linkage cut at min_jaccard):
    # clustering of each group of connected regions separately
    keep = (jac >= min_jaccard / 2) & (inter.row != inter.col)
    graph = sparse.csr_matrix((jac[keep], (inter.row[keep], inter.col[keep])), shape=(nregions, nregions))
    del inter, jac, keep, U
    _, component = connected_components(graph, directed=False)
    order = np.argsort(component, kind='stable')
    groups = np.split(order, np.flatnonzero(np.diff(component[order])) + 1)
    groups = [g for g in groups if len(np.unique(region_roi[g])) >= min_rois]
    if progress:
        print(f'3/4 similarity of {nregions} regions: {len(groups)} groups of overlapping regions, largest '
              f'{max((len(g) for g in groups), default=0)} regions ({time.time() - t1:.1f} s)')
    members, nsplit = [], 0
    for idx in tqdm(sorted(groups, key=len, reverse=True), desc='4/4 clustering of the groups', unit='group'):
        pieces = [(idx, False)]
        if len(idx) > max_dense:   # dense similarity matrix too large: pieces of more similar regions
            pieces = _split_large_group(graph, idx, min_jaccard / 2, max_dense)
            nsplit += 1
        for part, too_large in pieces:
            if len(np.unique(region_roi[part])) < min_rois:
                continue
            if too_large or len(part) == 1:
                clusters = np.ones(len(part), int)
            else:
                sim = graph[part][:, part].toarray()
                np.fill_diagonal(sim, 1.)
                clusters = fcluster(linkage(squareform(1. - sim, checks=False), 'average'), 1. - min_jaccard,
                                    'distance')
            for cl in np.unique(clusters):
                regs = part[clusters == cl]
                if len(np.unique(region_roi[regs])) < min_rois:
                    continue
                m = {}
                for reg in regs:
                    roi = int(region_roi[reg])
                    m[roi] = np.union1d(m.get(roi, []), region_points[reg]).astype(int)
                members.append(m)
    if nsplit and progress:
        GT.printyellow(f'{nsplit} group(s) of more than {max_dense} overlapping regions split by increasing '
                       f'similarity before the clustering (approximation; fewer regions: increase min_points or '
                       f'nsigma, decrease max_rois)')
    members.sort(key=lambda m: -len(m))
    return members, nregions, len(np.unique(region_roi)), nsplit


def _progressbar(progress: bool):
    """tqdm (notebook or text progress bar) if progress, else an iterable without bar"""
    if progress:
        try:
            from tqdm.auto import tqdm
            return tqdm
        except ImportError:
            pass
    return lambda iterable, **kwargs: iterable


def _grain_maps(norm: np.ndarray, members):
    """(score, lit) of grains {ROI: points}: mean scaled intensity of the ROIs, each only at its points; lit where
    at least half of the ROIs have a point"""
    nbimages = len(norm)
    score = np.zeros((nbimages, len(members)))
    lit = np.zeros((nbimages, len(members)), bool)
    for k, m in enumerate(members):
        count = np.zeros(nbimages)
        for roi, points in m.items():
            score[points, k] += norm[points, roi]
            count[points] += 1
        score[:, k] /= len(m)
        lit[:, k] = count >= len(m) / 2.
    return score, lit


def _merge_grains(members, score, lit, norm, merge_correlation):
    """merge grains with nested regions (90 %) and correlated intensity maps (one grain split by the size of the
    regions of its weak and strong spots). Returns (members, score, lit, nb of merges)"""
    if len(members) < 2 or merge_correlation is None:
        return members, score, lit, 0
    support = np.stack([np.isin(np.arange(len(norm)), np.concatenate(list(m.values()))) for m in members], axis=1)
    s = support.astype(np.float32)
    inter = s.T @ s
    n = s.sum(axis=0)
    nested = inter / np.maximum(np.minimum(n[:, None], n[None, :]), 1.) >= 0.9
    parent = list(range(len(members)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    nmerged = 0
    for i, j in zip(*np.nonzero(np.triu(nested, 1))):
        common = support[:, i] | support[:, j]
        if common.sum() < 4 or np.std(score[common, i]) == 0 or np.std(score[common, j]) == 0:
            continue
        if np.corrcoef(score[common, i], score[common, j])[0, 1] >= merge_correlation and root(i) != root(j):
            parent[root(j)] = root(i)
            nmerged += 1
    if not nmerged:
        return members, score, lit, 0
    groups = {}
    for k in range(len(members)):
        groups.setdefault(root(k), []).append(k)
    merged = []
    for ks in groups.values():
        m = {}
        for k in ks:
            for roi, points in members[k].items():
                m[roi] = np.union1d(m.get(roi, []), points).astype(int)
        merged.append(m)
    merged.sort(key=lambda m: -len(m))
    score, lit = _grain_maps(norm, merged)
    return merged, score, lit, nmerged


def grain_colors(n: int, seed: int = 1):
    """n distinct colors (RGB in [0, 1]): hues spread over the circle with 3 levels of lightness, shuffled so that
    grains of close indices have different colors"""
    import colorsys
    rng = np.random.default_rng(seed)
    golden = 0.618033988749895
    colors = [colorsys.hls_to_rgb((k * golden) % 1., (0.42, 0.62, 0.30)[k % 3], (0.85, 0.75, 0.9)[k % 3])
              for k in range(n)]
    return np.array(colors)[rng.permutation(n)] if n else np.zeros((0, 3))


def plot_grain_segmentation(grains: Dict[str, Any], results: Dict[str, Any], boundaries: bool = True,
                            figsize=(8, 8)):
    """map of the grain of highest value at each point (find_grains()), one distinct color per grain, boundaries
    between grains (white lines), black: no grain. Hover: grain, its value, other grains lit at this point, image
    index. Returns fig, ax"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from LaueTools.scripts import roicountersplot as RCP
    display = RCP.MapDisplay(results)
    label, score, lit = grains['label'], grains['score'], grains['lit']
    ngrains = max(len(grains['grains']), 1)
    cmap = ListedColormap(grain_colors(ngrains))
    cmap.set_bad('black')
    fig, ax = plt.subplots(figsize=figsize)
    shown = display.data(np.where(label >= 0, label, np.nan).astype(float))
    ax.imshow(shown, origin='lower', cmap=cmap, vmin=-0.5, vmax=ngrains - 0.5, interpolation='nearest')
    if boundaries:   # segments between neighbouring points of different grains
        lab = np.nan_to_num(shown, nan=-1)
        ny, nx = lab.shape
        segments = [[(j + 0.5, i - 0.5), (j + 0.5, i + 0.5)] for i in range(ny) for j in range(nx - 1)
                    if lab[i, j] != lab[i, j + 1]]
        segments += [[(j - 0.5, i + 0.5), (j + 0.5, i + 0.5)] for i in range(ny - 1) for j in range(nx)
                     if lab[i, j] != lab[i + 1, j]]
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(segments, colors='white', linewidths=0.6))
    ax.set_xlabel(display.xlabel)
    ax.set_ylabel(display.ylabel)
    nwith = int(np.sum(label >= 0))
    ax.set_title(f"grain of highest value: {len(grains['grains'])} grains, {nwith} / {len(label)} points with a "
                 f"grain (black: none)", fontsize=10)

    def format_coord(x, y):
        pos = display.position(x, y)
        if pos is None or pos[0] is None:
            return ''
        k, ifast, islow = pos
        g = label[k]
        others = [str(o) for o in np.flatnonzero(lit[k]) if o != g]
        head = f'grain {g} (value {score[k, g]:.2f})' if g >= 0 else 'no grain'
        return (f"image {int(display.imageindices[k])} (fast {ifast}, slow {islow}) | {head} | also lit: "
                f"{', '.join(others) or '-'}")
    ax.format_coord = format_coord
    fig.tight_layout()
    return fig, ax


def grains_table(grains: Dict[str, Any]):
    """table (pandas DataFrame) of the grains of find_grains(): nb of ROIs, area (nb of points), centroid (fast,
    slow indices), image where the grain is brightest"""
    import pandas as pd
    rows = [{'grain': k, 'nb ROIs': g['nbrois'], 'area (points)': g['area'],
             'centroid fast': round(g['centroid'][0], 1), 'centroid slow': round(g['centroid'][1], 1),
             'brightest image': g['best_image']} for k, g in enumerate(grains['grains'])]
    return pd.DataFrame(rows).set_index('grain') if rows else pd.DataFrame(rows)


def plot_grains(grains: Dict[str, Any], results: Dict[str, Any], nbgrains: int = 6, figsize=(15, 9)):
    """grains of find_grains(): top: segmentation (grain of highest value at each point), nb of grains lit, ROIs
    (Laue spots) of the grains on the detector; bottom: maps of the first nbgrains grains. Hover: image index,
    grain(s). Returns fig"""
    import matplotlib.pyplot as plt
    from LaueTools.scripts import roicountersplot as RCP
    display = RCP.MapDisplay(results)
    score, label, nblit = grains['score'], grains['label'], grains['nblit']
    nbgrains = min(nbgrains, len(grains['grains']))
    ncols = max(nbgrains, 4)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, ncols)
    seg, lit = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    det = fig.add_subplot(gs[0, 2:])
    maps = [seg, lit] + [fig.add_subplot(gs[1, k]) for k in range(nbgrains)]
    cmap = plt.get_cmap('tab20')
    display.imshow(seg, np.where(label >= 0, label % 20, np.nan).astype(float), cmap=cmap, vmin=-0.5, vmax=19.5,
                   interpolation='nearest')
    seg.set_title('grain of highest value', fontsize=9)
    im = display.imshow(lit, nblit.astype(float), cmap='viridis', interpolation='nearest')
    fig.colorbar(im, ax=lit, fraction=0.08, pad=0.02)
    lit.set_title('nb of grains lit', fontsize=9)
    for k in range(nbgrains):
        display.imshow(maps[2 + k], score[:, k], cmap='magma', vmin=0, vmax=1, interpolation='nearest')
        maps[2 + k].set_title(f"grain {k} ({grains['grains'][k]['nbrois']} ROIs)", fontsize=9, color=cmap(k % 20))
    for ax in maps:
        ax.set_xlabel(display.xlabel, fontsize=7)
        ax.set_ylabel(display.ylabel, fontsize=7)
        ax.tick_params(labelsize=7)

    def format_coord(x, y):
        pos = display.position(x, y)
        if pos is None or pos[0] is None:
            return ''
        k, ifast, islow = pos
        lit_here = [f'{g} ({score[k, g]:.2f})' for g in np.flatnonzero(grains['lit'][k])]
        return (f"image {int(display.imageindices[k])} (fast {ifast}, slow {islow}) | grain "
                f"{label[k] if label[k] >= 0 else '-'} | lit: {', '.join(lit_here) or '-'}")
    for ax in maps:
        ax.format_coord = format_coord
    det.scatter(*np.asarray(results['params']['roicenters']).T, s=1, c='0.88')
    for k in range(min(len(grains['grains']), 20)):
        det.scatter(*np.asarray(grains['grains'][k]['roicenters']).T, s=14, color=cmap(k % 20), label=f'grain {k}')
    det.set_aspect('equal')
    det.invert_yaxis()
    det.set_xlabel('X (pixel)', fontsize=8)
    det.set_ylabel('Y (pixel)', fontsize=8)
    det.set_title('ROIs (Laue spots) of the grains on the detector', fontsize=9)
    det.legend(fontsize=7, markerscale=1.5, ncol=2, loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    return fig


def grain_peaks(results: Dict[str, Any], grains: Dict[str, Any], grain: int, imageindex: Optional[int] = None,
                detfile: Optional[Union[str, Path]] = None, outputfolder: Optional[Union[str, Path]] = None,
                fitpixeldev: Optional[float] = None, verbose: bool = True):
    """Laue spots of a grain of find_grains() in one image (default: the image where it is brightest): 2D gaussian
    fit of the brightest pixel of each of its ROIs (rejection as in the peak search), written as a peak list
    <outputfolder>/<prefix><imageindex>_grain<grain>.dat (with detfile: .cor file, 2theta and chi, to be indexed,
    e.g. with IB.index_refine()). outputfolder: default the folder of the grain imaging results.
    Returns (peak list array (X, Y, I, ... as readmccd.PeakSearch(), most intense first), path of the file)"""
    from LaueTools import readmccd as RMCCD
    params = results['params']
    g = grains['grains'][grain]
    imageindex = g['best_image'] if imageindex is None else int(imageindex)
    path, frame, imageindex = image_path(params, imageindex)
    box = int(max(params['boxsize_X'], params['boxsize_Y']))
    res = RMCCD.fitoneimage_manypeaks(path, np.asarray(g['roicenters'], dtype=float), box, stackimageindex=frame,
                                      CCDLabel=params['CCDLabel'], position_start='max',
                                      FitPixelDev=fitpixeldev if fitpixeldev is not None else 1.5 * box,
                                      PeakSizeRange=(0.4, box), NumberMaxofFits=len(g['roicenters']) + 1,
                                      purgeDuplicates=True)
    peaks = None if res is None else res[0]
    if peaks is None or len(peaks) == 0:
        GT.printyellow(f'grain {grain}: no spot fitted in image {imageindex}')
        return None, None
    folder = Path(outputfolder) if outputfolder is not None else Path(results.get('resultsfile', '.')).parent
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{params['prefix']}{imageindex:0{params.get('nbdigits', 4)}d}_grain{grain}"
    comments = f"grain {grain} of the grain imaging {results.get('resultsfile', '')}: {g['nbrois']} ROIs"
    if detfile is not None:
        from LaueTools import LaueGeometry as LaueGeo
        from LaueTools import IOLaueTools as IOLT
        written, _ = LaueGeo.peaklist_to_corfile(peaks, stem, str(folder), IOLT.readCalib_det_file(str(detfile)),
                                                 initialfilename=path, comments=comments)
    else:
        written = RMCCD.writepeaklist(peaks, stem, outputfolder=str(folder), initialfilename=path, comments=comments)
    if verbose:
        print(f'grain {grain}: {len(peaks)} spots fitted in image {imageindex} (of {g["nbrois"]} ROIs) -> {written}')
    return peaks, written


def brightest_rois(results: Dict[str, Any], grains: Optional[Dict[str, Any]] = None, nb: int = 20,
                   counter: str = 'max'):
    """table (pandas DataFrame) of the nb ROIs of highest intensity (counter) over the map, brightest first: ROI
    index, center X, Y, highest value, image and map point (fast, slow) where it is, grains of find_grains() it
    belongs to ('-': none; method 'regions': several if the ROI lights several places) and grains lit at this
    point"""
    import pandas as pd
    from LaueTools.scripts import roicountersplot as RCP
    values = RCP.counter_values(results, counter, 0)   # (nb images, nb ROIs)
    highest = np.nanmax(np.where(np.isfinite(values), values, -np.inf), axis=0)
    roicenters = np.asarray(results['params']['roicenters'])
    imageindices = np.asarray(results['imageindices'])
    dimfast = results['params']['mapdimensions'][0]
    grains_of = {}
    if grains is not None:
        for g, grain in enumerate(grains['grains']):
            for i in grain['rois']:
                grains_of.setdefault(int(i), []).append(g)
    rows = []
    for roi in np.argsort(-highest, kind='stable')[:nb]:
        k = int(np.nanargmax(np.where(np.isfinite(values[:, roi]), values[:, roi], -np.inf)))
        row = {'ROI': int(roi), 'X': int(roicenters[roi][0]), 'Y': int(roicenters[roi][1]),
               f'highest {counter}': float(highest[roi]), 'image': int(imageindices[k]), 'fast': k % dimfast,
               'slow': k // dimfast}
        if grains is not None:
            row['grains of the ROI'] = ', '.join(map(str, grains_of.get(int(roi), []))) or '-'
            lit = np.flatnonzero(grains['lit'][k])
            row['grains lit at this point'] = ', '.join(map(str, lit)) or '-'
        rows.append(row)
    return pd.DataFrame(rows).set_index('ROI')


def detector_calibration(calibfile: Union[str, Path]) -> Dict[str, Any]:
    """detector calibration {'CCDCalibParameters': [dd, xcen, ycen, xbet, xgam], 'pixelsize', 'kf_direction'} of a
    .det file, or of the header of a .cor file (written by the peak search with the calibration)"""
    from LaueTools import IOLaueTools as IOLT
    if str(calibfile).endswith('.cor'):
        with open(calibfile) as f:
            d = IOLT.readCalibParametersInFile(f)
        missing = {'dd', 'xcen', 'ycen', 'xbet', 'xgam', 'pixelsize'} - set(d)
        if missing:
            raise ValueError(f'no detector calibration in {calibfile} (missing {sorted(missing)})')
        return {'CCDCalibParameters': [float(d[k]) for k in ('dd', 'xcen', 'ycen', 'xbet', 'xgam')],
                'pixelsize': float(d['pixelsize']), 'kf_direction': d.get('kf_direction', 'Z>0')}
    return IOLT.readCalib_det_file(str(calibfile))


def gnomonic_coordinates(roicenters, detfile: Union[str, Path]) -> np.ndarray:
    """gnomonic coordinates (nb ROIs, 2) of ROI centers (X, Y pixel indices of the image array) with the detector
    calibration of a .det file (or of the header of a .cor file) (spots of a grain lie on lines: zone axes)"""
    from LaueTools import LaueGeometry as LaueGeo
    from LaueTools import indexingImageMatching as IIM
    calib = detector_calibration(detfile)
    xy = np.asarray(roicenters, dtype=float) + 1.   # peak positions start at (1, 1)
    tth, chi = LaueGeo.calc_uflab(xy[:, 0], xy[:, 1], calib['CCDCalibParameters'], pixelsize=calib['pixelsize'],
                                  kf_direction=calib.get('kf_direction', 'Z>0'))
    return np.array(IIM.ComputeGnomon_2([np.asarray(tth), np.asarray(chi)])).T


class GrainBrowser:
    """browser of the grains of find_grains() (interactive backend %matplotlib widget and ipywidgets):
    - left: map of the current grain (mean scaled intensity of its ROIs); hover: image index, grains lit;
      click: Laue pattern of this map point on the right (white +: point shown)
    - right: Laue pattern (default: image where the grain is brightest) with the ROIs of the grain (boxes of the
      ROI size) and the centers of the other ROIs (grey dots)
    - grain: slider and previous / next buttons; contrast of the Laue pattern; checkbox: Laue pattern (else the
      ROIs only, faster)
    - with detfile (calibration): ROIs in gnomonic coordinates (spots of a grain on lines: zone axes)
    - spots of the peak search of the image shown (its .cor file in corfolder, default: corfiles folder of the map
      in PROCESSED_DATA) inside the ROI boxes of the grain: green circles, and their indices in the .cor file (from
      0, as in the LaueTools GUI) listed to be copied (text box); spot_margin: pixels added around the ROI boxes for
      this search. .cor file of an image: in corfolder if given, else in the folder corfiles of the map in
      PROCESSED_DATA, else in a subfolder of the map folder in PROCESSED_DATA or RAW_DATA (e.g. img_CORfiles) with
      this file (the most recent)
    - info: nb of ROIs, area, centroid, brightest image, ROIs of the grain (index and center X, Y)
    Methods without the widgets: show_grain(k), show_image(imageindex), grain_spots()"""

    def __init__(self, grains: Dict[str, Any], results: Dict[str, Any], grain: int = 0, show_image: bool = True,
                 detfile: Optional[Union[str, Path]] = None, corfolder: Optional[Union[str, Path]] = None,
                 spot_margin: float = 0., figsize=None):
        import matplotlib.pyplot as plt
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Rectangle
        from LaueTools.scripts import roicountersplot as RCP
        self._Rectangle, self._PatchCollection = Rectangle, PatchCollection
        if not grains['grains']:
            raise ValueError('no grain: change the settings of find_grains()')
        self.grains, self.results, self.params = grains, results, results['params']
        self.display = RCP.MapDisplay(results)
        self.roicenters = np.asarray(self.params['roicenters'])
        self.box = (int(self.params['boxsize_X']), int(self.params['boxsize_Y']))
        self.grain, self.imageindex, self.boxes = None, None, None
        self.with_image = show_image
        self.corfolder = Path(corfolder) if corfolder is not None else None   # None: searched (_corfile_path())
        self._peaklists = {}   # image index: (path of the .cor file, peak list) read
        self.spot_margin = float(spot_margin)
        try:
            import ipywidgets as widgets
            from IPython.display import display
            interactive = 'inline' not in plt.get_backend().lower()
        except ImportError:
            interactive = False
        self.gnomonic = gnomonic_coordinates(self.roicenters, detfile) if detfile is not None else None
        ncols = 2 if self.gnomonic is None else 3
        with plt.ioff() if interactive else _nullcontext():
            self.fig, axes = plt.subplots(1, ncols, figsize=figsize or ((10.5, 5.2) if ncols == 2 else (13.5, 5.2)),
                                          gridspec_kw={'width_ratios': [1, 1.6, 1.3][:ncols]})
        if interactive:   # widgets only with an interactive figure (ipympl canvas is a widget)
            interactive = isinstance(self.fig.canvas, widgets.DOMWidget)
        self.axmap, self.axdet = axes[0], axes[1]
        self.axgno, self.gnodots = (axes[2], None) if self.gnomonic is not None else (None, None)
        if self.axgno is not None:
            self.axgno.scatter(*self.gnomonic.T, s=1, c='tab:blue', alpha=0.25)
            self.axgno.set_aspect('equal')
            self.axgno.set_xlabel('gnomonic X', fontsize=8)
            self.axgno.set_ylabel('gnomonic Y', fontsize=8)
            self.axgno.set_title(f'gnomonic projection ({Path(detfile).name})', fontsize=10)
        score = grains['score']
        self.immap = self.axmap.imshow(self.display.data(score[:, 0]), origin='lower', cmap='magma', vmin=0, vmax=1,
                                       interpolation='nearest')
        self.fig.colorbar(self.immap, ax=self.axmap, fraction=0.05, pad=0.02, label='mean scaled intensity')
        self.axmap.set_xlabel(self.display.xlabel, fontsize=8)
        self.axmap.set_ylabel(self.display.ylabel, fontsize=8)
        self.mark, = self.axmap.plot([], [], '+', color='w', ms=12, mew=2)
        self.axmap.format_coord = self._format_coord
        # detector: Laue pattern (if shown) under the ROIs
        nx, ny = self._detector_size()
        self.imdet = self.axdet.imshow(np.zeros((ny, nx)), cmap='gray_r', interpolation='nearest',
                                       extent=(-0.5, nx - 0.5, ny - 0.5, -0.5))
        self.axdet.scatter(*self.roicenters.T, s=0.5, c='tab:blue', alpha=0.12)   # all the ROI centers
        self.corspots = self.axdet.scatter([], [], s=70, facecolor='none', edgecolor='lime', lw=1.3)
        self.axdet.set_xlim(-0.5, nx - 0.5)
        self.axdet.set_ylim(ny - 0.5, -0.5)
        self.axdet.set_xlabel('X (pixel)', fontsize=8)
        self.axdet.set_ylabel('Y (pixel)', fontsize=8)
        self.fig.tight_layout()
        self.interactive = interactive
        if interactive:
            ngrains = len(grains['grains'])
            self.w_grain = widgets.IntSlider(value=grain, min=0, max=ngrains - 1, description='grain',
                                             continuous_update=False, layout=widgets.Layout(width='45%'))
            self.w_prev = widgets.Button(description='◀', layout=widgets.Layout(width='40px'))
            self.w_next = widgets.Button(description='▶', layout=widgets.Layout(width='40px'))
            self.w_image = widgets.Checkbox(value=show_image, description='Laue pattern', indent=False)
            self.w_contrast = widgets.FloatRangeSlider(value=[0, 1], min=0, max=1, step=0.001,
                                                       description='contrast', readout_format='.0f',
                                                       continuous_update=False, layout=widgets.Layout(width='45%'))
            self.w_info = widgets.HTML()
            self.w_spots = widgets.Textarea(value='', description='.cor spots', placeholder='spot indices',
                                            layout=widgets.Layout(width='98%', height='60px'))
            self.w_grain.observe(lambda change: self.show_grain(change['new']), names='value')
            self.w_prev.on_click(lambda _: setattr(self.w_grain, 'value', max(self.w_grain.value - 1, 0)))
            self.w_next.on_click(lambda _: setattr(self.w_grain, 'value', min(self.w_grain.value + 1, ngrains - 1)))
            self.w_image.observe(self._on_image_checkbox, names='value')
            self.w_contrast.observe(lambda change: self.imdet.set_clim(*change['new']) or self.fig.canvas.draw_idle(),
                                    names='value')
            self.fig.canvas.mpl_connect('button_press_event', self._on_click)
            self.fig.canvas.header_visible = False
            display(widgets.VBox([widgets.HBox([self.w_prev, self.w_grain, self.w_next, self.w_image]),
                                  self.fig.canvas, self.w_contrast, self.w_spots, self.w_info]))
        self.show_grain(grain)

    def _detector_size(self):
        """(nb pixels X, Y) of the detector (from an image, else from the ROI centers)"""
        try:
            from LaueTools import dict_LaueTools as DictLT
            ny, nx = DictLT.dict_CCD[self.params['CCDLabel']][0][:2]
            return int(nx), int(ny)
        except (KeyError, IndexError, TypeError, ValueError):
            return int(self.roicenters[:, 0].max()) + 1, int(self.roicenters[:, 1].max()) + 1

    def _format_coord(self, x, y):
        pos = self.display.position(x, y)
        if pos is None or pos[0] is None:
            return ''
        k, ifast, islow = pos
        score = self.grains['score']
        lit = [f'{g}' for g in np.flatnonzero(self.grains['lit'][k])]
        return (f'image {int(self.display.imageindices[k])} (fast {ifast}, slow {islow}) | grain {self.grain}: '
                f'{score[k, self.grain]:.2f} | grains lit: {", ".join(lit) or "-"} (click: its Laue pattern)')

    def _on_click(self, event):
        if event.inaxes is self.axmap and event.button == 1 and self.fig.canvas.toolbar.mode == '':
            imageindex = self.display.imageindex(event.xdata, event.ydata)
            if imageindex is not None:
                self.show_image(imageindex)

    def _on_image_checkbox(self, change):
        self.with_image = change['new']
        self.show_image(self.imageindex)

    def show_grain(self, k: int):
        """map and ROIs of grain k, Laue pattern of the image where it is brightest"""
        self.grain = int(k)
        g = self.grains['grains'][self.grain]
        self.immap.set_data(self.display.data(self.grains['score'][:, self.grain]))
        self.axmap.set_title(f"grain {self.grain}: {g['nbrois']} ROIs, {g['area']} points", fontsize=10)
        if self.boxes is not None:
            self.boxes.remove()
        bx, by = self.box
        self.boxes = self._PatchCollection([self._Rectangle((x - bx - 0.5, y - by - 0.5), 2 * bx + 1, 2 * by + 1)
                                            for x, y in g['roicenters']], facecolor='none', edgecolor='red', lw=1.2)
        self.axdet.add_collection(self.boxes)
        if self.axgno is not None:
            if self.gnodots is not None:
                self.gnodots.remove()
            self.gnodots = self.axgno.scatter(*self.gnomonic[g['rois']].T, s=30, facecolor='none', edgecolor='red',
                                              lw=1.5)
        self.show_image(g['best_image'])

    def show_image(self, imageindex: int):
        """Laue pattern of an image of the map (if shown) with the ROIs of the current grain, info"""
        self.imageindex = int(imageindex)
        g = self.grains['grains'][self.grain]
        if self.with_image:
            image = np.asarray(read_image(self.params, self.imageindex), dtype=float)
            self.imdet.set_data(image)
            lo, hi = (float(v) for v in np.percentile(image, (1, 99.8)))
            self.imdet.set_clim(lo, hi)
            if self.interactive:
                top = float(max(np.percentile(image, 99.99), hi + 1))
                with self.w_contrast.hold_trait_notifications():
                    self.w_contrast.max = top
                    self.w_contrast.step = max(top / 2000, 0.01)
                    self.w_contrast.value = [lo, hi]
            title = f'image {self.imageindex}'
        else:
            self.imdet.set_data(np.zeros(self.imdet.get_array().shape))
            title = 'ROIs'
        k = int(np.flatnonzero(self.display.imageindices == self.imageindex)[0]) \
            if np.any(self.display.imageindices == self.imageindex) else None
        if k is not None:
            dimfast = self.display.mapdimensions[0]
            ifast, islow = k % dimfast, k // dimfast
            self.mark.set_data([islow], [ifast]) if self.display.transposed else self.mark.set_data([ifast], [islow])
            value = f", grain value {self.grains['score'][k, self.grain]:.2f}"
        else:
            value = ''
        spots, per_roi, corfile = self.grain_spots()
        xy = np.array([self._peaklists[self.imageindex][1][i, :2] - 1 for i in spots]) if spots else np.zeros((0, 2))
        self.corspots.set_offsets(xy)   # (.cor positions start at (1, 1))
        best = ' (brightest)' if self.imageindex == g['best_image'] else ''
        self.axdet.set_title(f"{title}{best}{value}: {g['nbrois']} ROIs of grain {self.grain} (red boxes)", fontsize=10)
        self.fig.canvas.draw_idle()
        if self.interactive:
            rois = ', '.join(f'{int(i)} ({x}, {y})' for i, (x, y) in zip(g['rois'], g['roicenters']))
            self.w_spots.value = str(spots) if corfile is not None else ''
            if corfile is None:
                spotinfo = (f'no .cor file of image {self.imageindex} found (folder corfiles of the map, or a '
                            f'subfolder of the map in PROCESSED_DATA or RAW_DATA; else give corfolder=...)')
            else:
                withspot = sum(1 for v in per_roi.values() if v)
                details = ', '.join(f'{roi}: {v}' for roi, v in per_roi.items() if v)
                spotinfo = (f"spots of <b>{corfile}</b> in the {g['nbrois']} ROIs of grain {self.grain} "
                            f"({withspot} ROIs with a spot, green circles, list in the box above), indices in the "
                            f".cor file:<br>"
                            f"<code style='user-select: all'>{spots}</code><br>spots of each ROI: {details or '-'}")
            self.w_info.value = (f"<b>grain {self.grain}</b> / {len(self.grains['grains'])}: <b>{g['nbrois']} ROIs</b>, "
                                 f"area {g['area']} points, centroid (fast, slow) ({g['centroid'][0]:.1f}, "
                                 f"{g['centroid'][1]:.1f}), brightest image {g['best_image']}, image shown "
                                 f"{self.imageindex}<br>{spotinfo}<br>ROIs (index (X, Y)): {rois}")

    def _peaklist(self, imageindex: int):
        """(path, peak list (X, Y ... in the order of the file)) of the .cor file of an image, (None, None) if none"""
        if imageindex not in self._peaklists:
            found = self._corfile_path(imageindex)
            peaklist = None
            if found is not None:
                from LaueTools import map_workflow as MW
                _, nbpeaks, peaklist = MW._read_peaklist_file((imageindex, str(found)))
                peaklist = peaklist if nbpeaks > 0 else np.zeros((0, 2))
            self._peaklists[imageindex] = (found, peaklist)
        return self._peaklists[imageindex]

    def _corfile_path(self, imageindex: int) -> Optional[Path]:
        """.cor file of an image: corfolder (or its subfolders) if given, else folder corfiles of the map in
        PROCESSED_DATA (or its subfolders), else the most recent one in the subfolders of the map folders in
        PROCESSED_DATA and RAW_DATA (e.g. img_CORfiles, datfiles_notebook)"""
        name = f"{self.params['prefix']}{imageindex:0{self.params.get('nbdigits', 4)}d}.cor"
        if self.corfolder is not None:
            roots = [self.corfolder]
        else:
            roots = []
            try:
                from LaueTools import map_workflow as MW
                processed = MW.processed_folder(self.params['folder'])
                roots = [processed / 'corfiles']
            except (ValueError, KeyError):
                processed = None
        for root in roots:
            for candidate in [root / name] + sorted(root.glob(f'*/{name}')):
                if candidate.exists():
                    return candidate
        if self.corfolder is not None:
            return None
        if not hasattr(self, '_corfolders'):   # subfolders of the map with .cor files (searched once)
            folders = []
            for base in [processed, Path(self.params['folder'])]:
                if base is not None and base.is_dir():
                    folders += [d for d in base.iterdir() if d.is_dir() and '_previous_' not in d.name]
            self._corfolders = folders
        found = [d / name for d in self._corfolders if (d / name).exists()]
        return max(found, key=lambda path: path.stat().st_mtime) if found else None

    def grain_spots(self, imageindex: Optional[int] = None, grain: Optional[int] = None):
        """spots of the .cor file of an image (default: image shown) inside the ROI boxes of a grain (default: grain
        shown). Returns (sorted list of their indices in the .cor file (from 0, as in the LaueTools GUI), {ROI index:
        indices of its spots, nearest to the ROI center first}, path of the .cor file (None: no file))"""
        imageindex = self.imageindex if imageindex is None else int(imageindex)
        g = self.grains['grains'][self.grain if grain is None else int(grain)]
        corfile, peaklist = self._peaklist(imageindex)
        if corfile is None:
            return [], {}, None
        xy = peaklist[:, :2] - 1. if len(peaklist) else np.zeros((0, 2))   # .cor positions start at (1, 1)
        bx, by = self.box[0] + 0.5 + self.spot_margin, self.box[1] + 0.5 + self.spot_margin
        per_roi = {}
        for roi, (xc, yc) in zip(g['rois'], g['roicenters']):
            inside = np.flatnonzero((np.abs(xy[:, 0] - xc) <= bx) & (np.abs(xy[:, 1] - yc) <= by))
            dist = np.hypot(xy[inside, 0] - xc, xy[inside, 1] - yc)
            per_roi[int(roi)] = [int(i) for i in inside[np.argsort(dist)]]
        spots = sorted({i for v in per_roi.values() for i in v})
        return spots, per_roi, str(corfile)
