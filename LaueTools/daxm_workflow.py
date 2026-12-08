#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
daxm_workflow: workflows of DAXM wire scans driven by a YAML configuration file
(template: LaueTools/notebooks/x_daxm/config_template.yaml), from a notebook, the command line, in
this process or as a job on this machine or on a SLURM partition (scripts/workflowlauncher).

Workflows:
    quickdaxm: depth of the Laue spots of a wire scan from the dips of their intensity profile,
        with the wires trajectory parameters of a .calib file (see LaueTools/Daxm/quickdaxm.py)
    reconstruction: intensity of the pixels around the quick daxm spots as a function of the depth of their source
        (see LaueTools/Daxm/daxmrec.py), depth slices and their indexation

From a notebook::

    import LaueTools.daxm_workflow as DW
    cfg = DW.new_config('configs/myscan.yaml', scanfile='..._calib.scan', calibfile='....calib')
    # or, without .scan file:  hdf5_scan=('/data/.../<dataset>/<dataset>.h5', 1), detfile='....det'
    results = DW.run_quickdaxm(cfg, resource='magnifix')      # or 'kernel', 'local'
    files = DW.write_quickdaxm_files(cfg, results)            # .cor with depth column, .cor per slice

Command line::

    python -m LaueTools.daxm_workflow quickdaxm configs/myscan.yaml --resource magnifix   # whole node (192 cpus)
"""
__author__ = "Jean-Sebastien Micha, CRG-IF BM32 @ ESRF"

import argparse
import contextlib
import copy
import io
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

from LaueTools import generaltools as GT
from LaueTools import IOLaueTools as IOLT
from LaueTools.Daxm import quickdaxm as QD

TEMPLATE_CONFIG = Path(__file__).parent / 'notebooks' / 'x_daxm' / 'config_template.yaml'

DEFAULT_CONFIG = {
    'name': 'daxm scan',
    'description': '',
    'scan': {'image_folder': None, 'prefix': 'img_', 'suffix': '.tif', 'nbdigits': 4, 'first_image_index': 0,
             'nb_images': None, 'CCDLabel': 'sCMOS', 'nbframes_per_file': 1, 'hdf5_file': None,
             'scan_number': None, 'hdf5_node': None, 'wire_motor': 'zf', 'wire_start': None, 'wire_stop': None,
             'frame_offset': None},
    'detector': {'detfile': None},
    'wires': {'calibfile': None, 'yref': 0.},
    'sample': {'tilt': 40., 'detector_offset': 'auto'},
    'output': {'folder': None},
    'quickdaxm': {**QD.DEFAULT_PARAMS, 'slice_step': 5., 'slice_thickness': None, 'slice_min_spots': 6},
    'wirescalib': {'nb_wires': None, 'var': ['h', 'p0', 'f1', 'R'], 'ybeam': 0., 'fluo_element': 'Ge',
                   'fluo_thickness': 0.3, 'monitor_offset': None, 'fluo_layer': None, 'fluo_layer_max': 0.08,
                   'fluo_layer_fixed': False},
}

_PATH_KEYS = (('scan', 'image_folder'), ('scan', 'hdf5_file'), ('detector', 'detfile'),
              ('wires', 'calibfile'), ('output', 'folder'), ('quickdaxm', 'peaklist'), ('quickdaxm', 'rois'))


# --------------------------------------------------------------------------------------
#  CONFIGURATION
# --------------------------------------------------------------------------------------
def _key_path(name: str, tree: dict = DEFAULT_CONFIG) -> tuple:
    """path of keys of parameter name in the configuration (e.g. 'detfile' -> ('detector', 'detfile'))"""
    if name in tree and not isinstance(tree[name], dict):
        return (name,)
    found = [(section, name) for section, values in tree.items() if isinstance(values, dict) and name in values]
    if len(found) != 1:
        raise KeyError(f"unknown parameter '{name}'" if not found else f"ambiguous parameter '{name}'")
    return found[0]


def _expand(path, folder: Path) -> str:
    path = Path(os.path.expandvars(os.path.expanduser(str(path))))
    return str(path if path.is_absolute() else (folder / path).resolve())


def mirror_folder(image_folder: Union[str, Path]) -> str:
    """default results folder: <PROCESSED_DATA mirror of image_folder>/daxm"""
    parts = list(Path(image_folder).parts)
    if 'RAW_DATA' in parts:
        parts[len(parts) - 1 - parts[::-1].index('RAW_DATA')] = 'PROCESSED_DATA'
    return str(Path(*parts) / 'daxm')


def load_config(configfile: Union[str, Path]) -> dict:
    """read a daxm YAML configuration file: default values added, paths made absolute"""
    configfile = Path(configfile).resolve()
    with open(configfile, 'r') as f:
        usercfg = yaml.safe_load(f) or {}
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for key, value in usercfg.items():
        if key == 'quickdaxm' and value:   # former names of parameters (e.g. coresize -> boxsize_probe)
            value = {QD.PARAM_ALIASES.get(name, name): v for name, v in value.items()}
        if isinstance(cfg.get(key), dict):
            unknown = set(value or {}) - set(cfg[key])
            if unknown:
                raise KeyError(f"unknown parameter(s) {sorted(unknown)} in section '{key}' of {configfile}")
            cfg[key].update(value or {})
        else:
            cfg[key] = value
    for section, key in _PATH_KEYS:
        value = cfg[section][key]
        if value is not None and not (key == 'peaklist' and str(value).lower() == 'auto'):
            cfg[section][key] = _expand(value, configfile.parent)
    GT.relocate_config_paths(cfg, [(s, k) for s, k in _PATH_KEYS if k != 'peaklist' or str(cfg[s][k]).lower() != 'auto'],
                             configfile)   # file written on another computer (data copied)
    if cfg['output']['folder'] is None and cfg['scan']['image_folder']:
        cfg['output']['folder'] = mirror_folder(cfg['scan']['image_folder'])
    cfg['configfile'] = str(configfile)
    return cfg


def _yaml_value(value) -> str:
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, (Path, np.str_)):
        value = str(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        value = [v.item() if isinstance(v, np.generic) else v for v in value]
    return yaml.safe_dump(value, default_flow_style=True, width=10000).strip().removesuffix('...').strip()


def _update_text(text: str, changes: Dict[str, Any]) -> str:
    """set the values of parameters in the text of a YAML file, keeping its comments"""
    lines = text.split('\n')
    for name, value in changes.items():
        path = _key_path(name)
        section = None if len(path) == 1 else path[0]
        current = None
        for k, line in enumerate(lines):
            top = re.match(r'^(\w+):', line)
            if top:
                current = top.group(1)
            indent = '' if section is None else r'\s+'
            match = re.match(rf'^({indent}{re.escape(path[-1])}:)(\s*)(.*?)(\s+#.*)?$', line)
            if match and (section is None and current == path[-1] or section is not None and current == section):
                lines[k] = f"{match.group(1)} {_yaml_value(value)}{match.group(4) or ''}"
                break
        else:   # parameter not in the file: added at the end of its section
            if section is None:
                lines.append(f'{name}: {_yaml_value(value)}')
            else:
                start = next((k for k, line in enumerate(lines) if line.startswith(f'{section}:')), None)
                if start is None:
                    lines += [f'{section}:', f'  {path[-1]}: {_yaml_value(value)}']
                else:
                    stop = next((k for k in range(start + 1, len(lines)) if re.match(r'^\S', lines[k])
                                 and not lines[k].startswith('#')), len(lines))
                    while stop > start + 1 and (not lines[stop - 1].strip() or lines[stop - 1].startswith('#')):
                        stop -= 1
                    lines.insert(stop, f'  {path[-1]}: {_yaml_value(value)}')
    return '\n'.join(lines)


def scan_parameters_from_scanfile(scanfile: Union[str, Path]) -> Dict[str, Any]:
    """scan and detector parameters of a .scan file (json) of the DAXM GUI or of the wires calibration notebook"""
    with open(scanfile, 'r') as f:
        scan = json.load(f)
    from LaueTools import dict_LaueTools as DictLT
    suffix = '.' + str(DictLT.dict_CCD[scan['CCDType']][7]).lstrip('.')
    start, stop, nbsteps = scan['scanCmd'][:3]
    return {'image_folder': scan['imageFolder'], 'prefix': scan['imagePrefix'], 'suffix': suffix,
            'nbdigits': scan['imageDigits'], 'first_image_index': scan['imageFirstIndex'],
            'nb_images': int(nbsteps) + 1, 'CCDLabel': scan['CCDType'],
            'hdf5_file': scan['specFile'] if scan.get('filetype') == 'hdf5' else None,
            'scan_number': scan.get('scanNumber'),
            'hdf5_node': f"{scan['hdf5scanId']}.1" if scan.get('hdf5scanId') else None,
            'wire_start': start, 'wire_stop': stop,
            'detfile': scan['detCalib'] if isinstance(scan['detCalib'], str) else None,
            'name': scan.get('hdf5scanId') or Path(scanfile).stem}


def scan_parameters_from_hdf5(hdf5_file: Union[str, Path], scan_number: int = 1,
                              CCDLabel: Optional[str] = None, point: Optional[int] = None) -> Dict[str, Any]:
    """scan parameters of wire scan scan_number (ascan, dscan: step by step, or fscan: continuous, of the wire
    motor zf or yf; positions of measurement/<motor>: for fscan the middle of each exposure) read in the BLISS hdf5
    file of its dataset (<dataset>/<dataset>.h5, images in <dataset>/scanXXXX)

    :param CCDLabel: default: EIGER_4MCdTe for .h5 images (EIGER_4MCdTestack if all images are in one file),
        sCMOS for .tif images
    :param point: sample point of a map whose fast motor is the wire (fscan2d <sample motor> ... zf ..., see
        list_point_scans()): its wire scan, frames point * nb ... (point + 1) * nb - 1 (nb wire positions per point)
    """
    import glob
    import h5py
    hdf5_file = Path(hdf5_file)
    with h5py.File(hdf5_file, 'r', locking=False) as f:
        node = f[f'{int(scan_number)}.1']
        command = node['title'][()]
        command = (command.decode() if isinstance(command, bytes) else str(command)).split()
        offset = None
        if point is not None:
            match = _POINT_SCANS.match(' '.join(command))
            if not match:
                raise ValueError(f"scan {scan_number} of {hdf5_file} is not a map of wire scans (fscan2d <sample "
                                 f"motor> ... zf ...): {' '.join(command)}")
            motor, nb_wire = match.group(5), int(match.group(8))
            offset = int(point) * nb_wire
            positions = node[f'measurement/{motor}'][offset:offset + nb_wire]
            if len(positions) < nb_wire:
                raise ValueError(f'point {point} of scan {scan_number} of {hdf5_file}: incomplete (interrupted scan)')
        else:
            motor = command[1]
            if not _WIRE_SCAN.match(' '.join(command) + ' '):   # (same rule as list_wire_scans())
                raise ValueError(f"scan {scan_number} of {hdf5_file} is not a wire scan: {' '.join(command)}")
            positions = node[f'measurement/{motor}'][()]
    image_folder = hdf5_file.parent / f'scan{int(scan_number):04d}'
    # image files <prefix><digits>.<h5, tif...>: most frequent prefix (other files may be in the folder)
    matches = [re.match(r'^(.*?)(\d+)(\.(?:h5|tif|tiff|edf|mccd))$', os.path.basename(path))
               for path in sorted(glob.glob(str(image_folder / '*')))]
    matches = [m for m in matches if m]
    if not matches:
        raise FileNotFoundError(f'no image in {image_folder}')
    prefixes = [m.group(1) + m.group(3) for m in matches]
    main = max(set(prefixes), key=prefixes.count)
    matches = [m for m, key in zip(matches, prefixes) if key == main]
    files = [m.group(0) for m in matches]
    prefix, digits, suffix = matches[0].groups()
    nb_frames = len(positions) if offset is None else None
    if nb_frames is None:   # all the frames of the map
        with h5py.File(hdf5_file, 'r', locking=False) as f:
            nb_frames = f[f'{int(scan_number)}.1/measurement/{motor}'].shape[0]
    stacked = suffix == '.h5' and len(files) < nb_frames
    if CCDLabel is None:
        CCDLabel = ('EIGER_4MCdTestack' if stacked else 'EIGER_4MCdTe') if suffix == '.h5' else 'sCMOS'
    nbframes = int(np.ceil(nb_frames / len(files))) if stacked else 1
    first = 0 if stacked else int(digits)
    name = f'{hdf5_file.stem}_{int(scan_number)}'
    if offset is not None:
        first += offset
        name += f'_p{int(point):03d}'
    return {'image_folder': str(image_folder), 'prefix': prefix, 'suffix': suffix, 'nbdigits': len(digits),
            'first_image_index': first, 'nb_images': len(positions),
            'CCDLabel': CCDLabel, 'nbframes_per_file': nbframes, 'hdf5_file': str(hdf5_file),
            'scan_number': int(scan_number), 'wire_motor': motor, 'wire_start': float(positions[0]),
            'wire_stop': float(positions[-1]), 'frame_offset': offset, 'name': name}


# wire scan command: ascan / fscan / dscan of a wire motor
_WIRE_SCAN = re.compile(r'^\s*(ascan|fscan|dscan)\s+(zf|yf)\s')


def _words_match(text: str, pattern: Optional[str]) -> bool:
    """all the words of pattern are in text (case insensitive); a word starting with '-' must not be in it"""
    text = text.lower()
    for word in (pattern or '').lower().split():
        if word.startswith('-') and len(word) > 1:
            if word[1:] in text:
                return False
        elif word not in text:
            return False
    return True


def _wire_scans_of_dataset(hdf5_file: str) -> list:
    """wire scans of the hdf5 file of a dataset (file opened once)"""
    import h5py
    rows = []
    try:
        with h5py.File(hdf5_file, 'r', locking=False) as f:
            for node in f.keys():
                try:
                    scan = f[node]
                    title = scan['title'][()]
                    title = title.decode() if isinstance(title, bytes) else str(title)
                    match = _WIRE_SCAN.match(title)
                    if not match:
                        continue
                    motor = match.group(2)
                    start = scan['start_time'][()] if 'start_time' in scan else b''
                    end = scan['end_reason'][()] if 'end_reason' in scan else b''
                    npts = scan[f'measurement/{motor}'].shape[0] if f'measurement/{motor}' in scan else None
                except (KeyError, OSError, ValueError):
                    continue
                number = int(float(node))
                folder = os.path.join(os.path.dirname(hdf5_file), f'scan{number:04d}')
                try:
                    nbfiles = sum(1 for e in os.scandir(folder) if e.name.endswith(('.h5', '.tif', '.tiff', '.edf')))
                except OSError:
                    nbfiles = 0
                rows.append({'dataset': f'{Path(hdf5_file).stem}_{number}', 'scan': number, 'command': title,
                             'motor': motor, 'start': start.decode() if isinstance(start, bytes) else str(start),
                             'points': npts, 'image_files': nbfiles,
                             'end': end.decode() if isinstance(end, bytes) else str(end),
                             'image_folder': folder, 'hdf5_file': hdf5_file})
    except OSError:
        pass
    return rows


def list_wire_scans(raw_data_folder: Union[str, Path], contains: Optional[str] = None,
                    nb_cpus: Optional[int] = None, output_root: Optional[Union[str, Path]] = None,
                    verbose: bool = True):
    """table (pandas DataFrame) of the wire scans (ascan, fscan, dscan of zf or yf) of an experiment, read directly
    in the hdf5 files of the datasets (RAW_DATA/<sample>/<dataset>/<dataset>.h5), each file opened once, in
    parallel: a few seconds even for thousands of scans (the master hdf5 file of the experiment is not read)

    :param contains: filter of the datasets: words of the dataset file name (case insensitive), a word starting
        with '-' must not be in it, e.g. 'daxm -grid'
    :param output_root: root folder of the results (None: PROCESSED_DATA of the experiment), see workdir()
    :return: DataFrame sorted by start time, columns dataset (<dataset>_<scan>, as the name of the scan in the
        master file), scan, command, motor, start, points (recorded wire positions), image_files (in the scan
        folder), end, image_folder, hdf5_file, map and images (labels of the menu of WireScanSelector),
        workdir (folder of the results), done (results already there, see daxm_status())
    """
    import glob
    import multiprocessing
    import time
    import pandas as pd
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(str(raw_data_folder), '*', '*', '*.h5')))
    files = [path for path in files if os.path.basename(path)[:-3] == os.path.basename(os.path.dirname(path))
             and _words_match(os.path.basename(path)[:-3], contains)]
    nb_cpus = max(1, min(nb_cpus or 32, len(files) // 20 + 1, len(os.sched_getaffinity(0))))
    if nb_cpus == 1:
        rows = [row for path in files for row in _wire_scans_of_dataset(path)]
    else:
        with multiprocessing.Pool(nb_cpus) as pool:
            rows = [row for res in pool.map(_wire_scans_of_dataset, files) for row in res]
    table = pd.DataFrame(rows, columns=['dataset', 'scan', 'command', 'motor', 'start', 'points', 'image_files',
                                        'end', 'image_folder', 'hdf5_file'])
    table = table.sort_values('start').reset_index(drop=True)
    table['map'] = [f"{m} {'?' if p != p or p is None else int(p)} pts" for m, p in zip(table['motor'], table['points'])]
    table['images'] = [f'{n} file' + ('s' if n != 1 else '') for n in table['image_files']]
    table['workdir'] = [str(workdir(folder, output_root)) for folder in table['image_folder']]
    table['done'] = [daxm_status(folder) for folder in table['workdir']]
    table.attrs['output_root'] = output_root
    if verbose:
        print(f'{len(table)} wire scans in {len(files)} datasets of {raw_data_folder} ({time.time() - t0:.1f} s)')
    return table


def select_wire_scan(table, scan: Union[int, str]) -> Dict[str, Any]:
    """row of the table of list_wire_scans(): scan = index (left column) or dataset name (column 'dataset')"""
    if isinstance(scan, str):
        rows = table[table['dataset'] == scan]
        if not len(rows):
            raise KeyError(f"no wire scan named {scan!r} (column 'dataset')")
        return rows.iloc[0].to_dict()
    return table.loc[int(scan)].to_dict()


# map of sample points with a wire scan at each point: fscan2d <sample motor> start step nb <wire motor> start step nb
_POINT_SCANS = re.compile(r'^\s*fscan2d\s+(\w+)\s+(\S+)\s+(\S+)\s+(\d+)\s+(zf|yf)\s+(\S+)\s+(\S+)\s+(\d+)')


def _point_scans_of_dataset(args) -> list:
    """sample points of the fscan2d scans (sample motor x wire motor) of the hdf5 file of a dataset (worker of
    list_point_scans()): one row per point, its frames in the BLISS scan and its sample motors positions"""
    import h5py
    hdf5_file, motors = args
    rows = []
    try:
        with h5py.File(hdf5_file, 'r', locking=False) as f:
            for node in f.keys():
                try:
                    scan = f[node]
                    title = scan['title'][()]
                    title = title.decode() if isinstance(title, bytes) else str(title)
                    match = _POINT_SCANS.match(title)
                    if not match:
                        continue
                    outer, nb_points, wire, nb_wire = match.group(1), int(match.group(4)), match.group(5), \
                        int(match.group(8))
                    meas = scan['measurement']
                    wirepos = meas[wire][()] if wire in meas else None
                    if wirepos is None:
                        continue
                    nb_frames = len(wirepos)
                    start = scan['start_time'][()] if 'start_time' in scan else b''
                    start = start.decode() if isinstance(start, bytes) else str(start)
                    end = scan['end_reason'][()] if 'end_reason' in scan else b''
                    end = end.decode() if isinstance(end, bytes) else str(end)
                    pos0 = scan['instrument/positioners_start'] if 'instrument/positioners_start' in scan else {}
                    fixed = {}
                    for m in motors:
                        try:
                            fixed[m] = float(pos0[m][()]) if m in pos0 else np.nan
                        except (TypeError, ValueError):
                            fixed[m] = np.nan
                    outer_values = meas[outer][()] if outer in meas else None
                except (KeyError, OSError, ValueError):
                    continue
                number = int(float(node))
                folder = os.path.join(os.path.dirname(hdf5_file), f'scan{number:04d}')
                stem = Path(hdf5_file).stem
                for k in range(nb_points):
                    offset = k * nb_wire
                    if offset + nb_wire > nb_frames:   # interrupted scan: incomplete point left out
                        break
                    row = {'dataset': f'{stem}_{number}_p{k:03d}', 'line': f'{stem}_{number}', 'scan': number,
                           'point': k, 'frame_offset': offset, 'points': nb_wire, 'command': title, 'motor': wire,
                           'start': start, 'end': end, 'image_folder': folder, 'hdf5_file': hdf5_file,
                           'outer_motor': outer}
                    row.update(fixed)
                    if outer_values is not None:
                        row[outer] = float(np.mean(outer_values[offset:offset + nb_wire]))
                    rows.append(row)
    except OSError:
        pass
    return rows


def list_point_scans(raw_data_folder: Union[str, Path], contains: Optional[str] = None,
                     motors: Sequence[str] = ('xps', 'yps', 'zps', 'xech', 'yech', 'zech'),
                     nb_cpus: Optional[int] = None, output_root: Optional[Union[str, Path]] = None,
                     verbose: bool = True):
    """table (pandas DataFrame) of the sample points of the maps whose fast motor is the wire (fscan2d <sample motor>
    ... zf ...: one wire scan per sample point in one BLISS scan, e.g. a line of points across a pillar), read in the
    hdf5 files of the datasets: one row per point, usable as the table of list_wire_scans() by config_for_point()

    :param contains: filter of the datasets (words of the dataset file name, '-word': not in it)
    :param motors: sample motors whose positions are given (start of the scan; the motor of the map: mean over the
        frames of the point)
    :return: DataFrame sorted by start time then point: dataset (<dataset>_<scan>_p<point>), line (<dataset>_<scan>),
        scan, point, frame_offset (first frame of the point in the BLISS scan), points (wire positions of the point),
        command, motor (wire motor), start, end, image_folder, hdf5_file, outer_motor, the motors positions, workdir
        (<PROCESSED_DATA mirror of the scan folder>/daxm/point_<point>), done (results already there)
    """
    import glob
    import multiprocessing
    import time
    import pandas as pd
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(str(raw_data_folder), '*', '*', '*.h5')))
    files = [path for path in files if os.path.basename(path)[:-3] == os.path.basename(os.path.dirname(path))
             and _words_match(os.path.basename(path)[:-3], contains)]
    tasks = [(path, tuple(motors)) for path in files]
    nb_cpus = max(1, min(nb_cpus or 32, len(files) // 10 + 1, len(os.sched_getaffinity(0))))
    if nb_cpus == 1:
        rows = [row for task in tasks for row in _point_scans_of_dataset(task)]
    else:
        with multiprocessing.Pool(nb_cpus) as pool:
            rows = [row for res in pool.map(_point_scans_of_dataset, tasks) for row in res]
    table = pd.DataFrame(rows)
    if not len(table):
        if verbose:
            print(f'no fscan2d map with a wire motor in {len(files)} datasets of {raw_data_folder}')
        return table
    table = table.sort_values(['start', 'point']).reset_index(drop=True)
    table['workdir'] = [str(workdir(folder, output_root) / f'point_{k:03d}')
                        for folder, k in zip(table['image_folder'], table['point'])]
    table['done'] = [daxm_status(folder) for folder in table['workdir']]
    table.attrs['output_root'] = output_root
    if verbose:
        print(f"{len(table)} sample points in {table['line'].nunique()} maps (fscan2d with a wire motor) of "
              f"{len(files)} datasets of {raw_data_folder} ({time.time() - t0:.1f} s)")
    return table


def config_for_point(points, index, detfile: Optional[Union[str, Path]] = 'auto', calibfile=None,
                     verbose: bool = True, **changes) -> dict:
    """write (or update) the configuration file <workdir>/configs/daxm.yaml of a sample point of the table of
    list_point_scans() (its wire scan: frames frame_offset ... frame_offset + points - 1 of its BLISS scan) and return
    the configuration (see new_config(): an existing file is kept, only the given parameters are updated)

    :param detfile: 'auto' (the .det file of the experiment acquired last before the point, see detfile_for_scan()),
        path, or None (keep the value of the existing file)
    :param calibfile: path of a .calib file (e.g. made with the wire scan of the volume, notebook 1), or None (dips only)
    :param changes: other parameters by name, e.g. ybeam_range=[-30, 60]
    """
    row = points.loc[index]
    configfile = Path(row['workdir']) / 'configs' / 'daxm.yaml'
    if str(detfile) == 'auto':
        detfile = detfile_for_scan(points, index, verbose)
    params = scan_parameters_from_hdf5(row['hdf5_file'], int(row['scan']), point=int(row['point']))
    if detfile is not None:
        changes['detfile'] = str(detfile)
    if calibfile is not None:
        changes['calibfile'] = str(calibfile)
    changes['folder'] = str(row['workdir'])
    configfile.parent.mkdir(parents=True, exist_ok=True)
    fresh = not configfile.exists()
    cfg = new_config(configfile, **{**params, **changes}) if fresh else new_config(
        configfile, **{**{k: v for k, v in params.items() if k != 'name'}, **changes})
    return cfg


def workdir(image_folder: Union[str, Path], output_root: Optional[Union[str, Path]] = None) -> Path:
    """folder of the DAXM results of a scan: <image folder with RAW_DATA replaced by PROCESSED_DATA (or output_root)>
    /daxm, e.g. PROCESSED_DATA/<sample>/<dataset>/scan0001/daxm"""
    parts = Path(image_folder).parts
    if 'RAW_DATA' not in parts:
        if output_root is None:
            raise ValueError(f'{image_folder} is not in a RAW_DATA folder: set OUTPUT_ROOT (folder of the results)')
        return Path(output_root) / Path(image_folder).name / 'daxm'
    k = len(parts) - 1 - parts[::-1].index('RAW_DATA')
    base = Path(*parts[:k], 'PROCESSED_DATA') if output_root is None else Path(output_root)
    return base.joinpath(*parts[k + 1:], 'daxm')


def daxm_status(folder: Union[str, Path]) -> str:
    """DAXM results already in the folder of the results of a scan (workdir()): 'config', 'quickdaxm',
    'slices:<n>' (.cor files of slices), 'wires:dips' (approximate wires from the dips of a reference crystal),
    'wires:fluo' (wires refined with the fluorescence), 'wires:envelope' (approximate wires from the envelope of the
    dips of the scan itself), 'calib:<n>' (.calib files of the former notebooks)"""
    folder = Path(folder)
    status = []
    if (folder / 'configs' / 'daxm.yaml').exists():
        status.append('config')
    if (folder / 'quickdaxm.h5').exists():
        status.append('quickdaxm')
    slices = folder / 'depthslices'
    if slices.is_dir():
        status.append(f"slices:{sum(1 for p in slices.glob('*.cor'))}")
    wires = folder / 'wirescalib'
    if (wires / 'wires_from_dips.calib').exists():
        status.append('wires:dips')
    if wires.is_dir() and any(wires.glob('*_stage*.calib')):
        status.append('wires:fluo')
    if (wires / 'wires_from_envelope.calib').exists():
        status.append('wires:envelope')
    if (wires / 'wires_from_fluo.calib').exists():
        status.append('wires:fluo-crude')
    legacy = list(folder.parent.glob('calibration/*.calib'))   # 1_Pre_Calib_wire notebook, DAXM GUI
    if legacy:
        status.append(f'calib:{len(legacy)}')
    return ', '.join(status)


def refresh_status(table):
    """update the column 'done' of the table of list_wire_scans() (e.g. after analyses)"""
    table['done'] = [daxm_status(folder) for folder in table['workdir']]
    return table


def show_wire_scans(table, nmax: Optional[int] = None):
    """display the table of list_wire_scans() (main columns)"""
    from IPython.display import display
    import pandas as pd
    if not len(table):
        GT.printred('no wire scan: change SCAN_FILTER (or RAW_DATA_FOLDER)')
        return
    with pd.option_context('display.max_rows', nmax or len(table), 'display.max_colwidth', 70, 'display.width', 250):
        display(table[['dataset', 'start', 'command', 'points', 'images', 'end', 'done']])


def scan_index(table, scan) -> Optional[int]:
    """index of a scan in the table of list_wire_scans(): index (int) or dataset name (str). None or '': None (the
    scan is chosen in the menu)"""
    if isinstance(scan, str) and not scan.strip():
        scan = None
    if scan is None or isinstance(scan, (int, np.integer)):
        return None if scan is None else int(scan)
    found = [int(i) for i in table.index if table.loc[i, 'dataset'] == str(scan)]
    if not found:
        raise KeyError(f'no wire scan {scan!r} in the table (filter SCAN_FILTER?)')
    return found[-1]


def WireScanSelector(table, index=None, only_success: bool = False):
    """menu to choose a wire scan in the table of list_wire_scans() (filter, 'only SUCCESS'): the scan browser of
    the maps (map_workflow.ScanSelector) with the DAXM results in the menu lines ('done'). Selected: .index"""
    import LaueTools.map_workflow as MW

    class _Selector(MW.ScanSelector):
        def _on_count_files(self, change):   # nb of .cor files of the depth slices are in 'done' anyway
            refresh_status(self.maps)
            self._make_labels()
            self._apply_filter(None)

    return _Selector(table, scan_index(table, index), only_success=only_success, refresh=False)


def is_reference_scan(dataset: str) -> bool:
    """wire scan of a reference crystal for the wires calibration: Ge in the dataset name ('_Ge', '_ge', 'Ge_'...)"""
    return re.search(r'(^|_)ge', str(dataset), flags=re.IGNORECASE) is not None


def detfile_for_scan(table, index, verbose: bool = True) -> Optional[Path]:
    """detector calibration .det file of a wire scan of the table of list_wire_scans(): the last one acquired before
    the scan, else the closest one after it (see map_workflow.find_detfiles())"""
    import LaueTools.map_workflow as MW
    return MW.detfile_for_map(table, index, verbose=verbose)


def calib_for_scan(table, index, verbose: bool = True) -> Optional[Path]:
    """wires calibration (.calib file) for a wire scan of the table of list_wire_scans(): the one of a reference
    (Ge) wire scan of the same sample folder (RAW_DATA/<sample>/...) if any, else of the whole table; among them the
    one acquired last before the scan (else the closest after it), preferably refined with the fluorescence
    (wirescalib/*_stage<last>.calib), else a .calib file of the former notebooks (<scan folder>/calibration), else
    the approximate wires from the dips (wirescalib/wires_from_dips.calib). None if there is none"""
    import datetime
    start = datetime.datetime.fromisoformat(str(table.at[index, 'start']))

    def sample_folder(image_folder):
        parts = Path(image_folder).parts
        return parts[len(parts) - parts[::-1].index('RAW_DATA')] if 'RAW_DATA' in parts else None
    sample = sample_folder(table.at[index, 'image_folder'])
    candidates = []
    for i, row in table.iterrows():
        chosen = existing_calibration(row['workdir'])
        if chosen is not None:
            when = datetime.datetime.fromisoformat(str(row['start']))
            candidates.append((when, chosen, row['dataset'], sample_folder(row['image_folder']) == sample))
    if any(c[3] for c in candidates):
        candidates = [c for c in candidates if c[3]]
    elif candidates and verbose:
        GT.printyellow(f'no wires calibration of a reference (Ge) wire scan in the sample folder {sample}: '
                       'calibration of another sample folder (wires and sample positions may differ)')
    if not candidates:
        if verbose:
            GT.printyellow('no wires calibration (.calib) in the results of the wire scans of the table: '
                           'calibrate the wires with a reference (Ge) wire scan (STEP 4) or set CALIBFILE')
        return None
    before = sorted((c for c in candidates if c[0] <= start), key=lambda c: c[0], reverse=True)
    after = sorted((c for c in candidates if c[0] > start), key=lambda c: c[0])
    when, chosen, dataset, _ = (before + after)[0]
    if verbose:
        print(f"wires calibration: {chosen}\n  (of {dataset}, acquired {when.strftime('%Y-%m-%d %H:%M')}"
              f"{' before' if before else ' after'} the scan)")
    return chosen


def _sample_folder(image_folder) -> Optional[str]:
    """sample folder of an image folder RAW_DATA/<sample>/<dataset>/scanXXXX"""
    parts = Path(image_folder).parts
    return parts[len(parts) - parts[::-1].index('RAW_DATA')] if 'RAW_DATA' in parts else None


def _raw_data_folder(image_folder) -> Optional[Path]:
    parts = Path(image_folder).parts
    return Path(*parts[:len(parts) - parts[::-1].index('RAW_DATA')]) if 'RAW_DATA' in parts else None


def config_raw_data_folder(configfile: Union[str, Path]) -> Optional[Path]:
    """RAW_DATA folder of the wire scan of a daxm configuration file (CONFIG of the daxm notebooks)"""
    return _raw_data_folder(load_config(configfile)['scan']['image_folder'])


def existing_calibration(workdir: Union[str, Path]) -> Optional[Path]:
    """wires calibration already made with a wire scan (results folder workdir()), the best one: shifted to the depth
    zero of this sample (P0OffsetSlider: *_p0shift_*.calib, the most recent), else refined with the
    fluorescence (wirescalib/*_stage<n>.calib, the most recent), else a .calib file of the former notebooks
    (<scan folder>/calibration), else the approximate wires from the dips of a reference crystal
    (wires_from_dips.calib), else from the fluorescence dips of the sample (wires_from_fluo.calib), else from the
    envelope of the dips of the sample (wires_from_envelope.calib). None"""
    folder = Path(workdir)
    shifted = sorted((folder / 'wirescalib').glob('*_p0shift_*.calib'), key=lambda p: p.stat().st_mtime)
    stages = sorted((folder / 'wirescalib').glob('*_stage*.calib'), key=lambda p: p.stat().st_mtime)
    legacy = sorted(folder.parent.glob('calibration/*.calib'), key=lambda p: p.stat().st_mtime)
    for candidates in (shifted, stages, legacy, [folder / 'wirescalib' / 'wires_from_dips.calib'],
                       [folder / 'wirescalib' / 'wires_from_reference.calib'],
                       [folder / 'wirescalib' / 'wires_from_fluo.calib'],
                       [folder / 'wirescalib' / 'wires_from_envelope.calib']):
        existing = [p for p in candidates if p.exists()]
        if existing:
            return existing[-1]
    return None


def reference_wires(table, index, detfile: Optional[Union[str, Path]] = 'auto', nb_cpus: Optional[int] = None,
                    verbose: bool = True) -> Optional[Path]:
    """wires calibration of a reference (Ge) wire scan of the table of list_wire_scans(), computed if needed: its
    wires refined with the fluorescence if done (wirescalib/*_stage<last>.calib), else a .calib file of the former
    notebooks (<scan folder>/calibration), else its approximate wires from the dips of its Laue spots
    (wirescalib/wires_from_dips.calib), computed now if needed (quick daxm of the reference scan in this process, then
    approximate_wires(), with the parameters of the configuration file of the reference scan)"""
    row = table.loc[index]
    chosen = existing_calibration(row['workdir'])
    if chosen is None:
        if verbose:
            print(f"wires calibration from the reference wire scan {row['dataset']}: quick daxm of its dips, then "
                  'approximate wires')
        cfg = config_for_scan(table, index, detfile=detfile, calibfile=None, verbose=verbose)
        results = run_quickdaxm(cfg, resource='kernel', nb_cpus=nb_cpus)
        chosen = Path(approximate_wires(cfg, results, verbose=verbose)['calibfile'])
    if verbose:
        print(f"wires calibration: {chosen}\n  (of the reference wire scan {row['dataset']}, {row['start'][:16]})")
    return chosen


def write_wires(wires: Sequence[dict], path: Union[str, Path], u1: float = 0., u2: float = 0.,
                excluded_wires: Optional[Sequence[int]] = None) -> Path:
    """write wires parameters given by hand in a .calib file: list of dict per wire with h, p0 (mm), optional
    R (mm, default 0.025), f1, f2 (degrees, default 0), material (default W); u1, u2: trajectory angles (degrees)"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {'traj': {'u1': float(u1), 'u2': float(u2)},
               'wires': [{'material': w.get('material', 'W'), 'R': float(w.get('R', 0.025)), 'p0': float(w['p0']),
                          'h': float(w['h']), 'f1': float(w.get('f1', 0.)), 'f2': float(w.get('f2', 0.))}
                         for w in wires]}
    if excluded_wires:
        content['excluded_wires'] = sorted(int(w) for w in excluded_wires)
    path.write_text(json.dumps(content, indent=1))
    return path


def resolve_calibfile(table, index, calib='auto', detfile: Optional[Union[str, Path]] = 'auto',
                      nb_cpus: Optional[int] = None, verbose: bool = True) -> Optional[Path]:
    """wires calibration (.calib file) to use for the wire scan index of the table of list_wire_scans(), from calib:

    - 'auto': the calibration made with a wire scan of the same sample folder (RAW_DATA/<sample>) acquired last
      before the scan (else the closest after it), see existing_calibration() (e.g. with notebook 1_wires_calibration);
      else the reference (Ge) wire scan of the same sample folder, see reference_wires(): refined wires if done, else
      its approximate wires from its dips, computed if needed. Without reference scan in the sample folder: the most recent calibration of the
      wire scans of the table (calib_for_scan(), with a warning). None for a reference scan itself (its wires are
      calibrated from its own dips, STEP 4 of the notebook)
    - path of a .calib file
    - a reference wire scan: dataset name (e.g. 'Ge_wires_1') or index of the table: see reference_wires()
    - wires parameters given by hand: list of dict per wire (h, p0 in mm, optional R, f1, f2 in degrees), written in
      <results folder>/wirescalib/wires_manual.calib
    - None: no wires calibration (dips only, no depth)
    """
    row = table.loc[index]
    if calib is None:
        return None
    if isinstance(calib, (list, tuple)):
        return write_wires(calib, Path(row['workdir']) / 'wirescalib' / 'wires_manual.calib')
    if isinstance(calib, (int, np.integer)):
        return reference_wires(table, int(calib), detfile, nb_cpus, verbose)
    calib = str(calib)
    if calib == 'auto':
        if is_reference_scan(row['dataset']):
            return None
        sample = _sample_folder(row['image_folder'])
        # calibrations already made with wire scans of the same sample folder (reference crystal, or the sample itself
        # with notebook 1_wires_calibration)
        same = table[[_sample_folder(f) == sample for f in table['image_folder']]]
        calibrated = [int(i) for i in same.index if existing_calibration(same.at[i, 'workdir']) is not None]
        if calibrated:
            chosen = _closest_before(same.loc[calibrated], row['start'])
            path = existing_calibration(table.at[chosen, 'workdir'])
            if verbose:
                print(f"wires calibration: {path}\n  (made with the wire scan {table.at[chosen, 'dataset']} of the same "
                      f"sample folder, {table.at[chosen, 'start'][:16]})")
            return path
        references = table[[_sample_folder(f) == sample and is_reference_scan(d)
                            for f, d in zip(table['image_folder'], table['dataset'])]]
        if not len(references):   # (reference scans maybe not in the table: filter of the table)
            raw = _raw_data_folder(row['image_folder'])
            others = list_wire_scans(raw, contains=sample, output_root=table.attrs.get('output_root'), verbose=False)
            others = others[[_sample_folder(f) == sample and is_reference_scan(d)
                             for f, d in zip(others['image_folder'], others['dataset'])]]
            if len(others):
                return reference_wires(others, _closest_before(others, row['start']), detfile, nb_cpus, verbose)
            return calib_for_scan(table, index, verbose)
        return reference_wires(table, _closest_before(references, row['start']), detfile, nb_cpus, verbose)
    if os.path.exists(calib):
        return Path(calib)
    return reference_wires(table, scan_index(table, calib), detfile, nb_cpus, verbose)


def _closest_before(table, start: str) -> int:
    """index of the scan of the table acquired last before start (else the closest after it)"""
    import datetime
    when = datetime.datetime.fromisoformat(str(start))
    times = {int(i): datetime.datetime.fromisoformat(str(t)) for i, t in zip(table.index, table['start'])}
    before = [i for i in times if times[i] <= when]
    return max(before, key=times.get) if before else min(times, key=lambda i: times[i] - when)


def config_for_scan(table, index, detfile: Optional[Union[str, Path]] = 'auto',
                    calibfile='auto', nb_cpus: Optional[int] = None, verbose: bool = True, **changes) -> dict:
    """write (or update) the configuration file <workdir>/configs/daxm.yaml of a wire scan of the table of
    list_wire_scans() and return the configuration (see new_config(): an existing file is kept, only the given
    parameters are updated)

    :param detfile: 'auto' (detfile_for_scan()), path, or None (keep the value of the existing file)
    :param calibfile: wires calibration, see resolve_calibfile(): 'auto', path of a .calib file, reference (Ge) wire
        scan (dataset name or index of the table), list of wires parameters, or None (no wires calibration: dips only)
    :param changes: other parameters by name, e.g. ybeam_range=[-50, 150]
    """
    row = table.loc[index]
    configfile = Path(row['workdir']) / 'configs' / 'daxm.yaml'
    if str(detfile) == 'auto':
        detfile = detfile_for_scan(table, index, verbose)
    calibfile = resolve_calibfile(table, index, calibfile, detfile, nb_cpus, verbose)
    if detfile is not None:
        changes['detfile'] = str(detfile)
    changes['calibfile'] = None if calibfile is None else str(calibfile)
    changes['folder'] = str(row['workdir'])
    return new_config(configfile, hdf5_scan=(row['hdf5_file'], int(row['scan'])), **changes)


def scan_parameters_from_logfile(scandict: Dict[str, Any]) -> Dict[str, Any]:
    """scan parameters of a wire scan selected in the BLISS hdf5 logfile (dict returned by
    logfile_reader.H5file.build_dict_scan())"""
    if scandict.get('scantype') != 'daxm':
        raise ValueError(f"not a wire scan: {scandict.get('fullcommand')}")
    name = scandict['sample_dataset_scanindex']
    scan_number = int(name.rsplit('_', 1)[1])
    if scandict.get('localhdf5file') and os.path.exists(scandict['localhdf5file']):
        return {**scan_parameters_from_hdf5(scandict['localhdf5file'], scan_number, scandict.get('CCDLabel')),
                'name': name}
    command = str(scandict['fullcommand']).split()   # ascan zf start stop nbsteps time
    return {'image_folder': scandict['imagefolder'], 'prefix': scandict['prefix'],
            'suffix': '.' + scandict['suffix'].lstrip('.'), 'nb_images': int(scandict['mapdimensions'][0]),
            'CCDLabel': scandict['CCDLabel'], 'hdf5_file': scandict['localhdf5file'],
            'scan_number': scan_number, 'wire_motor': command[1],
            'wire_start': float(command[2]), 'wire_stop': float(command[3]), 'name': name}


def new_config(newfile: Union[str, Path], template: Optional[Union[str, Path]] = None,
               scanfile: Optional[Union[str, Path]] = None, scandict: Optional[dict] = None,
               hdf5_scan: Optional[tuple] = None, overwrite: bool = False, **changes) -> dict:
    """write (or update) a daxm configuration file and return the configuration

    - file does not exist: written from the template (default config_template.yaml of LaueTools, or the
      configuration file of another scan) with the parameters of the scan and the changes
    - file exists: kept (with your manual edits), only the given parameters are updated

    :param scanfile: .scan file (DAXM GUI or wires calibration notebook) giving the scan and detector parameters
    :param scandict: or scan selected in the BLISS logfile (logfile_reader.H5file.build_dict_scan())
    :param hdf5_scan: or (BLISS hdf5 file of the dataset, scan number), see scan_parameters_from_hdf5()
    :param changes: parameters by name, e.g. calibfile='....calib', detfile='....det', ybeam_range=[-50, 100]
    """
    newfile = Path(newfile)
    fromscan = {}
    if scanfile is not None:
        fromscan = scan_parameters_from_scanfile(scanfile)
    elif scandict is not None:
        fromscan = scan_parameters_from_logfile(scandict)
    elif hdf5_scan is not None:
        fromscan = scan_parameters_from_hdf5(*hdf5_scan)
    if newfile.exists() and not overwrite:
        text = newfile.read_text()
        fromscan = {key: value for key, value in fromscan.items() if key != 'name'}
    else:
        text = Path(template or TEMPLATE_CONFIG).read_text()
    allchanges = {key: value for key, value in {**fromscan, **changes}.items()
                  if not (value is None and key in fromscan and key not in changes)}
    newfile.parent.mkdir(parents=True, exist_ok=True)
    newfile.write_text(_update_text(text, allchanges))
    cfg = load_config(newfile)
    print(f'daxm configuration: {newfile}')
    return cfg


def record_calibration(cfg: dict, calibfile: Union[str, Path], verbose: bool = True) -> dict:
    """write the wires calibration calibfile (.calib, e.g. the result of notebook 1_wires_calibration) into the
    configuration file of the scan of cfg (wires: calibfile of cfg['configfile']; the other parameters and your edits
    are kept), so that this file is a complete CONFIG of the daxm notebooks. Returns the updated configuration"""
    calibfile = Path(calibfile)
    if not calibfile.is_file():
        raise FileNotFoundError(f'no wires calibration file {calibfile}')
    cfg = new_config(cfg['configfile'], calibfile=str(calibfile))
    if verbose:
        print(f"wires calibration recorded in {cfg['configfile']}: calibfile {calibfile}")
    return cfg


def check_config(cfg: dict, workflow: str = 'quickdaxm', verbose: bool = True) -> bool:
    """check files and parameters needed by a workflow"""
    errors, warnings = [], []
    scan = cfg['scan']
    if not scan['image_folder'] or not os.path.isdir(scan['image_folder']):
        errors.append(f"image_folder not found: {scan['image_folder']}")
    elif scan['nb_images']:
        first = QD.image_file(scan, 0)[0]
        if not os.path.exists(first):
            errors.append(f'first image not found: {first}')
    if not scan['nb_images']:
        errors.append('nb_images not set')
    detfile = cfg['detector']['detfile']
    needs_detfile = workflow != 'quickdaxm' or cfg['wires']['calibfile']   # dips only: no geometry
    if needs_detfile and (not detfile or not os.path.exists(detfile)):
        errors.append(f'detfile not found: {detfile}')
    hdf5 = scan['hdf5_file'] and os.path.exists(scan['hdf5_file']) and scan['scan_number'] is not None
    if not hdf5 and (scan['wire_start'] is None or scan['wire_stop'] is None):
        errors.append('wire positions: set hdf5_file and scan_number, or wire_start and wire_stop')
    elif not hdf5:
        warnings.append('hdf5_file not found: wire positions evenly spaced from wire_start to wire_stop')
    if workflow == 'quickdaxm':
        calibfile = cfg['wires']['calibfile']
        if not calibfile:
            warnings.append('no calibfile (wires calibration): dips only, no position along the beam')
        elif not os.path.exists(calibfile):
            errors.append(f'calibfile not found: {calibfile}')
        peaklist = cfg['quickdaxm']['peaklist']
        if str(peaklist).lower() != 'auto' and not os.path.exists(peaklist):
            errors.append(f'peaklist not found: {peaklist}')
    if verbose:
        for message in warnings:
            GT.printyellow('warning: ' + message)
        for message in errors:
            GT.printred('error: ' + message)
    return not errors


# --------------------------------------------------------------------------------------
#  QUICK DAXM
# --------------------------------------------------------------------------------------
CALIBRATION_MOTORS_FILE = 'calibration_motors.yaml'


def _calibration_workdir(source) -> Path:
    """results folder of the wire scan of a calibration: from a configuration (dict), a folder, or a .calib file
    (in <workdir>/wirescalib or <scan folder>/calibration)"""
    if isinstance(source, dict):
        return Path(source['output']['folder'])
    path = Path(source)
    if path.is_file() or path.suffix == '.calib':
        path = path.parent
    for folder in (path, *path.parents[:3]):
        if (folder / 'configs' / 'daxm.yaml').exists() or (folder / CALIBRATION_MOTORS_FILE).exists():
            return folder
    return path


def calibration_motors(source, scan: Optional[Dict[str, Any]] = None, write: bool = True,
                       redo: bool = False) -> Optional[Dict[str, Any]]:
    """motor positions of the wire scan of a wires calibration (sample motors xps, yps, zps ... at the start and at
    the end of the scan, all the positioners of the BLISS file), saved in <workdir>/calibration_motors.yaml next to
    its calibrations (wirescalib/*.calib): the reference point of the depth zero of the calibration, e.g. to place
    the sample points of a map relative to it (sample_coordinates()) or to correct the wires for another sample
    position. Read from the file if it exists (unless redo), else from the hdf5 file of the scan (configuration
    <workdir>/configs/daxm.yaml, or scan: dict with hdf5_file, scan_number) and written (write).

    :param source: configuration (dict), results folder of the scan, or a .calib file of it
    :return: dict dataset, hdf5_file, scan_number, frame_offset, title, start_time, end_time, sample ({xps, yps,
        zps, ...} at the start), positioners_start, positioners_end; None if the scan is unknown"""
    workdir = _calibration_workdir(source)
    path = workdir / CALIBRATION_MOTORS_FILE
    if path.exists() and not redo:
        with open(path) as f:
            return yaml.safe_load(f)
    if scan is None:
        if isinstance(source, dict):
            scan = source['scan']
        elif (workdir / 'configs' / 'daxm.yaml').exists():
            scan = load_config(workdir / 'configs' / 'daxm.yaml')['scan']
        else:
            return None
    try:
        log = QD.scan_log(scan)
    except (OSError, KeyError, TypeError) as err:
        GT.printyellow(f'motors of the calibration scan not read ({scan.get("hdf5_file")}): {err}')
        return None

    def plain(values):
        out = {}
        for key, value in (values or {}).items():
            try:
                out[str(key)] = float(value)
            except (TypeError, ValueError):
                out[str(key)] = str(value)
        return out

    start, end = plain(log.get('positioners_start')), plain(log.get('positioners_end'))
    sample_names = ('xps', 'yps', 'zps', 'xech', 'yech', 'zech', 'sx', 'sy', 'sz')
    sample = {m: start[m] for m in sample_names if m in start}
    if scan.get('frame_offset') is not None:   # one point of a map: the motors of its frames (mean)
        import h5py
        frames = slice(int(scan['frame_offset']), int(scan['frame_offset']) + int(scan['nb_images']))
        with h5py.File(scan['hdf5_file'], 'r', locking=False) as f:
            node = scan['hdf5_node'] if scan.get('hdf5_node') and scan['hdf5_node'] in f else f"{int(scan['scan_number'])}.1"
            measurement = f[node]['measurement']
            for m in sample_names:
                if m in measurement and measurement[m].ndim == 1:
                    sample[m] = float(np.mean(measurement[m][frames]))
    motors = {'dataset': Path(str(scan['hdf5_file'])).stem, 'hdf5_file': str(scan['hdf5_file']),
              'scan_number': int(scan['scan_number']) if scan.get('scan_number') is not None else None,
              'frame_offset': scan.get('frame_offset'), 'title': str(log.get('title', '')),
              'start_time': str(log.get('start_time', '')), 'end_time': str(log.get('end_time', '')),
              'sample': sample, 'point_of_a_map': scan.get('frame_offset') is not None,
              'positioners_start': start, 'positioners_end': end}
    if write:
        workdir.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            f.write('# motor positions of the wire scan of the wires calibrations of this folder (reference point of\n'
                    '# their depth zero); written by daxm_workflow.calibration_motors()\n')
            yaml.safe_dump(motors, f, sort_keys=False)
    return motors


def output_files(cfg: dict) -> Dict[str, str]:
    """paths of the files of the quick DAXM analysis in the output folder of cfg: 'quickdaxm' (.h5), 'quickdaxm_cor'
    (.cor file of the spots with their depth), 'quickdaxm_slices' (folder of the depth slices)"""
    folder = cfg['output']['folder']
    return {'quickdaxm': os.path.join(folder, 'quickdaxm.h5'),
            'quickdaxm_cor': os.path.join(folder, 'quickdaxm_spots.cor'),
            'quickdaxm_slices': os.path.join(folder, 'depthslices')}


def _quickdaxm_params(cfg: dict) -> Dict[str, Any]:
    """parameters of quickdaxm.run() in the section 'quickdaxm' of cfg (former names accepted, e.g. coresize)"""
    params = {QD.PARAM_ALIASES.get(key, key): value for key, value in (cfg.get('quickdaxm') or {}).items()}
    return {key: value for key, value in params.items() if key in QD.DEFAULT_PARAMS}


def compute_quickdaxm(cfg: dict, nb_cpus: Optional[int] = None, progress_callback=None) -> Dict[str, Any]:
    """quick daxm analysis of the scan of the configuration, in this process (see quickdaxm.run())"""
    params = _quickdaxm_params(cfg)
    results = QD.run(cfg['scan'], cfg['detector']['detfile'], cfg['wires']['calibfile'], params,
                     yref=cfg['wires']['yref'], sample_tilt=cfg['sample']['tilt'], nb_cpus=nb_cpus,
                     progress_callback=progress_callback)
    return results


def run_quickdaxm(cfg: dict, resource: str = 'kernel', nb_cpus: Optional[int] = None, redo: bool = False,
                  wait: bool = True, time_limit: str = '00:30:00', mem_per_cpu: str = '2G'):
    """quick daxm analysis of the scan of the configuration. Results saved in <output folder>/quickdaxm.h5

    Already done: results are reloaded, unless redo=True. More spots asked (spots_max_number larger or
    spots_threshold smaller, peaklist auto): only the new spots are analysed and added (quickdaxm.extend_spots()).
    :param resource: 'kernel' (in this process), 'local' (background process on this machine) or a SLURM
        resource of workflowlauncher.COMPUTING_RESOURCES ('magnifix', 'nice-hpc7' ...)
    :param wait: [not 'kernel'] wait for the end of the job and return the results; False: return the job
        (job.wait(), then DW.load_quickdaxm(cfg))
    :return: results (see quickdaxm.run()), or the job if wait=False
    """
    output = output_files(cfg)['quickdaxm']
    if os.path.exists(output) and not redo:
        results = QD.load_results(output)
        params = _quickdaxm_params(cfg)
        changed = [name for name, old_value, new_value in
                   (('calibfile', results.get('calibfile'), cfg['wires']['calibfile']),
                    ('detfile', results.get('detfile'), cfg['detector']['detfile']),
                    ('yref', results.get('yref'), cfg['wires']['yref']),
                    ('sample tilt', results.get('sample_tilt'), cfg['sample']['tilt']))
                   if old_value != new_value]
        # parameters of the dips analysis (spots and profiles: more spots added below, else redo=True)
        changed += [key for key in params if key not in ('peaklist', 'spots_threshold', 'spots_max_number',
                                                         'boxsize', 'boxsize_probe', 'background_size',
                                                         'gap_margin', 'rois', 'roi_border', 'roi_signal',
                                                         'roi_background') and
                    QD.full_params(results['params']).get(key) != params[key]]
        if changed:
            GT.printyellow(f'quick daxm results reloaded from {output}: {changed} changed, dips and depths analysed '
                           'again (collected profiles kept)')
            results.update(detfile=cfg['detector']['detfile'], calibfile=cfg['wires']['calibfile'],
                           yref=cfg['wires']['yref'], sample_tilt=cfg['sample']['tilt'],
                           params={**results['params'], **params})
            results['dips'], results['spots'] = QD.analyse(results['signal'], results['xy'],
                                                           QD.geometry_of_results(results), results['params'],
                                                           nb_cpus or GT.available_cpus())
            QD.save_results(results, output)
        old_params = QD.full_params(results['params'])
        auto = str(old_params['peaklist']).lower() == 'auto' == str(params.get('peaklist', 'auto')).lower()
        new_max = int(params.get('spots_max_number', old_params['spots_max_number']))
        new_threshold = float(params.get('spots_threshold', old_params['spots_threshold']))
        if auto and (new_max > int(old_params['spots_max_number'])
                     or new_threshold < float(old_params['spots_threshold'])):
            GT.printyellow(f"more spots (spots_max_number {old_params['spots_max_number']} -> {new_max}, "
                           f"spots_threshold {old_params['spots_threshold']} -> {new_threshold}): profiles and dips "
                           'of the new spots only (known spots kept)')
            QD.extend_spots(results, new_max, new_threshold, nb_cpus=nb_cpus)
            QD.save_results(results, output)
            changed.append('spots')
        # (background_size, gap_margin: not in the results of former versions, i.e. no gap filter)
        saved = {**old_params, **{key: results['params'].get(key) for key in ('background_size', 'gap_margin')}}
        others = [key for key in ('peaklist', 'boxsize', 'boxsize_probe', 'background_size', 'gap_margin')
                  if key in params and np.ravel(saved[key]).tolist() != np.ravel(params[key]).tolist()]
        legacy = {'roi_border': 2, 'roi_background': 'ring'}   # results of former versions without these keys
        saved_rois = {key: results['params'].get(key, legacy.get(key, old_params.get(key)))
                      for key in ('rois', 'roi_border', 'roi_signal', 'roi_background')}
        rois_changed = [key for key in saved_rois
                        if (params.get('rois') or old_params.get('rois'))
                        and str(saved_rois[key]) != str(QD.full_params(params)[key])]
        if params.get('rois') and 'rois' not in rois_changed:   # same file, other ROIs in it (STEP 1b run again)
            try:
                boxes = np.rint(QD.read_rois(params['rois'])[:, 3:7]).astype(int)
            except OSError:
                boxes = None
            saved_boxes = results.get('rois')
            if boxes is not None and (saved_boxes is None or np.shape(saved_boxes) != boxes.shape
                                      or not np.array_equal(saved_boxes, boxes)):
                rois_changed.append('rois (content of the file)')
        if rois_changed:   # other ROIs (spots and boxes of the map): profiles collected again
            GT.printyellow(f'{rois_changed} changed: spots, profiles and dips computed again with the ROIs '
                           f"{params.get('rois')}")
            return run_quickdaxm(cfg, resource=resource, nb_cpus=nb_cpus, redo=True, wait=wait,
                                 time_limit=time_limit, mem_per_cpu=mem_per_cpu)
        if others:
            GT.printyellow(f'{others} changed: the spots and their profiles are those of the saved results '
                           '(redo=True to collect them again)')
        if not changed:
            GT.printgreen(f'quick daxm already done: results reloaded from {output}\n(redo=True to compute again)')
        return results
    if not check_config(cfg, 'quickdaxm'):
        raise RuntimeError(f"fix the errors of the configuration file {cfg.get('configfile')}")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    if resource == 'kernel':
        results = compute_quickdaxm(cfg, nb_cpus)
        QD.save_results(results, output)
        GT.printgreen(f'quick daxm results saved in {output}')
        return results
    import LaueTools.scripts.workflowlauncher as WL
    definition = WL.COMPUTING_RESOURCES.get(resource, {})
    if definition.get('nodes', 1) > 1:
        # one wire scan: one node (the images of a scan are not shared between nodes; several nodes are for the
        # wire scans of a grid, notebook 3_quick_daxm_grid)
        single = next((name for name, res in WL.COMPUTING_RESOURCES.items()
                       if res.get('partition') == definition.get('partition') and res.get('nodes', 1) == 1), None)
        GT.printyellow(f'{resource}: {definition["nodes"]} nodes for one wire scan: {single} (1 node) used instead')
        resource = single or 'local'
    job = WL.launch(WL.make_config(cfg, output, workflow='quickdaxm'), resource=resource, nbcpus=nb_cpus,
                    time_limit=time_limit, mem_per_cpu=mem_per_cpu)
    if not wait:
        return job
    status = job.wait()
    if status['state'] != 'COMPLETED':
        raise RuntimeError(f"quick daxm job {status['state']}: {status.get('message', '')}\n{job.log_tail()}")
    return QD.load_results(output)


def load_quickdaxm(cfg: dict) -> Dict[str, Any]:
    """results of the quick daxm analysis of the scan of the configuration"""
    return QD.load_results(output_files(cfg)['quickdaxm'])


def write_quickdaxm_files(cfg: dict, results: Dict[str, Any], verbose: bool = True) -> Dict[str, Any]:
    """write the peak lists of the quick daxm analysis in the output folder:

    - quickdaxm_spots.cor: all spots with a position along the beam, with columns ybeam, depth,
      extent (microns), wire, nb_dips (2theta and chi computed for the source of each spot)
    - depthslices/<name>_0000.cor ...: one .cor file per slice along the beam (slice_step,
      slice_thickness, slice_min_spots), and depthslices/slices.yaml (ybeam, depth, nb of spots of the slices)

    :return: dict 'cor' (path), 'slices' (list of dict, see quickdaxm.write_depth_slices())
    """
    files = output_files(cfg)
    params = cfg['quickdaxm']
    results = dict(results, detector_offset=cfg['sample'].get('detector_offset', 'auto'))
    corfile = QD.write_cor(results, Path(files['quickdaxm_cor']).stem, os.path.dirname(files['quickdaxm_cor']))
    prefix = re.sub(r'[^\w.-]+', '_', str(cfg['name'])).strip('_') or 'daxm'
    slices = QD.write_depth_slices(results, prefix, files['quickdaxm_slices'], step=params['slice_step'],
                                   thickness=params['slice_thickness'], min_spots=params['slice_min_spots'])
    os.makedirs(files['quickdaxm_slices'], exist_ok=True)   # also when no slice has enough spots (edge of a pillar)
    with open(os.path.join(files['quickdaxm_slices'], 'slices.yaml'), 'w') as f:
        yaml.safe_dump({'prefix': prefix, 'slice_step': params['slice_step'],
                        'detector_offset_um': QD.detector_offset_um(results), 'slices': slices}, f, sort_keys=False)
    if verbose:
        written = [s for s in slices if s['file']]
        print(f'{corfile}: {len(QD.select_spots(results))} spots with columns ybeam, depth')
        print(f"{files['quickdaxm_slices']}: {len(written)} .cor files of slices"
              + (f" (ybeam {written[0]['ybeam']:g} to {written[-1]['ybeam']:g} µm)" if written else ''))
    return {'cor': corfile, 'slices': slices}


# --------------------------------------------------------------------------------------
#  WIRES CALIBRATION: approximate parameters from the dips of a reference crystal, refined with the fluorescence
# --------------------------------------------------------------------------------------
# stages of the fluorescence refinement (as Daxm/scripts/calib.py): (grid of points per wire, data_span, variables)
FLUO_STAGES = (([2, 2], None, ['h', 'p0', 'axis', 'dm']),
               ([3, 3], None, ['h', 'p0', 'axis', 'R', 'u2', 'dm']),
               ([6, 6], 3.5, ['R', 'h', 'p0', 'axis', 'u2', 'dm']))
# monitor offset (counts per second) of the legacy scan class, by detector family
MONITOR_OFFSETS = {'EIGER': 28.3, 'sCMOS': 25.}


def calib_files(cfg: dict) -> Dict[str, str]:
    """paths of the wires calibration files of cfg: 'folder', 'dips' (calibration from the intensity dips),
    'scan' (calibration scan)"""
    folder = os.path.join(cfg['output']['folder'], 'wirescalib')
    return {'folder': folder, 'dips': os.path.join(folder, 'wires_from_dips.calib'),
            'scan': os.path.join(folder, 'wirescalib.scan')}


def approximate_wires(cfg: dict, results: Optional[Dict[str, Any]] = None, verbose: bool = True) -> Dict[str, Any]:
    """first approximation of the wires trajectory parameters from the dips of the Laue spots of a reference
    crystal (Ge) found by the quick daxm analysis of the scan (run without calibfile), written in
    <output folder>/wirescalib/wires_from_dips.calib (see quickdaxm.wires_from_dips())"""
    if results is None:
        results = load_quickdaxm(cfg)
    params = cfg['wirescalib']
    fit = QD.wires_from_dips(results, nb_wires=params['nb_wires'], var=params['var'], ybeam_um=params['ybeam'],
                             verbose=verbose)
    files = calib_files(cfg)
    os.makedirs(files['folder'], exist_ok=True)
    fit['calibfile'] = QD.save_calib(fit, files['dips'])
    if verbose:
        print(f"approximate wires parameters: {fit['calibfile']}")
    return fit


def crude_wires(cfg: dict, results: Dict[str, Any], method: str = 'auto', nb_wires: Optional[int] = None,
                radius_each_wire: bool = False, outliers: float = 0.02,
                excluded_wires: Optional[Sequence[int]] = None, reference_calib: Optional[str] = None,
                verbose: bool = True) -> Dict[str, Any]:
    """crude wires calibration (seconds) from the dips of the Laue spots of a wire scan (quick daxm without wires
    calibration), written in <results folder>/wirescalib:

    - method 'dips' (reference crystal at the surface, Ge): least squares fit of the wires to the dips edges, sources
      at ybeam = 0 (quickdaxm.wires_from_dips()) -> wires_from_dips.calib
    - method 'envelope' (any sample): the shallowest grains seen by each wire define ybeam = 0
      (quickdaxm.wires_from_envelope()) -> wires_from_envelope.calib
    - method 'fluo' (any sample, all the wires): fit of the wires to the edges of the dips of the fluorescence of the
      sample at a grid of pixels without Laue spot, sources at ybeam = 0 (quickdaxm.wires_from_fluo()): every wire is
      seen even with few Laue spots (single crystal, pillar) -> wires_from_fluo.calib
    - method 'reference' (wires moved since a former calibration reference_calib, e.g. of another volume): the
      fluorescence dips assigned to the reference wires, each with its own change of height and shift, then fitted
      (quickdaxm.wires_from_reference()): when 'fluo' mixes the bands of wires whose shadows are close
      -> wires_from_reference.calib
    - 'auto': 'dips' for a reference scan (Ge in the dataset name), else 'envelope'

    :return: dict of the fit (see the quickdaxm functions) with 'calibfile' and 'method'
    """
    if method == 'auto':
        method = 'dips' if is_reference_scan(cfg['name']) else 'envelope'
    files = calib_files(cfg)
    os.makedirs(files['folder'], exist_ok=True)
    if method == 'dips':
        cfg['wirescalib']['var'] = ['h', 'p0', 'f1', 'Rw' if radius_each_wire else 'R']
        cfg['wirescalib']['nb_wires'] = nb_wires
        fit = approximate_wires(cfg, results, verbose=verbose)
    elif method == 'envelope':
        fit = QD.wires_from_envelope(results, nb_wires=nb_wires, outliers=outliers, verbose=verbose)
        fit['calibfile'] = QD.save_calib(fit, 'wires_from_envelope.calib', directory=files['folder'])
    elif method == 'reference':
        if not reference_calib:
            raise ValueError("method 'reference': give reference_calib (a former .calib file of the same wires)")
        fit = QD.wires_from_reference(cfg['scan'], cfg['detector']['detfile'], str(reference_calib),
                                      spots=results['xy'], var=['h', 'p0', 'f1', 'Rw' if radius_each_wire else 'R'],
                                      verbose=verbose)
        fit['calibfile'] = QD.save_calib(fit, 'wires_from_reference.calib', directory=files['folder'])
    elif method == 'fluo':
        fit = QD.wires_from_fluo(cfg['scan'], cfg['detector']['detfile'], spots=results['xy'], nb_wires=nb_wires,
                                 var=['h', 'p0', 'f1', 'Rw' if radius_each_wire else 'R'], verbose=verbose)
        fit['calibfile'] = QD.save_calib(fit, 'wires_from_fluo.calib', directory=files['folder'])
    else:
        raise ValueError(f"method {method!r}: 'dips', 'envelope', 'fluo', 'reference' or 'auto'")
    QD.set_excluded_wires(fit['calibfile'], excluded_wires)
    fit['method'] = method
    calibration_motors(cfg, redo=True)   # motor positions of the calibration scan, next to the calibration
    if verbose:
        print(f"crude wires calibration ({method}): {fit['calibfile']}")
    return fit


def compare_calibrations(results: Dict[str, Any], calibfiles: Dict[str, str], plot: bool = True):
    """wires parameters of several calibrations (dict name: .calib file) and the positions along the beam of the Laue
    spots of the scan they give (same dips: quick daxm results): table (pandas DataFrame) one line per calibration and
    wire, and a histogram of ybeam per calibration. A shift of the median ybeam between two calibrations is the
    difference of their depth zeros (e.g. surface of the shallowest grains vs top of the fluorescent layer)"""
    import pandas as pd
    rows, histos = [], {}
    for name, calibfile in calibfiles.items():
        if calibfile is None or not os.path.exists(str(calibfile)):
            continue
        with open(calibfile, 'r') as f:
            content = json.load(f)
        geometry = QD.WireGeometry.from_files(str(calibfile), results['detfile'], results['wire_positions'],
                                              results.get('yref', 0.), sample_tilt=results.get('sample_tilt', 40.))
        dips, spots = QD.analyse(results['signal'], results['xy'], geometry, results['params'])
        histos[name] = spots['ybeam'][np.isfinite(spots['ybeam'])]
        two = spots['nb_dips'] > 1
        for iw, w in enumerate(content['wires']):
            sel = (dips['wire'] == iw) & np.isfinite(dips['ybeam'])
            rows.append({'calibration': name, 'wire': iw, 'excluded': iw in geometry.excluded_wires,
                         'h': w['h'], 'p0': w['p0'], 'R (µm)': w['R'] * 1000., 'f1': w['f1'], 'f2': w['f2'],
                         'u2': content['traj']['u2'], 'dips with depth': int(sel.sum()),
                         'median ybeam (µm)': float(np.median(dips['ybeam'][sel])) if sel.any() else np.nan,
                         'median mismatch (µm)': float(np.nanmedian(dips['mismatch'][sel])) if sel.any() else np.nan,
                         'spots with depth': int(np.isfinite(spots['ybeam']).sum()),
                         'median 2-wire spread (µm)': float(np.median(spots['spread'][two])) if two.any() else np.nan})
    table = pd.DataFrame(rows)
    if plot and histos:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 3.5))
        values = np.concatenate(list(histos.values()))
        bins = np.arange(np.floor(np.percentile(values, 1)) - 10, np.ceil(np.percentile(values, 99)) + 10, 2.)
        for name, values in histos.items():
            ax.hist(values, bins=bins, histtype='step', label=f'{name} (median {np.median(values):.1f} µm)')
        ax.set_xlabel('ybeam of the Laue spots (µm)')
        ax.set_ylabel('nb of spots')
        ax.legend(fontsize=8)
    return table


def legacy_scan_dict(cfg: dict, calibfile: str) -> Dict[str, Any]:
    """scan of the configuration as a dict of the legacy DAXM scan class (PointScan, .scan file), with the
    wires of calibfile"""
    import h5py
    from LaueTools.Daxm.classes.scan.point import new_scan_dict
    scan = cfg['scan']
    if not scan['hdf5_file'] or scan['scan_number'] is None:
        raise ValueError('the legacy scan class needs hdf5_file and scan_number')
    with h5py.File(scan['hdf5_file'], 'r', locking=False) as f:
        node = scan['hdf5_node'] if scan['hdf5_node'] and scan['hdf5_node'] in f else f"{int(scan['scan_number'])}.1"
        command = f[node]['title'][()]
    command = command.decode() if isinstance(command, bytes) else str(command)
    with open(calibfile, 'r') as f:
        calib = json.load(f)
    family = 'EIGER' if 'EIGER' in scan['CCDLabel'] else 'sCMOS'
    offset = cfg['wirescalib']['monitor_offset']
    points = {}
    if scan.get('frame_offset') is not None:   # one point of a map: its wire scan as an fscan of the wire motor
        parts = command.split()
        motor = scan.get('wire_motor', 'zf')
        if motor in parts:
            command = ' '.join(['fscan'] + parts[parts.index(motor):])
        points = {'frameOffset': int(scan['frame_offset']), 'frameNumber': int(scan['nb_images'])}
    return new_scan_dict({**points,'CCDType': scan['CCDLabel'], 'specFile': scan['hdf5_file'],
                          'localhdf5file': scan['hdf5_file'], 'scanNumber': int(scan['scan_number']),
                          'hdf5scanId': str(cfg['name']), 'imageFolder': scan['image_folder'],
                          'imagePrefix': scan['prefix'], 'imageFirstIndex': int(scan['first_image_index']),
                          'imageDigits': int(scan['nbdigits']), 'detCalib': cfg['detector']['detfile'],
                          'wire': [[w['material'], w['R'], w['h'], w['p0']] for w in calib['wires']],
                          'wireTrajAngle': calib['traj']['u2'], 'scantype': command.split()[0],
                          'fullcommand': command, 'imageOffset': 0. if family == 'EIGER' else 1000.,
                          'monitorOffset': MONITOR_OFFSETS[family] if offset is None else offset})


def read_fluo_layer(calibfile: Optional[str]) -> Optional[dict]:
    """layer above the fluorescent material fitted by refine_wires_fluo() with cfg['wirescalib']['fluo_layer'] (key
    'fluo_layer' of the .calib file: thickness (mm along the beam), fraction (median fraction of the signal)), or None"""
    if not calibfile or not os.path.isfile(calibfile):
        return None
    with open(calibfile, 'r') as f:
        return json.load(f).get('fluo_layer')


def _set_fluo_layer(calibfile: str, thickness: float, fractions) -> None:
    with open(calibfile, 'r') as f:
        content = json.load(f)
    fractions = np.asarray(fractions, dtype=float)
    content['fluo_layer'] = {'thickness': float(thickness), 'fraction': float(np.median(fractions)),
                             'fraction_min': float(np.min(fractions)), 'fraction_max': float(np.max(fractions))}
    with open(calibfile, 'w') as f:
        f.write(json.dumps(content, indent=1))


def _legacy_calib(cfg: dict, calibfile: str, verbose: bool = False):
    """scan (PointScan) and fluorescence calibration (CalibFluo) of the legacy DAXM classes, with the wires of
    calibfile. With cfg['wirescalib']['fluo_layer'] (start thickness along the beam, mm), CalibFluoLayer: the model
    has a layer above the fluorescent material (e.g. Cr coating on Zr), see LaueTools.Daxm.fluolayer"""
    from LaueTools.Daxm.classes.scan.point import PointScan
    from LaueTools.Daxm.classes.source import new_source
    from LaueTools.Daxm.classes.calibration import new_calib
    scan = PointScan(legacy_scan_dict(cfg, calibfile), verbose=False)
    sample = new_source(cfg['wirescalib']['fluo_element'], cfg['wirescalib']['fluo_thickness'], ystep=0.001)
    layer = cfg['wirescalib'].get('fluo_layer')
    if layer:   # layer above the fluorescent material (e.g. Cr coating on Zr): CalibFluoLayer
        from LaueTools.Daxm.fluolayer import CalibFluoLayer
        previous = read_fluo_layer(calibfile)   # thickness fitted by a former stage, if any
        thickness = previous['thickness'] if previous else float(layer)
        calib = CalibFluoLayer(scan, sample, layer_thickness=thickness,
                               layer_max=cfg['wirescalib'].get('fluo_layer_max') or 0.08,
                               fit_thickness=not cfg['wirescalib'].get('fluo_layer_fixed'), verbose=verbose)
    else:
        calib = new_calib(scan, sample, kind='fluo', verbose=verbose)
    # first images not used (wire position not reliable, quickdaxm parameter skip_images)
    calib.skip_images = int((cfg.get('quickdaxm') or {}).get('skip_images') or 0)
    calib.load_wires(os.path.basename(calibfile), directory=os.path.dirname(os.path.abspath(calibfile)))
    calib.log_restart()
    return scan, calib


# criteria of a profile usable for the fluorescence calibration (check_fluo_profiles())
FLUO_PROFILE_CRITERIA = {'min_contrast': 0.05,   # (plateau - floor) / plateau: depth of the fluorescence dip
                         'min_snr': 10.,         # (plateau - floor) / noise
                         'max_rms': 0.05,        # residual rms of the fluorescence dip template / dip contrast
                         'max_spikes': 0,        # points far (6 noise) from the template (hot pixel, spot)
                         'max_offset': 25.,      # microns: |sharp edge of the dip - edge predicted by the wires|
                         'width_tolerance': 0.35,  # |shadow width of the template / predicted width - 1|
                         'spot_distance': 6,     # pixels: no Laue spot closer than this to the box of the profile
                         'probe_gain': 0.8}      # probe_all: a usable point is moved only if the template rms is
                                                 # multiplied by less than this (keeps the points spread)


def _exp_source_cdf(u, length, sigma):
    """fraction of a source decreasing exponentially (decay length) from 0 lying at positions < u, blurred by a
    gaussian (sigma); u, length, sigma in the same units"""
    from scipy.special import ndtr, log_ndtr
    z = u / sigma
    arg = -u / length + 0.5 * (sigma / length) ** 2 + log_ndtr(z - sigma / length)
    return ndtr(z) - np.exp(np.minimum(arg, 50.))


def fluo_dip_template(pw, intensity, entry: float, exit_: float) -> Dict[str, Any]:
    """fit of an intensity profile by the template of a fluorescence dip: an opaque wire of shadow width w passing
    in front of a source starting at the sample surface and decreasing exponentially along the beam (length L),
    blurred by a gaussian (sigma):  I(p) = b - a * [C(p - pe) - C(p - pe - w)]   (C: cumulative of the source)
    The edge of the dip on the side of the surface is sharp, the other one has a tail (deeper sources).
    Both orientations of the tail are tried.

    :param pw: wire positions (mm)
    :param entry, exit_: wire positions (mm) where the wire starts and stops to mask the ray from the surface
        (ybeam = 0) to the pixel, predicted by the wires calibration
    :return: dict: curve (template at pw), rms (residual rms / contrast), contrast (a / b), edge (mm, position of
        the sharp edge), offset (microns, edge - predicted one), width (microns), width_pred, length, sigma
        (microns), tail (+1: towards larger wire positions), residual
    """
    from scipy import optimize
    pw = np.ravel(pw).astype(float)
    intensity = np.ravel(intensity).astype(float)
    origin = float(entry)
    p = (pw - origin) * 1000.
    entry_um, exit_um = 0., (float(exit_) - origin) * 1000.
    width0 = abs(exit_um - entry_um)

    def shape(params, tail):
        pe, w, length, sigma = params
        if tail > 0:
            return _exp_source_cdf(p - pe, length, sigma) - _exp_source_cdf(p - pe - w, length, sigma)
        return _exp_source_cdf(-p + pe + w, length, sigma) - _exp_source_cdf(-p + pe, length, sigma)

    def solve(params, tail):
        design = np.vstack([shape(params, tail), np.ones_like(p)]).T
        coef = np.linalg.lstsq(design, intensity, rcond=None)[0]
        return design @ coef, coef

    best = None
    for tail in (1, -1):
        for shift in np.arange(-60., 60.1, 3.):
            pe = entry_um + shift if tail > 0 else exit_um + shift - width0
            curve, _ = solve((pe, width0, 10., 1.), tail)
            cost = np.sum((curve - intensity) ** 2)
            if best is None or cost < best[0]:
                best = (cost, tail, pe)
    _, tail, pe0 = best
    lower = [p.min() - width0, 0.5 * width0, 0.2, 0.05]
    upper = [p.max(), 2. * width0, 500., 10.]
    start = np.clip([pe0, width0, 10., 1.], lower, upper)
    res = optimize.least_squares(lambda x: solve(x, tail)[0] - intensity, start, bounds=(lower, upper))
    curve, (amp, base) = solve(res.x, tail)
    pe, w, length, sigma = (float(v) for v in res.x)
    contrast = -amp
    edge_um = pe if tail > 0 else pe + w
    edge_pred = entry_um if tail > 0 else exit_um
    residual = intensity - curve
    return {'curve': curve, 'residual': residual,
            'rms': float(np.sqrt(np.mean(residual ** 2)) / contrast) if contrast > 0 else np.inf,
            'contrast': float(contrast / base) if base > 0 else np.nan,
            'edge': origin + edge_um * 1e-3, 'offset': edge_um - edge_pred, 'width': w, 'width_pred': width0,
            'length': length, 'sigma': sigma, 'tail': int(tail)}


def _predicted_shadow(scan, wid: int, x: float, y: float) -> Tuple[float, float]:
    """wire positions (mm) where wire wid starts and stops to mask the ray from the surface to pixel x, y"""
    positions = np.ravel(scan.calc_wire_intersect_ray(wid, x, y, ysrc=0.)).astype(float)
    return float(min(positions[1], positions[2])), float(max(positions[1], positions[2]))


def _spot_in_box(spots: Optional[np.ndarray], x: float, y: float, halfboxsize, distance: float) -> bool:
    """True if a Laue spot (X, Y of spots) is closer than distance pixels to the box of a profile"""
    if spots is None or not len(spots):
        return False
    hx, hy = (list(halfboxsize) + [0, 0])[:2]
    return bool(np.any((np.abs(spots[:, 0] - x) <= hx + distance) & (np.abs(spots[:, 1] - y) <= hy + distance)))


def fluo_spots(cfg: dict, threshold: float = 100.) -> np.ndarray:
    """X, Y of the Laue spots of the wire scan of cfg, to keep them out of the boxes of the fluorescence profiles:
    spots of the quick daxm results if computed, else found in the max projection of the scan (lower threshold
    than quick daxm: weak spots also perturb the fluorescence)"""
    path = output_files(cfg)['quickdaxm']
    if os.path.isfile(path):
        import h5py
        with h5py.File(path, 'r') as f:
            if 'xy' in f:
                return np.asarray(f['xy'][()], dtype=float)[:, :2]
    return QD.find_spots(QD.max_projection(cfg['scan']), threshold=threshold, max_number=5000)[:, :2]


def _trim_profile(scan, skip: int, pw, intensity):
    """profile without the points of the first skip images of the scan"""
    pw, intensity = np.asarray(pw), np.asarray(intensity)
    if not skip:
        return pw, intensity
    positions = np.asarray(scan.wire_position, dtype=float)
    limit = positions[min(int(skip), len(positions) - 1)]
    keep = np.ravel(pw >= limit - 1e-9) if positions[-1] > positions[0] else np.ravel(pw <= limit + 1e-9)
    return pw[keep], intensity[keep]


def trim_calib_profiles(scan, calib):
    """remove from the profiles of calib the points of its first calib.skip_images images"""
    skip = getattr(calib, 'skip_images', 0)
    if not skip:
        return
    for wid in range(len(calib.data_XYcam)):
        for k in range(len(calib.data_XYcam[wid])):
            calib.data_pw[wid][k], calib.data_I[wid][k] = _trim_profile(scan, skip, calib.data_pw[wid][k],
                                                                         calib.data_I[wid][k])


def _fluo_profile_quality(scan, wid: int, x: float, y: float, pw, intensity, crit: dict,
                          spots: Optional[np.ndarray] = None, halfboxsize=(2, 0)) -> Tuple[dict, Any, Any, float]:
    """quality of one intensity profile of the fluorescence calibration (see check_fluo_profiles()): statistics of
    the profile and fit by the template of a fluorescence dip (fluo_dip_template())

    :return: row (dict: wire, X, Y, nb, contrast, snr, complete, spikes, rms, offset, width, width_pred, length,
        tail, spot_in_box, ok), smoothed profile and template (None if too few images), predicted dip center (mm)
    """
    from scipy import ndimage
    pw = np.ravel(pw)
    intensity = np.ravel(intensity).astype(float)
    entry, exit_ = _predicted_shadow(scan, wid, x, y)
    row = {'wire': int(wid), 'X': int(x), 'Y': int(y), 'nb': len(intensity), 'contrast': np.nan, 'snr': np.nan,
           'complete': False, 'spikes': -1, 'rms': np.nan, 'offset': np.nan, 'width': np.nan,
           'width_pred': abs(exit_ - entry) * 1000., 'length': np.nan, 'tail': 0,
           'spot_in_box': _spot_in_box(spots, x, y, halfboxsize, crit['spot_distance']), 'ok': False}
    predicted = 0.5 * (entry + exit_)
    if len(intensity) < 10:
        return row, None, None, predicted
    smooth = ndimage.median_filter(intensity, size=5, mode='nearest')
    plateau, floor = np.percentile(smooth, 90), smooth.min()
    diff = np.diff(intensity)
    noise = 1.4826 * np.median(np.abs(diff - np.median(diff))) / np.sqrt(2.) or 1e-9
    edge = max(2, len(intensity) // 10)
    level = floor + 0.7 * (plateau - floor)
    template = fluo_dip_template(pw, intensity, entry, exit_)
    row.update(contrast=(plateau - floor) / plateau if plateau > 0 else np.nan,
               snr=(plateau - floor) / noise,
               complete=bool(np.median(smooth[:edge]) > level and np.median(smooth[-edge:]) > level),
               spikes=int(np.sum(np.abs(template['residual']) > 6. * noise)),
               rms=template['rms'], offset=template['offset'], width=template['width'],
               length=template['length'], tail=template['tail'])
    row['ok'] = not _fluo_profile_reasons(row, crit)
    return row, smooth, template['curve'], predicted


def _fluo_profile_reasons(row: dict, crit: dict) -> List[str]:
    """why a profile is not usable (empty list: usable)"""
    if row['nb'] < 10:
        return ['too few images']
    width_ratio = row['width'] / row['width_pred'] if row['width_pred'] > 0 else np.nan
    return [name for name, failed in
            (('Laue spot in the box', row['spot_in_box']),
             ('weak dip', not row['contrast'] >= crit['min_contrast']),
             ('noisy', not row['snr'] >= crit['min_snr']),
             ('incomplete dip', not row['complete']),
             ('not a fluorescence dip (template rms)', not row['rms'] <= crit['max_rms']),
             ('spikes', row['spikes'] > crit['max_spikes']),
             ('far from prediction', not abs(row['offset']) <= crit['max_offset']),
             ('shadow width', not abs(width_ratio - 1.) <= crit['width_tolerance']))
            if failed]


def _fluo_candidates(scan, wid: int, x: float, y: float, cell_x: float, nb_x: int = 9,
                     y_fractions: Sequence[float] = (0., 0.15, 0.3, 0.45)) -> List[List[int]]:
    """candidate points of the profile (x, y) of wire wid, the point itself first: probed along X within its cell of
    the grid (width cell_x: the points stay spread over the detector), at the same Y (shadow lines are about
    parallel to X) and moved towards the middle of the Y range where the wire shadows the whole scan (dip cut by
    the scan limits), out of the EIGER band gaps"""
    from LaueTools.Daxm.classes.calibration.fluorescence import adjust_not_in_bands
    framedim = scan.get_img_params(['framedim'])
    y0, y1 = sorted(float(v) for v in scan.calc_wire_range_scan_int(wid))
    ymid = 0.5 * (y0 + y1)
    xs = sorted(np.linspace(x - 0.5 * cell_x, x + 0.5 * cell_x, nb_x), key=lambda v: abs(v - x))
    points = [[int(round(x)), int(round(y))]]
    for fy in y_fractions:
        for xc in xs:
            points.append([int(round(xc)), int(round(y + fy * (ymid - y)))])
    if str(scan.ccd_type).upper().startswith('EIGER'):
        points = [list(map(int, p)) for p in adjust_not_in_bands(points)]
    res, seen = [], set()
    for p in points:
        if tuple(p) not in seen and 5 <= p[0] < framedim[0] - 5 and 5 <= p[1] < framedim[1] - 5:
            seen.add(tuple(p))
            res.append(p)
    return res


def replace_fluo_points(scan, calib, criteria: Optional[dict] = None, spots: Optional[np.ndarray] = None,
                        probe_all: bool = False, verbose: bool = True) -> List[dict]:
    """choose in calib (CalibFluo with its points and profiles loaded) the points of the fluorescence calibration:
    each unusable point (criteria of check_fluo_profiles(), e.g. a Laue spot in the box, a dip cut by the scan
    limits, a profile not looking like a fluorescence dip) is replaced by the best usable point probed nearby,
    first along X at the same Y (as the background pixels of the former PixelMonitoring notebooks), then towards
    the middle of the shadow region of the wire. With probe_all, every point is probed this way and the best
    profile (smallest template rms) is taken. A point without usable candidate is kept.

    :param spots: X, Y of the Laue spots (fluo_spots()): boxes near a spot are not used
    :return: list of dict per point changed or kept unusable: wire, point, X, Y, new_X, new_Y (None if kept),
        reasons (of the old point), rms (old, new)
    """
    crit = {**FLUO_PROFILE_CRITERIA, **(criteria or {})}
    hbs = calib.data_hbs
    framedim = scan.get_img_params(['framedim'])
    cell_x = framedim[0] / float((calib.grid_dim or [3, 3])[0])
    todo = []
    for wid, points in enumerate(calib.data_XYcam):
        for k, (x, y) in enumerate(points):
            row, _, _, _ = _fluo_profile_quality(scan, wid, x, y, calib.data_pw[wid][k], calib.data_I[wid][k], crit,
                                                 spots, hbs)
            if probe_all or not row['ok']:
                todo.append((wid, k, int(x), int(y), row))
    if not todo:
        return []
    taken = {tuple(int(v) for v in xy) for points in calib.data_XYcam for xy in points}
    candidates, owners = [], []
    for itodo, (wid, k, x, y, _) in enumerate(todo):
        for p in _fluo_candidates(scan, wid, x, y, cell_x)[1:]:
            if tuple(p) not in taken and not _spot_in_box(spots, p[0], p[1], hbs, crit['spot_distance']):
                candidates.append(p)
                owners.append(itodo)
    report = []
    best = {}
    if candidates:
        wires = [todo[i][0] for i in owners]
        data_I, data_pw = scan.get_profile_manypixels_centred(wires, candidates, hbs, calib.data_span)
        data_I, data_pw = list(data_I), list(data_pw)
        for j in range(len(candidates)):
            data_pw[j], data_I[j] = _trim_profile(scan, getattr(calib, 'skip_images', 0), data_pw[j], data_I[j])
        for j, itodo in enumerate(owners):
            row, _, _, _ = _fluo_profile_quality(scan, wires[j], *candidates[j], data_pw[j], data_I[j], crit,
                                                 spots, hbs)
            if row['ok'] and (itodo not in best or row['rms'] < best[itodo][0]):
                best[itodo] = (row['rms'], j)
    for itodo, (wid, k, x, y, old) in enumerate(todo):
        entry = {'wire': wid, 'point': k, 'X': x, 'Y': y, 'new_X': None, 'new_Y': None,
                 'reasons': _fluo_profile_reasons(old, crit), 'rms': (old['rms'], np.nan)}
        if itodo in best and (not old['ok'] or best[itodo][0] < crit['probe_gain'] * old['rms']):
            j = best[itodo][1]
            if tuple(candidates[j]) in taken:   # chosen meanwhile for another point
                continue
            taken.add(tuple(candidates[j]))
            xy = np.array(calib.data_XYcam[wid])
            xy[k] = candidates[j]
            calib.data_XYcam[wid] = xy
            calib.data_pw[wid][k] = data_pw[j]
            calib.data_I[wid][k] = data_I[j]
            entry.update(new_X=int(candidates[j][0]), new_Y=int(candidates[j][1]), rms=(old['rms'], best[itodo][0]))
        if entry['new_X'] is not None or not old['ok']:
            report.append(entry)
    if verbose:
        for r in report:
            why = ', '.join(r['reasons']) if r['reasons'] else f"template rms {r['rms'][0]:.3f}"
            text = f"wire {r['wire']} point {r['point']} (X {r['X']}, Y {r['Y']}: {why})"
            if r['new_X'] is None:
                GT.printyellow(text + ': no usable point nearby, kept')
            else:
                GT.printgreen(text + f" -> X {r['new_X']}, Y {r['new_Y']} (template rms {r['rms'][1]:.3f})")
    return report


def check_fluo_profiles(cfg: dict, calibfile: Optional[str] = None, dims=(3, 3), data_span: Optional[float] = None,
                        criteria: Optional[dict] = None, replace_bad_points: bool = False, probe_all: bool = False,
                        avoid_spots: bool = True, plot: bool = True, verbose: bool = True):
    """check the intensity profiles used by the fluorescence calibration of the wires (refine_wires_fluo()):
    same points on the detector (grid dims per wire, regions where each wire masks the fluorescence predicted by the
    wires of calibfile) and same window of wire positions (data_span), before a refinement

    A profile is usable ('ok') if: no Laue spot near its box (avoid_spots), the fluorescence dip is deep enough
    (contrast) and above the noise (snr: dip depth / noise of the differences of consecutive images), complete
    (plateau on both sides of the dip in the window), and it looks like a fluorescence dip: fitted by the template
    fluo_dip_template() (sharp edge on the side of the surface, exponential tail of the deeper sources) with a small
    residual (rms), no point far from it (spikes), its sharp edge close to the one predicted by the wires (offset)
    and its shadow width close to the predicted one (else the starting wires are wrong: the refinement may fail)

    :param calibfile: wires (default: wires_from_dips.calib of approximate_wires())
    :param criteria: changes of FLUO_PROFILE_CRITERIA
    :param replace_bad_points: replace the unusable points by usable points probed nearby (replace_fluo_points(), as
        refine_wires_fluo(replace_bad_points=True)); the table shows the points finally used
    :param probe_all: probe all the points (best template rms nearby), not only the unusable ones
    :param avoid_spots: boxes near the Laue spots of the scan (fluo_spots()) are not used
    :return: table (pandas DataFrame) one line per profile: wire, point, X, Y, contrast, snr, complete, spikes, rms,
        offset (sharp edge - predicted, microns of wire position), width, width_pred (microns), length (microns,
        decay of the source along the wire travel), tail, spot_in_box, ok, replaced
    """
    import pandas as pd
    calibfile = calibfile or calib_files(cfg)['dips']
    crit = {**FLUO_PROFILE_CRITERIA, **(criteria or {})}
    spots = fluo_spots(cfg) if avoid_spots else None
    scan, calib = _legacy_calib(cfg, calibfile)
    if data_span is not None:
        calib.data_span = data_span
    calib.set_points_grid(dims=list(dims), adjust=False)
    trim_calib_profiles(scan, calib)
    replaced = set()
    if replace_bad_points or probe_all:
        replaced = {(r['wire'], r['point']) for r in replace_fluo_points(scan, calib, crit, spots, probe_all,
                                                                        verbose=verbose)
                    if r['new_X'] is not None}
    rows, curves = [], []
    for wid, points in enumerate(calib.data_XYcam):
        for k, (x, y) in enumerate(points):
            row, smooth, template, predicted = _fluo_profile_quality(scan, wid, x, y, calib.data_pw[wid][k],
                                                                     calib.data_I[wid][k], crit, spots, calib.data_hbs)
            row = {'wire': wid, 'point': k, **row, 'replaced': (wid, k) in replaced}
            if smooth is not None:
                curves.append((wid, k, np.ravel(calib.data_pw[wid][k]), np.ravel(calib.data_I[wid][k]), template,
                               predicted, row['ok']))
            rows.append(row)
    table = pd.DataFrame(rows)
    if verbose:
        for wid, group in table.groupby('wire'):
            bad = group[~group['ok']]
            text = f"wire {wid}: {int(group['ok'].sum())}/{len(group)} profiles usable"
            if len(bad):
                text += ' -- ' + '; '.join(f"point {int(r['point'])} (X {r['X']}, Y {r['Y']}): "
                                           f"{', '.join(_fluo_profile_reasons(r, crit))}" for _, r in bad.iterrows())
            (GT.printgreen if not len(bad) else GT.printyellow)(text)
    if plot and curves:
        import matplotlib.pyplot as plt
        nbwires = len(calib.data_XYcam)
        nbpoints = max(len(p) for p in calib.data_XYcam)
        fig, axes = plt.subplots(nbwires, nbpoints, figsize=(2.6 * nbpoints, 2.2 * nbwires), squeeze=False)
        for ax in axes.ravel():
            ax.set_visible(False)
        for wid, k, pw, intensity, template, predicted, ok in curves:
            ax = axes[wid][k]
            ax.set_visible(True)
            ax.plot(pw, intensity, '.', ms=2, color='0.4')
            ax.plot(pw, template, '-', lw=1, color='tab:green' if ok else 'tab:red')
            ax.axvline(predicted, color='k', lw=0.8, ls='--')
            title = f'wire {wid} point {k}' + (' (replaced)' if (wid, k) in replaced else '')
            ax.set_title(title, fontsize=8, color='k' if ok else 'tab:red')
            ax.tick_params(labelsize=6)
        fig.suptitle(f'profiles of the fluorescence calibration and fluorescence dip template (green: usable, red: '
                     f'not; dashed: dip center predicted by {os.path.basename(calibfile)})', fontsize=9)
        fig.tight_layout()
    return table


def fluo_resolution(cfg: dict, calibfile: str, dims=(3, 3), data_span: Optional[float] = None,
                    replace_bad_points: bool = True, probe_all: bool = False, avoid_spots: bool = True,
                    max_sigma: float = 15., plot: bool = True, verbose: bool = True):
    """depth resolution measured with the fluorescence: each intensity profile of the fluorescence calibration
    (points as in check_fluo_profiles()) is fitted, with the wires of calibfile fixed, by the profile of the source
    model (CalibFluo: incident beam absorption, fluorescence, self absorption on the way out, wire transmission)
    blurred by a gaussian along the wire travel:
        I(p) = a * (S * G_sigma)(p - shift) + b
    sigma is the instrument blur (beam size, wire edge, motor, pixel), shift the local error of the calibration.
    Both are given in microns of wire travel and of ybeam (sources along the beam).

    The blur is mostly measured on the sharp side of the dip edges (surface of the sample): an error of the source
    model (incident spectrum, depth extension of the source) is partly absorbed in sigma, an upper bound.

    :return: table (pandas DataFrame) one line per profile: wire, point, X, Y, two_theta, chi, ok (usable profile),
        sigma, sigma_err, shift (microns of wire travel), sigma_ybeam, shift_ybeam (microns along the beam), rms
        (residual / dip contrast), fit_ok (rms not larger than twice the median rms)
    """
    import pandas as pd
    from scipy import ndimage, optimize
    crit = dict(FLUO_PROFILE_CRITERIA)
    spots = fluo_spots(cfg) if avoid_spots else None
    scan, calib = _legacy_calib(cfg, calibfile)
    if data_span is not None:
        calib.data_span = data_span
    calib.set_points_grid(dims=list(dims), adjust=False)
    trim_calib_profiles(scan, calib)
    if replace_bad_points or probe_all:
        replace_fluo_points(scan, calib, crit, spots, probe_all, verbose=verbose)
    calib.run_arg(None, ['p0'], None)
    calib.run_init()
    nb = calib.exp_qty
    # profile of the model on a fine grid of wire positions (0.1 micron), with kM = 1, km = 0
    x = np.array(calib.var_x0, dtype=float)
    with_layer = hasattr(calib, 'var_fL')
    measured = [np.ravel(p) for p in calib.exp_pw]
    dp = 1e-4
    margin = 3. * max_sigma * 1e-3 + 0.03
    calib.exp_pw = [np.arange(p.min() - margin, p.max() + margin, dp)[:, np.newaxis] for p in measured]
    if with_layer:   # profiles of the fluorescent material and of the layer (thickness of the calibration)
        layer = read_fluo_layer(calibfile)
        if layer:
            x[-3 * nb - 1] = layer['thickness']
        x[-3 * nb::3], x[-3 * nb + 1::3], x[-3 * nb + 2::3] = 1., 0., 0.
        models = calib.run_optim_sim(x)
        x[-3 * nb + 2::3] = 1.
        layer_models = [np.ravel(both) - np.ravel(one) for both, one in zip(calib.run_optim_sim(x), models)]
    else:
        x[-2 * nb::2], x[-2 * nb + 1::2] = 1., 0.
        models = calib.run_optim_sim(x)
        layer_models = None
    fine = [np.ravel(p) for p in calib.exp_pw]

    geometry = QD.WireGeometry.from_files(calibfile, cfg['detector']['detfile'], QD.wire_positions_of_scan(cfg['scan']),
                                          sample_tilt=cfg['sample']['tilt'])
    rows, curves = [], []
    for i in range(nb):
        wid = int(calib.exp_wire[i])
        k = sum(1 for j in range(i) if calib.exp_wire[j] == wid)
        xcam, ycam = calib.data_XYcam[wid][k]
        pw, intensity = measured[i], np.ravel(calib.exp_I[i]).astype(float)
        quality, _, _, _ = _fluo_profile_quality(scan, wid, xcam, ycam, pw, intensity, crit, spots, calib.data_hbs)
        shapes = [np.ravel(models[i])] + ([layer_models[i]] if layer_models is not None else [])

        def curve(params, return_ab=False):
            shift, sigma = params
            columns = [np.interp(pw - shift * 1e-3, fine[i],
                                 ndimage.gaussian_filter1d(shape, max(sigma, 1e-3) * 1e-3 / dp, mode='nearest'))
                       for shape in shapes]
            design = np.vstack(columns + [np.ones_like(pw)]).T
            if len(shapes) > 1:   # material and layer amplitudes >= 0
                coef = optimize.nnls(design, intensity)[0]
            else:
                coef = np.linalg.lstsq(design, intensity, rcond=None)[0]
            fitted_values = design @ coef
            ab = (coef[0], coef[-1]) if not return_ab else coef
            return (fitted_values, ab) if return_ab else fitted_values - intensity

        shifts = np.arange(-25., 25.1, 0.5)
        start = shifts[np.argmin([np.sum(curve((sh, 1.)) ** 2) for sh in shifts])]
        res = optimize.least_squares(curve, [start, 1.], bounds=([-40., 0.], [40., max_sigma]), x_scale=[1., 1.])
        fitted, coef = curve(res.x, return_ab=True)
        a, b = coef[0], coef[-1]
        layer_fraction = float(coef[1] / (coef[0] + coef[1])) if len(coef) > 2 and coef[0] + coef[1] > 0 else np.nan
        dof = max(1, len(pw) - 4)
        s2 = np.sum(res.fun ** 2) / dof
        try:
            cov = np.linalg.inv(res.jac.T @ res.jac) * s2
            sigma_err = float(np.sqrt(cov[1, 1]))
        except np.linalg.LinAlgError:
            sigma_err = np.nan
        # microns of ybeam per micron of wire travel at this pixel
        _, axis0, _ = geometry.tangent_positions(xcam, ycam, [0., 10.])
        dy_dp = 10. / abs((axis0[wid][1] - axis0[wid][0]) * 1e3)
        two_theta, chi = geometry.scattering_angles(xcam, ycam, 0.)
        contrast = abs(a) * (shapes[0].max() - shapes[0].min())
        rows.append({'wire': wid, 'point': k, 'X': int(xcam), 'Y': int(ycam),
                     'two_theta': float(np.ravel(two_theta)[0]), 'chi': float(np.ravel(chi)[0]),
                     'ok': quality['ok'], 'sigma': float(res.x[1]), 'sigma_err': sigma_err,
                     'shift': float(res.x[0]), 'sigma_ybeam': float(res.x[1] * dy_dp),
                     'shift_ybeam': float(res.x[0] * dy_dp),
                     'rms': float(np.sqrt(s2) / contrast) if contrast > 0 else np.nan,
                     'layer_fraction': layer_fraction})
        curves.append((wid, k, pw, intensity, fitted))
    table = pd.DataFrame(rows)
    # fits clearly worse than the others (e.g. a dip cut by the window): not used in the summary
    table['fit_ok'] = table['rms'] <= 2. * table['rms'].median()
    if verbose:
        good = table[table['ok'] & table['fit_ok']]
        print(f"blur of the fluorescence dips ({os.path.basename(calibfile)}), {len(good)}/{len(table)} usable profiles:")
        for wid, group in good.groupby('wire'):
            print(f"  wire {wid}: sigma {group['sigma_ybeam'].median():.2f} um along the beam (median of "
                  f"{len(group)}; min {group['sigma_ybeam'].min():.2f}, max {group['sigma_ybeam'].max():.2f}), "
                  f"shift {group['shift_ybeam'].median():+.2f} um")
        if len(good):
            GT.printgreen(f"  all: sigma {good['sigma_ybeam'].median():.2f} um along the beam "
                          f"(FWHM {2.355 * good['sigma_ybeam'].median():.2f} um)")
    if plot and curves:
        import matplotlib.pyplot as plt
        nbwires = len(calib.data_XYcam)
        nbpoints = max(len(p) for p in calib.data_XYcam)
        fig, axes = plt.subplots(nbwires, nbpoints, figsize=(2.6 * nbpoints, 2.2 * nbwires), squeeze=False)
        for ax in axes.ravel():
            ax.set_visible(False)
        for (wid, k, pw, intensity, fitted), (_, row) in zip(curves, table.iterrows()):
            ax = axes[wid][k]
            ax.set_visible(True)
            ax.plot(pw, intensity, '.', ms=2, color='0.4')
            ax.plot(pw, fitted, '-', lw=1, color='tab:blue' if row['ok'] and row['fit_ok'] else 'tab:red')
            ax.set_title(f"w{wid} p{k}: sigma {row['sigma_ybeam']:.2f} um", fontsize=8,
                         color='k' if row['ok'] else 'tab:red')
            ax.tick_params(labelsize=6)
        fig.suptitle(f'fluorescence dips fitted with a gaussian blur ({os.path.basename(calibfile)}; red: profile '
                     f'not usable or bad fit)', fontsize=9)
        fig.tight_layout()
    return table


def refine_wires_fluo(cfg: dict, init_calib: Optional[str] = None, stages=FLUO_STAGES, prefix: str = 'wires_fluo',
                      wires: Optional[Sequence[int]] = None, excluded_wires: Optional[Sequence[int]] = None,
                      replace_bad_points: bool = False, probe_all: bool = False, avoid_spots: bool = True,
                      fast: bool = True, nb_cpus: Optional[int] = None, verbose: bool = True) -> list:
    """refine the wires trajectory parameters with the usual fluorescence calibration (CalibFluo, stages of
    Daxm/scripts/calib.py), starting from init_calib (default: wires_from_dips.calib of approximate_wires()).
    Each stage writes <output folder>/wirescalib/<prefix>_stage<n>.calib; the last one is the result.
    In this process: see refine_wires_fluo_job() for a background or SLURM job (magnifix).

    :param wires: wires refined (e.g. [0, 1, 2]); the others keep their starting parameters (they stay in the
        .calib files: their shadows are known). None: all the wires
    :param excluded_wires: wires excluded from the depth analysis and the reconstruction, written in the .calib files
        (key 'excluded_wires'). None: the wires not refined
    :param replace_bad_points: at each stage, replace the points of the grid whose profile is not usable (criteria
        of check_fluo_profiles(), e.g. a dip cut by the scan limits, a Laue spot in the box) by usable points nearby
    :param probe_all: at each stage, probe all the points (best fluorescence dip template nearby)
    :param avoid_spots: with replace_bad_points or probe_all, boxes near Laue spots (fluo_spots()) are not used
    :param fast: optimizer of LaueTools.Daxm.fastcalib (same model and results; amplitudes of the profiles solved
        exactly, jacobian computed in parallel on nb_cpus); False: Calib.run() of the legacy classes (one cpu)
    :param nb_cpus: [fast] processes for the jacobian (default: all the cpus of the machine or SLURM job)

    :return: list of dict per stage: stage, dims, var, fval, gof, dm, seconds, calibfile (, layer, optimizer)
    """
    import time
    from LaueTools.Daxm.classes.scan.point import save_scan_dict
    files = calib_files(cfg)
    init_calib = init_calib or files['dips']
    os.makedirs(files['folder'], exist_ok=True)
    save_scan_dict(legacy_scan_dict(cfg, init_calib), files['scan'])
    scan, calib = _legacy_calib(cfg, init_calib, verbose=verbose)
    spots = fluo_spots(cfg) if avoid_spots and (replace_bad_points or probe_all) else None
    if excluded_wires is None:
        excluded = [] if wires is None else sorted(set(range(scan.wire_qty)) - {int(w) for w in wires})
    else:
        excluded = sorted(int(w) for w in excluded_wires)
    if verbose and wires is not None:
        print(f'wires refined: {list(wires)}; excluded from the depth analysis and the reconstruction: {excluded}')
    summary = []
    for k, (dims, span, var) in enumerate(stages):
        t0 = time.time()
        if span:
            calib.data_span = span
        calib.set_points_grid(dims=dims, adjust=False)
        trim_calib_profiles(scan, calib)
        if replace_bad_points or probe_all:
            replace_fluo_points(scan, calib, spots=spots, probe_all=probe_all, verbose=verbose)
        optimizer = None
        if fast:
            from LaueTools.Daxm.fastcalib import run_fast
            optimizer = run_fast(calib, wire=None if wires is None else list(wires), var=var, nb_cpus=nb_cpus,
                                 verbose=verbose)
        else:
            calib.run(wire=None if wires is None else list(wires), var=var)
        name = f'{prefix}_stage{k + 1}'
        calib.save_wires(name, directory=files['folder'])
        if excluded:
            QD.set_excluded_wires(os.path.join(files['folder'], name + '.calib'), excluded)
        layer = None
        if hasattr(calib, 'var_fL'):   # CalibFluoLayer: layer written in the .calib (key 'fluo_layer')
            fractions = calib.var_fL / (1. + calib.var_fL)
            _set_fluo_layer(os.path.join(files['folder'], name + '.calib'), calib.var_ld, fractions)
            layer = {'thickness_um': round(calib.var_ld * 1000., 2), 'fraction': round(float(np.median(fractions)), 4)}
        summary.append({'stage': k + 1, 'dims': dims, 'var': var, 'fval': float(calib.log_fval[-1]),
                        'gof': float(calib.log_gof[-1]),
                        'dm': None if calib.log_dm[-1] is None else float(calib.log_dm[-1]),
                        'seconds': round(time.time() - t0, 1),
                        'calibfile': os.path.join(files['folder'], name + '.calib')})
        if layer is not None:
            summary[-1]['layer'] = layer
        if optimizer is not None:
            summary[-1]['optimizer'] = optimizer
        if verbose:
            GT.printgreen(f"stage {k + 1}: GoF {summary[-1]['gof']:.2f} ({summary[-1]['seconds']:.0f} s) "
                          f"-> {summary[-1]['calibfile']}"
                          + (f"; layer {layer['thickness_um']} um along the beam, {100 * layer['fraction']:.1f} % "
                             f"of the signal" if layer else ''))
    with open(os.path.join(files['folder'], f'{prefix}_summary.yaml'), 'w') as f:
        yaml.safe_dump(summary, f, sort_keys=False)
    calibration_motors(cfg, redo=True)   # motor positions of the calibration scan, next to the calibration
    return summary


def refine_wires_fluo_job(cfg: dict, resource: str = 'magnifix', wait: bool = True, nb_cpus: Optional[int] = None,
                          time_limit: str = '02:00:00', mem_per_cpu: str = '2G', **kwargs):
    """refine_wires_fluo() as a job: 'local' (background process on this machine) or a SLURM resource of
    workflowlauncher.COMPUTING_RESOURCES (e.g. 'magnifix': the jacobian of the fast optimizer on all the cpus of a
    node). Same arguments as refine_wires_fluo() (kwargs: init_calib, stages, prefix, wires, excluded_wires,
    replace_bad_points, probe_all, avoid_spots); 'kernel': refine_wires_fluo() in this process.

    :return: list of dict per stage (see refine_wires_fluo()), or the job if wait=False (job.wait(), then
        job.results())
    """
    if resource == 'kernel':
        return refine_wires_fluo(cfg, nb_cpus=nb_cpus, **kwargs)
    import LaueTools.scripts.workflowlauncher as WL
    definition = WL.COMPUTING_RESOURCES.get(resource, {})
    if definition.get('nodes', 1) > 1:   # one calibration: one node
        single = next((name for name, res in WL.COMPUTING_RESOURCES.items()
                       if res.get('partition') == definition.get('partition') and res.get('nodes', 1) == 1), None)
        GT.printyellow(f'{resource}: {definition["nodes"]} nodes for one calibration: {single} (1 node) used instead')
        resource = single or 'local'
    if 'stages' in kwargs:
        kwargs['stages'] = [list(stage) for stage in kwargs['stages']]
    output = os.path.join(calib_files(cfg)['folder'], f"{kwargs.get('prefix', 'wires_fluo')}_job.json")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    job = WL.launch(WL.make_config({'cfg': cfg, 'kwargs': kwargs}, output, workflow='wirescalib'), resource=resource,
                    nbcpus=nb_cpus, time_limit=time_limit, mem_per_cpu=mem_per_cpu)
    if not wait:
        return job
    status = job.wait()
    if status['state'] != 'COMPLETED':
        raise RuntimeError(f"wires calibration job {status['state']}: {status.get('message', '')}\n{job.log_tail()}")
    return job.results()


# stage of refine_wires_local(): wires of a reference calibration, only p0 (or h, p0) refined
FLUO_LOCAL_STAGES = (([3, 3], None, ['p0']),)


def refine_wires_local(cfg: dict, reference_calib: str, var: Sequence[str] = ('p0',), dims=(3, 3),
                       p0_offset_um: Optional[float] = None, prefix: str = 'wires_local', **kwargs) -> list:
    """wires calibration at another place of the sample from a reference calibration (refined with all the
    parameters, e.g. on magnifix): the wires parameters describe the wires relative to the beam and the detector,
    only the depth zero (surface entry point of the beam) changes. Starts from reference_calib, p0 of all the wires
    shifted by p0_offset_um (e.g. envelope offset of quick daxm grid, see shift_calib()), and refines only var
    (default p0; ('h', 'p0') if the wires may have moved vertically) with the fluorescence of the scan of cfg: a few
    variables, seconds to a minute. The layer of a coated sample (key 'fluo_layer' of the reference) keeps its
    thickness, its fraction of the signal is fitted per profile. The excluded wires of the reference are kept.

    :param kwargs: of refine_wires_fluo() (replace_bad_points, fast, nb_cpus...)
    :return: list of dict of the stage (see refine_wires_fluo()), calibfile: <output folder>/wirescalib/<prefix>_stage1.calib
    """
    folder = calib_files(cfg)['folder']
    start = reference_calib
    if p0_offset_um:
        start = shift_calib(reference_calib, p0_offset_um, os.path.join(folder, f'{prefix}_start.calib'))
    cfg = copy.deepcopy(cfg)
    layer = read_fluo_layer(reference_calib)
    if layer:
        cfg['wirescalib']['fluo_layer'] = layer['thickness']
        cfg['wirescalib']['fluo_layer_fixed'] = True
    excluded = QD.read_excluded_wires(reference_calib)
    wires = None
    if excluded:
        with open(reference_calib, 'r') as f:
            nbwires = len(json.load(f)['wires'])
        wires = [w for w in range(nbwires) if w not in excluded]
    if var is True:   # e.g. LOCAL_FLUO_REFINE = True of the notebook: the default, p0 only
        var = ('p0',)
    elif isinstance(var, str):
        var = (var,)
    stages = (([int(d) for d in dims], None, list(var)),)
    summary = refine_wires_fluo(cfg, init_calib=start, stages=stages, prefix=prefix, wires=wires,
                                excluded_wires=excluded or None, **kwargs)
    # depth zero of this place relative to the one of the reference (mean p0 change of the refined wires), for
    # the source position of 2theta, chi (quickdaxm.detector_offset_um())
    with open(reference_calib, 'r') as f:
        ref = json.load(f)
    for stage in summary:
        with open(stage['calibfile'], 'r') as f:
            content = json.load(f)
        used = [w for w in range(len(content['wires'])) if w not in excluded]
        shift = 1000. * np.mean([content['wires'][w]['p0'] - ref['wires'][w]['p0'] for w in used])
        content['p0_offset_um'] = float(ref.get('p0_offset_um', 0.)) + float(shift)
        content['reference_calib'] = str(reference_calib)
        with open(stage['calibfile'], 'w') as f:
            f.write(json.dumps(content, indent=1))
    return summary


# --------------------------------------------------------------------------------------
#  QUICK DAXM GRID: all the wire scans of a raster / grid, depth layers, indexation
# --------------------------------------------------------------------------------------
# settings of a quick daxm grid (notebook 3_quick_daxm_grid)
GRID_SETTINGS = {
    'raw_data_folder': None, 'contains': None, 'output_root': None,
    'grid_folder': None,          # folder of the grid results (layers .cor files, indexation, summary)
    'datasets': [],               # wire scans of the grid (dataset names of list_wire_scans())
    'detfile': 'auto', 'calibfile': None,
    'reference_offset': 0.,       # envelope offset (microns) of the calibration scan with its calibration
    'p0_offset': 'envelope',      # p0 of the wires shifted for each scan: 'envelope' or None (calibration as it is)
    'offset_outliers': 0.02, 'offset_min_dips': 10,
    'quickdaxm': {}, 'redo': False,
    'layer_bandwidth': 2., 'layer_min_spots': 8, 'layer_prominence': 0.1,
    'write_slices': False,        # also the slices of fixed thickness of each scan (as 2_quick_daxm)
    'positions': None,            # {dataset: position in the grid} (set for the jobs of run_quickdaxm_grid())
    'scans_in_parallel': None,    # scans processed at the same time in each job (None: one per 8 cpus, 24 on magnifix)
}


def grid_position(dataset: str) -> Tuple[Optional[int], Optional[int]]:
    """(row, column) of a wire scan of a grid from its dataset name (..._row_col_<row>_<col>_<scan>, or
    ..._row_<row>_col_<col>), else (None, None)"""
    match = re.search(r'row_col_(\d+)_(\d+)', str(dataset)) or re.search(r'row_(\d+)_col_(\d+)', str(dataset))
    return (int(match.group(1)), int(match.group(2))) if match else (None, None)


def envelope_offset(results: Dict[str, Any], calibfile: str, outliers: float = 0.02,
                    min_dips: int = 10, nb_cpus: int = 1) -> Tuple[float, Dict[int, float]]:
    """position along the beam (microns) of the shallowest sources of a wire scan with a calibration: for each wire,
    the quantile 'outliers' of ybeam of its dips; the offset is the median over the wires with min_dips dips
    (nan if none). The difference of offsets of two scans is the shift of the sample surface along the beam. Offsets
    are found within ybeam_range of the quick daxm parameters (shifts larger than this range are not found)"""
    geometry = QD.WireGeometry.from_files(calibfile, results['detfile'], results['wire_positions'],
                                          results.get('yref', 0.), sample_tilt=results.get('sample_tilt', 40.))
    # ybeam_range of the analysis: a wider range lets dips be assigned to the neighbouring wire (one wire spacing away)
    dips, _ = QD.analyse(results['signal'], results['xy'], geometry, results['params'], nb_cpus)
    per_wire = {}
    for iw in range(geometry.nb_wires):
        values = dips['ybeam'][(dips['wire'] == iw) & np.isfinite(dips['ybeam'])]
        if len(values) >= min_dips:
            per_wire[iw] = float(np.quantile(values, outliers))
    return (float(np.median(list(per_wire.values()))) if per_wire else np.nan), per_wire


def shift_calib(calibfile: str, offset_um: float, path: Union[str, Path]) -> str:
    """copy of a .calib file with p0 of all the wires shifted by offset_um (microns): the depth zero moved by
    offset_um along the beam (wires moving along the beam, u1 = u2 ~ 0). Other parameters unchanged"""
    with open(calibfile, 'r') as f:
        content = json.load(f)
    for wire in content['wires']:
        wire['p0'] = float(wire['p0']) + float(offset_um) * 1e-3
    content['p0_offset_um'] = float(offset_um)
    content['reference_calib'] = str(calibfile)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1))
    return str(path)


class P0OffsetSlider:
    """abacus of the dips of a wire scan (image index of the dip center vs pixel Y) with the lines of the wires for a
    depth zero moved along the beam: p0 of all the wires shifted by the slider (microns), as for another sample
    (other thickness, other height) or another place of the sample than the one of the wires calibration (e.g. Ge
    reference -> sample of interest)

    1. slider (or box): move the 4 lines of depth 0 (solid) onto the 4 clusters of dips, at their shallowest dips
    2. 'refine': fit of the shift around the slider value (find_p0_shift(), +- window µm, a few seconds): the
       shallowest dips of each wire on its line of depth 0
    3. 'use this calibration' (use()): writes <results folder>/wirescalib/<calib>_p0shift_<value>um.calib
       (shift_calib()), records it in daxm.yaml of the scan (cfg) and analyses the dips and depths of results again
       with it (profiles kept, seconds): cfg and results are updated in place, the next cells use them. CALIBFILE =
       'auto' then chooses it for this scan and the scans of the same sample folder (existing_calibration())

    cfg, results: configuration and quick daxm results of the scan; calibfile: wires calibration (default
        cfg['wires']['calibfile'], e.g. the one made with Ge in notebook 1); shift: start value (microns);
        span: range of the slider (+- microns around shift); window: range of the refinement (+- microns)
    Dips coloured by their depth below the line of the wire just before them (grey: none within 300 µm).
    P0OffsetSlider.value: current shift (microns); .calibfile: last written calibration"""

    def __init__(self, cfg: dict, results: Dict[str, Any], calibfile: Optional[str] = None, shift: float = 0.,
                 span: float = 1500., window: float = 50., outliers: float = 0.02, figsize=(10, 6)):
        import matplotlib.pyplot as plt
        from LaueTools import dict_LaueTools as DictLT
        self.cfg, self.results, self.outliers, self.window = cfg, results, outliers, window
        self.source_calib = str(calibfile or cfg['wires']['calibfile'] or results.get('calibfile') or '')
        if not self.source_calib:
            raise ValueError('no wires calibration: set CALIBFILE (e.g. the calibration made with Ge, notebook 1)')
        self.geometry = QD.WireGeometry.from_files(self.source_calib, results['detfile'], results['wire_positions'],
                                                   results.get('yref', 0.), sample_tilt=results.get('sample_tilt', 40.))
        with open(self.source_calib, 'r') as f:
            self.p0 = [float(w['p0']) for w in json.load(f)['wires']]
        dips = results['dips']
        ok = np.isfinite(dips['entry']) & np.isfinite(dips['exit'])
        self.center = (0.5 * (dips['entry'] + dips['exit']))[ok]
        self.Y = np.asarray(dips['Y'], float)[ok]
        self.value = float(shift)
        self.refined = None
        self.calibfile = None
        framedim = DictLT.dict_CCD[results['scan']['CCDLabel']][0]
        self.ys = np.arange(0, framedim[0], 25)
        self.fig, self.ax = plt.subplots(figsize=figsize, layout='constrained')
        ax = self.ax
        cmap = plt.get_cmap('turbo').copy()
        cmap.set_bad('0.6')
        self.sc = ax.scatter(self.Y, self.center, c=np.full(len(self.Y), np.nan), s=9, cmap=cmap, vmin=-20, vmax=150,
                             plotnonfinite=True)
        self.fig.colorbar(self.sc, ax=ax, label='depth below the line of its wire, shifted zero (µm)')
        self.lines0 = [ax.plot([], [], '-', color='k', lw=1.2, label='wires, depth 0' if iw == 0 else None)[0]
                       for iw in range(self.geometry.nb_wires)]
        self.lines50 = [ax.plot([], [], '--', color='k', lw=0.7, label='wires, depth 50 µm' if iw == 0 else None)[0]
                        for iw in range(self.geometry.nb_wires)]
        ax.set_xlim(self.ys[0], self.ys[-1])
        ax.set_ylim(0, len(results['wire_positions']) - 1)
        ax.set_xlabel('pixel Y of spot'); ax.set_ylabel('image index of dip center'); ax.legend(fontsize=7, loc='upper left')
        try:
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError:
            self._set(self.value)
            print('ipywidgets not installed: ._set(shift) to move the lines, .refine(), .write()')
            return
        self.slider = widgets.FloatSlider(value=self.value, min=self.value - span, max=self.value + span, step=1.,
                                          description='p0 shift (µm)', continuous_update=True, readout=False,
                                          style={'description_width': 'initial'}, layout=widgets.Layout(width='55%'))
        self.box = widgets.FloatText(value=self.value, step=0.5, layout=widgets.Layout(width='90px'))
        widgets.jslink((self.slider, 'value'), (self.box, 'value'))
        self.button_refine = widgets.Button(description='refine', tooltip=f'fit of the shift around the value '
                                            f'(+- {window:g} µm): shallowest dips of each wire on its line')
        self.button_write = widgets.Button(description='use this calibration', button_style='success',
                                           layout=widgets.Layout(width='auto'),
                                           tooltip='writes the calibration with p0 shifted by the value, records it in '
                                                   'daxm.yaml and analyses the dips again with it (results, cfg)')
        self.info = widgets.HTML()
        self.slider.observe(lambda change: self._set(change['new']), names='value')
        self.button_refine.on_click(lambda b: self._safe(self.refine))
        self.button_write.on_click(lambda b: self._safe(self.use))
        display(widgets.VBox([widgets.HBox([self.slider, self.box, self.button_refine, self.button_write]), self.info]))
        self._set(self.value)

    def _set(self, value: float):
        self.value = float(value)
        for ybeam, lines in ((self.value, self.lines0), (self.value + 50., self.lines50)):
            centers = self.geometry.shadow_lines(self.ys, ybeam_um=ybeam)['center']
            for line, c in zip(lines, centers):
                line.set_data(self.ys, c)
        wire, depth = p0_shift_depths(self.geometry, self.Y, self.center, self.value)
        self.sc.set_array(np.where(wire >= 0, depth, np.nan))
        refined = '' if self.refined is None else f' (refined: {self.refined:+.1f} µm)'
        self.ax.set_title(f'p0 of all the wires shifted by {self.value:+.1f} µm{refined}', fontsize=10)
        self.fig.canvas.draw_idle()
        if hasattr(self, 'info'):
            parts = []
            for iw in range(self.geometry.nb_wires):
                mine = (wire == iw) & np.isfinite(depth)
                if mine.sum() >= 3:
                    parts.append(f'wire {iw}: {np.quantile(depth[mine], self.outliers):+.1f} ({int(mine.sum())} dips)')
            p0 = ', '.join(f'{p + self.value * 1e-3:.4f}' for p in self.p0)
            self.info.value = ('shallowest dips of each wire below its line of depth 0 (µm; 0: on the line): '
                               + (', '.join(parts) or '- (move the lines onto the clusters of dips)')
                               + f'<br>p0 of the wires (mm): {p0} (calibration {Path(self.source_calib).name}, '
                               f'p0 + {self.value:+.1f} µm)')

    def _safe(self, action):
        """button action: an error is shown below the slider (else only in the log console of JupyterLab)"""
        try:
            action()
        except Exception as err:   # (shown, not raised: callback of a widget)
            import html
            self.info.value += f"<br><b style='color:red'>{type(err).__name__}: {html.escape(str(err))}</b>"

    def refine(self) -> float:
        """fit of the shift around the current value (+- window), then shown (slider moved)"""
        if hasattr(self, 'info'):
            self.info.value = 'refining ...'
        value, per_wire, nb = find_p0_shift(self.geometry, self.Y, self.center, self.outliers, start=self.value,
                                            window=self.window)
        self.refined = value
        if hasattr(self, 'slider'):
            self.slider.value = value   # (calls _set)
        else:
            self._set(value)
        print(f'refined p0 shift: {value:+.1f} µm ({nb} dips at 0 - 150 µm below a line)')
        return value

    def use(self, value: Optional[float] = None) -> str:
        """writes the calibration with p0 shifted by value (default: the slider), records it in daxm.yaml of the scan
        and analyses the dips and depths of results again with it: cfg and results updated in place. Shift 0:
        nothing changed (calibration of cfg kept)"""
        value = self.value if value is None else float(value)
        if abs(value) < 0.05:
            print(f"p0 shift 0: calibration unchanged ({Path(self.cfg['wires']['calibfile']).name}); move the slider "
                  "onto the clusters of dips (and 'refine') first")
            return self.cfg['wires']['calibfile']
        path = self.write(value)
        cfg = new_config(self.cfg['configfile'], calibfile=path)
        self.cfg.clear(); self.cfg.update(cfg)
        results = self.results
        results['calibfile'] = path
        results['dips'], results['spots'] = QD.analyse(results['signal'], results['xy'], QD.geometry_of_results(results),
                                                       results['params'], GT.available_cpus())
        QD.save_results(results, output_files(self.cfg)['quickdaxm'])
        found = int(np.sum(np.isfinite(results['spots']['ybeam'])))
        message = (f"calibration used: {Path(path).name} recorded in {self.cfg['configfile']}; dips analysed again: "
                   f"{found} / {len(results['spots']['ybeam'])} spots with a depth")
        print(message)
        if hasattr(self, 'info'):
            self.info.value += f'<br><b>{message}</b>'
        return path

    def write(self, value: Optional[float] = None) -> str:
        """writes the calibration with p0 shifted by value (default: the slider) and prints CALIBFILE"""
        value = self.value if value is None else float(value)
        folder = Path(self.cfg['output']['folder']) / 'wirescalib'
        path = folder / f'{Path(self.source_calib).stem}_p0shift_{value:+.1f}um.calib'
        self.calibfile = shift_calib(self.source_calib, value, path)
        message = f"p0 shifted by {value:+.1f} µm: CALIBFILE = '{self.calibfile}'"
        print(message)
        if hasattr(self, 'info'):
            self.info.value += f'<br><b>{message}</b>'
        return self.calibfile


def p0_shift_depths(geometry, Y, center, shift_um: float, max_depth: float = 300., ystep: float = 20.):
    """for dips (pixel Y, image index of their center) and the wires with p0 shifted by shift_um: wire of each dip
    (the line of depth 0 just before it, -1: none within max_depth) and its depth below this line (microns, from
    the lines of depth 0 and 50 µm, linear between them). Lines computed every ystep pixels and interpolated"""
    Y = np.asarray(Y, float)
    grid = np.arange(np.floor(Y.min() / ystep) * ystep, Y.max() + ystep, ystep) if len(Y) else np.array([0.])
    lines0 = geometry.shadow_lines(grid, ybeam_um=shift_um)['center']
    lines50 = geometry.shadow_lines(grid, ybeam_um=shift_um + 50.)['center']
    c0 = np.array([np.interp(Y, grid, line) for line in lines0])
    c50 = np.array([np.interp(Y, grid, line) for line in lines50])
    slope = (c50 - c0) / 50.                                  # images per micron, (nb wires, nb dips)
    depth = (center[None, :] - c0) / np.where(np.abs(slope) > 1e-9, slope, np.nan)
    valid = np.isfinite(depth) & (depth >= -10.) & (depth <= max_depth)
    best = np.where(valid, depth, np.inf).argmin(axis=0)      # shallowest positive depth: the line just before
    d = depth[best, np.arange(len(Y))]
    found = valid[best, np.arange(len(Y))]
    return np.where(found, best, -1), np.where(found, d, np.nan)


def find_p0_shift(geometry, Y, center, outliers: float = 0.02, start: Optional[float] = None, window: float = 50.,
                  search=(-2000., 2000.), min_dips: int = 5):
    """shift of p0 of all the wires (microns) putting the lines of depth 0 on the shallowest dips of a wire scan
    (Y: pixel Y, center: image index of the dip centers), independently of a quick daxm depth range: the shift with
    the most dips at 0 - 150 µm below a line within start +- window (steps of 2 µm then 0.5 µm; start None: the
    whole range search, steps of 10 µm, slow), then the shallowest dips (quantile outliers) of each wire put on its
    line. Returns (shift, {wire: shallowest depth after the shift}, nb of dips at 0 - 150 µm)"""
    def score(shift):
        _, depth = p0_shift_depths(geometry, Y, center, shift)
        return int(np.sum((depth >= -3.) & (depth <= 150.)))
    if start is None:
        coarse = np.arange(search[0], search[1] + 1e-6, 10.)
        best = coarse[int(np.argmax([score(v) for v in coarse]))]
        window = 15.
    else:
        coarse = np.arange(start - window, start + window + 1e-6, 2.)
        best = coarse[int(np.argmax([score(v) for v in coarse]))]
        window = 2.
    fine = np.arange(best - window, best + window + 1e-6, 0.5 if start is not None else 1.)
    best = fine[int(np.argmax([score(v) for v in fine]))]

    def envelopes_at(shift):
        wire, depth = p0_shift_depths(geometry, Y, center, shift)
        return {int(iw): float(np.quantile(depth[wire == iw], outliers)) for iw in np.unique(wire[wire >= 0])
                if (wire == iw).sum() >= min_dips}
    # many shifts may keep all the dips at 0 - 150 µm (sources at the surface, e.g. Ge): the shallowest dips of each
    # wire are put on its line, iteratively (dips may change of wire when the lines move)
    envelopes = envelopes_at(best)
    for _ in range(10):
        if not envelopes:
            break
        step = float(np.median(list(envelopes.values())))
        best += step
        envelopes = envelopes_at(best)
        if abs(step) < 0.2:
            break
    return round(float(best), 1), envelopes, score(best)


def grid_folder(table, index, name: Optional[str] = None) -> Path:
    """default folder of the results of a grid: <PROCESSED_DATA (or output root)>/<sample>/<name> (name: default
    <sample>_quickdaxm_grid), from the results folder of a wire scan of the grid"""
    workdir = Path(table.at[index, 'workdir'])        # <root>/<sample>/<dataset>/scanXXXX/daxm
    sample = workdir.parents[2]
    return sample / (name or f'{sample.name}_quickdaxm_grid')


def reference_offset(table, calibfile: str, first_index: int, nb_cpus: Optional[int] = None,
                     settings: Optional[dict] = None, verbose: bool = True) -> float:
    """envelope offset (envelope_offset()) of the wire scan the calibration was made with (the scan of the table
    whose results folder contains calibfile; its quick daxm results are computed if needed): the p0 of each scan of the
    grid is shifted by (its offset - this offset). Calibration of another origin (Ge scan of another sample folder,
    .calib file given): the first scan of the grid (index first_index) is the reference"""
    calibfile = Path(calibfile).resolve()
    owner = next((int(i) for i in table.index if Path(table.at[i, 'workdir']).resolve() in calibfile.parents), None)
    index = owner if owner is not None else int(first_index)
    if verbose:
        print(f"reference of the p0 shifts: {table.at[index, 'dataset']}"
              + ('' if owner is not None else ' (first scan of the grid: calibration not made with a scan of the table)'))
    output = Path(table.at[index, 'workdir']) / 'quickdaxm.h5'
    if output.exists():
        results = QD.load_results(str(output))
    else:
        cfg = config_for_scan(table, index, detfile=(settings or {}).get('detfile', 'auto'), calibfile=None,
                              verbose=False, **(settings or {}).get('quickdaxm', {}))
        results = run_quickdaxm(cfg, resource='kernel', nb_cpus=nb_cpus)
    offset, per_wire = envelope_offset(results, str(calibfile))
    if verbose:
        print(f'reference offset: {offset:.2f} µm (per wire: {{{", ".join(f"{k}: {v:.1f}" for k, v in per_wire.items())}}})')
    return offset


def _layer_files_folder(settings: dict) -> Path:
    return Path(settings['grid_folder']) / 'layers'


def process_grid_scan(table, index, settings: dict, position: int, nb_cpus: Optional[int] = None,
                      verbose: bool = False) -> dict:
    """quick daxm of one wire scan of a grid: dips, depth with the calibration (p0 shifted by the envelope offset of
    the scan), checks, depth layers and their .cor files (<grid folder>/layers/layer_<position><layer>.cor, 2theta
    and chi of each spot from its own depth). Summary written in <results folder of the scan>/grid_summary.json"""
    row = table.loc[index]
    cfg = config_for_scan(table, index, detfile=settings['detfile'], calibfile=settings['calibfile'],
                          verbose=verbose, **settings['quickdaxm'])
    results = run_quickdaxm(cfg, resource='kernel', nb_cpus=nb_cpus, redo=settings['redo'])
    summary = {'dataset': row['dataset'], 'position': int(position), 'workdir': str(row['workdir']),
               'start': row['start'], 'calibfile': settings['calibfile'], 'offset': np.nan, 'p0_shift': 0.}
    summary['row'], summary['col'] = grid_position(row['dataset'])
    if settings['calibfile'] and settings['p0_offset'] == 'envelope':
        offset, per_wire = envelope_offset(results, settings['calibfile'], settings['offset_outliers'],
                                           settings['offset_min_dips'], nb_cpus or 1)
        summary.update(offset=offset, offsets_per_wire=per_wire)
        if np.isfinite(offset):
            shift = offset - float(settings['reference_offset'])
            calib = shift_calib(settings['calibfile'], shift, Path(row['workdir']) / 'wirescalib' / 'wires_grid.calib')
            new_config(cfg['configfile'], calibfile=calib)
            results.update(calibfile=calib)
            results['dips'], results['spots'] = QD.analyse(results['signal'], results['xy'],
                                                           QD.geometry_of_results(results), results['params'],
                                                           nb_cpus or 1)
            QD.save_results(results, output_files(cfg)['quickdaxm'])
            summary.update(p0_shift=shift, calibfile=calib)
    spots, dips = results['spots'], results['dips']
    two = spots['nb_dips'] > 1
    found = np.isfinite(spots['ybeam'])
    summary.update(nb_spots=int(len(spots['X'])), nb_dips=int(len(dips['spot'])), spots_with_depth=int(found.sum()),
                   spread=float(np.median(spots['spread'][two])) if two.any() else np.nan,
                   nb_two_wires=int(two.sum()),
                   mismatch=float(np.nanmedian(dips['mismatch'])) if np.isfinite(dips['mismatch']).any() else np.nan,
                   ybeam_median=float(np.median(spots['ybeam'][found])) if found.any() else np.nan)
    layers = []
    if results.get('calibfile'):
        folder = _layer_files_folder(settings)
        results = dict(results, detector_offset=cfg['sample'].get('detector_offset', 'auto'))
        for layer in QD.depth_layers(results, settings['layer_bandwidth'], settings['layer_min_spots'],
                                     settings['layer_prominence']):
            name = f"layer_{int(position):04d}{layer['index']:02d}"
            corfile = QD.write_cor(results, name, str(folder), layer['spots'], ybeam_for_angles='spot')
            layers.append({key: value for key, value in layer.items() if key != 'spots'} | {'file': corfile})
        if settings['write_slices']:
            write_quickdaxm_files(cfg, results, verbose=False)
    summary['layers'] = layers
    summary['nb_layers'] = len(layers)
    Path(summary['workdir'], 'grid_summary.json').write_text(json.dumps(summary, indent=1, default=float))
    return summary


def _grid_table(settings: dict):
    table = list_wire_scans(settings['raw_data_folder'], contains=settings['contains'],
                            output_root=settings['output_root'], verbose=False)
    # position of each scan in the whole grid (a job of run_quickdaxm_grid() gets a part of the scans)
    positions = settings.get('positions') or {name: k for k, name in enumerate(settings['datasets'])}
    return table, positions


def _grid_scans_worker(settings: dict, nb_cpus: int, queue) -> None:
    """compute_quickdaxm_grid() of a part of the scans in a child process: each summary sent to queue"""
    for summary in compute_quickdaxm_grid(settings, nb_cpus, scans_in_parallel=1, verbose=False):
        queue.put(summary)


def compute_quickdaxm_grid(settings: dict, nb_cpus: Optional[int] = None, progress_callback=None,
                           scans_in_parallel: Optional[int] = None, verbose: bool = True) -> List[dict]:
    """process_grid_scan() of all the wire scans settings['datasets'] in this process (and its children). Returns the
    summaries

    :param scans_in_parallel: nb of scans processed at the same time, each with nb_cpus / scans_in_parallel processes
        (default: one scan per 8 cpus, e.g. 24 on a magnifix node). Only the reading of the images of a scan uses many
        cpus; its analysis (dips, envelope, layers) uses one: several scans at once keep the cpus of a node busy
        (a Zr grid on magnifix3, 28 new scans per node: 1 at a time ~8 min, 6 at a time 1:50, 24 at a time 1:20)
    """
    import time
    settings = {**GRID_SETTINGS, **settings}
    datasets = list(settings['datasets'])
    nb_cpus = int(nb_cpus or GT.available_cpus())
    if scans_in_parallel is None:
        scans_in_parallel = settings.get('scans_in_parallel') or nb_cpus // 8
    scans_in_parallel = max(1, min(int(scans_in_parallel), len(datasets)))
    t0 = time.time()
    summaries = []
    if scans_in_parallel > 1:
        import multiprocessing
        context = multiprocessing.get_context('fork')
        positions = settings.get('positions') or {name: k for k, name in enumerate(datasets)}
        datasets = _pending_first(dict(settings, datasets=datasets))
        queue = context.Queue()
        children = []
        for k in range(scans_in_parallel):
            part = dict(settings, datasets=datasets[k::scans_in_parallel], positions=positions)
            child = context.Process(target=_grid_scans_worker, args=(part, max(1, nb_cpus // scans_in_parallel), queue))
            child.start()
            children.append(child)
        import queue as queuelib
        while len(summaries) < len(datasets):
            try:
                summaries.append(queue.get(timeout=10))
            except queuelib.Empty:
                if not any(child.is_alive() for child in children):
                    break
                continue
            if progress_callback is not None:
                progress_callback(len(summaries), len(datasets))
            print(f'{len(summaries)}/{len(datasets)} wire scans done ({time.time() - t0:.0f} s, '
                  f'{scans_in_parallel} at a time)', flush=True)
        for child in children:
            child.join()
        done = {s['dataset'] for s in summaries}
        for name in datasets:   # child process killed (memory...): its remaining scans reported as errors
            if name not in done:
                summaries.append({'dataset': name, 'position': positions[name], 'error': 'not processed (child process died)'})
        return summaries
    table, positions = _grid_table(settings)
    indices = {table.at[i, 'dataset']: int(i) for i in table.index}
    for k, name in enumerate(datasets):
        try:
            summaries.append(process_grid_scan(table, indices[name], settings, positions[name], nb_cpus))
        except Exception as exc:   # one bad scan does not stop the grid
            summaries.append({'dataset': name, 'position': positions[name], 'error': f'{type(exc).__name__}: {exc}'})
            print(f'{name}: {type(exc).__name__}: {exc}', flush=True)
        if progress_callback is not None:
            progress_callback(k + 1, len(datasets))
        if verbose:
            print(f"{k + 1}/{len(datasets)} wire scans done ({time.time() - t0:.0f} s)", flush=True)
    return summaries


def _pending_first(settings: dict) -> List[str]:
    """datasets of the grid, those without quick daxm results first (or all with redo), then those already done
    (reloaded, ~4 s instead of ~17 s): dealt in turn to the jobs and to the scans processed at the same time, each gets
    the same share of each kind"""
    datasets = list(settings['datasets'])
    if settings.get('redo'):
        return datasets
    try:
        table, _ = _grid_table(settings)
        workdirs = {table.at[i, 'dataset']: table.at[i, 'workdir'] for i in table.index}
    except Exception:
        return datasets
    done = {name for name in datasets if name in workdirs and (Path(workdirs[name]) / 'quickdaxm.h5').exists()}
    return [n for n in datasets if n not in done] + [n for n in datasets if n in done]


def write_grid_settings(settings: dict) -> Path:
    """<grid folder>/grid_settings.json: the settings of the grid (reports, reloading the grid without notebook)"""
    settings = {**GRID_SETTINGS, **settings}
    path = Path(settings['grid_folder']) / 'grid_settings.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: v for k, v in settings.items() if k != 'positions'}, indent=1, default=str))
    return path


def run_quickdaxm_grid(settings: dict, *args, report: bool = False, report_gallery: bool = False, **kwargs):
    """_run_quickdaxm_grid() (see its docstring), then with report=True the report of the grid (LaueTools.reports:
    <grid folder>/report, PNG figures and PDF) when the scans are done (not with wait=False)"""
    write_grid_settings(settings)
    out = _run_quickdaxm_grid(settings, *args, **kwargs)
    if report and kwargs.get('wait', True):
        from LaueTools import reports as RP
        try:
            RP.report(Path({**GRID_SETTINGS, **settings}['grid_folder']), steps=['grid'], gallery=report_gallery)
        except Exception as exc:
            GT.printyellow(f'report of the grid not made: {type(exc).__name__}: {exc}')
    return out


def _run_quickdaxm_grid(settings: dict, resource: str = 'kernel', nb_cpus: Optional[int] = None,
                       nb_jobs: Optional[int] = None, time_limit: str = '02:00:00', mem_per_cpu: str = '2G',
                       wait: bool = True):
    """quick daxm of the wire scans of a grid (settings: see GRID_SETTINGS):
    resource 'kernel': in this process; 'local' or a SLURM resource: the scans are shared between nb_jobs jobs
    (default: nb of nodes of the resource, e.g. 3 for magnifix3: 3 jobs of one node each), one scan out of nb_jobs
    each. In each process, several scans at a time (compute_quickdaxm_grid(): one per 8 cpus)

    :return: table of the summaries (load_grid_summary()) if wait, else the list of jobs
    """
    settings = {**GRID_SETTINGS, **settings}
    grid_folder = Path(settings['grid_folder'])
    grid_folder.mkdir(parents=True, exist_ok=True)
    if resource == 'kernel':
        compute_quickdaxm_grid(settings, nb_cpus)
        return load_grid_summary(settings)
    import LaueTools.scripts.workflowlauncher as WL
    definition = WL.COMPUTING_RESOURCES.get(resource, {})
    nodes = int(definition.get('nodes', 1))
    nb_jobs = nb_jobs or nodes
    if nodes > 1:   # one node per job
        resource = next((name for name, res in WL.COMPUTING_RESOURCES.items()
                         if res.get('partition') == definition.get('partition') and res.get('nodes', 1) == 1), resource)
    jobs = []
    order = _pending_first(settings)
    for k in range(nb_jobs):   # interleaved, scans to compute first: as many new scans and done scans in each job
        chunk = order[k::nb_jobs]
        if not len(chunk):
            continue
        part = dict(settings, datasets=list(chunk))
        part['positions'] = {name: settings['datasets'].index(name) for name in chunk}
        output = str(grid_folder / 'jobs' / f'grid_part{k}of{nb_jobs}.json')
        jobs.append(WL.launch(WL.make_config(part, output, workflow='quickdaxm_grid'), resource=resource,
                              nbcpus=nb_cpus, time_limit=time_limit, mem_per_cpu=mem_per_cpu))
    if not wait:
        return jobs
    for job, status in zip(jobs, WL.wait_jobs(jobs, unit='scan')):   # all the jobs followed together
        if status['state'] != 'COMPLETED':
            GT.printred(f"job {job.describe(status)}\n{job.log_tail()}")
    return load_grid_summary(settings)


def _start_ignored(v):
    if v.get('BROWSE_CONFIGS') or v.get('CONFIG'):
        return 'the experiment is the one of CONFIG (BROWSE_CONFIGS: the file chosen in the menu)'
    if v.get('RAW_DATA_FOLDER'):
        return 'RAW_DATA_FOLDER is given'
    return None


# settings of the notebook 3_quick_daxm_grid (check_grid_settings()), in the order of its settings cell
GRID_NOTEBOOK_RULES = [
    {'names': ['MODE'], 'label': 'A. what'},
    {'names': ['EXP_ID'], 'label': 'B. experiment', 'ignored': _start_ignored},
    {'names': ['GRID_FILTER', 'MAX_SCANS'], 'label': 'B. grid'},
    {'names': ['DETFILE', 'CALIBFILE', 'P0_OFFSET'], 'label': 'C1. calibrations',
     'ignored': lambda v: "MODE = 'show' (results reloaded)" if v.get('MODE') == 'show' else None},
    {'names': ['OFFSET_OUTLIERS'], 'label': 'C1. p0 shifts',
     'ignored': lambda v: "MODE = 'show' (results reloaded)" if v.get('MODE') == 'show' else
     ('P0_OFFSET = None' if not v.get('P0_OFFSET') else None)},
    {'names': ['QUICKDAXM', 'LAYER_BANDWIDTH', 'LAYER_MIN_SPOTS', 'LAYER_PROMINENCE', 'REDO'],
     'label': 'C2. quick daxm, layers',
     'ignored': lambda v: "MODE = 'show' (results reloaded)" if v.get('MODE') == 'show' else None},
    {'names': ['RESOURCE'], 'label': 'C3. computing',
     'ignored': lambda v: "MODE = 'show' (results reloaded)" if v.get('MODE') == 'show' else None},
    {'names': ['NB_JOBS', 'TIME_LIMIT'], 'label': 'C3. SLURM jobs',
     'ignored': lambda v: "MODE = 'show' (results reloaded)" if v.get('MODE') == 'show' else
     ("RESOURCE = 'kernel' (no SLURM job)" if v.get('RESOURCE') in ('kernel', 'local') else None)},
    {'names': ['INDEXING', 'INDEX_RESOURCE'], 'label': 'C4. indexation',
     'ignored': lambda v: "MODE = 'show' (results reloaded)" if v.get('MODE') == 'show' else None},
    {'names': ['INDEX_TIME_LIMIT'], 'label': 'C4. SLURM jobs',
     'ignored': lambda v: "MODE = 'show' (results reloaded)" if v.get('MODE') == 'show' else
     ("INDEX_RESOURCE = 'kernel' (no SLURM job)" if v.get('INDEX_RESOURCE') in ('kernel', 'local') else None)},
    {'names': ['MATERIALS', 'NB_GRAINS', 'MIN_SPOTS', 'MAX_PIXDEV', 'ORIENTATION_THRESHOLD', 'BEAM_SIGN'],
     'label': 'D. grains'},
    {'names': ['EXP_PARENT', 'EXP_DATE'], 'label': 'E. data folders', 'ignored': _start_ignored},
    {'names': ['RAW_DATA_FOLDER'], 'label': 'E. data folders',
     'ignored': lambda v: 'None: built from EXP_ID, EXP_PARENT, EXP_DATE' if not v.get('RAW_DATA_FOLDER')
     and not (v.get('BROWSE_CONFIGS') or v.get('CONFIG')) else
     ('the experiment is the one of CONFIG' if (v.get('BROWSE_CONFIGS') or v.get('CONFIG')) else None)},
    {'names': ['GRID_NAME', 'OUTPUT_ROOT', 'NB_CPUS'], 'label': 'E. results, cpus'},
    {'names': ['CONFIG', 'BROWSE_CONFIGS'], 'label': 'E. start from a YAML',
     'ignored': lambda v: 'not needed for a grid (the grid is chosen by GRID_FILTER)'
     if not (v.get('BROWSE_CONFIGS') or v.get('CONFIG')) else None},
]


def check_grid_settings(values: dict, wirescans, grid, verbose: bool = True) -> dict:
    """check of the settings of the notebook 3_quick_daxm_grid after STEP 1 (values: globals() of the notebook;
    wirescans: table of list_wire_scans() with GRID_FILTER; grid: its scans kept): settings used and ignored (see
    GRID_NOTEBOOK_RULES), the grid found and warnings (several grids selected by GRID_FILTER, scans at the same place
    of the grid, nothing to show ...)"""
    import LaueTools.map_workflow as MW
    notes, warnings = [], []
    mode = values.get('MODE')
    if mode not in ('show', 'compute'):
        warnings.append(f"MODE = {mode!r}: 'show' or 'compute'")
    grid_filter = values.get('GRID_FILTER') or ''
    if not grid_filter.strip():
        warnings.append("GRID_FILTER = '': all the wire scans of the experiment are taken as one grid. Give words of the "
                        "dataset names of the grid, e.g. 'NiTilattes3_row -mercredi'")
    if len(grid):
        samples = sorted({Path(w).parents[2].name for w in grid['workdir']})
        if len(samples) > 1:
            warnings.append(f'GRID_FILTER {grid_filter!r} selects wire scans of {len(samples)} sample folders: '
                            f'{samples[:6]}: make it more precise')
        positions = [grid_position(d) for d in grid['dataset']]
        if any(r is None for r, _ in positions):
            missing = [d for d, (r, _) in zip(grid['dataset'], positions) if r is None]
            warnings.append(f'{len(missing)} scans without row and column in their name (e.g. {missing[0]}): not a grid, '
                            'or other wire scans selected by GRID_FILTER (grid order: acquisition order)')
        else:
            counts = {}
            for p in positions:
                counts[p] = counts.get(p, 0) + 1
            twice = [p for p, n in counts.items() if n > 1]
            if twice:
                warnings.append(f'{len(twice)} places of the grid with several scans (e.g. row, col {twice[0]}): two grids '
                                'selected by GRID_FILTER?')
            rows = max(r for r, _ in positions) + 1
            cols = max(c for _, c in positions) + 1
            notes.append(f"grid {rows} rows x {cols} columns: {len(grid)} scans ({grid['dataset'].iloc[0]} ... "
                         f"{grid['dataset'].iloc[-1]})")
        left = wirescans[~wirescans.index.isin(grid.index)]
        bad = left[left['end'] != 'SUCCESS'] if 'end' in left else left
        if len(bad):
            notes.append(f"{len(bad)} scans left out (not SUCCESS): "
                         + ', '.join(f"{d} ({e})" for d, e in zip(bad['dataset'][:5], bad['end'][:5]))
                         + (' ...' if len(bad) > 5 else ''))
        if values.get('MAX_SCANS'):
            notes.append(f"MAX_SCANS = {values['MAX_SCANS']}: only the first scans (test)")
        first = int(grid.index[0])
        folder = grid_folder(wirescans, first, values.get('GRID_NAME')) if values.get('OUTPUT_ROOT') is None else \
            Path(values['OUTPUT_ROOT']) / (values.get('GRID_NAME') or 'quickdaxm_grid')
        done = sum((Path(w) / 'grid_summary.json').exists() for w in grid['workdir'])
        notes.append(f'grid results folder: {folder} ({done} of {len(grid)} scans processed)')
        if mode == 'show' and not done:
            warnings.append("MODE = 'show' but no scan of the grid processed: MODE = 'compute' first (or check "
                            'GRID_FILTER, GRID_NAME)')
        if mode == 'compute' and done and not values.get('REDO'):
            notes.append(f"MODE = 'compute': the {done} processed scans are reloaded if their settings did not change "
                         "(REDO = True: computed again); MODE = 'show' to only look at them")
    elif verbose:
        warnings.append(f'no wire scan ended with SUCCESS matches GRID_FILTER {grid_filter!r}')
    if values.get('BROWSE_CONFIGS') and values.get('CONFIG'):
        notes.append('BROWSE_CONFIGS = True: CONFIG is the file chosen in the menu, not the one of SETTINGS')
    return MW.explain_settings(values, GRID_NOTEBOOK_RULES, notes, warnings, verbose=verbose)


def load_grid_summary(settings: dict):
    """table (pandas DataFrame) of the summaries of the wire scans of a grid (grid_summary.json of each scan; scans
    not processed yet: missing), one line per scan, with row, col"""
    import pandas as pd
    settings = {**GRID_SETTINGS, **settings}
    table, positions = _grid_table(settings)
    rows = []
    for i in table.index:
        name = table.at[i, 'dataset']
        if name not in positions:
            continue
        path = Path(table.at[i, 'workdir']) / 'grid_summary.json'
        if path.exists():
            summary = json.loads(path.read_text())
            summary.pop('layers', None)
            summary.pop('offsets_per_wire', None)
            rows.append(summary)
    return pd.DataFrame(rows).sort_values('position').reset_index(drop=True) if rows else pd.DataFrame()


def load_grid_layers(settings: dict):
    """table (pandas DataFrame) of the depth layers of all the wire scans of a grid, one line per layer"""
    import pandas as pd
    settings = {**GRID_SETTINGS, **settings}
    table, positions = _grid_table(settings)
    rows = []
    for i in table.index:
        name = table.at[i, 'dataset']
        path = Path(table.at[i, 'workdir']) / 'grid_summary.json'
        if name in positions and path.exists():
            summary = json.loads(path.read_text())
            for layer in summary.get('layers', []):
                rows.append({'dataset': name, 'position': summary['position'], 'row': summary['row'],
                             'col': summary['col'], 'workdir': summary.get('workdir'), 'layer': layer['index'],
                             **{k: v for k, v in layer.items() if k != 'index'}})
    return pd.DataFrame(rows)


def grid_map(summary, column: str, layers=None) -> np.ndarray:
    """2D array (rows, cols) of a column of the table of load_grid_summary() (or of load_grid_layers() with layers:
    e.g. the shallowest layer of each scan, see the notebook), nan where missing"""
    data = summary if layers is None else layers
    rows, cols = data['row'].astype(int), data['col'].astype(int)
    out = np.full((rows.max() + 1, cols.max() + 1), np.nan)
    out[rows, cols] = data[column].astype(float)
    return out


GRID_CHECK_COLUMNS = ('advance_start_fluo', 'transient_end_fluo', 'advance_start_widths', 'transient_end_widths',
                      'offset', 'wire_spread', 'fluo_dip', 'mon_rel_std', 'gap_s')


def _scan_of_row(row: dict) -> Dict[str, Any]:
    return {'hdf5_file': row['hdf5_file'], 'scan_number': int(row['scan']), 'wire_motor': row['motor'],
            'nb_images': row['points']}


def _grid_scan_checks(args) -> dict:
    """checks of one wire scan of a grid (worker of grid_checks())"""
    row, motion, widths = args
    out = {'dataset': row['dataset'], 'position': row['position']}
    out['row'], out['col'] = grid_position(row['dataset'])
    try:
        scan = _scan_of_row(row)
        log = QD.scan_log(scan)
        output = Path(row['workdir']) / 'quickdaxm.h5'
        results = QD.load_results(str(output)) if output.exists() else None
        acq = QD.check_acquisition(scan, results, log=log, verbose=False)
        out.update({key: value for key, value in acq.items() if key not in ('title', 'warnings')})
        out['warnings'] = '; '.join(acq['warnings'])
        for motor in ('xech', 'yech', 'zech'):
            out[motor] = float(log['positioners_start'].get(motor, np.nan))
        summary = Path(row['workdir']) / 'grid_summary.json'
        if summary.exists():
            summary = json.loads(summary.read_text())
            out['offset'], out['p0_shift'] = summary.get('offset', np.nan), summary.get('p0_shift', np.nan)
            per_wire = {int(k): float(v) for k, v in (summary.get('offsets_per_wire') or {}).items()}
            for k, value in per_wire.items():
                out[f'offset_w{k}'] = value
            out['wire_spread'] = float(np.ptp(list(per_wire.values()))) if per_wire else np.nan
        if motion and results is not None and results.get('calibfile') and os.path.exists(results['calibfile']):
            table = QD.wire_motion(results, widths=widths)
            out.update(QD.wire_motion_summary(table, len(results['wire_positions'])))
    except Exception as exc:   # one bad scan does not stop the checks
        out['error'] = f'{type(exc).__name__}: {exc}'
    return out


def _scans_of_file(args) -> list:
    """start, end, title and start / end position of a motor of all the scans of a hdf5 file (worker of
    scan_positions())"""
    import h5py
    path, motor = args
    rows = []
    try:
        with h5py.File(path, 'r', locking=False) as f:
            for node in f.keys():
                try:
                    scan = f[node]
                    text = {key: scan[key][()] for key in ('title', 'start_time', 'end_time')}
                    text = {key: v.decode() if isinstance(v, bytes) else str(v) for key, v in text.items()}
                    instrument = scan['instrument']
                    values = [float(instrument[group][motor][()]) if motor in instrument.get(group, {}) else np.nan
                              for group in ('positioners_start', 'positioners_end')]
                except (KeyError, OSError, ValueError, TypeError):
                    continue
                rows.append({'dataset': Path(path).stem, 'node': node, **text, 'motor_start': values[0],
                             'motor_end': values[1]})
    except OSError:
        pass
    return rows


def scan_positions(raw_data_folder: Union[str, Path], motor: str = 'zf', nb_cpus: Optional[int] = None):
    """all the scans of an experiment (hdf5 files of the datasets, in parallel) with the position of a motor at their
    start and end: what the wire did between two wire scans (e.g. parked below the start position during a map)

    :return: pandas DataFrame sorted by end time: dataset, node, title, start_time, end_time, motor_start, motor_end
    """
    import glob
    import multiprocessing
    import pandas as pd
    files = sorted(glob.glob(os.path.join(str(raw_data_folder), '*', '*', '*.h5')))
    files = [path for path in files if os.path.basename(path)[:-3] == os.path.basename(os.path.dirname(path))]
    nb_cpus = max(1, min(nb_cpus or 32, len(files) // 20 + 1, len(os.sched_getaffinity(0))))
    tasks = [(path, motor) for path in files]
    if nb_cpus == 1:
        rows = [row for task in tasks for row in _scans_of_file(task)]
    else:
        with multiprocessing.Pool(nb_cpus) as pool:
            rows = [row for res in pool.map(_scans_of_file, tasks) for row in res]
    table = pd.DataFrame(rows, columns=['dataset', 'node', 'title', 'start_time', 'end_time', 'motor_start',
                                        'motor_end'])
    return table.sort_values('end_time').reset_index(drop=True)


def grid_checks(settings: dict, motion: bool = True, widths: bool = False, nb_cpus: Optional[int] = None,
                save: bool = True, verbose: bool = True):
    """checks of all the wire scans of a grid, from the experimental point of view, one line per scan:

    - acquisition (QD.check_acquisition()): wire steps, image period, mon, storage ring, missing images, dip of the
      fluo counter (the wire crossing the view of the fluorescence detector: its image index is a marker of the wire
      position at the end of the scan, independent of the images), sample position (xech, yech, zech);
    - sequence: time since the end of the previous scan (gap_s), wire position before the scan (end of the last
      scan of the experiment ended before it, any kind of scan, scan_before; see scan_positions()) and direction of the approach of the start position ('forward': in the scan direction,
      'backward': after a return of the wire, where a mechanical play shows);
    - motion of the wires from their shadows (motion=True, QD.wire_motion_summary(), quick daxm results needed):
      advance at the start of the scan and end of the transient, from the fluorescence edges (a few s per scan) and,
      if widths, from the widths of the Laue dips (slower);
    - envelope offsets of the grid processing (grid_summary.json): offset, p0_shift, per wire (offset_w<k>) and their
      spread (wire_spread: a drift of a wire, or of h or the tilts of the wires, if it changes over the grid).

    :return: pandas DataFrame sorted by start time (saved as <grid folder>/grid_checks.csv if save)
    """
    import multiprocessing
    import time
    import pandas as pd
    settings = {**GRID_SETTINGS, **settings}
    t0 = time.time()
    table, positions = _grid_table(settings)
    rows = [dict(table.loc[i].to_dict(), position=positions[table.at[i, 'dataset']]) for i in table.index
            if table.at[i, 'dataset'] in positions]
    nb_cpus = max(1, min(nb_cpus or 16, len(rows), len(os.sched_getaffinity(0))))
    tasks = [(row, motion, widths) for row in rows]
    if nb_cpus == 1:
        out = [_grid_scan_checks(task) for task in tasks]
    else:
        with multiprocessing.Pool(nb_cpus) as pool:
            out = pool.map(_grid_scan_checks, tasks)
    checks = pd.DataFrame(out)
    if 'start_time' not in checks:
        return checks
    checks = checks.sort_values('start_time').reset_index(drop=True)
    # wire position before each scan: end of the previous scan (for the first one: previous wire scan of the experiment)
    before = checks['wire_end'].shift(1)
    gaps = [np.nan] + [(pd.Timestamp(a) - pd.Timestamp(b)).total_seconds()
                       for a, b in zip(checks['start_time'].iloc[1:], checks['end_time'].iloc[:-1])]
    try:   # position of the wire before each scan: end of the last scan of the experiment (any scan: maps, ct...)
        history = scan_positions(settings['raw_data_folder'], rows[0]['motor'] if rows else 'zf')
        ends = history['end_time'].values
        for k in checks.index:
            j = np.searchsorted(ends, checks.at[k, 'start_time']) - 1
            if j >= 0:
                before.iloc[k] = history['motor_end'].iloc[j]
                gaps[k] = (pd.Timestamp(checks.at[k, 'start_time']) - pd.Timestamp(ends[j])).total_seconds()
                checks.at[k, 'scan_before'] = f"{history['dataset'].iloc[j]} {history['title'].iloc[j]}"
    except Exception as exc:
        print(f'position of the wire before the scans: previous scans of the grid only ({type(exc).__name__}: {exc})')
    checks['wire_before'], checks['gap_s'] = before, gaps
    direction = np.sign(checks['step_um'].astype(float))
    move = (checks['wire_start'] - checks['wire_before']) * direction
    checks['approach'] = np.where(~np.isfinite(move), '?', np.where(move >= 0, 'forward', 'backward'))
    if save and settings.get('grid_folder'):
        path = Path(settings['grid_folder']) / 'grid_checks.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        checks.to_csv(path, index=False)
    if verbose:
        print(f'checks of {len(checks)} wire scans in {time.time() - t0:.0f} s')
        if 'advance_start_fluo' in checks:
            for approach, group in checks.groupby('approach'):
                print(f"  approach {approach}: {len(group)} scans, shadow advance at the start (fluo, images): median "
                      f"{group['advance_start_fluo'].median():+.1f}, transient end: image "
                      f"{group['transient_end_fluo'].median():.0f}")
        bad = checks[checks['warnings'].fillna('') != ''] if 'warnings' in checks else []
        for _, row in (bad.iterrows() if len(bad) else []):
            print(f"  {row['dataset']}: {row['warnings']}")
        if 'error' in checks:
            for _, row in checks[checks['error'].notna()].iterrows():
                print(f"  {row['dataset']}: {row['error']}")
    return checks


def plot_grid_checks(checks, columns: Sequence[str] = GRID_CHECK_COLUMNS, kind: str = 'map', ncols: int = 3,
                     panel_size=(4.5, 2.6)):
    """columns of the table of grid_checks(): kind 'map' (rows x cols of the grid) or 'sequence' (as a function of the
    acquisition order, with the scans approached backward in red)"""
    import matplotlib.pyplot as plt
    columns = [c for c in columns if c in checks and np.isfinite(checks[c].astype(float)).any()]
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows), layout='constrained',
                             squeeze=False)
    for ax, column in zip(axes.flat, columns):
        if kind == 'map':
            image = ax.imshow(grid_map(checks, column), origin='lower', aspect='auto', interpolation='nearest')
            fig.colorbar(image, ax=ax)
            ax.set_xlabel('col')
            ax.set_ylabel('row')
        else:
            back = (checks['approach'] == 'backward').values
            ax.plot(checks.index, checks[column], '-', color='0.7', lw=0.6)
            ax.plot(checks.index[~back], checks[column][~back], '.', ms=4, label='forward / ?')
            ax.plot(checks.index[back], checks[column][back], '.', ms=4, color='tab:red', label='backward')
            ax.set_xlabel('scan (acquisition order)')
        ax.set_title(column, fontsize=9)
    for ax in list(axes.flat)[len(columns):]:
        ax.set_visible(False)
    if kind != 'map' and columns:
        axes.flat[0].legend(fontsize=7)
    return fig


def index_layers(settings: dict, key_material: str, nb_grains: int = 1, nb_cpus: Optional[int] = None,
                 detfile: Optional[str] = None, CCDLabel: Optional[str] = None, resource: str = 'kernel',
                 time_limit: str = '01:00:00', mem_per_cpu: str = '2000M', wait: bool = True,
                 listfiles: Optional[Sequence[str]] = None, **indexing):
    """indexation and strain refinement of the .cor files of the depth layers of a grid (LaueTools indexation,
    indexing_batch), with the configuration file <grid folder>/configs/indexing_<material>.yaml (written at the
    first call from the template of notebooks/3_indexing, then kept: edit it for other parameters; indexing:
    parameters changed by name, e.g. e_max=24). .fit files in <grid folder>/fitfiles_<material>

    :param resource: 'kernel' (this process, nb_cpus), or a SLURM machine of indexing_batch.SLURM_MACHINES
        ('magnifix': 1 whole node, 'magnifix2', 'magnifix3': job array of 2 or 3 whole nodes, each one 1/3 of the
        layers; 'hpc7' ...): job of indexing_batch.prepare_slurm_job() in <grid folder>/slurm_jobs, submitted (ssh
        on the submit host from a machine without SLURM, e.g. a beamline workstation)
    :param time_limit, mem_per_cpu: [SLURM] of each job
    :param wait: [SLURM] wait for the end of the job; False: return the job (indexing_batch.wait_slurm_job(job),
        slurm_job_status(job))
    :param listfiles: .cor files of the layers to index (e.g. the layers of a depth range for this material: no Cr
        grain searched deep in the Zr below a Cr coating); None: all the layers of the grid
    :return: results of indexing_batch.run_multiprocessing() ('kernel'), the final state of the job (SLURM, wait),
        or the job dict (SLURM, wait=False)
    """
    from LaueTools import indexing_batch as IB
    settings = {**GRID_SETTINGS, **settings}
    folder = Path(settings['grid_folder'])
    every = sorted(str(p) for p in _layer_files_folder(settings).glob('layer_*.cor'))
    listfiles = every if listfiles is None else sorted(str(f) for f in listfiles)
    if not every:
        raise FileNotFoundError(f'no .cor file of layers in {_layer_files_folder(settings)}')
    configfile = folder / 'configs' / f'indexing_{key_material}.yaml'
    changes = dict(indexing, key_material=key_material, nbGrainstoFind=nb_grains)
    if not configfile.exists():
        changes.update(cor_folder=str(_layer_files_folder(settings)), prefix='layer_', nbdigits=6,
                       fit_folder=str(folder / f'fitfiles_{key_material}'), mapdims=[len(every), 1])
        if detfile:
            changes['detfile'] = str(detfile)
        if CCDLabel:
            changes['CCDLabel'] = CCDLabel
        cfg = IB.new_config(configfile, check=False, **changes)
    else:
        cfg = IB.load_config(configfile)
        cfg = IB.save_config(cfg, configfile, overwrite=True, **changes) if changes else cfg
    params = IB.params_from_config(cfg)
    Path(params.fit_folder).mkdir(parents=True, exist_ok=True)
    if resource == 'kernel':
        return IB.run_multiprocessing(listfiles, params, nb_cpus=nb_cpus)
    if resource not in IB.SLURM_MACHINES:
        raise ValueError(f"resource {resource}: 'kernel' or one of {list(IB.SLURM_MACHINES)}")
    import sys
    machine = IB.SLURM_MACHINES[resource]
    # environment of the jobs: this python and this LaueTools (as the quick daxm jobs of workflowlauncher)
    env_setup = [f'module load mamba > /dev/null 2>&1 && conda activate {sys.prefix} > /dev/null 2>&1',
                 f'export PYTHONPATH={Path(__file__).resolve().parents[1]}${{PYTHONPATH:+:$PYTHONPATH}}']
    job = IB.prepare_slurm_job(cfg, params, listfiles, machine=resource, nb_cpus=nb_cpus or machine['cpus'],
                               time=time_limit, mem_per_cpu=mem_per_cpu, nchunks=machine.get('nodes', 1),
                               job_name=f'layers_{key_material}', jobs_folder=folder / 'slurm_jobs',
                               env_setup=env_setup)
    if IB.submit_slurm_job(job) is None:
        raise RuntimeError(f"job not submitted: submit it from a terminal with: {job['command']}")
    if not wait:
        return job
    return IB.wait_slurm_job(job)


def layers_results(settings: dict, key_material: str, grain: int = 0, depths: bool = True, sigma: float = 0.65):
    """table of the depth layers of a grid (load_grid_layers()) with the results of their indexation with
    key_material (grain index): nb of indexed spots, pixel deviation, deviatoric strain (10-3, crystal and sample
    frames, Voigt notation xx yy zz yz xz xy), new lattice parameters if written in the .fit file. The strain and
    lattice parameters are averages over the volume of the grain along the beam.

    :param depths: also the position and thickness along the beam of the grain from the dips of its spots
        (quickdaxm.grain_depth_summary(), sigma: blur of the instrument, microns): columns grain_nb_dips,
        grain_ybeam, grain_ybeam_min, grain_ybeam_max, grain_thickness_beam, grain_depth, grain_depth_min,
        grain_depth_max, grain_thickness_depth (below the depth zero of the wires calibration of the scan),
        grain_ybeam_detector (relative to the source point of the detector calibration)"""
    layers = load_grid_layers(settings)
    if not len(layers):
        return layers
    folder = Path({**GRID_SETTINGS, **settings}['grid_folder']) / f'fitfiles_{key_material}'
    values, cache = [], {}
    for corfile in layers['file']:
        fitfile = folder / f'{Path(corfile).stem}_g{grain}.fit'
        res = {'indexed': np.nan, 'pixdev': np.nan}
        if fitfile.exists():
            try:
                data = IOLT.readfitfile_multigrains(str(fitfile), readmore=True)
                res.update(indexed=float(data[1][0]), pixdev=float(np.ravel(data[6])[0]))
                strain, strain_sample = np.ravel(data[7])[:6], np.ravel(data[8])[:6]
                for k, name in enumerate(('xx', 'yy', 'zz', 'yz', 'xz', 'xy')):
                    res[f'eps_{name}'] = float(strain[k])
                    res[f'eps_sample_{name}'] = float(strain_sample[k])
                lines = fitfile.read_text(errors='replace').splitlines()
                for k, line in enumerate(lines):
                    if line.strip('# ').startswith('new lattice parameters') and k + 1 < len(lines):
                        numbers = re.findall(r'[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+', lines[k + 1])
                        for name, value in zip(('a', 'b', 'c', 'alpha', 'beta', 'gamma'), numbers[:6]):
                            res[name] = float(value)
                        break
            except Exception:   # unreadable file
                pass
        if depths and fitfile.exists():
            res.update(_grain_depths(layers.loc[len(values), 'workdir'] if 'workdir' in layers else None,
                                     fitfile, sigma, cache))
        values.append(res)
    import pandas as pd
    return pd.concat([layers.reset_index(drop=True), pd.DataFrame(values)], axis=1)


def _grain_depths(workdir, fitfile, sigma: float, cache: dict) -> dict:
    """columns grain_* of the position and thickness along the beam of the grain of fitfile, from the quick daxm
    results of workdir (results of a scan kept in cache)"""
    if not workdir:
        return {}
    path = Path(workdir) / 'quickdaxm.h5'
    if not path.exists():
        return {}
    if str(path) not in cache:
        results = QD.load_results(str(path))
        cache[str(path)] = (results, QD.geometry_of_results(results))
    results, geometry = cache[str(path)]
    if geometry is None:
        return {}
    row = QD.grains_depth_table(results, [str(fitfile)], geometry, sigma).iloc[0].to_dict()
    return {f'grain_{k}': v for k, v in row.items() if k != 'grain'}


# --------------------------------------------------------------------------------------
#  3D GRAINS OF A GRID (Daxm/grains3d.py)
# --------------------------------------------------------------------------------------
def _start_positions(args) -> dict:
    hdf5_file, motors = args
    import h5py
    out = {}
    try:
        with h5py.File(hdf5_file, 'r') as h:
            group = h[sorted(h.keys(), key=lambda k: float(k) if re.match(r'^\d+(\.\d+)?$', k) else 1e9)[0]]
            group = group['instrument']
            group = group['positioners_start'] if 'positioners_start' in group else group['positioners']
            for motor in motors:
                if motor in group:
                    out[motor] = float(np.ravel(group[motor][()])[0])
    except (OSError, KeyError, IndexError):
        pass
    return out


GRID_MOTORS = (('xech', 'yech'), ('xps', 'yps'), ('sx', 'sy'))   # sample motors (X: columns, Y: rows), first found


def grid_positions(settings: dict, motors: Optional[Tuple[str, str]] = None, step: Optional[float] = None,
                   redo: bool = False):
    """position of each scan of a grid (pandas DataFrame: position, dataset, row, col, x_um, y_um): motors (column
    and row axes of the grid, mm; None: the first pair of GRID_MOTORS found in the hdf5 files, xech / yech, xps / yps
    or sx / sy) at the start of each scan, in microns from the first scan (columns <motor>_mm: the motor positions).
    X (x_um, sample X across the beam) changes with the col index of grid_daxm_row_<r>_col_<c>, Y (y_um) with the row
    index. If the motors are not found: col and row x step (microns). Saved as <grid folder>/grid_positions.csv (read
    again unless redo)"""
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    settings = {**GRID_SETTINGS, **settings}
    path = Path(settings['grid_folder']) / 'grid_positions.csv'
    if path.exists() and not redo:
        return pd.read_csv(path)
    table, positions = _grid_table(settings)
    table = table[table['dataset'].isin(list(positions))]
    candidates = [motors] if motors is not None else list(GRID_MOTORS)
    with ThreadPoolExecutor(16) as pool:
        values = list(pool.map(_start_positions, [(f, [m for pair in candidates for m in pair])
                                                  for f in table['hdf5_file']]))
    motors = next((pair for pair in candidates if all(m in v for v in values for m in pair)), candidates[0])
    rows = []
    for name, value in zip(table['dataset'], values):
        row, col = grid_position(name)
        rows.append({'position': positions[name], 'dataset': name, 'row': row, 'col': col,
                     **{f'{m}_mm': value.get(m, np.nan) for m in motors}})
    out = pd.DataFrame(rows).sort_values('position').reset_index(drop=True)
    first = out.iloc[0]
    for motor, axis, index in zip(motors, ('x_um', 'y_um'), ('col', 'row')):
        values = out[f'{motor}_mm']
        out[axis] = ((values - first[f'{motor}_mm']) * 1000. if values.notna().all()
                     else (out[index] - first[index]) * (step or 1.))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def grid_spots(settings: dict, with_depth: bool = True):
    """all the spots of the quick daxm of the scans of a grid, one line per spot (pandas DataFrame): dataset, row, col,
    x_um, y_um (position of the scan, grid_positions()), X, Y (pixel), ybeam (microns along the beam), depth (below
    the surface), intensity, nb_dips, wire; only the spots with a position along the beam if with_depth. Read from the
    'spots' group of each quickdaxm.h5 (the profiles are not read: a few seconds for a grid)"""
    import h5py
    import pandas as pd
    settings = {**GRID_SETTINGS, **settings}
    table, positions = _grid_table(settings)
    places = grid_positions(settings).set_index('dataset')[['x_um', 'y_um']]
    parts = []
    for i in table.index:
        name = table.at[i, 'dataset']
        path = Path(table.at[i, 'workdir']) / 'quickdaxm.h5'
        if name not in positions or not path.exists():
            continue
        with h5py.File(path, 'r') as f:
            spots = {key: f['spots'][key][()] for key in ('X', 'Y', 'ybeam', 'depth', 'intensity', 'nb_dips', 'wire')
                     if key in f['spots']}
        part = pd.DataFrame(spots)
        if with_depth:
            part = part[np.isfinite(part['ybeam'])]
        row, col = grid_position(name)
        part.insert(0, 'dataset', name)
        part.insert(1, 'row', row)
        part.insert(2, 'col', col)
        part.insert(3, 'x_um', places.at[name, 'x_um'] if name in places.index else np.nan)
        part.insert(4, 'y_um', places.at[name, 'y_um'] if name in places.index else np.nan)
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def grid_observations(settings: dict, materials: Sequence[str] = ('Zr', 'Cr'), nb_grains: int = 2,
                      tilt: float = 40.):
    """table of the observations of a grid (Daxm/grains3d.observations_from_fitfiles()): one line per grain indexed in
    a layer (STEP 6 of 3_quick_daxm_grid), with the depths of its own indexed spots, its UB, strains, stress and
    lattice parameters, and the position of its scan (grid_positions())"""
    from LaueTools.Daxm import grains3d as G3
    folder = Path({**GRID_SETTINGS, **settings}['grid_folder'])
    layers = load_grid_layers(settings)
    if not len(layers):
        return layers
    fit_folders = {m: folder / f'fitfiles_{m}' for m in materials if (folder / f'fitfiles_{m}').is_dir()}
    return G3.observations_from_fitfiles(layers, fit_folders, nb_grains, grid_positions(settings), tilt)


# --------------------------------------------------------------------------------------
#  MAPS OF WIRE SCANS (fscan2d <sample motor> ... zf ...: a wire scan at each sample point, e.g. lines of points
#  across a pillar): quick daxm of every point, spots in the sample frame, Laue pattern of any voxel
# --------------------------------------------------------------------------------------
def points_folder(points, name: Optional[str] = None) -> Path:
    """folder of the results of a set of points of list_point_scans() (summary, spots table, voxels):
    PROCESSED_DATA/<sample>/<name> (default name: <sample>_points_daxm)"""
    folder = Path(points['image_folder'].iloc[0])
    parts = folder.parts
    k = len(parts) - 1 - parts[::-1].index('RAW_DATA')
    sample = parts[k + 1]
    root = Path(*parts[:k], 'PROCESSED_DATA') if points.attrs.get('output_root') is None \
        else Path(points.attrs['output_root'])
    return root / sample / (name or f'{sample}_points_daxm')


def _scan_of_point(points, index) -> Dict[str, Any]:
    """section 'scan' of the configuration of a point of list_point_scans() (its configs/daxm.yaml if it exists, else
    written by config_for_point())"""
    configfile = Path(points.at[index, 'workdir']) / 'configs' / 'daxm.yaml'
    cfg = load_config(configfile) if configfile.exists() else config_for_point(points, index, verbose=False)
    return cfg['scan']


def map_rois_of_points(points, fraction: float = 0.05, select: str = 'images', mode: str = 'max',
                       nb_images_used: int = 40, threshold: float = 100., background_size: Optional[int] = None,
                       margin: int = 3, min_half: int = 3, max_half: Optional[int] = None, max_number: int = 1000,
                       gap_margin: Optional[float] = 2, hot_pixel_ratio: Optional[float] = 0.25,
                       min_pixels: int = 4, merge: bool = True, merge_gap: int = 0,
                       exclude: Optional[Sequence[int]] = None, background: str = 'coarse',
                       extend: Optional[float] = 4., reach: int = 25, max_size: Optional[int] = 100,
                       saddle: float = 0.5, nb_cpus: Optional[int] = None, name: Optional[str] = None,
                       redo: bool = False) -> Dict[str, Any]:
    """ROIs of the spots common to all the points of a map (as the legacy blobsearch notebook): Laue pattern
    superimposed over a fraction of the points (quickdaxm.superimposed_pattern(): max, or sum, of their max
    projections), whose blobs cover the whole extent of each spot over the map (broadening and displacement of the spots
    on the detector), then quickdaxm.map_rois(): segmentation into spots (cores above threshold extended to their faint tails
    within reach pixels, fragments merged within max_size, halo of margin pixels): the mask of the pixels of each spot
    (<ROI file>_mask.npy: the pixels reconstructed, those where the spot is at each point) and its box.
    The ROI file is the parameter 'rois' of the quick daxm of the points (and of their full reconstruction).

    :param fraction: fraction (0-1] of all the Laue patterns (images) of the map superimposed; select 'images'
        (default): regularly spaced images of every point (fraction x nb images of a wire scan per point, e.g. 5 %:
        one image out of 20); or a fraction of the points, each with nb_images_used regularly spaced images: 'even'
        (points evenly spaced in the table) or 'fluo' (the points with the largest fluorescence counter, column fluo
        of point_counters(): those in the sample)
    :return: dict 'pattern' (superimposed pattern), 'rois' ((nb, 7), quickdaxm.ROI_COLUMNS), 'file' (ROI file
        <points_folder()>/rois/rois.txt), 'pattern_file' (.npy), 'datasets' (points used). Reloaded if the file exists
        with the same parameters (unless redo)
    """
    import json as _json
    folder = points_folder(points, name) / 'rois'
    folder.mkdir(parents=True, exist_ok=True)
    nb = max(1, int(round(fraction * len(points))))
    if select == 'images':   # all the points, a regular fraction of the images of each one
        used = points.index
        nb_images_used = max(1, int(round(fraction * int(np.nanmedian(points['points'])))))
    elif select == 'fluo' and 'fluo' in points:
        used = points.sort_values('fluo', ascending=False).index[:nb]
    else:
        used = points.index[np.unique(np.linspace(0, len(points) - 1, nb).round().astype(int))]
    datasets = sorted(points.loc[used, 'dataset'].tolist())
    pattern_params = {'datasets': datasets, 'mode': mode, 'nb_images_used': int(nb_images_used), 'select': select}
    blob_params = {'threshold': float(threshold), 'background': background, 'extend': extend, 'reach': reach,
                   'max_size': max_size, 'saddle': saddle,
                   'background_size': background_size, 'margin': int(margin),
                   'min_half': int(min_half), 'max_half': max_half, 'max_number': int(max_number),
                   'gap_margin': gap_margin, 'hot_pixel_ratio': hot_pixel_ratio, 'min_pixels': int(min_pixels),
                   'merge': bool(merge), 'merge_gap': int(merge_gap), 'exclude': sorted(int(k) for k in exclude or [])}
    pattern_file, info_file, roi_file = folder / 'superimposed.npy', folder / 'rois.json', folder / 'rois.txt'
    info = _json.loads(info_file.read_text()) if info_file.exists() else {}
    if pattern_file.exists() and info.get('pattern') == pattern_params and not redo:
        pattern = np.load(pattern_file)
        print(f'superimposed pattern ({len(datasets)} points, {nb_images_used} images each) reloaded from {pattern_file}')
    else:
        pattern = QD.superimposed_pattern([_scan_of_point(points, i) for i in used], mode, nb_images_used, nb_cpus)
        np.save(pattern_file, pattern)
    rois, mask = QD.map_rois(pattern, threshold, background_size, margin, min_half, max_half, min_pixels=min_pixels,
                             max_number=max_number, gap_margin=gap_margin, hot_pixel_ratio=hot_pixel_ratio,
                             merge=merge, merge_gap=merge_gap, nb_cpus=nb_cpus, background=background, extend=extend,
                             reach=reach, max_size=max_size, saddle=saddle, return_mask=True)
    if exclude:   # ROIs discarded by the user (numbers of the figure of the ROIs, before this exclusion)
        keep = np.setdiff1d(np.arange(len(rois)), [int(k) for k in exclude])
        print(f'{len(rois) - len(keep)} ROIs excluded: {sorted(int(k) for k in exclude if int(k) < len(rois))}')
        relabel = np.zeros(len(rois) + 1, np.int32)
        relabel[keep + 1] = np.arange(1, len(keep) + 1)
        rois, mask = rois[keep], relabel[mask]
    np.save(QD.roi_mask_path(roi_file), mask.astype(np.int16 if len(rois) < 32000 else np.int32))
    QD.write_rois(rois, roi_file, comment=f'ROIs of the superimposed pattern ({mode}, {nb_images_used} images per '
                                          f'point) of {len(datasets)} points of '
                                          f'{folder.parent.name}; {blob_params}')
    info_file.write_text(_json.dumps({'pattern': pattern_params, 'blobs': blob_params}, indent=1))
    sizes = np.column_stack((rois[:, 4] - rois[:, 3] + 1, rois[:, 6] - rois[:, 5] + 1)) if len(rois) else np.zeros((0, 2))
    print(f'{len(rois)} ROIs -> {roi_file}' + (f' (median size {np.median(sizes[:, 0]):.0f} x '
                                              f'{np.median(sizes[:, 1]):.0f} pixels, largest '
                                              f'{sizes[:, 0].max():.0f} x {sizes[:, 1].max():.0f})' if len(rois) else ''))
    print(f'{int((mask > 0).sum())} pixels in the masks of the spots (halo included) -> {QD.roi_mask_path(roi_file)}')
    return {'pattern': pattern, 'rois': rois, 'mask': mask, 'file': str(roi_file), 'pattern_file': str(pattern_file),
            'datasets': datasets}


def _point_summary(row, cfg: dict, results: Dict[str, Any]) -> Dict[str, Any]:
    spots = results['spots']
    yb = spots['ybeam'][np.isfinite(spots['ybeam'])]
    out = {'dataset': row['dataset'], 'line': row['line'], 'point': int(row['point']),
           'nb_spots': int(len(spots['ybeam'])), 'nb_depth': int(len(yb))}
    for m in ('xps', 'yps', 'zps'):
        out[m] = float(row[m]) if m in row and row[m] == row[m] else np.nan
    for name, q in (('ybeam_min', 0), ('ybeam_p10', 10), ('ybeam_median', 50), ('ybeam_p90', 90), ('ybeam_max', 100)):
        out[name] = float(np.percentile(yb, q)) if len(yb) else np.nan
    out['intensity'] = float(np.nansum(results['xy'][:, 2])) if len(results['xy']) else 0.
    try:   # fluorescence counter of the point: sample in the beam (pillar outline)
        counters = QD.scan_log(cfg['scan'])['counters']
        for c in ('fluo', 'mon'):
            if c in counters:
                out[c] = float(np.percentile(counters[c], 90))
    except Exception:
        pass
    out['workdir'] = row['workdir']
    return out


def run_quickdaxm_points(points, indices=None, calibfile=None, detfile='auto', redo: bool = False,
                         write_files: bool = True, nb_cpus: Optional[int] = None, verbose: bool = False,
                         save: bool = True, name: Optional[str] = None, progress: bool = True,
                         summary_file: str = 'summary.csv', progress_callback=None, **changes):
    """quick daxm of the points of a table of list_point_scans() (a wire scan per sample point), one after the
    other (each one on all the cpus); points already done are reloaded (redo=False). Results of each point in its
    workdir (<PROCESSED_DATA mirror of the scan>/daxm/point_<k>): quickdaxm.h5, quickdaxm_spots.cor and depthslices/
    (write_files: the .cor files of the slices along the beam = the voxels of the point, slice_step, slice_thickness)

    :param indices: indices of the table (default: all the points)
    :param calibfile: wires calibration (.calib), e.g. made with the wire scan of the volume (notebook 1)
    :param changes: parameters of the configurations by name, e.g. ybeam_range=[-30, 60], slice_step=1., rois=<ROI
        file of map_rois_of_points()>
    :param summary_file: name of the summary in points_folder() (one per SLURM job: summary_qd_part<k>of<n>.csv,
        merged by load_quickdaxm_summary())
    :param progress_callback: function(done, total) called after each point (status of a SLURM job)
    :return: summary DataFrame, one row per point: dataset, line, point, nb_spots, nb_depth (spots with a position along
        the beam), xps, yps, zps, ybeam_min, ybeam_p10, ybeam_median, ybeam_p90, ybeam_max, intensity, fluo, mon (90th
        percentile of the counters of the point), workdir; saved in points_folder()/summary.csv (save)
    """
    import io
    import time
    import pandas as pd
    indices = list(points.index) if indices is None else list(indices)
    rows, t0 = [], time.time()
    for n, index in enumerate(indices):
        row = points.loc[index]
        quiet = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        try:
            with quiet:
                cfg = config_for_point(points, index, detfile=detfile, calibfile=calibfile, verbose=verbose, **changes)
                results = run_quickdaxm(cfg, resource='kernel', nb_cpus=nb_cpus, redo=redo)
                if write_files and results['calibfile']:
                    write_quickdaxm_files(cfg, results, verbose=verbose)
            rows.append(_point_summary(row, cfg, results))
        except Exception as exc:   # one bad point does not stop the map
            rows.append({'dataset': row['dataset'], 'line': row['line'], 'point': int(row['point']),
                         'error': f'{type(exc).__name__}: {exc}', 'workdir': row['workdir']})
            GT.printyellow(f"{row['dataset']}: {type(exc).__name__}: {exc}")
        if progress:
            print(f"\r{n + 1}/{len(indices)} points ({row['dataset']}), {time.time() - t0:.0f} s", end='', flush=True)
        if progress_callback is not None:
            progress_callback(n + 1, len(indices))
    if progress:
        print()
    summary = pd.DataFrame(rows)
    if save and len(summary):
        folder = points_folder(points, name)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / summary_file
        if path.exists():   # points of former runs kept
            old = pd.read_csv(path)
            summary = pd.concat([old[~old['dataset'].isin(summary['dataset'])], summary], ignore_index=True)
        summary.to_csv(path, index=False)
        if progress:
            print(f'summary of {len(summary)} points: {path}')
    return summary


def point_counters(points, counters: Sequence[str] = ('fluo', 'mon'), percentile: float = 90.):
    """counters of the BLISS scans (hdf5 files only, no image) per sample point of a table of list_point_scans():
    percentile over the frames of the wire scan of each point (90: the fluorescence counter outside the wire shadows,
    i.e. how much of the sample is in the beam: outline of a pillar). Returns a copy of the table with these columns"""
    import h5py
    table = points.copy()
    for c in counters:
        table[c] = np.nan
    for (hdf5_file, scan), group in points.groupby(['hdf5_file', 'scan']):
        with h5py.File(hdf5_file, 'r', locking=False) as f:
            meas = f[f'{int(scan)}.1/measurement']
            for c in counters:
                if c not in meas:
                    continue
                values = meas[c][()]
                for index, row in group.iterrows():
                    part = values[int(row['frame_offset']):int(row['frame_offset']) + int(row['points'])]
                    table.at[index, c] = float(np.percentile(part, percentile)) if len(part) else np.nan
    return table


def points_grid(table, column: str, x: str = 'xps', y: str = 'yps'):
    """2D array of a column of a table of points (list_point_scans(), point_counters(), summary of
    run_quickdaxm_points()) on the grid of the motors x, y: (array [iy, ix], x values, y values), for imshow"""
    xs = np.unique(np.round(table[x].values.astype(float), 5))
    ys = np.unique(np.round(table[y].values.astype(float), 5))
    grid = np.full((len(ys), len(xs)), np.nan)
    for _, row in table.iterrows():
        if row[x] != row[x] or row[y] != row[y]:
            continue
        ix = int(np.argmin(np.abs(xs - row[x])))
        iy = int(np.argmin(np.abs(ys - row[y])))
        grid[iy, ix] = row[column]
    return grid, xs, ys


def sample_coordinates(xps, yps, ybeam, reference: Tuple[float, float], tilt: float = 40.,
                       signs: Tuple[float, float] = (-1., -1.)) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """position (microns) in the sample frame of a source at ybeam (microns along the beam, from the depth zero of the
    wires calibration) seen at the sample point of motors xps, yps (mm):

    - x: in the surface, perpendicular to the beam (motor xps); y: in the surface, along the projection of the beam
      (motor yps); z: along the normal of the surface (> 0 out of the sample: height along a pillar normal to the
      surface)
    - origin: the sample point reference = (xps, yps) of the wires calibration scan, at the depth zero (ybeam = 0)

    The wires and the depth zero are fixed in the laboratory: the source is at ybeam along the beam, direction
    (0, cos(tilt), -sin(tilt)) in the sample frame, and the sample moved by the motors: x = -sx * dxps,
    y = ybeam cos(tilt) - sy * dyps, z = -ybeam sin(tilt) (signs = (sx, sy): +1 if the motor moves the sample towards
    +x / +y of the sample frame, -1 if it moves it the other way).
    BM32 convention (default (-1, -1)): xps, yps are the coordinates of the illuminated point on the sample, as for
    a virtual beam moving on a fixed sample (the stage moves the sample downwards to illuminate it at a larger yps),
    so that x = dxps, y = ybeam cos(tilt) + dyps
    """
    sx, sy = signs
    t = np.radians(tilt)
    ybeam = np.asarray(ybeam, dtype=float)
    x = -sx * 1000. * (np.asarray(xps, dtype=float) - reference[0]) + 0. * ybeam
    y = ybeam * np.cos(t) - sy * 1000. * (np.asarray(yps, dtype=float) - reference[1])
    z = -ybeam * np.sin(t)
    return x, y, z


def beam_coordinates(x, y, z, tilt: float = 40.) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sample frame (sample_coordinates(): x along xps, y along yps in the surface, z along the normal) -> beam
    (laboratory) frame: xb = x (horizontal, perpendicular to the beam), yb along the beam, zb vertical (up), the
    surface (yps axis) being tilted by tilt from the beam: yb = y cos(tilt) - z sin(tilt), zb = y sin(tilt) + z cos(tilt).
    A source at ybeam seen at the reference point is at yb = ybeam, zb = 0"""
    t = np.radians(tilt)
    y, z = np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    return np.asarray(x, dtype=float), y * np.cos(t) - z * np.sin(t), y * np.sin(t) + z * np.cos(t)


def points_spots(summary, reference: Tuple[float, float], tilt: float = 40., signs: Tuple[float, float] = (-1., -1.),
                 name: Optional[str] = None, save_folder: Optional[Union[str, Path]] = None):
    """all the spots with a position along the beam of the points of summary (run_quickdaxm_points()), one row per
    spot: dataset, line, point, xps, yps, spot (index in the results of its point), X, Y, intensity, ybeam, depth,
    extent, wire, nb_dips, ybeam_onset, ybeam_end (range of its sources, quickdaxm.spot_source_ranges()), and x, y, z
    in the sample frame (sample_coordinates()). Saved in save_folder/spots.csv"""
    import pandas as pd
    frames = []
    for _, row in summary.iterrows():
        output = Path(row['workdir']) / 'quickdaxm.h5'
        if 'error' in row and isinstance(row['error'], str) or not output.exists():
            continue
        results = QD.load_results(str(output))
        if not results.get('calibfile'):
            continue
        sp = results['spots']
        if 'ybeam' not in sp:
            continue
        ok = np.flatnonzero(np.isfinite(sp['ybeam']))
        df = pd.DataFrame({key: np.asarray(sp[key])[ok] for key in ('X', 'Y', 'intensity', 'ybeam', 'depth', 'extent',
                                                                     'wire', 'nb_dips') if key in sp})
        onset, end = QD.spot_source_ranges(results)
        df['ybeam_onset'], df['ybeam_end'] = onset[ok], end[ok]
        df.insert(0, 'spot', ok)
        for key in ('dataset', 'line', 'point', 'xps', 'yps'):
            df.insert(0 if key == 'dataset' else 1, key, row[key])
        frames.append(df)
    spots = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(spots):
        spots['x'], spots['y'], spots['z'] = sample_coordinates(spots['xps'], spots['yps'], spots['ybeam'],
                                                                reference, tilt, signs)
        spots['xb'], spots['yb'], spots['zb'] = beam_coordinates(spots['x'], spots['y'], spots['z'], tilt)
    if save_folder is not None:
        Path(save_folder).mkdir(parents=True, exist_ok=True)
        spots.to_csv(Path(save_folder) / 'spots.csv', index=False)
    return spots


def points_roi_presence(summary, reference: Tuple[float, float], tilt: float = 40.,
                        signs: Tuple[float, float] = (-1., -1.), min_snr: float = 5., min_fraction: float = 0.1,
                        plateau: float = 90., save_folder: Optional[Union[str, Path]] = None):
    """existence of each spot (ROI of the map, quick daxm with 'rois') at each point, from the profiles of STEP 2 (no
    image read): one row per (point, ROI): dataset, line, point, xps, yps, x, y (sample frame at the depth zero,
    sample_coordinates()), roi, X, Y, level, noise, snr, background (quickdaxm.roi_presence()), nb_dips, ybeam, and
    present: snr >= min_snr and level >= min_fraction x the largest level of this ROI over the points (its baseline:
    a spot seen weakly by the tail of a neighbour). Saved in save_folder/roi_presence.csv"""
    import pandas as pd
    frames = []
    for _, row in summary.iterrows():
        output = Path(row['workdir']) / 'quickdaxm.h5'
        if 'error' in row and isinstance(row['error'], str) or not output.exists():
            continue
        results = QD.load_results(str(output))
        if results.get('rois') is None:
            continue
        pres = QD.roi_presence(results, plateau)
        sp = results['spots']
        df = pd.DataFrame({'roi': np.arange(len(results['xy'])), 'X': results['xy'][:, 0], 'Y': results['xy'][:, 1],
                           **pres, 'nb_dips': np.asarray(sp.get('nb_dips', np.zeros(len(results['xy'])))),
                           'ybeam': np.asarray(sp.get('ybeam', np.full(len(results['xy']), np.nan)))})
        for key in ('dataset', 'line', 'point', 'xps', 'yps'):
            df.insert(0 if key == 'dataset' else 1, key, row[key])
        frames.append(df)
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(table):
        nb = table.groupby('dataset')['roi'].transform('size')
        if nb.nunique() > 1:
            GT.printyellow(f'points with different numbers of ROIs ({sorted(nb.unique())}): quick daxm of some points '
                           'done with other ROIs (STEP 2 again)')
        table['x'], table['y'], _ = sample_coordinates(table['xps'], table['yps'], 0. * table['xps'], reference,
                                                       tilt, signs)
        top = table.groupby('roi')['level'].transform('max')
        table['fraction'] = table['level'] / top
        table['present'] = (table['snr'] >= min_snr) & (table['fraction'] >= min_fraction)
    if save_folder is not None:
        Path(save_folder).mkdir(parents=True, exist_ok=True)
        table.to_csv(Path(save_folder) / 'roi_presence.csv', index=False)
    return table


def voxel_source(summary, x: float, y: float, z: float, reference: Tuple[float, float], tilt: float = 40.,
                 signs: Tuple[float, float] = (-1., -1.)) -> Dict[str, Any]:
    """point of the map and position along the beam probing the voxel at x, y, z (microns, sample frame, see
    sample_coordinates()): the source must be at ybeam = -z / sin(tilt); among the points, the one whose beam passes
    closest to (x, y) at this height

    :return: dict 'index' (row of summary), 'dataset', 'ybeam', 'distance' (microns, in the plane x, y, between the
        voxel and the beam of the point at this height), 'x', 'y', 'z' (of the source)"""
    ybeam = -float(z) / np.sin(np.radians(tilt))
    xs, ys, _ = sample_coordinates(summary['xps'].values, summary['yps'].values, np.full(len(summary), ybeam),
                                   reference, tilt, signs)
    dist = np.hypot(xs - x, ys - y)
    k = int(np.nanargmin(dist))
    return {'index': summary.index[k], 'dataset': summary['dataset'].iloc[k], 'ybeam': ybeam,
            'distance': float(dist[k]), 'x': float(xs[k]), 'y': float(ys[k]), 'z': float(z)}


def voxel_pattern(summary, x: float, y: float, z: float, reference: Tuple[float, float], size: float = 1.,
                  tilt: float = 40., signs: Tuple[float, float] = (-1., -1.), folder: Optional[Union[str, Path]] = None,
                  detector_offset='auto', mode: str = 'center') -> Dict[str, Any]:
    """Laue pattern of the voxel at x, y, z (microns, sample frame) of side size (microns): the spots of the point
    whose beam crosses it (voxel_source()) with a source within size / sin(tilt) / 2 of the voxel along the beam:
    mode 'center' (mean ybeam of the spot in this range, as the depth slices) or 'range' (range of the sources of the
    spot overlapping it, quickdaxm.spots_in_range(): all the spots of a crystal crossing the voxel, but the ranges are
    widened by the instrument blur and the tails of the edges).
    With folder: written in folder/voxel_x<x>_y<y>_z<z>.cor (2theta, chi for a source at the voxel; columns ybeam ...)

    :return: dict of voxel_source() with 'results' (quick daxm results of the point), 'indices' (spots of the voxel,
        strongest first), 'cor' (path or None)"""
    source = voxel_source(summary, x, y, z, reference, tilt, signs)
    workdir = summary.loc[source['index'], 'workdir']
    results = QD.load_results(str(Path(workdir) / 'quickdaxm.h5'))
    half = 0.5 * size / np.sin(np.radians(tilt))
    indices = QD.spots_in_range(results, (source['ybeam'] - half, source['ybeam'] + half), mode)
    source.update(results=results, indices=indices, cor=None, mode=mode)
    if folder is not None and len(indices):
        stem = f'voxel_x{x:+.1f}_y{y:+.1f}_z{z:+.1f}'.replace('+', 'p').replace('-', 'm').replace('.', 'd')
        source['cor'] = QD.write_cor(dict(results, detector_offset=detector_offset), stem, str(folder), indices,
                                     ybeam_for_angles=source['ybeam'])
    return source


def run_reconstruction_points(points, indices=None, calibfile=None, detfile='auto',
                              rec_params: Optional[Dict[str, Any]] = None, slice_step: float = 1.,
                              min_spots: int = 6, materials: Sequence[str] = ('Cu',), nb_grains: int = 2,
                              index: bool = True, redo: bool = False, nb_cpus: Optional[int] = None,
                              name: Optional[str] = None, progress: bool = True, save_every: int = 10,
                              summary_file: str = 'summary_rec.csv', progress_callback=None,
                              indexing: Optional[Dict[str, Any]] = None, **changes):
    """for each point of a table of list_point_scans(): quick daxm (reloaded if done), DAXM reconstruction of the
    boxes around its spots (intensity of each pixel vs the position of its source along the beam), .cor files of the
    slices of slice_step microns along the beam (the voxels of the column of the point) and, if index, their indexation
    from scratch (materials, up to nb_grains grains per slice, .fit files in <point>/reconstruction/indexing). Unless
    redo: points already reconstructed (rec.h5) are not reconstructed again, points already indexed are not indexed
    again (index=False first, index=True later: only the indexation of the existing slices).

    :param indexing: changes of the indexation parameters (indexing section of the template of notebooks/3_indexing),
        e.g. dict(e_max_MR=25, e_max=26); points indexed with other changes are indexed again (rec_is_indexed())
    :param changes: parameters of the configurations of the points (quick daxm), e.g. ybeam_range=[-30, 60]
    :param summary_file: name of the summary in points_folder() (one per job: summary_rec_part<k>.csv)
    :param progress_callback: function(done, total) called after each point (status of a SLURM job)
    :return: summary DataFrame (as run_quickdaxm_points(), with nb_slices, nb_fits, rec_seconds), saved in
        points_folder()/summary_file every save_every points and at the end (load_points_summary() merges them)
    """
    import io
    import time
    import pandas as pd
    indices = list(points.index) if indices is None else list(indices)
    folder = points_folder(points, name)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / summary_file
    rows, t0 = [], time.time()

    def save():
        summary = pd.DataFrame(rows)
        if path.exists():
            old = pd.read_csv(path)
            summary = pd.concat([old[~old['dataset'].isin(summary['dataset'])], summary], ignore_index=True)
        summary.to_csv(path, index=False)
        return summary

    for n, index_ in enumerate(indices):
        row = points.loc[index_]
        t1 = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                cfg = config_for_point(points, index_, detfile=detfile, calibfile=calibfile, verbose=False, **changes)
                results = run_quickdaxm(cfg, resource='kernel', nb_cpus=nb_cpus)
                out = _point_summary(row, cfg, results)
                fitfolder = Path(cfg['output']['folder']) / rec_files(cfg)['indexing']
                # .fit files of the current .cor slices, with these indexation parameters
                indexed = rec_is_indexed(cfg['output']['folder'], indexing or {})
                reconstructed = rec_is_current(cfg, rec_params)   # same parameters, current quick daxm
                if redo or not reconstructed:   # scattering intensity reconstruction, .cor files of the slices
                    rec = run_reconstruction(cfg, rec_params, nb_cpus, redo=redo, verbose=False)
                    slices = write_rec_slices(cfg, rec, step=slice_step, min_spots=min_spots)
                    out['nb_slices'] = int(sum(1 for s in slices if s.get('file')))
                    indexed = False
                else:   # reconstruction already done (rec.h5): kept
                    out['nb_slices'] = len(list(Path(rec_files(cfg)['slices']).glob('*.cor')))
                if index and out['nb_slices'] and not indexed:   # indexation of the slices (optional, after)
                    index_rec_slices(cfg, materials=list(materials), nb_grains=nb_grains, nb_cpus=nb_cpus,
                                     **(indexing or {}))
                out['nb_fits'] = len(list(fitfolder.rglob('*.fit'))) if fitfolder.is_dir() else 0
        except Exception as exc:   # one bad point does not stop the map
            out = {'dataset': row['dataset'], 'line': row['line'], 'point': int(row['point']),
                   'error': f'{type(exc).__name__}: {exc}', 'workdir': row['workdir']}
            GT.printyellow(f"{row['dataset']}: {type(exc).__name__}: {exc}")
        out['rec_seconds'] = time.time() - t1
        rows.append(out)
        if (n + 1) % save_every == 0:
            save()
        if progress_callback is not None:
            progress_callback(n + 1, len(indices))
        if progress:
            print(f"\r{n + 1}/{len(indices)} points ({row['dataset']}: {out.get('nb_fits', 0)} grains in "
                  f"{out.get('nb_slices', 0)} slices), {time.time() - t0:.0f} s", end='', flush=True)
    if progress:
        print()
    summary = save() if rows else pd.DataFrame()
    if progress:
        print(f'summary of {len(summary)} points: {path}')
    return summary


def compute_points_job(params: dict, nb_cpus: Optional[int] = None, progress_callback=None) -> list:
    """worker of a SLURM job of submit_reconstruction_points() (workflow 'daxm_points' of workflowlauncher): the points
    params['datasets'] of the experiment params['raw_data_folder'], run_reconstruction_points() with params['kwargs']"""
    points = list_point_scans(params['raw_data_folder'], contains=params.get('contains'),
                              output_root=params.get('output_root'), verbose=False)
    points = points[points['dataset'].isin(params['datasets'])]
    if params.get('step') == 'quickdaxm':   # quick daxm only (submit_quickdaxm_points())
        summary = run_quickdaxm_points(points, nb_cpus=nb_cpus, progress=False, progress_callback=progress_callback,
                                       summary_file=params.get('summary_file', 'summary_qd.csv'),
                                       **(params.get('kwargs') or {}))
    else:
        summary = run_reconstruction_points(points, nb_cpus=nb_cpus, progress_callback=progress_callback,
                                            summary_file=params.get('summary_file', 'summary_rec.csv'),
                                            **(params.get('kwargs') or {}))
    return json.loads(summary.to_json(orient='records')) if len(summary) else []


def submit_reconstruction_points(points, resource: str = 'magnifix3', nb_jobs: Optional[int] = None,
                                 raw_data_folder: Optional[Union[str, Path]] = None, contains: Optional[str] = None,
                                 time_limit: str = '04:00:00', mem_per_cpu: str = '2G', nb_cpus: Optional[int] = None,
                                 wait: bool = False, name: Optional[str] = None, step: str = 'reconstruction',
                                 **kwargs):
    """run_reconstruction_points() of the points of a table of list_point_scans() as SLURM jobs (or 'local' background
    processes): per point, scattering intensity reconstruction + .cor files of the depth slices (voxels) AND, if
    index=True (the DEFAULT of run_reconstruction_points()), indexation of these voxels (.fit files). With index=True,
    redo=False: points already reconstructed are only indexed (if not indexed from their current slices, see
    rec_is_indexed()); index=False: reconstruction only. The points are shared between nb_jobs jobs (default: nb of nodes of the resource, e.g. 3 for
    magnifix3: 3 jobs of one whole node of 192 cpus), interleaved (one point out of nb_jobs), points not done first.
    Each job writes points_folder()/summary_rec_part<k>of<n>.csv (load_points_summary() merges them) and its files
    (config, log, status) in points_folder()/jobs.

    :param kwargs: parameters of run_reconstruction_points(): index (True: + indexation of the voxels; pass it
        explicitly), redo, calibfile, detfile, rec_params, slice_step, min_spots, materials, nb_grains, indexing
        (changes of the indexation parameters, e.g. dict(e_max_MR=25, e_max=26)), and the changes of the
        configurations, e.g. ybeam_range)
    :param step: 'reconstruction', or 'quickdaxm' (quick daxm only, run_quickdaxm_points(): see
        submit_quickdaxm_points())
    :return: list of the jobs (job.status(), job.log_tail(); wait_reconstruction_jobs()), or the merged summary if wait
    """
    import LaueTools.scripts.workflowlauncher as WL
    raw = raw_data_folder or str(_raw_data_folder(points['image_folder'].iloc[0]))
    folder = points_folder(points, name)
    (folder / 'jobs').mkdir(parents=True, exist_ok=True)
    definition = WL.COMPUTING_RESOURCES.get(resource, {})
    nodes = int(definition.get('nodes', 1))
    nb_jobs = nb_jobs or nodes
    if nodes > 1:   # one node per job
        resource = next((n for n, res in WL.COMPUTING_RESOURCES.items()
                         if res.get('partition') == definition.get('partition') and res.get('nodes', 1) == 1), resource)
    if step == 'quickdaxm':
        pending = [d for d, w in zip(points['dataset'], points['workdir']) if not (Path(w) / 'quickdaxm.h5').exists()]
    elif not kwargs.get('index', True):   # reconstruction only: points without rec.h5 first
        pending = [d for d, w in zip(points['dataset'], points['workdir'])
                   if not (Path(w) / REC_SUBFOLDER / 'rec.h5').exists()]
    else:
        pending = [d for d, w in zip(points['dataset'], points['workdir'])
                   if not rec_is_indexed(w, kwargs.get('indexing') or {})]
    order = pending + [d for d in points['dataset'] if d not in pending]
    kwargs = {k: (str(v) if isinstance(v, Path) else v) for k, v in kwargs.items()}
    if name:
        kwargs['name'] = name
    jobs = []
    for k in range(nb_jobs):
        chunk = order[k::nb_jobs]
        if not chunk:
            continue
        tag = 'qd' if step == 'quickdaxm' else 'rec'
        params = {'raw_data_folder': str(raw), 'contains': contains, 'output_root': points.attrs.get('output_root'),
                  'datasets': chunk, 'summary_file': f'summary_{tag}_part{k}of{nb_jobs}.csv', 'kwargs': kwargs,
                  'step': step}
        output = str(folder / 'jobs' / (f'points_{tag}_part{k}of{nb_jobs}.json' if step == 'quickdaxm'
                                        else f'points_part{k}of{nb_jobs}.json'))
        jobs.append(WL.launch(WL.make_config(params, output, workflow='daxm_points'), resource=resource,
                              nbcpus=nb_cpus, time_limit=time_limit, mem_per_cpu=mem_per_cpu))
        print(f'job {k + 1}/{nb_jobs}: {len(chunk)} points ({resource})')
    if not wait:
        return jobs
    wait_reconstruction_jobs(jobs)
    return load_quickdaxm_summary(points, name) if step == 'quickdaxm' else load_points_summary(points, name)


def submit_quickdaxm_points(points, resource: str = 'magnifix3', nb_jobs: Optional[int] = None,
                            time_limit: str = '02:00:00', wait: bool = False, **kwargs):
    """run_quickdaxm_points() of the points of a table of list_point_scans() as SLURM jobs (default: 3 jobs of one
    whole node of magnifix), points without quick daxm results first: see submit_reconstruction_points() (same
    arguments; kwargs: calibfile, detfile, redo and the parameters of the quick daxm, e.g. ybeam_range, slice_step,
    rois). Each job writes points_folder()/summary_qd_part<k>of<n>.csv; load_quickdaxm_summary() merges them into
    summary.csv

    :return: list of the jobs (wait_reconstruction_jobs()), or the merged summary if wait
    """
    return submit_reconstruction_points(points, resource=resource, nb_jobs=nb_jobs, time_limit=time_limit, wait=wait,
                                        step='quickdaxm', **kwargs)


def load_quickdaxm_summary(points, name: Optional[str] = None, save: bool = True):
    """summary of the quick daxm of the points of the table (run_quickdaxm_points() in this process: summary.csv, or
    the SLURM jobs of submit_quickdaxm_points(): summary_qd_part*.csv), the most recent row of each point; saved as
    points_folder()/summary.csv (save)"""
    import pandas as pd
    folder = points_folder(points, name)
    files = sorted([f for f in [folder / 'summary.csv', *folder.glob('summary_qd_part*.csv')] if f.exists()],
                   key=lambda p: p.stat().st_mtime)
    if not files:
        return pd.DataFrame()
    summary = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates('dataset', keep='last')
    if save:
        summary.to_csv(folder / 'summary.csv', index=False)
    return summary[summary['dataset'].isin(points['dataset'])].reset_index(drop=True)


def wait_reconstruction_jobs(jobs) -> list:
    """wait for the jobs of submit_reconstruction_points() (progress bar of the points), print the failed ones"""
    import LaueTools.scripts.workflowlauncher as WL
    statuses = WL.wait_jobs(jobs, unit='point')
    for job, status in zip(jobs, statuses):
        if status['state'] != 'COMPLETED':
            GT.printred(f"job {job.describe(status)}\n{job.log_tail()}")
    return statuses


def load_points_summary(points, name: Optional[str] = None):
    """summary of the points of the table (list_point_scans()) analysed by run_reconstruction_points() (in this process
    or by the jobs of submit_reconstruction_points()): summary_rec*.csv of points_folder() merged, the most recent
    row of each point"""
    import pandas as pd
    folder = points_folder(points, name)
    files = sorted(folder.glob('summary_rec*.csv'), key=lambda p: p.stat().st_mtime)
    if not files:
        return pd.DataFrame()
    summary = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    summary = summary.drop_duplicates('dataset', keep='last')
    return summary[summary['dataset'].isin(points['dataset'])].reset_index(drop=True)


def _von_mises(strain_voigt) -> float:
    """equivalent (von Mises) strain sqrt(2/3 dev:dev) of a deviatoric strain xx yy zz yz xz xy (same unit)"""
    xx, yy, zz, yz, xz, xy = strain_voigt
    return float(np.sqrt(2. / 3. * (xx ** 2 + yy ** 2 + zz ** 2 + 2. * (yz ** 2 + xz ** 2 + xy ** 2))))


def points_voxels(summary, reference: Tuple[float, float], tilt: float = 40., signs: Tuple[float, float] = (-1., -1.),
                  save_folder: Optional[Union[str, Path]] = None, nb_cpus: Optional[int] = None):
    """3D data set of the indexed voxels of the points of summary (run_reconstruction_points()): one row per point,
    slice along the beam and grain of the slice: dataset, line, point, xps, yps, slice, ybeam (center of the slice),
    x, y, z (microns, sample frame, sample_coordinates()), grain (index in the slice), indexed, pixdev, UB (list),
    euler1, euler2, euler3 (deg, of the orthonormalized UB), eps_<xx..xy> (deviatoric strain, crystal frame, 10-3),
    xb, yb, zb (microns, beam frame: yb along the beam, zb vertical, beam_coordinates()),
    eps_sample_<xx..xy> (sample frame), eps_vm (von Mises equivalent strain, 10-3), a, b, c, alpha, beta, gamma (refined
    lattice parameters), fitfile, slice_intensity (sum of the reconstructed intensities of the spots of the slice),
    rel_intensity (slice_intensity / that of the strongest slice of the point). Saved in save_folder/voxels.csv (UB as
    a string)"""
    import pandas as pd
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from scipy.spatial.transform import Rotation
    from LaueTools import orientationclustering as OC
    prows = [prow.to_dict() for _, prow in summary.iterrows() if not isinstance(prow.get('error'), str)]
    workers = max(1, min(len(prows), nb_cpus or min(32, len(os.sched_getaffinity(0)))))
    if workers > 1:   # points read and parsed in parallel processes (.fit parsing: cpu bound)
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork')) as pool:
            rows = [r for part in pool.map(_point_voxel_rows, prows, chunksize=2) for r in part]
    else:
        rows = [r for prow in prows for r in _point_voxel_rows(prow)]
    if rows:   # orientations of all the voxels at once
        rots = OC.orthonormalize(np.array([r['UB'] for r in rows], dtype=float))
        eulers = Rotation.from_matrix(rots).as_euler('ZXZ', degrees=True)
        for r, euler in zip(rows, eulers):
            r['euler1'], r['euler2'], r['euler3'] = euler
    voxels = pd.DataFrame(rows)
    if len(voxels):   # intensity of the slice relative to the strongest slice of its point
        voxels['rel_intensity'] = voxels['slice_intensity'] / voxels.groupby('dataset')['slice_intensity'].transform('max')
        voxels['x'], voxels['y'], voxels['z'] = sample_coordinates(voxels['xps'], voxels['yps'], voxels['ybeam'],
                                                                   reference, tilt, signs)
        voxels['xb'], voxels['yb'], voxels['zb'] = beam_coordinates(voxels['x'], voxels['y'], voxels['z'], tilt)
    if save_folder is not None:
        Path(save_folder).mkdir(parents=True, exist_ok=True)
        out = voxels.copy()
        if len(out):
            out['UB'] = [json.dumps(u) for u in out['UB']]
        out.to_csv(Path(save_folder) / 'voxels.csv', index=False)
    return voxels


def _point_voxel_rows(prow) -> List[Dict[str, Any]]:
    """rows of points_voxels() of one point (row of the summary): one per .fit file of its current indexation (none if
    not indexed, or indexed from a former reconstruction); each .fit and .cor file read once"""
    workdir = Path(prow['workdir'])
    fitfolder = workdir / rec_files({'output': {'folder': str(workdir)}})['indexing']
    if not fitfolder.is_dir() or not rec_is_indexed(workdir):   # outdated .fit files left out
        return []
    slices_folder = workdir / REC_SUBFOLDER / 'slices'
    centers, intensities, rows = {}, {}, []
    info = slices_folder / 'slices.yaml'
    if info.exists():   # centers of the slices written by the reconstruction
        content = yaml.safe_load(info.read_text()) or {}
        entries = content.get('slices', content) if isinstance(content, dict) else content
        for e in entries or []:
            if isinstance(e, dict) and 'index' in e and 'ybeam' in e:
                centers[int(e['index'])] = float(e['ybeam'])
    for fit in sorted(fitfolder.rglob('*.fit')):
        m = re.match(r'(.*?)(\d+)_g(\d+)$', fit.stem)
        if not m:
            continue
        k, g = int(m.group(2)), int(m.group(3))
        if k not in intensities:   # one read of the .cor file of the slice: total intensity (+ ybeam if needed)
            ybeam, intensities[k] = _cor_ybeam_intensity(slices_folder / f'{m.group(1)}{m.group(2)}.cor')
            centers.setdefault(k, ybeam)
        try:
            text = fit.read_text(errors='replace')
            s = fit_summary(fit, text=text)
        except Exception:
            continue
        ub = np.asarray(s.pop('UB'), dtype=float)
        r = {'dataset': prow['dataset'], 'line': prow['line'], 'point': int(prow['point']),
             'xps': prow['xps'], 'yps': prow['yps'], 'slice': k, 'ybeam': centers[k], 'grain': g,
             'slice_intensity': intensities[k], **s, 'UB': ub.round(8).tolist(),
             'material': _fit_material(fit, text=text), 'fitfile': str(fit)}
        r['eps_vm'] = _von_mises([s[f'eps_{n}'] for n in ('xx', 'yy', 'zz', 'yz', 'xz', 'xy')])
        rows.append(r)
    return rows


def _cor_ybeam_intensity(corfile: Path) -> Tuple[float, float]:
    """(ybeam of the source (microns, comment 'ybeam = ...'), sum of the intensities (5th column) of the spots) of a
    .cor file of a depth slice, read once; nan if not found / not readable"""
    try:
        text = Path(corfile).read_text(errors='replace')
    except OSError:
        return np.nan, np.nan
    m = re.search(r'ybeam\s*=\s*([-+]?\d*\.?\d+)', text)
    try:
        data = np.loadtxt(io.StringIO(text), comments='#', ndmin=2, skiprows=1)
        total = float(np.sum(data[:, 4])) if data.size else 0.
    except Exception:
        total = np.nan
    return (float(m.group(1)) if m else np.nan), total


def _cor_total_intensity(corfile: Path) -> float:
    """sum of the intensities (5th column) of the spots of a .cor file, nan if not readable"""
    try:
        data = np.loadtxt(corfile, comments='#', ndmin=2, skiprows=1)
        return float(np.sum(data[:, 4])) if data.size else 0.
    except Exception:
        return np.nan


def _cor_slice_ybeam(corfile: Path) -> float:
    """ybeam (microns) of the source of a .cor file of a depth slice (comment 'source at ybeam = ... microns' written
    by the quick daxm / the reconstruction), nan if not found"""
    try:
        text = Path(corfile).read_text(errors='replace')
    except OSError:
        return np.nan
    m = re.search(r'ybeam\s*=\s*([-+]?\d*\.?\d+)', text)
    return float(m.group(1)) if m else np.nan


def assign_grains(voxels, material: str = 'Cu', threshold: float = 2., min_voxels: int = 5):
    """grains of the voxels of points_voxels(): orientations closer than threshold (deg, with the symmetry of the
    material) to the reference of a grain belong to it; references taken by decreasing nb of indexed spots. Adds the
    columns grain_id (1, 2 ... by decreasing nb of voxels; 0: grains with less than min_voxels voxels) and
    misorientation (deg, to the mean orientation of its grain, the KAM-like intra-grain misorientation)"""
    from LaueTools import orientationclustering as OC
    voxels = voxels.copy()
    ops = _proper_rotations(material)
    rots = OC.orthonormalize(np.array([np.asarray(u, dtype=float) for u in voxels['UB']]).reshape(-1, 3, 3))
    order = np.argsort(-voxels['indexed'].values)
    # greedy references (vectorised, same result as voxel by voxel): the strongest voxel not yet in a grain is the
    # reference of a new grain, which takes all the voxels not yet in a grain closer than threshold to it
    references, labels, angles = [], np.full(len(voxels), -1), np.full(len(voxels), np.nan)
    free = np.ones(len(voxels), bool)
    for i in order:
        if not free[i]:
            continue
        idx = np.flatnonzero(free)
        ang = OC.misorientation(np.broadcast_to(rots[i], (len(idx), 3, 3)), rots[idx], ops)[0]
        close = idx[ang < threshold]
        close = np.union1d(close, [i])
        labels[close], angles[close] = len(references), ang[np.searchsorted(idx, close)]
        angles[i] = 0.
        free[close] = False
        references.append(rots[i])
    counts = np.bincount(labels, minlength=len(references))
    rank = {old: new + 1 for new, old in enumerate(np.argsort(-counts)) if counts[old] >= min_voxels}
    voxels['grain_id'] = [rank.get(k, 0) for k in labels]
    # misorientation to the mean orientation of the grain (rotations brought to the reference by the symmetry)
    voxels['misorientation'] = np.nan
    for gid in sorted(set(voxels['grain_id']) - {0}):
        idx = np.flatnonzero(voxels['grain_id'].values == gid)
        ref = references[[k for k, v in rank.items() if v == gid][0]]
        best = OC.misorientation(np.broadcast_to(ref, (len(idx), 3, 3)), rots[idx], ops)[1]   # rots.S[best]: variant closest to ref
        aligned = rots[idx] @ ops[best]
        mean = OC.orthonormalize(np.mean(aligned, axis=0))
        voxels.loc[voxels.index[idx], 'misorientation'] = OC.misorientation(np.broadcast_to(mean, aligned.shape), aligned, ops)[0]
    return voxels


def reference_orientations(voxels, material: str = 'Cu', min_voxels: int = 20) -> Dict[int, np.ndarray]:
    """mean orientation (orthonormal matrix, LaueTools lab frame) of each grain of voxels (assign_grains(), grains with
    at least min_voxels voxels), e.g. the grains of a pristine state, references of parent_rotations()"""
    from LaueTools import orientationclustering as OC
    ops = _proper_rotations(material)
    refs = {}
    for gid, rows in voxels[voxels['grain_id'] > 0].groupby('grain_id'):
        if len(rows) < min_voxels:
            continue
        best = OC.orthonormalize(np.asarray(rows.sort_values('indexed').iloc[-1]['UB'], dtype=float))
        aligned = []
        for u in rows['UB']:
            r = OC.orthonormalize(np.asarray(u, dtype=float))
            aligned.append(r @ min(ops, key=lambda s: np.linalg.norm(r @ s - best)))
        refs[int(gid)] = OC.orthonormalize(np.mean(aligned, axis=0))
    return refs


def parent_rotations(voxels, references: Dict[Any, np.ndarray], material: str = 'Cu', tilt: float = 40.,
                     max_angle: float = 8.):
    """lattice rotation of each voxel from the orientation of its parent grain (e.g. a deformed state compared to the
    pristine grains, reference_orientations()): parent = reference of smallest misorientation (cubic symmetry), and the
    rotation R (lab frame) such that U_voxel = R U_parent S. Adds the columns parent (key of the reference, -1 if the
    misorientation exceeds max_angle), rot_angle (deg), rot_x, rot_y, rot_z (rotation vector, deg, LaueTools lab frame:
    x along the beam, y horizontal perpendicular to it, z up) and its components (deg) about the axes of the sample
    stage, the surface being tilted by tilt from the beam: rot_yps (about the yps axis, in the surface, at tilt from the
    beam: (cos tilt, 0, sin tilt); TWIST of a pillar along yps), rot_normal (about the normal of the surface
    (-sin tilt, 0, cos tilt)), rot_xps (about the xps axis, horizontal perpendicular to the beam (0, 1, 0)), and bend
    (deg, norm of the components perpendicular to the yps axis = bending of a pillar along yps)"""
    from scipy.spatial.transform import Rotation
    from LaueTools import orientationclustering as OC
    ops = _proper_rotations(material)
    keys = list(references)
    refs = np.array([references[k] for k in keys])
    t = np.radians(tilt)
    axes = {'rot_yps': np.array([np.cos(t), 0., np.sin(t)]), 'rot_normal': np.array([-np.sin(t), 0., np.cos(t)]),
            'rot_xps': np.array([0., 1., 0.])}
    names = ('rot_angle', 'rot_x', 'rot_y', 'rot_z', *axes, 'bend')
    out = {name: np.full(len(voxels), np.nan) for name in names}
    parents = np.full(len(voxels), -1, dtype=object)
    for i, u in enumerate(voxels['UB']):
        rot = OC.orthonormalize(np.asarray(u, dtype=float))
        # R = U_voxel S^-1 U_ref^T for every reference and symmetry operator: smallest angle
        cand = np.einsum('ij,sjk,rlk->rsil', rot, np.transpose(ops, (0, 2, 1)), refs)
        traces = np.einsum('rsii->rs', cand)
        r, s = np.unravel_index(np.argmax(traces), traces.shape)
        vec = np.degrees(Rotation.from_matrix(cand[r, s]).as_rotvec())
        angle = float(np.linalg.norm(vec))
        if angle > max_angle:
            continue
        parents[i] = keys[r]
        out['rot_angle'][i] = angle
        out['rot_x'][i], out['rot_y'][i], out['rot_z'][i] = vec
        for name, axis in axes.items():
            out[name][i] = float(vec @ axis)
        out['bend'][i] = float(np.hypot(out['rot_normal'][i], out['rot_xps'][i]))
    voxels = voxels.copy()
    voxels['parent'] = parents
    for name, values in out.items():
        voxels[name] = values
    return voxels


# --------------------------------------------------------------------------------------
#  INDEXATION OF THE DEPTH SLICES OF ONE WIRE SCAN (notebook 2_quick_daxm)
# --------------------------------------------------------------------------------------
def slice_files(cfg: dict, folder: Optional[Union[str, Path]] = None) -> Tuple[List[str], dict]:
    """.cor files of the depth slices of the scan of cfg (write_quickdaxm_files(); or of another folder, e.g. the
    slices of the reconstruction) and the content of slices.yaml"""
    folder = Path(folder or output_files(cfg)['quickdaxm_slices'])
    info = yaml.safe_load((folder / 'slices.yaml').read_text()) if (folder / 'slices.yaml').exists() else {}
    files = sorted(str(p) for p in folder.glob('*.cor'))
    return files, info


def index_slices(cfg: dict, materials: Sequence[str] = ('Cr', 'Zr'), nb_grains: int = 1, strategy: str = 'best_of',
                 nb_cpus: Optional[int] = None, files: Optional[Sequence[str]] = None,
                 subfolder: str = 'indexing_slices', **indexing):
    """indexation from scratch of the .cor files of the depth slices of the scan of cfg, each slice trying all the
    materials (sequence of indexing_sequence, strategy 'best_of': at each grain, the material indexing the most
    spots is kept; 'ordered': materials in this order). Configuration <results folder>/configs/indexing_slices.yaml
    (written at each call from the template of notebooks/3_indexing; indexing: its parameters changed by name, e.g.
    e_max=24); .fit files in <results folder>/indexing_slices/fitfiles_<material>. See slices_ub_table().

    :param nb_grains: max nb of grains per slice (all materials)
    :param files: .cor files to index (default: all the slices, slice_files())
    :param subfolder: folder of the results in the results folder of the scan (e.g. 'reconstruction/indexing')
    :return: results of indexing_batch.run_multiprocessing()
    """
    from LaueTools import indexing_batch as IB
    listfiles = list(files) if files is not None else slice_files(cfg)[0]
    if not listfiles:
        raise FileNotFoundError(f"no .cor file of slices in {output_files(cfg)['quickdaxm_slices']}: "
                                'write_quickdaxm_files() first')
    stem = Path(listfiles[0]).stem
    match = re.match(r'(.*?)(\d+)$', stem)
    prefix, nbdigits = (match.group(1), len(match.group(2))) if match else (stem, 4)
    root = Path(cfg['output']['folder']) / subfolder
    configfile = Path(cfg['output']['folder']) / 'configs' / f"{subfolder.replace('/', '_')}.yaml"
    configfile.parent.mkdir(parents=True, exist_ok=True)
    changes = dict(indexing, key_material=materials[0], nbGrainstoFind=nb_grains,
                   cor_folder=str(Path(listfiles[0]).parent), prefix=prefix, nbdigits=nbdigits,
                   fit_folder=str(root), mapdims=[len(listfiles), 1], detfile=str(cfg['detector']['detfile']),
                   CCDLabel=cfg['scan']['CCDLabel'])
    icfg = IB.new_config(configfile, check=False, overwrite=True, **changes)
    sequence = {'strategy': strategy, 'max_grains': nb_grains, 'max_grains_per_material': nb_grains,
                'folders_root': str(root),
                'steps': [{'name': m, 'key_material': m, 'folder': m, 'nbGrainstoFind': nb_grains} for m in materials]}
    icfg = IB.save_config(icfg, configfile, overwrite=True, sequence=sequence, fit_folder=str(root),
                          results_folder=str(root), results_stamp='slices')
    params = IB.params_from_config(icfg)
    root.mkdir(parents=True, exist_ok=True)
    return IB.run_multiprocessing(listfiles, params, nb_cpus=nb_cpus)


def _fit_material(fitfile: Path, text: Optional[str] = None) -> Optional[str]:
    lines = (text if text is not None else fitfile.read_text(errors='replace')).splitlines()
    for k, line in enumerate(lines[:-1]):
        if line.strip() == '#Element':
            return lines[k + 1].strip('# ').strip()
    return None


def slices_ub_table(cfg: dict, results: Optional[Dict[str, Any]] = None, sigma: float = 0.65,
                    write_yaml: bool = True, subfolder: str = 'indexing_slices',
                    slices_folder: Optional[Union[str, Path]] = None):
    """grains found by index_slices() in each depth slice: material, raw UB matrix (as written in the .fit file by
    the indexation, LaueTools frame), nb of indexed spots, pixel deviation, and the position and thickness along the
    beam of the grain from the dips of its spots (quickdaxm.grain_depth_summary(), with the quick daxm results of the
    scan, sigma: blur of the instrument). The UB matrices are also written in
    <results folder>/indexing_slices/slices_ub.yaml (section ub_matrices, names <material>_s<slice>_g<grain>: to be
    refined with the proper material and the mean depth of the grain, e.g. usepreviousUB of the indexation)

    :param subfolder, slices_folder: results of index_slices() with this subfolder, for the slices of slices_folder
        (default: the quick daxm slices)
    :return: pandas DataFrame, one line per grain of each slice
    """
    import pandas as pd
    files, info = slice_files(cfg, slices_folder)
    slices = {Path(s['file']).stem: s for s in info.get('slices', []) if s.get('file')}
    root = Path(cfg['output']['folder']) / subfolder
    if results is None and os.path.exists(output_files(cfg)['quickdaxm']):
        results = load_quickdaxm(cfg)
    if results is not None:
        results = dict(results, detector_offset=cfg['sample'].get('detector_offset', 'auto'))
    geometry = QD.geometry_of_results(results) if results is not None else None
    rows, ubs = [], {}
    for corfile in files:
        stem = Path(corfile).stem
        for fitfile in sorted(root.glob(f'fitfiles_*/{stem}_g*.fit')):
            try:
                data = IOLT.readfitfile_multigrains(str(fitfile), readmore=True)
            except Exception:
                continue
            material = _fit_material(fitfile) or fitfile.parent.name.replace('fitfiles_', '')
            ub = np.reshape(np.ravel(data[3])[:9], (3, 3))
            grain = int(re.search(r'_g(\d+)$', fitfile.stem).group(1))
            index = slices.get(stem, {}).get('index')
            row = {'slice': index, 'file': stem, 'slice_ybeam': slices.get(stem, {}).get('ybeam'),
                   'material': material, 'grain': grain, 'indexed': int(np.ravel(data[1])[0]),
                   'pixdev': float(np.ravel(data[6])[0]), 'UB': ub.round(8).tolist(), 'fitfile': str(fitfile)}
            if geometry is not None:
                depth = QD.grains_depth_table(results, [str(fitfile)], geometry, sigma).iloc[0].to_dict()
                row.update({k: v for k, v in depth.items() if k != 'grain'})
            rows.append(row)
            ubs[f'{material}_s{index if index is not None else stem}_g{grain}'] = ub.round(8).tolist()
    table = pd.DataFrame(rows)
    if write_yaml and ubs:
        meta = {name: {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()
                       if k in ('slice', 'material', 'grain', 'indexed', 'pixdev', 'slice_ybeam', 'ybeam', 'ybeam_min',
                                'ybeam_max', 'thickness_beam', 'depth', 'ybeam_detector')}
                for name, row in zip(ubs, rows)}
        meta = {name: {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}
                for name, m in meta.items()}
        (root / 'slices_ub.yaml').write_text(yaml.safe_dump({'ub_matrices': ubs, 'grains': meta}, sort_keys=False))
    return table


def _proper_rotations(key_material: str) -> np.ndarray:
    """proper rotations of the point group of key_material in the frame of B0 (cubic: 24, hexagonal: 12 with c // z,
    else identity), for the misorientation between UB matrices (UB and UB.S equivalent)"""
    from LaueTools import orientationclustering as OC
    from LaueTools import dict_LaueTools as DictLT
    try:
        a, b, c, alpha, beta, gamma = DictLT.dict_Materials[key_material][1]
    except Exception:
        return OC.get_symmetry_operators(None)
    if np.allclose([a, b], c) and np.allclose([alpha, beta, gamma], 90.):
        return OC.get_symmetry_operators('cubic')
    if np.isclose(a, b) and np.allclose([alpha, beta], 90.) and np.isclose(gamma, 120.):
        rz = [np.array([[np.cos(t), -np.sin(t), 0.], [np.sin(t), np.cos(t), 0.], [0., 0., 1.]])
              for t in np.radians(np.arange(0, 360, 60))]
        rx = np.diag([1., -1., -1.])
        return np.array(rz + [r @ rx for r in rz])
    return OC.get_symmetry_operators(None)


def group_slice_grains(table, threshold: float = 1.0):
    """same grain found in several slices: grains of slices_ub_table() of the same material with UB matrices
    misoriented by less than threshold (deg, with the symmetry of the material). Adds the columns grain_id (e.g.
    'Zr 1', by increasing ybeam) and misorientation (deg, to the first slice of its grain)"""
    from LaueTools import orientationclustering as OC
    table = table.copy()
    table['grain_id'], table['misorientation'] = '', np.nan
    if not len(table):
        return table
    order = table['ybeam'].fillna(table['slice_ybeam']).sort_values().index
    for material, rows in table.loc[order].groupby('material', sort=False):
        ops = _proper_rotations(material)
        references = []
        for i in rows.index:
            rot = OC.orthonormalize(np.asarray(table.at[i, 'UB'], dtype=float))
            found = None
            for k, ref in enumerate(references):
                angle = float(OC.misorientation(ref, rot, ops)[0][0])
                if angle < threshold:
                    found = (k, angle)
                    break
            if found is None:
                references.append(rot)
                found = (len(references) - 1, 0.)
            table.at[i, 'grain_id'] = f'{material} {found[0] + 1}'
            table.at[i, 'misorientation'] = found[1]
    return table


def _slices_energy_range(cfg: dict) -> Tuple[float, float]:
    """e_min, e_max (keV) of the configuration of the indexation of the slices (default 5, 27)"""
    configfile = Path(cfg['output']['folder']) / 'configs' / 'indexing_slices.yaml'
    emin, emax = 5., 27.
    if configfile.exists():
        def find(d, key):
            if isinstance(d, dict):
                if key in d and d[key] is not None:
                    return d[key]
                for v in d.values():
                    found = find(v, key)
                    if found is not None:
                        return found
            return None
        icfg = yaml.safe_load(configfile.read_text()) or {}
        emin, emax = float(find(icfg, 'e_min') or emin), float(find(icfg, 'e_max') or emax)
    return emin, emax


def match_grains_spots(cfg: dict, table, results: Optional[Dict[str, Any]] = None, threshold: float = 1.0,
                       tolerance: float = 0.1, emin: Optional[float] = None, emax: Optional[float] = None,
                       sigma: float = 0.65, nb_iterations: int = 2):
    """position and thickness along the beam of each grain of the slices (group_slice_grains()) from ALL the spots
    of the quick daxm analysis of the scan (results['xy'], not only the spots of the slices where it was indexed):
    the Laue pattern of its UB matrix (slice where it indexes the most spots) and material is simulated (e_min, e_max
    of the indexation of the slices), and matched to the spots whose 2theta, chi are computed for a source at the
    ybeam of the grain (+ detector offset), within tolerance (deg, angle between scattering vectors); then
    quickdaxm.grain_depth_summary() of the dips of the matched spots. The source is updated with the new ybeam
    (nb_iterations). A spot can belong to several grains (overlapping Laue spots)

    :return: grains (pandas DataFrame, one line per grain: grain_id, material, slices, indexed (sum over its slices),
        nb_simulated, nb_spots (matched), nb_spots_dips, nb_dips, ybeam, ybeam_min, ybeam_max, thickness_beam,
        thickness_beam_spread, depth..., UB), spots (DataFrame, one line per spot of results: X, Y, ybeam, nb_dips,
        grains: list of grain_id)
    """
    import pandas as pd
    from LaueTools import lauecore as LAUE
    if results is None:
        results = load_quickdaxm(cfg)
    results = dict(results, detector_offset=cfg['sample'].get('detector_offset', 'auto'))
    geometry = QD.geometry_of_results(results)
    if geometry is None:
        raise ValueError('a wires calibration is needed (calibfile of the quick daxm results)')
    offset = QD.detector_offset_um(results)
    tilt = results.get('sample_tilt', cfg['sample'].get('tilt', 40.))
    onset_fraction = results['params'].get('onset_fraction', 0.1)
    if emin is None or emax is None:
        e_range = _slices_energy_range(cfg)
        emin, emax = emin or e_range[0], emax or e_range[1]
    detector = QD.read_detector(results['detfile'])
    pixelsize = detector[5]
    xy = np.asarray(results['xy'], dtype=float)
    dips = QD.dips_table(results, geometry)
    spots_grains = [[] for _ in range(len(xy))]
    if 'grain_id' not in table.columns:
        table = group_slice_grains(table, threshold)
    rows = []
    for gid, sel in table.groupby('grain_id', sort=False):
        best = sel.loc[sel['indexed'].idxmax()]
        ub, material = np.asarray(best['UB'], dtype=float), best['material']
        tth, chi = LAUE.SimulateLaue_full_np([np.eye(3), 'no', ub, material], emin, emax, detector[:5],
                                             removeharmonics=1, pixelsize=pixelsize,
                                             detectordiameter=pixelsize * 2048 * 1.8)[:2]
        ybeam = sel['ybeam'].median() if np.isfinite(sel['ybeam']).any() else sel['slice_ybeam'].median()
        matched, summary = np.array([], dtype=int), {}
        for _ in range(max(1, nb_iterations)):
            two_theta, chi_exp = geometry.scattering_angles(xy[:, 0], xy[:, 1], ybeam + offset)
            dist = GT.calculdist_from_thetachi(np.column_stack([np.ravel(two_theta) / 2., np.ravel(chi_exp)]),
                                               np.column_stack([np.asarray(tth) / 2., np.asarray(chi)]))
            nearest = np.argmin(dist, axis=1)
            ok = dist[np.arange(len(nearest)), nearest] < tolerance
            matched = np.unique(nearest[ok])
            summary = QD.grain_depth_summary(dips[dips['spot'].isin(matched)], sigma, tilt, onset_fraction, offset)
            if not np.isfinite(summary['ybeam']):
                break
            ybeam = summary['ybeam']
        for s in matched:
            spots_grains[s].append(gid)
        rows.append({'grain_id': gid, 'material': material, 'slices': sorted(int(v) for v in sel['slice']),
                     'indexed': int(sel['indexed'].sum()), 'nb_simulated': len(tth), 'nb_spots': len(matched),
                     'nb_spots_dips': int(np.isin(matched, dips['spot'].values).sum()), **summary,
                     'UB': best['UB']})
    grains = pd.DataFrame(rows)
    if len(grains):
        grains = grains.sort_values('ybeam').reset_index(drop=True)
    spots = pd.DataFrame({'X': xy[:, 0], 'Y': xy[:, 1], 'ybeam': results['spots']['ybeam'],
                          'nb_dips': results['spots']['nb_dips'], 'grains': spots_grains})
    nbmax = results['params'].get('spots_max_number')
    if str(results['params'].get('peaklist', 'auto')).lower() == 'auto' and nbmax and len(xy) >= int(nbmax):
        GT.printyellow(f'the spots of the quick daxm analysis are limited to the {len(xy)} strongest ones '
                       '(spots_max_number): weak spots of deep grains may be missing')
    return grains, spots


def plot_grains_extent(grains, spots=None, table=None, detector_offset: Optional[float] = None,
                       sample_tilt: float = 40., bin_size: float = 1., ax=None):
    """extension along the beam of each grain from all its spots (match_grains_spots()): bar from ybeam_min to
    ybeam_max (medians of the onsets and ends of the edges of its dips: limits blurred by the instrument, so that two
    adjacent grains overlap by ~2 x 1.28 sigma), tick at ybeam, points: slices where it was indexed (table of
    group_slice_grains()); top: nb of spots with a position along the beam per bin of ybeam, of the grains and not
    assigned to any grain (grains not indexed: e.g. a second grain at the same depth, or a slice without indexation)

    :return: axes (histogram, grains)
    """
    import matplotlib.pyplot as plt
    if ax is None:
        # constrained layout: computed at each draw (tight_layout() before the display of an interactive figure
        # leaves the axes misplaced)
        fig, axes = plt.subplots(2, 1, figsize=(13, max(5., 0.32 * len(grains) + 4.)), sharex=True,
                                 layout='constrained', gridspec_kw={'height_ratios': [1, max(2., 0.25 * len(grains))]})
    else:
        axes = ax
    materials = sorted(grains['material'].unique()) if len(grains) else []
    colors = {m: f'C{k}' for k, m in enumerate(materials)}
    hist_ax, ax = axes
    if spots is not None:
        has = np.isfinite(spots['ybeam'].values)
        assigned = np.array([len(g) > 0 for g in spots['grains']])
        values = spots['ybeam'].values[has]
        if len(values):
            bins = np.arange(np.floor(values.min()), np.ceil(values.max()) + bin_size, bin_size)
            hist_ax.hist([spots['ybeam'].values[has & assigned], spots['ybeam'].values[has & ~assigned]], bins=bins,
                         stacked=True, color=['0.35', 'tab:red'], alpha=0.8,
                         label=[f'spots of the grains ({int((has & assigned).sum())})',
                                f'spots not assigned to a grain ({int((has & ~assigned).sum())})'])
            hist_ax.legend(fontsize=8, loc='upper right')
        hist_ax.set_ylabel('nb of spots')
        hist_ax.set_title('position along the beam of the spots (mean of their dips)', fontsize=9)
    for row, g in grains.reset_index(drop=True).iterrows():
        c = colors[g['material']]
        ax.plot([g['ybeam_min'], g['ybeam_max']], [row, row], '-', color=c, lw=7, alpha=0.5, solid_capstyle='butt')
        ax.plot([g['ybeam']] * 2, [row - 0.3, row + 0.3], '-', color='k', lw=1.2)
        if table is not None and 'grain_id' in table.columns:
            sel = table[table['grain_id'] == g['grain_id']]
            ax.scatter(sel['slice_ybeam'], [row] * len(sel), s=12, color=c, edgecolor='k', zorder=3)
        ax.text(np.nanmax([g['ybeam_max'], g['ybeam']]) + 1., row,
                f"{g['grain_id']}: {g['thickness_beam']:.1f} µm, {g['nb_spots']} spots", va='center', fontsize=8)
    for row in range(len(grains) - 1):   # gap or overlap with the next grain along the beam
        a, b = grains.iloc[row], grains.iloc[row + 1]
        gap = b['ybeam_min'] - a['ybeam_max']
        if np.isfinite(gap):
            ax.annotate('', xy=(b['ybeam_min'], row + 0.5), xytext=(a['ybeam_max'], row + 0.5),
                        arrowprops=dict(arrowstyle='<->', color='tab:red' if gap > 0 else 'tab:green', lw=0.8))
    ax.set_yticks(range(len(grains)))
    ax.set_yticklabels(grains['grain_id'], fontsize=8)
    ax.set_ylim(len(grains) - 0.5, -0.8)
    if len(grains):
        ax.set_xlim(np.nanmin(grains['ybeam_min']) - 12., np.nanmax(grains['ybeam_max']) + 25.)
    for a in axes:
        a.axvline(0, color='k', lw=0.8)
        if detector_offset:
            a.axvline(-detector_offset, color='k', lw=0.8, ls='--')
    ax.set_xlabel('ybeam (µm along the beam; 0: depth zero of the wires calibration)')
    ax.set_title('grains along the beam from all their spots (bar: onset to end of the dips; red arrow: gap to the '
                 'next grain, green: overlap)', fontsize=9)
    sin = np.sin(np.radians(sample_tilt))
    top = hist_ax.secondary_xaxis('top', functions=(lambda y: y * sin, lambda d: d / sin))
    top.set_xlabel('depth (µm)')
    hist_ax.tick_params(labelbottom=True)   # ybeam ticks also under the histogram (shared x axis)
    hist_ax.set_xlabel('ybeam (µm)')
    if hist_ax.figure.get_layout_engine() is None:
        hist_ax.figure.tight_layout()
    return axes


def plot_slices_grains(table, threshold: float = 1.0, detector_offset: Optional[float] = None,
                       sample_tilt: float = 40., axes=None):
    """results of the indexation of the depth slices (slices_ub_table()): left, the grains along the beam (one line
    per grain, group_slice_grains(): bar from the onset to the end of the dips of its spots, blur removed in the
    label thickness; points: the slices where it was indexed, size ~ nb of indexed spots); right, nb of indexed
    spots and pixel deviation of each slice per material. Depth zero of the wires calibration at 0; dashed line:
    source point of the detector calibration (-detector_offset)

    :return: the table with the columns grain_id, misorientation
    """
    import matplotlib.pyplot as plt
    table = group_slice_grains(table, threshold)
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(15, max(4., 0.35 * table['grain_id'].nunique() + 2.)),
                               gridspec_kw={'width_ratios': [3, 2]})
    materials = sorted(table['material'].unique()) if len(table) else []
    colors = {m: f'C{k}' for k, m in enumerate(materials)}
    ax = axes[0]
    grains = (table.groupby('grain_id').agg(material=('material', 'first'), ybeam=('ybeam', 'median'),
                                            ybeam_min=('ybeam_min', 'median'), ybeam_max=('ybeam_max', 'median'),
                                            thickness=('thickness_beam', 'median'), nb=('slice', 'size'))
              .sort_values('ybeam') if len(table) else None)
    if grains is not None:
        for row, (gid, g) in enumerate(grains.iterrows()):
            c = colors[g['material']]
            ax.plot([g['ybeam_min'], g['ybeam_max']], [row, row], '-', color=c, lw=6, alpha=0.45, solid_capstyle='butt')
            sel = table[table['grain_id'] == gid]
            ax.scatter(sel['slice_ybeam'], [row] * len(sel), s=10 + 2 * sel['indexed'], color=c, edgecolor='k',
                       zorder=3)
            ax.text(np.nanmax([g['ybeam_max'], sel['slice_ybeam'].max()]) + 1.5, row,
                    f"{gid}: {g['thickness']:.1f} µm", va='center', fontsize=8)
        ax.set_yticks(range(len(grains)))
        ax.set_yticklabels(grains.index, fontsize=8)
        ax.invert_yaxis()
    ax.axvline(0, color='k', lw=0.8)
    if detector_offset:
        ax.axvline(-detector_offset, color='k', lw=0.8, ls='--')
    ax.set_xlabel('ybeam (µm along the beam; 0: depth zero of the wires calibration)')
    sin = np.sin(np.radians(sample_tilt))
    top = ax.secondary_xaxis('top', functions=(lambda y: y * sin, lambda d: d / sin))
    top.set_xlabel('depth (µm)')
    ax.set_title(f'grains along the beam (same grain: misorientation < {threshold:g} deg)', fontsize=9)
    ax = axes[1]
    width = 0.8 * (np.median(np.diff(np.sort(table['slice_ybeam'].unique()))) if table['slice_ybeam'].nunique() > 1
                   else 5.)
    bottom = None
    if len(table):
        per = table.groupby(['slice_ybeam', 'material'])['indexed'].sum().unstack(fill_value=0)
        bottom = np.zeros(len(per))
        for m in per.columns:
            ax.bar(per.index, per[m], width=width, bottom=bottom, color=colors[m], label=m)
            bottom += per[m].values
        twin = ax.twinx()
        twin.plot(table['slice_ybeam'], table['pixdev'], 'k.', ms=5, label='pixel deviation')
        twin.set_ylabel('pixel deviation')
        ax.legend(fontsize=8, loc='upper right')
    ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel('ybeam of the slice (µm)')
    ax.set_ylabel('nb of indexed spots')
    ax.set_title('indexation of each slice', fontsize=9)
    axes[0].figure.tight_layout()
    return table


def fit_summary(fitfile, text: Optional[str] = None) -> Dict[str, Any]:
    """first grain of a .fit file: nb of indexed spots, pixel deviation, UB matrix, deviatoric strain (10-3, crystal
    and sample frames, Voigt notation xx yy zz yz xz xy), new lattice parameters if written"""
    res = {'indexed': np.nan, 'pixdev': np.nan}
    data = IOLT.readfitfile_multigrains(str(fitfile), readmore=True)
    res.update(indexed=int(np.ravel(data[1])[0]), pixdev=float(np.ravel(data[6])[0]),
               UB=np.reshape(np.ravel(data[3])[:9], (3, 3)).round(8).tolist())
    strain, strain_sample = np.ravel(data[7])[:6], np.ravel(data[8])[:6]
    for k, name in enumerate(('xx', 'yy', 'zz', 'yz', 'xz', 'xy')):
        res[f'eps_{name}'] = float(strain[k])
        res[f'eps_sample_{name}'] = float(strain_sample[k])
    lines = (text if text is not None else Path(fitfile).read_text(errors='replace')).splitlines()
    for k, line in enumerate(lines):
        if line.strip('# ').startswith('new lattice parameters') and k + 1 < len(lines):
            numbers = re.findall(r'[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+', lines[k + 1])
            for name, value in zip(('a', 'b', 'c', 'alpha', 'beta', 'gamma'), numbers[:6]):
                res[name] = float(value)
            break
    return res


def append_daxm_block(fitfile, info: Dict[str, Any]) -> None:
    """append to a .fit file the DAXM information of its grain (comment lines '#DAXM key: value' after a line
    '#DAXM depth of the grain', ignored by the readers of .fit files)"""
    lines = ['#DAXM depth of the grain (microns; ybeam along the beam from the depth zero of the wires calibration, '
             'depth normal to the surface)']
    for key, value in info.items():
        if isinstance(value, (float, np.floating)):
            value = f'{float(value):.4f}'
        lines.append(f'#DAXM {key}: {value}')
    with open(fitfile, 'a') as f:
        f.write('\n' + '\n'.join(lines) + '\n')


def read_daxm_block(fitfile) -> Dict[str, str]:
    """DAXM information appended by append_daxm_block() (values as strings)"""
    res = {}
    for line in Path(fitfile).read_text(errors='replace').splitlines():
        if line.startswith('#DAXM ') and ': ' in line:
            key, value = line[6:].split(': ', 1)
            res[key.strip()] = value.strip()
    return res


DAXM_DIPS_COLUMNS = ('spot_index', 'qd_spot', 'wire', 'entry', 'exit', 'ybeam', 'ybeam_onset', 'ybeam_end',
                     'mismatch')


def fit_spots_dips(fitfile, results: Dict[str, Any], max_distance: float = 1.5):
    """dips of the spots of a .fit file (one grain): each spot (spot_index of the .fit file) is matched to the spot
    of the quick daxm analysis (qd_spot: index in results['xy']) within max_distance pixels, and one line is given
    per dip of this spot with a wire: wire (index in the .calib file), entry, exit (image indices of the edges at half
    height: images where the spot is shadowed by this wire), ybeam, ybeam_onset, ybeam_end (microns along the beam:
    middle, shallowest and deepest sources seen through this wire), mismatch (entry - exit, microns)

    :return: pandas DataFrame, one line per dip (columns DAXM_DIPS_COLUMNS + h, k, l, energy, Xexp, Yexp)
    """
    import pandas as pd
    spots = QD.read_fit_spots(str(fitfile))
    columns = list(DAXM_DIPS_COLUMNS) + ['h', 'k', 'l', 'energy', 'Xexp', 'Yexp']
    if not spots or 'Xexp' not in spots:
        return pd.DataFrame(columns=columns)
    xy = np.asarray(results['xy'], dtype=float)[:, :2]
    dips = results['dips']
    keep = (np.asarray(dips['wire']) >= 0) & np.isfinite(dips['ybeam'])
    rows = []
    nb = len(spots['Xexp'])
    index = spots.get('spot_index', np.arange(nb))
    for k in range(nb):
        dist = np.hypot(xy[:, 0] - spots['Xexp'][k], xy[:, 1] - spots['Yexp'][k])
        j = int(np.argmin(dist))
        if dist[j] > max_distance:
            continue
        for d in np.flatnonzero(keep & (dips['spot'] == j)):
            rows.append({'spot_index': int(index[k]), 'qd_spot': j, 'wire': int(dips['wire'][d]),
                         **{key: float(dips[key][d]) for key in ('entry', 'exit', 'ybeam', 'ybeam_onset',
                                                                  'ybeam_end', 'mismatch')},
                         **{c: float(spots[name][k]) if name in spots else np.nan
                            for c, name in (('h', 'h'), ('k', 'k'), ('l', 'l'), ('energy', 'energy(keV)'),
                                            ('Xexp', 'Xexp'), ('Yexp', 'Yexp'))}})
    return pd.DataFrame(rows, columns=columns)


def append_daxm_dips(fitfile, results: Dict[str, Any], max_distance: float = 1.5) -> int:
    """append (or replace) in a .fit file the dips of its spots (fit_spots_dips()): one comment line per dip
    '#DAXM_DIP spot_index qd_spot wire entry exit ybeam ybeam_onset ybeam_end mismatch' after a header line
    '#DAXM_DIPS <columns>', ignored by the readers of .fit files; read_daxm_dips() reads them

    :return: nb of dips written
    """
    table = fit_spots_dips(fitfile, results, max_distance)
    lines = [line for line in Path(fitfile).read_text(errors='replace').splitlines()
             if not line.startswith(('#DAXM_DIP ', '#DAXM_DIPS '))]
    while lines and not lines[-1].strip():
        lines.pop()
    lines.append('#DAXM_DIPS ' + ' '.join(DAXM_DIPS_COLUMNS) + '  (dips of the indexed spots: wire index in the '
                 '.calib file, entry/exit image indices, ybeam microns along the beam; qd_spot: index of the spot in '
                 'the quick daxm results)')
    for _, row in table.iterrows():
        lines.append('#DAXM_DIP ' + ' '.join(f'{int(row[c])}' if c in ('spot_index', 'qd_spot', 'wire')
                                             else f'{row[c]:.3f}' for c in DAXM_DIPS_COLUMNS))
    Path(fitfile).write_text('\n'.join(lines) + '\n')
    return len(table)


def read_daxm_dips(fitfile, with_spots: bool = True):
    """dips of the spots of a .fit file written by append_daxm_dips(): pandas DataFrame, one line per dip (columns
    DAXM_DIPS_COLUMNS), with_spots: + the columns of the spot in the .fit file (h, k, l, energy(keV), Xexp ...)"""
    import pandas as pd
    rows = [line.split()[1:] for line in Path(fitfile).read_text(errors='replace').splitlines()
            if line.startswith('#DAXM_DIP ')]
    table = pd.DataFrame([[float(v) for v in r] for r in rows], columns=list(DAXM_DIPS_COLUMNS))
    for c in ('spot_index', 'qd_spot', 'wire'):
        table[c] = table[c].astype(int)
    if with_spots and len(table):
        spots = QD.read_fit_spots(str(fitfile))
        if spots and 'spot_index' in spots:
            spots = pd.DataFrame(spots)
            spots['spot_index'] = spots['spot_index'].astype(int)
            spots = spots.drop(columns=[c for c in ('ybeam', 'wire', 'nb_dips') if c in spots.columns])
            table = table.merge(spots, on='spot_index', how='left')
    return table


def annotate_grains_dips(cfg: dict, results: Optional[Dict[str, Any]] = None, pattern: str = 'grains/fitfiles/*.fit',
                         max_distance: float = 1.5) -> Dict[str, int]:
    """append_daxm_dips() to existing .fit files of the results folder of cfg (default: the refined grains of
    refine_slice_grains(); e.g. 'indexing_slices/fitfiles_*/*.fit' for the slices), without refining them again

    :return: nb of dips written per file
    """
    if results is None:
        results = load_quickdaxm(cfg)
    return {str(f): append_daxm_dips(f, results, max_distance)
            for f in sorted(Path(cfg['output']['folder']).glob(pattern))}


def refine_slice_grains(cfg: dict, table=None, results: Optional[Dict[str, Any]] = None, threshold: float = 1.0,
                        margin: float = 2., sigma: float = 0.65, nb_cpus: Optional[int] = None, **indexing):
    """refinement of the grains found in the depth slices (slices_ub_table(), grouped by group_slice_grains()) with
    their material, their UB matrix (of the slice where it indexes the most spots) and the parallax of their own
    position along the beam: for each grain, a .cor file of the spots of the scan with ybeam in [ybeam_min - margin,
    ybeam_max + margin] of the grain, 2theta and chi computed for a source at the median ybeam of the grain (+ the
    detector offset, detector_offset_um()); indexation with this UB only (usepreviousUB, skipindexing), i.e.
    refinement of orientation and deviatoric strain averaged over the thickness of the grain along the beam.
    Files in <results folder>/grains: grain_<n>.cor, fitfiles/grain_<n>_g0.fit, with the DAXM block (grain id,
    slices, source position, ybeam, ybeam_min, ybeam_max, thickness_beam, depth, depth_min, depth_max ...,
    read_daxm_block()) and the dips of each indexed spot with the index of their wire (append_daxm_dips(),
    read_daxm_dips()) appended

    :param indexing: changes of the indexation parameters (e.g. e_max=24)
    :return: pandas DataFrame, one line per grain: grain_id, material, slices, results of the refinement
        (fit_summary(): indexed, pixdev, UB, strains, lattice parameters) and depth of the grain from the dips of
        its indexed spots (quickdaxm.grain_depth_summary())
    """
    import pandas as pd
    from LaueTools import indexing_batch as IB
    if table is None:
        table = slices_ub_table(cfg, results, sigma=sigma, write_yaml=False)
    if results is None:
        results = load_quickdaxm(cfg)
    results = dict(results, detector_offset=cfg['sample'].get('detector_offset', 'auto'))
    offset = QD.detector_offset_um(results)
    geometry = QD.geometry_of_results(results)
    table = group_slice_grains(table, threshold)
    folder = Path(cfg['output']['folder']) / 'grains'
    fitfolder = folder / 'fitfiles'
    fitfolder.mkdir(parents=True, exist_ok=True)
    configfile = Path(cfg['output']['folder']) / 'configs' / 'indexing_grains.yaml'
    first = table['material'].iloc[0] if len(table) else 'Si'
    icfg = IB.new_config(configfile, check=False, overwrite=True,
                         **dict(indexing, key_material=first, cor_folder=str(folder), prefix='grain_', nbdigits=4,
                                fit_folder=str(fitfolder), mapdims=[max(1, table['grain_id'].nunique()), 1],
                                detfile=str(cfg['detector']['detfile']), CCDLabel=cfg['scan']['CCDLabel'],
                                nbGrainstoFind=1))
    params_of = {}
    rows = []
    grains = table.groupby('grain_id', sort=False)
    order = sorted(grains.groups, key=lambda gid: np.nanmedian(table.loc[grains.groups[gid], 'ybeam']))
    for number, gid in enumerate(order):
        sel = table.loc[grains.groups[gid]]
        best = sel.loc[sel['indexed'].idxmax()]
        material = best['material']
        ymin, ymax = np.nanmedian(sel['ybeam_min']), np.nanmedian(sel['ybeam_max'])
        ycenter = np.nanmedian(sel['ybeam'])
        indices = QD.select_spots(results, (ymin - margin, ymax + margin))
        name = f'grain_{number:04d}'
        row = {'grain_id': gid, 'material': material, 'slices': [int(v) for v in sel['slice'] if pd.notna(v)],
               'nb_spots_cor': int(len(indices)), 'source_ybeam': float(ycenter), 'detector_offset': float(offset)}
        if len(indices) < 6:
            rows.append(row)
            continue
        corfile = QD.write_cor(results, name, str(folder), indices, ybeam_for_angles=ycenter)
        if material not in params_of:
            params_of[material] = IB.params_from_config(icfg, key_material=material, skipindexing=True,
                                                        ignorefitfileresults=True, writefitfile=True, nbGrainstoFind=1)
        import dataclasses
        params = dataclasses.replace(params_of[material], usepreviousUB=[np.array(best['UB'], dtype=float)])
        IB.index_refine(corfile, params)
        fitfiles = sorted(fitfolder.glob(f'{name}_g*.fit'))
        if not fitfiles:
            row['message'] = 'UB of the slice does not index the spots of the grain'
            rows.append(row)
            continue
        fitfile = fitfiles[0]
        row.update(fit_summary(fitfile))
        depth = QD.grains_depth_table(results, [str(fitfile)], geometry, sigma).iloc[0].to_dict()
        row.update({k: v for k, v in depth.items() if k != 'grain'})
        row['fitfile'] = str(fitfile)
        append_daxm_block(fitfile, {
            'grain_id': gid, 'material': material, 'slices': row['slices'],
            'slice_UB_from': f"slice {best['slice']} ({Path(best['fitfile']).name})",
            'source_ybeam_for_2theta_chi': ycenter, 'detector_offset': offset,
            'spots_ybeam_range': f'[{ymin - margin:.2f}, {ymax + margin:.2f}]',
            **{k: depth[k] for k in ('nb_dips', 'ybeam', 'ybeam_min', 'ybeam_max', 'thickness_beam',
                                     'thickness_beam_spread', 'depth', 'depth_min', 'depth_max', 'thickness_depth',
                                     'ybeam_detector')},
            'instrument_blur_sigma': sigma, 'sample_tilt': results.get('sample_tilt', 40.),
            'calibfile': results.get('calibfile'), 'quickdaxm_results': output_files(cfg)['quickdaxm']})
        row['nb_dips_written'] = append_daxm_dips(fitfile, results)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_json(folder / 'grains.json', orient='records', indent=1, default_handler=str)
    return out


# --------------------------------------------------------------------------------------
#  COMMAND LINE
# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
#  DAXM RECONSTRUCTION around the spots of the quick daxm (LaueTools.Daxm.daxmrec), depth slices and indexation
# --------------------------------------------------------------------------------------
REC_SUBFOLDER = 'reconstruction'


def rec_files(cfg: dict) -> Dict[str, str]:
    """files of the reconstruction of the scan of cfg: <results folder>/reconstruction/rec.h5, slices/ (.cor files of
    the depth slices), indexing/ (.fit files, subfolder of index_slices())"""
    folder = os.path.join(cfg['output']['folder'], REC_SUBFOLDER)
    return {'folder': folder, 'rec': os.path.join(folder, 'rec.h5'), 'slices': os.path.join(folder, 'slices'),
            'indexing': f'{REC_SUBFOLDER}/indexing'}


def scan_config(table, scan) -> dict:
    """configuration of a wire scan of the table of list_wire_scans() (dataset name or index) already analysed by the
    quick daxm (notebooks 2_quick_daxm or 3_quick_daxm_grid: <results folder>/configs/daxm.yaml, with the calibration
    of the scan, e.g. wires_grid.calib for a grid)"""
    index = scan if not isinstance(scan, str) else scan_index(table, scan)
    if index is None:
        raise KeyError(f'wire scan {scan!r} not in the table')
    configfile = Path(table.at[index, 'workdir']) / 'configs' / 'daxm.yaml'
    if not configfile.exists():
        raise FileNotFoundError(f'{configfile}: run the quick daxm of this scan first (2_quick_daxm or 3_quick_daxm_grid)')
    return load_config(configfile)


def _jsonable(params: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(params, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)))


def rec_is_current(cfg: dict, params: Optional[Dict[str, Any]] = None) -> bool:
    """the saved reconstruction of the scan of cfg (rec.h5) was made with these parameters (boxsize aside: 'rois'
    when the quick daxm has ROIs) from the current quick daxm results (rec.h5 newer than quickdaxm.h5: other ROIs or
    another wires calibration rewrite quickdaxm.h5); reads only the metadata of rec.h5"""
    import h5py
    from LaueTools.Daxm import daxmrec as DR
    path = rec_files(cfg)['rec']
    qd = os.path.join(cfg['output']['folder'], 'quickdaxm.h5')
    if not os.path.exists(path) or (os.path.exists(qd) and os.path.getmtime(path) < os.path.getmtime(qd)):
        return False
    try:
        with h5py.File(path, 'r') as f:
            saved = json.loads(f.attrs['meta']).get('params', {})
    except Exception:
        return False
    wanted = _jsonable({**DR.DEFAULT_PARAMS, **(params or {})})
    keys = (set(saved) | set(wanted)) - {'boxsize'}
    return all(json.dumps(saved.get(k), sort_keys=True) == json.dumps(wanted.get(k), sort_keys=True) for k in keys)


def run_reconstruction(cfg: dict, params: Optional[Dict[str, Any]] = None, nb_cpus: Optional[int] = None,
                       redo: bool = False, verbose: bool = True) -> Dict[str, Any]:
    """DAXM reconstruction (daxmrec.reconstruct()) of the boxes around the quick daxm spots of the scan of cfg, saved in
    rec_files(cfg)['rec'] and reloaded at the next call (unless redo or other params). The quick daxm results with a
    wires calibration are needed (run_quickdaxm())"""
    from LaueTools.Daxm import daxmrec as DR
    params = {**DR.DEFAULT_PARAMS, **(params or {})}
    path = rec_files(cfg)['rec']
    if os.path.exists(path) and not redo:
        if rec_is_current(cfg, params):
            rec = DR.load_rec(path)
            if verbose:
                print(f'reconstruction reloaded from {path}')
            return rec
        if verbose:
            print('parameters changed: reconstruction computed again')
    results = load_quickdaxm(cfg)
    if not results.get('calibfile'):
        raise ValueError(f"no wires calibration in the quick daxm results of {cfg['name']}")
    results['detector_offset'] = cfg['sample'].get('detector_offset', 'auto')
    rec = DR.reconstruct(results, params, nb_cpus)
    DR.save_rec(rec, path)
    if verbose:
        print(f'reconstruction saved in {path}')
    return rec


def write_rec_slices(cfg: dict, rec: Optional[Dict[str, Any]] = None, step: float = 2.,
                     thickness: Optional[float] = None, min_fraction: float = 0.2, min_intensity: float = 0.,
                     min_spots: int = 6, prefix: str = 'rec') -> List[Dict[str, Any]]:
    """.cor files of the depth slices of the reconstruction (daxmrec.write_depth_peaklists()) in
    rec_files(cfg)['slices'] (former .cor files removed)"""
    from LaueTools.Daxm import daxmrec as DR
    rec = rec if rec is not None else DR.load_rec(rec_files(cfg)['rec'])
    folder = rec_files(cfg)['slices']
    os.makedirs(folder, exist_ok=True)
    for old in Path(folder).glob('*.cor'):
        old.unlink()
    return DR.write_depth_peaklists(rec, folder, prefix, step, thickness, min_fraction, min_intensity, min_spots)


INDEXING_SETTINGS_FILE = 'indexing_settings.json'


def _indexing_signature(indexing: Optional[Dict[str, Any]]) -> str:
    return json.dumps({k: indexing[k] for k in sorted(indexing or {})}, sort_keys=True, default=str)


def rec_indexing_settings(workdir) -> Dict[str, Any]:
    """changes of the indexation parameters used for the .fit files of a point (index_rec_slices(indexing=...)):
    {} for the defaults of the template (or indexed before 2026-11-20, without the settings file)"""
    path = Path(workdir) / REC_SUBFOLDER / 'indexing' / INDEXING_SETTINGS_FILE
    try:
        return json.loads(path.read_text()).get('indexing', {})
    except Exception:
        return {}


def rec_is_indexed(workdir, indexing: Optional[Dict[str, Any]] = None) -> bool:
    """True if the .fit files of the point (results folder workdir: <workdir>/reconstruction/indexing) are those of its
    current .cor slices (all written after them) and, if indexing is given, were made with these changes of the
    indexation parameters (e.g. dict(e_max_MR=25, e_max=26); {}: defaults); False if not indexed, indexed from a former
    reconstruction or with other parameters"""
    rec = Path(workdir) / REC_SUBFOLDER
    fits = list((rec / 'indexing').rglob('*.fit')) if (rec / 'indexing').is_dir() else []
    cors = list((rec / 'slices').glob('*.cor')) if (rec / 'slices').is_dir() else []
    if not fits:
        return False
    if indexing is not None and _indexing_signature(rec_indexing_settings(workdir)) != _indexing_signature(indexing):
        return False
    if not cors:
        return True
    return min(f.stat().st_mtime for f in fits) >= max(c.stat().st_mtime for c in cors) - 1.


def index_rec_slices(cfg: dict, materials: Sequence[str] = ('Cr', 'Zr'), nb_grains: int = 1, strategy: str = 'best_of',
                     nb_cpus: Optional[int] = None, **indexing):
    """indexation from scratch of the depth slices of the reconstruction (index_slices() with the .cor files of
    write_rec_slices(), results in <results folder>/reconstruction/indexing). Table: rec_slices_ub_table()"""
    from LaueTools.Daxm import daxmrec as DR
    files = slice_files(cfg, rec_files(cfg)['slices'])[0]
    if not files:
        raise FileNotFoundError(f"no .cor file in {rec_files(cfg)['slices']}: write_rec_slices() first")
    for f in files:   # spots by decreasing intensity (former slices: order of the spots of the reconstruction)
        DR.sort_cor_by_intensity(f)
    fitfolder = Path(cfg['output']['folder']) / rec_files(cfg)['indexing']
    for old in (fitfolder.rglob('*.fit') if fitfolder.is_dir() else []):   # .fit files of a former indexation
        old.unlink()
    settings = fitfolder / INDEXING_SETTINGS_FILE
    settings.unlink(missing_ok=True)
    results = index_slices(cfg, materials, nb_grains, strategy, nb_cpus, files=files,
                           subfolder=rec_files(cfg)['indexing'], **indexing)
    fitfolder.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({'indexing': json.loads(_indexing_signature(indexing)),
                                    'materials': list(materials), 'nb_grains': int(nb_grains)}, indent=1))
    return results


def rec_slices_ub_table(cfg: dict, results: Optional[Dict[str, Any]] = None, sigma: float = 0.65):
    """grains found in the depth slices of the reconstruction (slices_ub_table() of index_rec_slices())"""
    files = rec_files(cfg)
    return slices_ub_table(cfg, results, sigma, write_yaml=True, subfolder=files['indexing'],
                           slices_folder=files['slices'])


def rec_observations(configs: Dict[str, dict], materials: Sequence[str] = ('Zr', 'Cr'), nb_grains: int = 2,
                     motors: Optional[Tuple[str, str]] = None, step: float = 1.):
    """table of the observations of the indexed depth slices of the reconstructions of several scans (index_rec_slices()),
    as grid_observations() for the layers of a grid (input of Daxm/grains3d: clean_observations(), segment_grains(),
    voxelize() ...): one line per grain of a slice (.fit files <results folder>/reconstruction/indexing/fitfiles_<material>/
    rec_XXXX_g<k>.fit), its segment along the beam being the slice (ybeam = slice center, ybeam_min / ybeam_max =
    center -+ thickness / 2: the spots of a reconstructed slice have no depth of their own). Position of each scan:
    motors (X: columns, Y: rows, mm; None: the first pair of GRID_MOTORS found) at the start of the scan, in microns from
    the first scan of configs; without motors: row and col of the dataset name x step (microns)

    :param configs: {name: configuration of the scan} (STEP 1 of 4_daxm_reconstruction)
    """
    import pandas as pd
    from LaueTools.Daxm import grains3d as G3
    names = list(configs)
    candidates = [motors] if motors is not None else list(GRID_MOTORS)
    starts = [_start_positions((configs[n]['scan'].get('hdf5_file'), [m for pair in candidates for m in pair]))
              if configs[n]['scan'].get('hdf5_file') else {} for n in names]
    pair = next((p for p in candidates if all(m in s for s in starts for m in p)), None)
    tables = []
    for k, name in enumerate(names):
        cfg = configs[name]
        files = rec_files(cfg)
        _, info = slice_files(cfg, files['slices'])
        thickness = float(info.get('thickness') or info.get('step') or 2.)
        slices = [s for s in info.get('slices', []) if s.get('file')]
        if not slices:
            continue
        row, col = grid_position(name)
        layers = pd.DataFrame({'dataset': name, 'position': k, 'row': row if row is not None else 0,
                               'col': col if col is not None else k, 'layer': [s['index'] for s in slices],
                               'file': [s['file'] for s in slices], 'ybeam': [s['ybeam'] for s in slices],
                               'nb_spots': [s['nb_spots'] for s in slices], 'workdir': cfg['output']['folder']})
        root = Path(cfg['output']['folder']) / files['indexing']
        fit_folders = {m: root / f'fitfiles_{m}' for m in materials if (root / f'fitfiles_{m}').is_dir()}
        if not fit_folders:
            continue
        tilt = float(cfg['sample'].get('tilt', G3.TILT))
        obs = G3.observations_from_fitfiles(layers, fit_folders, nb_grains, tilt=tilt)
        if not len(obs):
            continue
        obs['ybeam'] = obs['layer_ybeam']
        obs['ybeam_min'], obs['ybeam_max'] = obs['ybeam'] - thickness / 2, obs['ybeam'] + thickness / 2
        sin = np.sin(np.radians(tilt))
        for suffix in ('', '_min', '_max'):
            obs[f'depth{suffix}'] = obs[f'ybeam{suffix}'] * sin
        obs['thickness'] = obs['depth_max'] - obs['depth_min']
        if pair is not None:
            obs['x_um'] = (starts[k][pair[0]] - starts[0][pair[0]]) * 1000.
            obs['y_um'] = (starts[k][pair[1]] - starts[0][pair[1]]) * 1000.
        else:
            obs['x_um'], obs['y_um'] = obs['col'] * step, obs['row'] * step
        tables.append(obs)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def compute_reconstructions(settings: dict, nb_cpus: Optional[int] = None, progress_callback=None) -> List[dict]:
    """run_reconstruction() and write_rec_slices() of the scans of settings['configfiles'], one after the other, in this
    process (settings: 'configfiles', 'params' (daxmrec), 'slices' (write_rec_slices() arguments), 'redo')"""
    import time
    summaries = []
    t0 = time.time()
    for k, configfile in enumerate(settings['configfiles']):
        summary = {'configfile': str(configfile)}
        try:
            cfg = load_config(configfile)
            summary['name'] = cfg['name']
            rec = run_reconstruction(cfg, settings.get('params'), nb_cpus, redo=settings.get('redo', False))
            slices = write_rec_slices(cfg, rec, **(settings.get('slices') or {}))
            summary.update(nb_spots=int(len(rec['spot'])), nb_depths=int(len(rec['ybeam'])),
                           residual=float(np.nanmedian(rec['residual'])),
                           nb_slices=int(sum(1 for s in slices if s['file'])), rec=rec_files(cfg)['rec'])
        except Exception as exc:   # one bad scan does not stop the others
            summary['error'] = f'{type(exc).__name__}: {exc}'
            print(f'{configfile}: {summary["error"]}', flush=True)
        summaries.append(summary)
        if progress_callback is not None:
            progress_callback(k + 1, len(settings['configfiles']))
        print(f"{k + 1}/{len(settings['configfiles'])} reconstructions done ({time.time() - t0:.0f} s)", flush=True)
    return summaries


def run_reconstructions(configfiles: Sequence[Union[str, Path]], params: Optional[Dict[str, Any]] = None,
                        slices: Optional[Dict[str, Any]] = None, resource: str = 'kernel',
                        nb_cpus: Optional[int] = None, nb_jobs: Optional[int] = None, redo: bool = False,
                        time_limit: str = '02:00:00', mem_per_cpu: str = '2G', jobs_folder: Optional[str] = None,
                        wait: bool = True):
    """reconstruction and depth slices of several scans (configuration files of the quick daxm of each scan):
    resource 'kernel': in this process; 'local' or a SLURM resource: the scans are shared between nb_jobs jobs
    (default: nb of nodes of the resource, e.g. 3 for magnifix3)

    :return: pandas DataFrame of the summaries if wait (or kernel), else the list of jobs
    """
    import pandas as pd
    settings = {'configfiles': [str(c) for c in configfiles], 'params': params or {}, 'slices': slices or {},
                'redo': redo}
    if resource == 'kernel':
        return pd.DataFrame(compute_reconstructions(settings, nb_cpus))
    import LaueTools.scripts.workflowlauncher as WL
    definition = WL.COMPUTING_RESOURCES.get(resource, {})
    nodes = int(definition.get('nodes', 1))
    nb_jobs = nb_jobs or nodes
    if nodes > 1:   # one node per job
        resource = next((name for name, res in WL.COMPUTING_RESOURCES.items()
                         if res.get('partition') == definition.get('partition') and res.get('nodes', 1) == 1), resource)
    folder = Path(jobs_folder or Path(load_config(configfiles[0])['output']['folder']) / REC_SUBFOLDER / 'jobs')
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for k, chunk in enumerate(np.array_split(np.array(settings['configfiles'], dtype=object), nb_jobs)):
        if not len(chunk):
            continue
        part = dict(settings, configfiles=list(chunk))
        output = str(folder / f'rec_part{k}of{nb_jobs}.json')
        jobs.append(WL.launch(WL.make_config(part, output, workflow='daxmrec'), resource=resource, nbcpus=nb_cpus,
                              time_limit=time_limit, mem_per_cpu=mem_per_cpu))
    if not wait:
        return jobs
    rows = []
    for job, status in zip(jobs, WL.wait_jobs(jobs, unit='scan')):
        if status['state'] != 'COMPLETED':
            GT.printred(f"job {job.describe(status)}\n{job.log_tail()}")
            continue
        rows.extend(job.results())
    return pd.DataFrame(rows)


_KEPT_FIGURES: Dict[str, Any] = {}   # interactive figures outside pyplot (widget_figure(), keep_figure())


def _is_widget_backend() -> bool:
    import matplotlib
    backend = matplotlib.get_backend().lower()
    return 'ipympl' in backend or backend in ('widget', 'module://ipympl.backend_nbagg')


def widget_figure(key: str, **kwargs):
    """new figure (kwargs of matplotlib.figure.Figure: figsize, layout ...) for an interactive cell of a notebook.

    With %matplotlib widget (ipympl) the figure has its own interactive canvas and is NOT registered in pyplot:
    plt.close('all') of the next cells does not close it, so it keeps answering its widgets (sliders, menus), the zoom
    and the resizing of its window. Display it with keep_figure(). The figure made before with the same key (previous
    run of the cell) is closed. With another backend: plt.figure(**kwargs)."""
    import matplotlib.pyplot as plt
    old = _KEPT_FIGURES.pop(key, None)
    if old is not None:
        with contextlib.suppress(Exception):
            old.canvas.close()
    if not _is_widget_backend():
        return plt.figure(**kwargs)
    from matplotlib.figure import Figure
    from ipympl.backend_nbagg import Canvas, FigureManager
    fig = Figure(**kwargs)
    FigureManager(Canvas(fig), 0)   # canvas widget + toolbar (zoom, pan), not in pyplot
    fig.canvas.header_visible = False   # no 'Figure 0' title above it
    _KEPT_FIGURES[key] = fig
    return fig


def keep_figure(fig, key: str, controls: Sequence = ()) -> bool:
    """display the interactive figure fig below the widgets controls (sliders, menus) and keep it alive: not closed
    by plt.close('all') of the next cells. fig: made by widget_figure(key, ...), or a pyplot figure (then detached
    from pyplot when possible).

    Returns True if the figure is displayed this way; False with a static backend (%matplotlib inline): the controls
    are displayed and the figure is left to plt.show()."""
    from IPython.display import display
    try:
        import ipywidgets
    except ImportError:
        ipywidgets = None
    old = _KEPT_FIGURES.get(key)
    if old is not None and old is not fig:
        with contextlib.suppress(Exception):
            old.canvas.close()
    canvas = fig.canvas
    if ipywidgets is None or not isinstance(canvas, ipywidgets.DOMWidget):
        if controls and ipywidgets is not None:
            display(ipywidgets.VBox(list(controls)))
        return False
    from matplotlib._pylab_helpers import Gcf
    for num, manager in list(Gcf.figs.items()):   # pyplot figure: detached from pyplot
        if manager.canvas.figure is fig:
            if hasattr(manager, '_cidgcf'):   # a click would make it the active figure of pyplot again
                manager.canvas.mpl_disconnect(manager._cidgcf)
            Gcf.figs.pop(num, None)
    with contextlib.suppress(Exception):   # not displayed again at the end of the cell by ipympl
        from ipympl.backend_nbagg import _Backend_ipympl
        if fig in _Backend_ipympl._to_show:
            _Backend_ipympl._to_show.remove(fig)
    display(ipywidgets.VBox([*controls, canvas]))
    _KEPT_FIGURES[key] = fig
    return True


class RecBrowser:
    """browser of the Laue patterns reconstructed by depth (daxmrec.reconstruct(): rec.h5) of one wire scan or of the
    wire scans of a grid (interactive backend %matplotlib widget and ipywidgets):
    - scan: sliders row and column for a grid (dataset names ..._row_<r>_col_<c> or ..._row_col_<r>_<c>), else a menu
    - ybeam slider (µm, center of the depth slice: sources along the beam; depth below the surface in the title) and
      thickness of the slice (µm): Laue pattern of the voxel (row, col, depth), reconstructed pixels only
    - view 'detector' (pixels X, Y) or 'gnomonic' (gnomonic projection of each pixel for a source at the slice center,
      LaueTools convention of indexingImageMatching.ComputeGnomon_2; zone axes = straight lines)
    - spots: centroids of the spots of the slice (as its .cor file: intensity >= min_fraction of the brightest slice
      of the spot), red circles
    - log / linear scale, contrast: max of the colour scale = percentile of the reconstructed pixels of the image
    The zoom (toolbar of the figure) is kept whatever the browsing (scan, depth, thickness), one zoom per view.
    Click on a spot (no zoom / pan mode of the toolbar): its index (clicked: (scan name, index in its rec)) and, if
    box_browser is set (daxmrec.BoxBrowser), its 3D view there.

    scans: rec.h5 files, as a dict {name: cfg (configuration of the quick daxm of the scan) or path of rec.h5 or of
        daxm.yaml}, a list of them or one (names: cfg['name'], or the dataset folder of the file); see also
        RecBrowser.from_folder(PROCESSED_DATA folder of a sample or of a grid)
    cache: nb of scans kept in memory. Attributes: name, ybeam, thickness, view (current), image (displayed array),
        spots (dict of slice_spots() of the current slice)"""

    VIEWS = ('detector', 'gnomonic')

    def __init__(self, scans, ybeam: Optional[float] = None, thickness: float = 2., view: str = 'detector',
                 scale: str = 'log', percentile: float = 99.5, show_spots: bool = True, min_fraction: float = 0.2,
                 cache: int = 8, cmap: str = 'gray_r', gnomonic_bins: int = 1000, figsize=(9, 8.5)):
        import h5py
        import matplotlib.pyplot as plt
        from collections import OrderedDict
        self.paths = OrderedDict()
        for name, item in self._items(scans):
            self.paths[name] = item
        if not self.paths:
            raise FileNotFoundError('no reconstruction (rec.h5) among the scans: reconstruct them first (STEP 3)')
        self.positions = {name: grid_position(name) for name in self.paths}
        self.grid = all(r is not None for r, _ in self.positions.values()) and len(self.paths) > 1
        lows, highs, steps = [], [], []
        for path in self.paths.values():
            with h5py.File(path, 'r') as f:
                yb = f['ybeam'][()]
            lows.append(yb[0]); highs.append(yb[-1]); steps.append(np.median(np.diff(yb)) if len(yb) > 1 else 1.)
        self.ystep = float(np.median(steps))
        self.yrange = (float(min(lows)), float(max(highs)))
        self.ybeam = float(ybeam) if ybeam is not None else float(np.clip(0., *self.yrange))
        self.thickness, self.view, self.scale, self.percentile = float(thickness), view, scale, float(percentile)
        self.show_spots, self.min_fraction, self.cache_size = show_spots, float(min_fraction), int(cache)
        self.gnomonic_bins = int(gnomonic_bins)
        self._cache = OrderedDict()
        self.name = next(iter(self.paths))
        self.limits = {}
        self.image, self.spots = None, None
        first = self._get(self.name)
        from LaueTools import dict_LaueTools as DictLT
        self.framedim = DictLT.dict_CCD[first['rec']['scan']['CCDLabel']][0]
        self._gnomonic_grid(first)
        interactive = self._interactive()
        with plt.ioff() if interactive else contextlib.nullcontext():
            self.fig, self.ax = plt.subplots(figsize=figsize, layout='constrained')
        self.im = self.ax.imshow(np.zeros(self.framedim, np.float32), cmap=cmap, origin='upper', interpolation='nearest',
                                 extent=self._extent('detector'))
        self.sc = self.ax.scatter([], [], s=60, facecolors='none', edgecolors='tab:red', lw=0.7)
        self.ax.set_autoscale_on(False)
        self.cbar = self.fig.colorbar(self.im, ax=self.ax, shrink=0.8)
        self.box_browser, self.clicked = None, None
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self._apply_view(view, save=False)
        try:
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError:
            self.update()
            print('ipywidgets not installed: .show(name, ybeam, thickness, view)')
            return
        self.w = {}
        if self.grid:
            rows = sorted({r for r, _ in self.positions.values()})
            cols = sorted({c for _, c in self.positions.values()})
            r0, c0 = self.positions[self.name]
            self.w['row'] = widgets.IntSlider(value=r0, min=rows[0], max=rows[-1], description='row',
                                              continuous_update=False)
            self.w['col'] = widgets.IntSlider(value=c0, min=cols[0], max=cols[-1], description='column',
                                              continuous_update=False)
            scan_widgets = [self.w['row'], self.w['col']]
        else:
            self.w['scan'] = widgets.Dropdown(options=list(self.paths), value=self.name, description='scan',
                                              layout=widgets.Layout(width='45%'))
            scan_widgets = [self.w['scan']]
        self.w['ybeam'] = widgets.FloatSlider(value=self.ybeam, min=self.yrange[0], max=self.yrange[1], step=self.ystep,
                                              description='ybeam (µm)', continuous_update=False, readout_format='.1f',
                                              layout=widgets.Layout(width='55%'), style={'description_width': 'initial'})
        self.w['thickness'] = widgets.BoundedFloatText(value=self.thickness, min=self.ystep, max=500., step=self.ystep,
                                                       description='thickness (µm)', layout=widgets.Layout(width='190px'),
                                                       style={'description_width': 'initial'})
        self.w['view'] = widgets.ToggleButtons(options=list(self.VIEWS), value=self.view)
        self.w['scale'] = widgets.ToggleButtons(options=['log', 'linear'], value=self.scale)
        self.w['percentile'] = widgets.FloatSlider(value=self.percentile, min=90., max=100., step=0.1,
                                                   description='contrast (percentile)', continuous_update=False,
                                                   style={'description_width': 'initial'})
        self.w['spots'] = widgets.Checkbox(value=self.show_spots, description='spots of the slice', indent=False)
        self.info = widgets.HTML()
        for key, widget in self.w.items():
            widget.observe(lambda change, key=key: self._on_change(key, change['new']), names='value')
        if isinstance(self.fig.canvas, widgets.DOMWidget):   # %matplotlib widget: toolbar zoom kept while browsing
            self.fig.canvas.header_visible = False
            self.out = None
            figure = self.fig.canvas
        else:   # static backend: the figure is drawn again in an output area
            self.out = figure = widgets.Output()
        display(widgets.VBox([widgets.HBox(scan_widgets + [self.info]),
                              widgets.HBox([self.w['ybeam'], self.w['thickness']]),
                              widgets.HBox([self.w['view'], self.w['scale']]),
                              widgets.HBox([self.w['percentile'], self.w['spots']]),
                              figure]))
        self.update()

    # --- scans and data
    @staticmethod
    def _items(scans):
        if isinstance(scans, (str, Path, dict)) and not isinstance(scans, dict):
            scans = [scans]
        elif isinstance(scans, dict) and 'output' in scans and 'name' in scans:   # one configuration
            scans = [scans]
        pairs = scans.items() if isinstance(scans, dict) else [(None, item) for item in scans]
        for name, item in pairs:
            if isinstance(item, dict):
                path, name = rec_files(item)['rec'], name or item.get('name')
            elif str(item).endswith(('.yaml', '.yml')):
                cfg = load_config(item)
                path, name = rec_files(cfg)['rec'], name or cfg.get('name')
            else:
                path = str(item)
                name = name or Path(path).parents[3].name if len(Path(path).parents) > 3 else Path(path).stem
            if os.path.exists(path):
                yield str(name), str(path)

    @classmethod
    def from_folder(cls, folder: Union[str, Path], contains: str = '', **kwargs) -> 'RecBrowser':
        """browser of all the reconstructions (<dataset>/scan*/daxm/reconstruction/rec.h5) under folder (PROCESSED_DATA
        folder of a sample, e.g. of a grid of wire scans), dataset names with all the words of contains"""
        words = contains.split()
        items = {}
        for path in sorted(Path(folder).glob(f'**/daxm/{REC_SUBFOLDER}/rec.h5')):
            name = path.parents[3].name
            if all(w in name for w in words):
                items[name if name not in items else f'{name}/{path.parents[2].name}'] = str(path)
        return cls(items, **kwargs)

    def _get(self, name: str) -> dict:
        """reconstruction of scan name (cache): rec, cumulated intensities along the beam, brightest bin of each spot"""
        from LaueTools.Daxm import daxmrec as DR
        if name in self._cache:
            self._cache.move_to_end(name)
            return self._cache[name]
        rec = DR.load_rec(self.paths[name])
        cumulated = np.zeros((rec['rec'].shape[0], rec['rec'].shape[1] + 1), dtype=np.float32)
        np.cumsum(rec['rec'], axis=1, out=cumulated[:, 1:])
        item = {'rec': rec, 'cumulated': cumulated, 'best': DR.spot_profiles(rec).max(axis=1),
                'geometry': DR.geometry_of_rec(rec)}
        rec['rec'] = None   # the cumulated intensities are enough
        self._cache[name] = item
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return item

    def _gnomonic_grid(self, item: dict):
        """extent and shape of the gnomonic image: projection of the border of the detector, bins of about one pixel"""
        from LaueTools.Daxm import daxmrec as DR
        h, w = self.framedim
        t = np.linspace(0, 1, 60)
        bx = np.concatenate((t * (w - 1), np.full(60, w - 1.), (1 - t) * (w - 1), np.zeros(60)))
        by = np.concatenate((np.zeros(60), t * (h - 1), np.full(60, h - 1.), (1 - t) * (h - 1)))
        gx, gy = DR.gnomonic_coordinates(item['rec'], 0., bx, by, item['geometry'])
        cx, cy = DR.gnomonic_coordinates(item['rec'], 0., np.array([w / 2, w / 2 + 1.]), np.array([h / 2, h / 2]),
                                         item['geometry'])
        size = max(float(np.hypot(np.diff(cx), np.diff(cy))[0]), 1e-6)   # one pixel at the center of the detector
        margin = 0.02 * max(np.ptp(gx), np.ptp(gy))
        self.gnomonic_extent = (gx.min() - margin, gx.max() + margin, gy.min() - margin, gy.max() + margin)
        nc = int(min(self.gnomonic_bins, max(100, np.ptp(gx) / size)))
        nr = int(min(self.gnomonic_bins, max(100, np.ptp(gy) / size)))
        self.gnomonic_shape = (nr, nc)

    def _extent(self, view: str):
        if view == 'detector':
            return (-0.5, self.framedim[1] - 0.5, self.framedim[0] - 0.5, -0.5)
        x0, x1, y0, y1 = self.gnomonic_extent
        return (x0, x1, y0, y1)

    # --- display
    @staticmethod
    def _interactive() -> bool:
        import matplotlib
        return 'ipympl' in matplotlib.get_backend() or 'widget' in matplotlib.get_backend().lower()

    def _apply_view(self, view: str, save: bool = True):
        if save and self.view in self.VIEWS and self.image is not None:
            self.limits[self.view] = (self.ax.get_xlim(), self.ax.get_ylim())
        self.view = view
        self.im.set_extent(self._extent(view))
        xlim, ylim = self.limits.get(view, (None, None))
        e = self._extent(view)
        self.ax.set_xlim(xlim or (e[0], e[1]))
        self.ax.set_ylim(ylim or (e[2], e[3]))
        self.ax.set_xlabel('X (pixel)' if view == 'detector' else 'gnomonic X')
        self.ax.set_ylabel('Y (pixel)' if view == 'detector' else 'gnomonic Y')
        self.ax.set_aspect('equal')

    def _on_change(self, key: str, value):
        try:
            if key in ('row', 'col'):
                position = (self.w['row'].value, self.w['col'].value)
                self.name = next((n for n, p in self.positions.items() if p == position), None)
            elif key == 'scan':
                self.name = value
            elif key == 'ybeam':
                self.ybeam = float(value)
            elif key == 'thickness':
                self.thickness = float(value)
            elif key == 'view':
                self._apply_view(value)
            elif key == 'scale':
                self.scale = value
            elif key == 'percentile':
                self.percentile = float(value)
            elif key == 'spots':
                self.show_spots = bool(value)
            self.update()
        except Exception as exc:   # errors of widget callbacks are not shown in the notebook otherwise
            self.info.value = f'<span style="color:red">{type(exc).__name__}: {exc}</span>'

    def show(self, name: Optional[str] = None, ybeam: Optional[float] = None, thickness: Optional[float] = None,
             view: Optional[str] = None):
        """display scan name, slice centered at ybeam (µm) of thickness (µm), view 'detector' or 'gnomonic'"""
        if name is not None:
            self.name = name
        self.ybeam = self.ybeam if ybeam is None else float(ybeam)
        self.thickness = self.thickness if thickness is None else float(thickness)
        if view is not None and view != self.view:
            self._apply_view(view)
        self.update()
        return self.fig

    def _on_click(self, event):
        toolbar = getattr(self.fig.canvas, 'toolbar', None)
        if event.inaxes is not self.ax or event.button != 1 or self.name is None or \
                (toolbar is not None and getattr(toolbar, 'mode', '')):
            return
        try:
            from LaueTools.Daxm import daxmrec as DR
            item = self._get(self.name)
            rec = item['rec']
            if self.view == 'detector':
                x, y = rec['xy'][:, 0], rec['xy'][:, 1]
                scale = 1.
            else:
                x, y = DR.gnomonic_coordinates(rec, self.ybeam, rec['xy'][:, 0], rec['xy'][:, 1], item['geometry'])
                scale = (self.gnomonic_extent[1] - self.gnomonic_extent[0]) / self.gnomonic_shape[1]
            distance = np.hypot(x - event.xdata, y - event.ydata) / scale
            k = int(np.argmin(distance))
            if distance[k] > 30:
                return
            self.clicked = (self.name, k)
            text = (f"clicked: spot {k} of {self.name} (quick daxm spot {int(rec['spot'][k])}, X {rec['xy'][k, 0]:.1f}, "
                    f"Y {rec['xy'][k, 1]:.1f})")
            if self.box_browser is not None:
                self.box_browser.set_rec(self.paths[self.name], redraw=False)
                self.box_browser.set_spot(k)
                text += ': shown in the box browser'
            if hasattr(self, 'info'):
                self.info.value = text
        except Exception as exc:
            if hasattr(self, 'info'):
                self.info.value = f'<span style="color:red">{type(exc).__name__}: {exc}</span>'

    def slice_values(self, item: dict) -> np.ndarray:
        """intensity of each reconstructed pixel in the slice ybeam +- thickness / 2"""
        yb = item['rec']['ybeam']
        sel = np.flatnonzero((yb >= self.ybeam - 0.5 * self.thickness - 1e-9) &
                             (yb <= self.ybeam + 0.5 * self.thickness + 1e-9))
        if not len(sel):
            return np.zeros(item['cumulated'].shape[0], dtype=np.float32), 0
        return item['cumulated'][:, sel[-1] + 1] - item['cumulated'][:, sel[0]], len(sel)

    def update(self):
        """show the reconstruction of the scan at the row and column chosen in the widgets (image and spots)"""
        from LaueTools.Daxm import daxmrec as DR
        if self.name is None:   # no scan at this place of the grid
            self.image = np.zeros(self.im.get_array().shape, np.float32)
            self.im.set_data(self.image)
            self.sc.set_offsets(np.zeros((0, 2)))
            self.ax.set_title(f'no reconstruction at row {self.w["row"].value}, column {self.w["col"].value}',
                              fontsize=9)
            self._draw()
            return
        item = self._get(self.name)
        rec = item['rec']
        values, nb_bins = self.slice_values(item)
        if self.view == 'detector':
            image = DR.slice_image(rec, values, self.framedim)
        else:
            gx, gy = DR.gnomonic_coordinates(rec, self.ybeam, geometry=item['geometry'])
            image = DR.gnomonic_image(gx, gy, values, self.gnomonic_extent, self.gnomonic_shape)[::-1]
        self.image = image
        shown = np.log10(1. + np.maximum(image, 0.)) if self.scale == 'log' else image
        positive = shown[shown > 0]
        vmax = float(np.percentile(positive, self.percentile)) if len(positive) else 1.
        self.im.set_data(shown)
        self.im.set_clim(0., max(vmax, 1e-6))
        self.cbar.set_label('log10(1 + intensity)' if self.scale == 'log' else 'intensity')
        self.spots = None
        offsets = np.zeros((0, 2))
        if self.show_spots and nb_bins:
            total = DR._per_spot(rec, values)
            keep = (total > 0) & (total >= self.min_fraction * item['best'] * nb_bins)
            x = DR._per_spot(rec, values * rec['pixels'][:, 0])[keep] / total[keep]
            y = DR._per_spot(rec, values * rec['pixels'][:, 1])[keep] / total[keep]
            self.spots = {'index': np.flatnonzero(keep), 'X': x, 'Y': y, 'intensity': total[keep]}
            if self.view == 'detector':
                offsets = np.column_stack((x, y))
            elif len(x):
                offsets = np.column_stack(DR.gnomonic_coordinates(rec, self.ybeam, x, y, item['geometry']))
        self.sc.set_offsets(offsets)
        row, col = self.positions.get(self.name, (None, None))
        where = f' (row {row}, column {col})' if row is not None else ''
        depth = float(item['geometry'].depth(self.ybeam))
        nb_spots = 0 if self.spots is None else len(self.spots['X'])
        self.ax.set_title(f'{self.name}{where}: ybeam {self.ybeam - 0.5 * self.thickness:.1f} to '
                          f'{self.ybeam + 0.5 * self.thickness:.1f} µm (depth {depth:.1f} µm)'
                          + (f', {nb_spots} spots' if self.show_spots else '')
                          + ('' if nb_bins else ': outside the reconstruction'), fontsize=9)
        if hasattr(self, 'info'):
            yb = rec['ybeam']
            self.info.value = (f"{len(rec['spot'])} spots, ybeam {yb[0]:.0f} to {yb[-1]:.0f} µm, "
                               f"boxes {rec['params'].get('boxsize')}")
        self._draw()

    def _draw(self):
        if getattr(self, 'out', None) is None:
            self.fig.canvas.draw_idle()
            return
        from IPython.display import display, clear_output
        with self.out:
            clear_output(wait=True)
            display(self.fig)


def main(argv=None):
    """command line: python -m LaueTools.daxm_workflow {quickdaxm or reconstruction} CONFIG [--resource ...]
    [--ncpus ...]: run a DAXM workflow described in a YAML configuration file"""
    parser = argparse.ArgumentParser(prog='python -m LaueTools.daxm_workflow',
                                     description='DAXM workflows described in a YAML configuration file')
    parser.add_argument('workflow', choices=['quickdaxm', 'reconstruction'])
    parser.add_argument('config', help='daxm YAML configuration file')
    parser.add_argument('--resource', default='kernel',
                        help="'kernel' (this process, default), 'local' (background) or SLURM resource (magnifix ...)")
    parser.add_argument('--ncpus', type=int, default=None)
    parser.add_argument('--redo', action='store_true', help='compute again existing results')
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.workflow == 'quickdaxm':
        results = run_quickdaxm(cfg, args.resource, args.ncpus, redo=args.redo)
        write_quickdaxm_files(cfg, results)
    elif args.workflow == 'reconstruction':   # default parameters (daxmrec.DEFAULT_PARAMS) and slices
        print(run_reconstructions([args.config], resource=args.resource, nb_cpus=args.ncpus, redo=args.redo))


if __name__ == '__main__':
    main()
