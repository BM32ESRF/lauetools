# -*- coding: utf-8 -*-
"""
Training job of a hkl classifier model for one material and one detector geometry: hkl class table,
simulated training + validation data (HDF5, temporary), training. Launched by library.start_training() (GUI
classical indexation board, "model..." button) in a detached process:

    python -m LaueTools.hklclassifier.build_model <models folder>/<name>_info.json

The _info.json (see library.py) gives the material, the geometry and the parameters; the job writes in it its
state ('simulating', 'training', 'done', 'failed', 'stopped'), the current epoch and the validation metrics.
The checkpoint <name>_hklnet.pt is written after each epoch. SIGTERM stops the job (the last checkpoint is kept).
The training data are deleted at the end unless params['keep_data'].
"""
import os
import shutil
import signal
import sys
import tempfile
import time
import traceback

from . import library as LIB


class Stopped(Exception):
    pass


_MAIN_PID = None


def _on_sigterm(signum, frame):
    if os.getpid() != _MAIN_PID:    # simulation worker (forked): quit at once, the job cleans up
        os._exit(1)
    raise Stopped('stopped by the user (signal %d)' % signum)


def run(infofile: str):
    info = LIB.read_json(infofile)
    if info is None:
        raise SystemExit('cannot read %s' % infofile)

    def update(**kw):
        cur = LIB.read_json(infofile) or info
        cur.update(kw)
        LIB.write_json(infofile, cur)
        info.update(cur)

    global _MAIN_PID
    main_pid = _MAIN_PID = os.getpid()
    signal.signal(signal.SIGTERM, _on_sigterm)
    p = info['params']
    name = info['name']
    paths = LIB.model_paths(name, os.path.dirname(os.path.abspath(infofile)))
    update(state='simulating', pid=main_pid, started=time.strftime('%Y-%m-%d %H:%M:%S'), host=os.uname().nodename)
    datadir = None
    try:
        from LaueTools import dict_LaueTools as DictLT
        from .neighbourhood import DetectorGeometry, NeighbourhoodConfig
        from .simulation import SimulationConfig, DetectionConfig, build_families, generate_dataset

        # materials of the GUI (maybe not in the default dict_Materials): inherited by the forked workers
        for mdef in (info['material_def'], info.get('clutter_def')):
            if mdef:
                DictLT.dict_Materials[mdef[0]] = [mdef[0], [float(v) for v in mdef[1]], mdef[2]]
        g = info['geometry']
        geometry = DetectorGeometry(calib=[float(v) for v in g['calib']], ccdlabel=g.get('ccdlabel'),
                                    pixelsize=g.get('pixelsize'),
                                    framedim=tuple(int(v) for v in g['framedim']) if g.get('framedim') else None,
                                    kf_direction=g.get('kf_direction', 'Z>0'))
        update(geometry=geometry.to_dict())
        print('detector %s: framedim %s, pixelsize %s mm, calib %s' % (geometry.ccdlabel, geometry.framedim,
                                                                      geometry.pixelsize, geometry.calib), flush=True)
        clutter = p.get('clutter_material') or None
        scfg = SimulationConfig(key_material=info['material'], n_grains=tuple(p['grains']), emin=tuple(p['emin']),
                                emax=tuple(p['emax']), max_queries=int(p.get('max_queries', 256)),
                                clutter_material=clutter,
                                clutter_grains=tuple(p.get('clutter_grains', (0, 0))) if clutter else (0, 0),
                                lattice_range=p.get('lattice_range') or None,
                                detection=DetectionConfig())
        scfg.dropout = (0., 0.1)
        ncfg = NeighbourhoodConfig(rho_max=16., k_max=int(p['k_max']), min_visible=float(p['min_visible']))
        workers = int(p.get('workers') or max(1, min(64, (os.cpu_count() or 2) - 2)))

        t0 = time.time()
        families, cov = build_families(scfg, geometry, int(p.get('family_patterns', 3000)),
                                       float(p.get('coverage', 0.97)), int(p.get('max_classes', 400)),
                                       p.get('laue_group'))
        families.save(paths['families'])
        print('%d hkl classes (%s) covering %.1f %% of the spots, %.0f s' % (families.n_classes, families.laue_group,
                                                                         100 * cov, time.time() - t0), flush=True)
        update(laue_group=families.laue_group, n_classes=families.n_classes)

        datadir = tempfile.mkdtemp(prefix=name + '_data_', dir=info.get('data_dir') or LIB.default_data_dir())
        update(data_path=datadir)
        trainh5, valh5 = os.path.join(datadir, 'train.h5'), os.path.join(datadir, 'val.h5')
        print('simulation of %d training patterns (%d workers) -> %s' % (p['npatterns'], workers, trainh5), flush=True)
        n = generate_dataset(trainh5, int(p['npatterns']), scfg, ncfg, geometry, families, workers, seed=1)
        print('%d training samples' % n, flush=True)
        nv = generate_dataset(valh5, int(p.get('nval', 500)), scfg, ncfg, geometry, families, workers, seed=7)
        print('%d validation samples, simulation %.0f s' % (nv, time.time() - t0), flush=True)

        update(state='training', n_samples=n)
        import torch
        from . import train as TR
        save0 = TR.save_checkpoint

        def save_checkpoint(filename, model, fam, meta, history):
            save0(filename, model, fam, meta, history)
            update(epoch=len(history), metrics=history[-1])

        TR.save_checkpoint = save_checkpoint
        try:
            TR.train(trainh5, paths['file'], valh5, epochs=int(p['epochs']))
        except torch.cuda.OutOfMemoryError:
            print('GPU memory too small for the dataset: data kept on CPU (slower)', flush=True)
            torch.cuda.empty_cache()
            TR.train(trainh5, paths['file'], valh5, epochs=int(p['epochs']), data_on_device=False)
        update(state='done', finished=time.strftime('%Y-%m-%d %H:%M:%S'))
        print('model written: %s' % paths['file'], flush=True)
    except Stopped as err:
        if os.getpid() != main_pid:     # simulation worker
            raise SystemExit(1)
        print(err, flush=True)
        update(state='stopped', finished=time.strftime('%Y-%m-%d %H:%M:%S'), error=str(err))
    except BaseException as err:        # noqa: BLE001  report any failure in the info file
        if os.getpid() != main_pid:
            raise
        traceback.print_exc()
        update(state='failed', finished=time.strftime('%Y-%m-%d %H:%M:%S'), error='%s: %s' % (type(err).__name__, err))
    finally:
        if os.getpid() == main_pid and datadir and not p.get('keep_data'):
            shutil.rmtree(datadir, ignore_errors=True)
            print('training data deleted: %s' % datadir, flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit(__doc__)
    run(argv[0])


if __name__ == '__main__':
    main()
