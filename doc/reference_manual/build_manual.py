#!/usr/bin/env python
"""Build the LaueTools reference manual: markdown chapters + tables extracted from the source -> HTML and PDF.
   python doc/reference_manual/build_manual.py          (needs mistune 3, matplotlib, nbformat, graphviz, LibreOffice)
PDF: flat OpenDocument text, table of contents and alphabetical index updated by LibreOffice (make_pdf.py, system python)."""
import ast, base64, hashlib, html, json, re, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mistune
import extract as X
import flowcharts as FC
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
FIG = HERE / 'figures'
OUT = HERE / 'output'
OUT.mkdir(exist_ok=True); (FIG / 'eq').mkdir(exist_ok=True)
TITLE = 'LaueTools 3.3.0 — Reference Manual'
SUB = 'Indexing, grain segmentation, strain refinement and depth-resolved analysis of Laue microdiffraction data: concepts, modules, notebooks, workflows and decision parameters'
PROBLEMS = []
KEYROWS = set()
GENERATED = ('Map of the modules', 'Map of the notebooks', 'Configuration parameters and where they are used', 'Decision parameters of the functions', 'Settings of the notebooks', 'Catalogue of functions', 'Provenance of the features')


def cell(t):
    return str(t).replace('|', '\\|').replace('\n', ' ').strip()


def table(head, rows):
    return '\n| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head) + '\n' + '\n'.join('| ' + ' | '.join(cell(c) for c in r) + ' |' for r in rows) + '\n'


def code(t):
    t = str(t).replace('`', "'")
    return f'`{t}`' if t else ''


# ---------------------------------------------------------------- generated chapters
def layer_of(rel):
    if rel.startswith('GUI/') or 'GUI' in rel or rel in ('show2DmapGUI.py', 'LaueToolsGUI.py'):
        return 'Graphical interfaces'
    if rel.startswith('Daxm/gui'):
        return 'DAXM graphical interface (legacy)'
    if rel.startswith('Daxm'):
        return 'DAXM'
    if rel.startswith('FileSeries'):
        return 'FileSeries (legacy batch)'
    if rel.startswith('hklclassifier') or rel.startswith('lauenngpu') or rel in ('matchingrate_gpu.py', 'lmeds_gpu.py'):
        return 'Learning and GPU'
    if rel.startswith('scripts'):
        return 'Scripts and workflow launchers'
    b = {'peaksearch_batch.py', 'indexing_batch.py', 'indexing_sequence.py', 'indexing_neighbours.py', 'indexing_pairs_refine.py', 'indexing_benchmark.py',
         'cluster_strain_refinement.py', 'map_workflow.py', 'daxm_workflow.py', 'reports.py', 'notebook_export.py', 'hardware_benchmark.py', 'pairs_refine_report.py'}
    if rel in b:
        return 'Batch and workflow layer'
    a = {'orientationclustering.py', 'ipfmap.py', 'grain_stacking.py', 'grainimaging.py', 'spot_selection.py', 'spot_screening.py', 'unknowncell.py', 'unknowncell_gui.py',
         'spotintensity.py', 'spotshape_rotations.py', 'spotsproposal.py', 'fitfilereader.py', 'unknowncell_cor.py', 'unknowncell_score.py',
         'multigrain.py', 'multigrain_sim.py', 'multigrain_gui.py', 'compound_intensity.py', 'twin_depth.py', 'LaueDataResultsPlots.py', 'unitcellview.py', 'graingraph.py'}
    if rel in a:
        return 'Analysis layer'
    c = {'lauecore.py', 'LaueGeometry.py', 'CrystalParameters.py', 'indexingAnglesLUT.py', 'indexingSpotsSet.py', 'matchingrate.py', 'FitOrient.py', 'findorient.py',
         'indexingImageMatching.py', 'dict_LaueTools.py', 'generaltools.py'}
    if rel in c:
        return 'Core'
    if re.search(r'IO|read|image|log|hdf5|bliss|tifffile', rel, re.I):
        return 'Input, output, images'
    return 'Other modules'


def gen_modules():
    groups = {}
    for rel, purpose, loc, nf in X.module_rows():
        if rel.endswith('__init__.py') and loc < 40:
            continue
        if purpose.startswith('(no module') :
            names = [x.name for x in X.BYNAME[rel][2].body if isinstance(x, (ast.FunctionDef, ast.ClassDef))][:5]
            purpose = 'defines ' + ', '.join(names) if names else '(script or data; no description in the source)'
        groups.setdefault(layer_of(rel), []).append((code(rel), purpose, loc, nf))
    order = ['Batch and workflow layer', 'Analysis layer', 'Learning and GPU', 'DAXM', 'Core', 'Input, output, images', 'Graphical interfaces', 'FileSeries (legacy batch)',
             'Scripts and workflow launchers', 'DAXM graphical interface (legacy)', 'Other modules']
    n = sum(len(v) for v in groups.values())
    t = f'# Map of the modules\n\n{n} Python modules of the package, by layer. *Lines* is the size of the file, *defs* the number of functions and classes at the top level. The description is the first sentence of the module documentation, or the list of its first definitions when there is none. Vendored third-party code is left out.\n'
    for g in order:
        if g in groups:
            t += f'\n## {g}\n' + table(['Module', 'Purpose', 'Lines', 'Defs'], groups[g])
    # dependencies
    key = [r for r in X.BYNAME if layer_of(r) in ('Batch and workflow layer', 'Analysis layer', 'Learning and GPU') or r in ('Daxm/quickdaxm.py', 'Daxm/daxmrec.py', 'Daxm/grains3d.py', 'Daxm/spotclusters.py', 'Daxm/intensity_depth.py', 'Daxm/coresampling.py', 'Daxm/pillarbrowsers.py')]
    stems = {r[:-3].replace('/', '.'): r for r in X.BYNAME}
    rows = []
    for r in sorted(key):
        used = sorted({stems[i] for i in X.imports(X.BYNAME[r][2]) if i in stems and stems[i] != r})
        by = sorted(q for q in X.BYNAME if q != r and (r[:-3].replace('/', '.') in X.imports(X.BYNAME[q][2])))
        rows.append((code(r), ', '.join(u[:-3] for u in used[:14]), ', '.join(u[:-3] for u in by[:10])))
    t += '\n## Who uses whom\n\nImports between modules, read in the source (absolute imports, lazy ones included; relative imports of the legacy modules are not resolved).\n' + table(['Module', 'Imports', 'Imported by'], rows)
    return t


NB_PURPOSE = {
 'laue_maps_quickstart.ipynb': ('From the scans of an experiment to orientation and grain maps in one notebook', 'RAW_DATA, .det', '.cor, .fit, maps, refined grains'),
 'peaksearch_map.ipynb': ('Peak search of a map', 'images, .det, .psp', '.dat, .cor, indexing configuration'),
 '01_index_refine.ipynb': ('Indexing and strain refinement of one material', '.cor', '.fit, allresults pickle'),
 '01b_index_refine_substrate.ipynb': ('Substrate, then film', '.cor, reference image', 'one .fit folder per step'),
 '01c_index_refine_multimaterials.ipynb': ('Several phases, comparison of the three strategies', '.cor', 'one .fit folder per material, phase map'),
 '01d_index_refine_neighbours.ipynb': ('Indexing guided by the neighbours', '.cor', '.fit, validated seeds'),
 '02_postprocess_maps.ipynb': ('Quality, strain, lattice parameters, orientation maps', '.fit', 'maps, distributions'),
 '03_segmentation_grains.ipynb': ('Grains, KAM, GROD, boundaries, refinement of grains, completion', '.fit', 'clusters, completed grains'),
 '04_grains_depth_stacking.ipynb': ('Depth metrics and 3D stacking of the grains of a 2D map', 'completed or refined grains', 'depths, Stacking3D'),
 'x10_hardware_benchmark_pairs_refine.ipynb': ('Benchmark of indexing and stage 2 on cluster nodes', 'map configuration, models', 'times, tables'),
 'x10b_hardware_benchmark_stage2_cr_screening.ipynb': ('Benchmark of stage 2 with a stricter screening', 'results of 10', 'times, tables'),
 'x11_rerun_stage2_maps.ipynb': ('Stage 2 repeated on a series of maps in new folders', '.fit, .cor', 'refined .fit, times per map'),
 'x12_unknown_cell_four_spots.ipynb': ('Interactive test of the four-spot method', 'simulated pattern', 'cell, UB, B0'),
 'mosaic_grainimaging.ipynb': ('Mosaics, grain imaging and grains without indexing', 'images or peak lists', 'ROI maps, purged .cor'),
 '1_wires_calibration.ipynb': ('Wires calibration', 'wire scan, .det', '.calib'),
 '2_quick_daxm.ipynb': ('Quick DAXM of one wire scan', 'wire scan, .calib, .det', 'quickdaxm.h5, .cor per slice'),
 '3_quick_daxm_grid.ipynb': ('Grid of wire scans: layers, 3D grains, spot clusters', 'wire scans, .calib', 'grains3d.h5, statistics'),
 '4_daxm_reconstruction.ipynb': ('Depth reconstruction around the spots', 'quick DAXM results, images', 'rec.h5, slices, grains'),
 'laue_from_hkl_intensity.ipynb': ('Laue pattern from an intensity distribution I(h, k, l)', 'array of intensities', 'simulated pattern'),
 'slip_system_nn.ipynb': ('Slip system from the shape of spots, network trained on simulated streaks', 'simulated streaks', 'network, tests'),
 'rotation_axes_from_spot_shapes.ipynb': ('Rotation axes and slip systems from the shapes of spots', 'image, .fit', 'axes, densities')}
NBS = X.notebooks()


def gen_notebooks():
    t = '# Map of the notebooks\n\n:::fig f_notebooks\n\nNotebooks of `LaueTools/notebooks`. Personal working copies are left out. Each starts with a settings cell, listed in the appendix *Settings of the notebooks*.\n'
    rows = []
    for d, n, heads, st, mods in NBS:
        p = NB_PURPOSE.get(n, ('', '', ''))
        rows.append((code(f'{d}/{n[:-6]}'), *p))
    t += '\n## Purpose, input, output\n' + table(['Notebook', 'Purpose', 'Input', 'Output'], rows)
    t += '\n## Steps of each notebook\n'
    for d, n, heads, st, mods in NBS:
        t += f'\n### {d}/{n[:-6]}\n\nModules: ' + (', '.join(code(m) for m in mods) or 'none') + '.\n\n'
        hs = [h for h in heads if h[0] <= 2 and h[1].strip() not in ('SETTINGS', 'IMPORTS', 'Imports')]
        seen = []
        for lv, h in hs:
            h = re.sub(r'\[OPTION\]', '(option)', h)
            if h not in seen:
                seen.append(h)
                t += ('- ' if lv == 1 else '    - ') + h.replace('*', '') + '\n'
    return t


def gen_notebook_settings():
    t = '# Settings of the notebooks\n\nVariables of the settings cell of each notebook, with the comment of the source. Values of example paths and scan names were replaced by placeholders in braces. Settings common to the notebooks of a map are repeated: each cell is complete.\n'
    for d, n, heads, st, mods in NBS:
        if st:
            rows = [(code(a), code(b[:70]), c[:420]) for a, b, c in st]
            t += f'\n## {d}/{n[:-6]}\n' + table(['Setting', 'Value in the notebook', 'Meaning'], rows)
    return t


DESC = json.loads((HERE / 'parameter_effects.json').read_text())
CONFIGS = [
 ('Peak search', 'peaksearch_batch.py', 'DEFAULT_CONFIG', ['peaksearch_batch.py', 'readmccd.py', 'map_workflow.py']),
 ('Indexing and refinement', 'indexing_batch.py', 'DEFAULT_CONFIG', ['indexing_batch.py', 'indexingSpotsSet.py', 'indexing_sequence.py', 'indexing_neighbours.py', 'indexing_pairs_refine.py', 'map_workflow.py']),
 ('Neighbours (run: neighbours)', 'indexing_neighbours.py', 'DEFAULT_NEIGHBOURS', ['indexing_neighbours.py']),
 ('DAXM', 'daxm_workflow.py', 'DEFAULT_CONFIG', ['daxm_workflow.py', 'Daxm/quickdaxm.py']),
 ('Quick DAXM', 'Daxm/quickdaxm.py', 'DEFAULT_PARAMS', ['Daxm/quickdaxm.py', 'daxm_workflow.py']),
 ('Depth reconstruction', 'Daxm/daxmrec.py', 'DEFAULT_PARAMS', ['Daxm/daxmrec.py', 'daxm_workflow.py']),
 ('Screening of spots', 'spot_screening.py', 'DEFAULT_CRITERIA', ['spot_screening.py']),
]


def gen_params():
    t = '# Configuration parameters and where they are used\n\nEvery key of the default configurations, with its default, the comment of the source and the functions that read it (file, line and function in this version; the first ones when there are many; import and export of configurations are not counted). A dash means that the key is passed on as a group of arguments, or has no reader found by the script (checks and notebook code excluded).\n'
    n = 0
    for title, rel, var, rels in CONFIGS:
        t += f'\n## {title}\n\nSource: `{rel}`, `{var}`.\n'
        rows = []
        for path, dflt, com in X.dict_entries(rel, var):
            key = path[-1]
            use, nb = X.usage(key, rels)
            n += 1
            txt = com or DESC.get(key, '')
            rows.append((code(': '.join(path)), code(dflt[:48]), txt[:360].replace('*', '') or '—', ('; '.join(code(u) for u in use[:3]) + (f' (+{nb - 3})' if nb > 3 else '')) or '—'))
            KEYROWS.add(key)
        t += table(['Key', 'Default', 'Meaning', 'Read by'], rows)
    print(n, 'configuration keys')
    return t


FUNCS = [  # section, module, function
 ('Indexing', 'indexingSpotsSet.py', 'propose_spots_setA'), ('Indexing', 'spotsproposal.py', 'rank_spots_by_zones'), ('Indexing', 'spotsproposal.py', 'rank_spots_by_triplets'),
 ('Indexing', 'spotsproposal.py', 'rank_spots_by_neighbours'), ('Indexing', 'indexing_benchmark.py', 'pair_candidates'), ('Indexing', 'indexing_pairs_refine.py', 'index_map'),
 ('Indexing', 'hklclassifier/infer.py', 'HKLClassifier.predict'), ('Indexing', 'hklclassifier/infer.py', 'HKLClassifier.spots_set_A'), ('Indexing', 'hklclassifier/infer.py', 'HKLClassifier.index_pattern'),
 ('Indexing', 'unknowncell.py', 'index_unknown'), ('Indexing', 'unknowncell.py', 'choose_spots'), ('Indexing', 'unknowncell.py', 'conventional_cell'), ('Indexing', 'indexing_batch.py', 'refinement_ramp'),
 ('Segmentation', 'orientationclustering.py', 'analyze_ub_matrices'), ('Segmentation', 'orientationclustering.py', 'compute_kam'), ('Segmentation', 'orientationclustering.py', 'check_symmetry_equivalents'),
 ('Segmentation', 'cluster_strain_refinement.py', 'refine_clusters_map'), ('Segmentation', 'cluster_strain_refinement.py', 'reject_spots_refine_grains'), ('Segmentation', 'cluster_strain_refinement.py', 'write_refined_fitfiles'),
 ('Segmentation', 'spot_selection.py', 'lmeds_rejection'), ('Segmentation', 'spot_selection.py', 'reclassify_rejection'), ('Segmentation', 'spot_selection.py', 'loo_rejection'), ('Segmentation', 'spot_selection.py', 'select_spots'),
 ('Segmentation', 'indexing_batch.py', 'grain_refinement_tasks'), ('Segmentation', 'indexing_batch.py', 'spot_quality'), ('Segmentation', 'indexing_batch.py', 'grain_spots_selection'),
 ('Grain imaging and shapes', 'grainimaging.py', 'spot_classes'), ('Grain imaging and shapes', 'grainimaging.py', 'spot_grains'), ('Grain imaging and shapes', 'grainimaging.py', 'find_grains'),
 ('Grain imaging and shapes', 'grainimaging.py', 'write_purged_corfiles'), ('Grain imaging and shapes', 'spotshape_rotations.py', 'rotation_moments'),
 ('Completion and stacking', 'grain_stacking.py', 'complete_grains'), ('Completion and stacking', 'grain_stacking.py', 'load_map_grains'), ('Completion and stacking', 'grain_stacking.py', 'fit_spectral_depth'),
 ('Completion and stacking', 'grain_stacking.py', 'survival_depth'), ('Completion and stacking', 'grain_stacking.py', 'depth_metrics'), ('Completion and stacking', 'grain_stacking.py', 'fit_stacking'),
 ('Depth from intensities', 'Daxm/intensity_depth.py', 'harmonics'), ('Depth from intensities', 'Daxm/intensity_depth.py', 'missing_spots'), ('Depth from intensities', 'Daxm/intensity_depth.py', 'calibrate'),
 ('Depth from intensities', 'Daxm/intensity_depth.py', 'infer'), ('Depth from intensities', 'Daxm/intensity_depth.py', 'cross_validate'), ('Depth from intensities', 'Daxm/intensity_depth.py', 'self_calibrate'),
 ('Depth from intensities', 'Daxm/intensity_depth.py', 'map_patterns'), ('Depth from intensities', 'Daxm/intensity_depth.py', 'inferred_observations'), ('Depth from intensities', 'Daxm/intensity_depth.py', 'reconstruct'),
 ('DAXM', 'Daxm/quickdaxm.py', 'find_spots'), ('DAXM', 'Daxm/quickdaxm.py', 'map_rois'), ('DAXM', 'Daxm/quickdaxm.py', 'find_dips'), ('DAXM', 'Daxm/quickdaxm.py', 'wires_from_dips'),
 ('DAXM', 'Daxm/quickdaxm.py', 'wires_from_envelope'), ('DAXM', 'Daxm/quickdaxm.py', 'wires_from_fluo'), ('DAXM', 'Daxm/quickdaxm.py', 'wires_from_reference'), ('DAXM', 'Daxm/quickdaxm.py', 'depth_layers'),
 ('DAXM', 'Daxm/quickdaxm.py', 'wire_motion'), ('DAXM', 'Daxm/quickdaxm.py', 'write_depth_slices'),
 ('DAXM', 'Daxm/grains3d.py', 'clean_observations'), ('DAXM', 'Daxm/grains3d.py', 'segment_grains'), ('DAXM', 'Daxm/grains3d.py', 'voxelize'),
 ('DAXM', 'Daxm/spotclusters.py', 'grid_microstructure'), ('DAXM', 'Daxm/spotclusters.py', 'match_reflections'), ('DAXM', 'Daxm/spotclusters.py', 'cluster_reflections'), ('DAXM', 'Daxm/spotclusters.py', 'cluster_voxels'),
 ('DAXM', 'Daxm/daxmrec.py', 'spot_boxes'), ('DAXM', 'Daxm/daxmrec.py', 'write_depth_peaklists'), ('DAXM', 'Daxm/coresampling.py', 'cores_from_map'), ('DAXM', 'Daxm/coresampling.py', 'map_from_cores')]
NOISE = {'verbose', 'nb_cpus', 'ax', 'axes', 'figsize', 'progress', 'progress_callback', 'title', 'origin', 'cmap', 'redo', 'save', 'cache', 'dictmaterials', 'submit', 'slurm', 'plot_results', 'nb_threads', 'use_cache'}


def gen_funcparams():
    t = '# Decision parameters of the functions\n\nArguments with a default value of the functions that take decisions, in the order of the signature. Settings of display and of computing resources are left out. The location is the line of the definition in this version.\n'
    sec = None
    for s, rel, fn in FUNCS:
        f = X.function_node(rel, fn)
        if f is None:
            PROBLEMS.append(f'function not found {rel} {fn}')
            continue
        if s != sec:
            t += f'\n## {s}\n'
            sec = s
        d, line = X.defaults(rel, fn)
        doc = (ast.get_docstring(f) or '')
        rows = []
        for k, v in d.items():
            if k in NOISE:
                continue
            m = re.search(rf'(?<![\w]){re.escape(k)}(?:\s*,\s*\w+)*\s*(?:\([^)]*\))?:\s*(.+?)(?:(?:\n\s*(?::param |[a-z_]+:))|\n\n|;|$)', doc, re.S)
            base = fn.split('.')[-1]
            txt = DESC['_specific'].get(f'{base}.{k}') or (DESC.get(k) if k not in DESC['_risky'] else '') or (re.sub(r'\s+', ' ', X.scrub(m.group(1)))[:260] if m else '')
            rows.append((code(k), code(v[:50]), txt.replace('*', '') or '—'))
        if rows:
            summ = X.first_line(doc, 260)
            t += f'\n### {fn}()\n\n`{rel}`, line {line}. {summ}\n' + table(['Parameter', 'Default', 'Meaning'], rows)
    return t


DECISIONS = json.loads((HERE / 'decisions.json').read_text())


def gen_decisions():
    rows = []
    cfgkeys = {e[0][-1] for _, rel, var, _ in CONFIGS for e in X.dict_entries(rel, var)}
    for stage, what, par, rel, fn, effect in DECISIONS:
        f = X.function_node(rel, fn)
        if f is None:
            PROBLEMS.append(f'decision: {rel} {fn} not found')
            continue
        seg = ast.get_source_segment(X.BYNAME[rel][1], f)
        for p in re.findall(r'[^,]+', par):
            p = p.strip()
            if p not in cfgkeys and not re.search(rf'\b{re.escape(p)}\b', seg):
                PROBLEMS.append(f'decision parameter {p} not in {fn} of {rel} nor in a configuration')
        rows.append((stage, what, ', '.join(code(p.strip()) for p in par.split(',')), f'{code(rel)} line {f.lineno}, {code(fn + "()")}', effect))
    return table(['Stage', 'Decision', 'Parameters', 'Where', 'If badly set'], rows)


API = ['indexing_batch.py', 'indexing_sequence.py', 'indexing_neighbours.py', 'indexing_pairs_refine.py', 'indexing_benchmark.py', 'spotsproposal.py', 'matchingrate_gpu.py', 'unknowncell.py', 'spotintensity.py',
       'hklclassifier/infer.py', 'hklclassifier/proposal.py', 'hklclassifier/library.py', 'peaksearch_batch.py', 'orientationclustering.py', 'ipfmap.py', 'cluster_strain_refinement.py', 'spot_selection.py', 'lmeds_gpu.py', 'spot_screening.py',
       'grain_stacking.py', 'grainimaging.py', 'spotshape_rotations.py', 'map_workflow.py', 'reports.py', 'daxm_workflow.py', 'Daxm/quickdaxm.py', 'Daxm/daxmrec.py', 'Daxm/grains3d.py', 'Daxm/spotclusters.py', 'Daxm/intensity_depth.py',
       'Daxm/coresampling.py', 'Daxm/pillarbrowsers.py']


def gen_api():
    t = '# Catalogue of functions\n\nPublic functions and classes of the modules of the batch, analysis and depth layers, with the first sentence of their documentation. For the arguments, see the source or `help()`.\n'
    for rel in API:
        if rel not in X.BYNAME:
            PROBLEMS.append('API module missing ' + rel); continue
        tree = X.BYNAME[rel][2]
        rows = []

        def add(x, pre=''):
            d = X.first_line(ast.get_docstring(x) or '', 250)
            rows.append((code(pre + x.name + ('()' if isinstance(x, ast.FunctionDef) else ' (class)')), d or '—', x.lineno))
        for x in tree.body:
            if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and not x.name.startswith('_'):
                add(x)
                if isinstance(x, ast.ClassDef):
                    for y in x.body:
                        if isinstance(y, ast.FunctionDef) and not y.name.startswith('_') and ast.get_docstring(y):
                            add(y, x.name + '.')
        t += f'\n## {rel}\n' + table(['Name', 'Purpose', 'Line'], rows)
    return t


PROV = [('Batch indexing', ['indexing_batch.py', 'indexing_sequence.py', 'indexing_neighbours.py', 'map_workflow.py']), ('Set A providers', ['spotsproposal.py']),
        ('hkl classifier, LaueNN-GPU', ['hklclassifier/model.py', 'hklclassifier/neighbourhood.py', 'hklclassifier/simulation.py', 'hklclassifier/infer.py', 'lauenngpu/models.py']),
        ('Pairs, then refine', ['indexing_pairs_refine.py', 'indexing_benchmark.py']), ('GPU', ['matchingrate_gpu.py', 'lmeds_gpu.py']), ('Unknown cell', ['unknowncell.py', 'unknowncell_gui.py', 'unknowncell_cor.py', 'unknowncell_score.py', 'spotintensity.py']),
        ('Segmentation', ['orientationclustering.py']), ('Grain-cluster refinement', ['cluster_strain_refinement.py']), ('Several grains per pattern', ['multigrain.py', 'multigrain_sim.py', 'multigrain_gui.py']), ('Spot selection', ['spot_selection.py', 'spot_screening.py']),
        ('Grain completion and stacking', ['grain_stacking.py']), ('Grain imaging', ['grainimaging.py']), ('Spot shapes', ['spotshape_rotations.py']),
        ('Quick DAXM', ['Daxm/quickdaxm.py', 'daxm_workflow.py']), ('3D grains', ['Daxm/grains3d.py']), ('Spot clusters', ['Daxm/spotclusters.py']), ('Depth reconstruction', ['Daxm/daxmrec.py']),
        ('Depth from intensities', ['Daxm/intensity_depth.py', 'compound_intensity.py', 'twin_depth.py']), ('Core sampling, pillars', ['Daxm/coresampling.py', 'Daxm/pillarbrowsers.py']), ('Reports', ['reports.py'])]


def gen_prov():
    rows = []
    for feat, rels in PROV:
        for rel in rels:
            if rel not in X.BYNAME:
                PROBLEMS.append('provenance module missing ' + rel); continue
            a, last, dirty, mt = X.provenance(rel)
            rows.append((feat, code(rel), a or 'not in the repository', last or '—', 'untracked' if dirty == '??' else ('modified' if dirty.strip() else 'clean'), mt))
    n_unt = sum(r[4] == 'untracked' for r in rows)
    head = X.git('log', '-1', '--format=%h of %ad', '--date=short')
    return f'''# Provenance of the features

State of the working tree on {time.strftime('%d %B %Y')}, last commit {head}. *First commit* is the date the file entered the git history (with renames followed), *last commit* the last change recorded, *state* the state of the working tree, *file date* the modification date of the file on disk. A date in git is a date of the author's clock; a public, independent date is given by a release deposited in an archive.

Of the {len(rows)} modules of this table, **{n_unt} are not in the repository** (untracked): they have no public date yet.
''' + table(['Feature', 'Module', 'First commit', 'Last commit', 'State', 'File date'], rows)


# ---------------------------------------------------------------- user guide chapters
def guide():
    src = (HERE.parent / 'userguide' / 'LaueTools_UserGuide.md').read_text()
    parts = {m.group(1): m for m in re.finditer(r'^## (\d+)\. (.+?)$', src, re.M)}
    ids = sorted(parts, key=lambda k: parts[k].start())
    names = {k: re.sub(r'\*|`', '', parts[k].group(2)) for k in ids}
    ref = {'7': 'Graphical user interfaces', '8': 'Map of the notebooks', '9': 'Where decisions are taken', '2': 'Concepts', '3': 'Concepts', '4': 'Concepts', '5': 'Conventions', '6': 'the user guide', '14': 'Map of the modules',
           '10': 'Handling, reducing, analysing', '11': 'Evaluating the reliability', '12': 'Uncertainty and error bars', '13': 'Tips, troubleshooting and FAQ', '1': 'Introduction', '15': 'Glossary', '16': 'Index'}

    def get(k, title, newnum=None):
        i = ids.index(k)
        a = parts[k].end()
        b = parts[ids[i + 1]].start() if i + 1 < len(ids) else len(src)
        body = src[a:b]
        body = re.sub(r'\n# Part [^\n]*', '', body)
        body = re.sub(r'\n---\s*\n', '\n', body)
        body = re.sub(r'^### \d+\.\d+\s+', '## ', body, flags=re.M)
        body = re.sub(r'^#### ', '### ', body, flags=re.M)
        body = re.sub(r'\(§(\d+)[^)]*\)', lambda m: '(see *' + ref.get(m.group(1), 'the user guide') + '*)', body)
        body = re.sub(r'§(\d+)(\.\d+)?([–-]§?\d+(\.\d+)?)?', lambda m: '*' + ref.get(m.group(1), 'user guide') + '*', body)
        body = re.sub(r'```mermaid.*?```', ':::fig f_notebooks', body, flags=re.S)
        body = re.sub(r'!\[([^\]]*)\]\(figures/([^)]+)\)\n\n\*Figure [\d.]+ — ((?:.|\n)+?)\*\n', lambda m: f':::img {m.group(2)} {re.sub(chr(10), " ", m.group(3))}\n', body)
        body = re.sub(r'Figure \d+\.\d+', 'the figure', body)
        body = re.sub(r'\[([^\]]+)\]\((?!http)[^)]+\)', r'\1', body)
        return f'# {title}\n\n' + X.scrub_guide(body)
    X.scrub_guide = lambda b: re.sub(r'<sub>([^<]*)</sub>', r'_\1', re.sub(r'<sup>([^<]*)</sup>', r'^\1', b)).replace('<br>', ' ')
    return {'gui': get('7', 'Graphical user interfaces'), 'handling': get('10', 'Handling, reducing, analysing and visualising data'),
            'reliab': get('11', 'Evaluating the reliability of indexing and refinement'), 'uncert': get('12', 'Uncertainty and error bars of strain and lattice parameters'),
            'faq': get('13', 'Tips, troubleshooting and FAQ')}


# ---------------------------------------------------------------- assembly
def chapter(n):
    return (HERE / 'chapters' / f'{n}.md').read_text()


def assemble():
    g = guide()
    dec = chapter('90_decisions').replace('@@decisions@@', gen_decisions())
    parts = [('Part I — Foundations', [chapter('00_preface'), chapter('10_concepts'), chapter('11_conventions')]),
             ('Part II — Architecture: maps of modules and notebooks', [chapter('20_architecture'), gen_modules(), gen_notebooks()]),
             ('Part III — Peak search, indexing and refinement', [chapter(n) for n in ('30_peaksearch', '31_indexing', '32_setA', '33_hklclassifier', '34_pairs', '35_sequence_neighbours', '36_unknown', '37_matching_refinement', '38_cost_and_choice')]),
             ('Part IV — Post-processing, segmentation, grains', [chapter('40_post'), chapter('42_multigrain'), chapter('41_imaging_shape')]),
             ('Part V — Depth', [chapter('50_daxm'), chapter('51_intensity')]),
             ('Part VI — Practice', [chapter('60_running'), g['gui'], g['handling'], g['reliab'], g['uncert'], g['faq']]),
             ('Part VII — Parameters', [dec, gen_params(), gen_funcparams(), gen_notebook_settings()]),
             ('Part VIII — Reference', [gen_api(), gen_prov(), chapter('98_glossary')])]
    return parts


# ---------------------------------------------------------------- index terms
TERMS = json.loads((HERE / 'index_terms.json').read_text())
RX = [(t, re.compile(p, re.I if t[0].islower() and p == p.lower() else 0)) for t, p in TERMS]


def eq_image(tex):
    h = hashlib.md5(tex.encode()).hexdigest()[:10]
    png = FIG / 'eq' / f'{h}.png'
    if not png.exists():
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, '$' + tex.strip() + '$', fontsize=13, math_fontfamily='stix')
        fig.savefig(png, dpi=220, bbox_inches='tight', pad_inches=0.04)
        fig.savefig(png.with_suffix('.svg'), bbox_inches='tight', pad_inches=0.04)
        plt.close(fig)
    return png


MD = mistune.create_markdown(renderer=None, plugins=['table'])


def preprocess(md):
    """block directives -> placeholders kept as paragraphs"""
    md = re.sub(r'^\$\$(.+?)\$\$\s*$', lambda m: '\n@@EQ ' + base64.b64encode(m.group(1).encode()).decode() + '\n', md, flags=re.M)
    md = re.sub(r'^:::fig (\S+)\s*$', r'\n@@FIG \1\n', md, flags=re.M)
    md = re.sub(r'^:::img (\S+) (.+)$', lambda m: f'\n@@IMG {m.group(1)} ' + base64.b64encode(m.group(2).encode()).decode() + '\n', md, flags=re.M)
    return md


def plain(nodes):
    out = ''
    for n in nodes or []:
        out += n.get('raw', '') if n['type'] in ('text', 'codespan', 'inline_html') else plain(n.get('children')) if n.get('children') else (' ' if n['type'] in ('softbreak', 'linebreak') else n.get('raw', ''))
    return out


class Book:
    def __init__(self, parts):
        self.blocks = []   # (kind, data)
        self.num = [0, 0, 0]
        self.fig = 0
        for title, chaps in parts:
            self.blocks.append(('part', title))
            for md in chaps:
                for tok in MD(preprocess(md)):
                    self.token(tok)

    def token(self, t):
        k = t['type']
        if k == 'heading':
            lv = t['attrs']['level']
            lv = min(lv, 3)
            if lv == 1:
                self.num = [self.num[0] + 1, 0, 0]
            elif lv == 2:
                self.num = [self.num[0], self.num[1] + 1, 0]
            else:
                self.num[2] += 1
            n = '.'.join(str(x) for x in self.num[:lv])
            self.blocks.append(('h', (lv, n, plain(t['children']))))
        elif k == 'paragraph':
            p = plain(t['children'])
            if p.startswith('@@EQ '):
                self.blocks.append(('eq', base64.b64decode(p[5:]).decode()))
            elif p.startswith('@@FIG '):
                self.fig += 1
                self.blocks.append(('fig', (p[6:].strip(), self.fig, FC.FLOWS[p[6:].strip()][0])))
            elif p.startswith('@@IMG '):
                _, name, cap = p.split(' ', 2)
                self.fig += 1
                cap = re.sub(r'[*`]', '', base64.b64decode(cap).decode())
                self.blocks.append(('img', (name, self.fig, re.sub(r'_(\w+)', r'\1', cap))))
            else:
                self.blocks.append(('p', t['children']))
        elif k == 'block_code':
            self.blocks.append(('code', t['raw'].rstrip('\n')))
        elif k == 'list':
            self.blocks.append(('list', t))
        elif k == 'block_quote':
            self.blocks.append(('quote', t['children']))
        elif k == 'table':
            rows, head = [], []
            for c in t['children']:
                if c['type'] == 'table_head':
                    head = [x['children'] for x in c['children']]
                else:
                    rows += [[x['children'] for x in r['children']] for r in c['children']]
            self.blocks.append(('table', (head, rows)))
        elif k in ('blank_line', 'thematic_break', 'block_html'):
            if k == 'block_html' and t.get('raw', '').strip():
                self.blocks.append(('p', [{'type': 'text', 'raw': re.sub('<[^>]+>', '', t['raw'])}]))


ESC = html.escape


# ---------------------------------------------------------------- HTML
def h_inline(nodes):
    o = ''
    for n in nodes or []:
        k = n['type']
        if k == 'text':
            o += ESC(n['raw'])
        elif k == 'codespan':
            o += '<code>' + ESC(n['raw']) + '</code>'
        elif k == 'strong':
            o += '<strong>' + h_inline(n['children']) + '</strong>'
        elif k == 'emphasis':
            o += '<em>' + h_inline(n['children']) + '</em>'
        elif k == 'link':
            o += f'<a href="{ESC(n["attrs"]["url"])}">' + h_inline(n['children']) + '</a>'
        elif k in ('softbreak', 'linebreak'):
            o += ' '
        elif k == 'inline_html':
            o += ESC(n['raw'])
        else:
            o += h_inline(n.get('children'))
    return o


def h_list(t):
    tag = 'ol' if t['attrs'].get('ordered') else 'ul'
    o = f'<{tag}>'
    for it in t['children']:
        o += '<li>'
        for c in it['children']:
            o += h_list(c) if c['type'] == 'list' else (h_inline(c.get('children')) + ' ' if c['type'] in ('block_text', 'paragraph') else f'<pre>{ESC(c.get("raw", ""))}</pre>')
        o += '</li>'
    return o + f'</{tag}>'


def slug(n):
    return 's' + n.replace('.', '-')


def index_hits(book):
    """{term: [(section number, title)]}, first hit per level-2 section"""
    hits = {}
    cur = ('0', '')
    nopart = False
    for k, d in book.blocks:
        if k == 'h' and d[0] == 1:
            nopart = d[2] in GENERATED
        if nopart and k == 'h' and d[0] == 3 and d[2].endswith('()'):
            hits.setdefault(d[2] + ' (parameters)', []).append((d[1], d[2]))
        if nopart:
            if k == 'table' and d[0] and plain(d[0][0]) == 'Key':
                for r in d[1]:
                    hits.setdefault(plain(r[0]).split(': ')[-1], []).append(cur)
            if k == 'h' and d[0] <= 2:
                cur = (d[1], d[2])
            continue
        if k == 'h' and d[0] <= 2:
            cur = (d[1], d[2])
        txt = text_of(k, d)
        if not txt:
            continue
        for t, rx in RX:
            if rx.search(txt):
                L = hits.setdefault(t, [])
                if cur not in L:
                    L.append(cur)
    return hits


def text_of(k, d):
    if k == 'p':
        return plain(d)
    if k == 'h':
        return d[2]
    if k == 'table':
        return ' '.join(plain(c) for r in d[1] for c in r)
    if k == 'list':
        return plain(d['children'])
    if k == 'quote':
        return ' '.join(plain(c.get('children')) for c in d)
    if k in ('fig', 'img'):
        return d[2]
    return ''


def svg_inline(name):
    s = (FIG / f'{name}.svg').read_text()
    s = s[s.index('<svg'):]
    return re.sub(r'<svg width="(\d+)pt" height="(\d+)pt"', r'<svg class="flow" style="max-width:\g<1>pt" width="100%"', s, count=1)


def make_html(book, hits):
    body, toc = '', ''
    chap = None
    for k, d in book.blocks:
        if k == 'part':
            toc += f'<li class="part">{ESC(d)}</li>'
            body += f'<div class="parthead">{ESC(d)}</div>'
        elif k == 'h':
            lv, n, t = d
            body += f'<h{lv + 1} id="{slug(n)}"><span class="num">{n}</span> {ESC(t)}</h{lv + 1}>'
            if lv <= 2:
                toc += f'<li class="l{lv}"><a href="#{slug(n)}"><span>{n}</span> {ESC(t)}</a></li>'
        elif k == 'p':
            body += '<p>' + h_inline(d) + '</p>'
        elif k == 'eq':
            p = eq_image(d).with_suffix('.svg')
            s = p.read_text(); s = s[s.index('<svg'):]
            pre = hashlib.md5(d.encode()).hexdigest()[:6]
            s = re.sub(r'\bid="', f'id="{pre}', s); s = re.sub(r'href="#', f'href="#{pre}', s); s = re.sub(r'url\(#', f'url(#{pre}', s)
            s = re.sub(r'<style.*?</style>|<metadata>.*?</metadata>', '', s, flags=re.S)
            body += f'<div class="eq" role="img" aria-label="{ESC(d)}">{s}</div>'
        elif k == 'fig':
            body += f'<figure>{svg_inline(d[0])}<figcaption>Figure {d[1]}. {ESC(d[2])}.</figcaption></figure>'
        elif k == 'img':
            b = base64.b64encode((HERE.parent / 'userguide' / 'figures' / d[0]).read_bytes()).decode()
            body += f'<figure><img alt="{ESC(d[2])}" src="data:image/png;base64,{b}"><figcaption>Figure {d[1]}. {ESC(d[2])}</figcaption></figure>'
        elif k == 'code':
            body += f'<pre>{ESC(d)}</pre>'
        elif k == 'list':
            body += h_list(d)
        elif k == 'quote':
            body += '<blockquote>' + ''.join(h_list(c) if c['type'] == 'list' else '<p>' + h_inline(c.get('children')) + '</p>' for c in d) + '</blockquote>'
        elif k == 'table':
            head, rows = d
            body += '<div class="tw"><table><thead><tr>' + ''.join('<th>' + h_inline(c) + '</th>' for c in head) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + h_inline(c) + '</td>' for c in r) + '</tr>' for r in rows) + '</tbody></table></div>'
    body += '<h2 id="index">Index</h2><div class="idx">'
    for t in sorted(hits, key=str.lower):
        body += f'<p><b>{ESC(t)}</b> ' + ', '.join(f'<a href="#{slug(n)}">{n}</a>' for n, _ in hits[t][:14]) + '</p>'
    body += '</div>'
    toc += '<li class="part"><a href="#index">Index</a></li>'
    num = {d[2]: d[1] for k, d in book.blocks if k == 'h' and d[0] == 1}
    start = ', '.join(f'<a href="#{slug(num[t])}">{ESC(t)}</a>' for t in ('Where decisions are taken', 'Map of the modules', 'Map of the notebooks', 'Indexing from scratch', 'Quick DAXM', 'Depth of a grain from the intensities of its spots', 'Provenance of the features', 'Glossary'))
    css = (HERE / 'manual.css').read_text()
    js = (HERE / 'manual.js').read_text()
    return f'''<title>LaueTools Reference Manual</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>{css}</style>
<header class="top"><button id="menu" type="button" aria-label="Contents" aria-expanded="false">Contents</button><strong>LaueTools 3.3.0 reference manual</strong><input id="q" type="search" placeholder="Find a section or a parameter" aria-label="Find"></header>
<div class="wrap"><nav id="toc" aria-label="Contents"><ol>{toc}</ol><div id="res" hidden></div></nav>
<main><p class="kicker">Release 3.3.0, {time.strftime("%d %B %Y")}</p><h1>{ESC(TITLE)}</h1><p class="sub">{ESC(SUB)}</p><p class="start">Start with {start}. <button id="pdf" type="button" hidden>Save the PDF</button> <span id="pdfmsg" role="status"></span></p>{body}</main></div>
<script>{js}</script>'''


# ---------------------------------------------------------------- flat ODT
def o_text(s):
    s = ESC(s, quote=False)
    s = re.sub(r'  +', lambda m: ' <text:s text:c="%d"/>' % (len(m.group(0)) - 1), s)
    return s


def o_inline(nodes):
    o = ''
    for n in nodes or []:
        k = n['type']
        if k == 'text':
            o += o_text(n['raw'])
        elif k == 'codespan':   # zero width spaces let long names wrap in narrow columns
            o += '<text:span text:style-name="C">' + o_text(re.sub(r'([_/.:,=(])', '\\1\u200b', n['raw'])) + '</text:span>'
        elif k == 'strong':
            o += '<text:span text:style-name="B">' + o_inline(n['children']) + '</text:span>'
        elif k == 'emphasis':
            o += '<text:span text:style-name="I">' + o_inline(n['children']) + '</text:span>'
        elif k in ('softbreak', 'linebreak'):
            o += ' '
        elif n.get('children'):
            o += o_inline(n['children'])
        else:
            o += o_text(n.get('raw', ''))
    return o


def o_list(t, depth=0):
    o = f'<text:list text:style-name="{"LN" if t["attrs"].get("ordered") else "LB"}">'
    for it in t['children']:
        o += '<text:list-item>'
        for c in it['children']:
            if c['type'] == 'list':
                o += o_list(c, depth + 1)
            else:
                o += f'<text:p text:style-name="Li">{o_inline(c.get("children")) if c.get("children") else o_text(c.get("raw", ""))}</text:p>'
        o += '</text:list-item>'
    return o + '</text:list>'


def png_size(p):
    import struct
    return struct.unpack('>II', Path(p).read_bytes()[16:24])


def o_image(path, maxw, maxh, dpi, name):
    w, h = png_size(path)
    W, H = w / dpi * 2.54, h / dpi * 2.54
    s = min(1, maxw / W, maxh / H)
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<draw:frame draw:name="{name}" draw:style-name="Fr" text:anchor-type="as-char" svg:width="{W * s:.2f}cm" svg:height="{H * s:.2f}cm"><draw:image loext:mime-type="image/png"><office:binary-data>{data}</office:binary-data></draw:image></draw:frame>'


WIDTHS = {('Key', 'Default', 'Meaning', 'Read by'): (3.6, 2.2, 5.4, 5.8), ('Parameter', 'Default', 'Meaning'): (3.8, 3.4, 9.8), ('Module', 'Purpose', 'Lines', 'Defs'): (4.6, 10.0, 1.2, 1.2),
          ('Name', 'Purpose', 'Line'): (5.4, 10.2, 1.4), ('Setting', 'Value in the notebook', 'Meaning'): (3.6, 4.0, 9.4), ('Stage', 'Decision', 'Parameters', 'Where', 'If badly set'): (1.9, 3.2, 3.8, 4.3, 3.8),
          ('Module', 'Imports', 'Imported by'): (3.6, 7.6, 5.8), ('Feature', 'Module', 'First commit', 'Last commit', 'State', 'File date'): (3.2, 4.6, 2.2, 3.0, 1.9, 2.1)}
TSTY = {}


def o_table(head, rows):
    n = len(head)
    key = tuple(plain(c) for c in head)
    iscfg = key[0] == 'Key'
    if key in WIDTHS:
        w = WIDTHS[key]
    else:   # widths from the text lengths
        L = [min(60, max(6, sorted(len(plain(r[i])) for r in rows + [head] if i < len(r))[int(.85 * len(rows))])) for i in range(n)]
        w = [17.0 * x / sum(L) for x in L]
        w = [max(1.7, x) for x in w]
        w = [17.0 * x / sum(w) for x in w]
    sid = TSTY.setdefault(tuple(round(x, 2) for x in w), len(TSTY))
    o = f'<table:table table:style-name="T{sid}">' + ''.join(f'<table:table-column table:style-name="T{sid}.{i}"/>' for i in range(n))
    o += '<table:table-header-rows><table:table-row>' + ''.join(f'<table:table-cell table:style-name="Th"><text:p text:style-name="Tc">{"<text:span text:style-name=%sB%s>" % (chr(34), chr(34)) + o_inline(c) + "</text:span>"}</text:p></table:table-cell>' for c in head) + '</table:table-row></table:table-header-rows>'
    for r in rows:
        o += '<table:table-row table:style-name="Tr">' + ''.join(f'<table:table-cell table:style-name="Td"><text:p text:style-name="Tc">{mark([plain(c).split(": ")[-1]]) if iscfg and j == 0 else ""}{o_inline(c)}</text:p></table:table-cell>' for j, c in enumerate(r)) + '</table:table-row>'
    return o + '</table:table><text:p text:style-name="Sp"/>'


def mark(terms):
    return ''.join(f'<text:alphabetical-index-mark text:string-value="{ESC(t)}"/>' for t in terms)


def make_fodt(book):
    body = ''
    done, cur = set(), '0'
    nimg = 0
    first_part = True
    nopart = False
    for k, d in book.blocks:
        if k == 'h' and d[0] <= 2:
            cur = d[1]
        if k == 'h' and d[0] == 1:
            nopart = d[2] in GENERATED
        txt = text_of(k, d) if not nopart else ''
        if nopart and k == 'h' and d[0] == 3 and d[2].endswith('()'):
            txt = None
        terms = [d[2] + ' (parameters)'] if txt is None else [t for t, rx in RX if txt and (t, cur) not in done and rx.search(txt)]
        done.update((t, cur) for t in terms)
        m = mark(terms)
        if k == 'part':
            body += f'<text:p text:style-name="Part">{o_text(d)}</text:p>'
        elif k == 'h':
            lv, n, t = d
            body += f'<text:h text:style-name="Heading_20_{lv}" text:outline-level="{lv}">{n}  {o_text(t)}{m}</text:h>'
            m = ''
        elif k == 'p':
            body += f'<text:p text:style-name="P">{m}{o_inline(d)}</text:p>'
        elif k == 'eq':
            nimg += 1
            body += f'<text:p text:style-name="Eq">{o_image(eq_image(d), 16, 3, 220, f"eq{nimg}")}</text:p>'
        elif k == 'fig':
            nimg += 1
            body += f'<text:p text:style-name="Fig">{o_image(FIG / (d[0] + ".png"), 17, 20.0, 190, f"f{nimg}")}</text:p><text:p text:style-name="Cap">{m}Figure {d[1]}. {o_text(d[2])}.</text:p>'
        elif k == 'img':
            nimg += 1
            body += f'<text:p text:style-name="Fig">{o_image(HERE.parent / "userguide" / "figures" / d[0], 16, 13, 150, f"f{nimg}")}</text:p><text:p text:style-name="Cap">{m}Figure {d[1]}. {o_text(d[2])}</text:p>'
        elif k == 'code':
            body += '<text:p text:style-name="Code">' + '<text:line-break/>'.join(o_text(l) if l.strip() else '' for l in re.sub(r'^ +', lambda q: q.group(0), d, flags=re.M).split('\n')) + '</text:p>'
        elif k == 'list':
            body += (f'<text:p text:style-name="Sp">{m}</text:p>' if m else '') + o_list(d)
        elif k == 'quote':
            for j, c in enumerate(d):
                body += o_list(c) if c['type'] == 'list' else f'<text:p text:style-name="Quote">{m if j == 0 else ""}{o_inline(c.get("children"))}</text:p>'
        elif k == 'table':
            body += (f'<text:p text:style-name="Sp">{m}</text:p>' if m else '') + o_table(*d)
    # first words of headings with leading spaces
    tst = ''
    for w, i in TSTY.items():
        tst += f'<style:style style:name="T{i}" style:family="table"><style:table-properties style:width="17cm" table:align="left" fo:margin-top="0.1cm"/></style:style>'
        tst += ''.join(f'<style:style style:name="T{i}.{j}" style:family="table-column"><style:table-column-properties style:column-width="{x}cm"/></style:style>' for j, x in enumerate(w))
    return (HERE / 'template.fodt').read_text().replace('@@TABLESTYLES@@', tst).replace('@@BODY@@', body).replace('@@TITLE@@', ESC(TITLE)).replace('@@SUB@@', ESC(SUB)).replace('@@DATE@@', time.strftime('%d %B %Y'))


def main():
    FC.render(FIG)
    parts = assemble()
    book = Book(parts)
    hits = index_hits(book)
    html_txt = make_html(book, hits)
    (OUT / 'LaueTools_ReferenceManual.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"></head><body>' + html_txt + '</body></html>')
    (OUT / 'page.html').write_text(html_txt)
    (OUT / 'manual.fodt').write_text(make_fodt(book))
    # extra private words (sample, user, host names), one per line, in private_names.local.txt (not committed)
    extra = HERE / 'private_names.local.txt'
    words = [w.strip() for w in extra.read_text().splitlines() if w.strip() and not w.startswith('#')] if extra.exists() else []
    leaks = [m.group(0) for m in re.finditer(r'(a3\d{5}|ihma ?\d+|ma[67]\d{3}|hc\d{4})(?!\d)|/data/visitor/(?!\{|experiment)[a-z0-9]+|frcrg'
                                             + ''.join('|' + re.escape(w) for w in words), re.sub(r'base64,[A-Za-z0-9+/=]+', '', re.sub(r'(?:xlink:)?href="[^"]*"|id="[^"]*"|url\([^)]*\)|/{0}[0-9a-f]{12,}', '', html_txt)), re.I)]
    print('blocks', len(book.blocks), 'figures', book.fig, 'index terms', len(hits), '/', len(RX), 'unused:', [t for t, _ in RX if t not in hits])
    print('PROBLEMS', PROBLEMS)
    print('possible private names left:', sorted(set(leaks)))
    if '--nopdf' not in sys.argv:
        subprocess.run(['/usr/bin/python3', str(HERE / 'make_pdf.py'), str(OUT / 'manual.fodt'), str(OUT / 'LaueTools_ReferenceManual.pdf')], check=True)


if __name__ == '__main__':
    main()
