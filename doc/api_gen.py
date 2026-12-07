"""Generation of the API reference pages of the Sphinx documentation (doc/api/, not tracked).

Called by conf.py at each build (also: python doc/api_gen.py). For each module of the package:
one page with the module docstring, a summary table of its public functions and classes, then the
full docstring of each of them (autodoc). Also writes api/index.rst (modules by topic) and
api/functions.rst (every public function and class, A-Z, with the first line of its docstring).

Modules are found with the AST, without importing them; only the module's own definitions are
listed (not the names it imports). Launchers that start a GUI or run a script at import, vendored
code and example scripts are listed in EXCLUDED and not documented.
"""
import ast
import json
import re
import shutil
import subprocess
import warnings
from pathlib import Path

DOC = Path(__file__).resolve().parent
ROOT = DOC.parent
PKG = ROOT / 'LaueTools'
OUT = DOC / 'api'

# launchers (start a GUI or a batch at import), vendored code, example scripts
EXCLUDED = {
    'LaueToolsGUI', 'lauetools', 'addscriptsfolder', 'buildsummary', 'indexrefine', 'mapanalyzer', 'peaksearch',
    'plotmap', 'plotmeshspecGUI', 'parabolmirror', 'tifffile', 'daxmgui',
}
EXCLUDED_PREFIX = ('scripts.scripts_', 'Daxm.scripts', 'Daxm.contrib', 'notebooks', 'Daxm.DaxmAnalyzerGui',
                   'Diamond.diamond', 'Diamond.multigrain')   # legacy Diamond modules: fail at import

# topics of the top-level modules (others go to "Other modules")
TOPICS = [
    ('Workflows and batch processing (notebooks layer)', [
        'map_workflow', 'peaksearch_batch', 'indexing_batch', 'indexing_sequence', 'indexing_pairs_refine',
        'pairs_refine_report', 'indexing_neighbours', 'cluster_strain_refinement', 'spot_selection', 'lmeds_gpu',
        'multigrain', 'multigrain_gui', 'multigrain_sim', 'daxm_workflow', 'notebook_export', 'reports',
        'indexing_benchmark', 'hardware_benchmark', 'blissscan', 'blissdatafolderstructure', 'imagescollector',
        'cli', 'cli_add_material', 'copyexamplescripts', 'warning']),
    ('Geometry, crystallography and simulation', [
        'LaueGeometry', 'CrystalParameters', 'lauecore', 'dict_LaueTools', 'generaltools', 'orientations',
        'multigrainsSimulator', 'wyckpos_lauetools', 'unitcellview', 'detectorbands', 'compound_intensity']),
    ('Images and peak search', [
        'IOimagefile', 'readmccd', 'imageprocessing', 'fit2Dintensity', 'fit2Dintensity_Lorentz', 'peaklistfit2d',
        'spotintensity', 'spottracking', 'SpotModel', 'rectangle', 'dragpoints', 'annot']),
    ('Indexing and refinement', [
        'indexingAnglesLUT', 'indexingSpotsSet', 'findorient', 'FitOrient', 'matchingrate', 'matchingrate_gpu',
        'indexingImageMatching', 'spot_screening', 'spotsproposal', 'cliques', 'unknowncell', 'unknowncell_cor',
        'unknowncell_score', 'unknowncell_gui', 'fitfile_strainfix']),
    ('Files of results', ['IOLaueTools', 'fitfilereader', 'Lauehdf5', 'logfile_reader', 'LaueAutoAnalysis',
                          'LaueDataResultsPlots', 'MessageCommand']),
    ('Maps, grains and microstructure', [
        'orientationclustering', 'ipfmap', 'grainimaging', 'grain_stacking', 'graingraph', 'spotshape_rotations',
        'twin_depth', 'show2DmapGUI', 'param_multigrain']),
]
SUBPACKAGES = [
    ('hklclassifier', 'Neural hkl classifier (PyTorch, optional)'),
    ('lauenngpu', 'LaueNN on GPU (PyTorch, optional)'),
    ('GUI', 'Graphical user interfaces (wxPython)'),
    ('FileSeries', 'File series GUIs and batch scripts (legacy)'),
    ('Daxm', 'Depth-resolved Laue microdiffraction (DAXM)'),
    ('Diamond', 'Diamond / multigrain legacy tools'),
    ('scripts', 'Command-line tools and helper scripts'),
]


def tracked_files():
    try:
        out = subprocess.run(['git', 'ls-files', 'LaueTools'], cwd=ROOT, capture_output=True, text=True, check=True)
        files = [ROOT / f for f in out.stdout.split() if f.endswith('.py')]
        if files:
            return files
    except (OSError, subprocess.CalledProcessError):
        pass
    return sorted(PKG.rglob('*.py'))


def dotted(path):
    rel = path.relative_to(PKG).with_suffix('')
    parts = rel.parts[:-1] if rel.name == '__init__' else rel.parts
    return '.'.join(parts)


def excluded(name):
    return name in EXCLUDED or name.startswith(EXCLUDED_PREFIX) or name.split('.')[-1].startswith('test')


def first_line(doc):
    if not doc:
        return ''
    doc = doc.strip().split('\n\n')[0]
    doc = re.sub(r'\s+', ' ', doc)
    doc = re.sub(r'^(Module of LaueTools project:?|module of lauetools project)\s*', '', doc, flags=re.I)
    return doc[:160] + (' ...' if len(doc) > 160 else '')


def rst_text(s):
    """plain text safe in a RST table cell / list item"""
    s = re.sub(r'::\s*$', ':', s)
    return re.sub(r'([*`|_\\])', r'\\\1', s)


def scan(path):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        tree = ast.parse(path.read_text(encoding='utf8', errors='replace'))
    funcs, classes = [], []
    for x in tree.body:
        if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and not x.name.startswith('_'):
            funcs.append((x.name, first_line(ast.get_docstring(x))))
        elif isinstance(x, ast.ClassDef) and not x.name.startswith('_'):
            classes.append((x.name, first_line(ast.get_docstring(x))))
    # a name defined twice: documented once (autodoc shows the last definition)
    funcs = list({n: (n, d) for n, d in funcs}.values())
    classes = list({n: (n, d) for n, d in classes}.values())
    return first_line(ast.get_docstring(tree)), funcs, classes


def purposes():
    f = DOC / 'reference_manual' / 'module_purposes.json'
    try:
        raw = json.loads(f.read_text())
    except (OSError, ValueError):
        return {}
    return {k[:-3].replace('/', '.'): v for k, v in raw.items()}


def module_page(name, summary, funcs, classes):
    full = 'LaueTools.' + name if name else 'LaueTools'
    lines = [full, '=' * len(full), '', f'.. automodule:: {full}', '', f'.. currentmodule:: {full}', '']
    for title, items in (('Functions', funcs), ('Classes', classes)):
        if not items:
            continue
        lines += [f'.. rubric:: {title} (summary)', '', '.. autosummary::', '   :nosignatures:', '']
        lines += [f'   {n}' for n, _ in items]
        lines.append('')
    if funcs:
        lines += ['Functions', '---------', '']
        for n, _ in funcs:
            lines += [f'.. autofunction:: {n}', '']
    if classes:
        lines += ['Classes', '-------', '']
        for n, _ in classes:
            lines += [f'.. autoclass:: {n}', '   :members:', '   :undoc-members:', '   :show-inheritance:', '']
    return '\n'.join(lines)


def generate():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    purpose = purposes()
    mods = {}
    for p in tracked_files():
        if not p.exists():
            continue
        name = dotted(p)
        if not name or excluded(name):
            continue
        try:
            mods[name] = scan(p)
        except SyntaxError:
            continue
    for name, (summary, funcs, classes) in mods.items():
        (OUT / f'{name}.rst').write_text(module_page(name, summary, funcs, classes))

    def table(names):
        rows = ['.. list-table::', '   :widths: 30 70', '']
        for n in names:
            desc = purpose.get(n) or mods[n][0] or ''
            rows += [f'   * - :doc:`{n} <{n}>`', f'     - {rst_text(desc)}']
        return rows + ['']

    idx = ['API reference', '=============', '',
           'One page per module: module docstring, summary table, then the docstring of every public function and',
           'class. All the functions in one list: :doc:`functions`. General index: :ref:`genindex`; modules:',
           ':ref:`modindex`.', '',
           '.. toctree::', '   :hidden:', '', '   functions'] + [f'   {n}' for n in sorted(mods)] + ['']
    done = set()
    for title, names in TOPICS:
        names = [n for n in names if n in mods]
        done.update(names)
        idx += [title, '-' * len(title), ''] + table(names)
    top_rest = sorted(n for n in mods if '.' not in n and n not in done)
    if top_rest:
        idx += ['Other modules', '-------------', ''] + table(top_rest)
    for sub, title in SUBPACKAGES:
        names = sorted(n for n in mods if n == sub or n.startswith(sub + '.'))
        if names:
            idx += [title, '-' * len(title), ''] + table(names)
    skipped = sorted(n for n in (dotted(p) for p in tracked_files() if p.exists()) if n and excluded(n))
    idx += ['Not documented here', '-------------------', '',
            'Launchers of GUIs, example scripts and vendored code (they run at import): ' +
            ', '.join(f'``{n}``' for n in skipped) + '.', '']
    (OUT / 'index.rst').write_text('\n'.join(idx))

    entries = []
    for name, (_, funcs, classes) in mods.items():
        full = 'LaueTools.' + name if name else 'LaueTools'
        entries += [(n.lower(), n, full, 'func', d) for n, d in funcs]
        entries += [(n.lower(), n, full, 'class', d) for n, d in classes]
    entries.sort()
    fl = ['Index of functions and classes', '==============================', '',
          f'{len(entries)} public functions and classes of {len(mods)} modules, sorted by name, with the first line of',
          'their docstring. Methods are listed on the page of their class; see also :ref:`genindex`.', '']
    letter = None
    for key, n, full, role, d in entries:
        L = key[0].upper() if key[0].isalpha() else '#'
        if L != letter:
            letter = L
            fl += ['', L, '-' * max(len(L), 1), '']
        kind = ' (class)' if role == 'class' else ''
        fl.append(f'* :py:{role}:`{n} <{full}.{n}>`{kind} — ``{full[10:] or full}`` — {rst_text(d) or "*(no docstring)*"}')
    (OUT / 'functions.rst').write_text('\n'.join(fl) + '\n')
    return len(mods), len(entries)


def coverage(markdown=False):
    """public functions, classes and methods with / without docstring, per package folder"""
    rows = {}
    for p in tracked_files():
        name = dotted(p) if p.exists() else ''
        if not name or excluded(name):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                tree = ast.parse(p.read_text(encoding='utf8', errors='replace'))
            except SyntaxError:
                continue
        grp = name.split('.')[0] if '.' in name else '(top level)'
        n, m = rows.get(grp, (0, 0))
        for x in tree.body:
            items = [x] + ([y for y in x.body if isinstance(y, (ast.FunctionDef, ast.AsyncFunctionDef))]
                           if isinstance(x, ast.ClassDef) else [])
            for y in items:
                if isinstance(y, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not y.name.startswith('_'):
                    n += 1
                    m += not ast.get_docstring(y)
        rows[grp] = (n, m)
    tot = (sum(r[0] for r in rows.values()), sum(r[1] for r in rows.values()))
    lines = ['| package | public functions, classes, methods | without docstring | documented |', '|---|---:|---:|---:|']
    for g, (n, m) in sorted(rows.items()) + [('**total**', tot)]:
        lines.append(f'| {g} | {n} | {m} | {100 * (n - m) / max(n, 1):.0f} % |')
    text = '\n'.join(lines)
    print(text if markdown else text.replace('|', ' ').replace('---:', '').replace('---', ''))
    return tot


if __name__ == '__main__':
    import sys
    if '--coverage' in sys.argv:
        coverage(markdown=True)
    else:
        print('modules, functions+classes:', generate())
