# Configuration of the Sphinx documentation of LaueTools (Read the Docs and GitHub Actions).
# Build: sphinx-build -b html doc doc/_build/html   (from the repository root)
import os
import re
import sys
from pathlib import Path

DOC = Path(__file__).resolve().parent
ROOT = DOC.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DOC))
sys.path.insert(0, str(DOC / 'reference_manual'))
sys.setrecursionlimit(3000)
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('LAUETOOLS_DBUS_CHECKED', '1')   # no D-Bus check at import (LaueTools/__init__.py)

# modules that select a GUI backend at import (matplotlib.use('WXAgg')) must not switch it during the build
import matplotlib  # noqa: E402
matplotlib.use('Agg')
# pyplot (and dateutil, which may use six) imported now, with the real packages, before the mocks below
import matplotlib.pyplot  # noqa: E402,F401
matplotlib.use = lambda *args, **kwargs: None

# -- Project information -----------------------------------------------------
project = 'LaueTools'
author = 'J.-S. Micha, O. Robach, S. Tardif'
copyright = '2026, ' + author
_m = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / 'pyproject.toml').read_text(), re.M)
release = _m.group(1) if _m else ''
version = '.'.join(release.split('.')[:2])

# -- General configuration ---------------------------------------------------
extensions = [
    'myst_parser',
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.intersphinx',
    'sphinx.ext.viewcode',
    'sphinx.ext.mathjax',
    'sphinx.ext.todo',
    'sphinx.ext.githubpages',
    'sphinx_rtd_theme',
]
source_suffix = {'.rst': 'restructuredtext', '.md': 'markdown'}
master_doc = 'index'
language = 'en'
templates_path = []
html_static_path = []
exclude_patterns = [
    '_build', 'build', 'Thumbs.db', '.DS_Store', '**/__pycache__',
    'contents.rst', 'article_jac', 'reference_manual/output', 'reference_manual/README.md',
    'userguide/figures', '**/*.local*',
]
pygments_style = 'sphinx'
todo_include_todos = False
suppress_warnings = ['myst.header', 'myst.xref_missing', 'autosummary.import_cycle', 'toc.not_included',
                    'misc.highlighting_failure']

# Markdown (MyST): $...$ and $$...$$ maths, ::: fences, header anchors for [text](#anchor) links
myst_enable_extensions = ['dollarmath', 'colon_fence', 'deflist', 'tasklist', 'attrs_inline']
myst_heading_anchors = 3

# -- API reference (autodoc) -------------------------------------------------
# Read the Docs installs doc/requirements.txt, not the GUI and GPU dependencies: these are mocked
autodoc_mock_imports = [
    'wx', 'torch', 'tables', 'ObjectListView', 'ObjectListView2', 'pubsub', 'photutils', 'IPython', 'ipywidgets',
    'ipympl', 'ipykernel', 'nbformat', 'nbconvert', 'nbclient', 'plotly', 'pyvista', 'playwright', 'pyperclip',
    'sklearn', 'xraylib', 'libtiff', 'bliss', 'SpecClient_gevent', 'KrakenOS', 'ruamel', 'win32clipboard',
    'cupy',
]
try:   # six mocked only when missing: a mocked six breaks dateutil (six.moves.range) and so matplotlib.pyplot
    import six  # noqa: F401
except ImportError:
    autodoc_mock_imports.append('six')
# wx mocked with a version string: the GUI modules compare wx.__version__ at import
from sphinx.ext.autodoc.mock import _MockModule  # noqa: E402
_wx = _MockModule('wx')
_wx.__version__, _wx.VERSION = '4.2.2', (4, 2, 2)
_newevent = _MockModule('wx.lib.newevent')   # EventClass, EVT_BINDER = NewEvent() at import
_newevent.NewEvent = _newevent.NewCommandEvent = lambda: (_MockModule('wx.Event'), _MockModule('wx.PyEventBinder'))
_wx.lib = _MockModule('wx.lib')
_wx.lib.newevent = _newevent
for _name, _mod in (('wx', _wx), ('wx.lib', _wx.lib), ('wx.lib.newevent', _newevent)):
    sys.modules.setdefault(_name, _mod)
autodoc_default_options = {'member-order': 'bysource'}
autodoc_typehints = 'description'
autodoc_preserve_defaults = True
autosummary_generate = False   # pages are written by api_gen.py
napoleon_google_docstring = True
napoleon_numpy_docstring = True
intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
}

# -- HTML ----------------------------------------------------------------------
html_theme = 'sphinx_rtd_theme'
html_title = f'LaueTools {release}'
# depth 4: module > Functions / Classes > each function; only the branch of the current page is expanded
html_theme_options = {'navigation_depth': 4, 'collapse_navigation': True}
html_context = {'display_github': True, 'github_user': 'BM32ESRF', 'github_repo': 'lauetools',
                'github_version': 'master', 'conf_py_path': '/doc/'}
htmlhelp_basename = 'LaueToolsDoc'
latex_documents = [(master_doc, 'LaueTools.tex', 'LaueTools Documentation', author, 'manual')]


# -- Reference manual chapters: ':::fig NAME' -> figure with its caption --------
def _figure_captions():
    try:
        import flowcharts
        return {k: v[0] for k, v in flowcharts.FLOWS.items()}
    except Exception:   # module missing: no captions
        return {}


_CAPTIONS = _figure_captions()


def _manual_figures(app, docname, source):
    if docname.startswith('release_notes/') and docname != 'release_notes/index':
        # one title per note (the notes start with a level-2 title, or none)
        txt = re.sub(r'^Written for:.*\n+(---\n+)?', '', source[0])
        txt = txt.lstrip()
        source[0] = re.sub(r'^#+ ', '# ', txt, count=1) if txt.startswith('#') else \
            f'# LaueTools {docname.split("/")[1]}\n\n' + txt
        return
    if docname.startswith('notebooks/') and docname != 'notebooks/index':
        source[0] += _notebook_links(docname.split('/')[1])
        return
    if not docname.startswith('reference_manual/chapters/'):
        return

    def fig(m):
        name = m.group(1)
        return f'\n```{{figure}} ../figures/{name}.svg\n:name: {name}\n:width: 100%\n\n{_CAPTIONS.get(name, "")}\n```\n'
    source[0] = re.sub(r'^:::fig (\S+)\s*$', fig, source[0], flags=re.M)
    if '@@decisions@@' in source[0]:
        source[0] = source[0].replace('@@decisions@@', _decisions_table())


# -- Notebooks run on example data: the tracked .html exports, copied into the site and listed on each page ----
# Only files tracked by git are taken (never the *.local* working copies), dates YYYYMMDD are masked, and a file
# that still contains a proposal id, a home path or a key is left out (warning).
NB_DIR = ROOT / 'LaueTools' / 'notebooks'
_PRIVATE = re.compile(r'(?i)(?<![a-z0-9])(?:ihma|ih|hc|ma|me|mi|ch|ev|es|in|blc|a3)-?[0-9]{3,6}(?![a-z0-9])'
                      r'|/home/(?!user\b|lauetools\b|mdfgf)[a-z]|/data/visitor/(?!myproposal\b)[a-z]|/bm32/20[0-9]{6}'
                      r'|passwd|secret|token *=|PRIVATE KEY')   # generic example paths allowed
_DATE = re.compile(r'(?<![0-9])20[0-9]{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])(?![0-9])')


def _notebook_htmls():
    """{topic: [Path of .html]} for the tracked exports of LaueTools/notebooks/{topic}/"""
    import subprocess
    try:
        out = subprocess.run(['git', 'ls-files', 'LaueTools/notebooks/*/*.html'], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.split()
        files = [ROOT / f for f in out]
    except Exception:   # no git (archive): every export but the local copies
        files = [f for f in NB_DIR.glob('*/*.html') if '.local' not in f.name]
    res = {}
    for f in sorted(files):
        if f.is_file() and '.local' not in f.name and '.before_start' not in f.name:
            res.setdefault(f.parent.name, []).append(f)
    return res


_NB_HTML = _notebook_htmls()


def _nb_title(path):
    import html
    m = re.search(r'<h1[^>]*>(.*?)</h1>', path.read_text(errors='ignore'), re.S)
    title = html.unescape(re.sub(r'<[^>]+>|¶', '', m.group(1))).strip() if m else ''
    return title or path.stem


def _notebook_links(topic):
    files = _NB_HTML.get(topic, [])
    if not files:
        return ''
    import html
    items = '\n'.join(f'<li><a href="html/{topic}/{f.name}">{html.escape(f.stem)}</a>: '
                      f'{html.escape(_nb_title(f))}</li>' for f in files)
    return (f'\n\n## Notebooks run on example data\n\nHTML exports of the notebooks of this folder, with their '
            f'outputs (anonymized; they open in this browser tab):\n\n```{{raw}} html\n<ul>\n{items}\n</ul>\n```\n')


def _copy_notebook_htmls(app, exception):
    if exception or app.builder.format != 'html':
        return
    from sphinx.util import logging
    log = logging.getLogger(__name__)
    for topic, files in _NB_HTML.items():
        dest = Path(app.outdir) / 'notebooks' / 'html' / topic
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            text = _DATE.sub('YYYYMMDD', f.read_text(encoding='utf-8', errors='ignore'))
            hit = _PRIVATE.search(re.sub(r'data:image/[^"\')]+', '', text))
            if hit:
                log.warning(f'notebook {topic}/{f.name} not copied: private data ({hit.group(0)!r})')
                (dest / f.name).unlink(missing_ok=True)
                continue
            (dest / f.name).write_text(text, encoding='utf-8')


_KNOWN_PUBLIC = re.compile(r'LTO_a321204')   # material key already public (CLAUDE.md)


def _privacy_report(app, exception):
    """warning for each page of the site that contains a proposal id, a home path or a key (privacy rules)"""
    if exception or app.builder.format != 'html':
        return
    import html
    from sphinx.util import logging
    log = logging.getLogger(__name__)
    lines = []
    for f in sorted(Path(app.outdir).rglob('*.html')):
        if '_static' in f.parts:
            continue
        text = f.read_text(encoding='utf-8', errors='ignore')
        body = text.split('itemprop="articleBody"')[-1]   # page content, not the navigation panel
        body = _KNOWN_PUBLIC.sub('', html.unescape(re.sub(r'<[^>]+>|data:image/[^"\')]+', ' ', body)))
        hits = sorted({m.group(0) for m in _PRIVATE.finditer(body)})
        if hits:
            rel = f.relative_to(app.outdir)
            lines.append(f'{rel}: {", ".join(hits)}')
            log.warning(f'privacy: {rel} contains {", ".join(hits)}')
    (Path(app.outdir) / '..' / 'privacy_report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _decisions_table():
    """table of reference_manual/decisions.json, the functions linked to the API reference"""
    import json
    rows = json.loads((DOC / 'reference_manual' / 'decisions.json').read_text())
    out = ['| Stage | Decision | Parameters | Where | If badly set |', '|---|---|---|---|---|']
    for stage, what, par, rel, fn, effect in rows:
        mod = 'LaueTools.' + rel[:-3].replace('/', '.')
        pars = ', '.join(f'`{p.strip()}`' for p in par.split(','))
        out.append(f'| {stage} | {what} | {pars} | {{py:func}}`{fn} <{mod}.{fn}>` ({rel}) | {effect} |')
    return '\n'.join(out)


# -- Docstrings: most of them are plain text, not reStructuredText ---------------
# A docstring that is not clean reStructuredText is shown as it is written: its first sentence as text (summary
# tables), the rest as a preformatted block. Clean ones (and numpy / Google sections, via napoleon) are rendered.
_ROLE = re.compile(r':(?:py:)?(?:func|class|meth|mod|attr|data|obj|exc|ref|doc|math|term)?:`([^`]*)`')


def _clean_rst(text):
    import docutils.frontend
    import docutils.parsers.rst
    import docutils.utils
    text = _ROLE.sub(r'``\1``', text)
    if re.search(r'(?<![\w|])\|[^|\s]([^|\n]*[^|\s])?\|(?![\w|])', text) or re.search(r'\w_(?!\w)', text):
        return False   # |x| (norm, not a substitution) or name_ (not a link target)
    text = re.sub(r'^(\s*)\.\. (code-block|versionadded|versionchanged|deprecated|seealso|autolink|plot)::',
                  r'\1.. note::', text, flags=re.M)
    parser = docutils.parsers.rst.Parser()
    settings = docutils.frontend.get_default_settings(docutils.parsers.rst.Parser)
    settings.report_level, settings.halt_level, settings.warning_stream = 5, 5, False
    doc = docutils.utils.new_document('docstring', settings)
    problems = []
    doc.reporter.attach_observer(lambda msg: problems.append(msg) if msg['level'] >= 2 else None)
    try:
        parser.parse(text, doc)
    except Exception:
        return False
    return not problems


def _escape_line(s):
    s = re.sub(r'([*`|_\\])', r'\\\1', s)
    return '\\' + s if re.match(r'[-+*#=:>.0-9(]', s) else s


def _process_docstring(app, what, name, obj, options, lines):
    text = '\n'.join(lines).strip('\n')
    if not text.strip() or _clean_rst(text):
        return
    body = text.split('\n')
    first = []
    while body and body[0].strip() and len(first) < 3 and not body[0].startswith((' ', '\t')):
        first.append(body.pop(0).strip())
    while body and not body[0].strip():
        body.pop(0)
    new = [_escape_line(' '.join(first))] if first else []
    if body:
        new += ['', '::', ''] + ['    ' + line for line in body]
    lines[:] = new + ['']


def setup(app):
    import api_gen
    n, nf = api_gen.generate()
    print(f'api_gen: {n} modules, {nf} functions and classes')
    app.connect('source-read', _manual_figures)
    app.connect('build-finished', _copy_notebook_htmls)
    app.connect('build-finished', _privacy_report)
    app.connect('autodoc-process-docstring', _process_docstring, priority=900)   # after napoleon (500)
