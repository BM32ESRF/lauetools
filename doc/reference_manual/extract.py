"""Tables extracted from the LaueTools source (ast, no import of the package) for build_manual.py."""
import ast, io, json, re, subprocess, time, tokenize, warnings
from pathlib import Path
warnings.simplefilter('ignore')
ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'LaueTools'
SKIP = ('.ipynb_checkpoints', '/contrib/', '/Diamond/', '/notebooks/', '/build/', 'ObjectListView', '__pycache__', '/doc/', '-checkpoint')

# replacements of experiment names in the extracted texts; private names (samples, hosts) are read first from
# scrub.local.json (list of [pattern, replacement], not committed)
_LOCAL = Path(__file__).with_name('scrub.local.json')
_SCRUB = (json.loads(_LOCAL.read_text()) if _LOCAL.exists() else []) + [
    ('(?<=_)(a3\\d{5}|ihma\\d+|ma\\d{4}|hc\\d{4})|(a3\\d{5}|ihma\\d+|ma\\d{4}|hc\\d{4})(?=_)', 'experiment'),
    (r'\b(a3\d{5}|ihma ?\d+|ma\d{4}|hc\d{4}|es\d{4})\b(\s+scan\d+)?', 'a test experiment'),
    ('\\bscan\\d{4}\\b(?=[ ,):;])', 'a scan'),
    ('frcrg-\\S+', 'node'),
    ('/data/(visitor|bm32)/[^\\s`\\\'")]*', '{experiment folder}'),
    ('/gpfs/[^\\s`\\\'")]*', '{folder}'),
    ('magnifix\\d?', 'the cluster partition'),
    ('\\bNAME\\.local\\.ipynb', 'NAME.ipynb'),
]


def scrub(t):
    for pat, rep in _SCRUB:
        t = re.sub(pat, rep, t, flags=re.I)
    return t.replace('<', '{').replace('>', '}') if re.search(r'<\w+>', t) else t


def modules():
    out = []
    for p in sorted(PKG.rglob('*.py')):
        rel = str(p.relative_to(PKG))
        if any(s in '/' + rel for s in SKIP):
            continue
        try:
            src = p.read_text(encoding='utf8', errors='replace')
            out.append((rel, p, src, ast.parse(src)))
        except SyntaxError:
            continue
    return out


MODS = modules()
BYNAME = {rel: (p, src, tree) for rel, p, src, tree in MODS}


def first_line(doc, n=230):
    if not doc:
        return ''
    doc = re.sub(r'^(Module of LaueTools project:?|module of lauetools project)\s*', '', doc.strip(), flags=re.I)
    doc = re.sub(r'\.\. module::[^\n]*\n\s*:synopsis:\s*', '', doc)
    doc = re.sub(r'\s+', ' ', doc.split('\n\n')[0]).strip()
    return scrub(doc[:n] + (' ...' if len(doc) > n else ''))


# purpose of the modules without a usable docstring
PURPOSE = json.loads((Path(__file__).parent / 'module_purposes.json').read_text())


def module_rows():
    rows = []
    for rel, p, src, tree in MODS:
        nf = sum(isinstance(x, (ast.FunctionDef, ast.ClassDef)) for x in tree.body)
        rows.append((rel, PURPOSE.get(rel) or first_line(ast.get_docstring(tree)) or '(no module description in the source)', src.count('\n'), nf))
    return rows


def imports(tree):
    out = set()
    for x in ast.walk(tree):
        if isinstance(x, ast.ImportFrom):
            m = x.module or ''
            for a in x.names:
                out.add((m + '.' + a.name).replace('LaueTools.', '').strip('.'))
                out.add(m.replace('LaueTools.', '').strip('.'))
        elif isinstance(x, ast.Import):
            out.update(a.name.replace('LaueTools.', '') for a in x.names)
    return out


def dict_entries(rel, var):
    """(path, default, comment) of a nested dict constant, the comments being those of the source lines"""
    p, src, tree = BYNAME[rel]
    lines = src.split('\n')
    comments = {}
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            comments[tok.start[0]] = (tok.start[1], tok.string.lstrip('# ').strip(), not lines[tok.start[0] - 1][:tok.start[1]].strip())
    node = next(x.value for x in tree.body if isinstance(x, ast.Assign) and getattr(x.targets[0], 'id', '') == var)
    if isinstance(node, ast.Call):   # dict(a=1)
        return [((k.arg,), ast.unparse(k.value), '') for k in node.keywords]
    out = []

    def walk(d, path):
        for i, (k, v) in enumerate(zip(d.keys, d.values)):
            if k is None:
                continue
            name = ast.literal_eval(k) if isinstance(k, ast.Constant) else ast.unparse(k)
            if isinstance(v, ast.Dict) and v.keys and name not in ('fit_acceptance',):
                walk(v, path + (name,))
                continue
            col = k.col_offset
            txt = []
            j = k.lineno - 1
            above = []
            while j in comments and comments[j][2] and comments[j][0] == col:
                above.insert(0, comments[j][1]); j -= 1
            txt += above
            j = v.end_lineno
            if j in comments and not comments[j][2]:
                txt.append(comments[j][1])
            j += 1
            while j in comments and comments[j][2] and comments[j][0] > col + 6:
                txt.append(comments[j][1]); j += 1
            out.append((path + (name,), ast.unparse(v), scrub(' '.join(txt))))
    walk(node, ())
    return out


def enclosing(tree):
    spans = []

    def w(body, pre):
        for x in body:
            if isinstance(x, (ast.FunctionDef, ast.ClassDef)):
                spans.append((x.lineno, x.end_lineno, pre + x.name))
                w(x.body, pre + x.name + '.')
    w(tree.body, '')
    return spans


_SP = {}


def usage(key, rels, maxn=5, skip_vars=('DEFAULT_CONFIG', 'DEFAULT_PARAMS')):
    """functions of modules rels where a parameter is read (string key, attribute or keyword argument)"""
    res = []
    for rel in rels:
        p, src, tree = BYNAME[rel]
        if rel not in _SP:
            _SP[rel] = (enclosing(tree), {n: [] for n in ()})
        spans = _SP[rel][0]
        hits = {}
        for x in ast.walk(tree):
            ln = None
            if isinstance(x, ast.Subscript) and isinstance(x.slice, ast.Constant) and x.slice.value == key and isinstance(x.ctx, ast.Load):
                ln = x.lineno
            elif isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == 'get' and x.args and isinstance(x.args[0], ast.Constant) and x.args[0].value == key:
                ln = x.lineno
            elif isinstance(x, ast.Attribute) and x.attr == key and isinstance(x.ctx, ast.Load):
                ln = x.lineno
            elif isinstance(x, ast.Name) and x.id == key and isinstance(x.ctx, ast.Load):
                ln = x.lineno
            elif isinstance(x, ast.Constant) and x.value == key and not str(key).islower():
                ln = x.lineno
            if ln is None:
                continue
            inner = [s for s in spans if s[0] <= ln <= s[1]]
            if not inner:
                continue
            f = max(inner, key=lambda s: s[0])[2]
            hits.setdefault(f, ln)
        skipf = ('check_config', 'print_config', 'show_config', 'new_config', 'save_config', 'load_config', '_memory_changes', 'irp_to_changes', 'config_from_irp', 'saveIndexRefineConfigFile', 'readIndexRefineConfigFile')
        for f, ln in sorted(hits.items(), key=lambda t: t[1]):
            if f.split('.')[-1] not in skipf:
                res.append(f'{Path(rel).name}:{ln} {f}()')
    return res[:maxn], len(res)


def function_node(rel, name):
    tree = BYNAME[rel][2]
    parts = name.split('.')
    body = tree.body
    node = None
    for part in parts:
        node = next((x for x in body if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name == part), None)
        if node is None:
            return None
        body = node.body
    return node


def defaults(rel, name):
    f = function_node(rel, name)
    a = f.args
    pos = a.posonlyargs + a.args
    d = dict(zip([x.arg for x in pos[len(pos) - len(a.defaults):]], [ast.unparse(v) for v in a.defaults]))
    d.update({k.arg: ast.unparse(v) for k, v in zip(a.kwonlyargs, a.kw_defaults) if v is not None})
    return d, f.lineno


def git(*a):
    return subprocess.run(['git', '-C', str(ROOT), *a], capture_output=True, text=True).stdout.strip()


def provenance(rel):
    path = 'LaueTools/' + rel
    first = git('log', '--diff-filter=A', '--follow', '--format=%ad', '--date=short', '--', path).split('\n')[-1]
    last = git('log', '-1', '--format=%h %ad', '--date=short', '--', path)
    dirty = git('status', '--short', '--', path)
    mt = time.strftime('%Y-%m-%d', time.localtime(BYNAME[rel][0].stat().st_mtime))
    return first, last, dirty[:2], mt


def notebooks():
    import nbformat
    out = []
    for d in ('0_quickstart 1_optional_mosaicgrainimaging 2_peaksearch 3_indexing x_daxm x_simulation '
              'x_spotshape').split():
        for f in sorted((PKG / 'notebooks' / d).glob('*.ipynb')):
            if any(k in f.name for k in ('local', 'before_', '_jsm', 'dev_')):
                continue
            nb = nbformat.read(str(f), 4)
            heads, settings, mods = [], [], set()
            for c in nb.cells:
                if c.cell_type == 'markdown':
                    for l in c.source.split('\n'):
                        m = re.match(r'(#+) (.*)', l)
                        if m:
                            heads.append((len(m.group(1)), scrub(m.group(2).replace('`', ''))))
                else:
                    for m in re.finditer(r'(?:from LaueTools(?:\.(\S+))? import (.+)|import LaueTools\.(\S+))', c.source):
                        if m.group(3):
                            mods.add(m.group(3))
                        elif m.group(1):
                            mods.add(m.group(1))
                        else:
                            mods.update(x.split(' as ')[0].strip() for x in m.group(2).split('#')[0].strip('() ').split(','))
            cells = [c for c in nb.cells if c.cell_type == 'code']
            tagged = [c for c in cells if 'parameters' in c.metadata.get('tags', [])]
            cell = tagged[0] if tagged else next((c for c in cells if len(re.findall(r'^[A-Z_0-9]{3,} *=', c.source, re.M)) >= 2), None)
            if cell is not None:
                cur = None
                for l in cell.source.split('\n'):
                    m = re.match(r'^([A-Z][A-Z_0-9]*) *= *(.*?)(?:\s+#\s?(.*))?$', l)
                    if m:
                        cur = [m.group(1), scrub(m.group(2)), m.group(3) or '']
                        settings.append(cur)
                    elif cur is not None and re.match(r'^\s{12,}#\s?', l):
                        cur[2] += ' ' + re.sub(r'^\s*#\s*', '', l)
                    elif not re.match(r'^\s+\S', l):
                        cur = None
                for s in settings:
                    s[2] = scrub(s[2])
            out.append((d, f.name, heads, settings, sorted(m for m in mods if m)))
    return out
