"""santa gallery: the most interesting optimizations SANTA found, with their input code, output code, the commands
that reproduce them and a score. AI-assisted (Claude), human review required.

    santa gallery list [--kind K] [--top N]       entries, highest score first
    santa gallery show ID                          one entry: score, input and output code, commands
    santa gallery build [--db FILE]                the tables gallery and gallery_command in docs/stats.sqlite
                                                   (the database of santa stats; its own tables are left alone)
    santa gallery export [--json FILE] [--html FILE]  every entry with its score; --html writes the gallery web page
                                                   (web/gallery.html with the entries inlined: one self-contained file)
    santa gallery check [ID ...]                   run each entry's commands and check they print what they claim
    santa gallery asm [ID ...] [--write]           compile each entry's C kernels for x86-64, Apple M2 (AArch64)
                                                   and WebAssembly with clang; --write stores them in the gallery

docs/gallery.json is the source of truth (edit it; `build` regenerates the tables). An entry with C code keeps it as
files, examples/gallery/<id>/input.c and output.c (`kernels`), and its first reproduction command is
`santa equiv input.c output.c --fn NAME`: SANTA reads the two files and proves them equal (or, when no proof can be
built, compares them natively and says how). One entry: id, title, kind,
status, reach, found_by, source, evidence, metric {name, before, after, unit} (optional), refuted_lengths (for a
lower bound), input {lang, code}, output {lang, code}, commands [{cmd, expect, where, needs}], notes, provenance
(the file the numbers are copied from), date.

The score, computed from those fields so that a ranking can be argued with:

    score = E * (A * G + R)

    E  evidence that the output does what the input does: measured 1.0, sampled 0.5, tested (random) 0.8,
       by construction 1.0,
       tested exhaustively 1.2, proved 1.4, SAT-certified 1.6, mechanized 1.8
    G  gain: 10 * log2(before / after) of the metric (2x is 10; capped at 30, i.e. 8x); without a metric, a
       lower bound counts 4 per refuted length, a bug 10, a theorem about existing code 6
    A  1 for applied or proved, 0.5 for a lead (found, not fixed)
    R  reach: 4 for a general rule or theorem, 3 for FFmpeg, 1 for one kernel or puzzle

Commands: `santa ...` runs this checkout's santa; `where` is santa (default: a scratch directory with this repo's
examples/ and experiments/, and ../advent_of_lean beside it when present), lean (lean/), advent_of_lean (the same
scratch directory; needs the tree), or queue (hardware timing on the Mac: not run by `check`). `needs`: pyarrow (the wheel's libarrow), lean (lake),
wabt (wasm2wat 1.0.34+), exact-extractor (ortools or highspy), valgrind, x86_64 or aarch64 (a finding read from this machine's
own bench file), avx512bf16 or avx512fp16 (the CPU has those instructions; Linux only), basisu (BASISU_DIR points
at a Basis Universal clone), webgpu or metal (santa/gpu.py finds a WebGPU adapter, software ones included, or a
Metal device).
"""
import argparse
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GALLERY = os.path.join(ROOT, 'docs', 'gallery.json')
DEFAULT_DB = os.path.join(ROOT, 'docs', 'stats.sqlite')

EVIDENCE = {'measured': 1.0, 'sampled': 0.5, 'tested': 0.8, 'by construction': 1.0, 'tested exhaustively': 1.2, 'proved': 1.4,
            'SAT-certified': 1.6, 'mechanized': 1.8}
KINDS = {'shorter', 'speedup', 'optimal', 'constant', 'rule', 'theorem', 'port', 'bug', 'lead', 'cachelines'}
STATUS = {'applied', 'proved', 'lead'}
REACH = {'general': 4, 'ffmpeg': 3, 'aoc': 1, 'sample': 1}
FIXED_GAIN = {'bug': 10, 'theorem': 6}
GAIN_CAP = 30.0


def kernel_code(e, side):
    """the C source of an entry's input or output kernel (kernels.<side> is a file under examples/gallery/)"""
    k = e.get('kernels') or {}
    f = k.get(side)
    return open(os.path.join(ROOT, f)).read() if f else None


def load(path=GALLERY):
    entries = json.load(open(path))['entries']
    problems = [p for e in entries for p in check_entry(e)]
    ids = [e['id'] for e in entries]
    problems += [f'duplicate id {i}' for i in sorted({i for i in ids if ids.count(i) > 1})]
    if problems:
        raise ValueError('docs/gallery.json: ' + '; '.join(problems))
    return entries


def check_entry(e):
    p = []
    for k in ('id', 'title', 'kind', 'status', 'reach', 'source', 'evidence', 'input', 'output', 'commands',
              'provenance'):
        if not e.get(k):
            p.append(f'{e.get("id", "?")}: missing {k}')
    if e.get('kind') not in KINDS:
        p.append(f'{e.get("id")}: kind {e.get("kind")!r} is not one of {sorted(KINDS)}')
    if e.get('status') not in STATUS:
        p.append(f'{e.get("id")}: status {e.get("status")!r}')
    if e.get('reach') not in REACH:
        p.append(f'{e.get("id")}: reach {e.get("reach")!r}')
    if e.get('evidence') not in EVIDENCE:
        p.append(f'{e.get("id")}: evidence {e.get("evidence")!r} is not one of {sorted(EVIDENCE)}')
    m = e.get('metric')
    if m and not (m.get('before', 0) > 0 and m.get('after', 0) > 0):
        p.append(f'{e.get("id")}: metric before and after must be positive')
    for c in e.get('commands', []):
        if not c.get('cmd') or 'expect' not in c:
            p.append(f'{e.get("id")}: a command needs cmd and expect')
    # per-target results: the winning output can differ by machine (div21: schoolbook on arm64, __int128 on x86-64)
    for t in e.get('targets') or []:
        if not t.get('target') or not t.get('output'):
            p.append(f'{e.get("id")}: a target needs target and output')
        elif not os.path.exists(os.path.join(ROOT, t['output'])):
            p.append(f'{e.get("id")}: target {t["target"]}: {t["output"]} does not exist')
        tm = t.get('metric')
        if tm and not (tm.get('before', 0) > 0 and tm.get('after', 0) > 0):
            p.append(f'{e.get("id")}: target {t.get("target")}: metric before and after must be positive')
    # preconditions: what callers must guarantee, each with a checker the native test can run (--assume-fn)
    for pc in e.get('preconditions') or []:
        if not pc.get('text'):
            p.append(f'{e.get("id")}: a precondition needs its text')
        ck = pc.get('checker')
        if ck and not os.path.exists(os.path.join(ROOT, ck.split(':')[0])):
            p.append(f'{e.get("id")}: precondition checker {ck} does not exist')
    for g in e.get('gpu') or []:              # GPU shaders with a floating-point contract must state a tolerance
        path = os.path.join(ROOT, g['path'])
        if os.path.exists(path):
            from santa import gpu_fp
            items = gpu_fp.contract(open(path).read())
            if items and not e.get('gpu_fp'):
                kinds = ', '.join(sorted(gpu_fp.summary(items)))
                p.append(f'{e.get("id")}: {g["path"]} may differ from CPU IEEE arithmetic ({kinds}) but the entry states no '
                         f'gpu_fp tolerance')
    return p


def gain(e):
    m = e.get('metric')
    if m:
        return min(GAIN_CAP, max(0.0, 10 * math.log2(m['before'] / m['after'])))
    if e['kind'] == 'optimal':
        return 4.0 * e.get('refuted_lengths', 1)
    return float(FIXED_GAIN.get(e['kind'], 0))


def score(e):
    a = 0.5 if e['status'] == 'lead' else 1.0
    return round(EVIDENCE[e['evidence']] * (a * gain(e) + REACH[e['reach']]), 1)


def ranked(entries):
    return sorted(entries, key=lambda e: (-score(e), e['id']))


# ---------------------------------------------------------------- the database

SCHEMA = """
DROP VIEW IF EXISTS gallery_ranked;
DROP TABLE IF EXISTS gallery_command;
DROP TABLE IF EXISTS gallery;
CREATE TABLE gallery (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL, reach TEXT NOT NULL,
  source TEXT NOT NULL, evidence TEXT NOT NULL, found_by TEXT,
  metric TEXT, before REAL, after REAL, unit TEXT, gain REAL NOT NULL, score REAL NOT NULL,
  input_lang TEXT, input_code TEXT NOT NULL, output_lang TEXT, output_code TEXT NOT NULL,
  notes TEXT, provenance TEXT NOT NULL, date TEXT);
CREATE TABLE gallery_command (
  id TEXT NOT NULL REFERENCES gallery(id) ON DELETE CASCADE, seq INTEGER NOT NULL, cmd TEXT NOT NULL,
  expect TEXT NOT NULL, where_run TEXT NOT NULL, needs TEXT, PRIMARY KEY (id, seq));
CREATE VIEW gallery_ranked AS SELECT id, score, kind, status, evidence, title FROM gallery ORDER BY score DESC, id;
"""


def build(db_path=DEFAULT_DB, entries=None):
    entries = entries if entries is not None else load()
    db = sqlite3.connect(db_path)
    with db:
        db.executescript(SCHEMA)
        for e in entries:
            m = e.get('metric') or {}
            db.execute('INSERT INTO gallery VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (
                e['id'], e['title'], e['kind'], e['status'], e['reach'], e['source'], e['evidence'],
                ', '.join(e.get('found_by', [])), m.get('name'), m.get('before'), m.get('after'), m.get('unit'),
                round(gain(e), 2), score(e), e['input'].get('lang'), e['input']['code'], e['output'].get('lang'),
                e['output']['code'], e.get('notes'), e['provenance'], e.get('date')))
            for i, c in enumerate(e['commands']):
                db.execute('INSERT INTO gallery_command VALUES (?,?,?,?,?,?)',
                           (e['id'], i, c['cmd'], c['expect'], c.get('where', 'santa'), ', '.join(c.get('needs', []))))
    db.close()
    return len(entries)


def export(entries=None):
    entries = entries if entries is not None else load()
    out = []
    for e in ranked(entries):
        x = dict(e, score=score(e), gain=round(gain(e), 2))
        if e.get('kernels'):
            x['kernels'] = dict(e['kernels'], input_code=kernel_code(e, 'input'), output_code=kernel_code(e, 'output'))
        if e.get('gpu'):                          # GPU outputs of gpu-* entries, shown as extra views on the page
            x['gpu'] = [dict(g, code=open(os.path.join(ROOT, g['path'])).read()) for g in e['gpu']]
        out.append(x)
    return {'scoring': 'score = E * (A * G + R); see santa/gallery.py', 'entries': out}


def html_page(entries=None, template=os.path.join(ROOT, 'web', 'gallery.html')):
    import datetime
    data = dict(export(entries), generated=datetime.date.today().isoformat())
    text = json.dumps(data, ensure_ascii=False).replace('</', '<\\/')     # keep </script> out of the JSON
    page = open(template).read()
    assert '/*GALLERY*/' in page, template + ' has no /*GALLERY*/ slot'
    run_js = os.path.join(os.path.dirname(template), 'gpu_run.js')        # the in-browser GPU checks
    if '/*GPU_RUN*/' in page and os.path.exists(run_js):
        js = open(run_js).read()
        assert '</script' not in js.lower()
        page = page.replace('/*GPU_RUN*/', js)
    return page.replace('/*GALLERY*/', text)



# ---------------------------------------------------------------- assembly for each target

TARGETS = {
    'x86_64': {'label': 'x86-64', 'flags': ['--target=x86_64-linux-gnu', '-march=x86-64-v3']},
    'aarch64': {'label': 'Apple M2 (AArch64)', 'flags': ['--target=arm64-apple-macos13', '-mcpu=apple-m2']},
    'wasm': {'label': 'WebAssembly', 'flags': ['--target=wasm32', '-msimd128']},
}
COMMON = ['-S', '-o', '-', '-x', 'c', '-', '-ffreestanding', '-fno-asynchronous-unwind-tables', '-fno-stack-protector',
          '-fno-unwind-tables', '-fomit-frame-pointer']


def clean_asm(text, target):
    """the instructions and labels of the functions, without assembler directives and comments"""
    import re
    out = []
    for line in text.split('\n'):
        # comments: '#' on x86 and in wasm text; ';' and '//' on Apple AArch64, where '#' starts an immediate
        line = re.sub(r'\s*(;|//).*$' if target == 'aarch64' else r'\s*#.*$', '', line.rstrip())
        t = line.strip()
        if not t or (t.startswith('.') and not re.match(r'^\.?L\w*:', t)) or t.startswith('end_function'):
            continue
        if re.match(r'^(\.L|L)\w*:$', t) and not re.match(r'^\.?LBB', t):
            continue                                    # data and function-end labels; keep branch targets
        if t.endswith(':'):
            out.append(t)
        else:
            out.append('    ' + ' '.join(t.split()))
    # a label with no instruction after it (a table whose .quad lines were dropped) says nothing: drop it
    out = [l for i, l in enumerate(out) if not (l.endswith(':') and (i + 1 == len(out) or out[i + 1].endswith(':')))]
    return '\n'.join(out)


def count_insns(asm):
    return sum(1 for l in asm.split('\n') if l.startswith('    '))


def compile_kernel(src, target, opt='-O2', cc=None):
    cc = cc or os.environ.get('CLANG', 'clang')
    r = subprocess.run([cc, opt, *TARGETS[target]['flags'], *COMMON], input=src, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f'{target}: ' + r.stderr.strip().split('\n')[0])
    return clean_asm(r.stdout, target)


def compiler_version(cc=None):
    cc = cc or os.environ.get('CLANG', 'clang')
    try:
        return subprocess.run([cc, '--version'], capture_output=True, text=True).stdout.split('\n')[0].strip()
    except OSError:
        return None


def asm_for(e, cc=None):
    k = e.get('kernels')
    if not k or k.get('asm') is False:          # whole programs (setup + kernel): the C files are the point
        return None
    res = {}
    for t in TARGETS:
        if not target_ok(t, cc):
            continue                                   # Apple clang has no wasm32 target, for one
        res[t] = {}
        for side in ('input', 'output'):
            if k.get(side):
                code = compile_kernel(kernel_code(e, side), t, k.get(side + '_opt', '-O2'), cc)
                res[t][side] = {'code': code, 'insns': count_insns(code)}
    return res


_TARGET_OK = {}


def target_ok(t, cc=None):
    """can this compiler emit assembly for target t at all (a one-line function)?"""
    cc = cc or os.environ.get('CLANG', 'clang')
    if (t, cc) not in _TARGET_OK:
        r = subprocess.run([cc, '-O2', *TARGETS[t]['flags'], *COMMON], input='int f(int x) { return x + 1; }\n',
                           capture_output=True, text=True)
        _TARGET_OK[(t, cc)] = r.returncode == 0
    return _TARGET_OK[(t, cc)]


# ---------------------------------------------------------------- reproducing an entry

def have(need):
    if need == 'lean':
        return bool(shutil.which('lake'))
    if need == 'wabt':
        if not shutil.which('wasm2wat'):
            return False
        try:
            from . import wasm
            wasm.tool('wasm2wat')            # also refuses a wabt older than santa needs
            return True
        except SystemExit:
            return False
    if need == 'valgrind':
        return bool(shutil.which('valgrind'))
    if need in ('x86_64', 'aarch64'):              # a finding read from this machine's own bench file
        import platform
        m = platform.machine().lower()
        return (m in ('arm64', 'aarch64')) if need == 'aarch64' else m in ('x86_64', 'amd64')
    if need in ('avx512bf16', 'avx512fp16'):        # f32-to-bf16 and twosum compare with these instructions
        try:
            flags = open('/proc/cpuinfo').read()
        except OSError:
            return False
        return need.replace('avx512', 'avx512_') in flags.split()
    if need in ('webgpu', 'metal'):          # gpu-* entries: a WebGPU adapter (software counts) / a Metal device
        try:
            from santa import gpu
        except Exception:
            return False
        if need == 'metal' and sys.platform == 'darwin' and shutil.which('uv'):
            return True                          # the command brings PyObjC and wgpu itself, through uv
        return bool(gpu.webgpu() if need == 'webgpu' else gpu.metal())
    if need == 'basisu':                     # basisu-* entries compare against a Basis Universal clone
        d = os.environ.get('BASISU_DIR', '')
        return bool(d) and os.path.exists(os.path.join(d, 'transcoder', 'basisu_transcoder.cpp'))
    if need == 'graphblas':                  # gpu-bfs / gpu-tricount compare against a GraphBLAS build in the user's clone
        d = os.path.expanduser(os.environ.get('GRAPHBLAS_DIR', '~/agent/github/GraphBLAS'))
        return any(os.path.exists(os.path.join(d, 'build_santa', f)) for f in ('libgraphblas.dylib', 'libgraphblas.so'))
    if need == 'slothy':                     # slothy-verified: a SLOTHY clone, OR-Tools, sympy, z3 and an arm64 assembler
        try:
            from santa import slothy_bridge
            slothy_bridge.slothy_dir()
            for m in ('ortools', 'sympy', 'z3'):
                __import__(m)
        except (Exception, SystemExit):
            return False
        return bool(shutil.which('clang'))
    if need == 'pyarrow':                    # bitunpack5 links against the libarrow in the pyarrow wheel
        try:
            __import__('pyarrow')
            return True
        except ImportError:
            return False
    if need == 'exact-extractor':
        for mod in ('ortools', 'highspy'):
            try:
                __import__(mod)
                return True
            except ImportError:
                pass
        return False
    return False


def run_command(c, scratch, timeout=900):
    """(status, output): status ok, FAILED (the expected text is missing), skipped (needs, where or a missing tool)"""
    where = c.get('where', 'santa')
    if where == 'queue':
        return 'skipped', 'runs on the Mac queue (hardware timing or hours): not run here'
    missing = [n for n in c.get('needs', []) if not have(n)]
    if missing:
        return 'skipped', 'needs ' + ', '.join(missing)
    if where == 'advent_of_lean' and not os.path.isdir(os.path.join(ROOT, '..', 'advent_of_lean')):
        return 'skipped', 'needs ../advent_of_lean beside this repository'
    cmd = c['cmd']
    if cmd.startswith('santa '):
        cmd = f'{shlex_quote(sys.executable)} -m santa ' + cmd[len('santa '):]
    cwd = os.path.join(ROOT, 'lean') if where == 'lean' else scratch
    env = dict(os.environ, PYTHONPATH=ROOT, SANTA_ROOT=ROOT)
    try:
        r = subprocess.run(cmd, shell=True, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 'FAILED', f'timed out after {timeout} s'
    out = r.stdout + r.stderr
    if c['expect'] in out:
        return 'ok', out
    gone = re.search(r'^MISSING TOOL: .*', out, re.M)          # the command says so itself, whatever `needs` lists
    return ('skipped', gone.group(0)) if gone else ('FAILED', out)


def shlex_quote(s):
    import shlex
    return shlex.quote(s)


def scratch_dir():
    """a directory holding this repo's examples/ and experiments/ (links), with ../advent_of_lean beside it"""
    top = tempfile.mkdtemp(prefix='santa_gallery_')
    work = os.path.join(top, 'work')
    os.makedirs(work)
    for d in ('examples', 'experiments', 'santa'):         # santa/: specs such as santa/layout_specs
        os.symlink(os.path.join(ROOT, d), os.path.join(work, d))
    aol = os.path.join(ROOT, '..', 'advent_of_lean')
    if os.path.isdir(aol):
        os.symlink(os.path.abspath(aol), os.path.join(top, 'advent_of_lean'))
    return work


def check(ids=None, entries=None, log=print):
    entries = entries if entries is not None else load()
    todo = [e for e in entries if not ids or e['id'] in ids]
    if ids and len(todo) != len(set(ids)):
        raise SystemExit(f'santa gallery: unknown id(s): {sorted(set(ids) - {e["id"] for e in entries})}')
    results = []
    for e in todo:
        scratch = scratch_dir()
        for c in e['commands']:
            st, out = run_command(c, scratch)
            results.append((e['id'], c['cmd'], st))
            log(f'{e["id"]}: {st}: {c["cmd"]}' + (f'  ({out})' if st == 'skipped' else ''))
            if st == 'FAILED':
                log('  expected: ' + c['expect'])
                log('  ' + '\n  '.join(out.strip().split('\n')[-8:]))
    return results


# ---------------------------------------------------------------- the command

def show(e):
    m = e.get('metric')
    lines = [f'{e["title"]}  [{e["id"]}]', f'score {score(e)}: E {EVIDENCE[e["evidence"]]} ({e["evidence"]}), '
             f'G {gain(e):.1f}, A {0.5 if e["status"] == "lead" else 1}, R {REACH[e["reach"]]} ({e["reach"]})',
             f'{e["kind"]}, {e["status"]}; found by {", ".join(e.get("found_by", []))}; {e["source"]}']
    if m:
        lines.append(f'{m["name"]}: {m["before"]:g} -> {m["after"]:g} {m["unit"]}' + (' (model)' if m.get('model') else '')
                     + (f'; {m["measured"]}' if m.get('measured') else ''))
    for side in ('input', 'output'):
        lines.append(f'{side} ({e[side].get("lang", "")}):')
        lines += ['    ' + l for l in e[side]['code'].split('\n')]
    lines.append('reproduce:')
    for c in e['commands']:
        lines.append(f'    $ {c["cmd"]}' + (f'    # in {c["where"]}' if c.get('where', 'santa') != 'santa' else '')
                     + (f'    # needs {", ".join(c["needs"])}' if c.get('needs') else ''))
        lines.append(f'      prints: {c["expect"]}')
    if e.get('notes'):
        lines.append('notes: ' + e['notes'])
    lines.append('numbers from: ' + e['provenance'])
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa gallery', description=__doc__.split('\n\n')[0])
    ap.add_argument('--file', default=GALLERY, help='the gallery source (default docs/gallery.json)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('list')
    p.add_argument('--kind')
    p.add_argument('--top', type=int)
    p = sub.add_parser('show')
    p.add_argument('id')
    p = sub.add_parser('build')
    p.add_argument('--db', default=os.environ.get('SANTA_STATS_DB', DEFAULT_DB))
    p = sub.add_parser('export')
    p.add_argument('--json')
    p.add_argument('--html')
    p = sub.add_parser('check')
    p.add_argument('ids', nargs='*')
    p = sub.add_parser('asm')
    p.add_argument('ids', nargs='*')
    p.add_argument('--write', action='store_true', help='store the assembly in the gallery source')
    a = ap.parse_args(argv)
    entries = load(a.file)
    if a.cmd == 'list':
        rows = [e for e in ranked(entries) if not a.kind or e['kind'] == a.kind][:a.top]
        for e in rows:
            print(f'{score(e):5.1f}  {e["kind"]:9s} {e["evidence"]:19s} {e["id"]:24s} {e["title"]}')
        return 0
    if a.cmd == 'show':
        e = next((e for e in entries if e['id'] == a.id), None)
        if e is None:
            print(f'santa gallery: no entry {a.id!r}')
            return 2
        print(show(e))
        return 0
    if a.cmd == 'build':
        n = build(a.db, entries)
        print(f'santa gallery: {n} entries in {a.db} (tables gallery, gallery_command; view gallery_ranked)')
        return 0
    if a.cmd == 'export':
        text = json.dumps(export(entries), indent=1, ensure_ascii=False)
        if a.html:
            open(a.html, 'w').write(html_page(entries))
            print(f'santa gallery: {len(entries)} entries written to {a.html}')
        if a.json:
            open(a.json, 'w').write(text + '\n')
            print(f'santa gallery: {len(entries)} entries written to {a.json}')
        elif not a.html:
            print(text)
        return 0
    if a.cmd == 'asm':
        return cmd_asm(a, entries)
    res = check(a.ids or None, entries)
    bad = sum(1 for r in res if r[2] == 'FAILED')
    print(f'santa gallery check: {sum(r[2] == "ok" for r in res)} ok, {bad} failed, '
          f'{sum(r[2] == "skipped" for r in res)} skipped')
    return 1 if bad else 0


def cmd_asm(a, entries):
    ver = compiler_version()
    if not ver:
        print('MISSING TOOL: clang')
        return 2
    todo = [e for e in entries if (not a.ids or e['id'] in a.ids) and e.get('kernels') and e['kernels'].get('asm') is not False]
    missing = [TARGETS[t]['label'] for t in TARGETS if not target_ok(t)]
    if missing:
        print(f'santa gallery: {ver} cannot build for {", ".join(missing)}: those columns are skipped')
    for e in todo:
        e['asm'] = asm_for(e)
        e['asm_by'] = ver + ' -O2 (' + ', '.join(f'{v["label"]}: {" ".join(v["flags"])}' for v in TARGETS.values()) + ')'
        row = []
        for t, v in e['asm'].items():
            ins = v.get('input', {}).get('insns')
            outs = v.get('output', {}).get('insns')
            row.append(f'{TARGETS[t]["label"]} ' + (f'{ins} -> {outs}' if outs is not None else f'{ins}'))
        print(f'{e["id"]:24s} ' + '; '.join(row))
    if a.write:
        doc = json.load(open(a.file))
        by = {e['id']: e for e in todo}
        for e in doc['entries']:
            if e['id'] in by:
                old = e.get('asm') or {}
                e['asm'] = dict(old, **by[e['id']]['asm'])  # keep targets this compiler cannot build
                e['asm_by'] = by[e['id']]['asm_by']
        open(a.file, 'w').write(json.dumps(doc, indent=2, ensure_ascii=False) + '\n')
        print(f'santa gallery: assembly for {len(todo)} entries written to {a.file} ({ver})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
