"""santa timings: measured Apple M2 Ultra timings that ship with SANTA, so code can be tuned for that machine from any other. AI-assisted (Claude), human
review required.

    python3 -m santa timings                        what is in the file
    python3 -m santa timings fmla umulh             every form of these instructions: how many a cycle, and the cycles from each input to the result
    python3 -m santa timings LOOP.s [--label L]     the instructions of a loop, one by one, with their timings, and where LLVM's model of the M2 is wrong
    python3 -m santa timings --wrong                the instructions LLVM's model gets most wrong
    python3 -m santa timings --costs                what a parallel step, a message, a miss and a trip to the GPU cost there
    python3 -m santa timings measure --json OUT     time this machine instead (AArch64 only; one to three minutes)
    --core P|E                                      the fast cores (the default) or the efficiency cores

The file is santa/machines/m2_ultra.sqlite, read-only, built by `santa timings build` from text kept in the repository: machines/m2_ultra_timings.json
(santa timings measure), docs/parallel_m2ultra.json, docs/gpu_costs_m2ultra.json,
docs/gpu_machine_m2ultra.json and machines/m2_slothy.json. `santa sched` (profile m2) and
`santa mca --cpu apple-m2 --warn` read it too.

How to read a number. "rate" is cycles per instruction when nothing waits: 0.25 is four at once. "from A" is the cycles from input A to the result. When the
result lands in another kind of register, or in the flags, a second instruction has to bring it back: the number is then for both together ("+ fmov").
Everything in memory hits the first-level cache. All of it was measured on one M2 Ultra; another M2 has the same cores, but not the same caches, clock,
core count or GPU. Other chips differ. It chooses what to try; a run on the real machine still decides.
"""
import argparse
import json
import os
import re
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DB = os.path.join(HERE, 'machines', 'm2_ultra.sqlite')
TEXT = os.path.join(ROOT, 'machines', 'm2_ultra_timings.json')
RECORDS = {**{k: os.path.join(ROOT, 'docs', f'{k}_m2ultra.json') for k in ('gpu_costs', 'gpu_machine', 'parallel')}, 'slothy': os.path.join(ROOT, 'machines', 'm2_slothy.json')}
SCHEMA = """
CREATE TABLE about (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE timing (core TEXT NOT NULL, form TEXT NOT NULL, what TEXT NOT NULL, via TEXT NOT NULL, cycles REAL NOT NULL, low REAL NOT NULL, high REAL NOT NULL,
  llvm REAL, PRIMARY KEY (core, form, what)) WITHOUT ROWID;
CREATE TABLE fact (core TEXT NOT NULL, fact TEXT NOT NULL, value REAL NOT NULL, unit TEXT NOT NULL, UNIQUE (core, fact));
CREATE TABLE record (name TEXT PRIMARY KEY, json TEXT NOT NULL);
"""


def build(path=DB, log=print):
    j = json.load(open(TEXT))
    tmp = path + '.new'
    if os.path.exists(tmp):
        open(tmp, 'w').close()
    db = sqlite3.connect(tmp)
    db.executescript('PRAGMA journal_mode=MEMORY;' + SCHEMA)
    db.executemany('INSERT INTO about VALUES (?,?)', [(k, str(j[k])) for k in ('about', 'machine', 'system', 'llvm_mca', 'date')])
    db.executemany('INSERT INTO timing VALUES (:core,:form,:what,:via,:cycles,:low,:high,:llvm)', j['rows'])
    db.executemany('INSERT INTO fact VALUES (:core,:fact,:value,:unit)', j['facts'])
    db.executemany('INSERT INTO record VALUES (?,?)', [(k, json.dumps(json.load(open(p)), separators=(',', ':'))) for k, p in sorted(RECORDS.items())])
    db.commit()
    db.execute('VACUUM')
    db.close()
    os.replace(tmp, path)
    log(f'{path}: {len(j["rows"])} timings, {os.path.getsize(path) // 1024} KB')


_DB = None


def db():
    global _DB
    if _DB is None:
        if not os.path.exists(DB):
            raise SystemExit(f'santa timings: {DB} is missing; `santa timings build` makes it from a source tree')
        _DB = sqlite3.connect('file:' + DB.replace('%', '%25').replace('?', '%3f').replace('#', '%23') + '?mode=ro&immutable=1', uri=True)
        _DB.row_factory = sqlite3.Row
    return _DB


def record(name):
    """a whole measured record: gpu_costs, gpu_machine, parallel or slothy"""
    return json.loads(db().execute('SELECT json FROM record WHERE name = ?', (name,)).fetchone()[0])


# ---------------------------------------------------------------- from an instruction to its form
ZERO = re.compile(r'\b([xw])zr\b')
ALIAS = {'b.hs': 'b.cs'}


def key(text, amounts=True):
    """an instruction without its register numbers and constants: 'fmla v1.4s, v2.4s, v3.s[1]' and the form 'fmla v.4s,v.4s,v.s[1]' give the same"""
    t = text.strip().lower().replace('\t', ' ')
    mn, _, ops = t.partition(' ')
    m = re.match(r'^([a-z0-9]+)\.(\d+[bhsdq]|[bhsdq])$', mn)              # Apple's spelling: fmla.4s v0, v1, v2
    if m:
        ops = re.sub(r'\bv(\d+)\b(?!\.)', rf'v\1.{m.group(2)}', ops)
        mn = m.group(1)
    ops = re.sub(r'\s*,\s*', ',', ops.strip())
    ops = re.sub(r'\bv(\d+)(\.\d+[bhsdq])-v(\d+)\2', lambda g: ','.join(f'v{i}{g.group(2)}' for i in range(int(g.group(1)), int(g.group(3)) + 1)), ops)
    ops = ZERO.sub(r'\g<1>9', re.sub(r'\bw?sp\b', 'x9', re.sub(r'\bfp\b', 'x29', re.sub(r'\blr\b', 'x30', ops))))
    ops = re.sub(r'\b([wxvqdshb])\d{1,2}\b', r'\1', ops)
    ops = re.sub(r'\[(\d+)\]', '[i]', ops)
    ops = re.sub(r',(eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le|al)$', ',cond', ops)
    ops = re.sub(r'\b(lsl|lsr|asr|ror|uxtw|sxtw|uxtx|sxtx|msl) #?(\d+)', (lambda g: f'{g.group(1)} {g.group(2)}') if amounts else r'\1 k', ops)
    ops = re.sub(r'(?<![\w.])#?-?(0x[0-9a-f]+|\d+(\.\d+)?(e[+-]?\d+)?)(?![\w.])', '#', ops) if not amounts else \
        re.sub(r'(?<![\w. ])#?-?(0x[0-9a-f]+|\d+(\.\d+)?(e[+-]?\d+)?)(?![\w.])', '#', ops)
    ops = re.sub(r'\[x,#\]', '[x]', ops)
    return mn, ops


def form_key(form, amounts=True):
    return key(re.sub(r'\b([wxvqdshb])([DMEFGANBC])?\b(?!\s*(ish))', r'\g<1>1', form), amounts)


_INDEX = {}


def index(core='P'):
    """{key: {'form', 'rate', 'from X'...}}"""
    if core not in _INDEX:
        by = {}
        for r in db().execute('SELECT * FROM timing WHERE core = ?', (core,)):
            by.setdefault(r['form'], {})[r['what']] = dict(r)
        d = {}
        for amounts in (False, True):                                     # the exact shift amount where it was timed, else any
            for f in FORM_ORDER(by):
                d.setdefault((amounts, *form_key(f, amounts)), (f, by[f]))
        _INDEX[core] = d
    return _INDEX[core]


def FORM_ORDER(by):
    return [f for f, w in by.items() if 'rate' in w]


SAME = {'cset': 'cset', 'csetm': 'cset', 'mvn': 'mvn', 'negs': 'subs', 'ngc': 'sbc', 'bics': 'ands', 'umsubl': 'umaddl', 'smsubl': 'smaddl', 'umnegl': 'umull',
        'smnegl': 'smull', 'ldur': 'ldr', 'stur': 'str', 'ldnp': 'ldp', 'stnp': 'stp', 'movz': 'mov', 'movn': 'mov', 'fnmsub': 'fnmadd', 'umov': 'umov', 'ins': 'mov'}


def lookup(mn, ops, core='P'):
    """(form, {what: row}) for an instruction, or None. A near relative stands in where the exact form was not timed (cinc for csinc)."""
    d = index(core)
    o = ops.split(',')
    if mn in ('cinc', 'cneg', 'cinv') and len(o) == 3:                     # short for csinc, csneg, csinv with one register twice
        mn, ops = {'cinc': 'csinc', 'cneg': 'csneg', 'cinv': 'csinv'}[mn], ','.join([o[0], o[1], o[1], o[2]])
    if '[' in ops:                                                         # a moved pointer is an addition beside the access
        ops = re.sub(r'\]\s*,\s*#?-?\w+\s*$', ']', ops.strip()).rstrip('!')
    for m in (mn, SAME.get(mn)):
        if not m:
            continue
        for amounts in (True, False):
            k = key(m + ' ' + ops, amounts)
            if (amounts, *k) in d:
                return d[(amounts, *k)]
        k = key(m + ' ' + ops, False)
        if k[1].startswith('w'):                                           # the 32-bit form, timed as 64-bit
            k2 = (False, k[0], re.sub(r'\bw\b', 'x', k[1]))
            if k2 in d:
                return d[k2]
        if '.' in k[1]:                                                    # half a register, timed as a whole one
            full = {'8b': '16b', '4h': '8h', '2s': '4s'}
            k2 = (False, k[0], re.sub(r'\.(8b|4h|2s)\b', lambda g: '.' + full[g.group(1)], k[1]))
            if k2 in d:
                return d[k2]
    return None


def latency(mn, ops, core='P'):
    """cycles from the slowest input to the result of an instruction, or None when it was not timed directly (only together with another)"""
    r = lookup(mn, ops, core)
    if not r:
        return None
    v = [w['cycles'] for k, w in r[1].items() if k.startswith('from ') and k != 'from flags' and not w['via']]
    if not v and mn.startswith('ld') and re.match(r'^[wx]\d', ops) and not mn.startswith(('lda', 'ldx', 'ldp', 'ldn')) and 'rate' in r[1]:
        f, k = ('x,[x,x]', 'from the index') if re.search(r'\[[^]]*,\s*[wx]', ops) else ('x,[x]', 'from the address')
        v = [index(core)[(False, 'ldr', f)][1][k]['cycles']]                # an integer load of any width
    return max(v) if v else None


def late(mn, ops, reg, core='P'):
    """how many cycles after an instruction starts it needs register number reg: a multiply-add takes its running total last. 0 when it wasn't timed."""
    r = lookup(mn, ops, core)
    if not r or '[' in ops:
        return 0
    v = {k[5:]: w['cycles'] for k, w in r[1].items() if k.startswith('from ') and len(k) == 6 and not w['via']}
    regs = [int(x) for x in re.findall(r'\b[wxvqdshb](\d+)\b', ops.lower())]
    names = (['M'] if 'M' in v else ['']) + [l for l in 'ANBC' if l in v]
    if len(regs) != len(names) or not v:
        return 0
    mine = [v[l] for l, n in zip(names, regs) if l and n == reg]
    return max(0, round(max(v.values())) - round(max(mine))) if mine else 0


def off(row, rel=0.25, absolute=0.3):
    """is LLVM's number for a row off by a quarter or more (and by enough to matter)?"""
    a, b = row['cycles'], row['llvm']
    return b is not None and abs(a - b) / max(a, 0.01) >= rel and abs(a - b) >= (absolute if row['what'] != 'rate' else 0.1)


def warnings(text, core='P'):
    """[(instruction, what, measured, LLVM's)] for the AArch64 instructions in assembly text whose timing LLVM's apple-m2 model gets wrong"""
    out, seen = [], set()
    for l in text.split('\n'):
        l = re.sub(r'\s*(//|;|@ ).*$', '', l).strip()
        p = l.split(None, 1)
        if len(p) < 2 or l.endswith(':') or l.startswith(('.', '#')):
            continue
        r = lookup(p[0], p[1], core)
        if not r or r[0] in seen:
            continue
        seen.add(r[0])
        bad = [w for w in r[1].values() if off(w)]
        if bad:
            w = max(bad, key=lambda w: abs(w['cycles'] - w['llvm']))
            out.append((r[0], w['what'] + (f' + {w["via"]}' if w['via'] else ''), w['cycles'], w['llvm']))
    return out


# ---------------------------------------------------------------- what it prints
def show_rows(rows, log=print):
    by = {}
    for r in rows:
        if r not in by.setdefault(r['form'], []):
            by[r['form']].append(r)
    log(f'{"":36s}{"a cycle":>8s}   cycles to the result')
    for f, rs in by.items():
        rate = next((r for r in rs if r['what'] == 'rate'), None)
        cells = [f'{r["what"]} {r["cycles"]:.1f}' + (f' (+ {r["via"]})' if r['via'] else '') if r['what'].startswith('from ') else f'{r["cycles"]:.1f}: {r["what"]}' for r in rs if r is not rate]
        log(f'{f:36s}{per_cycle(rate):>8s}   ' + ', '.join(cells))


def per_cycle(r):
    """how many a cycle: a range when runs differ (some three-input instructions go four or two at a time)"""
    if r is None:
        return ''
    return f'{1 / r["high"]:.1f}-{1 / r["low"]:.1f}' if r['high'] > 1.4 * r['low'] else f'{1 / r["cycles"]:.1f}'


def summary(log=print):
    a = dict(db().execute('SELECT key, value FROM about').fetchall())
    n = db().execute("SELECT count(DISTINCT form) FROM timing").fetchone()[0]
    log(f'{a["machine"]}, {a["system"]}, measured {a["date"]}: {n} instruction forms on the fast (P) and efficiency (E) cores')
    f = {(r['core'], r['fact']): r for r in db().execute('SELECT * FROM fact ORDER BY rowid')}
    for name in dict.fromkeys(k[1] for k in f):
        log(f'  {name:24s}' + '   '.join(f'{c} {f[c, name]["value"]:g} {f[c, name]["unit"]}' for c in 'PE' if (c, name) in f))
    log('Try: santa timings fmla    santa timings LOOP.s    santa timings --wrong    santa timings --costs')


def costs(log=print):
    p = record('parallel')
    log('One parallel step (hand the work out, wait for the last), microseconds:')
    ways = list(dict.fromkeys(r['way'] for r in p['step_cost_ns']))
    ts = sorted({r['workers'] for r in p['step_cost_ns']})
    v = {(r['way'], r['workers']): r['ns'] for r in p['step_cost_ns']}
    log(f'  {"workers":10s}' + ''.join(f'{t:>10d}' for t in ts))
    for w in ways:
        log(f'  {w:10s}' + ''.join(f'{v[w, t] / 1000:10.2f}' if (w, t) in v else f'{"":10s}' for t in ts))
    log('One message, one way, nanoseconds:')
    for r in p['probe']:
        if r['probe'] == 'one way':
            log(f'  {r["route"]:28s} between {r["between"]:10s} {r["ns"]:9.0f}')
    log('The GPU:')
    for r in p['gpu_waiting']:
        log(f'  {r["what"]:58s} {r["ns"]:10.0f} ns per {r["per"]}')


def loop(path, label, core, log=print):
    from . import sched
    text = open(path).read()
    loops = sched.source_loops(text)
    body = next((b for l, b in loops if not label or l == label), None)
    if body is None:
        body = [x for x in (sched.strip(l).strip() for l in text.split('\n')) if x and not x.startswith('.') and not x.endswith(':')]
    missing = 0
    log(f'{"":44s}{"a cycle":>8s}  cycles to the result')
    for l in body:
        p = l.split(None, 1)
        r = lookup(p[0], p[1] if len(p) > 1 else '', core)
        if not r or 'rate' not in r[1]:
            missing += not re.match(r'^(b|cb|tb)', p[0])
            log(f'{l:44s}{"":8s}  ' + ('a branch' if re.match(r'^(b|cb|tb)', p[0]) else 'not timed'))
            continue
        w = r[1]
        cells = ', '.join(f'{k} {x["cycles"]:.1f}' + (f' (+ {x["via"]})' if x['via'] else '') for k, x in w.items() if k != 'rate')
        bad = [x for x in w.values() if off(x)] if core == 'P' else []
        note = '   LLVM: ' + ', '.join(f'{x["what"]} {x["llvm"]:g}' for x in bad) if bad else ''
        log(f'{" ".join(l.split()):44s}{per_cycle(w["rate"]):>8s}  {cells}{note}')
    if missing:
        log(f'{missing} instruction(s) were not timed.')
    log('Now: santa sched FILE --profile m2 finds the best schedule with these latencies.')
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['build']:
        build()
        return 0
    if argv[:1] == ['measure']:
        ap = argparse.ArgumentParser(prog='santa timings measure')
        ap.add_argument('--json', required=True)
        ap.add_argument('--no-llvm', action='store_true')
        ap.add_argument('--runs', type=int, default=5, help='the middle of this many runs (default 5)')
        a = ap.parse_args(argv[1:])
        from . import timings_probe
        r = timings_probe.measure(a.json, not a.no_llvm, a.runs)
        for f in r['facts']:
            print(f'  {f["core"]} {f["fact"]:24s} {f["value"]:g} {f["unit"]}')
        return 0
    ap = argparse.ArgumentParser(prog='santa timings', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', nargs='*', help='instruction names, or one assembly file')
    ap.add_argument('--label')
    ap.add_argument('--core', choices=('P', 'E'), default='P')
    ap.add_argument('--wrong', action='store_true')
    ap.add_argument('--costs', action='store_true')
    a = ap.parse_args(argv)
    if a.costs:
        costs()
        return 0
    if a.wrong:
        rows = [r for r in db().execute("SELECT * FROM timing WHERE core = 'P' AND llvm IS NOT NULL AND (what = 'rate' OR what LIKE 'from _')") if off(r)]
        n = db().execute("SELECT count(*) FROM timing WHERE core = 'P' AND llvm IS NOT NULL AND (what = 'rate' OR what LIKE 'from _')").fetchone()[0]
        ver = db().execute("SELECT value FROM about WHERE key = 'llvm_mca'").fetchone()[0]
        print(f'LLVM {ver}, -mcpu=apple-m2: {len(rows)} of {n} timings are a quarter or more off. The worst 40:')
        print(f'{"":36s}{"":26s}{"measured":>9s}{"LLVM":>8s}')
        for r in sorted(rows, key=lambda r: -abs(r['cycles'] - r['llvm']) / min(r['cycles'], max(r['llvm'], 0.05)))[:40]:
            print(f'{r["form"]:36s}{r["what"] + (" + " + r["via"] if r["via"] else ""):26s}{r["cycles"]:9.2f}{r["llvm"]:8.2f}')
        return 0
    if not a.what:
        summary()
        return 0
    if len(a.what) == 1 and os.path.isfile(a.what[0]):
        return loop(a.what[0], a.label, a.core)
    found = 0
    rows = []
    for w in a.what:
        got = db().execute("SELECT * FROM timing WHERE core = ? AND (form = ? OR form LIKE ? OR form LIKE ?)", (a.core, w, w + ' %', '% ' + w + ' %')).fetchall()
        rows += got
        if not got:
            print(f'{w}: not timed')
    if rows:
        show_rows(rows)
    return 0 if rows else 1


if __name__ == '__main__':
    sys.exit(main())
