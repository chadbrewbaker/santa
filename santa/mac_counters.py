"""santa native counters on a Mac: the processor's own counts of cache misses, mispredicted branches and stalls, without root.
AI-assisted (Claude), human review required.

    python3 -m santa native counters [--mode bottlenecks,cache,branches] [--json OUT] -- CMD ARGS...
    python3 -m santa native counters --modes              the modes this Mac has
    python3 -m santa native memory -- CMD ARGS...         bytes to and from memory, by processor and GPU, while CMD runs

Needs Xcode: Instruments may read the counters for a program it starts. One run of CMD for each mode. The mode is chosen by a line of JSON
in a copy of the user's own "CPU Counters" template (undocumented: a new Xcode can change it, and then this says so instead of guessing).
Counts are exact totals over the program's own code (user mode); which loop they belong to comes from samples a millisecond apart, so take
that part as shares. Every recording goes to a folder of its own and is deleted at the end: they are large, about 100 to 400 MB while a
run lasts. With less than 2 GB free nothing is recorded.
"""
import collections
import glob
import json
import os
import plistlib
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from .native_prof import WARN

HERE = os.path.dirname(os.path.abspath(__file__))
SHORT = {'cache': 'l1d_miss_sampling', 'branches': 'discarded_sampling', 'tlb': 'data_address_translation_metrics', 'l1d': 'l1d_metrics', 'simd': 'simd_fp_unit_instructions',
         'calls': 'call_branch_instructions', 'splits': 'l1_data_request_characteristics', 'frontend': 'delivery', 'stalls': 'processing', 'jumps': 'discarded_indirect_sampling'}
WORDS = {'useful': 'useful work', 'processing': 'waiting for data or for earlier results', 'delivery': 'waiting for instructions', 'discarded': 'wrong guesses thrown away',
         'l1d_load_miss': 'loads that missed the first-level cache', 'l1d_store_miss': 'stores that missed the first-level cache', 'l1d_tlb_miss': 'loads and stores that missed the first-level TLB',
         'discarded_branch': 'mispredicted branches', 'discarded_cond_branch': 'of them conditional', 'discarded_other_branch': 'of them indirect jumps and returns',
         'discarded_memory': 'loads run too early (memory order)', 'cycle': 'cycles', 'l1d_tlb_access_spec': 'first-level TLB look-ups',
         'l1d_tlb_miss_spec': 'first-level TLB misses, wrong guesses included', 'l1d_tlb_fill_spec': 'first-level TLB entries filled', 'l2d_tlb_miss_spec': 'second-level TLB misses',
         'l2d_walk_spec': 'page table look-ups', 'simd_arithmetic': 'float and SIMD arithmetic', 'simd_load': 'float and SIMD loads', 'simd_store': 'float and SIMD stores',
         'ld_uop_spec': 'loads, wrong guesses included', 'st_uop_spec': 'stores, wrong guesses included', 'l1d_miss_ld_spec': 'loads that missed the first-level cache, wrong guesses included',
         'l1d_miss_st_spec': 'stores that missed it, wrong guesses included', 'l1d_writeback': 'lines written back from the first-level cache'}
RATIO = {'useful', 'processing', 'delivery', 'discarded'}
FREE = 2 << 30


def tools():
    """(xctrace, the user's template, folder with the analysis definitions) or None"""
    r = subprocess.run(['xcrun', '-f', 'xctrace'], capture_output=True, text=True) if shutil.which('xcrun') else None
    if not r or r.returncode:
        return None
    dev = r.stdout.strip().split('/Contents/')[0]
    t = glob.glob(dev + '/Contents/Applications/Instruments.app/Contents/Resources/templates/CPU Counters.tracetemplate') + \
        glob.glob(dev + '/Contents/Applications/Instruments.app/Contents/Packages/*/Contents/Templates/CPU Counters.tracetemplate')
    a = glob.glob(dev + '/Contents/SharedFrameworks/RecountDT.framework/Versions/A/Resources/Analysis')
    return (r.stdout.strip(), t[0], a[0]) if t and a else None


def modes(folder, chip=None):
    """{mode: (analysis, what it is)} for this chip"""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, '*.json'))):
        j = json.load(open(f))
        ok = [p for p in j.get('platforms', []) if chip is None or chip in p.get('platforms', [])]
        names = {n for p in ok for n in p.get('supported_mode_names', [])}
        for m in j.get('modes', []):
            if m['name'] in names:
                out[m['name']] = (j['name'], m.get('synopsis') or m.get('display_name', ''))
    return out


def chip():
    r = subprocess.run(['uname', '-v'], capture_output=True, text=True).stdout
    m = re.search(r'RELEASE_ARM64_T(\d+)', r)
    return f't{m.group(1)}' if m else None


def template(src, out, analysis, mode):
    p = plistlib.load(open(src, 'rb'))
    n = 0
    for i, x in enumerate(p['$objects']):
        if isinstance(x, bytes) and b'"selectedCountingMode"' in x:
            j = json.loads(x)
            j['selectedCountingMode'] = {'analysisMode': analysis, 'countingMode': mode}
            j['selectedCountingModeDisplayName'] = mode
            p['$objects'][i] = json.dumps(j, separators=(',', ':')).encode()
            n += 1
    if n != 1:
        raise SystemExit('santa native counters: this Xcode keeps the counter mode somewhere else; choose it once in Instruments (CPU Counters) and record there')
    with open(out, 'wb') as f:
        plistlib.dump(p, f, fmt=plistlib.FMT_BINARY)


def rows(text):
    """the rows of an exported table as {column: element}, references followed"""
    root = ET.fromstring(text)
    ids = {e.attrib['id']: e for e in root.iter() if 'id' in e.attrib}
    cols = None
    for node in root.iter('node'):
        s = node.find('schema')
        cols = [c.find('mnemonic').text for c in s] if s is not None and len(s) else cols
        for r in node.findall('row'):
            yield {k: ids[c.attrib['ref']] if 'ref' in c.attrib else c for k, c in zip(cols, r)}, ids


def totals(text):
    """{metric: its total, or for the four shares of the bottlenecks mode their mean over the cycles}"""
    at, s = collections.defaultdict(dict), collections.Counter()
    for r, _ in rows(text):
        if r['is-precise'].text == '1':                         # the 1 ms rows; the 10 ms rows say the same again
            at[r['timestamp'].text][r['metric-name'].text] = (int(r['metric-value-int'].text), float(r['metric-value-double'].text))
    cyc = 0
    for d in at.values():
        four = sum(d[m][1] for m in RATIO if m in d)
        c = d.get('cycle', (0, 0))[0]
        for m, (n, x) in d.items():
            if m in RATIO:
                if four:                                         # a millisecond holds the shares of every interval that touches it, added up: back to a whole
                    s[m] += x / four * c
            elif n or not x:                                     # other shares are left out: what they are shares of is not known here
                s[m] += n
        cyc += c if four else 0
    for m in RATIO & set(s):
        s[m] = s[m] / cyc if cyc else 0.0
    return dict(s)


def samples(prof):
    """{(thread, time): (binary, load address, leaf address, name, line)} from the time profile"""
    out = {}
    for r, ids in rows(prof):
        def at(e):
            return ids[e.attrib['ref']] if e is not None and 'ref' in e.attrib else e
        fr = at(at(r['stack']).find('backtrace')) if r['stack'].tag != 'sentinel' else None
        f = at(fr.find('frame')) if fr is not None else None
        if f is None:
            continue
        b, src = at(f.find('binary')), at(f.find('source'))
        line = ''
        if src is not None:
            path = at(src.find('path'))
            line = f'{os.path.basename(path.text or "")}:{src.attrib.get("line")}' if path is not None else ''
        out[(r['thread'].attrib.get('fmt'), int(r['time'].text))] = (b.attrib.get('path') if b is not None else '', int(b.attrib['load-addr'], 16) if b is not None else 0, int(f.attrib['addr'], 16) & ~1, f.attrib.get('name'), line)
    return out


def blame(raw, prof, tot):
    """[(name, line, share of cycles, instructions per cycle, {metric: count})]: the counts between two samples of a thread go to the function the second one found"""
    where, last, cols, acc = samples(prof), {}, collections.Counter(), collections.defaultdict(collections.Counter)
    for r, _ in sorted(rows(raw), key=lambda x: int(x[0]['time'].text)):
        e = next((x for x in r.values() if x.tag == 'pmc-events'), None)
        if e is None or not e.text or r['core-index'].tag == 'sentinel':
            continue
        th, core, t, v = r['thread'].attrib.get('fmt'), r['core-index'].text, int(r['time'].text), [int(x) for x in e.text.split()]
        old = last.get(th)
        last[th] = (core, t, v)
        w = where.get((th, t))
        if old and old[0] == core and w and t - old[1] < 5_000_000:
            for k, (a, b) in enumerate(zip(old[2], v)):
                if b >= a:
                    acc[(w[3], w[4], w[0])][k] += b - a
                    cols[k] += b - a
    # which column is which event is not written down: it is the one whose sum is the total
    named = {}
    f = cols[2] / tot['cycle'] if tot.get('cycle') and cols[2] else 1    # the samples miss the time between them: compare what is left
    for m, x in sorted(tot.items(), key=lambda kv: -kv[1]):
        if m in RATIO or x < 1000:
            continue
        k = min((c for c in cols if c > 1), key=lambda c: abs(cols[c] / f - x), default=None)
        if k is not None and abs(cols[k] / f - x) < .15 * x:
            named[m] = k
    allc = cols[0] or 1
    out = [(n, line, c[0] / allc, c[1] / max(1, c[0]), {m: round(c[k] / f) for m, k in named.items()}) for (n, line, _), c in acc.items()]
    return sorted(out, key=lambda x: -x[2])


def how_it_ended(toc):
    """what the recording says about the program's end, or '' if it ended well"""
    p = next(iter(re.findall(r'<process [^>]*type="launched"[^>]*>', toc)), '')
    st, why = (next(iter(re.findall(rf'{k}="([^"]*)"', p)), '') for k in ('return-exit-status', 'termination-reason'))
    if '<end-reason>Time limit' in toc:
        return 'the time limit of this recording'
    return '' if st in ('0', '') and why in ('exit(0)', '') else why or f'exit status {st}'


def one(tool, cmd, mode, analysis, limit=60):
    """(totals, blame, how the program ended if not well) of one run"""
    xc, tpl, _ = tool
    if shutil.disk_usage(tempfile.gettempdir()).free < FREE:
        raise SystemExit('santa native counters: less than 2 GB free on the disk, and a recording needs a few hundred MB: free some space first')
    d = tempfile.mkdtemp(prefix='santa_counters.')
    env = {**os.environ, 'TMPDIR': d}                             # Instruments leaves its raw file in TMPDIR and forgets it: here it goes with the folder
    before = set(glob.glob(os.path.join(tempfile.gettempdir(), 'instruments*.ktrace')))
    try:
        t, trace = os.path.join(d, 'm.tracetemplate'), os.path.join(d, 'r.trace')
        template(tpl, t, analysis, mode)
        r = subprocess.run([xc, 'record', '--quiet', '--template', t, '--time-limit', f'{limit}s', '--output', trace, '--launch', '--', *cmd], capture_output=True, text=True, env=env)
        if not os.path.exists(trace):
            raise SystemExit(f'santa native counters: Instruments did not record:\n{(r.stdout + r.stderr)[-1500:]}')

        def export(x):
            return subprocess.run([xc, 'export', '--input', trace, '--xpath', f'//trace-toc/run/data/table[{x}]'], capture_output=True, text=True, env=env).stdout
        agg = export('''contains(@swift-table,'"MetricAggregationForProcess(')''')
        tot = totals(agg) if '<row' in agg else {}
        raw, prof = export('@schema="kdebug-counters-with-time-sample"'), export('@schema="time-profile"')
        toc = subprocess.run([xc, 'export', '--input', trace, '--toc'], capture_output=True, text=True, env=env).stdout
        return tot, blame(raw, prof, tot) if '<row' in raw and '<row' in prof else [], how_it_ended(toc)
    finally:
        for f in set(glob.glob(os.path.join(tempfile.gettempdir(), 'instruments*.ktrace'))) - before:
            if os.stat(f).st_uid == os.getuid() and not other_xctrace():
                os.unlink(f)
        shutil.rmtree(d, ignore_errors=True)


def other_xctrace():
    return bool(subprocess.run(['pgrep', '-x', 'xctrace'], capture_output=True, text=True).stdout.strip())


def show(mode, tot, who, log=print):
    log(f'{mode}:')
    if not tot:
        log('  no counts: the program was too short, or this chip does not have the mode (--modes)')
        return
    cyc = tot.get('cycle', 0)
    if set(tot) == {'cycle'}:
        log('  this mode gives shares only, which are not read yet: open it in Instruments')
    for m, x in sorted(tot.items(), key=lambda kv: -kv[1]):
        if m in RATIO:
            log(f'  {100 * x:6.1f}%  {WORDS.get(m, m)}')
        else:
            log(f'  {int(x):16,d}  {WORDS.get(m, m.replace("_", " "))}' + (f'  ({1000 * x / cyc:.2f} per 1,000 cycles)' if cyc and m != 'cycle' else ''))
    for n, line, sh, ipc, c in who[:6]:
        if sh >= .02:
            log(f'    {100 * sh:5.1f}% of the cycles in {n} {line}: {ipc:.2f} instructions a cycle' + ''.join(f', about {v:,} {WORDS.get(m, m.replace("_", " "))}' for m, v in c.items() if m != 'cycle' and v))


def counters(cmd, want, out=None):
    tool = tools()
    if not tool:
        return None
    have, res = modes(tool[2], chip()), {}
    exe = shutil.which(cmd[0]) or cmd[0]
    for m in want:
        m = SHORT.get(m, m)
        if m not in have:
            print(f'{m}: this chip or Xcode has no such mode; it has {", ".join(sorted(have))}')
            continue
        tot, who, bad = one(tool, [os.path.abspath(exe), *cmd[1:]], m, have[m][0])
        show(m, tot, who)
        if bad:
            print(WARN.format(bad))
        res[m] = {'totals': tot, 'ended': bad, 'functions': [{'name': n, 'line': li, 'cycles': sh, 'ipc': ipc, 'counts': c} for n, li, sh, ipc, c in who[:40]]}
    if out:
        json.dump(res, open(out, 'w'), indent=1)
    return res


def memory(cmd):
    """bytes to and from memory while cmd runs, from IOReport (undocumented, no root): the whole machine, less what it moves when idle"""
    d = os.path.join(tempfile.gettempdir(), f'santa_hot_{os.getuid()}')
    os.makedirs(d, mode=0o700, exist_ok=True)
    exe, src = os.path.join(d, 'ioreport'), os.path.join(HERE, 'mac_ioreport.c')
    if not os.path.exists(exe) or os.path.getmtime(exe) < os.path.getmtime(src):
        r = subprocess.run(['cc', '-O2', '-o', exe, src, '-framework', 'CoreFoundation'], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f'santa native memory: {r.stderr}')

    def read(c):
        r = subprocess.run([exe, *c], stdout=subprocess.PIPE, text=True).stdout
        j = json.loads(r.strip().split('\n')[-1])
        return j
    idle, run = read(['sleep', '1']), read(cmd)
    w = run['wall']
    print(f'{" ".join(cmd)[:80]}: {w:.2f} s; the whole machine moved, less what it moves when this program does not run:')
    res = {'wall': w}
    for k, name in (('cpu', 'processor'), ('gpu', 'GPU')):
        rd, wr = (max(0, run[f'{k}_{x}'] - idle[f'{k}_{x}'] / idle['wall'] * w) for x in ('read', 'write'))
        res[k] = {'read': rd, 'write': wr}
        print(f'  {name:9s} read {rd / 1e9:8.2f} GB, wrote {wr / 1e9:8.2f} GB  ({(rd + wr) / w / 1e9:.1f} GB/s)')
    return res


def region(argv):
    """builds a kernel for mac_kpc/kpc_region and says how to run it: only the owner of the machine types sudo"""
    import argparse
    ap = argparse.ArgumentParser(prog='santa native region', description='Exact counts around one call of kernel(). KERNEL.c has void setup(void) and uint64_t kernel(void), as for santa cachelines.')
    ap.add_argument('kernel')
    ap.add_argument('--events', default='all', help='comma-separated names (see /usr/share/kpep), or all')
    ap.add_argument('--cflags', default='-O2')
    a = ap.parse_args(argv)
    d = os.path.join(HERE, 'mac_kpc')
    out = os.path.join(d, 'build')
    os.makedirs(out, exist_ok=True)
    lib = os.path.join(out, re.sub(r'\W', '_', os.path.splitext(os.path.basename(a.kernel))[0]) + '.dylib')
    r = subprocess.run(['cc', *a.cflags.split(), '-dynamiclib', '-o', lib, a.kernel], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f'santa native region: {r.stderr}')
    r = subprocess.run(['make', '-C', d, 'build'], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f'santa native region: {r.stdout}{r.stderr}')
    print(f'Built. These counters need root to be set up (the kernel itself runs as you). Run:\n  sudo make -C {d} run KERNEL={lib} EVENTS={a.events}')
    return 0
