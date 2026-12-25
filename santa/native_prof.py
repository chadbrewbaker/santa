"""santa native counters: hardware-style counters of a native run.  AI-assisted (Claude), human review required.

    santa native counters [--tool perf|instruments|time|callgrind] [--mode M,...] [--json OUT] [--top N] -- CMD ARGS...
    santa native memory -- CMD ARGS...       macOS: bytes to and from memory while CMD runs
    santa native region KERNEL.c             macOS: exact counts of any event around one call (needs sudo once: see santa/mac_kpc/Makefile)

The first that works here, unless --tool says:
  perf      `perf stat`: instructions, cycles, branches, branch-misses, cache-references, cache-misses,
            L1-dcache-load-misses (Linux, with perf installed and perf_event_paranoid allowing it)
  instruments  macOS with Xcode: cache misses, mispredicted branches and stalls of the M-series' own counters, without root
            (santa/mac_counters.py; --mode bottlenecks,cache,branches is the default, --modes lists them)
  time      macOS `/usr/bin/time -l`: instructions retired, cycles elapsed, peak memory footprint (the M2's own
            counters, no branch or cache events)
  callgrind valgrind's simulation, deterministic: instructions (Ir), conditional branches and their
            mispredictions (a simple predictor model), D1 / LL read and write misses, per function too. Not
            hardware: valgrind's caches and predictor are models (and it has no AVX-512: build for x86-64-v3)
"""
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile


def ended(rc):
    """how a program ended, in words, or '' if well: counts of a run that broke off are not counts of the program"""
    if not rc:
        return ''
    if rc < 0 or rc > 128:
        n = -rc if rc < 0 else rc - 128
        try:
            return f'killed by signal {n} ({signal.Signals(n).name})'
        except ValueError:
            pass
    return f'exit status {rc}'


WARN = '  WARNING: the program ended with {}: these counts may be those of a run that broke off early. Does it run by itself, from this folder?'


def perf(cmd):
    p = shutil.which('perf')
    if not p:
        return None
    ev = 'instructions,cycles,branches,branch-misses,cache-references,cache-misses,L1-dcache-load-misses'
    r = subprocess.run([p, 'stat', '-x', ',', '-e', ev] + cmd, capture_output=True, text=True)
    out = {}
    for line in r.stderr.split('\n'):
        f = line.split(',')
        if len(f) > 3 and f[0].strip().isdigit():
            out[f[2]] = int(f[0])
    return {'tool': 'perf', 'totals': out, 'stdout': r.stdout, 'ended': ended(r.returncode)} if out else None


def mac_time(cmd):
    if platform.system() != 'Darwin' or not os.path.exists('/usr/bin/time'):
        return None
    r = subprocess.run(['/usr/bin/time', '-l'] + cmd, capture_output=True, text=True)
    out = {}
    for line in r.stderr.split('\n'):
        m = re.match(r'^\s*(\d+)\s+(.+?)\s*$', line)
        if m and m.group(2) in ('instructions retired', 'cycles elapsed', 'peak memory footprint',
                                'maximum resident set size', 'page reclaims', 'page faults',
                                'involuntary context switches'):
            out[m.group(2).replace(' ', '_')] = int(m.group(1))
    return {'tool': 'time', 'totals': out, 'stdout': r.stdout, 'ended': ended(r.returncode)} if out else None


def callgrind(cmd):
    from .wasm_prof import callgrind as cg
    if not shutil.which('valgrind'):
        return None
    how = {}
    funcs = cg(cmd, cache=True, branch=True, status=how)
    tot = {}
    for v in funcs.values():
        for k, n in v.items():
            tot[k] = tot.get(k, 0) + n
    return {'tool': 'callgrind', 'totals': tot, 'functions': funcs, 'ended': ended(how.get('status', 0))}


def cmd_counters(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='santa native counters')
    ap.add_argument('--tool', choices=('perf', 'instruments', 'time', 'callgrind'))
    ap.add_argument('--mode', default='bottlenecks,cache,branches', help='for instruments')
    ap.add_argument('--modes', action='store_true')
    ap.add_argument('--json')
    ap.add_argument('--top', type=int, default=10)
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ['--'] else a.cmd
    if platform.system() == 'Darwin' and (a.modes or (cmd and a.tool in (None, 'instruments'))):
        from . import mac_counters as M
        t = M.tools()
        if t and a.modes:
            for k, (_, what) in sorted(M.modes(t[2], M.chip()).items()):
                short = next((s for s, m in M.SHORT.items() if m == k), '')
                print(f'  {k:42s} {short:10s} {what}')
            return 0
        if t:
            M.counters(cmd, a.mode.split(','), a.json)
            return 0
        if a.tool or a.modes:
            print('MISSING TOOL: xctrace (install Xcode; the command line tools alone do not have it)')
            return 3
    if not cmd:
        print(__doc__.strip())
        return 2
    order = [a.tool] if a.tool else ['perf', 'time', 'callgrind']
    res = None
    for t in order:
        res = {'perf': perf, 'time': mac_time, 'callgrind': callgrind}[t](cmd)
        if res:
            break
    if not res:
        print('MISSING TOOL: perf (no perf counters here: perf, macOS /usr/bin/time -l, or valgrind)')
        return 3
    t = res['totals']
    print(f'{" ".join(cmd)}: {res["tool"]}' + (' (valgrind models, deterministic)' if res['tool'] == 'callgrind' else ''))
    for k, v in t.items():
        print(f'  {k:28s} {v:16,d}')
    if res.get('ended'):
        print(WARN.format(res['ended']))
    if res['tool'] == 'callgrind':
        ir = t.get('Ir', 0) or 1
        if t.get('Bc'):
            print(f'  conditional branch mispredict rate {100 * t.get("Bcm", 0) / t["Bc"]:.2f}%')
        if t.get('Dr'):
            print(f'  D1 read miss rate {100 * t.get("D1mr", 0) / t["Dr"]:.2f}%, LL {100 * t.get("DLmr", 0) / t["Dr"]:.3f}%')
        print('  functions by instructions (Ir), with branch mispredictions and D1 read misses:')
        for fn, v in sorted(res['functions'].items(), key=lambda kv: -kv[1].get('Ir', 0))[:a.top]:
            print(f'    {100 * v.get("Ir", 0) / ir:5.1f}%  Ir {v.get("Ir", 0):12,d}  Bcm {v.get("Bcm", 0):9,d} of '
                  f'{v.get("Bc", 0):11,d}  D1mr {v.get("D1mr", 0):9,d}  {fn}')
    elif res['tool'] == 'perf' and t.get('branches'):
        print(f'  branch-miss rate {100 * t.get("branch-misses", 0) / t["branches"]:.2f}%')
    if a.json:
        json.dump({k: v for k, v in res.items() if k != 'stdout'}, open(a.json, 'w'), indent=1)
    return 0


def main(argv):
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__.strip())
        return 0
    if argv[0] == 'counters':
        return cmd_counters(argv[1:])
    if argv[0] in ('memory', 'region'):
        if platform.system() != 'Darwin':
            print(f'santa native {argv[0]}: macOS only')
            return 3
        rest = argv[2:] if argv[1:2] == ['--'] else argv[1:]
        if not rest:
            print(__doc__.strip())
            return 2
        from . import mac_counters as M
        return M.region(rest) if argv[0] == 'region' else 0 if M.memory(rest) else 1
    print(f'santa native: unknown subcommand {argv[0]} (counters, memory, region)')
    return 2
