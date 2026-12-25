"""santa bench: measure a change the way this week's wins were measured, then decide with `santa accept`.

* `santa bench job`: write a zsh job for the Mac queue (looptools/run_queue_v2.command) that builds every
  variant (a name and a build command), checks each against its own self-test line, then runs them
  interleaved for N rounds (the order rotated and reversed from round to round), printing one tagged line per run.
* `santa bench judge LOG`: parse such a log, take a counter column, and compare every variant with the
  baseline: paired by round (sign test, bootstrap interval) when rounds pair up, else a rank test.

The parameter that paid on Day 6, the whole-file unroll count, is one `--variant` per value:
  --variant base='cc -O3 ...' --variant u8='cc -O3 -mllvm -unroll-count=8 ...'

Hoisting. A timing loop that calls a pure function on an unchanging input can be compiled to compute once:
Day 8's v2 showed 152 instructions and 52 cycles per call for about 800 cycles of work. `santa bench guard`
prints `santa_bench.h` (SANTA_OPAQUE on the input, SANTA_USE on the output, inside the loop), and `judge
--instructions-column K` marks SUSPECT any variant whose instructions per call fall below --suspect (0.1)
times the baseline's, or below --min-instructions: a collapse that size is more often the compiler than the
algorithm.

Tails and environment (perf-book request 7; AI-assisted (Claude), human review required). Every job now
starts with an `ENV` line (load average, virtualized or not, CPU model, and the core type where the OS tells:
Linux hybrid parts list cpu_core / cpu_atom CPUs; macOS does not say which cluster a process ran on, so the
line gives the P/E core counts and the run's QoS). `judge --tail` prints p50 / p90 / p99 / p99.9 / max per
variant, over rounds, or over every number on the line with --samples (for a run that prints per-iteration
times); a percentile beyond what n samples can resolve is marked with `~` (it is the max). `santa bench env`
prints the same stamp for this machine.
"""
import argparse
import os
import re
import shlex
import statistics
import sys

from . import accept


def job(variants, run_cmd, pattern, rounds=9, check=None, title='santa bench'):
    """variants: list of (name, build command writing $T/<name>). run_cmd: the command, with {exe} for the
    binary. pattern: grep -E pattern selecting the timing line(s). Returns the zsh text."""
    lines = [f'# {title}', 'set -u', ENV_SH.strip(), 'T=$(mktemp -d)']
    for name, cmd in variants:
        if not re.fullmatch(r'[A-Za-z0-9_]+', name):
            raise ValueError(f'variant name {name!r}: letters, digits and _ only')
        lines.append(cmd.replace('{out}', f'$T/{name}'))
    if check:
        lines.append('echo "== self-checks"')
        for name, _ in variants:
            lines.append(f'print -r -- "{name}: $({run_cmd.format(exe="$T/" + name)} | grep -m1 -E {shlex.quote(check)})"')
    lines.append('echo "== timings"')
    # each round runs the variants in a different order (rotated, and reversed on even rounds), so a variant is
    # not always first after a build or always last when the machine warms
    k = len(variants)
    for r in range(1, rounds + 1):
        s = ((r - 1) // 2) % k
        order = variants[s:] + variants[:s]
        if r % 2 == 0:
            order = order[::-1]
        for name, _ in order:
            lines.append(f'{run_cmd.format(exe="$T/" + name)} 2>&1 | grep -E {shlex.quote(pattern)} | sed "s/^/R{r} {name} | /"')
    lines.append('rm -rf $T')
    return '\n'.join(lines) + '\n'


ENV_SH = r"""
santa_env() {
  if [ "$(uname -s)" = Darwin ]; then
    _l=$(sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}')
    _v=$( [ "$(sysctl -n kern.hv_vmm_present 2>/dev/null)" = 1 ] && echo yes || echo no)
    _c=$(sysctl -n machdep.cpu.brand_string 2>/dev/null)
    _k="P$(sysctl -n hw.perflevel0.logicalcpu 2>/dev/null)/E$(sysctl -n hw.perflevel1.logicalcpu 2>/dev/null) (cluster not reported)"
  else
    _l=$(cut -d' ' -f1 /proc/loadavg)
    _v=$( (systemd-detect-virt -q 2>/dev/null || grep -qw hypervisor /proc/cpuinfo) && echo yes || echo no)
    _c=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')
    if [ -r /sys/devices/cpu_core/cpus ]; then _k="core:$(cat /sys/devices/cpu_core/cpus) atom:$(cat /sys/devices/cpu_atom/cpus 2>/dev/null)"; else _k=uniform; fi
  fi
  echo "ENV load=$_l virtualized=$_v cores=$_k cpu=$_c"
}
santa_env
"""


def env_stamp():
    """the ENV line for this machine (the same fields as the job's)"""
    import platform
    import subprocess
    out = subprocess.run(['bash', '-c', ENV_SH], capture_output=True, text=True).stdout.strip()
    return out or f'ENV load=? virtualized=? cores=? cpu={platform.processor()}'


def parse_env(text):
    return [l.strip() for l in text.splitlines() if l.startswith('ENV ')]


def parse_samples(text):
    """{label: {variant: [every number on its lines]}}"""
    out = {}
    for l in text.splitlines():
        m = LINE.match(l.rstrip())
        if m:
            out.setdefault(m['label'].strip(), {}).setdefault(m['name'], []).extend(float(x) for x in m['nums'].split())
    return out


QS = (50, 90, 99, 99.9)


def tail(values):
    """{p50, p90, p99, p99.9, max, n, resolved}: nearest-rank percentiles; resolved[q] is False when n is too
    small for q to differ from the max (n < 100 / (100 - q))"""
    v = sorted(values)
    n = len(v)
    out = {'n': n, 'min': v[0], 'max': v[-1], 'resolved': {}}
    for q in QS:
        k = max(1, -(-q * n // 100))
        out[q] = v[int(k) - 1]
        out['resolved'][q] = n * (100 - q) >= 100 - 1e-9
    return out


def tail_table(per, baseline=None):
    rows = []
    for label, vs in per.items():
        b = statistics.median(vs[baseline]) if baseline in vs else None
        for name, vals in vs.items():
            t = tail(vals)
            cells = ' '.join(f"{'~' if not t['resolved'][q] else ' '}{t[q]:>10.4g}" for q in QS)
            ratio = f"  p99/p50 {t[99] / t[50]:.3f}" if t[50] else ''
            rows.append(f'  {label[:32]:32s} {name:12s} n={t["n"]:<5d} min {t["min"]:>10.4g} {cells} max {t["max"]:>10.4g}{ratio}')
    head = f"  {'label':32s} {'variant':12s} {'n':7s} {'min':>14s} " + ' '.join(f'{"p" + str(q):>11s}' for q in QS) + f"  {'max':>14s}"
    return [head] + rows


LINE = re.compile(r'^R(?P<r>\d+) (?P<name>\w+) \| (?P<label>.+?)\s{2,}(?P<nums>[\d.\s]+)$')


def parse(text, column=-1):
    """{label: {variant: {round: value}}} from a job log; `column` picks the number (default: the last)."""
    out = {}
    for l in text.splitlines():
        m = LINE.match(l.rstrip())
        if not m:
            continue
        nums = [float(x) for x in m['nums'].split()]
        out.setdefault(m['label'].strip(), {}).setdefault(m['name'], {})[int(m['r'])] = nums[column]
    return out


def judge(data, baseline):
    rows = []
    for label, vs in data.items():
        if baseline not in vs:
            continue
        b = vs[baseline]
        family = len(vs) - 1                          # every variant is a candidate: alpha / family
        for name, v in vs.items():
            if name == baseline:
                continue
            common = sorted(set(b) & set(v))
            if len(common) >= 2:
                res = accept.paired([b[r] for r in common], [v[r] for r in common], family=family)
            else:
                res = accept.unpaired(list(b.values()), list(v.values()))
            rows.append((label, name, res))
    return rows


def suspects(data, baseline, ratio=0.1, minimum=0):
    """From parse(text, instructions column): [(label, variant, its median, baseline's median, why)] for every
    variant whose median instructions per call is below ratio x the baseline's, or below minimum."""
    out = []
    for label, vs in data.items():
        if baseline not in vs:
            continue
        b = statistics.median(vs[baseline].values())
        for name, v in vs.items():
            if name == baseline:
                continue
            m = statistics.median(v.values())
            if m < ratio * b:
                out.append((label, name, m, b, f'{m:,.0f} instructions per call against {b:,.0f} for {baseline}'))
            elif m < minimum:
                out.append((label, name, m, b, f'{m:,.0f} instructions per call, below the minimum {minimum:,}'))
    return out


GUARD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'santa_bench.h')


def main(argv=None):
    p = argparse.ArgumentParser(prog='santa bench', description=__doc__.split('\n\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    j = sub.add_parser('job')
    j.add_argument('--variant', action='append', required=True, help="name='build command with {out}'")
    j.add_argument('--run', required=True, help="run command with {exe}")
    j.add_argument('--grep', required=True)
    j.add_argument('--check')
    j.add_argument('--rounds', type=int, default=9)
    g = sub.add_parser('judge')
    g.add_argument('log')
    g.add_argument('--baseline', required=True)
    g.add_argument('--column', type=int, default=-1)
    g.add_argument('--instructions-column', type=int, help='the column of instructions per call: flag collapses')
    g.add_argument('--suspect', type=float, default=0.1)
    g.add_argument('--min-instructions', type=int, default=0)
    g.add_argument('--tail', action='store_true', help='p50 / p90 / p99 / p99.9 / max per variant')
    g.add_argument('--samples', action='store_true', help='with --tail: every number on a line is a sample')
    sub.add_parser('env', help='print the environment stamp (load, virtualized, core type) for this machine')
    sub.add_parser('guard', help='print santa_bench.h, the macros that keep a timing loop from being hoisted')
    a = p.parse_args(argv)
    if a.cmd == 'guard':
        sys.stdout.write(open(GUARD).read())
        return 0
    if a.cmd == 'job':
        vs = [tuple(v.split('=', 1)) for v in a.variant]
        sys.stdout.write(job(vs, a.run, a.grep, a.rounds, a.check))
        return 0
    if a.cmd == 'env':
        print(env_stamp())
        return 0
    text = open(a.log).read()
    for e in parse_env(text):
        print(e)
    if a.tail:
        if a.samples:
            per = parse_samples(text)
        else:
            per = {lab: {n: list(rs.values()) for n, rs in vs.items()} for lab, vs in parse(text, a.column).items()}
        print('\n'.join(tail_table(per, a.baseline)))
        print('  (~: n too small to resolve this percentile; the value shown is the max)')
    bad = {}
    if a.instructions_column is not None:
        for label, name, m, b, why in suspects(parse(text, a.instructions_column), a.baseline, a.suspect, a.min_instructions):
            bad[(label, name)] = why
    for label, name, res in judge(parse(text, a.column), a.baseline):
        flag = f'  SUSPECT: {bad[(label, name)]}; check the timing loop for hoisting (santa bench guard)' if (label, name) in bad else ''
        print(f'  {label[:40]:40s} {name:12s} {res["verdict"]:9s} ratio {res["median_ratio"]:.4f}  p = {res["p"]:.3g}{flag}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
