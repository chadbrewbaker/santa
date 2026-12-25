"""santa manifest: one file per kernel that every pass reads (`santa all` starts here). AI-assisted (Claude),
human review required.

    python3 -m santa manifest check FILE.json [...]     validate
    python3 -m santa manifest show FILE.json            the resolved commands and paths
    python3 -m santa manifest aoc REPO [--write]        manifests for an Advent of Code repository's days

A manifest is JSON. Paths and commands are relative to `root` (itself relative to the manifest's folder);
`{plat}` is replaced by the platform tag (Darwin_aarch64, Linux_aarch64, Linux_x86_64) and `{part}` by a part.

    {
      "name": "day11",                       a short name
      "root": "..",                          the repository root, from the manifest's folder
      "check": "bash bench/run.sh --check 11",           exits 0 when every answer is right
      "time": {"run": "bash bench/run.sh bench/day11/solutions/repo_best.c",
               "grep": "part [12]:", "column": 4},       timing lines; the column is the value (default:
                                                         the last number on the line)
      "solution": "bench/day11/solutions/repo_best.c",   what is frozen and judged
      "sources": ["11/perf/day11_fast.c"],               C the passes read (hints, sanitize, freeze)
      "asm": ["11/asm/day11_aarch64.S"],                 hand-written assembly (hints, tv)
      "frozen": "bench/day11/frozen/repo_best.{plat}.s", the frozen file per platform (place, freeze)
      "profile": ["11/perf/profile/part{part}_{plat}.txt"],   bench/profile.sh output (santa profile)
      "profile_cmd": "bash bench/profile.sh bench/day11/solutions/repo_best_frozen.c --part {part}",
      "parts": [1, 2],
      "sanitize": "python3 -m santa sanitize 11/perf/day11_fast.c 11/input.txt 1",   optional: a sanitizer run
      "freeze_status": "bash bench/freeze.sh --status",  optional: exits 0 when no frozen file is stale
      "day": 11,                                         optional: the stats database's day number
      "only": {"sanitize": ["Darwin_aarch64", "Linux_aarch64"]},   optional: steps that run on these platforms only
      "specs": {"layout": "LAYOUT.json", "synth": [...], "recur": [...]},  what the search passes need
      "proofs": [{"tool": "tv", "preset": "day02-part1", "dis": "...", "bin": "...", "lengths": "1,5,16"},
                 {"tool": "z3", "cmd": "python3 04/asm/check/lane_equiv.py"},
                 {"tool": "lean", "cmd": "lake build Day04", "queue": true}],   queue: a slow proof for the queue
      "sweep": [{"name": "CS", "values": [8, 16, 64], "build": "...{value}...{out}", "run": "{exe} ...",
                 "grep": "...", "identical": "{exe} --dump ..."}],      santa tune sweep jobs (phase 8)
      "flags": {"build": "cc -O3 {flags} ... -o {out}", "run": "{exe} ...", "grep": "...",
                "identical": "{exe} ..."},               santa tune flags job (phase 9)
      "tune": {"base": "NAME=BUILD", "cands": ["NAME=BUILD", ...], "run": "{exe} ...", "grep": "...",
               "chain": false},                          santa tune job for candidates already written (phase 8)
      "classes": {"sparse": "{exe} sparse.txt", "dense": "{exe} dense.txt"},   per-input-class timing
      "notes": "..."
    }
"""
import argparse
import glob
import json
import os
import platform
import re
import sys

REQUIRED = ('name', 'root', 'check', 'time')
KNOWN = set(REQUIRED) | {'solution', 'sources', 'asm', 'frozen', 'profile', 'profile_cmd', 'parts', 'sanitize',
                         'freeze_status', 'specs', 'proofs', 'sweep', 'classes', 'notes', 'flags', 'tune', 'day', 'results', 'only',
                         'checkasm', 'state', 'e2e', 'wasm', 'counters', 'pgo', 'force_kernel', 'worst'}


def plat():
    m = platform.machine().lower()
    return f'{platform.system()}_{"aarch64" if m in ("arm64", "aarch64") else m}'


class Manifest:
    def __init__(self, path, data):
        self.path = os.path.abspath(path)
        self.d = data
        self.root = os.path.normpath(os.path.join(os.path.dirname(self.path), data.get('root', '.')))

    def __getitem__(self, k):
        return self.d[k]

    def get(self, k, default=None):
        return self.d.get(k, default)

    @property
    def name(self):
        return self.d['name']

    def sub(self, s, part=None, p=None):
        s = s.replace('{plat}', p or plat())
        if part is not None:
            s = s.replace('{part}', str(part))
        return s

    def file(self, rel, part=None, p=None):
        return os.path.join(self.root, self.sub(rel, part, p))

    def files(self, key, p=None):
        """existing files for a list key, globbing {part} over the parts"""
        out = []
        for rel in self.d.get(key, []) or []:
            parts = self.d.get('parts', [1, 2]) if '{part}' in rel else [None]
            for part in parts:
                for f in sorted(glob.glob(self.file(rel, part, p))):
                    if f not in out:
                        out.append(f)
        return out

    def frozen_files(self):
        pat = self.d.get('frozen')
        if not pat:
            return {}
        out = {}
        for f in glob.glob(self.file(pat.replace('{plat}', '*'))):
            tag = re.search(r'\.(\w+_\w+)\.s$', f)
            if tag:
                out[tag.group(1)] = f
        return out


def problems(data):
    """a list of what is wrong with a manifest's data (empty: valid)"""
    out = []
    for k in REQUIRED:
        if k not in data:
            out.append(f'missing "{k}"')
    for k in data:
        if k not in KNOWN:
            out.append(f'unknown key "{k}"')
    t = data.get('time')
    if t is not None and not (isinstance(t, dict) and 'run' in t and 'grep' in t):
        out.append('"time" needs "run" and "grep"')
    if isinstance(t, dict) and 'grep' in t:
        try:
            re.compile(t['grep'])
        except re.error as e:
            out.append(f'"time.grep" is not a regular expression: {e}')
    for k in ('sources', 'asm', 'profile', 'parts'):
        if k in data and not isinstance(data[k], list):
            out.append(f'"{k}" must be a list')
    for i, s in enumerate(data.get('sweep', []) or []):
        for need in ('name', 'values', 'build', 'identical'):              # identical: a value that changes the answer must not win
            if need not in s:
                out.append(f'sweep[{i}] needs "{need}"')
    for k, needs in (('flags', ('build', 'run', 'grep', 'identical')), ('tune', ('base', 'cands', 'grep'))):
        if data.get(k):
            out += [f'"{k}" needs "{need}"' for need in needs if need not in data[k]]
    if data.get('tune') and 'run' not in data['tune'] and not data.get('classes'):
        out.append('"tune" needs "run" (or the manifest "classes")')
    for i, p in enumerate(data.get('proofs', []) or []):
        if 'tool' not in p:
            out.append(f'proofs[{i}] needs "tool"')
    return out


def load(path):
    data = json.load(open(path))
    bad = problems(data)
    if bad:
        raise ValueError(f'{path}: ' + '; '.join(bad))
    return Manifest(path, data)


def find(paths):
    """manifests from files or folders (a folder: every */santa.json below it, one level deep, and its own)"""
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, 'santa.json')) + glob.glob(os.path.join(p, '*', 'santa.json')))
        else:
            out.append(p)
    return out


# ---------------------------------------------------------------- Advent of Code repositories

def aoc(repo, santa_root=None):
    """{path: data} for each day folder NN with a bench/dayNN/solutions/repo_best.c"""
    out = {}
    santa_root = santa_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for sol in sorted(glob.glob(os.path.join(repo, 'bench', 'day[0-9][0-9]', 'solutions', 'repo_best.c'))):
        nn = re.search(r'day(\d\d)', sol).group(1)
        day = int(nn)
        dayd = os.path.join(repo, nn)
        if not os.path.isdir(dayd):
            continue
        rel = lambda p: os.path.relpath(p, repo)
        srcs = [rel(p) for p in sorted(glob.glob(os.path.join(dayd, 'perf', f'day{nn}_fast.c')))]
        asm = [rel(p) for p in sorted(glob.glob(os.path.join(dayd, 'asm', '*.S')) + glob.glob(os.path.join(dayd, 'asm', '*.s'))
                                    + glob.glob(os.path.join(dayd, 'perf', '*.S')))]
        data = {
            'name': f'day{nn}',
            'root': '..',
            'check': f'bash bench/run.sh --check {nn}',
            'time': {'run': f"{{exe}} bench/day{nn}/answers.tsv | sed -n 's/^ *\\(part [12]:\\) *\\([0-9.]*\\) ns.*/\\1  \\2/p'",
                     'grep': r'^part [12]:',
                     'build': f'bash -c ". bench/env.sh; build bench/day{nn}/solutions/repo_best_frozen.c {{out}}"'},
            'solution': f'bench/day{nn}/solutions/repo_best.c',
            'sources': srcs,
            'asm': asm,
            'frozen': f'bench/day{nn}/frozen/repo_best.{{plat}}.s',
            'profile': [f'{nn}/perf/profile/part{{part}}_{{plat}}.txt'],
            'profile_cmd': f'bash bench/profile.sh bench/day{nn}/solutions/repo_best_frozen.c --part {{part}}',
            'parts': [1, 2],
            'sanitize': (f'python3 -m santa sanitize --cflag=-D_GNU_SOURCE {srcs[0]} {nn}/input.txt 1'
                         if srcs and os.path.exists(os.path.join(dayd, 'input.txt')) else None),
            # this day's frozen file for this machine only (another machine's stale file is its own gate)
            'freeze_status': f'! bash bench/freeze.sh --status | grep -F "bench/day{nn}/frozen/repo_best.{{plat}}.s"',
            'e2e': {'cmd': f'bash bench/e2e.sh {nn} --runs 41', 'out': f'{nn}/perf/e2e_{{plat}}.txt'},
            # the WebAssembly build (bench/wasm.sh): answers on node and wasmtime, timings next to native, and the
            # module santa wasm window / opt work on
            'wasm': {'check': f'bash bench/wasm.sh {nn} --no-time --ubsan',
                     'time': f'bash bench/wasm.sh {nn} --native',
                     'out': f'{nn}/perf/wasm_{{plat}}.txt',
                     'module': f'.lake/tmp/bench/wasm/day{nn}.wasm',
                     'check_module': f'bash bench/wasm.sh {nn} --no-time --module {{wasm}}',
                     'bench': f'node --no-warnings --single-threaded-gc bench/wasm/run.mjs {{wasm}} {nn}/input.txt --bench 30',
                     # block / branch / value / memory counters of one run (santa wasm profile): the deterministic
                     # instruction count, unpredictable branches, cache-model misses, and the ranking of port sites
                     'profile': f'python3 -m santa wasm profile .lake/tmp/bench/wasm/day{nn}.wasm {nn}/input.txt '
                                f'--values --memory --lines .lake/tmp/bench/wasm/day{nn}.wasm.g.wasm '
                                f'--json {nn}/perf/wasm_profile_{{plat}}.json',
                     'profile_out': f'{nn}/perf/wasm_profile_{{plat}}.json',
                     # the three papers: SMT super-analysis (dead branches, guard synthesis) on the UBSan trap
                     # build and on the plain build's never-taken branches; contextual equality saturation
                     'superan': [f'python3 -m santa wasm superan .lake/tmp/bench/wasm/day{nn}.ubsan.wasm --guards '
                                 f'--seconds 120 --write .lake/tmp/bench/wasm/day{nn}.ubsan_superan.wasm --check '
                                 f'"bash bench/wasm.sh {nn} --no-time --module {{wasm}}"',
                                 f'python3 -m santa wasm superan .lake/tmp/bench/wasm/day{nn}.wasm --guards --seconds 120 '
                                 f'--profile {nn}/perf/wasm_profile_{{plat}}.json --write '
                                 f'.lake/tmp/bench/wasm/day{nn}_superan.wasm --check '
                                 f'"bash bench/wasm.sh {nn} --no-time --module {{wasm}}"'],
                     'eqsat': f'python3 -m santa wasm eqsat .lake/tmp/bench/wasm/day{nn}.wasm --seconds 120 --write '
                              f'.lake/tmp/bench/wasm/day{nn}_eqsat.wasm --check '
                              f'"bash bench/wasm.sh {nn} --no-time --module {{wasm}}"',
                     # SIMD128 kernels proved against their scalar code (bench/wasm/kernels/dayNN_*.c, each with
                     # the spec of its upper-cased name in kernels/specs.py)
                     'prove': [f'python3 -m santa wasm prove-c bench/wasm/kernels/{k} --spec '
                               f'bench/wasm/kernels/specs.py:{k[:-2].upper()} --cflags "-I bench"'
                               for k in sorted(os.listdir(os.path.join(repo, 'bench', 'wasm', 'kernels')))
                               if k.startswith(f'day{nn}_') and k.endswith('.c')]
                     if os.path.isdir(os.path.join(repo, 'bench', 'wasm', 'kernels')) else []}
            if os.path.exists(os.path.join(repo, 'bench', 'wasm.sh')) else None,
            # native counters (perf, macOS time -l, or callgrind) and profile-guided optimization as a candidate
            'counters': {'cmd': f'bash bench/counters.sh {nn}', 'out': f'{nn}/perf/counters_{{plat}}.txt'}
            if os.path.exists(os.path.join(repo, 'bench', 'counters.sh')) else None,
            'pgo': f'bash bench/pgo.sh {nn}' if os.path.exists(os.path.join(repo, 'bench', 'pgo.sh')) else None,
            'day': day,
            'specs': {},
            'proofs': [],
            'notes': 'generated by santa manifest aoc; edit freely',
        }
        lay = os.path.join(santa_root, 'santa', 'layout_specs', f'day{nn}.json')
        if os.path.exists(lay):
            data['specs']['layout'] = os.path.relpath(lay, repo)
        if day == 2:
            data['proofs'].append({'tool': 'tv', 'preset': 'day02-part2', 'object': '02/asm/day02_aarch64.S',
                                   'dis': '../santa/tests/data/day02_aarch64_macho.s',
                                   'bin': '../santa/tests/data/day02_aarch64_macho.bin', 'lengths': '1,7,16,17'})
            data['proofs'].append({'tool': 'tv', 'preset': 'day02-part1', 'object': '02/asm/day02_aarch64.S',
                                   'dis': '../santa/tests/data/day02_aarch64_macho.s',
                                   'bin': '../santa/tests/data/day02_aarch64_macho.bin', 'lengths': '1,5,16'})
        cands = phase8_candidates(os.path.join(repo, data['solution']))
        if cands:
            b = f'bash -c ". bench/env.sh; base=\\"\\$base {{flags}}\\"; build bench/day{nn}/solutions/repo_best.c {{out}}"'
            data['tune'] = {'base': 'repo_best=' + b.replace('{flags}', ''),
                            'cands': [f'{c}=' + b.replace('{flags}', f'-D{c}') for c in cands],
                            'run': data['time']['run'], 'grep': data['time']['grep'],
                            'identical': f'{{exe}} bench/day{nn}/answers.tsv --check'}
        sweeps = parameter_sweeps(os.path.join(repo, data['solution']), nn)
        if sweeps:
            data['sweep'] = sweeps
        data['specs'].update(registered_specs(nn))
        data['proofs'] += checker_proofs(repo, nn)
        data['flags'] = {
            'build': f'bash -c ". bench/env.sh; base=\\"\\$base {{flags}}\\"; build bench/day{nn}/solutions/repo_best.c {{out}}"',
            'run': data['time']['run'], 'grep': data['time']['grep'],
            'identical': f'{{exe}} bench/day{nn}/answers.tsv --check'}
        if srcs and data.get('sanitize'):
            if any(_unguarded_neon(f) for f in _local_includes(os.path.join(repo, srcs[0]))):
                data['only'] = {'sanitize': ['Darwin_aarch64', 'Linux_aarch64']}
        tvd = '../santa/tests/data/'
        if day == 4:
            data['proofs'].append({'tool': 'tv', 'preset': 'day04-p1k', 'dis': tvd + 'day04_aarch64_macho.s',
                                   'bin': tvd + 'day04_aarch64_macho.bin', 'lengths': '1', 'mutants': 4})
        if day == 5:
            data['proofs'].append({'tool': 'tv', 'preset': 'day05-sum', 'dis': tvd + 'day05_aarch64_dotprod_macho.s',
                                   'bin': tvd + 'day05_aarch64_dotprod_macho.bin', 'lengths': '16,272,10048',
                                   'mutants': 4})
        if not data['sanitize']:
            del data['sanitize']
        out[os.path.join(dayd, 'santa.json')] = data
    return out


def parameter_sweeps(solution, nn):
    """santa tune sweep entries for compile-time parameters (#ifndef NAME / #define NAME <int>) of a solution
    and the files it includes. Left out: names with MAX (capacities), names #undef'd anywhere (a header
    included at several values). Values: a flag's other value; else half, 1.5x and 2x."""
    files = _local_includes(solution)
    text = {f: open(f, errors='replace').read() for f in files}
    every = '\n'.join(text.values())
    out = []
    for f, t in text.items():
        for m in re.finditer(r'^\s*#\s*ifndef\s+([A-Z][A-Z0-9_]*)\s*\n\s*#\s*define\s+\1\s+(\d+)\s*$', t, re.M):
            name, v = m.group(1), int(m.group(2))
            if 'MAX' in name or re.search(r'#\s*undef\s+%s\b' % name, every):
                continue
            vals = [v, 1 - v] if v in (0, 1) else sorted({v, max(1, v // 2), v * 3 // 2, v * 2}, key=lambda x: (x != v, x))
            out.append({'name': name, 'values': vals,
                        'build': f'bash -c ". bench/env.sh; base=\\"\\$base -D{name}={{value}}\\"; '
                                 f'build bench/day{nn}/solutions/repo_best.c {{out}}"',
                        'identical': f'{{exe}} bench/day{nn}/answers.tsv --check',
                        'where': os.path.basename(f)})
    return out


def phase8_candidates(solution):
    """macros of candidate variants written for santa all's phase 8: a comment
    `/* NAME (santa all, phase 8 candidate ...` before the guarded code, in the solution or a file it includes"""
    out = []
    for f in _local_includes(solution):
        for m in re.finditer(r'/\*\s*([A-Z][A-Z0-9_]+) \(santa all, phase 8 candidate', open(f, errors='replace').read()):
            if m.group(1) not in out:
                out.append(m.group(1))
    return out


def registered_specs(nn):
    """the search specs registered for a day: santa synth specs (dNN-... or dayNN-...), those with carried
    inputs as santa recur specs, and santa vec lanes (synth_aol.VEC_AOL)"""
    try:
        from . import synth, synth_aol
    except Exception:
        return {}
    out = {}
    for k, sp in synth.SPECS.items():
        if not k.startswith((f'd{nn}-', f'day{nn}-')):
            continue
        if sp.get('carried'):
            out.setdefault('recur', []).append(f'{k} --max-len 3 --extra 2 --limit 300')
        else:
            ops = f' --ops {sp["ops"]}' if sp.get('ops') else ''
            out.setdefault('synth', []).append(f'run {k}{ops} --max-len {sp.get("max_len", 4)}')
    for v in getattr(synth_aol, 'VEC_AOL', {}).get(nn, []):
        out.setdefault('vec', []).append(f"'{v['expr']}' --type {v['type']}")
    return out


def checker_proofs(repo, nn):
    """proofs a day already has: its z3 equivalence checkers (NN/*/check/*equiv*.py, blockeq.py) and its
    Lean library (lake build DayNN, a queue step: slow, and the Mac has Lean)"""
    out = []
    for f in sorted(glob.glob(os.path.join(repo, nn, '*', 'check', '*.py'))):
        b = os.path.basename(f)
        if not ('equiv' in b or b == 'blockeq.py'):
            continue
        r = os.path.relpath(f, repo)
        doc = open(f, errors='replace').read()[:3000]
        cmd = f'python3 {r}' if f'python3 {r}' in doc or f'{nn}/' in doc else f'cd {nn} && python3 {os.path.relpath(f, os.path.join(repo, nn))}'
        out.append({'tool': 'z3', 'cmd': cmd, 'name': b[:-3]})
    if os.path.exists(os.path.join(repo, nn, f'Day{nn}.lean')):
        out.append({'tool': 'lean', 'cmd': f'lake build Day{nn}', 'queue': True, 'name': f'Day{nn}'})
    return out


def _unguarded_neon(path):
    """the file includes arm_neon.h outside any #if: it builds on AArch64 only"""
    depth = 0
    for l in open(path, errors='replace'):
        d = l.strip()
        if re.match(r'#\s*if', d):
            depth += 1
        elif re.match(r'#\s*endif', d):
            depth -= 1
        elif re.match(r'#\s*include\s*<arm_neon\.h>', d) and depth <= 0:
            return True
    return False


def _local_includes(src):
    out, todo = [], [src]
    while todo:
        f = todo.pop()
        if f in out or not os.path.exists(f):
            continue
        out.append(f)
        for m in re.finditer(r'^\s*#\s*include\s+"([^"]+)"', open(f, errors='replace').read(), re.M):
            todo.append(os.path.normpath(os.path.join(os.path.dirname(f), m.group(1))))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa manifest', description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    pc = sub.add_parser('check'); pc.add_argument('files', nargs='+')
    ps = sub.add_parser('show'); ps.add_argument('file')
    pa = sub.add_parser('aoc'); pa.add_argument('repo'); pa.add_argument('--write', action='store_true')
    a = ap.parse_args(argv)
    if a.cmd == 'check':
        bad = 0
        for f in find(a.files):
            p = problems(json.load(open(f)))
            print(f'{f}: ' + ('ok' if not p else '; '.join(p)))
            bad += bool(p)
        return 1 if bad else 0
    if a.cmd == 'show':
        m = load(a.file)
        print(f'{m.name}  root {m.root}  platform {plat()}')
        print(f'  check   {m["check"]}')
        print(f'  time    {m["time"]["run"]}   (lines matching {m["time"]["grep"]!r})')
        for k in ('sources', 'asm', 'profile'):
            print(f'  {k:7s} ' + (', '.join(os.path.relpath(f, m.root) for f in m.files(k)) or '-'))
        fz = m.frozen_files()
        print('  frozen  ' + (', '.join(sorted(fz)) or '-'))
        print('  specs   ' + (', '.join(sorted(m.get('specs', {}))) or '-'))
        print('  proofs  ' + (', '.join(p.get('preset', p['tool']) for p in m.get('proofs', [])) or '-'))
        return 0
    made = aoc(a.repo)
    for path, data in made.items():
        if a.write:
            if os.path.exists(path):
                print(f'{path}: exists, left as is')
                continue
            json.dump(data, open(path, 'w'), indent=2)
            open(path, 'a').write('\n')
            print(f'wrote {path}')
        else:
            print(f'{path}: {len(data["sources"])} sources, {len(data["asm"])} assembly files, '
                  f'{"layout spec, " if "layout" in data["specs"] else ""}{len(data["proofs"])} proofs')
    return 0


if __name__ == '__main__':
    sys.exit(main())
