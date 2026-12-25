"""santa slothy: SLOTHY schedules and software-pipelines a clean AArch64 loop for the M2; santa tv proves the result
equal to the contract; santa sched says how far it is from the lower bound; a benchmark says what the M2 thinks.

AI-assisted (Claude), human review required. SLOTHY (Becker, Abdulrahman, Kannwischer et al., "Fast and Clean:
Auditable high-performance assembly via constraint solving", eprint 2022/1303; MIT, github.com/slothy-optimizer)
turns a loop into a constraint model (scheduling, register renaming, periodic interleaving) for a
microarchitecture model and solves it with OR-Tools CP-SAT. It is used from the user's clone ($SLOTHY_DIR, default
~/agent/github/slothy), never copied. Its own self-check compares data-flow graphs; santa adds checks that do not
trust SLOTHY or its model:

  run      SLOTHY on the loop at --loop in CLEAN.S, for santa.slothy_m2 (Firestorm's model plus the forms SANTA
           needed, numbers marked assumed / measured) or SLOTHY's own Firestorm / Icestorm models.
  verify   assemble CLEAN.S and OPT.S for arm64 Mach-O, disassemble, and prove both equal to a santa tv preset's
           reference (z3 over every input of each length, on the object code), with mutants that must be refuted,
           and check the calling convention: no write to x18 (Apple's platform register), x19-x29 or v8-v15 (the
           preset compares only the result, so a clobbered callee-saved register would pass it; job 4904 found
           SLOTHY renaming into v13 / v14, which its default reserved set allows). `run` now reserves them.
  bound    santa sched's lower bound (ResMII / RecMII, CP-SAT modulo schedule on santa's M2 profile) for the loop
           body of each file, next to the cycles SLOTHY's model expects: a certificate when they meet, a pointer
           to the model or the code when they do not.
  case     all three for a directory with case.json (examples/slothy/*): clean.S in, opt.S out, a report.
  bench    on the Mac: examples/slothy/bench.c timed against each object (ns per call, median of batches).

    python -m santa slothy case examples/slothy/d5_sum4
    python -m santa slothy run examples/slothy/d5_sum/clean.S --loop Lstart --out opt.S
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CC = os.environ.get('CC', 'clang')


def slothy_dir():
    for d in (os.environ.get('SLOTHY_DIR'), os.path.expanduser('~/agent/github/slothy'), '/tmp/slothy_src'):
        if d and os.path.exists(os.path.join(d, 'slothy', '__init__.py')):
            return d
    raise SystemExit('SLOTHY not found: set SLOTHY_DIR to a clone of github.com/slothy-optimizer/slothy')


ABI_RESERVED = ['x18'] + [f'x{i}' for i in range(19, 31)] + [f'v{i}' for i in range(8, 16)]
CALLEE_SAVED = re.compile(r'^(x(19|2[0-9])|w(19|2[0-9])|x18|w18|[vqd](8|9|1[0-5]))$')


def abi_check(dis_path, bin_path, entry):
    """registers the function writes that it must not (x18, x19-x29, d8-d15 / v8-v15) without saving: the first
    operand of every instruction but stores, compares and branches, from santa tv's decoded object code"""
    from santa import tv
    code, relocs, syms, text = tv.load(dis_path, bin_path)
    e = syms.get(entry, min(code))
    end = tv.function_end(code, syms, e) or max(code) + 4
    bad = []
    for a in sorted(code):
        if not e <= a < end:
            continue
        mn, ops = code[a]
        if mn.startswith(('st', 'cmp', 'cmn', 'tst', 'b', 'cb', 'tb', 'ret', 'prfm')):
            continue
        first = (ops or '').split(',')[0].strip().strip('{}').split('.')[0]
        if CALLEE_SAVED.match(first):
            bad.append(f'{a:#x}: {mn} {ops}')
    return bad


def run(clean, loop, out, target='m2', timeout=120, outputs=None, stalls=16, log=print, abi=True):
    sys.path.insert(0, slothy_dir())
    import logging
    logging.basicConfig(level=logging.WARNING)
    from slothy import Slothy
    import slothy.targets.aarch64.aarch64_neon as A
    if target == 'm2':
        from santa import slothy_m2 as T
    elif target == 'firestorm':
        import slothy.targets.aarch64.apple_m1_firestorm_experimental as T
    else:
        import slothy.targets.aarch64.apple_m1_icestorm_experimental as T
    s = Slothy(A, T)
    if getattr(s.config, 'logger', None) is None:   # SLOTHY's selftest property warns through it when LLVM is missing
        s.config.logger = logging.getLogger('slothy.config')
    s.load_source_from_file(clean)
    s.config.variable_size = True
    s.config.constraints.stalls_first_attempt = stalls
    s.config.sw_pipelining.enabled = True
    if outputs:
        s.config.outputs = outputs
    else:
        s.config.inputs_are_outputs = True
    s.config.timeout = timeout
    if abi:
        # AAPCS64 / Apple: x18 is the platform register; x19-x29, x30 and the low halves of v8-v15 belong to the
        # caller. SLOTHY's default reserves only flags and sp, so its renaming used v13 / v14 (job 4904: the
        # benchmark's own doubles were clobbered and it timed "inf"); santa tv's presets check only the result.
        s.config.reserved_regs = sorted(set(A.RegisterType.default_reserved()) | set(ABI_RESERVED))
    s.optimize_loop(loop)
    s.write_source_to_file(out)
    exp = expected_cycles(out)
    log(f'SLOTHY ({target}): {out}: loop body {exp.get("body")} expected cycles per iteration '
        f'(its model\'s bound {exp.get("body_bound")}); provenance of santa\'s added model entries: ' +
        (', '.join(f'{k}: {v}' for k, v in getattr(T, 'PROV', {}).items()) or 'none'))
    return exp


def expected_cycles(path):
    """the 'Expected cycles' / 'Cycle bound' SLOTHY writes as comments: preamble, body, postamble in that order"""
    txt = open(path).read()
    e = [int(x) for x in re.findall(r'Expected cycles:\s*(\d+)', txt)]
    b = [float(x) for x in re.findall(r'Cycle bound:\s*([\d.]+)', txt)]
    out = {}
    if len(e) >= 3:
        out = {'pre': e[0], 'body': e[1], 'post': e[2], 'body_bound': b[1] if len(b) > 1 else None}
    elif e:
        out = {'body': e[0], 'body_bound': b[0] if b else None}
    return out


def assemble(src, obj):
    target = [] if sys.platform == 'darwin' else ['-target', 'arm64-apple-macos13']
    subprocess.run([CC, *target, '-c', src, '-o', obj], check=True)


def verify(src, preset, lengths, mutants=0, log=print):
    from santa import tv
    d = tempfile.mkdtemp(prefix='santa_slothy_')
    obj = os.path.join(d, 'k.o')
    assemble(src, obj)
    base = os.path.join(d, 'k')
    tv.disasm(obj, base)
    code, relocs, syms, text = tv.load(base + '.s', base + '.bin')
    ok_all, res = True, {}
    viol = abi_check(base + '.s', base + '.bin', tv.PRESETS[preset]()['entry'])
    if viol:
        ok_all = False
        log(f'  {os.path.basename(src)}: ABI: writes registers the caller owns, without saving them: ' + '; '.join(viol[:6]))
    else:
        log(f'  {os.path.basename(src)}: ABI: no write to x18, x19-x29 or v8-v15')
    for n in lengths:
        ok, msg = tv.check(preset, code, relocs, syms, text, n)
        res[n] = ok; ok_all &= ok
        log(f'  {os.path.basename(src)}: {preset} n = {n}: {"PROVED" if ok else "FAILED"} ({msg})')
    killed = total = 0
    if mutants:
        e = syms.get(tv.PRESETS[preset]()['entry'], min(code))
        for addr, mc in tv.mutants(code, e, mutants, end=tv.function_end(code, syms, e)):
            total += 1
            dead = False
            for n in lengths[:2]:
                try:
                    dead = not tv.check(preset, mc, relocs, syms, text, n)[0]
                except Exception:
                    dead = True
                if dead:
                    break
            killed += dead
            if not dead:
                log(f'  {os.path.basename(src)}: mutant at {addr:#x} ({mc[addr][0]}) SURVIVED')
        log(f'  {os.path.basename(src)}: {killed} of {total} mutants refuted')
    return ok_all, killed, total


def bound(src, label, log=print):
    from santa import sched
    out = subprocess.run([sys.executable, '-m', 'santa', 'sched', src, '--label', label, '--profile', 'm2'],
                         capture_output=True, text=True, cwd=ROOT).stdout
    m = re.search(r'lower bound (\d+) cycles', out)
    ii = re.search(r'CP-SAT modulo schedule at II = (\d+)', out)
    r = {'lower_bound': int(m.group(1)) if m else None, 'ii': int(ii.group(1)) if ii else None,
         'text': ' '.join(l.strip() for l in out.strip().splitlines()[-2:])}
    log(f'  {os.path.basename(src)}: santa sched: {r["text"]}')
    return r


def case(d, log=print, outdir=None):
    c = json.load(open(os.path.join(d, 'case.json')))
    od = os.path.join(outdir, os.path.basename(os.path.normpath(d))) if outdir else d
    os.makedirs(od, exist_ok=True)
    clean, opt = os.path.join(d, 'clean.S'), os.path.join(od, 'opt.S')
    log(f'{d}: {c.get("about", "")}')
    exp = run(clean, c['loop'], opt, c.get('target', 'm2'), c.get('timeout', 120), c.get('outputs'), log=log)
    res = {'expected': exp}
    for nm, f in (('clean', clean), ('opt', opt)):
        ok, k, t = verify(f, c['preset'], c['lengths'], c.get('mutants', 0), log=log)
        res[nm] = {'proved': ok, 'mutants': [k, t], 'bound': bound(f, c['loop'], log=log)}
    lb = res['opt']['bound']['lower_bound']
    if exp.get('body') is not None and lb is not None:
        gap = exp['body'] - lb
        log(f'  SLOTHY expects {exp["body"]} cycles per iteration; santa sched\'s lower bound is {lb}: '
            + ('at the bound (optimal under santa\'s M2 profile)' if gap <= 0 else f'{gap} above the bound'))
    ok = res['clean']['proved'] and res['opt']['proved']
    log(f'  {"both proved equal to the contract" if ok else "NOT PROVED"}')
    json.dump(res, open(os.path.join(od, 'report.json'), 'w'), indent=1)
    return ok


def bench(objs, n=10048, log=print):
    """Mac only: link examples/slothy/bench.c with each object (each defines _d5_sum) and time it"""
    d = tempfile.mkdtemp(prefix='santa_slothy_bench_')
    res = {}
    for name, src in objs:
        obj = os.path.join(d, name + '.o'); exe = os.path.join(d, name)
        assemble(src, obj)
        subprocess.run([CC, '-O2', os.path.join(ROOT, 'examples', 'slothy', 'bench.c'), obj, '-o', exe], check=True)
        out = subprocess.run([exe], capture_output=True, text=True).stdout.strip()
        res[name] = out
        log(f'  {name:16s} {out}')
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m santa slothy', description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run'); p.add_argument('clean'); p.add_argument('--loop', required=True); p.add_argument('--out', required=True)
    p.add_argument('--target', choices=['m2', 'firestorm', 'icestorm'], default='m2'); p.add_argument('--timeout', type=int, default=120)
    p.add_argument('--outputs')
    p = sub.add_parser('verify'); p.add_argument('src'); p.add_argument('--preset', required=True)
    p.add_argument('--lengths', required=True); p.add_argument('--mutants', type=int, default=0)
    p = sub.add_parser('bound'); p.add_argument('src'); p.add_argument('--label', required=True)
    p = sub.add_parser('case'); p.add_argument('dirs', nargs='+')
    p.add_argument('--outdir', help='write opt.S and report.json under OUTDIR/<case> (Mac jobs: _bundles/...)')
    p = sub.add_parser('bench'); p.add_argument('srcs', nargs='+', help='NAME=FILE.S')
    a = ap.parse_args(argv)
    if a.cmd == 'run':
        run(a.clean, a.loop, a.out, a.target, a.timeout, a.outputs.split(',') if a.outputs else None)
        return 0
    if a.cmd == 'verify':
        return 0 if verify(a.src, a.preset, [int(x) for x in a.lengths.split(',')], a.mutants)[0] else 1
    if a.cmd == 'bound':
        bound(a.src, a.label); return 0
    if a.cmd == 'case':
        return 0 if all([case(d, outdir=a.outdir) for d in a.dirs]) else 1
    bench([tuple(s.split('=', 1)) for s in a.srcs])
    return 0


if __name__ == '__main__':
    sys.exit(main())
