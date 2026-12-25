"""santa validate: prove that a block of assembly computes its spec, for every input.

    python3 -m santa validate FILE.S --lines 118:126 --spec SPEC.py:NAME
    python3 -m santa validate FILE.S --macro DIGITS  --spec SPEC.py:NAME
    python3 -m santa validate day7-digits            (the presets of santa lift)

The block is lifted with santa lift (AArch64 data-flow subset: see `santa lift --help`) into one 64-bit
expression per register; registers read before written, and loads (`mem_xN`), are the inputs. The spec is a
Python file defining a dict NAME with

    outs   the registers to check, e.g. ('x7', 'x5')
    model  f(env) -> one z3 expression per out, env mapping each input name to a 64-bit z3 bit-vector
    pre    optional f(env) -> a z3 condition the inputs satisfy (the block's precondition)
    init   optional {register: constant} for registers set up before the block

and z3 decides "pre implies every out equals its model" for all 2^64-bit inputs at once: evidence
"verified by Z3", or a counterexample. This is how a frozen kernel's hot block is tied to the spec the
Lean proofs are about. x86 is not lifted yet. AI-assisted (Claude), human review required.
"""
import argparse
import importlib.util
import os
import sys

from . import lift


def load(arg):
    path, var = arg.rsplit(':', 1)
    sp = importlib.util.spec_from_file_location('santa_validate_spec', path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return getattr(mod, var)


def validate(lines, spec, cert=None, name='validate'):
    """Returns (ok, message). With cert=DIR a proof also gets an LRAT certificate checked by Lean (santa/cert_sat.py)."""
    import z3
    m = lift.lift(lines, spec.get('init'))
    env = {v: z3.BitVec(v, 64) for v in m.inputs}
    for o in spec['outs']:
        if o not in m.regs:
            return False, f'{o} is not written by the block'
    got = [lift.to_z3(m.regs[o], env) for o in spec['outs']]

    class Env(dict):                          # an input the block never reads is still a free variable
        def __missing__(self, k):
            self[k] = z3.BitVec(k, 64)
            return self[k]
    full = Env(env)
    want = spec['model'](full)
    s = z3.Solver()
    if spec.get('pre'):
        s.add(spec['pre'](full))
    s.add(z3.Or([g != w for g, w in zip(got, want)]))
    r = s.check()
    if r == z3.unsat:
        msg = (f'verified by Z3: {", ".join(spec["outs"])} equal the model for every input '
               f'({", ".join(m.inputs) or "none"}){" under the precondition" if spec.get("pre") else ""}')
        if cert:
            from . import cert_sat
            msg += '; ' + cert_sat.certify_and_check(list(s.assertions()), name, msg, cert)
        return True, msg
    if r == z3.sat:
        mdl = s.model()
        ins = {k: mdl.eval(v, model_completion=True).as_long() for k, v in full.items()}
        vals = {o: (mdl.eval(g, model_completion=True).as_long(), mdl.eval(w, model_completion=True).as_long())
                for o, g, w in zip(spec['outs'], got, want)}
        return False, ('counterexample: ' + ', '.join(f'{k} = {v:#x}' for k, v in ins.items()) + '; ' +
                       ', '.join(f'{o}: block {a:#x}, model {b:#x}' for o, (a, b) in vals.items() if a != b))
    return False, f'z3: {r}'


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa validate')
    ap.add_argument('target', help='an AArch64 .S/.s file, or a santa lift preset')
    ap.add_argument('--lines', help='a:b (1-based, inclusive)')
    ap.add_argument('--macro')
    ap.add_argument('--spec', help='SPEC.py:NAME')
    ap.add_argument('--cert', metavar='DIR', help='also write an LRAT certificate of the proof to DIR and check it '
                    'with Lean (evidence: SAT-certified, encoding trusted); a proof too large for the kernel keeps '
                    'the z3 label')
    a = ap.parse_args(argv)
    if a.target in lift.PRESETS:
        try:
            ok, ev, msg = lift.check_preset(a.target)
        except FileNotFoundError as e:
            print(f'{a.target}: the source is not here ({e.filename}); presets need advent_of_lean beside santa')
            return 2
        print(f'{msg} (evidence: {ev})')
        return 0 if ok else 1
    if not os.path.exists(a.target) or not a.spec or not (a.lines or a.macro):
        ap.error('give FILE --lines a:b (or --macro NAME) --spec SPEC.py:NAME, or a preset: ' + ', '.join(lift.PRESETS))
    if a.macro:
        lines = lift.macro_lines(a.target, a.macro)
    else:
        x, y = map(int, a.lines.split(':'))
        lines = lift.range_lines(a.target, x, y)
    lines = [(n, s) for n, s in lines if s and not s.endswith(':')]
    try:
        ok, msg = validate(lines, load(a.spec), cert=a.cert,
                           name=os.path.splitext(os.path.basename(a.target))[0] + '_' + (a.macro or a.lines or ''))
    except lift.Unsupported as e:
        print(f'cannot lift: {e}'); return 2
    print(msg)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
