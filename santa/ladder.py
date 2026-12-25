"""santa ladder: one spec, answered rung by rung up an instruction-set ladder (feature 9).

    python3 -m santa ladder SPEC --arch x86|a64 [--max-len N] [--timeout MS] [--machine m2|xeon]

A rung adds the instructions of one or more CPU features (santa/ops.py: FEATURE and RUNGS; x86: x86-64, bmi1,
lzcnt+popcnt, sse2, avx512f, avx512vnni, gfni; a64: a64, neon, dotprod; gpu: wgsl, metal). At each rung the CEGIS engine finds
the shortest program up to --max-len, starting below the previous rung's answer: a program found at one rung
is an upper bound at every later rung, so only shorter lengths need searching (and they are refuted with
proofs). Every row prints the rung, its new ops, the shortest length (or "none up to N"), the port floor on
--machine when every op has a port class there, and the program. The results must be monotone (a later rung
never longer); a violation means a bug in a grammar or the search, and the command says so.
AI-assisted (Claude), human review required.
"""
import argparse
import sys

from . import core, ops as O, synth


def ladder(spec, arch, W, max_len, timeout=None, seed=1, machine=None, log=print):
    rows, have, best = [], [], None
    for rung, feats in O.RUNGS[arch]:
        new = [op for op in synth.ALL_OPS if O.FEATURE[arch].get(op) in feats]
        usable = []
        for op in have + new:
            try:
                synth.check_ops(usable + [op], W)
                usable.append(op)
            except ValueError:
                pass
        have = have + new
        hi = max_len if best is None else best - 1
        row = {'rung': rung, 'new_ops': new, 'ops': usable}
        if hi >= 1 and usable:
            prog, proofs = synth.cegis(spec, usable, W, 1, hi, seed, log=lambda *_: None, timeout_ms=timeout)
        else:
            prog, proofs = None, []
        if prog is not None:
            best = len(prog)
            row.update(length=best, program=synth.show(prog, spec['inputs'], spec.get('names'), W),
                       refuted=[L for L, _ in proofs])
            row['floor'] = O.floor([p[0] for p in prog], machine) if machine else None
            if arch == 'gpu':
                fl = O.gpu_floor(prog)
                row['gpu_floor_ps'] = None if fl is None else fl * 1e12
        elif len(proofs) < hi:
            row.update(length=best, undecided=True, refuted=[L for L, _ in proofs], improved=False,
                       program=rows[-1]['program'] if rows and best else None)
        else:
            row.update(length=best, program=rows[-1]['program'] if rows and best else None,
                       refuted=[L for L, _ in proofs], improved=False)
        if rows and rows[-1].get('length') and row.get('length') and row['length'] > rows[-1]['length']:
            row['monotone_violation'] = True
        rows.append(row)
        f = row.get('floor')
        log(f'  {rung:12s} +{",".join(new) or "-":28s} ' +
            (f'{row["length"]} instr' if row.get('length') else
             f'undecided (timeout; refuted {row["refuted"]})' if row.get('undecided') else f'none up to {max_len}') +
            (' (shorter: undecided, timeout)' if row.get('undecided') and row.get('length') else '') +
            ('' if row.get('improved', True) or row.get('undecided') else ' (no better: shorter refuted)' if row.get('length') else '') +
            (f', floor {f:.3g} on {machine}' if f else '') +
            (f', GPU floor {row["gpu_floor_ps"]:.2f} ps per item on the M2 Ultra' if row.get('gpu_floor_ps') else '') +
            (f': {"; ".join(row["program"])}' if row.get('program') and row.get('improved', True) else ''))
    first = next((r['rung'] for r in rows if r.get('length') == best), None) if best else None
    return rows, first


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa ladder')
    ap.add_argument('spec')
    ap.add_argument('--arch', choices=['x86', 'a64', 'gpu'], default='x86', help='gpu: rungs wgsl, then metal (u32 shader ops, santa/ops.py)')
    ap.add_argument('--max-len', type=int, default=4)
    ap.add_argument('--timeout', type=int)
    ap.add_argument('--width', type=int)
    from . import par
    par.add_flag(ap)
    a = ap.parse_args(argv)
    par.use_flag(a)
    name, spec = core.load_spec(a.spec)
    W = spec.get('width', a.width or 32)
    machine = {'x86': 'xeon', 'a64': 'm2', 'gpu': None}[a.arch]           # no port model for GPU ops yet
    print(f'{name}: {spec.get("doc", "")}; width {W}; arch {a.arch}')
    rows, first = ladder(spec, a.arch, W, a.max_len, a.timeout, machine=machine)
    bad = [r['rung'] for r in rows if r.get('monotone_violation')]
    if bad:
        print(f'MONOTONICITY VIOLATED at {bad}: a bug in a grammar or the search')
        return 1
    print(f'best: {rows[-1].get("length") or "none"}; first reached at rung {first}' if first else
          f'no program up to {a.max_len} at any rung')
    return 0


if __name__ == '__main__':
    sys.exit(main())
