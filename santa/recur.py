"""santa recur: shorten the loop-carried path of a loop step (feature 8).

    python3 -m santa recur SPEC [--ops OPS] [--machine m2|xeon] [--extra 1] [--timeout MS]

SPEC is a step function new = f(inputs) (a registered spec or FILE.py:NAME) with a key 'carried': the indices
of the inputs that come from the previous iteration (the rest are computed ahead, off the critical path). The
cost of a program is its carried latency: the longest path, in the machine's latencies (santa/ops.py), from a
carried input to the output; paths from the other inputs are free.

1. Associative split: if f(s, x) = s OP g(x) for an associative, commutative OP (checked on the domain), k
   accumulators run in parallel and the carried latency per iteration falls to lat(OP) / k; the report says
   so, with g found by search.
2. Otherwise: the shortest program (CEGIS), then the solver is asked for a shorter carried path, again and again, at
   up to --extra more instructions, until it proves there is none.

Equivalence of the step is checked on the domain as usual; that n iterations of an equivalent step give the
same result follows by induction (lean/Santa/Program.lean's straight-line programs compose).
AI-assisted (Claude), human review required.
"""
import argparse
import sys

from . import core, ops as O, synth

ASSOC = {'add': lambda a, b, M: (a + b) & M, 'xor': lambda a, b, M: a ^ b, 'or': lambda a, b, M: a | b,
         'and': lambda a, b, M: a & b, 'min': lambda a, b, M: min(a, b), 'max': lambda a, b, M: max(a, b)}
IDENT = {'add': 0, 'xor': 0, 'or': 0, 'and': -1, 'min': -1, 'max': 0}


def carried_latency(prog, n_in, carried, machine, W=32):
    return synth.latency(prog, n_in, O.latencies([p[0] for p in prog], machine), carried, W)


def associative(spec, W):
    """(OP, g) if f(s, x...) == OP(s, f(identity, x...)) on the whole domain, for the single carried input s."""
    M = (1 << W) - 1
    car = spec['carried']
    if len(car) != 1:
        return None
    s = car[0]
    dom = list(spec['domain']())
    f = spec['py']
    for op, h in ASSOC.items():
        ident = IDENT[op] & M
        ok = True
        for x in dom:
            y = list(x)
            y[s] = ident
            if f(*x) & M != h(x[s], f(*y) & M, M):
                ok = False
                break
        if ok:
            return op
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa recur')
    ap.add_argument('spec')
    ap.add_argument('--ops', default='scalar')
    ap.add_argument('--machine', default='m2', choices=['m2', 'xeon'])
    ap.add_argument('--max-len', type=int, default=5)
    ap.add_argument('--extra', type=int, default=1, help='allow this many more instructions for a shorter carried path')
    ap.add_argument('--timeout', type=int, help='ms per solver call')
    from . import par
    par.add_flag(ap)
    a = ap.parse_args(argv)
    par.use_flag(a)
    name, spec = core.load_spec(a.spec)
    W = spec.get('width', 32)
    ops = core.ops_of(a.ops)
    car = spec.get('carried', [0])
    names = spec.get('names') or [f'x{i}' for i in range(spec['inputs'])]
    print(f'{name}: {spec.get("doc", "")}; carried: {", ".join(names[i] for i in car)}; machine {a.machine}')
    op = associative(spec, W)
    if op:
        L = O.LATENCY[a.machine].get(op, 1)
        print(f'associative: the step is {names[car[0]]} {op} g(others); with k accumulators the carried latency is '
              f'{L} cycle(s) per k iterations ({L} per iteration with one), combined once after the loop')
    prog, proofs = synth.cegis(spec, ops, W, 1, a.max_len, log=lambda *_: None)
    if prog is None:
        print(f'no program up to {a.max_len}'); return 1
    base = synth.latency(prog, spec['inputs'], O.latencies(ops, a.machine), car, W)
    print(f'shortest: {len(prog)} instruction(s), carried latency {base}: ' +
          '; '.join(synth.show(prog, spec['inputs'], names, W)))
    # then the solver itself is asked for a shorter chain from the carried value, at up to --extra more instructions
    front, least = core.fastest(spec, ops, W, len(prog) + a.extra, a.machine, car, timeout_ms=a.timeout, log=lambda *_: None)
    length, lat, best = front[-1]
    if lat < base:
        print(f'shorter carried path: latency {lat} instead of {base} ({length} instructions): ' +
              '; '.join(synth.show(best, spec['inputs'], names, W)))
    else:
        print(f'no shorter carried path than {base}' + ('' if least else ' found'))
    print(f'evidence: ' + (f'searched, no program of up to {len(prog) + a.extra} instruction(s) has a shorter one' if least else
                           'a timeout left shorter ones open'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
