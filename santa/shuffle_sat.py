"""santa shuffle sat: shortest shuffle programs by SAT, with certified "none of length L" (proposal P6).

    python3 -m santa shuffle sat --isa neon --preset reverse --max-len 4 [--cert DIR]
    python3 -m santa shuffle sat --isa neon --inputs A,B --target "..." --len 4 --cert DIR
    python3 -m santa shuffle sat --agree          # SAT against breadth-first search on docs/SHUFFLE.md's cases

`santa shuffle search` enumerates programs breadth first, so its "nothing shorter" stops near length 3 (NEON). This
asks a SAT solver the same question at one length L, for straight-line programs of fixed shuffles where each
instruction reads any earlier value (the inputs or an earlier result), as search does:

* values: each byte of each value is one-hot over the tokens. Tokens the target does not need are merged into one
  token "other". Shuffles only move bytes, so the merged run is the image of the real one: a program exists with
  merged tokens exactly when it exists with real ones. Every program found is replayed on the real bytes anyway.
* steps: one-hot opcode (the fixed shuffles of the ISA, immediates included, from santa/shuffle.py: the maps
  tests/test_shuffle.py checks against the Arm ARM and the SDM), one-hot first and second operand; the operands'
  bytes are copied into per-step operand registers, and the opcode's lane map copies tokens from them to the result.
  Only the direction "source byte holds t, so the result byte holds t" is written (the result's bytes are one-hot,
  so they are forced). Leaving clauses out only adds models, so unsat still proves the claim.
* goal: the last value equals the target where the target says.
* canonical form (the proposal's pruning, as clauses that keep one program of every shape): every result but the
  last is read by a later instruction (dead code removed, a program only gets shorter); a one-source op's second
  operand is fixed; two neighbouring instructions where the second does not read the first come in opcode order
  (swapping them, with later references renumbered, is the same program).

Unsat at length L, for every length 1..L: no program of L or fewer instructions. With --cert the
unsat answer goes through santa/cert_sat.py: an LRAT proof from CaDiCaL checked by Lean's kernel. Evidence:
SAT-certified, encoding trusted (this file's encoding). Table instructions are not modelled: compare with
`santa shuffle search --no-tables`. The proposal's other pruning (no zeroed or duplicated lane in a prefix of a
permutation target) is not added. AI-assisted (Claude), human review required.
"""
import argparse
import sys
import time

from . import shuffle as S


class CNF:
    def __init__(self):
        self.n = 0
        self.clauses = []

    def var(self):
        self.n += 1
        return self.n

    def add(self, *lits):
        self.clauses.append(list(lits))

    def exactly_one(self, vs):
        self.clauses.append(list(vs))
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                self.clauses.append([-vs[i], -vs[j]])

    def dimacs(self):
        return f'p cnf {self.n} {len(self.clauses)}\n' + ''.join(' '.join(map(str, c)) + ' 0\n' for c in self.clauses)


def alphabet(target):
    """the abstract tokens: every token the target needs, OTHER, and ZERO; and the map from real tokens"""
    need = sorted({t for t in target if t is not None and t != S.ZERO})
    toks = need + ['OTHER', S.ZERO]
    idx = {t: i for i, t in enumerate(toks)}
    return toks, (lambda t: idx[t] if t in idx else idx['OTHER'])


def encode(isa, inputs, target, L, prune=True):
    """(CNF, decoding info) for "some program of L fixed shuffles makes the target"; with prune, of exactly L
    instructions in a canonical form (see the module docstring), so "none of length <= L" needs lengths 1..L"""
    V = isa.V
    ops = [op for op in isa.ops if op.kind == 'fixed']
    toks, ab = alphabet(target)
    D = len(toks)
    zero = D - 1
    c = CNF()
    vals = []                                   # vals[a][j][s]: byte j of value a holds token s
    for row in inputs:
        v = [[c.var() for _ in range(D)] for _ in range(V)]
        for j in range(V):
            s0 = ab(row[j])
            for s in range(D):
                c.add(v[j][s] if s == s0 else -v[j][s])
        vals.append(v)
    steps = []
    for t in range(L):
        n = len(vals)
        o = [c.var() for _ in ops]
        x = [c.var() for _ in range(n)]
        y = [c.var() for _ in range(n)]
        c.exactly_one(o)
        c.exactly_one(x)
        c.exactly_one(y)
        X = [[c.var() for _ in range(D)] for _ in range(V)]
        Y = [[c.var() for _ in range(D)] for _ in range(V)]
        for j in range(V):
            c.exactly_one(X[j])
            c.exactly_one(Y[j])
            for a in range(n):
                for s in range(D):
                    c.add(-x[a], -vals[a][j][s], X[j][s])
                    c.add(-y[a], -vals[a][j][s], Y[j][s])
        out = [[c.var() for _ in range(D)] for _ in range(V)]
        for i in range(V):
            c.exactly_one(out[i])
        for k, op in enumerate(ops):
            for i, src in enumerate(op.imap):
                if src < 0:
                    c.add(-o[k], out[i][zero])
                elif src < V:
                    for s in range(D):
                        c.add(-o[k], -X[src][s], out[i][s])
                else:
                    for s in range(D):
                        c.add(-o[k], -Y[src - V][s], out[i][s])
        vals.append(out)
        steps.append((o, x, y))
    for i, tk in enumerate(target):
        if tk is not None:
            c.add(vals[-1][i][ab(tk)])
    m = len(inputs)
    if prune:
        one = [k for k, op in enumerate(ops) if op.nsrc == 1]
        for t, (o, x, y) in enumerate(steps):
            for k in one:                                      # a one-source op has no second operand
                c.add(-o[k], y[0])
        for t in range(L - 1):                                 # every result but the last is read later
            n_t = m + t
            c.add(*[v for (o2, x2, y2) in steps[t + 1:] for v in (x2[n_t], y2[n_t])])
        for t in range(L - 1):                                 # independent neighbours in opcode order
            (o1, _, _), (o2, x2, y2) = steps[t], steps[t + 1]
            n_t = m + t
            for k1 in range(len(ops)):
                for k2 in range(k1):
                    c.add(-o1[k1], -o2[k2], x2[n_t], y2[n_t])
    return c, dict(ops=ops, steps=steps, D=D, m=m)


def unsat(isa, inputs, target, L, timeout=None):
    from . import cert_sat
    c, _ = encode(isa, inputs, target, L)
    return not cert_sat.solve_model(c.dimacs(), timeout)[0]


def core_target(isa, inputs, target, L, log=None):
    """a smaller target that is still out of reach at every length 1..L: drop each byte in turn and keep it dropped
    when no program of any length up to L meets what is left. Sound: a program for the full target meets every part
    of it, so "none for the part" is "none for the whole". Smaller parts need fewer tokens, so the CNF and usually
    the proof are smaller."""
    t = list(target)
    for i in range(len(t)):
        if t[i] is None:
            continue
        trial = t[:i] + [None] + t[i + 1:]
        if all(unsat(isa, inputs, trial, k) for k in range(1, L + 1)):
            t = trial
            if log:
                log(f'  byte {i} not needed for the claim')
    return t


def decode(info, model):
    prog = []
    for o, x, y in info['steps']:
        k = next(i for i, v in enumerate(o) if model.get(v))
        a = next(i for i, v in enumerate(x) if model.get(v))
        b = next(i for i, v in enumerate(y) if model.get(v))
        op = info['ops'][k]
        prog.append((op, a, b if op.nsrc == 2 else None))
    return prog


def replay(isa, inputs, prog):
    values = [tuple(v) for v in inputs]
    for op, a, b in prog:
        values.append(op.apply(values[a], None if b is None else values[b]))
    return values[-1]


def meets(v, target):
    return all(t is None or v[i] == t for i, t in enumerate(target))


def solve(isa, inputs, target, L, cert=None, name='shuffle', claim=''):
    """{'sat': bool, 'program': [...] or None, 'vars', 'clauses', 'seconds', 'cert': line or None}"""
    from . import cert_sat
    t0 = time.time()
    c, info = encode(isa, inputs, target, L)
    dim = c.dimacs()
    sat, model = cert_sat.solve_model(dim)
    out = {'sat': sat, 'vars': c.n, 'clauses': len(c.clauses), 'seconds': round(time.time() - t0, 2), 'cert': None,
           'program': None}
    if sat:
        prog = decode(info, model)
        if not meets(replay(isa, inputs, prog), target):
            raise AssertionError('the SAT model does not replay to the target: the encoding is wrong')
        out['program'] = prog
    elif cert:
        r = cert_sat.certify_cnf(dim, c.n, c.clauses, name, claim, cert)
        if not r['ok']:
            out['cert'] = (f'not kernel-checked ({r["why"]})' if r.get('python_checked')
                           else f'no certificate ({r["why"]})')
        else:
            from . import leancert
            t = time.time()
            ok, msg = leancert.check(r['path'])
            out['cert'] = (f'evidence: SAT-certified, encoding trusted ({r["clauses"]} clauses, {r["steps"]} LRAT steps, '
                           f'{r.get("segments", 1)} segment(s), kernel-checked in {time.time() - t:.0f} s: {r["path"]})'
                           if ok else f'{"not checked by the kernel" if msg.startswith("NOT CHECKED") else "certificate REJECTED by Lean"}: '
                                      f'{msg[-300:]}')
    return out


def show(prog, names, m):
    lines = []
    for t, (op, a, b) in enumerate(prog):
        nm = lambda i: names[i] if i < m else f't{i - m + 1}'
        lines.append(f'  t{t + 1} = {op.name} {nm(a)}' + (f', {nm(b)}' if b is not None else ''))
    return lines


def agree(max_len=3, log=print):
    """SAT and breadth-first search on the presets (fixed shuffles; AVX-512 without the 256-immediate families)"""
    rows = []
    for isa_name in ('neon', 'avx512'):
        isa = S.neon() if isa_name == 'neon' else S.avx512(full=False)
        for pname, (names_s, targets, _) in sorted(S.PRESETS.items()):
            if isa_name not in targets:                    # a preset for one instruction set only
                continue
            names = names_s.split(',')
            target = S.parse_target(targets[isa_name], names)
            inputs = [tuple(r * S.STRIDE + j for j in range(isa.V)) for r in range(len(names))]
            lim = max_len if isa_name == 'neon' else 2
            try:
                res, _ = S.search(isa, inputs, target, max_len=lim, tables=False)
                bfs = res.length
            except RuntimeError:
                bfs = 'too many states'
            sat_len = None
            for L in range(1, lim + 1):
                if solve(isa, inputs, target, L)['sat']:
                    sat_len = L
                    break
            ok = bfs == sat_len
            rows.append((isa_name, pname, bfs, sat_len, ok))
            if log:
                log(f'{isa_name:7} {pname:14} breadth-first: {bfs}   SAT: {sat_len}   {"agree" if ok else "DISAGREE"}')
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa shuffle sat', description=__doc__.split('\n\n')[0])
    ap.add_argument('--isa', choices=['neon', 'avx512'], default='neon')
    ap.add_argument('--small', action='store_true', help='AVX-512 without the 256-immediate families')
    ap.add_argument('--preset', choices=sorted(S.PRESETS))
    ap.add_argument('--inputs')
    ap.add_argument('--target')
    ap.add_argument('--len', type=int, help='decide this length only')
    ap.add_argument('--max-len', type=int, default=4)
    ap.add_argument('--cert', metavar='DIR', help='LRAT-certify each "none of length L" and check it with Lean')
    ap.add_argument('--agree', action='store_true', help='compare with breadth-first search on the presets')
    ap.add_argument('--core', action='store_true', help='first drop target bytes while none of length 1..--max-len '
                    'exists (core_target): a smaller CNF for the same nogo claim')
    a = ap.parse_args(argv)
    from santa import cert_sat
    if cert_sat.solver()[0] != 'native' and cert_sat.JS_MODEL is None:
        print("MISSING TOOL: cadical (SANTA_CADICAL, PATH or Lean's toolchain)")
        return 2
    if a.agree:
        rows = agree()
        return 0 if all(r[4] for r in rows) else 1
    a.small = a.small or a.isa == 'avx512'
    isa, names, inputs, target = S._setup(a)
    lengths = [a.len] if a.len else range(1, a.max_len + 1)
    if a.core:
        target = core_target(isa, inputs, target, max(lengths))
        kept = [i for i, t in enumerate(target) if t is not None]
        print(f'core: bytes {kept} of the target already have no program of length {min(lengths)}..{max(lengths)}; '
              f'"none for these bytes" implies "none for the whole target"')
    for L in lengths:
        r = solve(isa, inputs, target, L, a.cert,
                  f'shuffle_{a.isa}_{(a.preset or "target").replace("-", "_")}{"_core" if a.core else ""}_len{L}',
                  f'santa shuffle sat: no program of exactly {L} {a.isa} fixed shuffles in canonical form makes the target '
                  f'{a.preset or a.target}')
        head = f'length {L}: {r["vars"]} variables, {r["clauses"]} clauses, {r["seconds"]} s: '
        if r['sat']:
            print(head + 'a program (replayed on the real bytes):')
            print('\n'.join(show(r['program'], names, len(inputs))))
            return 0
        print(head + f'none of length {L}' + (f' (with lengths 1..{L - 1}: none of {L} or less)' if L > 1 else '')
              + (f'; {r["cert"]}' if r['cert'] else ''))
    return 1


if __name__ == '__main__':
    sys.exit(main())
