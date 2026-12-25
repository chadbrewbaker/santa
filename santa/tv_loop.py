"""santa tv loop: translation validation of one AArch64 loop for every trip count (proposal P5.2).

    python3 -m santa tv loop PRESET NAME.s NAME.bin [--entry SYM] [--cert DIR]
    python3 -m santa tv loop --presets

`santa tv check` runs the object code at concrete lengths. Here the length is a symbolic argument: the code is run
symbolically once from the entry to the loop head (the target of the one backward branch), and once from the head
with every register symbolic, back to the head or out to `ret`. Memory is a z3 array; loads at symbolic addresses
read it. The preset's source loop (written from the C) runs beside it in lockstep, one source iteration per machine
iteration, and z3's Horn-clause engine (Spacer) looks for a relational invariant Inv(arguments, source state,
registers) with

    entry:  every path from the entry to the head, with the source's initial state, satisfies Inv
    step:   Inv, and a path from the head back to the head, gives Inv after one more source iteration
    agree:  Inv implies the source loop condition holds (the source runs this iteration too)
    exit:   Inv, and a path from the head to `ret`, implies the source stops after this iteration, with the same result
    plus the paths from the entry straight to `ret` (zero iterations), checked directly.

The invariant comes from Spacer when it answers (on these loops it gives up: bit-vectors and arrays), else from
Houdini: facts seen at the loop head in runs of the lifted paths on random inputs (r == t + c over the arguments, the
source variables and their sums and differences; i < N), reduced to the largest subset z3 proves inductive.
Certificate: the invariant, and the implications above as unsat queries with it substituted (proved (SMT)). With
--cert each query also goes through santa/cert_sat.py (LRAT, kernel-checked), with memory reads replaced by fresh
variables under Ackermann's constraints (equal addresses, equal bytes). AI-assisted (Claude), human review required.
"""
import argparse
import re
import sys

from . import tv

try:
    import z3
except ImportError:
    z3 = None


# ---------------------------------------------------------------- presets: the source loops, written from the C

def _sum_u8():
    """uint64_t sum_u8(const uint8_t *p, uint64_t n) { s = 0; for (i = 0; i < n; i++) s += p[i]; return s; }"""
    def init(P, N):
        return {'i': z3.BitVecVal(0, 64), 's': z3.BitVecVal(0, 64)}

    def cond(st, P, N):
        return z3.ULT(st['i'], N)

    def step(st, P, N, mem):
        return {'i': st['i'] + 1, 's': st['s'] + z3.ZeroExt(56, z3.Select(mem, P + st['i']))}
    return dict(entry='ltmp0', args=('x0', 'x1'), init=init, cond=cond, step=step, result=lambda st: st['s'],
                about='tests/data/tvloop_aarch64 sum_u8 (clang -O2, scalar) against its C loop')


def _sum_shift():
    """s = 0; for (i = 0; i < n; i++) s = s * 3 + (p[i] ^ 0x5a); return s;  (clang: s + (s << 1), and eor)"""
    def init(P, N):
        return {'i': z3.BitVecVal(0, 64), 's': z3.BitVecVal(0, 64)}

    def cond(st, P, N):
        return z3.ULT(st['i'], N)

    def step(st, P, N, mem):
        return {'i': st['i'] + 1, 's': st['s'] * 3 + (z3.ZeroExt(56, z3.Select(mem, P + st['i'])) ^ 0x5a)}
    return dict(entry='_sum_shift', args=('x0', 'x1'), init=init, cond=cond, step=step, result=lambda st: st['s'],
                about='tests/data/tvloop_aarch64 sum_shift (clang -O2, scalar) against its C loop')


PRESETS = {'loop-sum-u8': _sum_u8, 'loop-sum-shift': _sum_shift}


# ---------------------------------------------------------------- lifting

def loop_head(code, entry, end):
    """the target of the one backward branch in [entry, end)"""
    heads = set()
    for pc in sorted(code):
        if not entry <= pc < end:
            continue
        mn, ops = code[pc]
        if mn.startswith('b') and mn not in ('bl', 'bic', 'bics') and ops:
            m = re.search(r'(?:^|,\s*)(0x[0-9a-f]+|[0-9a-f]+)\b', ops)
            if m:
                tgt = int(m.group(1), 16)
                if tgt <= pc and tgt >= entry:
                    heads.add(tgt)
    if len(heads) != 1:
        raise ValueError(f'expected one loop (one backward branch), found heads {sorted(map(hex, heads))}')
    return heads.pop()


def regs_used(code, head, end):
    out = set()
    for pc in code:
        if head <= pc < end:
            for r in re.findall(r'\b[xw](\d+)\b', code[pc][1]):
                out.add(int(r))
    return sorted(out)


def paths(m, pc, assume, stops, skip=None):
    """[(path condition, machine, 'head' or 'ret')]"""
    out = []
    work = [(m, pc, [], skip)]
    while work:
        mm, p, cond, sk = work.pop()
        mm.stops = stops
        mm.skip_stop = sk
        mm.pc = None
        try:
            mm.run(p)
            out.append((cond, mm, 'head' if mm.pc is not None else 'ret'))
        except tv.Fork as f:
            for c, dest in ((f.cond, f.taken), (z3.Not(f.cond), f.fall)):
                s = z3.Solver()
                s.add(assume + cond + [c])
                if s.check() != z3.unsat:
                    m2 = mm.clone()
                    m2.symcmp = None
                    work.append((m2, dest, cond + [c], None))
        if len(out) + len(work) > 64:
            raise RuntimeError('more than 64 paths')
    return out


def build(preset, code, relocs, syms, entry=None):
    pr = PRESETS[preset]()
    e = syms[entry or pr['entry']]
    end = tv.function_end(code, syms, e) or (max(code) + 4)
    head = loop_head(code, e, end)
    live = regs_used(code, head, end)
    mem = z3.Array('mem', z3.BitVecSort(64), z3.BitVecSort(8))
    args = {r: z3.BitVec('a_' + r, 64) for r in pr['args']}
    P, N = (args[r] for r in pr['args'])

    def machine():
        m = tv.Machine(code, relocs, lambda a, probe=False: None if probe else (_ for _ in ()).throw(
            RuntimeError(f'read at a fixed address {a:#x}')))
        m.symmem = mem
        return m

    m0 = machine()
    for r, v in args.items():
        m0.wr(r, v)
    pre = paths(m0, e, [], {head})
    R = {i: z3.BitVec(f'r{i}', 64) for i in live}
    FL = {k: z3.Bool('f' + k) for k in 'NZCV'}
    m1 = machine()
    for i, v in R.items():
        m1.x[i] = v
    for r, v in args.items():                      # registers the loop does not touch keep the arguments
        if int(r[1:]) not in R:
            m1.wr(r, v)
    body = paths(m1, head, [], {head}, skip=head)
    return dict(pr=pr, head=head, live=live, mem=mem, args=args, P=P, N=N, pre=pre, body=body, R=R)


# ---------------------------------------------------------------- the Horn problem

def horn(b, timeout_ms=120000):
    """(verdict, invariant as a function, details)"""
    pr, P, N, mem, R, live = b['pr'], b['P'], b['N'], b['mem'], b['R'], b['live']
    st0 = pr['init'](P, N)
    snames = sorted(st0)
    S = {k: z3.BitVec('s_' + k, 64) for k in snames}
    sorts = [z3.BitVecSort(64)] * (2 + len(snames) + len(live)) + [z3.BoolSort()]
    Inv = z3.Function('Inv', *sorts)

    def inv(st, regs):
        return Inv(P, N, *[st[k] for k in snames], *[regs[i] for i in live])

    allv = [P, N, mem] + list(S.values()) + list(R.values())
    fp = z3.SolverFor('HORN')
    fp.set('timeout', timeout_ms)
    zero_trip = []
    for cond, mm, where in b['pre']:
        if where == 'head':
            fp.add(z3.ForAll([P, N, mem], z3.Implies(z3.And(cond), inv(st0, {i: mm.x[i] for i in live}))))
        else:
            zero_trip.append((cond, mm))
    st1 = pr['step'](S, P, N, mem)
    for cond, mm, where in b['body']:
        if where == 'head':
            fp.add(z3.ForAll(allv, z3.Implies(z3.And([inv(S, R)] + cond), inv(st1, {i: mm.x[i] for i in live}))))
        else:
            res = mm.rd('x0')
            ok = z3.And(z3.Not(pr['cond'](st1, P, N)), res == pr['result'](st1))
            fp.add(z3.ForAll(allv, z3.Implies(z3.And([inv(S, R)] + cond + [z3.Not(ok)]), False)))
    fp.add(z3.ForAll(allv, z3.Implies(z3.And(inv(S, R), z3.Not(pr['cond'](S, P, N))), False)))
    r = fp.check()
    if r != z3.sat:
        return ('refuted' if r == z3.unsat else 'unknown'), None, zero_trip
    model = fp.model()
    body = model[Inv]

    def invf(st, regs):
        return z3.substitute_vars(body.body(), *reversed([P, N] + [st[k] for k in snames] + [regs[i] for i in live])) \
            if body.num_entries() == 0 and hasattr(body, 'body') else model.eval(inv(st, regs))
    return 'invariant', invf, zero_trip


# ---------------------------------------------------------------- Houdini: candidates from runs, kept if inductive

def _sub(e, pairs):
    return z3.simplify(z3.substitute(e, *pairs)) if pairs else z3.simplify(e)


def samples(b, trials=12, seed=1):
    """concrete states at the loop head: [{name: int}], from running the lifted paths on random inputs"""
    import random
    rnd = random.Random(seed)
    pr, P, N, mem, R, live = b['pr'], b['P'], b['N'], b['mem'], b['R'], b['live']
    st0 = pr['init'](P, N)
    S = {k: z3.BitVec('s_' + k, 64) for k in sorted(st0)}
    out = []
    for _ in range(trials):
        p, n = rnd.randrange(1, 1 << 40) << 4, rnd.randrange(0, 13)
        cm = z3.K(z3.BitVecSort(64), z3.BitVecVal(0, 8))
        for k in range(n):
            cm = z3.Store(cm, z3.BitVecVal(p + k, 64), z3.BitVecVal(rnd.randrange(256), 8))
        env = [(P, z3.BitVecVal(p, 64)), (N, z3.BitVecVal(n, 64)), (mem, cm)]
        path = next(((c, mm, w) for c, mm, w in b['pre'] if z3.is_true(_sub(z3.And(c), env))), None)
        if path is None or path[2] != 'head':
            continue
        regs = {i: _sub(path[1].x[i], env) for i in live}
        st = {k: _sub(v, env) for k, v in st0.items()}
        for _ in range(n + 2):
            out.append({**{f'x{i}': regs[i].as_long() for i in live}, **{'s_' + k: st[k].as_long() for k in st},
                        'P': p, 'N': n})
            here = env + [(R[i], regs[i]) for i in live] + [(S[k], st[k]) for k in st]
            path = next(((c, mm, w) for c, mm, w in b['body'] if z3.is_true(_sub(z3.And(c), here))), None)
            if path is None or path[2] != 'head':
                break
            regs = {i: _sub(path[1].x[i], here) for i in live}
            st = {k: _sub(v, here) for k, v in pr['step'](S, P, N, mem).items()}
            st = {k: _sub(v, here) for k, v in st.items()}
    return out


def candidates(b, smp):
    """facts true in every sample: r == t + c (t from 0, the arguments, the source variables and their sums and
    differences), and source variable < or <= argument"""
    M = (1 << 64) - 1
    P, N, R = b['P'], b['N'], b['R']
    srcv = sorted(k for k in smp[0] if k.startswith('s_')) if smp else []
    terms = {'0': (lambda d: 0, z3.BitVecVal(0, 64)), 'P': (lambda d: d['P'], P), 'N': (lambda d: d['N'], N)}
    for k in srcv:
        sk = z3.BitVec(k, 64)
        terms[k] = (lambda d, k=k: d[k], sk)
        terms['P+' + k] = (lambda d, k=k: d['P'] + d[k], P + sk)
        terms['N-' + k] = (lambda d, k=k: d['N'] - d[k], N - sk)
    out = []
    for i in b['live']:
        r = f'x{i}'
        for name, (f, t) in terms.items():
            cs = {(d[r] - f(d)) & M for d in smp}
            if len(cs) == 1:
                c = next(iter(cs))
                text = (name if name != '0' else '') + (f' + {c:#x}' if c and name != '0' else f'{c:#x}' if c else '')
                out.append((f'{r} == {text or "0"}', R[i] == t + c))
    for k in srcv:
        sk = z3.BitVec(k, 64)
        for a, A in (('N', N), ('P', P)):
            if all(d[k] < d[a] for d in smp):
                out.append((f'{k} < {a}', z3.ULT(sk, A)))
            elif all(d[k] <= d[a] for d in smp):
                out.append((f'{k} <= {a}', z3.ULE(sk, A)))
    return out


def houdini(b, cands, timeout_ms=60000):
    """the largest subset of the candidates that holds on entry and is preserved by every iteration path"""
    pr, P, N, mem, R, live = b['pr'], b['P'], b['N'], b['mem'], b['R'], b['live']
    st0 = pr['init'](P, N)
    S = {k: z3.BitVec('s_' + k, 64) for k in sorted(st0)}
    st1 = pr['step'](S, P, N, mem)

    def at(e, st, regs):
        return z3.substitute(e, *([(S[k], st[k]) for k in S] + [(R[i], regs[i]) for i in live]))

    def valid(hyp, goal):
        s = z3.Solver()
        s.set('timeout', timeout_ms)
        s.add(*hyp)
        s.add(z3.Not(goal))
        return s.check() == z3.unsat
    keep = [c for c in cands if all(valid(list(cond), at(c[1], st0, {i: mm.x[i] for i in live}))
                                    for cond, mm, w in b['pre'] if w == 'head')]
    changed = True
    while changed:
        changed = False
        hyp = [c[1] for c in keep]
        nk = []
        for c in keep:
            if all(valid(hyp + list(cond), at(c[1], st1, {i: mm.x[i] for i in live}))
                   for cond, mm, w in b['body'] if w == 'head'):
                nk.append(c)
            else:
                changed = True
        keep = nk
    return keep


def invariant(b, timeout_ms=60000, log=print):
    """(how, invf, zero_trip, text): Spacer first (briefly), then Houdini over facts seen in runs"""
    verdict, invf, zero = horn(b, min(timeout_ms, 20000))
    if verdict == 'invariant':
        return 'Spacer', invf, zero, None
    if verdict == 'refuted':
        return 'refuted', None, zero, None
    smp = samples(b)
    keep = houdini(b, candidates(b, smp), timeout_ms)
    st0 = b['pr']['init'](b['P'], b['N'])
    S = {k: z3.BitVec('s_' + k, 64) for k in sorted(st0)}
    conj = z3.And([c[1] for c in keep]) if keep else z3.BoolVal(True)

    def invf(st, regs):
        return z3.substitute(conj, *([(S[k], st[k]) for k in S] + [(b['R'][i], regs[i]) for i in b['live']]))
    zero = [(c, mm) for c, mm, w in b['pre'] if w == 'ret']
    return f'Houdini ({len(smp)} sampled states, Spacer: {verdict})', invf, zero, ' and '.join(c[0] for c in keep)


def certificate(b, invf, zero_trip):
    """[(name, claim, assertions)]: each unsat proves one obligation with the invariant substituted"""
    pr, P, N, mem, R, live = b['pr'], b['P'], b['N'], b['mem'], b['R'], b['live']
    st0 = pr['init'](P, N)
    S = {k: z3.BitVec('s_' + k, 64) for k in sorted(st0)}
    st1 = pr['step'](S, P, N, mem)
    out = []
    for j, (cond, mm, where) in enumerate(b['pre']):
        if where == 'head':
            out.append((f'entry{j}', 'the invariant holds on reaching the loop head',
                        list(cond) + [z3.Not(invf(st0, {i: mm.x[i] for i in live}))]))
    for j, (cond, mm, where) in enumerate(b['body']):
        if where == 'head':
            out.append((f'step{j}', 'one iteration keeps the invariant',
                        [invf(S, R)] + list(cond) + [z3.Not(invf(st1, {i: mm.x[i] for i in live}))]))
        else:
            ok = z3.And(z3.Not(pr['cond'](st1, P, N)), mm.rd('x0') == pr['result'](st1))
            out.append((f'exit{j}', 'leaving the loop: the source stops too, with the same result',
                        [invf(S, R)] + list(cond) + [z3.Not(ok)]))
    out.append(('agree', 'the source runs every iteration the machine runs', [invf(S, R), z3.Not(pr['cond'](S, P, N))]))
    for j, (cond, mm) in enumerate(zero_trip):
        ok = z3.And(z3.Not(pr['cond'](st0, P, N)), mm.rd('x0') == pr['result'](st0))
        out.append((f'zero{j}', 'no iteration: the source runs none either, with the same result',
                    list(cond) + [z3.Not(ok)]))
    return out


def without_memory(asserts, mem):
    """each read of the memory array becomes a fresh variable, with Ackermann's constraints (reads at equal
    addresses give equal bytes): equisatisfiable with the original for an array that is never written, and bit-vectors
    only, for santa/cert_sat.py"""
    reads = {}

    def walk(e):
        if z3.is_select(e) and e.arg(0).eq(mem):
            k = e.arg(1).sexpr()
            if k not in reads:
                reads[k] = (e, z3.BitVec(f'm{len(reads)}', 8))
        for c in e.children():
            walk(c)
    for a in asserts:
        walk(a)
    pairs = [(e, v) for e, v in reads.values()]
    out = [z3.substitute(a, *pairs) if pairs else a for a in asserts]
    for j in range(len(pairs)):
        for k in range(j + 1, len(pairs)):
            (e1, v1), (e2, v2) = pairs[j], pairs[k]
            a1, a2 = (z3.substitute(e.arg(1), *pairs) for e in (e1, e2))
            out.append(z3.Implies(a1 == a2, v1 == v2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa tv loop', description=__doc__.split('\n\n')[0])
    ap.add_argument('preset', nargs='?', choices=sorted(PRESETS))
    ap.add_argument('dis', nargs='?')
    ap.add_argument('bin', nargs='?')
    ap.add_argument('--entry')
    ap.add_argument('--presets', action='store_true')
    ap.add_argument('--cert', metavar='DIR')
    ap.add_argument('--timeout', type=float, default=120)
    a = ap.parse_args(argv)
    if a.presets or not a.preset:
        for k, f in sorted(PRESETS.items()):
            print(f'{k:16} {f()["about"]}')
        return 0
    code, relocs, syms, text = tv.load(a.dis, a.bin)
    b = build(a.preset, code, relocs, syms, a.entry)
    print(f'{a.preset}: loop head {b["head"]:#x}; registers in the loop: {", ".join("x%d" % i for i in b["live"])}; '
          f'{len(b["pre"])} entry path(s), {len(b["body"])} iteration path(s)')
    how, invf, zero, text = invariant(b, int(a.timeout * 1000))
    if invf is None:
        print(f'  Spacer: the Horn clauses are unsatisfiable: no invariant can exist, the loop differs from the source')
        return 1
    st = {k: z3.BitVec('s_' + k, 64) for k in sorted(b['pr']['init'](b['P'], b['N']))}
    print(f'  invariant ({how}): {text or z3.simplify(invf(st, b["R"]))}')
    bad = 0
    for name, claim, asserts in certificate(b, invf, zero):
        s = z3.Solver()
        s.add(*asserts)
        r = s.check()
        line = 'proved (SMT)' if r == z3.unsat else f'NOT proved: {r}'
        if r == z3.unsat and a.cert:
            from . import cert_sat
            line += '; ' + cert_sat.certify_and_check(without_memory(asserts, b['mem']),
                                                      f'tvloop_{a.preset.replace("-", "_")}_{name}',
                                                      f'santa tv loop {a.preset}: {claim}', a.cert)
        print(f'  {name}: {claim}: {line}')
        bad += r != z3.unsat
    print('  equal to the source for every trip count and every input' if not bad else '  NOT validated')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
