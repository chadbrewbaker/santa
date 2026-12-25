"""santa resolve: re-solve a program's constants after removing masks (N31), and decide one-instruction loop
steps (N38). Both ask an SMT solver (z3, which uv installs with santa).

* `linear_resolve(weights, want, s, t, W)`: the program is linear in its input fields once the masks are gone,
  T = sum_i w_i(C) d_i (mod 2^W) with w_i linear in unknown constants C. By Theorem 15.6 with general weights, a
  choice of C works for every input exactly when sum_i D_i e_i < 2^s, e_i = (w_i - c_i 2^s) mod 2^(s+t). z3
  either finds C or proves none exists (unsat).
* `one_instruction(families, cases, W)`: which single instructions, with any operands computed off the chain,
  realize every case of a loop step as a function of the chained value. Exists-forall queries, decided by z3.
"""
import sys


def _z3():
    try:
        import z3
        return z3
    except ImportError:
        raise SystemExit('santa resolve needs z3: uv run --with z3-solver santa resolve ...')


def linear_resolve(n_const, weight_fn, want, maxes, s, W, timeout_ms=120000):
    """weight_fn(Cs) -> list of z3 expressions w_i (one per field); want: list of c_i; maxes: D_i.
    Returns (status, constants): status 'sat' with the constants, 'unsat' (none exist) or 'unknown'."""
    z3 = _z3()
    Cs = [z3.BitVec(f'C{i}', W) for i in range(n_const)]
    ws = weight_fn(Cs)
    extra = max(max(maxes).bit_length() + len(ws).bit_length() + 1, 8)
    tot = z3.BitVecVal(0, W + extra)
    for w, c, D in zip(ws, want, maxes):
        e = w - z3.BitVecVal((c << s) % (1 << W), W)
        tot = tot + z3.ZeroExt(extra, e) * D
    slv = z3.Solver()
    slv.set('timeout', timeout_ms)
    slv.add(z3.ULT(tot, 1 << s))
    r = slv.check()
    if r == z3.sat:
        m = slv.model()
        return 'sat', [m.eval(c, model_completion=True).as_long() for c in Cs]
    if r == z3.unsat:
        from . import cert_sat
        cert_sat.note(slv.assertions(), f'no {W}-bit constants make the {len(ws)}-field linear form exact '
                      f'(sum of D_i e_i < 2^{s} unsatisfiable)')
    return str(r), None


def day7_digits8(mask_a=True, mask_b=True):
    """Day 7's digits8 with or without its two masks: p_k = 10 d_k + d_{k+1} in byte k, then
    r = ((d & Ma) C1 + ((d >> 16) & Mb) C2) >> 32. Weights of the digits are linear in C1, C2."""
    keep_a = {0, 4} if mask_a else set(range(8))
    keep_b = {2, 6} if mask_b else set(range(2, 8))

    def weights(Cs):
        C1, C2 = Cs

        def pc(k):
            w = 0
            if k in keep_a:
                w = w + C1 * (1 << (8 * k))
            if k in keep_b:
                w = w + C2 * (1 << (8 * (k - 2)))
            return w
        return [pc(i) * 10 + (pc(i - 1) if i >= 1 else 0) for i in range(8)]
    return linear_resolve(2, weights, [10 ** (7 - i) for i in range(8)], [9] * 8, 32, 64)


def one_instruction(cases, W=32, families=None, timeout_ms=20000):
    """cases: {name: function(ow) -> z3 expression} the step must equal; returns the families (name, latency)
    for which off-chain operands a, b exist in every case."""
    z3 = _z3()
    ow, a, b = z3.BitVec('ow', W), z3.BitVec('a', W), z3.BitVec('b', W)
    fams = families or default_families(z3, W)
    works = []
    for name, lat, F in fams:
        ok = True
        for cname, target in cases.items():
            slv = z3.Solver()
            slv.set('timeout', timeout_ms)
            slv.add(z3.ForAll([ow], F(ow, a, b) == target(ow)))
            if slv.check() != z3.sat:
                ok = False
                break
        if ok:
            works.append((name, lat))
    return works


def default_families(z3, W):
    fams = []
    for k in range(W):
        for nm, f in (('orr', lambda x, y: x | y), ('add', lambda x, y: x + y), ('eor', lambda x, y: x ^ y),
                      ('and', lambda x, y: x & y), ('sub', lambda x, y: x - y)):
            fams.append((f'{nm} a, ow lsl #{k}', 1, lambda ow, a, b, f=f, k=k: f(a, ow << k)))
            fams.append((f'{nm} ow, a lsl #{k}', 1, lambda ow, a, b, f=f, k=k: f(ow, a << k)))
        if k:
            fams.append((f'extr ow, a, #{k}', 1, lambda ow, a, b, k=k: (ow << (W - k)) | z3.LShR(a, k)))
            fams.append((f'extr a, ow, #{k}', 1, lambda ow, a, b, k=k: (a << (W - k)) | z3.LShR(ow, k)))
    for lsb in range(0, W, 4):
        for w in range(4, W - lsb + 1, 4):
            m = (1 << w) - 1
            fams.append((f'bfi a, ow, #{lsb}, #{w}', 1,
                         lambda ow, a, b, lsb=lsb, m=m: (a & ~z3.BitVecVal(m << lsb, W)) | ((ow & m) << lsb)))
    fams.append(('lslv ow, a', 1, lambda ow, a, b: ow << a))
    fams.append(('lsrv ow, a', 1, lambda ow, a, b: z3.LShR(ow, a)))
    fams.append(('madd ow, a, b', 3, lambda ow, a, b: ow * a + b))
    return fams


def day6_wire_cases(z3, W=32, SH=8, V=0x5A, WV=0x1234567):
    """Day 6's wire step, scaled to W bits: listed (ow << 16 | val), new line (wv), other (ow)."""
    return {'listed': lambda ow: (ow << SH) | V, 'new line': lambda ow: z3.BitVecVal(WV, W), 'other': lambda ow: ow}


def main(argv=None):
    argv = list(argv or [])
    cert = None
    if '--cert' in argv:
        i = argv.index('--cert')
        cert = argv[i + 1]
        del argv[i:i + 2]
        from . import cert_sat
        cert_sat.PROOFS = []
    z3 = _z3()
    if cert:
        from . import cert_sat
        try:
            return _main(argv, z3)
        finally:
            cert_sat.finish(cert, 'resolve' + ('_' + argv[0].replace('-', '_') if argv else ''))
    return _main(argv, z3)


def _main(argv, z3):
    if argv and argv[0] == 'day6-wire':
        works = one_instruction(day6_wire_cases(z3))
        print('single instructions that do every case of the wire step:', works or 'none')
        print('so with 1-cycle instructions the chain needs at least 2; extr + csel is optimal' if
              all(lat > 1 for _, lat in works) else '')
        return 0
    for ma, mb in ((True, True), (True, False), (False, True), (False, False)):
        st, cs = day7_digits8(ma, mb)
        print(f'day7 digits8, mask a {"kept" if ma else "dropped"}, mask b {"kept" if mb else "dropped"}: {st}'
              + (f'  C1 = {cs[0]:#x}, C2 = {cs[1]:#x}' if cs else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
