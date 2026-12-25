"""Number theory for constants: magic multipliers by Farey neighbours, linear systems over Z/2^w by the
Smith normal form, and packed-field multipliers by an exact residue criterion and by LLL.

AI-assisted (Claude), human review required.

    python3 -m santa magic  --div 10 --max 9999 --width 16
    python3 -m santa magic  --num 100 --den 9999 --max 65535 --width 32
    python3 -m santa modlin --example day1-udot
    python3 -m santa pack   --fields 0:99,16:99 --weights 100,1 --width 32
    python3 -m santa pack   --fields 0:7,3:7,6:7,9:7 --weights 1,10,100,1000 --width 64

magic. For a rational a/b and a range 0..N, floor(m x / 2^s) = floor(x a / b) for every x <= N exactly when

    L <= m / 2^s < R,

where L is the largest fraction <= a/b and R the smallest fraction > a/b with denominator at most N: the two
Farey neighbours of a/b in F_N, found by a Stern-Brocot descent (continued fractions, O(log N) steps). (If
x >= 1 has q = floor(x a/b), the bound needs q/x <= m/2^s < (q+1)/x; the largest q/x over x <= N is L, the
smallest (q+1)/x is R.) So the valid multipliers are an interval, given in closed form, and two inputs
certify it: x = denominator of L forces the lower end, x = denominator of R the upper end.

modlin. A x = b (mod 2^w), A an integer matrix. With the Smith normal form U A V = diag(d_1..d_r, 0..), the
solutions y = V^-1 x of diag(d) y = U b are independent per coordinate: d_i y = c_i (mod 2^w) has
2^min(v2(d_i), w) solutions when 2^min(v2(d_i), w) divides c_i, else none; a zero row needs c_i = 0 (mod
2^w); a free column takes any of 2^w values. The count is the product.

pack. Fields d_i in 0..D_i sit at bit offsets k_i of x; we want bits s .. s+t-1 of (M x mod 2^W) to equal
sum c_i d_i for every choice of the d_i (with sum c_i D_i < 2^t and s + t <= W). Let
e_i = (M 2^k_i - c_i 2^s) mod 2^(s+t). Then M works if and only if  sum_i e_i D_i < 2^s.
(Necessary: the input with only d_i = D_i nonzero, and the input with every d_i = D_i. Sufficient: then
M x = 2^s sum c_i d_i + sum e_i d_i (mod 2^(s+t)), and 0 <= sum e_i d_i < 2^s.) Only M mod 2^(s+t) matters.
With k_0 = 0, M = c_0 2^s + e_0 and e_0 < 2^s / D_0, so the candidates can be enumerated exactly when 2^s is
small; LLL on the embedding lattice finds short residue vectors when it is not.
"""
import argparse
import itertools
import sys
from fractions import Fraction
from . import leancert


# ---------------------------------------------------------------- Farey neighbours and magic numbers

def farey_neighbours(a, b, N):
    """The largest fraction <= a/b and the smallest fraction > a/b with denominators <= N (a >= 0, b >= 1,
    N >= 1), by Stern-Brocot descent with runs (continued fractions). Returns ((pL, qL), (pR, qR))."""
    assert a >= 0 and b >= 1 and N >= 1
    L, R = (a // b, 1), (a // b + 1, 1)                 # L <= a/b < R, Farey neighbours
    while L[1] + R[1] <= N:
        M = (L[0] + R[0], L[1] + R[1])
        if M[0] * b <= a * M[1]:                         # mediant <= a/b: move L toward R
            num, den = a * L[1] - b * L[0], b * R[0] - a * R[1]
            k = min(num // den, (N - L[1]) // R[1])
            L = (L[0] + k * R[0], L[1] + k * R[1])
        else:                                            # mediant > a/b: move R toward L
            num, den = b * R[0] - a * R[1], a * L[1] - b * L[0]
            k = (num - 1) // den if den > 0 else (N - R[1]) // L[1]
            k = min(k, (N - R[1]) // L[1])
            R = (R[0] + k * L[0], R[1] + k * L[1])
    return L, R


def magic(a, b, N, s, limit=None):
    """All m with floor(m x / 2^s) = floor(x a / b) for every 0 <= x <= N (and m < limit, if given).
    Returns lo, hi (inclusive; hi < lo means none), count, and the two certifying inputs."""
    (pL, qL), (pR, qR) = farey_neighbours(a, b, N)
    lo = -((-pL << s) // qL)                            # ceil(pL 2^s / qL)
    hi = -((-pR << s) // qR) - 1                        # m < pR 2^s / qR
    if limit is not None:
        hi = min(hi, limit - 1)
    return {'lo': lo, 'hi': hi, 'count': max(0, hi - lo + 1), 'L': (pL, qL), 'R': (pR, qR),
            'x_low': qL, 'x_high': qR}


def magic_check(m, a, b, N, s):
    """Brute force: does m work on every x <= N?"""
    return all((m * x) >> s == x * a // b for x in range(N + 1))


# ---------------------------------------------------------------- Smith normal form and Z/2^w systems

def v2(n):
    """The 2-adic valuation of a nonzero integer."""
    return (n & -n).bit_length() - 1


def smith(A, b=None):
    """Smith normal form of an integer matrix A (list of rows). Returns (D, V, Ub): the diagonal entries
    d_1..d_r (nonzero, each dividing the next), the unimodular column transform V (n x n, U A V = diag),
    and U b for an optional right-hand side b (the row operations applied to b)."""
    A = [list(map(int, r)) for r in A]
    m, n = len(A), len(A[0]) if A else 0
    V = [[int(i == j) for j in range(n)] for i in range(n)]
    ub = list(map(int, b)) if b is not None else [0] * m
    D = []
    t = 0
    while t < min(m, n):
        nz = [(abs(A[i][j]), i, j) for i in range(t, m) for j in range(t, n) if A[i][j]]
        if not nz:
            break
        _, i, j = min(nz)
        A[t], A[i] = A[i], A[t]
        ub[t], ub[i] = ub[i], ub[t]
        for r in A:
            r[t], r[j] = r[j], r[t]
        for r in V:
            r[t], r[j] = r[j], r[t]
        while True:
            p = A[t][t]
            done = True
            for i in range(t + 1, m):                   # clear column t
                q = A[i][t] // p
                if q:
                    A[i] = [x - q * y for x, y in zip(A[i], A[t])]
                    ub[i] -= q * ub[t]
                if A[i][t]:
                    done = False
            for j in range(t + 1, n):                   # clear row t
                q = A[t][j] // p
                if q:
                    for r in A:
                        r[j] -= q * r[t]
                    for r in V:
                        r[j] -= q * r[t]
                if A[t][j]:
                    done = False
            if done:
                # divisibility: if p does not divide some entry, fold that row in and repeat
                bad = next(((i, j) for i in range(t + 1, m) for j in range(t + 1, n) if A[i][j] % p), None)
                if bad is None:
                    break
                i = bad[0]
                A[t] = [x + y for x, y in zip(A[t], A[i])]
                ub[t] += ub[i]
                continue
            nz = [(abs(A[i][j]), i, j) for i in range(t, m) for j in range(t, n)
                  if A[i][j] and (i == t or j == t)]
            _, i, j = min(nz)
            A[t], A[i] = A[i], A[t]
            ub[t], ub[i] = ub[i], ub[t]
            for r in A:
                r[t], r[j] = r[j], r[t]
            for r in V:
                r[t], r[j] = r[j], r[t]
        if A[t][t] < 0:
            A[t] = [-x for x in A[t]]
            ub[t] = -ub[t]
        D.append(A[t][t])
        t += 1
    return D, V, ub


def solve_mod2w(A, b, w):
    """Count and describe the solutions of A x = b (mod 2^w). Returns a dict with the count (an int), the
    Smith diagonal, and a generator of all solutions when there are few."""
    n = len(A[0])
    D, V, ub = smith(A, b)
    M = 1 << w
    r = len(D)
    for c in ub[r:]:
        if c % M:
            return {'count': 0, 'diag': D, 'reason': 'inconsistent: a zero row with a nonzero right-hand side'}
    choices = []                                        # per coordinate of y: (first solution, step, how many)
    for d, c in zip(D, ub):
        g = min(v2(d), w)
        if c % (1 << g):
            return {'count': 0, 'diag': D, 'reason': f'{d} y = {c} has no solution mod 2^{w}'}
        dd, cc, mm = d >> g, (c >> g) % (M >> g), M >> g
        y0 = (cc * pow(dd % mm, -1, mm)) % mm if mm > 1 else 0
        choices.append((y0, mm, 1 << g))
    for _ in range(n - r):
        choices.append((0, 1, M))
    count = 1
    for _, _, k in choices:
        count *= k
    return {'count': count, 'diag': D, 'V': V, 'choices': choices, 'w': w}


def solutions_mod2w(sol, limit=10_000):
    """Enumerate solutions x = V y (mod 2^w) from solve_mod2w, if there are at most `limit`."""
    if sol['count'] == 0 or sol['count'] > limit:
        return
    M = 1 << sol['w']
    V = sol['V']
    ranges = [[(y0 + j * step) % M for j in range(k)] for y0, step, k in sol['choices']]
    for y in itertools.product(*ranges):
        yield tuple(sum(V[i][j] * y[j] for j in range(len(y))) % M for i in range(len(V)))


# ---------------------------------------------------------------- LLL and packed-field multipliers

def lll(B, delta=Fraction(3, 4)):
    """LLL reduction of the rows of an integer basis B, in exact rational arithmetic (small dimensions)."""
    B = [list(map(int, r)) for r in B]
    n = len(B)

    def dot(u, v):
        return sum(x * y for x, y in zip(u, v))

    def gso(B):
        Bs, mu = [], [[Fraction(0)] * n for _ in range(n)]
        for i in range(n):
            v = [Fraction(x) for x in B[i]]
            for j in range(i):
                mu[i][j] = Fraction(dot(B[i], Bs[j])) / dot(Bs[j], Bs[j]) if dot(Bs[j], Bs[j]) else Fraction(0)
                v = [x - mu[i][j] * y for x, y in zip(v, Bs[j])]
            Bs.append(v)
        return Bs, mu

    Bs, mu = gso(B)
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            q = round(mu[k][j])
            if q:
                B[k] = [x - q * y for x, y in zip(B[k], B[j])]
                Bs, mu = gso(B)
        if dot(Bs[k], Bs[k]) >= (delta - mu[k][k - 1] ** 2) * dot(Bs[k - 1], Bs[k - 1]):
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            Bs, mu = gso(B)
            k = max(k - 1, 1)
    return B


def pack_residues(M, fields, weights, s, t):
    mod = 1 << (s + t)
    return [((M << k) - (c << s)) % mod for (k, _), c in zip(fields, weights)]


def pack_ok(M, fields, weights, s, t):
    """The exact criterion: sum e_i D_i < 2^s."""
    return sum(e * D for e, (_, D) in zip(pack_residues(M, fields, weights, s, t), fields)) < (1 << s)


def pack_brute(M, fields, weights, s, t, W):
    """Brute force over every input (for tests and small boxes)."""
    mask = (1 << t) - 1
    for ds in itertools.product(*[range(D + 1) for _, D in fields]):
        x = sum(d << k for d, (k, _) in zip(ds, fields))
        if ((M * x) % (1 << W)) >> s & mask != sum(c * d for c, d in zip(weights, ds)):
            return False
    return True


def pack_enumerate(fields, weights, s, t, max_candidates=1 << 24):
    """Every M (mod 2^(s+t)) that works, by enumerating e_0 < 2^s / D_0 (needs a field at offset 0).
    Returns the list, or None if there are too many candidates to enumerate."""
    (k0, D0), c0 = fields[0], weights[0]
    assert k0 == 0
    n = ((1 << s) - 1) // max(D0, 1) + 1
    if n > max_candidates:
        return None
    try:
        import numpy as np
    except ImportError:
        np = None
    mod = 1 << (s + t)
    # numpy only while nothing can overflow int64: e < 2^(s+t), e * D_i and their sum must stay below 2^63
    # (an earlier version checked only s + t <= 62 and let e * D wrap, which accepted wrong multipliers)
    big = s + t + max(D for _, D in fields).bit_length() + len(fields).bit_length()
    if np is not None and big <= 62:
        e0 = np.arange(n, dtype=np.int64)
        M = (c0 << s) + e0
        total = e0 * D0
        alive = total < (1 << s)
        for (k, D), c in zip(fields[1:], weights[1:]):
            e = ((M << k) - (c << s)) % mod
            total = total + e * D
            alive &= total < (1 << s)
        return [int(m) % mod for m in M[alive] if pack_ok(int(m) % mod, fields, weights, s, t)]
    return [((c0 << s) + e) % mod for e in pack_second_field(fields, weights, s, t, n)
            if pack_ok(((c0 << s) + e) % mod, fields, weights, s, t)]


def pack_second_field(fields, weights, s, t, n):
    """The e_0 in [0, n) that the second field leaves possible, without trying each one (the pure-Python path;
    numpy filters every e_0 at once). With M = (c_0 << s) + e_0, the second residue is
    e_1 = (r_1 + e_0 2^k_1) mod 2^(s+t), r_1 = (c_0 2^(s+k_1) - c_1 2^s) mod 2^(s+t), and the criterion needs
    e_1 D_1 < 2^s (every term is >= 0), so e_1 < L = (2^s - 1) // D_1 + 1: for each wrap j of e_0 2^k_1 past a
    multiple of 2^(s+t), e_0 lies in one interval. A necessary condition only: pack_ok still decides.
    AI-assisted (Claude), human review required."""
    if len(fields) < 2 or fields[1][1] == 0:
        return range(n)
    (k1, D1), c0, c1 = fields[1], weights[0], weights[1]
    mod, step = 1 << (s + t), 1 << k1
    r1 = ((c0 << (s + k1)) - (c1 << s)) % mod
    L = ((1 << s) - 1) // D1 + 1
    wraps = (r1 + (n - 1) * step) // mod + 1
    if wraps >= n:
        return range(n)
    out = []
    for j in range(wraps):
        lo = max(0, -((r1 - j * mod) // step))            # ceil((j mod - r1) / 2^k1)
        hi = min(n - 1, (j * mod - r1 + L - 1) // step)
        out.extend(range(lo, hi + 1))
    return out


def pair_possible_any_shift(f0, f1, c0, c1, t):
    """Can fields f0 = (0, D0) and f1 = (k1, D1) with weights c0, c1 be combined at SOME shift s?
    With u = e_0 / 2^s in [0, 1/D0), the criterion reads  D0 u + D1 ((2^k1 u + r) mod 2^t) < 1,  where
    r = (2^k1 c0 - c1) mod 2^t, the same inequality for every s (only the grid of allowed u gets finer).
    Its left side is increasing between the points where 2^k1 u + r wraps past a multiple of 2^t, so its
    least values are at u = 0 (value D1 r) and at the first wrap point u1 = (2^t - r) / 2^k1 (value D0 u1).
    Returns (possible, reason)."""
    (k0, D0), (k1, D1) = f0, f1
    assert k0 == 0
    r = ((c0 << k1) - c1) % (1 << t)
    if D1 * r < 1:
        return True, 'r = 0'
    u1 = Fraction((1 << t) - r, 1 << k1)
    if D0 * u1 < 1:
        return True, f'first wrap at u = {u1}'
    return False, (f'r = (2^{k1} * {c0} - {c1}) mod 2^{t} = {r}; at u = 0 the sum is {D1} * {r} >= 1, and the first '
                   f'wrap is at u = (2^{t} - {r}) / 2^{k1} = {u1}, where {D0} u = {D0 * u1} >= 1')


def pack_lll(fields, weights, s, t):
    """Candidates M from LLL on the embedding lattice of the residues, weighted by the field ranges.
    Every candidate returned passes the exact criterion."""
    mod = 1 << (s + t)
    n = len(fields)
    scale = [max(D, 1) for _, D in fields]
    lam = 1 << s
    rows = [[(1 << k) * sc for (k, _), sc in zip(fields, scale)] + [0]]
    for i in range(n):
        rows.append([mod * scale[i] if j == i else 0 for j in range(n)] + [0])
    rows.append([-(c << s) * sc for c, sc in zip(weights, scale)] + [lam])
    red = lll(rows)
    out = set()
    for r in red:
        if abs(r[-1]) != lam:
            continue
        sign = 1 if r[-1] == lam else -1
        e = [sign * x // sc for x, sc in zip(r[:-1], scale)]
        # recover M from field 0 (offset 0): M = c_0 2^s + e_0 (mod 2^(s+t))
        (k0, _), c0 = fields[0], weights[0]
        if k0 == 0:
            M = ((c0 << s) + e[0]) % mod
            if pack_ok(M, fields, weights, s, t):
                out.add(M)
    return sorted(out)


# ---------------------------------------------------------------- command line

def _fields(text):
    out = []
    for part in text.split(','):
        k, D = part.split(':')
        out.append((int(k), int(D)))
    return out


EXAMPLES = {
    'day1-udot': 'Day 1: weights w0..w3 and accumulator K with  w . bytes(record) + K = ID  (mod 2^10) '
                 'for all 1000 records "abc\\n"',
}


def example_day1_udot():
    rows, rhs = [], []
    for a, b, c in itertools.product(range(10), repeat=3):
        rows.append([48 + a, 48 + b, 48 + c, 10, 1])
        rhs.append(100 * a + 10 * b + c)
    return rows, rhs, ['w0', 'w1', 'w2', 'w3', 'K'], 10


def _lean_out(dirname, cert):
    if cert is None:
        print('    no Lean certificate: neither the uniform lemma nor an exhaustive check applies')
        return
    name, text = cert
    print(f'    Lean certificate: {leancert.write(dirname, name, text)} (check: santa leancert FILE)')


def main_magic(argv):
    p = argparse.ArgumentParser(prog='santa magic', description='magic multipliers: floor(m x / 2^s) = floor(x a/b)')
    p.add_argument('--div', type=int, help='divide by this (a/b = 1/div)')
    p.add_argument('--num', type=int, default=1)
    p.add_argument('--den', type=int)
    p.add_argument('--max', type=int, required=True, help='largest input N')
    p.add_argument('--width', type=int, default=32, help='multiplier width W: m < 2^W')
    p.add_argument('--shift', type=int, help='only this shift s (default: every s up to 2W)')
    p.add_argument('--lean', metavar='DIR', help='write a Lean certificate for each multiplier printed')
    a = p.parse_args(argv)
    num, den = (1, a.div) if a.div else (a.num, a.den)
    (pL, qL), (pR, qR) = farey_neighbours(num, den, a.max)
    print(f'a/b = {num}/{den}, x in 0..{a.max}: Farey neighbours L = {pL}/{qL}, R = {pR}/{qR}')
    print(f'  valid m satisfy {pL}/{qL} <= m / 2^s < {pR}/{qR}; inputs x = {qL} and x = {qR} certify the ends')
    shifts = [a.shift] if a.shift is not None else range(0, 2 * a.width + 1)
    first = None
    for s in shifts:
        r = magic(num, den, a.max, s, limit=1 << a.width)
        if r['count'] and first is None:
            first = s
        if r['count'] and (a.shift is not None or s == first or s == a.width):
            ms = f'{r["lo"]}' if r['count'] == 1 else f'{r["lo"]} .. {r["hi"]}'
            tag = ' (the least shift)' if s == first else ''
            tag += ' (multiply-high)' if s == a.width else ''
            print(f'  s = {s:2d}: {r["count"]} multiplier(s): {ms}{tag}')
            if a.lean:
                _lean_out(a.lean, leancert.magic_lean(num, den, a.max, r['lo'], s,
                                                      f'santa magic --num {num} --den {den} --max {a.max} --shift {s}'))
    if first is None:
        print(f'  no multiplier below 2^{a.width} works at any shift up to {2 * a.width}')
    if a.div and a.div > 1:
        print(f'  x known to be a multiple of {a.div}: one multiply-low by the inverse mod 2^w, no shift '
              f'(santa jet divexact --d {a.div} --width {a.width})')
    return 0


def main_modlin(argv):
    p = argparse.ArgumentParser(prog='santa modlin', description='count solutions of A x = b mod 2^w')
    p.add_argument('--example', choices=sorted(EXAMPLES), required=True)
    p.add_argument('--bounds', help='keep solutions with each unknown in this signed range, e.g. -128:127 for w0..w3')
    a = p.parse_args(argv)
    rows, rhs, names, w = example_day1_udot()
    print(EXAMPLES[a.example])
    sol = solve_mod2w(rows, rhs, w)
    print(f'{len(rows)} equations, {len(names)} unknowns, mod 2^{w}: Smith diagonal {sol["diag"]}')
    print(f'solutions mod 2^{w}: {sol["count"]}')
    if sol['count']:
        sols = list(solutions_mod2w(sol, limit=1 << 22))
        for i, nm in enumerate(names):
            vals = sorted({x[i] for x in sols})
            print(f'  {nm}: {"forced to " + str(vals[0]) if len(vals) == 1 else f"{len(vals)} values"}')
    return 0


def main_pack(argv):
    p = argparse.ArgumentParser(prog='santa pack',
                                description='one multiply, shift and mask that combines packed fields')
    p.add_argument('--fields', required=True, help='offset:max per field, e.g. 0:99,16:99')
    p.add_argument('--weights', required=True, help='c_i, e.g. 100,1')
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--max-enumerate', type=int, default=1 << 24)
    p.add_argument('--any-shift', action='store_true', help='decide every shift at once (pairs + enumeration)')
    p.add_argument('--lean', metavar='DIR', help='write a Lean certificate for the multiplier found (lean/Santa/Cert.lean)')
    a = p.parse_args(argv)
    fields = _fields(a.fields)
    weights = [int(x) for x in a.weights.split(',')]
    if a.any_shift:
        verdict, why = any_shift_multi(fields, weights, a.width, a.max_enumerate)
        print(f'{verdict}: {why}')
        return 0
    t = max(1, sum(c * D for c, (_, D) in zip(weights, fields)).bit_length())
    print(f'fields {fields}, weights {weights}: result needs t = {t} bits; multiplier width {a.width}')
    found_any = False
    for s in range(0, a.width - t + 1):
        sols = pack_enumerate(fields, weights, s, t, a.max_enumerate)
        how = 'exact (every candidate enumerated)'
        if sols is None:
            sols = pack_lll(fields, weights, s, t)
            how = 'LLL (verified; other solutions may exist)'
        if sols:
            found_any = True
            shown = ', '.join(hex(m) for m in sols[:4]) + (' ...' if len(sols) > 4 else '')
            print(f'  s = {s}: {len(sols)} multiplier(s) mod 2^{s + t}, {how}: {shown}')
            if a.lean:
                _lean_out(a.lean, leancert.pack_lean(sols[0], fields, weights, s, t,
                                                     f'santa pack --fields {a.fields} --weights {a.weights}'))
            break
        elif how.startswith('exact'):
            continue
    if not found_any:
        print(f'  none found at any shift s <= {a.width - t} '
              f'(exact wherever enumeration was possible, LLL elsewhere)')
        for i in range(1, len(fields)):
            sub = [(fields[0][0], fields[0][1]), (fields[i][0] - fields[0][0], fields[i][1])]
            ok, why = pair_possible_any_shift(sub[0], sub[1], weights[0], weights[i], t)
            if not ok:
                print(f'  impossible at EVERY shift and width: fields 0 and {i} alone already fail. {why}')
                break
    return 0


def any_shift_multi(fields, weights, width=64, max_candidates=1 << 24):
    """N28: can ONE multiply, shift and mask combine these fields at ANY shift s (result in bits s..s+t-1 of a
    width-bit product)? Every pair of fields is a necessary sub-problem (set the other fields to 0): a pair
    (i, j) with field i at offset k_i is the two-field problem shifted down by k_i, so the every-shift pair
    test rules out all s >= k_i. Shifts below that are enumerated exactly. Returns (verdict, reason) with
    verdict 'impossible', 'possible' (a multiplier found) or 'unknown'."""
    t = max(1, sum(c * D for c, (_, D) in zip(weights, fields)).bit_length())
    best = None
    for i, j in itertools.combinations(range(len(fields)), 2):
        (ki, Di), (kj, Dj) = fields[i], fields[j]
        ok, why = pair_possible_any_shift((0, Di), (kj - ki, Dj), weights[i], weights[j], t)
        if not ok and (best is None or ki < best[0]):
            best = (ki, i, j, why)
    if best is None:
        return 'unknown', 'every pair can be combined at some shift; the pair test decides nothing'
    ki, i, j, why = best
    for s in range(0, min(ki, width - t + 1)):
        sols = pack_enumerate(fields, weights, s, t, max_candidates)
        if sols is None:
            return 'unknown', f'pair ({i}, {j}) rules out s >= {ki}; s = {s} is too big to enumerate'
        if sols:
            return 'possible', f'multiplier {sols[0]:#x} at s = {s}'
    return 'impossible', (f'fields {i} and {j} fail at every shift >= {ki} ({why}); ' +
                          (f'shifts 0..{ki - 1} enumerated exactly: none' if ki else 'no lower shifts'))


# ---------------------------------------------------------------- one multiply-high per divisor, as a C test

def ceil_works(A, N, K, cap=None):
    """Day 5's question for divisor A: does c = ceil(2^K / A) give floor(c v / 2^K) = floor(v / A) for every
    0 <= v <= N (and c < cap)? Exact: the worst v is q = A floor((N + 1) / A) - 1, the largest v <= N with
    v mod A = A - 1, and the test is c A q < 2^K (q + 1) (Theorem 15.5's interval, at the one candidate c)."""
    c = ((1 << K) + A - 1) // A
    if cap is not None and c >= cap:
        return False, c
    q = A * ((N + 1) // A) - 1
    if q < 0:
        return True, c
    return c * A * q < (1 << K) * (q + 1), c


def one_multiply_divisors(N, K, cap=None, amax=None):
    """Every divisor 2..amax for which the rounded-up multiplier is exact on 0..N."""
    return [A for A in range(2, (amax or N) + 1) if ceil_works(A, N, K, cap)[0]]


def c_test(N, K, cap=None):
    """The test as one line of C, for a code generator (Day 5's compile_asm uses it)."""
    capt = f'c1 < {cap} && ' if cap else ''
    return (f'uint64_t c1 = ((1ULL << {K}) + A - 1) / A, q = A * (({N} + 1) / A) - 1;\n'
            f'int one_mulhi = {capt}c1 * A * q < (1ULL << {K}) * (q + 1);')


def main_divisors(argv):
    p = argparse.ArgumentParser(prog='santa magic --divisors',
                                description='which divisors need only one multiply-high on 0..N')
    p.add_argument('--max', type=int, required=True, help='largest input N')
    p.add_argument('--shift', type=int, required=True, help='K: the product is shifted right by K')
    p.add_argument('--cap', type=int, help='the multiplier must be below this (e.g. 32768 for sqdmulh)')
    p.add_argument('--amax', type=int, help='largest divisor (default N)')
    p.add_argument('--old', action='store_true', help="also show what the sufficient test N (cA - 2^K) < 2^K finds")
    a = p.parse_args(argv)
    good = one_multiply_divisors(a.max, a.shift, a.cap, a.amax)
    print(f'{len(good)} divisors in 2..{a.amax or a.max} need one multiply-high (K = {a.shift}'
          + (f', c < {a.cap}' if a.cap else '') + f'): {good[:12]}{" ..." if len(good) > 12 else ""}')
    if a.old:
        old = [A for A in range(2, (a.amax or a.max) + 1)
               if (lambda c: (a.cap is None or c < a.cap) and a.max * (c * A - (1 << a.shift)) < (1 << a.shift))(
                   ((1 << a.shift) + A - 1) // A)]
        print(f'the sufficient test finds {len(old)}; it misses {sorted(set(good) - set(old))}')
    print('C:\n' + c_test(a.max, a.shift, a.cap))
    return 0
