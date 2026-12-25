"""santa transpose: the least number of two-source shuffles that transpose an n x n matrix of elements held
one row per register, and a checker for concrete programs.

Theorem (Floyd-style). Let every instruction write one register, each of whose n elements is a copy of one
element of at most two source registers (any two-source permute or blend at element granularity:
vpunpck*qdq, vshufi64x2, vpermt2q / vpermi2q, valignq, vpblendmq, zip / trn / ext on NEON). Then transposing
an n x n matrix (n a power of two, rows in registers) takes at least n log2 n instructions.

Proof. Fix output column register R_j. Each of its n elements (i, j) came from row register i along a unique
path of instructions (each output element copies one source element). For a register r and a set E of its
elements that came from distinct row registers, put f(r, E) = sum over e in E of 2^-(length of e's path into r).
At a row register f <= 1 (E has at most one element there); at an instruction with sources a and b, E splits
into E_a and E_b, both again from distinct rows, so f(r, E) = (f(a, E_a) + f(b, E_b)) / 2 <= 1. Hence
sum 2^-len(e) <= 1 over R_j's n elements (Kraft), and so sum len(e) >= n log2 n. Over all n columns the path
lengths add to at least n^2 log2 n. An instruction's output has n slots, each holding one element (i, j),
which lies on the path of at most one final element (R_j holds (i, j) once); so each instruction carries at
most n of these path steps, and there are at least n log2 n instructions. For n = 8: 24.

Not covered: instructions that build an element from bits of two elements (vpalignr, vpshldq, byte permutes
when the elements are wider than a byte).
"""
import math
import sys


def lower_bound(n):
    return int(n * math.log2(n))


def run(program, n=8):
    """program: list of (dst, op, args); registers hold tuples of (row, col) tokens. Rows start in 'r0'..'r{n-1}'.
    ops: 'unpcklqdq' a b, 'unpckhqdq' a b (128-bit lanes, two elements each), 'shufi64x2' a b imm (n = 8),
    'permt2q' a idx b (index list: < n from a, >= n from b). Returns the registers and the instruction count."""
    regs = {f'r{i}': tuple((i, j) for j in range(n)) for i in range(n)}
    count = 0
    for dst, op, args in program:
        if op == 'unpcklqdq':
            a, b = regs[args[0]], regs[args[1]]
            regs[dst] = tuple(x for l in range(n // 2) for x in (a[2 * l], b[2 * l]))
        elif op == 'unpckhqdq':
            a, b = regs[args[0]], regs[args[1]]
            regs[dst] = tuple(x for l in range(n // 2) for x in (a[2 * l + 1], b[2 * l + 1]))
        elif op == 'shufi64x2':
            a, b, imm = regs[args[0]], regs[args[1]], args[2]
            lanes = [a[2 * ((imm >> 0) & 3):][:2], a[2 * ((imm >> 2) & 3):][:2],
                     b[2 * ((imm >> 4) & 3):][:2], b[2 * ((imm >> 6) & 3):][:2]]
            regs[dst] = tuple(x for ln in lanes for x in ln)
        elif op == 'permt2q':
            a, idx, b = regs[args[0]], args[1], regs[args[2]]
            regs[dst] = tuple(a[k] if k < n else b[k - n] for k in idx)
        else:
            raise ValueError(op)
        count += 1
    return regs, count


def is_transpose(regs, outs, n=8):
    return all(regs[o] == tuple((i, j) for i in range(n)) for j, o in enumerate(outs))


def day4_vpermt2q():
    """advent_of_lean 04/asm/day04_x86_64.S as it was: 8 unpacks, 16 vpermt2q (plus 8 register copies)."""
    ia, ib = [0, 1, 8, 9, 4, 5, 12, 13], [2, 3, 10, 11, 6, 7, 14, 15]
    il, ih = [0, 1, 2, 3, 8, 9, 10, 11], [4, 5, 6, 7, 12, 13, 14, 15]
    p = []
    for k in range(4):
        p += [(f'u{k}', 'unpcklqdq', (f'r{2 * k}', f'r{2 * k + 1}')), (f'v{k}', 'unpckhqdq', (f'r{2 * k}', f'r{2 * k + 1}'))]
    p += [('a0', 'permt2q', ('u0', ia, 'u1')), ('a2', 'permt2q', ('u0', ib, 'u1')),
          ('a1', 'permt2q', ('v0', ia, 'v1')), ('a3', 'permt2q', ('v0', ib, 'v1')),
          ('b0', 'permt2q', ('u2', ia, 'u3')), ('b2', 'permt2q', ('u2', ib, 'u3')),
          ('b1', 'permt2q', ('v2', ia, 'v3')), ('b3', 'permt2q', ('v2', ib, 'v3'))]
    p += [('R0', 'permt2q', ('a0', il, 'b0')), ('R4', 'permt2q', ('a0', ih, 'b0')),
          ('R2', 'permt2q', ('a2', il, 'b2')), ('R6', 'permt2q', ('a2', ih, 'b2')),
          ('R1', 'permt2q', ('a1', il, 'b1')), ('R5', 'permt2q', ('a1', ih, 'b1')),
          ('R3', 'permt2q', ('a3', il, 'b3')), ('R7', 'permt2q', ('a3', ih, 'b3'))]
    return p


def day4_shufi():
    """The non-destructive form: 8 unpacks, then a 4 x 4 transpose of 128-bit lanes in two rounds of
    vshufi64x2 (imm 0x88 = lanes 0, 2 of each source; 0xdd = lanes 1, 3). No copies, no index registers."""
    p = []
    for k in range(4):
        p += [(f'u{k}', 'unpcklqdq', (f'r{2 * k}', f'r{2 * k + 1}')), (f'v{k}', 'unpckhqdq', (f'r{2 * k}', f'r{2 * k + 1}'))]
    for h in 'uv':
        p += [(f'{h}P', 'shufi64x2', (f'{h}0', f'{h}1', 0x88)), (f'{h}P2', 'shufi64x2', (f'{h}0', f'{h}1', 0xDD)),
              (f'{h}Q', 'shufi64x2', (f'{h}2', f'{h}3', 0x88)), (f'{h}Q2', 'shufi64x2', (f'{h}2', f'{h}3', 0xDD))]
    for h, base in (('u', 0), ('v', 1)):
        p += [(f'R{base}', 'shufi64x2', (f'{h}P', f'{h}Q', 0x88)), (f'R{base + 4}', 'shufi64x2', (f'{h}P', f'{h}Q', 0xDD)),
              (f'R{base + 2}', 'shufi64x2', (f'{h}P2', f'{h}Q2', 0x88)), (f'R{base + 6}', 'shufi64x2', (f'{h}P2', f'{h}Q2', 0xDD))]
    return p


def main(argv=None):
    argv = list(argv or [])
    if argv and argv[0] == 'bounds':
        main_bounds()
        return 0
    if argv and argv[0] == 'pressure':
        main_pressure()
        return 0
    n = 8
    print(f'least two-source element shuffles for an {n} x {n} transpose: {lower_bound(n)} (Floyd-style bound)')
    for name, prog in (('day4 as it was (vpermt2q)', day4_vpermt2q()), ('day4 vshufi64x2', day4_shufi())):
        regs, c = run(prog, n)
        ok = is_transpose(regs, [f'R{j}' for j in range(n)], n)
        print(f'  {name}: {"a transpose" if ok else "NOT a transpose"} in {c} shuffles'
              + (' = the bound: optimal' if ok and c == lower_bound(n) else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())


# ---------------------------------------------------------------- N26 / N27: the bound for any gather pattern

def tree_cost(m, r=2):
    """Least sum of leaf depths for m leaves in an r-ary merge tree, every leaf at depth >= 1 (Kraft:
    sum r^-depth <= 1). Huffman on equal weights, padded with zero-weight leaves."""
    if m <= 1:
        return m
    import heapq
    pad = (-(m - 1)) % (r - 1)
    h = [(1, 0)] * m + [(0, 0)] * pad          # (weight = real leaves under it, total depth of real leaves)
    heapq.heapify(h)
    while len(h) > 1:
        group = [heapq.heappop(h) for _ in range(r)]
        w = sum(g[0] for g in group)
        heapq.heappush(h, (w, sum(g[1] for g in group) + w))
    return h[0][1]


def gather_bound(outputs, slots, r=2):
    """Least instructions for any program of r-source copy instructions (each output slot a copy of one source
    slot; `slots` per register) that builds every register in `outputs` (each a list of origin-register names,
    one per element; every element used at most once over all outputs). Per output, elements are grouped into
    sets with distinct origins (one from each origin while any remain); each set of m costs tree_cost(m, r)
    path steps, and one instruction carries at most `slots` steps."""
    import math
    steps = 0
    for out in outputs:
        counts = {}
        for o in out:
            counts[o] = counts.get(o, 0) + 1
        c = sorted(counts.values(), reverse=True)
        while any(c):
            m = sum(1 for x in c if x > 0)
            steps += tree_cost(m, r)
            c = [x - 1 if x > 0 else 0 for x in c]
    return max(len(outputs), math.ceil(steps / slots)), steps


def examples():
    rows = []
    for n in (4, 8, 16):
        outs = [[f'r{i}' for i in range(n)] for _ in range(n)]
        rows.append((f'{n} x {n} transpose, 2-source', gather_bound(outs, n)[0], f'{lower_bound(n)} (n log2 n)'))
    outs = [[f'r{i}' for i in range(8)] for _ in range(8)]
    rows.append(('8 x 8 transpose, bit-copy ops at bit level (512-bit slots)', gather_bound([o * 64 for o in outs], 8 * 64)[0], 'same as element level'))
    rows.append(('8 x 8 transpose, 3-source selects', gather_bound(outs, 8, r=3)[0], 'ternary Kraft'))
    for V, isa in ((16, 'NEON'), (64, 'AVX-512')):
        src = [f'in{k // V}' for k in range(3 * V)]
        planes = [[src[3 * i + c] for i in range(V)] for c in range(3)]
        rows.append((f'RGB deinterleave, 3 x {V} bytes ({isa}), 2-source', gather_bound(planes, V)[0], '2 per plane known: 6'))
    return rows


def main_bounds():
    for name, b, note in examples():
        print(f'  {name}: at least {b}   ({note})')
    for V in (16, 64):
        b, why = deinterleave3_bound(V)
        print(f'  RGB deinterleave, 3 x {V}, with the capacity argument: at least {b}   ({why})')


# ---------------------------------------------------------------- N37: register pressure as a second cost

def pressure(program, outputs, constants=0, destructive=()):
    """Instructions (adding a copy before each destructive op whose overwritten source is still needed),
    and the most registers live at once (values plus `constants` index registers)."""
    last = {}
    for k, (dst, op, args) in enumerate(program):
        for a in args:
            if isinstance(a, str):
                last[a] = k
    for o in outputs:
        last[o] = len(program)
    live = {f'r{i}' for i in range(8)}
    peak, copies = len(live), 0
    for k, (dst, op, args) in enumerate(program):
        if op in destructive:
            src = args[0]
            if last.get(src, -1) > k:
                copies += 1          # vpermt2q overwrites its first table: copy it first if it is used later
        live.add(dst)
        peak = max(peak, len(live) + constants)
        live = {v for v in live if last.get(v, -1) > k or v in outputs}
    return len(program) + copies, peak


def main_pressure():
    outs = [f'R{j}' for j in range(8)]
    for name, prog, consts, destr in (('vpermt2q form', day4_vpermt2q(), 4, ('permt2q',)),
                                      ('vshufi64x2 form', day4_shufi(), 0, ())):
        n, peak = pressure(prog, outs, consts, destr)
        print(f'  {name}: {n} instructions (24 shuffles + {n - 24} copies), at most {peak} vector registers live')


def deinterleave3_bound(V):
    """N26: three registers of V elements interleaved as x0 y0 z0 x1 ... into three planes, with two-source
    shuffles. Kraft gives gather_bound; a capacity argument can do better. Each plane needs elements from all
    three registers. A final instruction reads two registers: two inputs give only two of the three classes;
    an input and an intermediate I need I to hold the plane's other two classes (`pair` elements); two
    intermediates need the whole plane (V) inside them. With only two intermediates of V slots:
      - one intermediate can serve at most one plane alone (two planes' pairs exceed V),
      - so some plane uses both intermediates, needing V free slots in them, while the others take 2 pair,
      - and all planes from both intermediates needs 3V <= 2V. Returns (bound, reason)."""
    cls = {}
    for k in range(3 * V):
        plane, origin = k % 3, k // V
        cls[(plane, origin)] = cls.get((plane, origin), 0) + 1
    pair = min(cls[(p, a)] + cls[(p, b)] for p in range(3) for a, b in ((0, 1), (0, 2), (1, 2)))
    kraft = gather_bound([[f'in{k // V}' for k in range(3 * V)][c::3] for c in range(3)], V)[0]
    one_serves_two = 2 * pair <= V
    third_fits = 2 * V - 2 * pair >= V          # both intermediates host one plane's pair each, room for a whole plane?
    two_whole = 2 * V >= 2 * V + pair           # two planes whole inside the intermediates, and a pair for the third
    if not one_serves_two and not third_fits and not two_whole:
        return max(kraft, 6), (f'two intermediates cannot serve three planes: a pair needs {pair} of {V} slots, '
                               f'so each intermediate serves one plane, leaving {2 * V - 2 * pair} < {V} for the third')
    return kraft, 'capacity does not decide; Kraft bound only'
