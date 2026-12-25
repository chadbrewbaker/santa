# AI-assisted (Claude), human review required. Moved from costkit (costkit/synth.py, 2026-12-09); santa is
# now its home: santa search / unique / nogo run it.
"""synth: counterexample-guided synthesis (CEGIS) of short straight-line bit-vector programs, with z3.

    python3 -m santa synth run SPEC [--max-len N] [--min-len N] [--ops a,b,...] [--width W] [--lean OUT]
    python3 -m santa synth specs
    python3 -m santa synth selftest
    (santa search, santa unique and santa nogo are the front ends)

A program is a list of instructions; each takes its operands from the inputs, from earlier results, or from
its own constant (a hole the solver fills). The last result is the output. For each length from --min-len:

  1. synthesis: z3 finds opcodes, operand choices and constants that agree with the spec on the example set
     (at first a few random inputs);
  2. verification: the candidate is checked on every input of the spec's domain (exhaustively when the
     domain is small enough, e.g. Day 6's windows: 16 byte values per byte), or by z3 over all inputs;
  3. a failing input joins the example set and we go back to 1.

If step 1 is unsatisfiable, no program of that length exists in this grammar, with any constants: the
examples are a subset of the domain, so this is a proof of minimality (for the grammar, the length and the
operand model). The first length that succeeds gives a verified program of least length.

--lean writes a Lean file stating the program equals the spec on the whole domain, proved by `bv_decide`
(core Lean: SAT with an LRAT certificate checked in the kernel), for specs that give a Lean form.

Ops (32-bit unless --width): add sub and or xor andn (a & ~b) not neg mul shl shr sar (by the second operand,
a result of 0 for counts >= width as on AVX-512 vpsllvd/vpsrlvd), shli shri sari (by a constant), lzcnt,
popcnt, min max (unsigned), addb subb (per-byte add / sub, SIMD lanes), cmov-free select is not an op.
NEON's three-operand logic: eor3 (a ^ b ^ c), bcax (a ^ (b & ~c)), bsl (mask, a, b: a where mask is 1, else b).
Any operand may be the instruction's constant; two constant operands are the same constant (one hole).
"""
import os, sys, random, time, itertools
import z3

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- semantics

UNARY = {'not', 'neg', 'lzcnt', 'popcnt', 'shli', 'shri', 'sari', 'dot4', 'gf2aff', 'ctz', 'eqz', 'zero'}      # shli etc. use the constant as amount


def z_lzcnt(x, W):
    """Binary search: 5 steps of test-and-shift for 32 bits, then the zero case."""
    n = z3.BitVecVal(0, W)
    y = x
    step = W // 2
    while step >= 1:
        top = z3.LShR(y, W - step) == 0
        n = z3.If(top, n + step, n)
        y = z3.If(top, y << step, y)
        step //= 2
    return z3.If(x == 0, z3.BitVecVal(W, W), n)


def z_popcnt(x, W):
    return sum(z3.ZeroExt(W - 1, z3.Extract(i, i, x)) for i in range(W))


def z_bytewise(a, b, W, f):
    """Per-byte f on W-bit lanes (W a multiple of 8). One byte (W = 8) is f itself: z3.Concat needs two parts."""
    parts = [f(z3.Extract(8 * i + 7, 8 * i, a), z3.Extract(8 * i + 7, 8 * i, b)) for i in reversed(range(W // 8))]
    return z3.Concat(*parts) if len(parts) > 1 else parts[0]


def z_pmulb(x, y):
    """NEON pmul on one byte: the carry-less product, low 8 bits."""
    r = z3.BitVecVal(0, 8)
    for i in range(8):
        r = r ^ z3.If(z3.Extract(i, i, y) == 1, x << i, z3.BitVecVal(0, 8))
    return r


def z_tern(a, b, c, imm, W):
    r = z3.BitVecVal(0, W)
    full = z3.BitVecVal((1 << W) - 1, W)
    for i in range(8):
        ta = a if (i >> 2) & 1 else ~a
        tb = b if (i >> 1) & 1 else ~b
        tc = c if i & 1 else ~c
        bit = z3.Extract(i, i, imm)
        r = r | z3.If(bit == 1, ta & tb & tc, z3.BitVecVal(0, W))
    return r


def z_dot4(a, c, W):
    acc = z3.BitVecVal(0, W)
    for i in range(4):
        acc = acc + z3.ZeroExt(W - 8, z3.Extract(8 * i + 7, 8 * i, a)) * z3.SignExt(W - 8, z3.Extract(8 * i + 7, 8 * i, c))
    return acc


def z_gf2(a, mat, W):
    out = []
    for byte in range(W // 8):
        x = z3.Extract(8 * byte + 7, 8 * byte, a)
        bits = []
        for bit in range(8):
            row = z3.Extract(8 * (7 - bit) + 7, 8 * (7 - bit), mat)
            v = x & row
            par = z3.Extract(0, 0, v)
            for k in range(1, 8):
                par = par ^ z3.Extract(k, k, v)
            bits.append(par)
        out.append(z3.Concat(*reversed(bits)))
    return z3.Concat(*reversed(out)) if len(out) > 1 else out[0]


SHIFT_IMM = ('shli', 'shri', 'sari')
TERNARY = ('eor3', 'bcax', 'bsl', 'mla', 'mls', 'uaba')          # three operands; a program (op, i, j, c) carries the third in c, see third()
ALL_OPS = ('zero', 'ternlog', 'dot4', 'gf2aff', 'add', 'sub', 'and', 'or', 'xor', 'andn', 'not', 'neg', 'mul', 'mulhu',
           'shl', 'shr', 'sar', 'shli', 'shri', 'sari', 'lzcnt', 'popcnt', 'min', 'max', 'addb', 'subb', 'pmulb',
           # WebAssembly's own (santa wasm synth): shifts and rotates by the amount mod the width, trailing zeros,
           # and comparisons that give 0 or 1
           'shlm', 'shrm', 'sarm', 'rotl', 'rotr', 'ctz', 'eqz', 'ltu', 'lts', 'eq', 'ne',
           *TERNARY,
           # NEON's other lane instructions (santa window --neon): compares that give all ones, saturating and halving
           # arithmetic, shifts that insert into or add to a second register
           'orn', 'cmeq', 'cmhi', 'cmhs', 'cmgt', 'cmge', 'cmtst', 'smin', 'smax', 'uabd', 'uqadd', 'uqsub', 'uhadd', 'urhadd',
           'sli', 'sri', 'usra')
SHIFT_TWO = ('sli', 'sri', 'usra')         # two registers and a shift amount in the constant hole
BYTE_OPS = ('addb', 'subb', 'gf2aff', 'pmulb')


# Ops whose result mod 2^w depends only on their operands mod 2^w: a program over them, run at a wider width
# and truncated, is a program at width w. So a refutation at width w ("no program of length k") also holds
# at every wider width, for specs whose values fit in w bits on the domain. Right shifts, the high half of a
# product, counts and unsigned comparisons look at bits above w and break this.
TRUNCATION_SAFE = {'add', 'sub', 'and', 'or', 'xor', 'andn', 'not', 'neg', 'mul', 'shli', 'addb', 'subb', 'pmulb', 'ternlog', 'zero',
                   'eor3', 'bcax', 'bsl', 'mla', 'mls', 'orn', 'sli'}


def transfers(ops):
    """(True, []) if a refutation with these ops at one width holds at every wider width; else (False, the ops
    that break it). A left shift commutes with truncation, but a wider lane also has shifts by this width or more,
    whose low bits are 0 and which `shli` here (0..W-1) cannot make: it needs `zero` in the grammar beside it. (Until
    2026-12-21 it did not, and explain said nothing beats (x << 5) << 4, though x << 9 does. Lean's
    refutation_transfers is right: its shli takes any amount.)"""
    bad = [op for op in ops if op not in TRUNCATION_SAFE or (op in ('shli', 'sli') and 'zero' not in ops)]
    return not bad, bad


def lift_line(ops, W):
    ok, bad = transfers(ops)
    return f'  (refutations here hold at width {W}' + (' and at every wider width)' if ok else
                                                       f' only: {", ".join(bad)} can do more in a wider lane, so wider widths stay open)')


def check_ops(ops, W):
    """Reject op sets that the lane width can't hold, with a message instead of a z3 error deep in CEGIS."""
    if W < 1 or W & (W - 1):
        raise ValueError(f'width {W}: must be a power of two (shift amounts are taken mod the width)')
    unknown = [op for op in ops if op not in ALL_OPS]
    if unknown:
        raise ValueError(f'unknown ops: {", ".join(unknown)}')
    bad = [op for op in ops if op in BYTE_OPS and W % 8]
    if bad:
        raise ValueError(f'{", ".join(bad)} work on bytes: width {W} is not a multiple of 8')
    if 'dot4' in ops and W < 32:
        raise ValueError(f'dot4 sums four bytes into a 32-bit lane: width {W} is too narrow')


def third(op, c, W):
    """(index of the third operand or -1, the constant) of a program's c: ternary ops keep index + 1 above bit W"""
    return ((c >> W) - 1, c & ((1 << W) - 1)) if op in TERNARY else (None, c)


def reads(op, i, j, c, W):
    """the values an instruction reads (indices of inputs and earlier results), constants left out"""
    d = third(op, c, W)[0]
    return [x for x in (i, j, d) if x is not None and x >= 0]


def z_op(op, a, b, c, W, imm=None, mat=None, d=None):
    """a, b: operands (b may be the constant c for binary ops chosen that way); c: the constant.
    ternlog takes a, b and the constant c as its three inputs, with its own 8-bit immediate; gf2aff a 64-bit matrix.
    d: the third operand of a ternary op."""
    if op == 'eor3': return a ^ b ^ d
    if op == 'bcax': return a ^ (b & ~d)
    if op == 'bsl': return (a & b) | (~a & d)
    if op == 'mla': return a + b * d
    if op == 'mls': return a - b * d
    if op == 'uaba': return a + z3.If(z3.UGE(b, d), b - d, d - b)
    if op == 'orn': return a | ~b
    if op in SHIFT_TWO:
        k = c & (W - 1)
        if op == 'sli': return (b << k) | (a & ~(z3.BitVecVal(-1, W) << k))
        if op == 'usra': return a + z3.LShR(b, k)
        return z3.LShR(b, k) | (a & ~z3.LShR(z3.BitVecVal(-1, W), k))
    if op in ('cmeq', 'cmhi', 'cmhs', 'cmgt', 'cmge', 'cmtst'):
        t = {'cmeq': lambda: a == b, 'cmhi': lambda: z3.UGT(a, b), 'cmhs': lambda: z3.UGE(a, b), 'cmgt': lambda: a > b,
             'cmge': lambda: a >= b, 'cmtst': lambda: a & b != 0}[op]()
        return z3.If(t, z3.BitVecVal(-1, W), z3.BitVecVal(0, W))
    if op == 'smin': return z3.If(a <= b, a, b)
    if op == 'smax': return z3.If(a >= b, a, b)
    if op == 'uabd': return z3.If(z3.UGE(a, b), a - b, b - a)
    if op == 'uqadd': return z3.If(z3.ULT(a + b, a), z3.BitVecVal(-1, W), a + b)
    if op == 'uqsub': return z3.If(z3.UGE(a, b), a - b, z3.BitVecVal(0, W))
    if op == 'uhadd': return (a & b) + z3.LShR(a ^ b, 1)
    if op == 'urhadd': return (a | b) - z3.LShR(a ^ b, 1)
    if op == 'zero': return z3.BitVecVal(0, W)      # what a wide shl by W or more is, cut to W bits (transfers)
    if op == 'ternlog': return z_tern(a, b, c, imm, W)
    if op == 'dot4': return z_dot4(a, c, W)
    if op == 'gf2aff': return z_gf2(a, mat, W)
    if op == 'add': return a + b
    if op == 'sub': return a - b
    if op == 'and': return a & b
    if op == 'or': return a | b
    if op == 'xor': return a ^ b
    if op == 'andn': return a & ~b
    if op == 'not': return ~a
    if op == 'neg': return -a
    if op == 'mul': return a * b
    if op == 'mulhu': return z3.Extract(2 * W - 1, W, z3.ZeroExt(W, a) * z3.ZeroExt(W, b))
    if op == 'shl': return a << b
    if op == 'shr': return z3.LShR(a, b)
    if op == 'sar': return z3.If(z3.UGE(b, W), a >> (W - 1), a >> b)
    if op == 'shli': return a << (c & (W - 1))
    if op == 'shri': return z3.LShR(a, c & (W - 1))
    if op == 'sari': return a >> (c & (W - 1))
    if op == 'lzcnt': return z_lzcnt(a, W)
    if op == 'popcnt': return z_popcnt(a, W)
    if op == 'shlm': return a << (b & (W - 1))
    if op == 'shrm': return z3.LShR(a, b & (W - 1))
    if op == 'sarm': return a >> (b & (W - 1))
    if op == 'rotl': return z3.RotateLeft(a, b & (W - 1))
    if op == 'rotr': return z3.RotateRight(a, b & (W - 1))
    if op == 'ctz':
        r = z3.BitVecVal(W, W)
        for i in reversed(range(W)):
            r = z3.If(z3.Extract(i, i, a) == 1, z3.BitVecVal(i, W), r)
        return r
    one, zero = z3.BitVecVal(1, W), z3.BitVecVal(0, W)
    if op == 'eqz': return z3.If(a == 0, one, zero)
    if op == 'ltu': return z3.If(z3.ULT(a, b), one, zero)
    if op == 'lts': return z3.If(a < b, one, zero)
    if op == 'eq': return z3.If(a == b, one, zero)
    if op == 'ne': return z3.If(a != b, one, zero)
    if op == 'min': return z3.If(z3.ULE(a, b), a, b)
    if op == 'max': return z3.If(z3.UGE(a, b), a, b)
    if op == 'addb': return z_bytewise(a, b, W, lambda x, y: x + y)
    if op == 'subb': return z_bytewise(a, b, W, lambda x, y: x - y)
    if op == 'pmulb': return z_bytewise(a, b, W, z_pmulb)
    raise KeyError(op)


def py_op(op, a, b, c, W, d=None):
    M = (1 << W) - 1
    if op == 'eor3': return a ^ b ^ d
    if op == 'bcax': return a ^ (b & ~d & M)
    if op == 'bsl': return (a & b) | (~a & d & M)
    if op == 'mla': return (a + b * d) & M
    if op == 'mls': return (a - b * d) & M
    if op == 'uaba': return (a + abs(b - d)) & M
    if op == 'orn': return a | (~b & M)
    if op == 'sli':
        k = c & (W - 1)
        return (b << k) & M | a & ((1 << k) - 1)
    if op == 'sri':
        k = c & (W - 1)
        return b >> k | a & ~(M >> k) & M
    if op == 'usra': return (a + (b >> (c & (W - 1)))) & M
    if op == 'cmeq': return M * (a == b)
    if op == 'cmhi': return M * (a > b)
    if op == 'cmhs': return M * (a >= b)
    if op == 'cmtst': return M * (a & b != 0)
    if op in ('cmgt', 'cmge', 'smin', 'smax'):
        h = 1 << (W - 1)
        x, y = a ^ h, b ^ h                    # signed order as unsigned
        return {'cmgt': M * (x > y), 'cmge': M * (x >= y), 'smin': min(x, y) ^ h, 'smax': max(x, y) ^ h}[op]
    if op == 'uabd': return abs(a - b)
    if op == 'uqadd': return min(a + b, M)
    if op == 'uqsub': return max(a - b, 0)
    if op == 'uhadd': return (a + b) >> 1
    if op == 'urhadd': return (a + b + 1) >> 1
    if op == 'zero':
        return 0
    if op == 'ternlog':
        imm, k = (c >> W) & 255, c & M
        r = 0
        for i in range(8):
            if (imm >> i) & 1:
                r |= (a if (i >> 2) & 1 else ~a) & (b if (i >> 1) & 1 else ~b) & (k if i & 1 else ~k)
        return r & M
    if op == 'dot4':
        acc = 0
        for i in range(4):
            w = (c >> (8 * i)) & 255
            acc += ((a >> (8 * i)) & 255) * (w - 256 if w > 127 else w)
        return acc & M
    if op == 'gf2aff':
        mat = c >> W
        out = 0
        for byte in range(W // 8):
            x = (a >> (8 * byte)) & 255
            for bit in range(8):
                row = (mat >> (8 * (7 - bit))) & 255
                out |= (bin(x & row).count('1') & 1) << (8 * byte + bit)
        return out
    if op == 'add': return (a + b) & M
    if op == 'sub': return (a - b) & M
    if op == 'and': return a & b
    if op == 'or': return a | b
    if op == 'xor': return a ^ b
    if op == 'andn': return a & ~b & M
    if op == 'not': return ~a & M
    if op == 'neg': return -a & M
    if op == 'mul': return (a * b) & M
    if op == 'mulhu': return (a * b) >> W
    if op == 'shl': return (a << b) & M if b < W else 0
    if op == 'shr': return a >> b if b < W else 0
    if op == 'sar':
        s = a - (1 << W) if a >> (W - 1) else a
        return (s >> min(b, W - 1)) & M
    if op == 'shli': return (a << (c & (W - 1))) & M
    if op == 'shri': return a >> (c & (W - 1))
    if op == 'sari':
        s = a - (1 << W) if a >> (W - 1) else a
        return (s >> (c & (W - 1))) & M
    if op == 'lzcnt': return W - a.bit_length()
    if op == 'popcnt': return bin(a).count('1')
    if op == 'shlm': return (a << (b & (W - 1))) & M
    if op == 'shrm': return a >> (b & (W - 1))
    if op == 'sarm':
        s = a - (1 << W) if a >> (W - 1) else a
        return (s >> (b & (W - 1))) & M
    if op in ('rotl', 'rotr'):
        r = (b & (W - 1)) if op == 'rotl' else (-b) & (W - 1)
        return ((a << r) | (a >> (W - r))) & M if r else a
    if op == 'ctz': return W if a == 0 else (a & -a).bit_length() - 1
    if op == 'eqz': return int(a == 0)
    if op == 'ltu': return int(a < b)
    if op == 'lts':
        sa = a - (1 << W) if a >> (W - 1) else a
        sb = b - (1 << W) if b >> (W - 1) else b
        return int(sa < sb)
    if op == 'eq': return int(a == b)
    if op == 'ne': return int(a != b)
    if op == 'min': return min(a, b)
    if op == 'max': return max(a, b)
    if op in ('addb', 'subb'):
        r = 0
        for i in range(W // 8):
            x, y = (a >> 8 * i) & 255, (b >> 8 * i) & 255
            r |= (((x + y) if op == 'addb' else (x - y)) & 255) << 8 * i
        return r
    if op == 'pmulb':
        r = 0
        for i in range(W // 8):
            x, y = (a >> 8 * i) & 255, (b >> 8 * i) & 255
            p = 0
            for k in range(8):
                if y >> k & 1:
                    p ^= x << k
            r |= (p & 255) << 8 * i
        return r
    raise KeyError(op)


class Prog(list):
    """a program with several results: a list of instructions and outs, the index of the value that is each result
    (as for operands: inputs first, then instruction results). A program with one result is a plain list."""
    def __init__(self, ins, outs):
        super().__init__(ins)
        self.outs = tuple(outs)

    def __reduce__(self):
        return Prog, (list(self), self.outs)


def masked(y, care):
    """a result, or a tuple of them, on the bits that matter (care: one mask, or one per result)"""
    if isinstance(y, tuple):
        return tuple(v & c for v, c in zip(y, care if isinstance(care, (tuple, list)) else (care,) * len(y)))
    return y & care


def latency(prog, n_in, table, on=None, W=32):
    """cycles on the longest dependency chain to a result, from the inputs in `on` only (None: from any input or
    constant). table: {op: cycles}."""
    at = [0 if on is None or i in on else None for i in range(n_in)]
    for op, i, j, c in prog:
        src = [at[x] for x in reads(op, i, j, c, W) if at[x] is not None]
        at.append(max(src, default=0) + table[op] if src or on is None else None)
    return max((at[x] or 0 for x in getattr(prog, 'outs', (len(at) - 1,))), default=0)


def run_prog(prog, inputs, W):
    vals = list(inputs)
    for op, i, j, c in prog:
        l, c = third(op, c, W)
        a = c if i == -1 else vals[i]
        b = c if j == -1 else vals[j]
        vals.append(py_op(op, a, b, c, W) if l is None else py_op(op, a, b, c, W, c if l == -1 else vals[l]))
    return tuple(vals[k] for k in prog.outs) if isinstance(prog, Prog) else vals[-1]


def show(prog, n_in, names=None, W=32):
    """One line per instruction, with every constant the instruction uses: shift amounts, dot4 weights,
    the gf2aff matrix, and ternlog's immediate and third operand (all packed into c, see Synth.solve)."""
    names = list(names or [f'x{i}' for i in range(n_in)])
    M = (1 << W) - 1
    out = []
    for k, (op, i, j, c) in enumerate(prog):
        r = f't{k}'
        a = hex(c & M) if i == -1 else names[i]
        if op in SHIFT_IMM:
            arg = f'{a}, {c & (W - 1)}'
        elif op == 'dot4':
            arg = f'{a}, weights={hex(c & 0xffffffff)}'
        elif op == 'gf2aff':
            arg = f'{a}, matrix={(c >> W):#018x}'
        elif op == 'ternlog':
            b = hex(c & M) if j == -1 else names[j]
            arg = f'{a}, {b}, {hex(c & M)}, imm={(c >> W) & 255:#04x}'
        elif op in UNARY:
            arg = a
        else:
            arg = f'{a}, {hex(c & M) if j == -1 else names[j]}'
            if op in TERNARY:
                l = third(op, c, W)[0]
                arg += f', {hex(c & M) if l == -1 else names[l]}'
            if op in SHIFT_TWO:
                arg += f', {c & (W - 1)}'
        out.append(f'{r} = {op}({arg})')
        names.append(r)
    if isinstance(prog, Prog):
        out.append('results ' + ', '.join(names[k] for k in prog.outs))
    return out


# ---------------------------------------------------------------- CEGIS

LOGIC = {'and': 8, 'or': 14, 'xor': 6, 'andn': 4, 'orn': 13, 'not': 3}           # bit 2a + b: the result where the operands' bits are a, b
LOGIC3 = {'eor3': 0b10010110, 'bcax': 0b10110100, 'bsl': 0b11001010}             # bit 4a + 2b + d. As vpternlog's immediate
LESS = {'min': 'a', 'smin': 'a', 'max': 'b', 'smax': 'b', 'cmhs': 0, 'cmge': 0, 'cmhi': 0, 'cmgt': 0, 'cmeq': 0, 'ltu': 1, 'lts': 1, 'eq': 1, 'ne': 1,
        'uabd': 0, 'uqsub': 0}                                                   # what a - b and its borrow decide
SIGNED = ('smin', 'smax', 'cmge', 'cmgt', 'lts')
CARRY = ('uqadd', 'uhadd', 'urhadd')                                             # the sum with its top bit
ADDS = ('add', 'sub', 'neg', 'mla', 'mls', 'usra', *CARRY, *LESS)
PRODUCTS = ('mul', 'mla', 'mls')
SHIFTS = ('shl', 'shr', 'sar', 'shli', 'shri', 'sari', *SHIFT_TWO)

# What makes an instruction needless, for Synth(needless=...): a copy of an operand, or a constant.
SAME_COPY = ('and', 'or', 'min', 'max', 'smin', 'smax', 'uhadd', 'urhadd')         # op(x, x) = x
SAME_CONST = ('xor', 'sub', 'andn', 'orn', 'subb', 'uabd', 'uqsub', 'cmeq', 'cmhi', 'cmhs', 'cmgt', 'cmge', 'eq', 'ne', 'ltu', 'lts')
HOLE_COPY = {'add': 0, 'sub': 0, 'xor': 0, 'or': 0, 'and': -1, 'andn': 0, 'orn': -1, 'mul': 1, 'shl': 0, 'shr': 0, 'sar': 0, 'shli': 0, 'shri': 0,
             'sari': 0, 'min': -1, 'max': 0, 'addb': 0, 'subb': 0, 'uqadd': 0, 'uqsub': 0}            # op(x, this constant) = x
HOLE_CONST = {'and': 0, 'mul': 0, 'or': -1, 'andn': -1, 'orn': 0, 'min': 0, 'max': -1}                 # op(x, this constant) = a constant


class Synth:
    """The synthesis query for one length, kept incremental: examples are added as CEGIS finds them.
    Choices (opcode, operands) are small bit-vectors, so the whole query is QF_BV and z3 bit-blasts it."""

    share = True               # one circuit for the operations that can use the same one; False: each has its own (the tests compare the two)

    def __init__(self, spec, L, ops, W, timeout_ms=None, cost=None, order=True, must=None, fixed=(), lat=None, needless=0):
        """fixed: a part of the search (santa/par.py): opcode numbers of the first instructions, then (field, k, low bit
        or None, value) for operands and pieces of constants. needless: see leave_out_needless; only when every shorter
        length is refuted for the same question"""
        self.fixed = tuple(o for o in fixed if isinstance(o, int))
        self.lat = lat         # {'of': {op: cycles}, 'on': input indices or None, 'max': cycles}: see latency()
        self.spec, self.L, self.ops, self.W, self.units = spec, L, ops, W, {}
        n_in = spec['inputs']
        self.s = s = z3.SolverFor('QF_BV')
        self.cost = cost
        self.timeout_ms = timeout_ms
        if timeout_ms:
            s.set('timeout', timeout_ms)
        nb = max(2, (len(ops)).bit_length())
        ib = max(2, (n_in + L + 1).bit_length() + 1)
        self.opv = [z3.BitVec(f'op{k}', nb) for k in range(L)]
        self.av = [z3.BitVec(f'a{k}', ib) for k in range(L)]       # signed: -1 is the constant
        self.bv = [z3.BitVec(f'b{k}', ib) for k in range(L)]
        self.cv = [z3.BitVec(f'c{k}', W) for k in range(L)]
        self.iv = [z3.BitVec(f'i{k}', 8) for k in range(L)]       # ternlog immediates
        self.kv = [z3.BitVec(f'k{k}', 64) for k in range(L)]      # gf2aff matrices
        # the third operand, -1 for the constant; no such variable without a ternary op: the query is then unchanged
        tern = [oi for oi, op in enumerate(ops) if op in TERNARY]
        self.dv = [z3.BitVec(f'd{k}', ib) for k in range(L)] if tern else []
        self.operands = (self.av, self.bv, *([self.dv] if tern else []))
        self.n_out = spec.get('outputs', 1)
        self.ov = [z3.BitVec(f'o{j}', ib) for j in range(self.n_out)] if self.n_out > 1 else []      # which value is each result
        I = lambda v: z3.BitVecVal(v, ib)
        for k in range(L):
            s.add(z3.ULT(self.opv[k], len(ops)))
            for v in self.operands:
                s.add(v[k] >= I(-1), v[k] < I(n_in + k))
            s.add(z3.Or([v[k] >= 0 for v in self.operands]))
            if tern:                         # the other ops do not have it: -1, so each program is there once
                s.add(z3.Or(self.dv[k] == I(-1), *[self.opv[k] == oi for oi in tern]))
            for oi, op in enumerate(ops):
                is_op = self.opv[k] == oi
                if op in UNARY:
                    s.add(z3.Implies(is_op, z3.And(self.bv[k] == I(-1), self.av[k] >= 0)))
                if op in SHIFT_IMM:          # the amount is the real immediate, 0..W-1, not a value taken mod W
                    s.add(z3.Implies(is_op, z3.ULT(self.cv[k], W)))
                if op in SHIFT_TWO:          # the hole is the amount, so both operands are registers
                    s.add(z3.Implies(is_op, z3.And(z3.ULT(self.cv[k], W), self.av[k] >= 0, self.bv[k] >= 0)))
                if op in ('mla', 'mls', 'uaba'):       # the last two commute
                    s.add(z3.Implies(is_op, z3.And(self.bv[k] >= 0, z3.Or(self.dv[k] == I(-1), self.bv[k] <= self.dv[k]))))
                # commutative: operands in order, equal operands allowed (add(t, t) and mul(t, t) are programs;
                # a strict order here once made refutations unsound for grammars with add or mul, 2026-12-09)
                if op in ('add', 'and', 'or', 'xor', 'mul', 'mulhu', 'min', 'max', 'addb', 'pmulb', 'eq', 'ne',
                          'cmeq', 'cmtst', 'smin', 'smax', 'uabd', 'uqadd', 'uhadd', 'urhadd'):
                    s.add(z3.Implies(is_op, z3.And(self.av[k] >= 0, z3.Or(self.bv[k] == I(-1), self.av[k] <= self.bv[k]))))
                if op == 'eor3':             # any order of the three: registers ascending, then the constant
                    a, b, d = self.av[k], self.bv[k], self.dv[k]
                    s.add(z3.Implies(is_op, z3.And(a >= 0, z3.Or(b == I(-1), a <= b),
                                                   z3.Or(d == I(-1), z3.And(b >= 0, b <= d)))))
        for o in self.ov:
            s.add(o >= I(0), o < I(n_in + L))
        for k in range(L if self.ov else L - 1):          # no dead code at the least length
            s.add(z3.Or([z3.Or([v[m] == I(n_in + k) for v in self.operands]) for m in range(k + 1, L)] +
                        [o == I(n_in + k) for o in self.ov]))
        if order:                       # one order of independent neighbours: if k + 1 doesn't read k, their
            for k in range(L - 1):      # opcodes don't decrease (sorting by adjacent swaps reaches such an order)
                uses = z3.Or([v[k + 1] == I(n_in + k) for v in self.operands])
                s.add(z3.Or(uses, z3.ULE(self.opv[k], self.opv[k + 1])))
        self.I = I
        if lat:
            self._bound_latency()
        for k, o in enumerate(self.fixed):
            s.add(self.opv[k] == o)
        for field, k, low, v in (f for f in fixed if not isinstance(f, int)):
            x = getattr(self, field)[k]
            s.add(x == v if low is None else z3.Extract(min(W, low + 2) - 1, low, x) == v)
        if must is not None:            # some instruction must be this op (nogo --what-would-help)
            s.add(z3.Or([self.opv[k] == ops.index(must) for k in range(L)]))
        if needless:
            self.leave_out_needless(needless)
        self.n = 0
        if cost:                     # weighted cost of the chosen opcodes; bounded from above as CEGIS improves it
            self.total = z3.Sum([z3.If(self.opv[k] == oi, z3.BitVecVal(cost.get(op, 1), 16), z3.BitVecVal(0, 16))
                                 for k in range(L) for oi, op in enumerate(ops)])

    def leave_out_needless(self, level):
        """No instruction that repeats an earlier one or copies an operand (level 1), and none that gives a constant (level 2):
        without it the program is shorter and does the same, and the shorter lengths are refuted already.
        A copy or a repeat can always go: whoever read it reads the original. A constant can go only when each reader can hold it
        in its own hole, which a third operand or an insert's shift amount may need, and when the result is not one:
        needless_level() decides."""
        I, W = self.I, self.W
        for k in range(self.L):
            a, b, c = self.av[k], self.bv[k], self.cv[k]
            for oi, op in enumerate(self.ops):
                no = []
                if op in SAME_COPY or level > 1 and op in SAME_CONST:
                    no.append(a == b)
                for table in (HOLE_COPY,) + (HOLE_CONST,) * (level > 1):
                    if op in table:
                        no.append(z3.And(True if op in SHIFT_IMM else b == I(-1), c == z3.BitVecVal(table[op], W)))
                if no:
                    self.s.add(z3.Implies(self.opv[k] == oi, z3.Not(z3.Or(no))))
            for j in range(k):
                same = [self.opv[k] == self.opv[j]] + [v[k] == v[j] for v in self.operands] + [c == self.cv[j]]
                same += [self.iv[k] == self.iv[j]] * ('ternlog' in self.ops) + [self.kv[k] == self.kv[j]] * ('gf2aff' in self.ops)
                self.s.add(z3.Not(z3.And(same)))

    def _bound_latency(self):
        """the longest chain to a result, as latency() counts it, is at most lat['max']. A value's time is 0 when no
        counted input reaches it, else 1 + its cycles."""
        of, on, most = self.lat['of'], self.lat['on'], self.lat['max']
        n_in, I = self.spec['inputs'], self.I
        nb = max(4, (sum(sorted((of[op] for op in self.ops), reverse=True)[:1]) * self.L + 2).bit_length() + 1)
        T = lambda v: z3.BitVecVal(v, nb)
        top = lambda a, b: z3.If(z3.UGE(a, b), a, b)
        at = [T(1 if on is None or i in on else 0) for i in range(n_in)]
        for k in range(self.L):
            src = T(1 if on is None else 0)
            for v in self.operands:
                for idx in range(n_in + k):
                    src = top(src, z3.If(v[k] == I(idx), at[idx], T(0)))
            cyc = T(0)
            for oi, op in enumerate(self.ops):
                cyc = z3.If(self.opv[k] == oi, T(of[op]), cyc)
            t = z3.BitVec(f't{k}', nb)
            self.s.add(t == z3.If(src == 0, T(0), src + cyc))
            at.append(t)
        if self.ov:
            for o in self.ov:
                for idx, t in enumerate(at):
                    self.s.add(z3.Or(o != I(idx), z3.ULE(t, T(most + 1))))
        else:
            self.s.add(z3.ULE(at[-1], T(most + 1)))

    def choices(self, k):
        """what instruction k's opcode says to the shared circuits: the same for every example, so built once"""
        if k not in self.units:
            ops, W = self.ops, self.W
            is_a = lambda *names: z3.simplify(z3.Or([self.opv[k] == ops.index(o) for o in names if o in ops]))
            bit = lambda c: z3.If(c, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            wide = lambda c: z3.SignExt(W - 1, bit(c)) if W > 1 else bit(c)
            # a group of one keeps its own circuit
            group = lambda names: tuple(o for o in ops if o in names) if sum(o in names for o in ops) > 1 else ()
            u = {'logic': group({**LOGIC, **LOGIC3}), 'adds': group(ADDS), 'products': group(PRODUCTS), 'shifts': group(SHIFTS), 'is': is_a}
            u['adds'] = u['adds'] or tuple(o for o in u['products'] + u['shifts'] if o in ADDS)          # what a shared circuit made still has to be added
            rows = 8 if any(o in LOGIC3 for o in u['logic']) else 4
            table = lambda o: LOGIC3[o] if o in LOGIC3 else sum(3 << 2 * r for r in range(4) if LOGIC[o] >> r & 1) if rows == 8 else LOGIC[o]
            u['rows'] = [wide(is_a(*[o for o in u['logic'] if table(o) >> r & 1])) for r in range(rows)]
            minus = is_a('sub', 'neg', 'mls', *LESS)
            u['minus'], u['carry in'] = wide(minus), bit(z3.Or(minus, is_a('urhadd')))
            u['signed'] = bit(is_a(*SIGNED))
            u['left'], u['arithmetic'] = is_a('shl', 'shli', 'sli'), wide(is_a('sar', 'sari'))
            u['by hole'] = is_a(*SHIFT_IMM, *SHIFT_TWO)
            self.units[k] = u
        return self.units[k]

    def shared(self, k, a, b, d, r):
        """(the result of instruction k, else r, the operations covered): one logic unit, one adder, one multiplier, one shifter, each told by
        the opcode what to do. With a circuit for each operation the solver has to learn the same facts about every one of them"""
        u, W, has = self.choices(k), self.W, lambda *names: any(o in self.ops for o in names)
        one = z3.BitVecVal(1, 1)
        if u['logic']:
            v = z3.BitVecVal(0, W)
            for i, row in enumerate(u['rows']):
                three = len(u['rows']) == 8
                x, y = (a if i >> 2 & 1 else ~a, b if i >> 1 & 1 else ~b) if three else (a if i >> 1 & 1 else ~a, b if i & 1 else ~b)
                v = v | (row & x & y & (d if i & 1 else ~d) if three else row & x & y)
            r = z3.If(u['is'](*u['logic']), v, r)
        zero, ones = z3.BitVecVal(0, W), z3.BitVecVal(-1, W)
        product = shifted = None
        if u['products']:
            only = u['is']('mul')
            product = z3.If(only, a, b) * z3.If(only, b, d) if has('mul') else b * d
            if has('mul'):
                r = z3.If(only, product, r)
        if u['shifts']:
            turn = lambda v: z3.Concat([z3.Extract(i, i, v) for i in range(W)]) if W > 1 else v         # a left shift is a right shift turned round
            left, two, amount = has('shl', 'shli', 'sli'), u['is'](*SHIFT_TWO), self.cv[k]
            v = z3.If(two, b, a) if has(*SHIFT_TWO) else a
            fill = u['arithmetic'] & (v >> (W - 1))                                             # with ones coming in: one of the complement
            by = z3.If(u['by hole'], amount, b) if has('shl', 'shr', 'sar') and has(*SHIFT_IMM, *SHIFT_TWO) else b if has('shl', 'shr', 'sar') else amount
            v = z3.LShR((z3.If(u['left'], turn(v), v) if left else v) ^ fill, by) ^ fill
            shifted = z3.If(u['left'], turn(v), v) if left else v
            r = z3.If(u['is'](*[o for o in u['shifts'] if o not in SHIFT_TWO]), shifted, r)
            if has('sli', 'sri'):
                keep = z3.If(u['is']('sli'), ~(ones << amount), ~z3.LShR(ones, amount))
                r = z3.If(u['is']('sli', 'sri'), shifted | (a & keep), r)
        if u['adds']:
            is_, top = u['is'], lambda v: z3.Extract(W - 1, W - 1, v)
            x = z3.If(is_('neg'), zero, a) if has('neg') else a
            y = z3.If(is_('neg'), a, b) if has('neg') else b
            if has('mla', 'mls'):
                y = z3.If(is_('mla', 'mls'), b * d if product is None else product, y)
            if has('usra'):
                y = z3.If(is_('usra'), z3.LShR(b, self.cv[k]) if shifted is None else shifted, y)
            y = y ^ u['minus']
            # x + y with a carry in and out: x - y is x + ~y + 1, and then no carry out means x < y (signed: with the top bits exchanged)
            extra = [z3.BitVecVal(0, 1)] * has(*CARRY, *LESS)                                     # a carry out only where something reads it
            v = z3.Concat(*extra, x, one) + z3.Concat(*extra, y, u['carry in'])
            total, carry = z3.Extract(W, 1, v), z3.Extract(W + 1, W + 1, v) == 1 if extra else None
            plain = [o for o in u['adds'] if o in ('add', 'sub', 'neg', 'mla', 'mls', 'usra')]
            out = total if plain else zero
            pick = lambda c, v, w: z3.If(c, v, w)
            if has('uqadd'):
                out = pick(is_('uqadd'), z3.If(carry, ones, total), out)
            if has('uhadd', 'urhadd'):
                out = pick(is_('uhadd', 'urhadd'), z3.Extract(W + 1, 2, v), out)
            if has(*LESS):
                less = z3.If(z3.And(u['signed'] == 1, top(a) != top(b)), top(a) == 1, z3.Not(carry)) if has(*SIGNED) else z3.Not(carry)
                equal = total == 0 if has('cmeq', 'cmhi', 'cmgt', 'eq', 'ne') else None
                if has('min', 'smin', 'max', 'smax'):
                    out = pick(is_('min', 'smin', 'max', 'smax'), z3.If(less == is_('min', 'smin'), a, b), out)
                yes = [(n, c) for n, c in ((('cmhs', 'cmge'), z3.Not(less)), (('cmhi', 'cmgt'), z3.Not(z3.Or(less, equal)) if equal is not None else None),
                                           (('cmeq', 'eq'), equal), (('ne',), z3.Not(equal) if equal is not None else None), (('ltu', 'lts'), less)) if has(*n)]
                if yes:
                    said = z3.BoolVal(False)
                    for n, c in yes:
                        said = z3.If(is_(*n), c, said)
                    names = [o for o in u['adds'] if any(o in n for n, _ in yes)]
                    full = [o for o in names if not LESS[o]]
                    true = ones if len(full) == len(names) else z3.BitVecVal(1, W) if not full else z3.If(is_(*full), ones, z3.BitVecVal(1, W))
                    out = pick(is_(*names), z3.If(said, true, zero), out)
                if has('uabd'):
                    out = pick(is_('uabd'), z3.If(less, -total, total), out)
                if has('uqsub'):
                    out = pick(is_('uqsub'), z3.If(less, zero, total), out)
            r = z3.If(is_(*u['adds']), out, r)
        return r, {*u['logic'], *u['adds'], *u['products'], *u['shifts']}

    def add_example(self, x):
        W, I, n_in = self.W, self.I, self.spec['inputs']
        vals = [z3.BitVecVal(v, W) for v in x]
        for k in range(self.L):
            a = self.cv[k]; b = self.cv[k]; d = self.cv[k] if self.dv else None
            for idx in range(n_in + k):
                a = z3.If(self.av[k] == I(idx), vals[idx], a)
                b = z3.If(self.bv[k] == I(idx), vals[idx], b)
                if self.dv:
                    d = z3.If(self.dv[k] == I(idx), vals[idx], d)
            r = z3.BitVecVal(0, W)
            known = [(self.fixed[k], self.ops[self.fixed[k]])] if k < len(self.fixed) else None
            done = ()
            if self.share and not known:
                r, done = self.shared(k, a, b, d, r)
            for oi, op in known or enumerate(self.ops):
                if op not in done:
                    r = z3.If(self.opv[k] == oi, z_op(op, a, b, self.cv[k], W, self.iv[k], self.kv[k], d), r)
            vals.append(r)
        care = self.spec.get('care', (1 << W) - 1)
        want = self.spec['py'](*x)
        if self.ov:
            want = masked(want, care)
            for j, o in enumerate(self.ov):
                got = vals[0]
                for idx in range(1, len(vals)):
                    got = z3.If(o == I(idx), vals[idx], got)
                self.s.add(got & (care[j] if isinstance(care, (tuple, list)) else care) == want[j])
        else:
            self.s.add(vals[-1] & care == want & care)
        self.n += 1

    def one_form_each(self):
        """canonical constants: a hole no operand and no op reads is 0, so blocking a program blocks it once"""
        I = self.I
        reads_c = {'dot4', 'ternlog', 'gf2aff', *SHIFT_IMM, *SHIFT_TWO}
        for k in range(self.L):
            is_a = lambda group: z3.Or([self.opv[k] == oi for oi, op in enumerate(self.ops) if op in group])
            # a unary op's second operand is -1 by convention, not a read of the constant: `not` was listed once for
            # every value of the hole until 2026-12-21
            uses = z3.Or(self.av[k] == I(-1), z3.And(self.bv[k] == I(-1), z3.Not(is_a(UNARY))), is_a(reads_c),
                         *([z3.And(self.dv[k] == I(-1), is_a(TERNARY))] if self.dv else []))
            self.s.add(z3.Implies(z3.Not(uses), self.cv[k] == 0))
            self.s.add(z3.Implies(z3.And(*[self.opv[k] != oi for oi, op in enumerate(self.ops) if op == 'ternlog']), self.iv[k] == 0))
            self.s.add(z3.Implies(z3.And(*[self.opv[k] != oi for oi, op in enumerate(self.ops) if op == 'gf2aff']), self.kv[k] == 0))

    def wiring(self):
        """one choice of every operand that the rules allow, as parts of the search (santa/par.py), each once; then None"""
        if self.s.check() != z3.sat:
            return None
        m = self.s.model()
        w = [(f, k, None, m.eval(v, model_completion=True).as_signed_long()) for k in range(self.L)
             for f, v in zip(('av', 'bv', 'dv'), (v[k] for v in self.operands))]
        self.s.add(z3.Or([getattr(self, f)[k] != v for f, k, _, v in w]))
        return tuple(w)

    def block_last(self):
        """rule out the program solve() returned last"""
        m = self.model
        self.s.add(z3.Or([v != m.eval(v, model_completion=True) for k in range(self.L)
                          for v in (self.opv[k], self.av[k], self.bv[k], self.cv[k], self.iv[k], self.kv[k], *self.dv[k:k + 1])] +
                         [o != m.eval(o, model_completion=True) for o in self.ov]))

    def solve_within(self, seconds):
        """solve(), giving up ('unknown') after this many seconds; None: no limit"""
        if seconds is not None and seconds <= 0:
            return 'unknown'
        self.s.set('timeout', 4294967295 if seconds is None else max(1, int(seconds * 1000)))      # z3's "none"
        self.timeout_ms = None if seconds is None else max(1, int(seconds * 1000))
        return self.solve(retry=seconds is None)

    def solve(self, retry=True):
        res = self.s.check()
        m = None
        if res not in (z3.sat, z3.unsat) and retry:
            # the incremental QF_BV solver gave up: retry once with an explicit bit-blasting tactic on the same
            # assertions. z3 5.4.1 times out on d11-acc's length 2 where 4.13 needed 13 s; the tactic finds it in
            # 6 s on both (2026-12-15). It is not incremental, so it is the fallback, not the default.
            t = z3.Then('simplify', 'bit-blast', 'sat').solver()
            if self.timeout_ms:
                t.set('timeout', self.timeout_ms)
            t.add(*self.s.assertions())
            res = t.check()
            if res == z3.sat:
                m = t.model()
        if res == z3.unsat:
            from . import cert_sat
            if not self.fixed:                     # a part's refutation is not one of the length: cegis notes that
                cert_sat.note(self.s.assertions(), f'no program of {self.L} instruction(s) over {", ".join(self.ops)} '
                              f'({self.W}-bit) agrees with the spec on these {self.n} examples')
            return None
        if res != z3.sat:
            return 'unknown'
        m = self.model = m or self.s.model()
        sg = lambda v: m.eval(v, model_completion=True).as_signed_long()
        out = []
        for k in range(self.L):
            op = self.ops[m.eval(self.opv[k], model_completion=True).as_long()]
            c = m.eval(self.cv[k], model_completion=True).as_long()
            if op in SHIFT_IMM or op in SHIFT_TWO:
                c &= self.W - 1
            if op == 'ternlog':
                c |= m.eval(self.iv[k], model_completion=True).as_long() << self.W
            if op == 'gf2aff':
                c |= m.eval(self.kv[k], model_completion=True).as_long() << self.W
            if op in TERNARY:
                c |= (sg(self.dv[k]) + 1) << self.W
            out.append((op, sg(self.av[k]), sg(self.bv[k]), c))
        return Prog(out, [sg(o) for o in self.ov]) if self.ov else out


def verify(spec, prog, W):
    """A failing input, or None. Exhaustive over spec['domain'] when given, else z3 over all inputs."""
    if 'domain' in spec:
        f = spec['py']
        M = spec.get('care', (1 << W) - 1)
        for x in spec['domain']():
            if masked(run_prog(prog, x, W), M) != masked(f(*x), M):
                return x
        return None
    raise NotImplementedError('give a domain')


def needless_level(spec, ops, examples):
    """how much leave_out_needless may leave out once every shorter length is refuted: 0 nothing, 1 copies and repeats, 2 constants too"""
    if spec.get('outputs', 1) > 1:
        return 0
    if any(op in TERNARY or op in SHIFT_TWO or op == 'ternlog' for op in ops):
        return 1                                       # their hole may be taken: a constant operand can need an instruction of its own
    care = spec.get('care', -1)
    return 2 if len({masked(spec['py'](*x), care) for x in examples}) > 1 else 1            # else the result itself may be a constant


def cegis(spec, ops, W=32, min_len=1, max_len=6, seed=1, log=print, timeout_ms=None, cost=None, order=True, must=None, lat=None, refuted=False):
    """(a program of the least length, or None; the refuted lengths). refuted: the caller has refuted every length below min_len, with at least
    these ops on inputs of this same domain"""
    from . import cert_sat, par
    check_ops(ops, W)
    rng = random.Random(seed)
    dom = list(spec['domain']()) if 'domain' in spec else None
    seeds = [rng.choice(dom) for _ in range(4)] if dom else []
    examples = list(seeds)
    proofs = []
    for L in range(min_len, max_len + 1):
        t0 = time.time()
        # a certificate states the whole question; a weight, a latency or an op that has to be there is not kept by going shorter
        less = needless_level(spec, ops, examples) if (min_len == 1 or refuted) and L > 1 and not (cost or must or lat) and cert_sat.PROOFS is None else 0
        q = Synth(spec, L, ops, W, timeout_ms, cost, order, must, lat=lat, needless=less)
        for x in examples:
            q.add_example(x)
        # whole first; a length that takes longer than par.WARM is split by opcode and spread over the cores
        whole = cost or not order or dom is None
        warm = par.WARM if timeout_ms is None else min(par.WARM, timeout_ms / 1000)
        while True:
            prog = q.solve() if whole else q.solve_within(warm - (time.time() - t0))
            if prog == 'unknown' and not whole:
                status, prog, parts, n = par.length(spec, dom, L, ops, W, examples, must, timeout_ms, lat, less)
                took = f'{time.time() - t0:.1f} s, {parts} parts on {n} process{"es" if n > 1 else ""}'
                if status == 'late':
                    log(f'length {L}: solver gave up (timeout)')
                    return None, proofs
                if status == 'found':
                    log(f'length {L}: found, verified on every input of the domain ({len(examples)} examples, {took})')
                    return prog, proofs
                if cert_sat.PROOFS is not None:       # the certificate is of the whole question, on every example the parts used
                    full = Synth(spec, L, ops, W, None, None, order, must, lat=lat)
                    for x in examples:
                        full.add_example(x)
                    cert_sat.note(full.s.assertions(), f'no program of {L} instruction(s) over {", ".join(ops)} ({W}-bit) agrees '
                                  f'with the spec on these {full.n} examples')
                log(f'length {L}: no program (every part unsat, {len(examples)} examples, {took})')
                if not proofs:
                    log(lift_line(ops, W))
                proofs.append((L, len(examples)))
                break
            if prog is None:
                log(f'length {L}: no program (unsat on {q.n} examples, {time.time() - t0:.1f} s)')
                if not proofs:
                    log(lift_line(ops, W))
                proofs.append((L, q.n))
                break
            if prog == 'unknown':
                log(f'length {L}: solver gave up (timeout)')
                return None, proofs
            cex = verify(spec, prog, W)
            if cex is None:
                log(f'length {L}: found, verified on every input of the domain ({q.n} examples, '
                    f'{time.time() - t0:.1f} s)')
                if not q.cost:
                    return prog, proofs
                # MaxSAT by descent: ask for a strictly cheaper program of this length until there is none
                c = sum(q.cost.get(op, 1) for op, *_ in prog)
                best = prog
                while True:
                    q.s.add(z3.ULT(q.total, c))
                    while True:
                        p2 = q.solve()
                        if p2 is None or p2 == 'unknown':
                            break
                        cx = verify(spec, p2, W)
                        if cx is None:
                            break
                        q.add_example(tuple(cx))
                    if p2 is None or p2 == 'unknown':
                        log(f'  least weight {c} at length {L} ({"proved: none cheaper" if p2 is None else "timeout"})')
                        return best, proofs
                    best = p2; c = sum(q.cost.get(op, 1) for op, *_ in p2)
                    log(f'  weight {c}: ' + '; '.join(show(p2, spec['inputs'], spec.get('names'), W)))
            examples.append(tuple(cex))
            q.add_example(tuple(cex))
    return None, proofs


# ---------------------------------------------------------------- specs

def _day06_domain():
    vals = [0x30 + d for d in range(10)] + [ord('-'), ord(','), ord('\n'), ord(' '), 0, ord('-')]
    vals = sorted(set(vals))
    for b in itertools.product(vals, repeat=4):
        yield (b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24,)


def _day06_digits(w):
    """Day 6's lane kernel: bytes 0..3 (byte 3 the token's last), keep the digit bytes above the highest
    non-digit, each as its value 0..9; the rest 0."""
    out, keep = 0, True
    for i in (3, 2, 1, 0):
        b = (w >> 8 * i) & 255
        if not (0x30 <= b <= 0x39):
            keep = False
        if keep:
            out |= (b - 0x30) << 8 * i
    return out


def _day06_clear(w):
    """The clear mask alone: 0xff in bytes 0..k (k the highest non-digit byte), 0 above."""
    m = 0
    for i in (3, 2, 1, 0):
        b = (w >> 8 * i) & 255
        if not (0x30 <= b <= 0x39):
            return m | ((1 << (8 * (i + 1))) - 1)
    return 0


SPECS = {
    'day06-digits': {'inputs': 1, 'py': _day06_digits, 'domain': _day06_domain, 'names': ['w'],
                     'doc': "Day 6 window -> its digit bytes as values (bytes above the last non-digit), 0 elsewhere",
                     'lean_spec': 'digits'},
    'day06-clear': {'inputs': 1, 'py': _day06_clear, 'domain': _day06_domain, 'names': ['w'],
                    'doc': "Day 6 window -> 0xff over bytes 0..k, k the highest non-digit (0 if none)",
                    'lean_spec': 'clear'},
}

from .synth_aol import SPECS_AOL
SPECS.update(SPECS_AOL)

OPSETS = {
    'scalar': 'add,sub,and,or,xor,andn,not,shli,shri,mul',
    'avx512': 'add,sub,and,or,xor,andn,not,shli,shri,shr,shl,lzcnt,addb,subb',
    'neon': 'add,sub,and,or,xor,andn,not,shli,shri,mul,eor3,bcax,bsl',      # one lane; eor3 and bcax need FEAT_SHA3 (every M chip)
    'grammar06': 'and,or,xor,andn,add,sub,not,shri,shli,mul',     # window_search.py's grammar, roughly
    'wasm': 'add,sub,and,or,xor,mul,shli,shri,sari,shlm,shrm,sarm,rotl,rotr,lzcnt,ctz,popcnt,eqz,ltu,eq',
}


# ---------------------------------------------------------------- Lean

LEAN_SPEC = {
    # byte i of w is a digit; the window's domain; and the specs, written with BitVec operations only
    'common': r'''
def isDig (b : BitVec 8) : Bool := 0x30#8 ≤ b && b ≤ 0x39#8
def inDom (b : BitVec 8) : Bool := isDig b || b == 0x2d#8 || b == 0x2c#8 || b == 0x0a#8 || b == 0x20#8 || b == 0#8
def byte (w : BitVec 32) (i : Nat) : BitVec 8 := (w >>> (8 * i)).truncate 8
''',
    'digits': r'''
def spec (w : BitVec 32) : BitVec 32 :=
  let k3 := isDig (byte w 3)
  let k2 := k3 && isDig (byte w 2)
  let k1 := k2 && isDig (byte w 1)
  let k0 := k1 && isDig (byte w 0)
  let v (k : Bool) (i : Nat) : BitVec 32 := if k then ((byte w i - 0x30#8).zeroExtend 32) <<< (8 * i) else 0#32
  v k3 3 ||| v k2 2 ||| v k1 1 ||| v k0 0
''',
    'clear': r'''
def spec (w : BitVec 32) : BitVec 32 :=
  if !isDig (byte w 3) then 0xffffffff#32 else
  if !isDig (byte w 2) then 0x00ffffff#32 else
  if !isDig (byte w 1) then 0x0000ffff#32 else
  if !isDig (byte w 0) then 0x000000ff#32 else 0#32
''',
}


def lean_expr(op, a, b, c, W, d=None):
    cc = f'{c}#{W}'
    if op == 'add': return f'({a} + {b})'
    if op == 'sub': return f'({a} - {b})'
    if op == 'and': return f'({a} &&& {b})'
    if op == 'or': return f'({a} ||| {b})'
    if op == 'xor': return f'({a} ^^^ {b})'
    if op == 'andn': return f'({a} &&& ~~~{b})'
    if op == 'not': return f'(~~~{a})'
    if op == 'neg': return f'(-{a})'
    if op == 'mul': return f'({a} * {b})'
    if op == 'shl': return f'({a} <<< {b})'
    if op == 'shr': return f'({a} >>> {b})'
    if op == 'shli': return f'({a} <<< {c & (W - 1)})'
    if op == 'shri': return f'({a} >>> {c & (W - 1)})'
    if op == 'lzcnt': return f'(clz {a})'
    if op == 'eor3': return f'({a} ^^^ {b} ^^^ {d})'
    if op == 'bcax': return f'({a} ^^^ ({b} &&& ~~~{d}))'
    if op == 'mla': return f'({a} + {b} * {d})'
    if op == 'mls': return f'({a} - {b} * {d})'
    if op == 'orn': return f'({a} ||| ~~~{b})'
    if op == 'usra': return f'({a} + ({b} >>> {c & (W - 1)}))'
    if op == 'bsl': return f'(({a} &&& {b}) ||| (~~~{a} &&& {d}))'
    if op in ('addb', 'subb'):
        sym = '+' if op == 'addb' else '-'
        parts = [f'((({a} >>> {8 * i}).truncate 8 {sym} ({b} >>> {8 * i}).truncate 8).zeroExtend {W} <<< {8 * i})'
                 for i in range(W // 8)]
        return '(' + ' ||| '.join(parts) + ')'
    raise KeyError(op)


def emit_lean(name, spec, prog, W, proofs, ns):
    if isinstance(prog, Prog):
        raise SystemExit('--lean: programs with several results are not written to Lean')
    n_in = spec['inputs']
    names = spec.get('names', [f'x{i}' for i in range(n_in)])
    lines = [f'/-\n{spec["doc"]}.\nGenerated by `python3 -m santa synth run {name}`. AI-assisted (Claude), human review required.\n',
             'The program, found by CEGIS (z3) and checked here by `bv_decide`, on every window of the domain:']
    lines += ['    ' + l for l in show(prog, n_in, names, W)]
    for L, n in proofs:
        lines.append(f'No program of {L} instructions exists in the grammar (z3: unsat on {n} windows of the domain).')
    lines.append('That minimality claim is z3\'s, not checked by Lean.\n-/')
    lines.insert(0, 'import Std.Tactic.BVDecide\n')
    lines.append(f'namespace {ns}\n')
    lines.append(LEAN_SPEC['common'])
    if any(op == 'lzcnt' for op, *_ in prog):
        lines.append(f'''/-- Count of leading zeros, written as a chain of tests (so `bv_decide` can bit-blast it). -/
def clz (x : BitVec {W}) : BitVec {W} :=
''' + '  ' + ' '.join(f'if x.getLsbD {i} then {W - 1 - i}#{W} else' for i in reversed(range(W))) + f' {W}#{W}\n')
    lines.append(LEAN_SPEC[spec['lean_spec']])
    vals = list(names)
    body = []
    for k, (op, i, j, c) in enumerate(prog):
        l, c = third(op, c, W)
        a = f'{c}#{W}' if i == -1 else vals[i]
        b = f'{c}#{W}' if j == -1 else vals[j]
        d = None if l is None else f'{c}#{W}' if l == -1 else vals[l]
        body.append(f'  let t{k} := {lean_expr(op, a, b, c, W, d)}')
        vals.append(f't{k}')
    lines.append(f'def prog ({names[0]} : BitVec {W}) : BitVec {W} :=\n' + '\n'.join(body) + f'\n  t{len(prog) - 1}\n')
    lines.append(f'''theorem prog_eq_spec (w : BitVec 32)
    (h : inDom (byte w 0) && inDom (byte w 1) && inDom (byte w 2) && inDom (byte w 3)) :
    prog w = spec w := by
  simp only [prog, spec, byte, isDig, inDom{', clz' if 'clz' in ''.join(body) else ''}] at *
  bv_decide
''')
    lines.append(f'end {ns}\n')
    return '\n'.join(lines)


# ---------------------------------------------------------------- CLI

def selftest():
    W = 8
    spec = {'inputs': 1, 'py': lambda x: (x * 3 + 1) & 255, 'domain': lambda: ((x,) for x in range(256))}
    prog, proofs = cegis(spec, ['add', 'shli', 'sub'], W=W, max_len=3, log=lambda *_: None)
    assert prog is not None and len(prog) == 3 and [L for L, _ in proofs] == [1, 2], (prog, proofs)
    assert all(run_prog(prog, (x,), W) == (x * 3 + 1) & 255 for x in range(256))
    spec2 = {'inputs': 1, 'py': lambda x: x & (x - 1) & 255, 'domain': lambda: ((x,) for x in range(256))}
    prog2, proofs2 = cegis(spec2, ['add', 'sub', 'and', 'or', 'xor'], W=W, max_len=3, log=lambda *_: None)
    assert len(prog2) == 2 and proofs2 == [(1, proofs2[0][1])]
    print('selftest: 3x+1 (3 ops; 1 and 2 refuted) and x & (x-1) (2 ops; 1 refuted) on 8 bits, verified exhaustively')
    return 0


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='santa synth')
    sub = ap.add_subparsers(dest='cmd')
    r = sub.add_parser('run'); r.add_argument('spec')
    r.add_argument('--ops', default='avx512'); r.add_argument('--width', type=int, default=32)
    r.add_argument('--min-len', type=int, default=1); r.add_argument('--max-len', type=int, default=6)
    r.add_argument('--seed', type=int, default=1); r.add_argument('--timeout', type=int, help='ms per solver call')
    r.add_argument('--lean'); r.add_argument('--namespace', default='Synth'); r.add_argument('--check', action='store_true')
    from . import par
    par.add_flag(r)
    r.add_argument('--cost', help='op=weight,... : at --max-len, find the program of least total weight (MaxSMT)')
    sub.add_parser('specs'); sub.add_parser('selftest')
    a = ap.parse_args(argv)
    par.use_flag(a)
    if a.cmd == 'selftest':
        return selftest()
    if a.cmd == 'specs':
        for k, v in SPECS.items():
            print(f'{k:16} {v["doc"]}')
        print('op sets: ' + '; '.join(f'{k} = {v}' for k, v in OPSETS.items()))
        return 0
    if a.cmd == 'run':
        spec = SPECS[a.spec]
        ops = OPSETS.get(a.ops, a.ops).split(',')
        W = spec.get('width', a.width)
        print(f'{a.spec}: ops {",".join(ops)}, width {W}')
        cost = {k: int(v) for k, v in (x.split('=') for x in a.cost.split(','))} if a.cost else None
        prog, proofs = cegis(spec, ops, W, a.min_len, a.max_len, a.seed, timeout_ms=a.timeout, cost=cost)
        if prog and cost:
            print(f'  total weight {sum(cost.get(op, 1) for op, *_ in prog)}')
        if prog is None:
            print('no program found up to --max-len')
            return 1
        for l in show(prog, spec['inputs'], spec.get('names'), W):
            print('  ' + l)
        if a.lean:
            open(a.lean, 'w').write(emit_lean(a.spec, spec, prog, a.width, proofs, a.namespace))
            print(f'wrote {a.lean}')
            if a.check:
                from .floorgen import check_lean
                ok, msg = check_lean(a.lean)
                print('lean: ' + ('ok' if ok else ('not run: ' + str(msg) if ok is None else 'FAILED\n' + msg)))
                return 0 if ok else 1
        return 0
    ap.print_help()
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
