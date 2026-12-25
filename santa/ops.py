"""santa ops: one table of every op the arithmetic searches use, with everything a search needs to know about it.

For each op: arity, whether it commutes, its concrete model (synth.py_op), its z3 model (synth.z_op), a
known-bits transfer function (`kb`, over (v, m) pairs: bits in m unknown, the rest equal to v), its port
classes and latency on each machine profile (santa/machines/floor_profiles.json), the CPU feature that
provides it on each architecture, and the status of its hardware check.

The known-bits functions must over-approximate: every concrete result of every concretization of the
inputs must lie in the output. `check_kb` tests that exhaustively at width 4 (every pair of abstract
values, every concretization) and on random abstract values at width 8 (16 for byte ops) with every
concretization; tests/test_ops.py runs it, and a deliberately broken function is caught.
AI-assisted (Claude), human review required.
"""
import itertools
import random

from . import synth

# ---------------------------------------------------------------- known bits

def kb_const(x, W):
    return (x & ((1 << W) - 1), 0)


def kb_top(W):
    return (0, (1 << W) - 1)


def kb_range(lo, hi, W):
    """The smallest (v, m) holding every value in [lo, hi] (lo <= hi < 2^W)."""
    d = lo ^ hi
    if d == 0:
        return (lo, 0)
    m = (1 << d.bit_length()) - 1
    return (lo & ~m, m)


def _add(a, b, W):
    M = (1 << W) - 1
    (av, am), (bv, bm) = a, b
    sm = (am + bm) & M
    sv = (av + bv) & M
    sigma = (sm + sv) & M
    chi = sigma ^ sv
    mu = chi | am | bm
    return (sv & ~mu & M, mu & M)


def _sub(a, b, W):
    M = (1 << W) - 1
    (av, am), (bv, bm) = a, b
    dv = (av - bv) & M
    alpha = (dv + am) & M
    beta = (dv - bm) & M
    chi = alpha ^ beta
    mu = chi | am | bm
    return (dv & ~mu & M, mu & M)


def _bitwise(f, *xs, W):
    """Per bit: the output bit is known if every concretization of the unknown input bits gives the same value."""
    M = (1 << W) - 1
    out_v = out_m = 0
    n = len(xs)
    # enumerate the 2^n assignments of possible bit values per position, masked by what each input allows
    ones = 0
    zeros = 0
    for combo in range(1 << n):
        allowed = M
        vals = []
        for i, (v, m) in enumerate(xs):
            bit = (combo >> i) & 1
            can = (v | m) if bit else (~v & M)          # positions where input i can be `bit`
            allowed &= can
            vals.append(M if bit else 0)
        r = f(*vals) & M
        ones |= r & allowed
        zeros |= ~r & allowed & M
    both = ones & zeros
    return (ones & ~both & M, both)


def _low_zeros(x):
    v, m = x
    k = v | m
    return (k & -k).bit_length() - 1 if k else None    # None: the value is 0


def _shift_left_const(a, k, W):
    M = (1 << W) - 1
    return ((a[0] << k) & M, (a[1] << k) & M)


def _shift_right_const(a, k, W, arith=False):
    M = (1 << W) - 1
    v, m = a
    if not arith:
        return (v >> k, m >> k)
    top = 1 << (W - 1)
    fill = (M ^ (M >> k)) if k else 0
    if m & top:
        return ((v >> k) & ~fill, (m >> k) | fill)
    return ((v >> k) | (fill if v & top else 0), m >> k)


def _bytes(f, a, b, W):
    v = m = 0
    for i in range(W // 8):
        sa = ((a[0] >> 8 * i) & 255, (a[1] >> 8 * i) & 255)
        sb = ((b[0] >> 8 * i) & 255, (b[1] >> 8 * i) & 255)
        rv, rm = f(sa, sb, 8)
        v |= rv << 8 * i
        m |= rm << 8 * i
    return (v, m)


def _pmul8(a, b, W=8):
    """Carry-less product, per output bit: known when every term a_i b_j (i + j = k) is known."""
    (av, am), (bv, bm) = a, b
    v = m = 0
    for k in range(8):
        unknown = False
        bit = 0
        for i in range(k + 1):
            j = k - i
            ai_u, bj_u = am >> i & 1, bm >> j & 1
            ai, bj = av >> i & 1, bv >> j & 1
            if (not ai_u and ai == 0) or (not bj_u and bj == 0):
                continue                                  # a known zero factor: the term is 0
            if ai_u or bj_u:
                unknown = True
                break
            bit ^= 1
        if unknown:
            m |= 1 << k
        else:
            v |= bit << k
    return (v, m)


def kb(op, args, W, const=None):
    """Known bits of op over abstract args [(v, m), ...]; const: the abstract constant operand (shift amount,
    immediate) or None when it is a solver hole (unknown)."""
    M = (1 << W) - 1
    a = args[0]
    b = args[1] if len(args) > 1 else None
    if op == 'and':
        return _bitwise(lambda x, y: x & y, a, b, W=W)
    if op == 'or':
        return _bitwise(lambda x, y: x | y, a, b, W=W)
    if op == 'xor':
        return _bitwise(lambda x, y: x ^ y, a, b, W=W)
    if op == 'andn':
        return _bitwise(lambda x, y: x & ~y, a, b, W=W)
    if op == 'not':
        return (~a[0] & ~a[1] & M, a[1])
    if op == 'add':
        return _add(a, b, W)
    if op == 'sub':
        return _sub(a, b, W)
    if op == 'neg':
        return _sub((0, 0), a, W)
    if op == 'mul':
        if a[1] == 0 and b[1] == 0:
            return kb_const(a[0] * b[0], W)
        za, zb = _low_zeros(a), _low_zeros(b)
        if za is None or zb is None:
            return (0, 0)
        z = min(W, za + zb)
        return (0, M & ~((1 << z) - 1))
    if op == 'mulhu':
        return kb_range((a[0] * b[0]) >> W, ((a[0] | a[1]) * (b[0] | b[1])) >> W, W)
    if op in ('shli', 'shri', 'sari'):
        if const is None or const[1]:
            if op == 'shli':
                z = _low_zeros(a)
                return (0, 0) if z is None else (0, M & ~((1 << z) - 1))
            return kb_top(W)
        k = const[0] & (W - 1)
        if op == 'shli':
            return _shift_left_const(a, k, W)
        return _shift_right_const(a, k, W, arith=(op == 'sari'))
    if op in ('shl', 'shr', 'sar'):
        if b[1] == 0:
            k = b[0]
            if k >= W:
                return (0, 0) if op != 'sar' else _shift_right_const(a, W - 1, W, True)
            return _shift_left_const(a, k, W) if op == 'shl' else _shift_right_const(a, k, W, op == 'sar')
        if op == 'shl':
            z = _low_zeros(a)
            return (0, 0) if z is None else (0, M & ~((1 << z) - 1))
        return kb_top(W)
    if op == 'lzcnt':
        hi_v = a[0] | a[1]
        return kb_range(W - hi_v.bit_length(), W - a[0].bit_length(), W)
    if op == 'popcnt':
        return kb_range(bin(a[0]).count('1'), bin(a[0] | a[1]).count('1'), W)
    if op in ('min', 'max'):
        lo_a, hi_a, lo_b, hi_b = a[0], a[0] | a[1], b[0], b[0] | b[1]
        if op == 'min':
            return kb_range(min(lo_a, lo_b), min(hi_a, hi_b), W)
        return kb_range(max(lo_a, lo_b), max(hi_a, hi_b), W)
    if op == 'addb':
        return _bytes(_add, a, b, W)
    if op == 'subb':
        return _bytes(_sub, a, b, W)
    if op == 'pmulb':
        return _bytes(_pmul8, a, b, W)
    if op == 'ternlog':
        if const is None or const[1]:
            return kb_top(W)
        imm = (const[0] >> W) & 255
        c = (const[0] & M, 0)
        return _bitwise(lambda x, y, z: synth.py_op('ternlog', x, y, (imm << W) | z, W), a, b, c, W=W)
    if op == 'orn':
        return _bitwise(lambda x, y: x | ~y, a, b, W=W)
    if op in ('eor3', 'bcax', 'bsl'):
        return _bitwise(lambda x, y, z: synth.py_op(op, x, y, 0, W, z), *args, W=W)
    return kb_top(W)                                       # dot4, gf2aff: unknown (sound)


def gamma(x, W):
    """Every concrete value of (v, m)."""
    v, m = x
    bits = [i for i in range(W) if m >> i & 1]
    for k in range(1 << len(bits)):
        y = v
        for j, i in enumerate(bits):
            if k >> j & 1:
                y |= 1 << i
        yield y


def check_kb3(op, W, samples=None, seed=1, f=None):
    """check_kb for a three-operand op: every triple of abstract values, or that many random ones"""
    f = f or kb
    rnd, M = random.Random(seed), (1 << W) - 1
    tns = [(v, m) for m in range(1 << W) for v in range(1 << W) if v & m == 0]
    triples = itertools.product(tns, repeat=3) if samples is None else (rnd.choices(tns, k=3) for _ in range(samples))
    n = 0
    for a, b, c in triples:
        n += 1
        out = f(op, [a, b, c], W)
        for x, y, z in itertools.product(gamma(a, W), gamma(b, W), gamma(c, W)):
            r = synth.py_op(op, x, y, 0, W, z)
            if r & ~out[1] & M != out[0]:
                return n, (a, b, c, x, y, z, r, out)
    return n, None


def check_kb(op, W, samples=None, seed=1, f=None):
    """Soundness of the transfer function for op at width W: returns (pairs checked, counterexample or None).
    Exhaustive over every pair of abstract values when samples is None; else that many random pairs."""
    f = f or kb
    rnd = random.Random(seed)
    M = (1 << W) - 1
    unary = op in synth.UNARY and op not in ('shli', 'shri', 'sari')
    def all_tn():
        for m in range(1 << W):
            for v in range(1 << W):
                if v & m == 0:
                    yield (v, m)
    def rnd_tn():
        m = rnd.getrandbits(W) & rnd.getrandbits(W)
        return (rnd.getrandbits(W) & ~m & M, m)
    if samples is None:
        tns = list(all_tn())
        pairs = ((a, b) for a in tns for b in (tns if not unary else [(0, 0)]))
    else:
        pairs = ((rnd_tn(), rnd_tn()) for _ in range(samples))
    n = 0
    for a, b in pairs:
        n += 1
        if op in ('shli', 'shri', 'sari'):
            k = b[0] & (W - 1)
            out = f(op, [a], W, (k, 0))
            for x in gamma(a, W):
                y = synth.py_op(op, x, 0, k, W)
                if y & ~out[1] & M != out[0]:
                    return n, (a, k, x, y, out)
            continue
        out = f(op, [a] if unary else [a, b], W)
        for x in gamma(a, W):
            for y in (gamma(b, W) if not unary else [0]):
                r = synth.py_op(op, x, y, 0, W)
                if r & ~out[1] & M != out[0]:
                    return n, (a, b, x, y, r, out)
    return n, None


# ---------------------------------------------------------------- the table

# per machine: {resource: slots}; every op also takes one issue slot
PORTS = {
    'm2': {'add': {'alu': 1}, 'sub': {'alu': 1}, 'and': {'alu': 1}, 'or': {'alu': 1}, 'xor': {'alu': 1},
           'andn': {'alu': 1}, 'not': {'alu': 1}, 'neg': {'alu': 1}, 'shli': {'alu': 1}, 'shri': {'alu': 1},
           'sari': {'alu': 1}, 'shl': {'alu': 1}, 'shr': {'alu': 1}, 'sar': {'alu': 1}, 'lzcnt': {'alu': 1},
           'mul': {'mul': 1}, 'mulhu': {'mul': 1}, 'min': {'alu': 2}, 'max': {'alu': 2},
           'popcnt': {'simd': 3}, 'addb': {'simd': 1}, 'subb': {'simd': 1}, 'pmulb': {'simd': 1},
           'dot4': {'simd': 1}, # three-register reads: 2.5-2.9 per cycle, bsl 3.8-4.0 (M2 VM, 2026-12-21)
           'eor3': {'simd': 1, 'simd3': 1}, 'bcax': {'simd': 1, 'simd3': 1}, 'bsl': {'simd': 1}},
    'xeon': {'add': {'alu': 1}, 'sub': {'alu': 1}, 'and': {'alu': 1}, 'or': {'alu': 1}, 'xor': {'alu': 1},
             'andn': {'alu': 1}, 'not': {'alu': 1}, 'neg': {'alu': 1}, 'shli': {'alu': 1}, 'shri': {'alu': 1},
             'sari': {'alu': 1}, 'shl': {'alu': 1}, 'shr': {'alu': 1}, 'sar': {'alu': 1}, 'lzcnt': {'p1': 1},
             'popcnt': {'p1': 1}, 'mul': {'p1': 1}, 'mulhu': {'p1': 1}, 'min': {'alu': 2}, 'max': {'alu': 2},
             'addb': {'vec': 1}, 'subb': {'vec': 1}, 'ternlog': {'vec': 1}, 'dot4': {'vec': 1},
             'gf2aff': {'vec': 1}},
}
LATENCY = {
    'm2': {'mul': 3, 'mulhu': 3, 'min': 2, 'max': 2, 'popcnt': 7, 'addb': 2, 'subb': 2, 'pmulb': 2, 'dot4': 3, 'eor3': 2, 'bcax': 2, 'bsl': 2},
    'xeon': {'lzcnt': 3, 'popcnt': 3, 'mul': 3, 'mulhu': 3, 'min': 2, 'max': 2, 'gf2aff': 3, 'dot4': 5},
}
VECTOR = {'mul': 3, 'dot4': 3, 'mla': 3, 'mls': 3, 'uaba': 3, 'usra': 3}          # cycles in a NEON lane on the M2; every other vector integer op takes 2 (santa window --check-model times them)


def latencies(ops_used, machine):
    """{op: cycles} for a program over these ops. On the M2 a program that needs a vector instruction runs in vector
    registers, where nothing takes 1 cycle: the whole table is then the vector one."""
    if machine == 'm2' and any(FEATURE['a64'].get(op) in ('neon', 'neon lanes', 'sha3', 'dotprod') and op != 'popcnt' for op in ops_used):
        return {op: VECTOR.get(op, 2) for op in ops_used}
    return {op: LATENCY[machine].get(op, 1) for op in ops_used}


LANE_OPS = ('mla', 'mls', 'uaba', 'orn', 'cmeq', 'cmhi', 'cmhs', 'cmgt', 'cmge', 'cmtst', 'smin', 'smax', 'uabd', 'uqadd', 'uqsub',
            'uhadd', 'urhadd', 'sli', 'sri', 'usra')
FEATURE = {
    'x86': {'add': 'x86-64', 'sub': 'x86-64', 'and': 'x86-64', 'or': 'x86-64', 'xor': 'x86-64', 'not': 'x86-64',
            'neg': 'x86-64', 'mul': 'x86-64', 'mulhu': 'x86-64', 'shl': 'x86-64', 'shr': 'x86-64', 'sar': 'x86-64',
            'shli': 'x86-64', 'shri': 'x86-64', 'sari': 'x86-64', 'min': 'x86-64', 'max': 'x86-64',
            'andn': 'bmi1', 'lzcnt': 'lzcnt', 'popcnt': 'popcnt', 'addb': 'sse2', 'subb': 'sse2',
            'ternlog': 'avx512f', 'dot4': 'avx512vnni', 'gf2aff': 'gfni'},
    'a64': {'add': 'a64', 'sub': 'a64', 'and': 'a64', 'or': 'a64', 'xor': 'a64', 'not': 'a64', 'neg': 'a64',
            'mul': 'a64', 'mulhu': 'a64', 'shl': 'a64', 'shr': 'a64', 'sar': 'a64', 'shli': 'a64', 'shri': 'a64',
            'sari': 'a64', 'min': 'a64', 'max': 'a64', 'andn': 'a64', 'lzcnt': 'a64',
            'popcnt': 'neon', 'addb': 'neon', 'subb': 'neon', 'pmulb': 'neon', 'dot4': 'dotprod',
            'bsl': 'neon', 'eor3': 'sha3', 'bcax': 'sha3',
            # NEON too, but not on santa ladder's rungs: twenty more ops would slow every ladder
            **{op: 'neon lanes' for op in LANE_OPS}},
    # GPU shading languages, 32-bit integers (u32 / uint): the ops with one built-in each and the same semantics as
    # synth's model. Shifts by a runtime amount are WGSL's e1 << (e2 mod 32): synth's shlm / shrm / sarm (Metal
    # leaves amounts >= 32 undefined, so santa emits them with `& 31u`, as santa.gpu_prove translates them).
    # countLeadingZeros / clz and countTrailingZeros / ctz give 32 for 0, like lzcnt / ctz here; comparisons are
    # select(0u, 1u, ...). Not here: andn (two ops in both languages), byte-lane ops, dot4 (WGSL's dot4U8Packed is
    # u8 x u8, not dot4's u8 x s8), mulhu in WGSL (no 32 x 32 -> 64 multiply: 4 multiplies, see gpu-mulhi).
    'gpu': {**{op: 'wgsl' for op in ('add', 'sub', 'and', 'or', 'xor', 'not', 'neg', 'mul', 'shli', 'shri', 'sari',
                                     'shlm', 'shrm', 'sarm', 'lzcnt', 'popcnt', 'ctz', 'min', 'max', 'eqz', 'ltu',
                                     'lts', 'eq', 'ne')},
            'mulhu': 'metal', 'rotl': 'metal', 'rotr': 'metal'},
}
GPU_SPELLING = {'add': ('a + b', 'a + b'), 'sub': ('a - b', 'a - b'), 'and': ('a & b', 'a & b'), 'or': ('a | b', 'a | b'),
                'xor': ('a ^ b', 'a ^ b'), 'not': ('~a', '~a'), 'neg': ('0u - a', '0u - a'), 'mul': ('a * b', 'a * b'),
                'shli': ('a << k', 'a << k'), 'shri': ('a >> k', 'a >> k'),
                'sari': ('u32(i32(a) >> k)', 'uint(int(a) >> k)'), 'shlm': ('a << b', 'a << (b & 31u)'),
                'shrm': ('a >> b', 'a >> (b & 31u)'), 'sarm': ('u32(i32(a) >> b)', 'uint(int(a) >> (b & 31u))'),
                'lzcnt': ('countLeadingZeros(a)', 'clz(a)'), 'popcnt': ('countOneBits(a)', 'popcount(a)'),
                'ctz': ('countTrailingZeros(a)', 'ctz(a)'), 'min': ('min(a, b)', 'min(a, b)'), 'max': ('max(a, b)', 'max(a, b)'),
                'eqz': ('select(0u, 1u, a == 0u)', 'uint(a == 0u)'), 'ltu': ('select(0u, 1u, a < b)', 'uint(a < b)'),
                'lts': ('select(0u, 1u, i32(a) < i32(b))', 'uint(int(a) < int(b))'), 'eq': ('select(0u, 1u, a == b)', 'uint(a == b)'),
                'ne': ('select(0u, 1u, a != b)', 'uint(a != b)'), 'mulhu': (None, 'mulhi(a, b)'),
                'rotl': (None, 'rotate(a, b)'), 'rotr': (None, 'rotate(a, 32u - (b & 31u))')}
# rungs: each adds the features listed, in order
RUNGS = {
    'x86': [('x86-64', ['x86-64']), ('bmi1', ['bmi1']), ('lzcnt+popcnt', ['lzcnt', 'popcnt']), ('sse2', ['sse2']),
            ('avx512f', ['avx512f']), ('avx512vnni', ['avx512vnni']), ('gfni', ['gfni'])],
    'a64': [('a64', ['a64']), ('neon', ['neon']), ('dotprod', ['dotprod']), ('sha3', ['sha3'])],
    'gpu': [('wgsl', ['wgsl']), ('metal', ['metal'])],
}
HW = {'addb': 'neon8 add (2026-12-10, M2 VM)', 'subb': 'neon8 sub (2026-12-10, M2 VM)',
      'pmulb': 'neon8 pmul (2026-12-10, M2 VM)',
      **{op: f'{op} on 2,000,000 random 64-bit lanes (2026-12-21, M2 VM)' for op in ('eor3', 'bcax', 'bsl')}}


# santa.gpu_alu's name for the op's cost; None: one simple operation
GPU_COST = {'shli': 'shl', 'shri': 'shr', 'sari': 'sar', 'shlm': 'shlv', 'shrm': 'shrv', 'sarm': 'shrv', 'mul': 'mul', 'mulhu': 'mulhi', 'popcnt': 'popcount',
            'lzcnt': 'clz', 'ctz': 'ctz', 'rotl': 'rotv', 'rotr': 'rotv', 'min': 'min', 'max': 'min', 'sub': 'sub', 'or': 'or',
            **{op: None for op in ('add', 'and', 'xor', 'not', 'neg', 'eqz', 'ltu', 'lts', 'eq', 'ne')}}


def gpu_costs():
    """{'op_costs': santa.gpu_alu's table for the M2 Ultra}"""
    import json
    import os
    p = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'docs', 'gpu_costs_m2ultra.json')
    if os.path.exists(p):
        return {'op_costs': json.load(open(p))['op_costs']}
    from . import timings                                                 # an installed copy has no docs folder
    return {'op_costs': timings.record('gpu_costs')['op_costs']}


def gpu_floor(ops_used, record=None):
    """Seconds per execution on the whole M2 Ultra GPU (all threads) of a list of shader ops (names, or synth's steps,
    whose shift amounts then count), from the machine record. With santa.gpu_alu's costs: the larger of the issue slots
    and the time the one slow unit is held (shifts, multiplies, popcount and the like). An older record without them
    (santa.gpu_probe): simple ops at the add/xor rate, mul and mulhu on one shared pipe (gpu_probe --mixed:
    overlap 0.13), and the larger of the two (PerfLean.AC.GpuCost.resource_floor). An estimate against probe
    rates, like santa.gpu_floor. None if an op is not in the GPU table or the record has no integer rates."""
    import json
    import os
    if record is None:
        p = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'docs', 'gpu_machine_m2ultra.json')
        if os.path.exists(p):
            d = json.load(open(p))
        else:
            from . import timings
            d = timings.record('gpu_machine')
        record = {**next(r for r in d['records'] if r['backend'] == 'metal'), **gpu_costs()}
    if 'op_costs' in record:
        slots = busy = 0
        for step in ops_used:
            op, k = (step, None) if isinstance(step, str) else (step[0], step[3])
            if op not in FEATURE['gpu']:
                return None
            # a left shift by 1 .. 4 is the add instruction's own; without the amount, assume the cheap one: this is a floor
            name = 'shl1' if op == 'shli' and (k is None or 1 <= k <= 4) else GPU_COST[op]
            s, b = record['op_costs']['slots_and_busy'][name] if name else (1, 0)
            slots, busy = slots + s, busy + b
        return max(slots, busy) / record['op_costs']['lane_hz']
    if 'int_alu' not in record:                        # a record from before gpu_probe --alu
        return None
    simple = 1e9 * min(record['int_alu']['add_xor']['Gops'], record['int_alu']['shl_xor']['Gops'])
    alu = mul = 0.0
    for op in ops_used:
        if op not in FEATURE['gpu']:
            return None
        if op == 'mul':
            mul += 1 / (1e9 * record['imul32_Gops'])
        elif op == 'mulhu':
            mul += 1 / (1e9 * record['mulhi32_Gops'])
        else:
            alu += 1 / simple
    return max(alu, mul)


def info(op):
    return {'op': op, 'unary': op in synth.UNARY, 'commutes': op in COMMUTES,
            'ports': {m: PORTS[m].get(op) for m in PORTS}, 'latency': {m: LATENCY[m].get(op, 1) for m in LATENCY},
            'feature': {a: FEATURE[a].get(op) for a in FEATURE}, 'hw_check': HW.get(op, 'model only')}


COMMUTES = {'add', 'and', 'or', 'xor', 'mul', 'mulhu', 'min', 'max', 'addb', 'pmulb'}


def floor(ops_used, machine):
    """The port floor (cycles per execution) of a multiset of ops: max over resources of slots / capacity,
    issue included. None if an op has no port class on the machine (it cannot run there)."""
    import json
    import os
    caps = {r: v['cap'] for r, v in json.load(open(os.path.join(os.path.dirname(__file__), 'machines',
                                                                  'floor_profiles.json')))['profiles'][machine]['resources'].items()}
    use = {'issue': 0}
    for op in ops_used:
        p = PORTS[machine].get(op)
        if p is None:
            return None
        use['issue'] += 1
        for r, k in p.items():
            use[r] = use.get(r, 0) + k
    return max(n / caps[r] for r, n in use.items())


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='santa ops')
    ap.add_argument('cmd', choices=['list', 'check'])
    ap.add_argument('--samples', type=int, default=2000)
    a = ap.parse_args(argv)
    if a.cmd == 'list':
        for op in synth.ALL_OPS:
            i = info(op)
            print(f'{op:8s} {"unary  " if i["unary"] else "ternary" if op in synth.TERNARY else "binary "} {"commutes" if i["commutes"] else "        "} '
                  f'm2 {i["ports"]["m2"]} lat {i["latency"]["m2"]}; xeon {i["ports"]["xeon"]}; '
                  f'x86 {i["feature"]["x86"]}, a64 {i["feature"]["a64"]}, gpu {i["feature"]["gpu"]}; hw: {i["hw_check"]}')
        return 0
    bad = 0
    for op in synth.ALL_OPS:
        if op in ('eor3', 'bcax', 'bsl'):
            (n1, c1), (n2, c2) = check_kb3(op, 2), check_kb3(op, 4, samples=a.samples)
            bad += (c1 or c2) is not None
            print(f'{op:8s} {"UNSOUND" if c1 or c2 else "sound"}: {n1} triples exhaustive at width 2, {n2} random triples at width 4 '
                  f'(every concretization)' + (f'  {c1 or c2}' if c1 or c2 else ''))
            continue
        if op in ('dot4', 'gf2aff', 'ternlog') or op in LANE_OPS and op != 'orn':
            print(f'{op:8s} transfer function returns unknown: sound by construction'); continue
        W = 8 if op in synth.BYTE_OPS else 4
        n1, c1 = check_kb(op, W) if W == 4 else (0, None)
        n2, c2 = check_kb(op, 16 if op in synth.BYTE_OPS else 8, samples=a.samples)
        ok = c1 is None and c2 is None
        bad += not ok
        print(f'{op:8s} {"sound" if ok else "UNSOUND"}: {n1} pairs exhaustive at width 4, {n2} random pairs at '
              f'width {16 if op in synth.BYTE_OPS else 8} (every concretization)' + ('' if ok else f'  {c1 or c2}'))
    return 1 if bad else 0
