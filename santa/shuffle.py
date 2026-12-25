"""santa shuffle: shortest sequences of SIMD shuffle instructions, with proofs of minimality.

AI-assisted (Claude), human review required.

    python3 -m santa shuffle search --isa neon --preset prev-byte
    python3 -m santa shuffle search --isa avx512 --inputs P,C --target "P63 C0..62" [--no-tables]
    python3 -m santa shuffle group  --isa neon --preset reverse
    python3 -m santa shuffle presets
    python3 -m santa shuffle search --isa simd --preset prev-lane       # GPU SIMD-group shuffles (Metal)

The model. A vector register is a row of byte *tokens*: "byte j of input A", or zero. A shuffle
instruction only moves tokens, so each one is an *index map*: output byte i comes from byte k of its
first or second source, or is zero. The maps below are written from the instructions' definitions
(Arm ARM for NEON, Intel SDM for AVX-512), in the operand order of the assembly syntax printed.

A target is the row the result must hold; `_` marks a byte whose value doesn't matter.

`search` finds the fewest instructions that build the target from the inputs. Programs are
straight-line and may reuse any earlier result (a DAG, not just a tree). It searches length by length,
so when it reports length L it has exhausted every program of every length below L over the stated
instruction set: that is the minimality claim, and it holds only for that instruction set. Two
restrictions, both stated with every answer:
  * a table instruction (tbl, vpermb, vpermi2b, vpshufb: any arrangement, given an index constant) is
    tried only as the last instruction;
  * a result that holds no byte the target needs is never kept. (This loses nothing: such a result can
    only feed bytes the target doesn't care about, and any existing register can feed those instead.)
Every program reported is replayed from the inputs and compared with the target.

`group` treats the fixed one-register shuffles (and two-register ones given the same register twice)
as permutations of the byte positions. Schreier-Sims gives the order of the group they generate, and
whether the target permutation is in it at all, at any length. When the group is small enough, a
breadth-first search of its Cayley graph gives the target's exact distance and the group's diameter:
the most instructions any reachable arrangement can need, using these instructions alone.

`monoid` is for shuffles that also drop, repeat or zero bytes: they are maps, not permutations, and form no group. It lists what a
sequence of them can reach, up to a limit. A byte that is lost never comes back, so for a target only arrangements that still hold
its bytes are followed; when none is left, the target is out of reach at any length.
"""
import argparse
import itertools
import re
import sys
import time

from .groups import BSGS, cayley_distances, mul

ZERO = -1                     # the token of a zeroed byte
STRIDE = 1024                 # token of input r, byte j: r * STRIDE + j


class Op:
    """One instruction (with its immediate fixed). kind: 'fixed' (an index map), 'table1' / 'table2'
    (any arrangement of one / two registers, from an index constant), 'tablelane' (vpshufb: any
    arrangement within each 128-bit lane, or zero)."""

    def __init__(self, name, syntax, nsrc, imap=None, kind='fixed', ports=None, note=''):
        self.name, self.syntax, self.nsrc, self.imap, self.kind = name, syntax, nsrc, imap, kind
        self.ports = ports or {}
        self.note = note

    def apply(self, a, b=None):
        V = len(self.imap)
        return tuple(ZERO if c < 0 else (a if c < V else b)[c % V] for c in self.imap)


class ISA:
    def __init__(self, name, V, ops, lane=16):
        self.name, self.V, self.ops, self.lane = name, V, ops, lane


def _dedupe(ops):
    """Keep one op per distinct index map (e.g. zip1 .2d and trn1 .2d coincide)."""
    seen, out = set(), []
    for op in ops:
        key = (op.kind, op.nsrc, op.imap)
        if op.kind != 'fixed' or key not in seen:
            seen.add(key)
            out.append(op)
    return out


def _elementwise(V, e, emap):
    """Expand a map on elements of e bytes, emap(i) -> (src, k) or None, to bytes."""
    imap = []
    for i in range(V // e):
        s = emap(i)
        for t in range(e):
            imap.append(-1 if s is None else s[0] * V + s[1] * e + t)
    return tuple(imap)


def _per_lane(V, L, lmap):
    """Expand a map on one 128-bit lane, lmap(i) -> (src, k) or None (byte offsets within the lane)."""
    imap = []
    for lane in range(V // L):
        for i in range(L):
            s = lmap(i)
            imap.append(-1 if s is None else s[0] * V + lane * L + s[1])
    return tuple(imap)


# ---------------------------------------------------------------- NEON (16-byte registers)

def neon():
    V = 16
    ops = []
    simd = {'simd': 1}                                    # one slot of the M2's pool of four SIMD pipes
    for k in range(1, 16):
        ops.append(Op(f'ext #{k}', f'ext {{d}}.16b, {{a}}.16b, {{b}}.16b, #{k}', 2,
                      tuple(i + k if i + k < 16 else V + i + k - 16 for i in range(V)), ports=simd))
    for e, t in ((1, '16b'), (2, '8h'), (4, '4s'), (8, '2d')):
        m = V // e
        h = m // 2
        fam = {
            'zip1': lambda i: (i % 2, i // 2),
            'zip2': lambda i: (i % 2, h + i // 2),
            'uzp1': lambda i: (0, 2 * i) if 2 * i < m else (1, 2 * i - m),
            'uzp2': lambda i: (0, 2 * i + 1) if 2 * i + 1 < m else (1, 2 * i + 1 - m),
            'trn1': lambda i: (i % 2, i - i % 2),
            'trn2': lambda i: (i % 2, i - i % 2 + 1),
        }
        for nm, f in fam.items():
            ops.append(Op(f'{nm}.{t}', f'{nm} {{d}}.{t}, {{a}}.{t}, {{b}}.{t}', 2, _elementwise(V, e, f),
                          ports=simd))
    for c, e in ((2, 1), (4, 1), (8, 1), (4, 2), (8, 2), (8, 4)):
        t = {1: '16b', 2: '8h', 4: '4s'}[e]
        per = c // e

        def rmap(i, per=per):
            base = i - i % per
            return (0, base + per - 1 - i % per)
        ops.append(Op(f'rev{8 * c}.{t}', f'rev{8 * c} {{d}}.{t}, {{a}}.{t}', 1, _elementwise(V, e, rmap),
                      ports=simd))
    ops.append(Op('bsl', 'bsl {d}.16b(mask), {a}.16b, {b}.16b', 2, kind='blend', ports=simd,
                  note='any per-byte choice between two registers, from a mask register'))
    ops.append(Op('tbl (1 register)', 'tbl {d}.16b, {{{a}.16b}}, {idx}.16b', 1, kind='table1', ports=simd,
                  note='needs a 16-byte index constant in a register'))
    ops.append(Op('tbl (2 registers)', 'tbl {d}.16b, {{{a}.16b, {b}.16b}}, {idx}.16b', 2, kind='table2',
                  ports=simd, note='needs a 16-byte index constant; the two tables must be consecutive registers'))
    return ISA('neon', V, _dedupe(ops))


# ---------------------------------------------------------------- AVX-512 (64-byte registers)

P5 = {'p5': 1}
P0 = {'p0': 1}
P05 = {'p0': 0.5, 'p5': 0.5}


def avx512(full=True):
    V, L = 64, 16
    ops = []
    m = 'measured on the Xeon'
    u = "Intel's tables, not measured here"
    for k in range(1, 8):           # valignq dst, hi, lo, k: (hi:lo) >> 64k
        ops.append(Op(f'valignq {k}', f'valignq {{d}}, {{a}}, {{b}}, {k}', 2,
                      _elementwise(V, 8, lambda i, k=k: (1, i + k) if i + k < 8 else (0, i + k - 8)),
                      ports=P5, note=m))
    for k in range(1, 16):
        ops.append(Op(f'valignd {k}', f'valignd {{d}}, {{a}}, {{b}}, {k}', 2,
                      _elementwise(V, 4, lambda i, k=k: (1, i + k) if i + k < 16 else (0, i + k - 16)),
                      ports=P5, note=u))
    for k in range(1, 16):          # vpalignr dst, hi, lo, k: per lane (hi:lo) >> 8k
        ops.append(Op(f'vpalignr {k}', f'vpalignr {{d}}, {{a}}, {{b}}, {k}', 2,
                      _per_lane(V, L, lambda i, k=k: (1, i + k) if i + k < 16 else (0, i + k - 16)),
                      ports=P5, note=m))
    for s in range(1, 8):           # vpshldq dst, a, b, 8s: per qword (a << 8s) | (b >> (64 - 8s))
        ops.append(Op(f'vpshldq {8 * s}', f'vpshldq {{d}}, {{a}}, {{b}}, {8 * s}', 2,
                      tuple((0 * V + q * 8 + t - s) if t >= s else (V + q * 8 + t + 8 - s)
                            for q in range(8) for t in range(8)), ports=P0, note=m))
        ops.append(Op(f'vpshrdq {8 * s}', f'vpshrdq {{d}}, {{a}}, {{b}}, {8 * s}', 2,
                      tuple((q * 8 + t + s) if t + s < 8 else (V + q * 8 + t + s - 8)
                            for q in range(8) for t in range(8)), ports=P0, note=u))
    for e, t in ((1, 'bw'), (2, 'wd'), (4, 'dq'), (8, 'qdq')):
        n = L // e
        for hl in ('l', 'h'):
            off = 0 if hl == 'l' else n // 2

            def umap(i, e=e, n=n, off=off):
                el, b = divmod(i, e)
                return (el % 2, (off + el // 2) * e + b)
            ops.append(Op(f'vpunpck{hl}{t}', f'vpunpck{hl}{t} {{d}}, {{a}}, {{b}}', 2, _per_lane(V, L, umap),
                          ports=P5, note=u))
    for k in range(1, 16):
        ops.append(Op(f'vpslldq {k}', f'vpslldq {{d}}, {{a}}, {k}', 1,
                      _per_lane(V, L, lambda i, k=k: (0, i - k) if i >= k else None), ports=P5, note=u))
        ops.append(Op(f'vpsrldq {k}', f'vpsrldq {{d}}, {{a}}, {k}', 1,
                      _per_lane(V, L, lambda i, k=k: (0, i + k) if i + k < 16 else None), ports=P5, note=u))
    if full:
        for imm in range(256):
            ops.append(Op(f'vpshufd {imm:#04x}', f'vpshufd {{d}}, {{a}}, {imm:#04x}', 1,
                          _per_lane(V, L, lambda i, imm=imm: (0, ((imm >> (2 * (i // 4))) & 3) * 4 + i % 4)),
                          ports=P5, note=u))
            ops.append(Op(f'vpermq {imm:#04x}', f'vpermq {{d}}, {{a}}, {imm:#04x}', 1,
                          _elementwise(V, 8, lambda i, imm=imm: (0, (i // 4) * 4 + ((imm >> (2 * (i % 4))) & 3))),
                          ports=P5, note=u))
            ops.append(Op(f'vshufi64x2 {imm:#04x}', f'vshufi64x2 {{d}}, {{a}}, {{b}}, {imm:#04x}', 2,
                          _elementwise(V, 16, lambda i, imm=imm: (i // 2, (imm >> (2 * i)) & 3)),
                          ports=P5, note=u))
    ops.append(Op('vpblendmb', 'vpblendmb {d}{{k}}, {b}, {a}', 2, kind='blend', ports=P05,
                  note='any per-byte choice between two registers, from a mask register; ports 0 or 5, measured'))
    ops.append(Op('vpermb', 'vpermb {d}, {idx}, {a}', 1, kind='table1', ports=P5,
                  note='needs a 64-byte index constant; zeroed bytes need a {z} mask'))
    ops.append(Op('vpermi2b', 'vpermi2b {idx->d}, {a}, {b}', 2, kind='table2', ports={'p5': 2},
                  note='needs a 64-byte index constant; 2 uops on port 5, measured'))
    ops.append(Op('vpshufb', 'vpshufb {d}, {a}, {idx}', 1, kind='tablelane', ports=P5,
                  note='any arrangement within each 128-bit lane, or zero; needs an index constant'))
    return ISA('avx512', V, _dedupe(ops), lane=L)


# ---------------------------------------------------------------- GPU SIMD groups (32 lanes)

def simd():
    """A Metal SIMD group of 32 threads as a 32-element register: element i is thread i's value (a 32-bit word,
    one token). The instructions are Metal's SIMD-group functions, with Metal's semantics (MSL spec, 6.9.2):
    simd_shuffle_up(v, d) leaves lanes below d unchanged and simd_shuffle_down(v, d) lanes at or above 32 - d.
    WGSL's subgroupShuffleUp / Down leave those lanes' values unspecified: a program is portable to WebGPU only
    when the target doesn't care about them. Lane width 32 is gpu_probe's measured SIMD width on the M2 Ultra."""
    V = 32
    ops, sg = [], {'simd': 1}
    for m in range(1, 32):
        ops.append(Op(f'simd_shuffle_xor {m}', f'{{d}} = simd_shuffle_xor({{a}}, {m});   // WGSL subgroupShuffleXor', 1,
                      tuple(i ^ m for i in range(V)), ports=sg))
    for d in range(1, 32):
        ops.append(Op(f'simd_shuffle_up {d}', f'{{d}} = simd_shuffle_up({{a}}, {d});', 1,
                      tuple(i - d if i >= d else i for i in range(V)), ports=sg,
                      note='lanes below the delta keep their own value (Metal; unspecified in WGSL)'))
        ops.append(Op(f'simd_shuffle_down {d}', f'{{d}} = simd_shuffle_down({{a}}, {d});', 1,
                      tuple(i + d if i + d < V else i for i in range(V)), ports=sg,
                      note='lanes at or above 32 - delta keep their own value (Metal; unspecified in WGSL)'))
        ops.append(Op(f'simd_shuffle_rotate_down {d}', f'{{d}} = simd_shuffle_rotate_down({{a}}, {d});', 1,
                      tuple((i + d) % V for i in range(V)), ports=sg, note='Metal only'))
    for k in range(V):
        ops.append(Op(f'simd_broadcast {k}', f'{{d}} = simd_broadcast({{a}}, {k});   // WGSL subgroupBroadcast', 1,
                      tuple(k for _ in range(V)), ports=sg))
    ops.append(Op('select', '{d} = select({a}, {b}, lane_mask);', 2, kind='blend', ports=sg,
                  note='per-lane choice between two values, from a condition on the lane index'))
    ops.append(Op('simd_shuffle', '{d} = simd_shuffle({a}, idx);   // WGSL subgroupShuffle', 1, kind='table1',
                  ports=sg, note='any arrangement, from a per-lane source index (a function of the lane id)'))
    return ISA('simd', V, _dedupe(ops), lane=32)


ISAS = {'neon': neon, 'avx512': avx512, 'simd': simd}


# ---------------------------------------------------------------- targets

PRESETS = {
    'prev-byte': ('P,C', {'neon': 'P15 C0..14', 'avx512': 'P63 C0..62'},
                  "each byte's predecessor, across blocks: the previous block P's last byte, then C shifted up one"),
    'reverse': ('A', {'neon': 'A15..0', 'avx512': 'A63..0', 'simd': 'A31..0'}, 'all bytes (lanes) in reverse order'),
    'prev-lane': ('P,C', {'simd': 'P31 C0..30'}, "each lane's predecessor across two SIMD-group loads: P's last lane, "
                  'then C shifted up one (a carried scan or stencil)'),
    'rotate1': ('A', {'simd': 'A1..31 A0'}, 'rotate the lanes down by one'),
    'transpose4': ('A', {'simd': ' '.join(f'A{(i % 4) * 8 + i // 4}' for i in range(32))},
                   'a 4 x 8 lane grid transposed to 8 x 4 (lane 4r + c gets lane 8c + r)'),
    'interleave': ('A,B', {'neon': ' '.join(f'A{i} B{i}' for i in range(8)),
                           'avx512': ' '.join(f'A{i} B{i}' for i in range(32))},
                   'the low halves of A and B, byte by byte'),
    'evens': ('A,B', {'neon': 'A0..14:2 B0..14:2', 'avx512': 'A0..62:2 B0..62:2'},
              'the even bytes of A, then the even bytes of B'),
    'rotate-qwords': ('A', {'neon': 'A8..15 A0..7', 'avx512': 'A8..63 A0..7'}, 'rotate by one 8-byte word'),
    'pairs-swap': ('A', {'neon': ' '.join(f'A{i ^ 1}' for i in range(16)),
                         'avx512': ' '.join(f'A{i ^ 1}' for i in range(64))}, 'swap the two bytes of every pair'),
}


def parse_target(text, names):
    """Tokens: A3 (byte 3 of input A), A1..15 or A1..A15 (a run), A0..14:2 (a run with a step),
    A15..0 (a falling run), 0 (zero), _ (don't care)."""
    out = []
    for w in text.split():
        if w == '_':
            out.append(None)
            continue
        if w == '0':
            out.append(ZERO)
            continue
        m = re.fullmatch(r'([A-Za-z])(\d+)(?:\.\.\1?(\d+)(?::(\d+))?)?', w)
        if not m or m.group(1) not in names:
            raise ValueError(f'bad target token {w!r} (inputs are {", ".join(names)})')
        r = names.index(m.group(1))
        lo = int(m.group(2))
        if m.group(3) is None:
            out.append(r * STRIDE + lo)
            continue
        hi, step = int(m.group(3)), int(m.group(4) or 1)
        rng = range(lo, hi + 1, step) if hi >= lo else range(lo, hi - 1, -step)
        out.extend(r * STRIDE + j for j in rng)
    return out


def tok_str(t, names):
    if t is None:
        return '_'
    if t == ZERO:
        return '0'
    return f'{names[t // STRIDE]}{t % STRIDE}'


# ---------------------------------------------------------------- search

class Result:
    def __init__(self):
        self.programs = []          # list of (steps, final) ; steps: [(op, i, j)], indices into values
        self.length = None
        self.states = []            # states examined per depth
        self.seconds = 0.0
        self.exhausted = None       # the largest length proved impossible


def _table_final(op, values, target, isa):
    """Can one table instruction build the target from these values? Returns operand indices or None."""
    need = [(i, t) for i, t in enumerate(target) if t is not None and t != ZERO]
    if op.kind == 'table1':
        for x, v in enumerate(values):
            s = set(v)
            if all(t in s for _, t in need):
                return (x, None)
    elif op.kind == 'tablelane':
        L = isa.lane
        for x, v in enumerate(values):
            lanes = [set(v[q * L:(q + 1) * L]) for q in range(isa.V // L)]
            if all(t in lanes[i // L] for i, t in need):
                return (x, None)
    elif op.kind == 'blend':
        for x, y in itertools.permutations(range(len(values)), 2):
            if all(t is None or t == values[x][i] or t == values[y][i] for i, t in enumerate(target)):
                return (x, y)
    elif op.kind == 'table2':
        sets = [set(v) for v in values]
        for x, y in itertools.permutations(range(len(values)), 2):
            u = sets[x] | sets[y]
            if all(t in u for _, t in need):
                return (x, y)
    return None


def search(isa, inputs, target, max_len=3, tables=True, max_solutions=50, max_states=2_000_000, prune=True,
           all_lengths=False):
    """Fewest instructions from `inputs` (a list of token rows) to `target`. See the module docstring
    for what the minimality claim covers."""
    t0 = time.time()
    V = isa.V
    res = Result()
    fixed = [op for op in isa.ops if op.kind == 'fixed']
    table_ops = [op for op in isa.ops if op.kind != 'fixed'] if tables else []
    needed = {t for t in target if t is not None}

    def meets(v):
        return all(t is None or v[i] == t for i, t in enumerate(target))

    # For each fixed op: the bytes each operand must hold for the op to produce the target.
    pats = []
    for op in fixed:
        px, py, ok = {}, {}, True
        for i, t in enumerate(target):
            if t is None:
                continue
            c = op.imap[i]
            if c < 0:
                ok = t == ZERO
            else:
                d, k = (px, c) if c < V else (py, c - V)
                ok = d.setdefault(k, t) == t
            if not ok:
                break
        if ok:
            pats.append((op, frozenset(px.items()), frozenset(py.items())))

    start = tuple(tuple(v) for v in inputs)
    if any(meets(v) for v in start):
        res.length = 0
        res.programs.append(([], None))
        res.seconds = time.time() - t0
        return res, start
    frontier = {frozenset(start): (start, [])}
    for L in range(1, max_len + 1):
        res.states.append(len(frontier))
        # programs of length L: one more instruction on top of a state of depth L - 1
        for values, steps in frontier.values():
            items = [frozenset(enumerate(v)) for v in values]
            for op, px, py in pats:
                xs = [x for x, it in enumerate(items) if px <= it]
                if not xs:
                    continue
                if op.nsrc == 1:
                    res.programs.append((steps, (op, xs[0], None)))
                else:
                    ys = [y for y, it in enumerate(items) if py <= it]
                    if ys:
                        res.programs.append((steps, (op, xs[0], ys[0])))
                if len(res.programs) >= max_solutions:
                    break
            for op in table_ops:
                hit = _table_final(op, values, target, isa)
                if hit:
                    res.programs.append((steps, (op, hit[0], hit[1])))
            if len(res.programs) >= max_solutions:
                break
        if res.programs and res.length is None:
            res.length = L
            res.exhausted = L - 1
            if not all_lengths:
                break
        if res.programs and all_lengths:
            res.searched = L
            if L == max_len:
                break
            max_solutions += 50                      # room for the next length's programs
            # (fall through: keep growing states to look at longer programs too)
        if res.length is None:
            res.exhausted = L
        res.searched = L
        if L == max_len:
            break
        # grow every state by one fixed instruction
        nxt = {}
        for values, steps in frontier.values():
            have = set(values)
            n = len(values)
            for op in fixed:
                pairs = ((x, None) for x in range(n)) if op.nsrc == 1 else itertools.product(range(n), repeat=2)
                for x, y in pairs:
                    v = op.apply(values[x], None if y is None else values[y])
                    if v in have or (prune and not (needed & set(v))):
                        continue
                    key = frozenset(values + (v,))
                    if key not in nxt:
                        nxt[key] = (values + (v,), steps + [(op, x, y)])
                        if len(nxt) > max_states:
                            raise RuntimeError(f'more than {max_states} states at length {L + 1}: '
                                               'lower --max-len or narrow the instruction set')
        frontier = nxt
    res.seconds = time.time() - t0
    return res, start


def replay(isa, start, steps, final, target):
    """Run a program from the inputs and return its result (independent of the search's bookkeeping)."""
    values = list(start)
    for op, x, y in steps + ([final] if final else []):
        if op.kind == 'fixed':
            values.append(op.apply(values[x], None if y is None else values[y]))
        else:
            values.append(table_result(op, values[x], None if y is None else values[y], target, isa))
    return values[-1]


def table_result(op, a, b, target, isa):
    """What a table instruction with the right index constant produces (don't-care bytes left zero)."""
    pool = list(a) + (list(b) if b is not None else [])
    out = []
    for i, t in enumerate(target):
        if t is None or t == ZERO:
            out.append(ZERO)
        elif op.kind == 'tablelane':
            L = isa.lane
            lane = a[(i // L) * L:(i // L + 1) * L]
            out.append(t if t in lane else 'MISSING')
        elif op.kind == 'blend':
            out.append(t if t in (a[i], b[i]) else 'MISSING')
        else:
            out.append(t if t in pool else 'MISSING')
    return tuple(out)


def cost(isa, ops, context=None):
    """Instructions, and on the Xeon the port floor of Chapter 4 (Theorem 4.3) for ports 0 and 5, with the
    port load of the rest of the loop body (`context`: {'p0': n, 'p5': n, 'either': n}) added."""
    ctx = context or {}
    if isa.name == 'simd':                           # Apple does not document SIMD-group shuffle throughput
        return {'instructions': len(ops) + sum(ctx.values())}
    if isa.name != 'avx512':
        n = len(ops) + sum(ctx.values())
        return {'instructions': len(ops), 'simd slots': n, 'cycles per use, at least (Theorem 4.3)': n / 4}
    p0 = ctx.get('p0', 0) + sum(op.ports.get('p0', 0) for op in ops if op.ports.get('p5', 0) == 0)
    p5 = ctx.get('p5', 0) + sum(op.ports.get('p5', 0) for op in ops if op.ports.get('p0', 0) == 0)
    either = ctx.get('either', 0) + sum(1 for op in ops if op.ports.get('p0', 0) and op.ports.get('p5', 0))
    floor = max(p0, p5, (p0 + p5 + either) / 2)
    return {'instructions': len(ops), 'port 0 only': p0, 'port 5 only': p5, 'either': either,
            'cycles per use, at least (Theorem 4.3)': floor}


def render(isa, names, start, steps, final):
    """Assembly text, with results named t1, t2, ..."""
    labels = list(names)
    lines = []
    for n, (op, x, y) in enumerate(steps + [final], 1):
        d = f't{n}'
        text = op.syntax.format(d=d, a=labels[x], b=labels[y] if y is not None else '', idx='idx',
                                **{'idx->d': f'idx->{d}'})
        lines.append(text + (f'    # {op.note}' if op.kind != 'fixed' and op.note else ''))
        labels.append(d)
    return lines


# ---------------------------------------------------------------- group mode

def permutation_generators(isa):
    """Each fixed shuffle that permutes one register's bytes, as a permutation (out[i] = in[g[i]])."""
    gens = []
    V = isa.V
    for op in isa.ops:
        if op.kind != 'fixed':
            continue
        if any(c < 0 for c in op.imap):
            continue
        g = tuple(c % V for c in op.imap)              # one register, or the same register twice
        if len(set(g)) == V and g != tuple(range(V)):
            label = op.name if op.nsrc == 1 else f'{op.name} (same register twice)'
            gens.append((label, g, op))
    seen, out = set(), []
    for label, g, op in gens:
        if g not in seen:
            seen.add(g)
            out.append((label, g, op))
    return out


def group_report(isa, target_perm=None, limit=2_000_000):
    gens = permutation_generators(isa)
    perms = [g for _, g, _ in gens]
    t0 = time.time()
    G = BSGS(perms, isa.V)
    rep = {'generators': len(gens), 'order': G.order(), 'seconds': None}
    if target_perm is not None:
        rep['contains target'] = G.contains(target_perm)
    dist = cayley_distances(perms, isa.V, limit) if G.order() <= limit else None
    if dist is not None:
        assert len(dist) == G.order(), 'Schreier-Sims order disagrees with the Cayley-graph search'
        rep['diameter'] = max(d for d, _, _ in dist.values())
        if target_perm is not None and tuple(target_perm) in dist:
            path, c = [], tuple(target_perm)
            while dist[c][1] is not None:
                path.append(gens[dist[c][1]][0])
                c = dist[c][2]
            rep['distance'] = len(path)
            rep['path'] = list(reversed(path))
    rep['seconds'] = time.time() - t0
    return rep


def monoid_generators(isa, only=None):
    """Each fixed shuffle of one register's bytes as a map: out[i] = in[g[i]], or 0 where g[i] is V. A two-register shuffle is given the same register twice."""
    seen, out = {tuple(range(isa.V))}, []
    for op in isa.ops:
        if op.kind != 'fixed' or only and not any(re.match(re.escape(o) + r'(?![A-Za-z])', op.name) for o in only):
            continue
        g = tuple(isa.V if c < 0 else c % isa.V for c in op.imap)
        if g not in seen:
            seen.add(g)
            out.append((op.name + (' (same register twice)' if op.nsrc == 2 else ''), g))
    return out


def monoid_report(isa, target=None, only=None, limit=3_000_000):
    """Every arrangement of one register that sequences of one-register shuffles reach. With a target (None where the byte does not matter), arrangements that have lost a byte the target needs are dropped: no shuffle
    brings a byte back. So a search that ends is a proof for every length."""
    V = isa.V
    gens = monoid_generators(isa, only)
    tables = [bytes(g) for _, g in gens]
    zero = bytes([V])
    need = {t for t in target if t is not None} - {V} if target else set()
    start = bytes(range(V))
    hit = lambda v: target is not None and all(t is None or v[i] == t for i, t in enumerate(target))
    seen, level, depth, lost = {start: None}, [start], 0, 0
    found = start if hit(start) else None
    rest = bytes(255 - V)
    while level and found is None and len(seen) <= limit:
        nxt, depth = [], depth + 1
        for v in level:
            tr = v + zero + rest
            for k, g in enumerate(tables):
                w = g.translate(tr)                       # the new byte i is byte g[i] of v
                if w in seen:
                    continue
                if need and not need.issubset(w):
                    lost += 1
                    continue
                seen[w] = (v, k)
                nxt.append(w)
                if hit(w):
                    found = w
                    break
            if found or len(seen) > limit:
                break
        level = nxt
    path = []
    if found is not None:
        v = found
        while seen[v]:
            v, k = seen[v]
            path.append(gens[k][0])
    done = not level
    by_rank = {}
    if done and target is None:
        for w in seen:
            by_rank[len(set(w) - {V})] = by_rank.get(len(set(w) - {V}), 0) + 1
    return {'generators': gens, 'size': len(seen), 'complete': done, 'depth': depth - (done and found is None), 'path': path[::-1] if found is not None else None, 'lost': lost, 'by_rank': by_rank}


# ---------------------------------------------------------------- command line

def _setup(a):
    isa = ISAS[a.isa]() if a.isa in ('neon', 'simd') else avx512(full=not a.small)
    if a.preset:
        names_s, targets, _ = PRESETS[a.preset]
        names, text = names_s.split(','), targets[a.isa]
    else:
        names, text = a.inputs.split(','), a.target
    target = parse_target(text, names)
    if len(target) != isa.V:
        raise SystemExit(f'target has {len(target)} bytes; a {a.isa} register has {isa.V}')
    inputs = [tuple(r * STRIDE + j for j in range(isa.V)) for r in range(len(names))]
    return isa, names, inputs, target


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'multi':
        return main_multi(argv[1:])
    if argv and argv[0] == 'block':
        return main_block() or 0
    if argv and argv[0] == 'monoid':
        return main_monoid(argv[1:])
    p = argparse.ArgumentParser(prog='santa shuffle', description=__doc__.split('\n\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('search', 'group'):
        s = sub.add_parser(name)
        s.add_argument('--isa', choices=sorted(ISAS), required=True)
        s.add_argument('--preset', choices=sorted(PRESETS))
        s.add_argument('--inputs', default='A,B', help='input register names, e.g. P,C')
        s.add_argument('--target', help='e.g. "P15 C0..14"')
        s.add_argument('--small', action='store_true', help='avx512: leave out the 256-immediate families')
        if name == 'search':
            s.add_argument('--max-len', type=int, default=3)
            s.add_argument('--no-tables', action='store_true', help='leave out tbl / vpermb / vpermi2b / vpshufb')
            s.add_argument('--all', action='store_true', help='print every shortest program found (up to 50)')
            s.add_argument('--bidirectional', action='store_true', help='meet in the middle (santa/bidir.py)')
            s.add_argument('--split', type=int, help='--bidirectional: backward depth (default max-len // 2)')
            s.add_argument('--objective', choices=['length', 'floor'], default='length',
                           help='floor: the least port floor (Chapter 4) over every length up to --max-len')
    sub.add_parser('presets')
    a = p.parse_args(argv)
    if a.cmd == 'presets':
        for k, (names, t, doc) in sorted(PRESETS.items()):
            print(f'{k:14s} inputs {names:4s}  {doc}')
        return 0
    if not a.preset and not a.target:
        p.error('give --preset or --target')
    isa, names, inputs, target = _setup(a)
    print(f'isa {isa.name}: {len(isa.ops)} instructions '
          f'({sum(op.kind == "fixed" for op in isa.ops)} fixed shuffles, '
          f'{sum(op.kind != "fixed" for op in isa.ops)} table instructions)')
    print('target: ' + ' '.join(tok_str(t, names) for t in target))
    if a.cmd == 'search' and a.bidirectional:
        from . import bidir
        res = bidir.search(isa, inputs, target, a.max_len, a.split)
        if res['length'] is None:
            print(f'bidirectional: nothing up to {a.max_len} ({res["seconds"]:.1f} s; frontiers {res["sizes"]}); '
                  'not a proof: use the one-way search for exhaustive claims')
            return 1
        prog, ok = bidir.realize(isa, res, target)
        print(f'bidirectional: {res["length"]} instruction(s) ({res["forward"]} forward + {res["backward"]} backward), '
              f'frontiers {res["sizes"]}, {res["seconds"]:.1f} s; replayed from the inputs: '
              + ('matches the target' if ok else 'DOES NOT MATCH'))
        regs = [names[i] for i in range(len(inputs))]
        for k, (op, x, y) in enumerate(prog or []):
            print(f'    {op.syntax.format(d=f"t{k + 1}", a=regs[x], b=regs[y] if y is not None else "")}'
                  if '{' in op.syntax else f'    {op.name} t{k + 1}, {regs[x]}' + (f', {regs[y]}' if y is not None else ''))
            regs.append(f't{k + 1}')
        return 0 if ok else 1
    if a.cmd == 'group':
        V = isa.V
        perm = None
        if len(names) == 1 and all(t is not None and t != ZERO for t in target) and len(set(target)) == V:
            perm = [t % STRIDE for t in target]
        rep = group_report(isa, perm)
        print(f'group generated by {rep["generators"]} one-register shuffles: order {rep["order"]}')
        print('(this mode covers sequences of one-register shuffles only: two-register shuffles of different '
              'values, blends and table lookups can reach more)')
        if 'contains target' in rep:
            print('target ' + ('IS' if rep['contains target'] else 'is NOT') + ' in the group' +
                  ('' if rep['contains target'] else ': no sequence of one-register shuffles, of any length, builds it'))
        if 'diameter' in rep:
            print(f'diameter {rep["diameter"]}: every arrangement in the group takes at most that many one-register shuffles')
        if 'distance' in rep:
            print(f'target distance {rep["distance"]}: ' + ' ; '.join(rep['path']))
        elif rep['order'] > 2_000_000:
            print('(group too large to list; distances by `search`)')
        print(f'({rep["seconds"]:.2f} s)')
        return 0
    if a.objective == 'floor':
        return main_floor(a, isa, names, inputs, target)
    try:
        res, start = search(isa, inputs, target, a.max_len, tables=not a.no_tables)
    except RuntimeError as e:
        print(e)
        return 1
    grammar = 'fixed shuffles only' if a.no_tables else 'fixed shuffles, and a table instruction as the last step'
    if res.length is None:
        print(f'no program of length <= {a.max_len} ({grammar}); every length up to {res.exhausted} exhausted '
              f'({", ".join(map(str, res.states))} states) in {res.seconds:.1f} s')
        return 1
    print(f'shortest: {res.length} instruction(s) ({grammar}); every shorter length exhausted '
          f'({", ".join(map(str, res.states))} states) in {res.seconds:.1f} s')
    progs = res.programs
    scored = []
    for steps, final in progs:
        ops = [s[0] for s in steps] + ([final[0]] if final else [])
        v = replay(isa, start, steps, final, target)
        ok = all(t is None or v[i] == t for i, t in enumerate(target))
        scored.append((cost(isa, ops).get('cycles per use, at least (Theorem 4.3)', len(ops)),
                       sum(op.kind != 'fixed' for op in ops), steps, final, ops, ok))
    scored.sort(key=lambda s: (s[1], s[0]))
    shown = scored if a.all else scored[:1]
    for _, _, steps, final, ops, ok in shown:
        print()
        for line in render(isa, names, start, steps, final):
            print('    ' + line)
        print('    cost: ' + ', '.join(f'{k} {v}' for k, v in cost(isa, ops).items()))
        print('    replayed from the inputs: ' + ('matches the target' if ok else 'MISMATCH'))
    if not a.all and len(scored) > 1:
        print(f'\n({len(scored)} shortest programs found; --all lists them)')
    return 0 if all(s[5] for s in scored) else 1


def main_monoid(argv):
    p = argparse.ArgumentParser(prog='santa shuffle monoid', description='what one register can become by one-register shuffles alone, at any length, when they may also drop, repeat or zero bytes '
                                '(santa shuffle group is for the ones that only move bytes)')
    p.add_argument('--isa', choices=sorted(ISAS), required=True)
    p.add_argument('--target', help='e.g. "A3 A3 A3 A3 _ _ ..."; without it, count every arrangement')
    p.add_argument('--preset', choices=sorted(PRESETS))
    p.add_argument('--ops', help='only instructions with these names, e.g. zip1,rev64')
    p.add_argument('--small', action='store_true', help='avx512: leave out the 256-immediate families')
    p.add_argument('--limit', type=int, default=3_000_000, help='arrangements to visit (default 3,000,000)')
    a = p.parse_args(argv)
    target = None
    if a.target or a.preset:
        a.inputs = 'A'
        isa, names, _, t = _setup(a)
        if len(names) != 1:
            p.error('one input register: santa shuffle search takes more')
        target = [None if x is None else isa.V if x == ZERO else x % STRIDE for x in t]
    else:
        isa = ISAS[a.isa]() if a.isa in ('neon', 'simd') else avx512(full=not a.small)
    only = [x.strip() for x in a.ops.split(',')] if a.ops else None
    r = monoid_report(isa, target, only, a.limit)
    if not r['generators']:
        p.error('no such instruction')
    print(f'{len(r["generators"])} one-register shuffles of {isa.name}' + (f' ({a.ops})' if a.ops else ''))
    if target is None:
        if r['complete']:
            print(f'{r["size"]:,} arrangements in all, none farther than {r["depth"]} shuffles (every one listed)')
            print('    by the number of different bytes kept: ' + ', '.join(f'{k}: {n:,}' for k, n in sorted(r['by_rank'].items(), reverse=True)))
            return 0
        print(f'more than {r["size"] - 1:,} arrangements (--limit); {r["depth"]} shuffles deep so far')
        return 1
    if r['path'] is not None:
        print(f'reached in {len(r["path"])}, and no fewer: ' + (' ; '.join(r['path']) or 'nothing to do') + f'   ({r["size"]:,} arrangements visited)')
        return 0
    if r['complete']:
        print(f'NOT reachable by one-register shuffles, at any length: all {r["size"]:,} arrangements that still hold the bytes it needs were visited ({r["lost"]:,} steps lost one)')
        return 1
    print(f'not decided: more than {r["size"] - 1:,} arrangements (--limit); not within {r["depth"] - 1} shuffles')
    return 2


def slot_floor(isa, ops):
    """The port floor of one use of the program (Theorem 4.3), and the least floor any program of the same
    length could have: every shuffle takes at least one slot of the vector ports (2 on the Xeon's 512-bit
    path, a pool of 4 on the M2)."""
    if isa.name == 'avx512':
        return cost(isa, ops)['cycles per use, at least (Theorem 4.3)']
    return len(ops) / 4


def least_floor_of_length(isa, n):
    return n / 2 if isa.name == 'avx512' else n / 4


def main_floor(a, isa, names, inputs, target):
    """Superoptimize against the port floor instead of length."""
    try:
        res, start = search(isa, inputs, target, a.max_len, tables=not a.no_tables, all_lengths=True,
                            max_solutions=200)
    except RuntimeError as e:
        print(e)
        return 1
    if not res.programs:
        print(f'no program of length <= {a.max_len}')
        return 1
    best = None
    for steps, final in res.programs:
        ops = [st[0] for st in steps] + [final[0]]
        v = replay(isa, start, steps, final, target)
        assert all(t is None or v[i] == t for i, t in enumerate(target)), 'replay mismatch'
        key = (slot_floor(isa, ops), len(ops))
        if best is None or key < best[0]:
            best = (key, steps, final, ops)
    (floor, n), steps, final, ops = best
    print(f'least port floor over every program of length <= {res.searched}: {floor} cycle(s) per use '
          f'(shortest program: {res.length} instruction(s))')
    for line in render(isa, names, start, steps, final):
        print('    ' + line)
    print('    cost: ' + ', '.join(f'{k} {v}' for k, v in cost(isa, ops).items()))
    bound = least_floor_of_length(isa, res.searched + 1)
    if bound >= floor:
        print(f'optimal over EVERY length: any program of {res.searched + 1} or more instructions needs at least '
              f'{bound} cycle(s) (each shuffle takes a vector-port slot), not less than {floor}')
    else:
        print(f'not yet proved optimal over every length: programs of {res.searched + 1} instructions could reach '
              f'{bound}; raise --max-len')
    return 0


# ---------------------------------------------------------------- several outputs, carried values, context

def search_multi(isa, inputs, targets, max_len=3, tables=True, max_states=2_000_000):
    """Every program of length <= max_len that leaves all `targets` in registers. Fixed shuffles may appear
    anywhere; table and blend instructions may appear anywhere too, but only to build one of the targets
    directly (their free index or mask constants make anything else an infinite search). Returns a list
    of (steps) programs, each step (op, x, y), with every target present at the end."""
    V = isa.V
    fixed = [op for op in isa.ops if op.kind == 'fixed']
    goal_ops = [op for op in isa.ops if op.kind != 'fixed'] if tables else []
    needed = {t for tg in targets for t in tg if t is not None}

    def meets(v, tg):
        return all(t is None or v[i] == t for i, t in enumerate(tg))

    def done(values):
        return all(any(meets(v, tg) for v in values) for tg in targets)

    start = tuple(tuple(v) for v in inputs)
    found = []
    frontier = {frozenset(start): (start, [])}
    for L in range(0, max_len + 1):
        for values, steps in frontier.values():
            if done(values):
                found.append(steps)
        if L == max_len:
            break
        nxt = {}
        for values, steps in frontier.values():
            if done(values):
                continue
            have = set(values)
            n = len(values)
            cands = []
            for op in fixed:
                pairs = ((x, None) for x in range(n)) if op.nsrc == 1 else itertools.product(range(n), repeat=2)
                for x, y in pairs:
                    v = op.apply(values[x], None if y is None else values[y])
                    if v not in have and needed & set(v):
                        cands.append((v, (op, x, y)))
            for tg in targets:
                if any(meets(v, tg) for v in values):
                    continue
                for op in goal_ops:
                    hit = _table_final(op, values, tg, isa)
                    if hit:
                        v = table_result(op, values[hit[0]], None if hit[1] is None else values[hit[1]], tg, isa)
                        cands.append((v, (op, hit[0], hit[1])))
            last = (L + 1 == max_len)
            for v, st in cands:
                if last and not done(values + (v,)):
                    continue        # the final step must finish every output
                # same registers reached with a different port mix is a different state: cost depends on it
                mix = tuple(sorted(tuple(sorted(x[0].ports.items())) for x in steps + [st]))
                key = (frozenset(values + (v,)), mix)
                if key not in nxt:
                    nxt[key] = (values + (v,), steps + [st])
                    if len(nxt) > max_states:
                        raise RuntimeError(f'more than {max_states} states at length {L + 1}')
        frontier = nxt
    return found, start


def parse_context(text):
    out = {}
    for part in (text or '').split(','):
        if part.strip():
            k, v = part.split('=')
            out[k.strip()] = float(v)
    return out


def main_multi(argv):
    p = argparse.ArgumentParser(prog='santa shuffle multi',
                                description='several outputs, values carried between iterations, block context')
    p.add_argument('--isa', choices=sorted(ISAS), required=True)
    p.add_argument('--inputs', required=True, help='names of the fresh inputs, e.g. P,C')
    p.add_argument('--given', action='append', default=[],
                   help='a register kept from the previous iteration: NAME="tokens" (tokens over the fresh inputs)')
    p.add_argument('--out', action='append', required=True, help='a required output row (repeat for several)')
    p.add_argument('--context', default='', help='port load of the rest of the loop body, e.g. p0=2,p5=1,either=0')
    p.add_argument('--max-len', type=int, default=2)
    p.add_argument('--small', action='store_true')
    p.add_argument('--no-tables', action='store_true')
    a = p.parse_args(argv)
    isa = ISAS[a.isa]() if a.isa in ('neon', 'simd') else avx512(full=not a.small)
    names = a.inputs.split(',')
    inputs = [tuple(r * STRIDE + j for j in range(isa.V)) for r in range(len(names))]
    labels = list(names)
    for g in a.given:
        nm, toks = g.split('=', 1)
        inputs.append(tuple(parse_target(toks.strip().strip('"'), names)))
        labels.append(nm)
    targets = [parse_target(o, names) for o in a.out]
    for tg in targets:
        if len(tg) != isa.V:
            raise SystemExit(f'an output has {len(tg)} bytes; a register has {isa.V}')
    ctx = parse_context(a.context)
    progs, start = search_multi(isa, inputs, targets, a.max_len, tables=not a.no_tables)
    if not progs:
        print(f'no program of length <= {a.max_len}')
        return 1
    scored = []
    for steps in progs:
        ops = [st[0] for st in steps]
        c = cost(isa, ops, ctx)
        scored.append((c['cycles per use, at least (Theorem 4.3)'], len(steps), steps, ops, c))
    scored.sort(key=lambda r: (r[0], r[1]))
    best = scored[0]
    print(f'{len(progs)} programs of length <= {a.max_len}; least floor with the block context {ctx or "{}"}: '
          f'{best[0]} cycle(s) per iteration')
    shown, seen = 0, set()
    for fl, n, steps, ops, c in scored:
        sig = tuple(o.name.split(' ')[0] for o in ops)
        if sig in seen or fl > best[0] + 1:
            continue
        seen.add(sig)
        print()
        lab = list(labels)
        for k, (op, x, y) in enumerate(steps, 1):
            d = f't{k}'
            print('    ' + op.syntax.format(d=d, a=lab[x], b=lab[y] if y is not None else '', idx='idx',
                                          **{'idx->d': f'idx->{d}'}))
            lab.append(d)
        print('    floor with context: ' + str(fl) + '   ' + ', '.join(f'{k} {v}' for k, v in c.items()))
        shown += 1
        if shown == 6:
            break
    slots = sum(ctx.values())
    per = 2 if isa.name == 'avx512' else 4
    bound = (slots + a.max_len + 1) / per
    if bound >= best[0]:
        print(f'\noptimal over every length: {a.max_len + 1} or more shuffles with this context need at least '
              f'{bound} cycle(s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())


# ---------------------------------------------------------------- N29: floors with a certificate; N30: whole blocks

def floor_certificate(p0, p5, either):
    """Theorem 4.3 on two ports: floor = max(p0, p5, (p0 + p5 + either) / 2), with the reason it cannot be lower
    (a dual certificate: which set of instructions must share which ports). Anyone can check it by adding up."""
    cands = [(p0, f'{p0:g} instruction(s) can run only on port 0, one per cycle'),
             (p5, f'{p5:g} instruction(s) can run only on port 5, one per cycle'),
             ((p0 + p5 + either) / 2, f'{p0 + p5 + either:g} instructions in all share ports 0 and 5, two per cycle')]
    f, why = max(cands, key=lambda c: c[0])
    return f, why


def block_floor(components):
    """components: {name: {alternative: (p0, p5, either)}}. Every combination, its floor and certificate, and a
    lower bound that holds for any choice: the sum of each component's least port load. Returns (best, rows, lb)."""
    import itertools
    names = list(components)
    rows = []
    for choice in itertools.product(*(components[n].items() for n in names)):
        p0 = sum(c[1][0] for c in choice)
        p5 = sum(c[1][1] for c in choice)
        ei = sum(c[1][2] for c in choice)
        f, why = floor_certificate(p0, p5, ei)
        rows.append((f, [c[0] for c in choice], why))
    rows.sort(key=lambda r: r[0])
    least_uops = sum(min(sum(v) for v in components[n].values()) for n in names)
    return rows[0], rows, least_uops / 2


DAY2_BLOCK = {
    'letters to numbers': {'GFNI vgf2p8affineqb': (1, 0, 0)},
    'previous byte': {'valignq + vpshldq (x6)': (1, 1, 0), 'vpermi2b': (0, 2, 0),
                      'vpermb + vpblendmb, rotation carried (x7)': (0, 1, 1)},
    'compare': {'vpcmpub into k': (0, 1, 0)},
    'count': {'masked vpaddb (x6)': (0, 0, 1), 'kmovq (+ scalar popcnt) (x7)': (1, 0, 0)},
}


def main_block():
    best, rows, lb = block_floor(DAY2_BLOCK)
    print('Day 2 block (64 letters), every combination of the alternatives:')
    for f, ch, why in rows:
        print(f'  {f:g} cycles  {" | ".join(ch)}   [{why}]')
    print(f'any choice needs at least {lb:g} cycles: each component\'s least uop count, added, over two ports')
    print(f'least found {best[0]:g}: ' + ('optimal for this component model' if best[0] <= lb else 'gap remains'))
