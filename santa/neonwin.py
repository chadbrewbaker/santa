"""santa window --neon: shorter NEON code for the lane arithmetic in existing AArch64 assembly.
AI-assisted (Claude), human review required.

    python3 -m santa window --neon FILE.s [--lines A:B] [--max-size 5] [--timeout MS] [--jobs N] [--json OUT]
    python3 -m santa window --neon --check-model            (on an AArch64 machine: the model against the hardware)

FILE.s is compiler output or hand-written assembly (Apple or GNU syntax), or the text of `objdump -d`.

Each value that a lane instruction computes (add, eor, bsl, cmhi, sli, ...: one lane of the result depends on the same
lane of the operands) is looked at with the instructions that feed it, as long as nothing else uses their results. That
is the group that would disappear if the value were computed another way; its instructions need not be next to each
other. CEGIS (santa.synth) looks for a shorter program for one lane, over every lane instruction in the model, and z3
then proves the found program equal for all inputs. All lanes do the same, so one lane decides for the register.

Uses are counted over the whole function: registers live at the end of a block (by data flow over the branches) count as used, calls and
returns follow the standard calling convention.
Known facts about the inputs are part of the question, never assumed without cause: constants from movi/mvni in the same
block, inputs that are compare masks (every lane all ones or 0), bits known 0 after a shift or an and. A new constant
costs one instruction, as if it had to be loaded; so does a copy, when an instruction that overwrites its first register (sli, usra,
mla; bsl has forms that overwrite any of its three) would destroy a value that is still needed. An instruction the model does not know is a value nobody can see into.

What a hit means: fewer instructions for the same register values. It is a lead until it is timed: the new code may keep
an input alive longer (then said), and a loop limited by something else does not get faster.
"""
import json
import os
import platform
import random
import re
import subprocess
import sys
import tempfile

from . import ops as O, synth

BITWISE = {'and', 'or', 'xor', 'andn', 'orn', 'not', 'eor3', 'bcax', 'bsl'}
THREE = {'add': 'add', 'sub': 'sub', 'mul': 'mul', 'and': 'and', 'orr': 'or', 'eor': 'xor', 'bic': 'andn', 'orn': 'orn', 'cmeq': 'cmeq',
         'cmhi': 'cmhi', 'cmhs': 'cmhs', 'cmgt': 'cmgt', 'cmge': 'cmge', 'cmtst': 'cmtst', 'umin': 'min', 'umax': 'max',
         'smin': 'smin', 'smax': 'smax', 'uabd': 'uabd', 'uqadd': 'uqadd', 'uqsub': 'uqsub', 'uhadd': 'uhadd', 'urhadd': 'urhadd'}
IMM = {'shl': 'shli', 'ushr': 'shri', 'sshr': 'sari'}
IMM2 = {'sli': 'sli', 'sri': 'sri', 'usra': 'usra'}
ACC = {'mla': 'mla', 'mls': 'mls', 'uaba': 'uaba'}
SWAPPED = {'cmlo': 'cmhi', 'cmls': 'cmhs', 'cmlt': 'cmgt', 'cmle': 'cmge'}
NAME = {v: k for d in (THREE, IMM, IMM2, ACC) for k, v in d.items()}
NAME.update({'not': 'mvn', 'neg': 'neg', 'eor3': 'eor3', 'bcax': 'bcax', 'bsl': 'bsl', 'popcnt': 'cnt'})
OPS = [op for op in NAME if op != 'popcnt']
NO64 = {'mul', 'mla', 'mls', 'min', 'max', 'smin', 'smax', 'uabd', 'uaba', 'uhadd', 'urhadd'}
# other instructions that write the whole of their first register without reading it (anything else is taken to read it)
PURE = re.compile(r'^(ldr|ldur|ldp|ldnp|ld1|ld2|ld3|ld4|ld[1-4]r|dup|movi|mvni|fmov|mov|tbl|ext|zip[12]|uzp[12]|trn[12]|rev\d*|xtn|shrn|rshrn|sqxtu?n|'
                  r'uqxtn|sqr?shru?n|uqr?shrn|[us]xtl2?|[us]shll2?|shll2?|[us]addl2?|[us]subl2?|[us]addw2?|[us]subw2?|[us]mull2?|pmull2?|pmul|cnt|clz|cls|'
                  r'abs|[us]addlp|addp|[us]maxp|[us]minp|addv|[us]addlv|[us]maxv|[us]minv|r?addhn|r?subhn|[us]?q?r?shl|[us]rshr|sqadd|sqsub|sqneg|sqabs|'
                  r'shadd|srhadd|[us]hsub|sabd|[us]abdl2?|sq(r?d)mulh|f(?!ml[as]|cmla|cvtx?n2)\w+|[us]cvtf|rbit|umov|smov|[us]?mull)$')
SKIP = re.compile(r'^\s*(\.|//|#|@|;|/\*)')
V = re.compile(r'\b([vqdshb])(\d+)\b')
GNU_BRANCH = re.compile(r'^bc?(eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le|al)$')                   # GCC writes b.hi as bhi
ARR = {'16b': (8, 1), '8b': (8, 0), '8h': (16, 1), '4h': (16, 0), '4s': (32, 1), '2s': (32, 0), '2d': (64, 1)}


class Ins:
    __slots__ = ('no', 'text', 'mn', 'arr', 'ops', 'labels')


def parse(text, lo=None, hi=None):
    """[Ins], with the labels in front of each"""
    out, labels = [], []
    for no, raw in enumerate(text.split('\n'), 1):
        if lo is not None and not lo <= no <= hi:
            continue
        line = re.split(r'//|;|\s@|/\*', raw)[0].rstrip()
        m = re.match(r'^\s*([0-9a-f]+):\s+(?:[0-9a-f]{8}|(?:[0-9a-f]{2} ){4})\s+(\S.*)$', line)      # objdump -d
        if m:
            labels.append('@' + m.group(1))
            line = '\t' + m.group(2)
        m = re.match(r'^(?:[0-9a-f]+ <([^>]+)>:|([\w.$]+):)\s*(.*)$', line.strip())
        if m:
            labels.append(m.group(1) or m.group(2))
            line = '\t' + m.group(3)
        if not line.strip() or SKIP.match(line):
            continue
        p = line.split(None, 1)
        i = Ins()
        i.no, i.text = no, ' '.join(line.split())
        i.mn, i.arr = (p[0].lower().split('.', 1) + [None])[:2]
        rest = p[1].lower() if len(p) > 1 else ''
        i.ops = [x.strip() for x in re.split(r',(?![^\[{]*[\]}])', rest)] if rest else []
        if i.mn in ('b', 'bc') and i.arr:
            i.mn, i.arr = 'b.' + i.arr, None
        elif (m := GNU_BRANCH.match(i.mn)) and not i.arr:                      # without the dot it would neither end a block nor read the flags
            i.mn = 'b.' + m.group(1)
        i.labels, labels = labels, []
        out.append(i)
    return out


def vreg(x):
    """(number, arrangement or None) of a whole vector register operand"""
    m = re.fullmatch(r'v(\d+)(?:\.(\d+[bhsd]))?', x)
    return (int(m.group(1)), m.group(2)) if m else None


def number(x):
    m = re.fullmatch(r'#?(-?(?:0x[0-9a-f]+|\d+))', x)
    return int(m.group(1), 0) if m else None


def _const(ins, W):
    """the lane value a movi / mvni / orr / bic immediate stands for"""
    v = number(ins.ops[1])
    if v is None:
        return None
    if len(ins.ops) > 2:
        m = re.fullmatch(r'(lsl|msl)\s*#?(\d+)', ins.ops[2])
        if not m:
            return None
        v = v << int(m.group(2)) | ((1 << int(m.group(2))) - 1 if m.group(1) == 'msl' else 0)
    return v & ((1 << W) - 1)


def decode(ins):
    """('lane', op, W, Q, dst, [sources: register number or ('k', value)], amount) | ('const', W, Q, dst, value) |
    ('copy', dst, src) | None"""
    regs = [vreg(x) for x in ins.ops]
    if not regs or not regs[0]:
        return None
    arr = ins.arr or regs[0][1]
    if arr not in ARR or any(r and r[1] and r[1] != arr for r in regs):
        return None
    (W, Q), d, mn = ARR[arr], regs[0][0], ins.mn
    src = [r[0] if r else None for r in regs[1:]]
    if mn in ('movi', 'mvni') and len(ins.ops) > 1:
        v = _const(ins, W)
        return None if v is None else ('const', W, Q, d, v if mn == 'movi' else v ^ ((1 << W) - 1))
    if mn == 'mov' and len(src) == 1 and src[0] is not None and Q:
        return 'copy', d, src[0]
    if mn == 'orr' and len(src) == 2 and src[0] == src[1] and src[0] is not None and Q:
        return 'copy', d, src[0]
    if mn in ('mvn', 'not', 'neg') and len(src) == 1 and src[0] is not None:
        return 'lane', 'neg' if mn == 'neg' else 'not', W, Q, d, [src[0]], 0
    if mn in ('orr', 'bic') and src and src[0] is None:            # orr v0.8h, #0x80, lsl #8
        v = _const(ins, W)
        return None if v is None else ('lane', THREE[mn], W, Q, d, [d, ('k', v)], 0)
    if len(src) == 2 and src[0] is not None:
        k = number(ins.ops[2])
        if mn in IMM and k is not None and 0 <= k < W:
            return 'lane', IMM[mn], W, Q, d, [src[0]], k
        if mn in IMM2 and k is not None and 0 <= k < W:
            return 'lane', IMM2[mn], W, Q, d, [d, src[0]], k
        if k == 0 and mn in ('cmeq', 'cmgt', 'cmge'):
            return 'lane', mn, W, Q, d, [src[0], ('k', 0)], 0
        if k == 0 and mn in ('cmlt', 'cmle'):
            return 'lane', SWAPPED[mn], W, Q, d, [('k', 0), src[0]], 0
        if src[1] is None:
            return None
        n, m = src
        if mn in SWAPPED:
            return 'lane', SWAPPED[mn], W, Q, d, [m, n], 0
        if mn in THREE:
            return 'lane', THREE[mn], W, Q, d, [n, m], 0
        if mn in ACC:
            return 'lane', ACC[mn], W, Q, d, [d, n, m], 0
        if mn == 'bsl':
            return 'lane', 'bsl', W, Q, d, [d, n, m], 0
        if mn == 'bit':
            return 'lane', 'bsl', W, Q, d, [m, n, d], 0
        if mn == 'bif':
            return 'lane', 'bsl', W, Q, d, [m, d, n], 0
    if len(src) == 3 and mn in ('eor3', 'bcax') and None not in src:
        return 'lane', mn, W, Q, d, src, 0
    return None


def _touched(ins):
    """registers named in the operands, with {v0.16b-v3.16b} ranges filled in"""
    out = []
    for x in ins.ops:
        m = re.search(r'\{\s*v(\d+)\S*\s*-\s*v(\d+)', x)
        out += range(int(m.group(1)), int(m.group(2)) + 1) if m else [int(n) for _, n in V.findall(re.sub(r'\[.*?\]', '', x) if '{' not in x else x)]
    return out


def effects(ins, returns=4):
    """(vector registers read, registers written, True when written whole and not read)"""
    if ins.mn in ('bl', 'blr'):
        return set(range(8)), set(range(8)) | set(range(16, 32)), True
    if ins.mn == 'ret':                                    # AAPCS64: results in v0-v3 at most, v8-v15 belong to the caller
        return {*range(returns), *range(8, 16)}, set(), True
    if ins.mn in ('br', 'svc'):
        return set(range(32)), set(), True
    t = _touched(ins)
    if not t:
        return set(), set(), True
    if ins.mn.startswith('st') or ins.mn in ('cmp', 'fcmp', 'fcmpe', 'umov', 'smov'):
        return set(t), set(), True
    first = ins.ops[0] if ins.ops else ''
    w = set(_touched(type('I', (), {'ops': ins.ops[:2] if ins.mn in ('ldp', 'ldnp') else ins.ops[:1]})))
    whole = bool(PURE.match(ins.mn)) and not re.search(r'\]\s*$|\][^\]]*$', first) and '[' not in first
    if ins.mn in ('ldr', 'ldur', 'ldp', 'ldnp') or whole and ins.mn.startswith('ld'):
        return set(), w, True
    rest = set(_touched(type('I', (), {'ops': ins.ops[1:]})))
    d = decode(ins)
    if d and d[0] in ('const', 'copy'):
        return rest, w, True
    if d:
        return {s for s in d[5] if isinstance(s, int)}, w, True
    return (rest if whole else rest | w), w, whole


def blocks(code):
    """(list of (start, end), successors by block index); a branch out of the text, or to an unknown label, is successor None"""
    starts = {0}
    where = {}
    for k, i in enumerate(code):
        for l in i.labels:
            where[l] = k
            if not l.startswith('@'):
                starts.add(k)
    is_br = lambda m: m == 'b' or m.startswith('b.') or m in ('cbz', 'cbnz', 'tbz', 'tbnz', 'ret', 'br')
    target = {}
    for k, i in enumerate(code):
        if is_br(i.mn):
            starts.add(k + 1)
            if i.ops and i.mn not in ('ret', 'br'):
                t = i.ops[-1].split()[0]
                t = where.get(t, where.get('@' + t.removeprefix('0x')))
                if t is None:                                          # labels keep their case
                    t = next((where[l] for l in where if l.lower() == i.ops[-1].split()[0]), None)
                target[k] = t
                if t is not None:
                    starts.add(t)
    cut = sorted(x for x in starts if x < len(code))
    bl = [(a, b) for a, b in zip(cut, cut[1:] + [len(code)])]
    at = {a: n for n, (a, _) in enumerate(bl)}
    succ = []
    for a, b in bl:
        last = code[b - 1]
        s = []
        if last.mn not in ('b', 'ret', 'br'):
            s.append(at.get(b))
        if b - 1 in target:
            s.append(None if target[b - 1] is None else at[target[b - 1]])
        succ.append(s if last.mn != 'ret' else [])
    return bl, succ


def live_out(code, bl, succ, returns=4):
    use, kill = [], []
    for a, b in bl:
        u, k = set(), set()
        for i in code[a:b]:
            r, w, whole = effects(i, returns)
            u |= r - k
            if whole:
                k |= w
        use.append(u); kill.append(k)
    live_in, out = [set() for _ in bl], [set() for _ in bl]
    changed = True
    while changed:
        changed = False
        for n in reversed(range(len(bl))):
            o = set().union(*(set(range(32)) if s is None else live_in[s] for s in succ[n])) if succ[n] else set()
            i = use[n] | (o - kill[n])
            if o != out[n] or i != live_in[n]:
                out[n], live_in[n], changed = o, i, True
    return out


class Node:
    __slots__ = ('kind', 'op', 'W', 'Q', 'src', 'k', 'no', 'pos', 'text', 'uses', 'escapes', 'reg', 'value', 'mask', 'zeros', 'last')

    def __init__(self, kind, **kw):
        self.op = self.k = self.value = self.no = self.text = self.reg = None
        self.kind, self.src, self.uses, self.escapes, self.W, self.Q, self.mask, self.zeros, self.pos, self.last = kind, [], [], False, 0, 1, 0, 0, -1, -1
        for a, b in kw.items():
            setattr(self, a, b)


def graph(code, a, b, out, returns=4):
    """the values of one block: (nodes, for each instruction the registers' values after it)"""
    env, nodes, after = {}, [], []

    def get(r):
        if r not in env:
            env[r] = Node('in', reg=r)
            nodes.append(env[r])
        return env[r]
    for pos, i in enumerate(code[a:b]):
        d = decode(i)
        if d and d[0] == 'copy':
            env[d[1]] = get(d[2])
        elif d and d[0] == 'const':
            n = Node('const', W=d[1], Q=d[2], value=d[4], no=i.no, pos=pos, text=i.text, reg=d[3])
            nodes.append(n)
            env[d[3]] = n
        elif d:
            _, op, W, Q, dst, src, k = d
            n = Node('lane', op=op, W=W, Q=Q, k=k, no=i.no, pos=pos, text=i.text, reg=dst)
            n.src = [get(s) if isinstance(s, int) else Node('const', W=W, Q=1, value=s[1]) for s in src]
            for s in n.src:
                s.uses.append(n)
                s.last = pos
            _facts(n)
            nodes.append(n)
            env[dst] = n
        else:
            r, w, whole = effects(i, returns)
            for x in r:
                get(x).escapes, get(x).last = True, pos
            for x in w:
                env[x] = Node('other', no=i.no, pos=pos, text=i.text, reg=x)
                nodes.append(env[x])
        after.append(dict(env))
    for r in out:
        get(r).escapes, get(r).last = True, 1 << 30
    return nodes, after


def lane_value(n, W):
    """a constant node's value as a W-bit lane, or None when its W-bit lanes differ"""
    v = sum(n.value << i for i in range(0, 128, n.W)) if n.Q else None
    if v is None:
        return None
    x = v & ((1 << W) - 1)
    return x if v == sum(x << i for i in range(0, 128, W)) else None


def _facts(n):
    """mask: lanes of this width are all ones or 0; zeros: bits known 0 in each lane of n.W bits"""
    M = (1 << n.W) - 1
    if n.op.startswith('cm'):
        n.mask = n.W
    elif n.op in BITWISE and all(s.mask or s.kind == 'const' and lane_value(s, 8) in (0, 255) for s in n.src):
        n.mask = min([s.mask for s in n.src if s.mask] or [0])
    z = [s.zeros if s.W == n.W else 0 for s in n.src]
    for i, s in enumerate(n.src):
        if s.kind == 'const' and lane_value(s, n.W) is not None:
            z[i] = ~lane_value(s, n.W) & M
    if n.op == 'shri':
        n.zeros = z[0] >> n.k | M & ~(M >> n.k)
    elif n.op == 'shli':
        n.zeros = (z[0] << n.k | (1 << n.k) - 1) & M
    elif n.op == 'and':
        n.zeros = z[0] | z[1]
    elif n.op in ('or', 'xor'):
        n.zeros = z[0] & z[1]
    elif n.op == 'andn':
        n.zeros = z[0]


def cone(t, size):
    """[nodes that only t needs, t first], at most size of them, and the values they read"""
    inside, frontier = [t], list(t.src)
    while frontier and len(inside) < size:
        n = frontier.pop(0)
        if n in inside or n.kind != 'lane' or n.escapes or n.Q != t.Q or any(u not in inside for u in n.uses):
            continue
        inside.append(n)
        frontier += n.src
    reads = []
    for n in inside:
        reads += [s for s in n.src if s not in inside and s not in reads]
    return inside, reads


def width(inside):
    """the lane width of the group: that of its arithmetic; None when that is mixed"""
    ws = {n.W for n in inside if n.op not in BITWISE}
    return None if len(ws) > 1 else ws.pop() if ws else 8


def evaluate(t, inside, val, W, f):
    memo = {}

    def go(n):
        if id(n) in val:
            return val[id(n)]
        if id(n) not in memo:
            memo[id(n)] = f(n, [go(s) for s in n.src])
        return memo[id(n)]
    return go(t)


def _py(W):
    return lambda n, x: synth.py_op(n.op, x[0], x[1] if len(x) > 1 else 0, n.k, W, x[2] if len(x) > 2 else None)


def _z(W):
    import z3
    k = lambda n: z3.BitVecVal(n.k, W)
    return lambda n, x: synth.z_op(n.op, x[0], x[1] if len(x) > 1 else k(n), k(n), W, d=x[2] if len(x) > 2 else None)


def new_constants(prog, have, W):
    """constants a program needs that the code does not hold: compares with 0 have an immediate form"""
    out = set()
    for op, i, j, c in prog:
        l, c = synth.third(op, c, W)
        if op in synth.SHIFT_IMM or op in synth.SHIFT_TWO or not (i == -1 or l == -1 or j == -1 and op not in synth.UNARY):
            continue
        if c not in have and not (c == 0 and op in ('cmeq', 'cmgt', 'cmge')):
            out.add(c)
    return out


def copies(prog, n_in, kept, W):
    """registers that must be copied because an instruction would overwrite a value still needed. kept: inputs needed later"""
    n, last = 0, {}
    ins = [(op, synth.reads(op, i, j, c, W), (i, j, synth.third(op, c, W)[0]), synth.third(op, c, W)[1]) for op, i, j, c in prog]
    for k, (_, r, _, _) in enumerate(ins):
        for x in r:
            last[x] = k
    for k, (op, _, src, c) in enumerate(ins):
        free = lambda x: x is not None and x >= 0 and last[x] == k and not (x < n_in and kept[x])
        if op == 'bsl':
            n += not any(free(x) for x in src)
        elif op in ('mla', 'mls', 'uaba') or op in synth.SHIFT_TWO:
            n += not free(src[0])
    return n


def shorter(t, inside, reads, W, timeout, seed=1):
    """a program of fewer instructions for t, proved equal, or None: (program, inputs, new constants). Raises nothing for a
    solver that gives up: that is None too."""
    import z3
    from . import canary
    M = (1 << W) - 1
    consts = {id(n): lane_value(n, W) for n in reads if n.kind == 'const'}
    ins = [n for n in reads if not (n.kind == 'const' and n.no is None and consts[id(n)] is not None)]     # not the immediates
    fixed = [consts.get(id(n)) for n in ins]
    free = [n for n, k in zip(ins, fixed) if k is None]
    if not free or len(ins) > 5:
        return None
    ismask = [bool(n.mask) and n.mask >= W and n.mask % W == 0 for n in ins]
    zeros = [n.zeros if n.W == W else 0 for n in ins]
    imm = {id(n): consts[id(n)] for n in reads if n not in ins}
    py = lambda *x: evaluate(t, inside, {**imm, **{id(n): v for n, v in zip(ins, x)}}, W, _py(W))
    rnd = random.Random(seed)
    edge = [0, 1, M, M >> 1, (M >> 1) + 1, M - 1, 0x55555555 & M, 0x0f0f0f0f & M]
    pts = []
    for _ in range(300):
        x = []
        for k, m, z in zip(fixed, ismask, zeros):
            v = rnd.choice(edge) if rnd.random() < .25 else rnd.choice(x) if x and rnd.random() < .2 else rnd.getrandbits(W)
            x.append(k if k is not None else (rnd.choice((0, M)) if m else v & ~z & M))
        pts.append(tuple(x))
    spec = {'inputs': len(ins), 'width': W, 'py': py, 'domain': lambda: iter(pts)}
    every = [op for op in OPS if not (W == 64 and op in NO64)]
    near = [op for op in every if op in BITWISE or op in {n.op for n in inside} or op in ('add', 'sub')]
    vs = [z3.BitVec(f'i{k}', W) for k in range(len(ins))]
    old = evaluate(t, inside, {**{i: z3.BitVecVal(v, W) for i, v in imm.items()}, **{id(n): v for n, v in zip(ins, vs)}}, W, _z(W))
    kept = [n.kind == 'const' and n.no is None or n.last > t.pos for n in ins]
    have = {k for k in fixed if k is not None}

    def proved(prog):
        """True, or an input where it differs, or None when z3 gives up"""
        vals = list(vs)
        for op, i, j, c in prog:
            l, c = synth.third(op, c, W)
            kc = z3.BitVecVal(c & M, W)
            vals.append(synth.z_op(op, kc if i == -1 else vals[i], kc if j == -1 else vals[j], kc, W, d=None if l is None else kc if l == -1 else vals[l]))
        s = canary.Solver()
        s.set('timeout', 20000)
        for v, k, m, z in zip(vs, fixed, ismask, zeros):
            s.add(v == k if k is not None else z3.Or(v == 0, v == M) if m else v & z == 0)
        s.add(vals[-1] != old)
        r = s.check()
        return True if r == z3.unsat else None if r != z3.sat else tuple(s.model().eval(v, model_completion=True).as_long() for v in vs)
    price = lambda p: len(p) + len(new_constants(p, have, W)) + copies(p, len(ins), kept, W)
    refuted = True                                         # every length so far: then longer programs that only pad a shorter one can be left out
    for L in range(1, len(inside)):
        allowed = every if L < 3 else near
        for _ in range(6):                                 # a sampled domain: z3's counterexamples join it
            prog, proofs = synth.cegis(spec, allowed, W, L, L, seed, log=lambda *_: None, timeout_ms=timeout, refuted=refuted)
            if prog is None:
                refuted &= bool(proofs)                    # no proof: it ran out of time
                break
            r = proved(prog)
            if r is None:
                refuted = False
                break
            if r is not True:
                pts.insert(0, r)
                continue
            if price(prog) >= len(inside):                 # another program of this length may need no copy and no constant
                from . import core
                more, _ = core.unique('', spec, allowed, W, L, 60, seed, timeout)
                prog = next((p for p in sorted(more, key=price) if price(p) < len(inside) and proved(p) is True), None)
            if prog is not None:
                return prog, ins, new_constants(prog, have, W)
            refuted = False
            break
        else:
            refuted = False                                # still finding inputs where the candidates differ
    return None


def neon_text(prog, names, W, Q):
    """the program as NEON, in fresh registers r0, r1, ... (bsl, mla, sli and their kind overwrite their first register)"""
    arr = {(w, q): a for a, (w, q) in ARR.items()}
    names, out = list(names), []
    for n, (op, i, j, c) in enumerate(prog):
        l, c = synth.third(op, c, W)
        a = arr[8, Q] if op in BITWISE else arr[W, Q]
        g = lambda x: f'#{c & ((1 << W) - 1):#x}' if x == -1 else names[x]
        args = [g(i)]
        if op in synth.SHIFT_IMM:
            args.append(f'#{c & (W - 1)}')
        elif op not in synth.UNARY:
            args.append(g(j))
        if l is not None:
            args.append(g(l))
        if op in synth.SHIFT_TWO:
            args.append(f'#{c & (W - 1)}')
        out.append(f'{NAME[op]}.{a} r{n} = ' + ', '.join(args))
        names.append(f'r{n}')
    return out


def _key(t, inside, reads, W):
    num = {id(n): k for k, n in enumerate(inside)}
    r = {id(n): ('r', k) for k, n in enumerate(reads)}
    fact = tuple((lane_value(n, W) if n.kind == 'const' else None, n.kind == 'const' and n.no is None, n.mask >= W and n.mask % W == 0 and n.mask > 0,
                  n.zeros if n.W == W else 0, n.last > t.pos) for n in reads)
    return W, tuple((n.op, n.k, tuple(num.get(id(s), r.get(id(s))) for s in n.src)) for n in inside), fact


def depth(t, inside):
    table = O.latencies(['bsl', *{n.op for n in inside}], 'm2')
    go = lambda n: table[n.op] + max((go(s) for s in n.src if s in inside), default=0)
    return go(t)


def run(text, lo=None, hi=None, size=5, timeout=3000, log=print, returns=4, memo=None):
    """(hits, counts) over the text. returns: how many of v0-v3 a `ret` may hand back. memo: answers to share between files"""
    if lo is None and re.search(r'^\s*\.macro\b', text, re.M):
        raise SystemExit('santa window --neon: the file has .macro definitions, and their bodies are not code where they stand. '
                         'Assemble it and give the output of objdump -d (or pick macro-free --lines)')
    code = parse(text, lo, hi)
    bl, succ = blocks(code)
    out = live_out(code, bl, succ, returns)
    if lo is not None:                                     # a cut-out range: what follows is unknown
        out = [o if s and None not in s else set(range(32)) for o, s in zip(out, succ)]
    memo = {} if memo is None else memo
    hits, count = [], {'lane instructions': 0, 'groups': 0, 'distinct': 0}
    for n, (a, b) in enumerate(bl):
        nodes, after = graph(code, a, b, out[n], returns)
        for t in nodes:
            if t.kind != 'lane':
                continue
            count['lane instructions'] += 1
            inside, reads = cone(t, size)
            W = width(inside)
            if len(inside) < 2 or W is None:
                continue
            count['groups'] += 1
            key = _key(t, inside, reads, W)
            if key not in memo:
                count['distinct'] += 1
                memo[key] = shorter(t, inside, reads, W, timeout)
                memo[key] = memo[key] and (memo[key][0], [reads.index(x) for x in memo[key][1]], memo[key][2])
            if not memo[key]:
                continue
            prog, which, extra = memo[key]
            ins = [reads[k] for k in which]
            used = {x for op, i, j, c in prog for x in synth.reads(op, i, j, c, W)}
            held = {id(v): r for r, v in after[t.pos].items() if r != t.reg}
            held.update({id(v): r for r, v in (after[t.pos - 1] if t.pos else {}).items()})
            gone = [f'v{x.reg}' for k, x in enumerate(ins) if k in used and id(x) not in held]
            names = [f'v{held.get(id(x), x.reg)}' for x in ins]
            lat = synth.latency(prog, len(ins), O.latencies(['bsl', *{p[0] for p in prog}], 'm2'), None, W)
            moves = copies(prog, len(ins), [x.last > t.pos for x in ins], W)
            h = {'lines': sorted(x.no for x in inside), 'before': [x.text for x in sorted(inside, key=lambda x: x.no)],
                 'after': neon_text(prog, names, W, t.Q), 'result': f'v{t.reg}', 'width': W, 'instructions': [len(inside), len(prog) + len(extra) + moves],
                 'cycles': [depth(t, inside), lat], 'new_constants': sorted(extra), 'overwritten_inputs': gone,
                 'facts': [f'{nm} is {lane_value(x, W):#x}' if x.kind == 'const' and lane_value(x, W) is not None else f'{nm} is a compare mask'
                           if x.mask >= W and x.mask % W == 0 and x.mask else f'{nm} has bits {x.zeros:#x} zero'
                           for nm, x in zip(names, ins) if x.W and (x.kind == 'const' or x.mask or (x.zeros and x.W == W))],
                 'proof': 'z3, every input'}
            if lat > h['cycles'][0]:
                h['slower_chain'] = True
            hits.append(h)
            log(f'lines {", ".join(map(str, h["lines"]))}: {len(inside)} -> {h["instructions"][1]} instruction(s), {h["cycles"][0]} -> {lat} cycles, {h["result"]} at {W}-bit lanes  [proved, z3]')
            for x in h['before']:
                log(f'    - {x}')
            for x in h['after']:
                log(f'    + {x}')
            for x in ([f'{moves} register copy (counted): it overwrites a value still needed'] if moves else []) + \
                     ([f'needs {", ".join(f"{c:#x}" for c in sorted(extra))} in a register (counted)'] if extra else []) + \
                     ([f'{", ".join(gone)} overwritten by then: keep a copy or move the new code up'] if gone else []) + \
                     (['holds because ' + '; '.join(h['facts'])] if h['facts'] else []):
                log(f'      {x}')
    return hits, count


# ---------------------------------------------------------------- the model against the hardware

def check_model(n=2000, log=print):
    """every instruction of the model on random registers, on this machine: (checked, [(instruction, inputs, got, want)])"""
    if platform.machine() not in ('arm64', 'aarch64'):
        raise SystemExit('santa window --neon --check-model runs the instructions: it needs an AArch64 machine')
    cases = []
    for a, (W, Q) in ARR.items():
        for op in NAME:
            if op == 'popcnt' or W == 64 and op in NO64:
                continue
            if op in BITWISE and W != 8 or op in ('eor3', 'bcax') and not Q:
                continue
            mn = NAME[op]
            for k in ((1, W // 2, W - 1) if op in synth.SHIFT_IMM or op in synth.SHIFT_TWO else (0,)):
                regs = f'v3.{a}, v0.{a}' + ('' if op in synth.UNARY else f', v1.{a}') + (f', v2.{a}' if op in ('eor3', 'bcax') else '')
                if op in ('bsl', 'mla', 'mls', 'uaba'):
                    regs = f'v3.{a}, v1.{a}, v2.{a}'
                if op in synth.SHIFT_TWO:
                    regs = f'v3.{a}, v1.{a}'
                cases.append((op, W, Q, k, f'{mn} {regs}' + (f', #{k}' if k else ''), op in ('bsl', 'mla', 'mls', 'uaba', *synth.SHIFT_TWO)))
    # the decoder reads the same text back: it must say what was asked for
    for op, W, Q, k, text, acc in cases:
        d = decode(parse('\t' + text)[0])
        want = [3, 1, 2][:3 if op in synth.TERNARY else 2] if acc else [0, 1, 2][:1 if op in synth.UNARY else 3 if op in synth.TERNARY else 2]
        if d != ('lane', op, W, Q, 3, want, k):
            raise SystemExit(f'the decoder reads {text!r} as {d}')
    body = '\n'.join(f'  __asm__ volatile("ldp q0, q1, [%0]\\nldr q2, [%0, #32]\\nmov v3.16b, v0.16b\\n{t}\\nstr q3, [%1]\\n"::"r"(x),"r"(o + {2 * i}):"v0","v1","v2","v3","memory");'
                     for i, (*_, t, acc) in enumerate(cases))
    src = ('#include <stdint.h>\n#include <stdio.h>\nstatic uint64_t s=88172645463325252ull;static uint64_t r(void){s^=s<<13;s^=s>>7;s^=s<<17;return s;}\n'
           f'int main(void){{ static uint64_t o[{2 * len(cases)}]; for(int n=0;n<{n};n++){{ uint64_t x[6]; for(int i=0;i<6;i++) {{ x[i]=r(); if((r()&7)==0) x[i]=x[0]; if((r()&15)==0) x[i]=0; if((r()&15)==0) x[i]=~0ull; }}\n{body}\n'
           f'  fwrite(x,8,6,stdout); fwrite(o,8,{2 * len(cases)},stdout); }} return 0; }}\n')
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, 'm.c'), 'w').write(src)
        cc = [os.environ.get('CC', 'cc'), '-O1', '-w', '-o', os.path.join(d, 'm'), os.path.join(d, 'm.c')]
        r = subprocess.run(cc, capture_output=True, text=True)
        if r.returncode:
            r = subprocess.run(cc + ['-march=armv8.2-a+sha3'], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit('santa window --check-model: ' + r.stderr[:500])
        raw = subprocess.run([os.path.join(d, 'm')], capture_output=True, check=True).stdout
    step, bad, checked = 16 * (3 + len(cases)), [], 0
    for at in range(0, len(raw), step):
        reg = [int.from_bytes(raw[at + 16 * i:at + 16 * i + 16], 'little') for i in range(3 + len(cases))]
        for (op, W, Q, k, text, acc), got in zip(cases, reg[3:]):
            want = 0
            for sh in range(0, 128 if Q else 64, W):
                a, b, c = (reg[i] >> sh & ((1 << W) - 1) for i in range(3))
                want |= synth.py_op(op, a, b, k, W, c if op in synth.TERNARY else None) << sh
            checked += 1
            if got != want and len(bad) < 10:
                bad.append((text, [hex(x) for x in reg[:3]], hex(got), hex(want)))
    log(f'{len(cases)} instruction forms, {checked:,} results: {"all equal to the model" if not bad else "DIFFERENT"}')
    for x in bad:
        log(f'  {x}')
    return checked, bad


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='santa window --neon', description=__doc__.split('\n\n')[0])
    ap.add_argument('file', nargs='*')
    ap.add_argument('--lines', help='A:B, only these lines')
    ap.add_argument('--returns', type=int, default=4, choices=range(5), metavar='N', help='results a function may return in v0-v3 (default 4, the most the '
                    'calling convention allows; 0 when none returns a vector or float: then more values are free to change)')
    ap.add_argument('--max-size', type=int, default=5, help='instructions in a group (default 5)')
    ap.add_argument('--timeout', type=int, default=3000, help='ms per solver call')
    ap.add_argument('--json', help='write the hits here')
    ap.add_argument('--check-model', action='store_true', help='run every modelled instruction on this AArch64 machine')
    from . import par
    par.add_flag(ap)
    a = ap.parse_args(argv)
    par.use_flag(a)
    if a.check_model:
        return 1 if check_model()[1] else 0
    if not a.file:
        ap.error('give an assembly file')
    lo, hi = map(int, a.lines.split(':')) if a.lines else (None, None)
    memo, all_hits = {}, []
    for f in a.file:
        hits, count = run(open(f, errors='replace').read(), lo, hi, a.max_size, a.timeout, returns=a.returns, memo=memo)
        all_hits.append({'file': f, 'count': count, 'hits': hits})
        print(f'{f}: {count["lane instructions"]} lane instructions, {count["groups"]} groups ({count["distinct"]} new), {len(hits)} with a shorter form', flush=True)
        if a.json:
            with open(a.json, 'w') as fh:
                json.dump(all_hits, fh, indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
