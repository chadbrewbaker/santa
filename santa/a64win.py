"""santa window --arm: shorter code for the integer values in existing AArch64 assembly, in real instructions.
AI-assisted (Claude), human review required.

    python3 -m santa window FILE.s [--lines A:B] [--max-size 5] [--deep] [--seconds S] [--json OUT]
    python3 -m santa window --arm --check-model          (on an AArch64 machine: the model against the hardware)

FILE.s is compiler output or hand-written assembly (Apple or GNU syntax), or the text of `objdump -d`.

Each value a general register gets is looked at with the instructions that feed it, as long as nothing else needs their
results: the group that would disappear if the value were computed another way. Its instructions need not be next to each
other, and compares count through the flags. A C program (santa/a64win.c, whose text says which programs it tries) looks
for shorter code: a shifted operand, a bit field insert or a conditional select is one instruction, as on the chip, and a
constant costs its mov. Every hit is then lifted by santa/lift.py, like the old code, and z3 proves the two equal for all
inputs, on the bits that anything can observe.

Uses are counted over the whole function: registers live at the end of a block count as used, and calls and returns follow
the standard calling convention. Known facts are used, never assumed: constants, and bits known 0 after a byte load, a
W-register result, a shift or an and.

What a hit means: fewer instructions for the same value. It is a lead until it is timed: the new code may keep an input
alive longer (then said), and a loop limited by something else does not get faster.
"""
import argparse
import collections
import json
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
import time

from . import lift as L

M64, M32 = L.M64, L.M32
REG = re.compile(r'\b([xw])(\d+)\b')
ATOMIC = re.compile(r'^(ldx|ldax|stx|stlx|cas|swp|ldadd|ldclr|ldset|ldeor|ld[su]m|ld64|st64)')
ZEROS_LOADED = {'ldrb': 8, 'ldurb': 8, 'ldarb': 8, 'ldapurb': 8, 'ldaprb': 8, 'ldrh': 16, 'ldurh': 16, 'ldarh': 16, 'ldapurh': 16, 'ldaprh': 16}
FLAGS = 'flags'
# M2 latencies (santa/machines/floor_profiles.json): 1; 2 with a shifted or extended operand; 3 for a multiply; 7 to 9 for a division
SLOW = re.compile(r'^(mul|mneg|madd|msub|[us]mull|[us]maddl|[us]msubl|[us]mnegl|[us]mulh|crc32)')


def regs_in(text):
    return [int(n) for _, n in REG.findall(text)]


def modelled(ins):
    """(destination or None, [registers read], reads flags, sets flags) when santa lift knows the instruction, else None"""
    text = ins.mn + ' ' + ', '.join(ins.ops)
    if not ins.ops or ins.arr or '[' in text or re.search(r'\b[vqdshb]\d', text):
        return None
    if ins.mn in ('add', 'sub') and re.fullmatch(r'#(0x)?0', ins.ops[-1]):      # in objdump of a .o, an address the linker still fills in
        return None
    m = L.Machine(flags=True)
    m.flags = ('nzcv', L.V('n'), L.V('z'), L.V('c'), L.V('v'))
    before = m.flags
    try:
        m.step(ins.no, text)
    except (L.Unsupported, AssertionError, ValueError, IndexError, KeyError, TypeError, SyntaxError):
        return None
    reads = [int(r[1:]) for r in m.inputs]
    if any(r[1:] in ('p', 'sp') for r in m.inputs):
        return None
    sets = m.flags is not before
    d = None
    if ins.mn not in ('cmp', 'cmn', 'tst', 'ccmp', 'ccmn'):
        o = ins.ops[0]
        if re.fullmatch(r'[xw]\d+', o):
            d = int(o[1:])
        elif not (o in ('xzr', 'wzr') and sets):
            return None
    return d, reads, ins.mn in L.FLAG_USE, sets


def effects(ins, returns=8):
    """(read, written, True when written whole and not also read) over register numbers and FLAGS"""
    mn = ins.mn
    if mn in ('bl', 'blr', 'blraa', 'blrab') or mn.startswith('tlsdesc'):
        return set(range(19)) | set(regs_in(' '.join(ins.ops))), set(range(19)) | {30, FLAGS}, True
    if mn in ('ret', 'retaa', 'retab'):
        return {*range(returns), *range(19, 31)}, set(), True
    if mn in ('br', 'svc', 'braa', 'brab', 'eret'):
        return set(range(31)) | {FLAGS}, set(), True
    if mn in ('brk', 'udf', 'hlt'):                                  # nothing after it runs
        return set(), set(range(31)) | {FLAGS}, True
    d = modelled(ins)
    if d:
        return set(d[1]) | ({FLAGS} if d[2] else set()), ({d[0]} if d[0] is not None else set()) | ({FLAGS} if d[3] else set()), True
    ops = ' '.join(ins.ops)
    every = set(regs_in(ops))
    if mn.startswith('b.'):
        return {FLAGS}, set(), True
    if mn in ('cbz', 'cbnz', 'tbz', 'tbnz'):
        return every, set(), True
    if ATOMIC.match(mn):
        return every, every, False
    if '[' in ops:
        back = re.search(r'\[([^\]]*)\]!|\[([^\]]*)\]\s*,', ', '.join(ins.ops))          # the address register is written too: [x0, #8]! or [x0], #8
        base = set(regs_in(back.group(1) or back.group(2))) if back else set()
        if mn.startswith(('st', 'prf')):
            return every, base, False
        head = [o for o in ins.ops[:2 if mn.startswith(('ldp', 'ldnp')) else 1] if re.fullmatch(r'[xw]\d+', o)]
        w = {int(o[1:]) for o in head}
        rest = set(regs_in(' '.join(o for k, o in enumerate(ins.ops) if k >= len(head))))
        return rest, w | base, not base
    if mn in ('cfinv', 'axflag', 'xaflag', 'rmif', 'setf8', 'setf16'):
        return every | {FLAGS}, {FLAGS}, False
    fl = {FLAGS} if mn.startswith(('fcmp', 'fccmp')) else set()
    if mn.startswith(('fcsel', 'fccmp')):
        return every | {FLAGS}, fl, True
    first = ins.ops[0] if ins.ops else ''
    if mn in ('adrp', 'adr', 'mrs', 'fmov', 'umov', 'smov') or re.match(r'^(fcvt|fjcvt)', mn) or (mn in ('add', 'sub', 'mov', 'and') and re.fullmatch(r'[xw]\d+', first)):
        w = {int(first[1:])} if re.fullmatch(r'[xw]\d+', first) else set()
        return set(regs_in(' '.join(ins.ops[1:]))), w, True
    if re.match(r'^(v|q|d|s|h|b|\{)\d*', first) and not re.fullmatch(r'[xw]\d+', first) or not every:      # vectors, hints
        return every, fl, True
    return every | {FLAGS}, every | {FLAGS}, False                   # unknown: reads and may write everything it names


def live_out(code, bl, succ, returns=8):
    use, kill = [], []
    for a, b in bl:
        u, k = set(), set()
        for i in code[a:b]:
            r, w, whole = effects(i, returns)
            u |= r - k
            if whole:
                k |= w
        use.append(u)
        kill.append(k)
    everything = set(range(31)) | {FLAGS}
    live_in, out = [set() for _ in bl], [set() for _ in bl]
    changed = True
    while changed:
        changed = False
        for n in reversed(range(len(bl))):
            o = set().union(*(everything if s is None else live_in[s] for s in succ[n])) if succ[n] else set()
            i = use[n] | (o - kill[n])
            if o != out[n] or i != live_in[n]:
                out[n], live_in[n], changed = o, i, True
    return out


class Node:
    __slots__ = ('kind', 'no', 'pos', 'text', 'src', 'dst', 'uses', 'escapes', 'care', 'value', 'zeros', 'last', 'sets', 'other')

    def __init__(self, kind, **kw):
        self.kind, self.src, self.uses, self.escapes, self.care, self.value, self.zeros, self.last, self.pos = kind, {}, [], False, 0, None, 0, -1, -1
        self.no = self.text = self.dst = self.other = None
        self.sets = False
        for a, b in kw.items():
            setattr(self, a, b)


def apply(n, given, flags=None):
    """what instruction n computes from its sources: (register value or None, flags or None). given: register -> expression"""
    m = L.Machine(flags=True)
    m.regs = {f'x{r}': e for r, e in given.items()}
    m.flags = flags
    m.step(n.no, n.text)
    return m.regs.get(f'x{n.dst}') if n.dst is not None else None, m.flags


def _zeros(n):
    """bits of the value known to be 0, whatever the inputs"""
    if n.value is not None:
        return ~n.value & M64
    mn, ops = n.text.split(None, 1)[0], L.split_ops(n.text.split(None, 1)[1])
    z = M64 ^ M32 if ops[0][0] == 'w' else 0

    def of(t):
        if t in ('xzr', 'wzr'):
            return M64
        if t.startswith('#'):
            return ~L.imm(t) & M64
        s = n.src.get(int(t[1:]))
        return (s.zeros if s else 0) | (M64 ^ M32 if t[0] == 'w' else 0)
    if mn == 'cset':
        return M64 ^ 1
    if mn in ('mov', 'uxtw'):
        return z | of(ops[1])
    if mn == 'and' and len(ops) == 3:
        return z | of(ops[1]) | of(ops[2])
    if mn == 'bic' and len(ops) == 3:
        return z | of(ops[1])
    if mn in ('orr', 'eor') and len(ops) == 3:
        return z | of(ops[1]) & of(ops[2])
    if mn in ('uxtb', 'uxth'):
        return z | of(ops[1]) | M64 ^ (0xFF if mn == 'uxtb' else 0xFFFF)
    if mn in ('lsr', 'lsl') and ops[2].startswith('#'):
        k, s = L.imm(ops[2]), of(ops[1])
        return z | ((s >> k | M64 ^ M64 >> k) if mn == 'lsr' else (s << k | (1 << k) - 1) & M64)
    if mn in ('ubfx', 'ubfiz'):
        k, w, s = L.imm(ops[2]), L.imm(ops[3]), of(ops[1])
        return z | (s >> k | M64 ^ (1 << w) - 1 if mn == 'ubfx' else (((s | M64 ^ (1 << w) - 1) << k) | (1 << k) - 1) & M64)
    if mn in ('clz', 'cls'):
        return z | M64 ^ 127
    if mn in ('csel',):
        return z | of(ops[1]) & of(ops[2])
    return z


def _seen(ins, r):
    """the bits of register r that instruction ins can observe"""
    ops, mn = ins.ops, ins.mn
    text = ' '.join(ops)
    names = {a for a, n in REG.findall(text) if int(n) == r}
    if 'x' in names or not names:
        return M64
    if mn in ('strb', 'sturb', 'stlrb', 'strh', 'sturh', 'stlrh') and ops[0] == f'w{r}' and text.count(f'w{r}') == 1:
        return 0xFF if mn.endswith('b') else 0xFFFF
    if mn in ('tbz', 'tbnz'):
        return 1 << L.imm(ops[1] if ops[1].startswith('#') else '#' + ops[1])
    return M32


def graph(code, a, b, out, returns=8):
    env, nodes, after = {}, [], []

    def get(r):
        if r not in env:
            env[r] = Node('in', dst=r)
            nodes.append(env[r])
        return env[r]
    for pos, i in enumerate(code[a:b]):
        d = modelled(i)
        if d and i.mn == 'mov' and len(i.ops) == 2 and re.fullmatch(r'x\d+', i.ops[1]) and i.ops[0][0] == 'x':
            env[d[0]] = get(d[1][0])                                  # a copy is the same value
        elif d:
            dst, reads, uses_flags, sets = d
            n = Node('op', no=i.no, pos=pos, text=i.mn + ' ' + ', '.join(i.ops), dst=dst, sets=sets)
            for r in reads:
                n.src[r] = get(r)
            if uses_flags:
                n.src[FLAGS] = get(FLAGS)
            for r, s in n.src.items():
                s.uses.append(n)
                s.last = pos
                s.care |= M64 if r == FLAGS else _seen(i, r)
            nodes.append(n)
            if dst is not None:
                if FLAGS not in n.src and all(s.value is not None for s in n.src.values()):
                    n.value = L.evaluate(apply(n, {r: L.C(s.value) for r, s in n.src.items()})[0], {})
                n.zeros = _zeros(n)
                env[dst] = n
            if sets:
                f = n
                if dst is not None:                                   # subs: the flags are a second value of the same instruction
                    f = Node('flags', no=i.no, pos=pos, text=n.text, other=n, sets=True)
                    n.other = f
                    nodes.append(f)
                env[FLAGS] = f
        else:
            r, w, whole = effects(i, returns)
            for x in r:
                s = get(x)
                s.escapes, s.last = True, pos
                s.care |= M64 if x == FLAGS or i.mn in ('bl', 'blr', 'ret', 'br', 'svc') else _seen(i, x)
            for x in w:
                env[x] = Node('other', no=i.no, pos=pos, text=i.text, dst=x)
                nodes.append(env[x])
                if x != FLAGS and i.ops and f'w{x}' in i.ops[:2] and not ATOMIC.match(i.mn) and whole:
                    env[x].zeros = M64 ^ ((1 << ZEROS_LOADED.get(i.mn, 32)) - 1)
        after.append(dict(env))
    for r in out:
        s = get(r)
        s.escapes, s.last, s.care = True, 1 << 30, M64
    return nodes, after


def alone(n, inside):
    """nothing outside the group needs anything this instruction produces"""
    if n.kind != 'op' or n.escapes or any(u not in inside for u in n.uses):
        return False
    return n.other is None or not (n.other.escapes or n.other.uses)


def cones(t, size):
    """groups of growing size: t, and instructions that only the group needs"""
    inside, frontier = [t], list(t.src.values())
    while len(inside) < size:
        k = next((k for k, n in enumerate(frontier) if n not in inside and alone(n, inside)), None)
        if k is None:
            return
        n = frontier.pop(k)
        inside.append(n)
        frontier += n.src.values()
        yield sorted(inside, key=lambda n: n.pos)


def outside(inside):
    reads = []
    for n in inside:
        reads += [s for s in n.src.values() if s not in inside and s not in reads]
    return reads


def expression(t, inside, names):
    """the value of t over the values the group reads"""
    val, fl = {}, {}
    for n in inside:
        given = {r: val[id(s)] if id(s) in val else names[id(s)] for r, s in n.src.items() if r != FLAGS}
        val[id(n)], fl[id(n)] = apply(n, given, fl.get(id(n.src.get(FLAGS))))
    return L.simp(val[id(t)])


def engine():
    from . import qtrace
    return qtrace.built('a64win.c', ['-O3', '-w'] + ([] if platform.machine() in ('arm64', 'aarch64') else ['-march=native']))


def numbers(texts):
    """constants worth trying in the middle of a program: those of the old code, and widths, masks and shifts near them"""
    out = {1, 2, 3, 4, 8, 16, 24, 32, 48, 56, 63, 0xFF, 0xFFFF, M32, M64}
    for t in texts:
        for x in re.findall(r'#(-?(?:0x[0-9a-f]+|\d+))', t):
            v = int(x, 0)
            for c in (v, v + 1, v - 1, -v, ~v, 64 - v, 32 - v, 2 * v):
                if 0 <= c <= M64 or -4096 < c < 0:
                    out.add(c & M64)
    return sorted(x for x in out if x)


class Task:
    """one question: a value over at most 5 inputs, some of them constants, with the bits known 0 and the bits that matter"""

    def __init__(self, expr, k, care, fixed, zeros, constants, divides=False, flags_free=True):
        self.expr, self.k, self.care, self.fixed, self.zeros, self.constants, self.divides, self.flags_free = expr, k, care, fixed, zeros, constants, divides, flags_free

    def samples(self, count, seed=1):
        rnd = random.Random(seed)
        edge = [0, 1, 0x7F, 0x80, 0xFF, 0x7FFFFFFF, 0x80000000, M32, 1 << 63, M64, M64 >> 1]
        cs = self.constants
        pts = []
        for n in range(count):
            x = []
            for f, z in zip(self.fixed, self.zeros):
                if f is not None:
                    x.append(f)
                    continue
                p = rnd.random()
                v = rnd.getrandbits(64) if n < 2 or p < .4 else rnd.getrandbits(rnd.choice((4, 8, 16, 31, 32, 33))) if p < .6 else rnd.choice(edge) if p < .72 else \
                    (rnd.choice(cs) + rnd.randint(-1, 1)) & M64 if p < .85 or not x else rnd.choice(x) if p < .95 else rnd.choice(x) ^ 1 << rnd.randrange(64)
                x.append(v & ~z & M64)
            pts.append(x)
        return pts

    def prove(self, new, timeout):
        """True, a counterexample, or None when z3 gives up"""
        import z3
        from . import canary
        env = {f'v{i}': z3.BitVec(f'v{i}', 64) for i in range(self.k)}
        s = canary.Solver('QF_BV')
        s.set('timeout', timeout)
        for i, (f, z) in enumerate(zip(self.fixed, self.zeros)):
            v = env[f'v{i}']
            if f is not None:
                s.add(v == f)
            elif z:
                s.add(v & z == 0)
        s.add((L.to_z3(self.expr, env) ^ L.to_z3(new, env)) & self.care != 0)
        r = s.check()
        if r == z3.unsat:
            return True
        if r != z3.sat:
            return None
        m = s.model()
        return [m.eval(env[f'v{i}'], model_completion=True).as_long() for i in range(self.k)]


def target(s):
    """the number of the register an instruction writes"""
    return int(re.match(r'\S+\s+[xw](\d+)', s).group(1))


def program(line, k):
    """a program of the engine as (expression over v0 .. v(k-1), its instructions)"""
    m = L.Machine(flags=True)
    m.regs = {f'x{i}': L.V(f'v{i}') for i in range(k)}
    ins = line.split('; ')
    for n, s in enumerate(ins):
        m.step(n + 1, s)
    return L.simp(m.regs[f'x{target(ins[-1])}']), ins


def depth(ins):
    d = collections.defaultdict(int)
    for s in ins:
        mn, rest = s.split(None, 1)
        ops = L.split_ops(rest)
        reads = regs_in(' '.join(ops if mn in ('cmp', 'cmn', 'tst', 'ccmp', 'ccmn', 'bfi', 'bfxil', 'movk') else ops[1:]))
        lat = 7 if mn in ('udiv', 'sdiv') else 3 if SLOW.match(mn) else 2 if len(ops) > 3 and ' ' in ops[3] and not ops[3].endswith(' #0') and not mn.startswith(('c', 'extr')) else 1
        if mn == 'mov':
            lat = 0
        t = max([d[r] for r in reads] + ([d[FLAGS]] if mn in L.FLAG_USE else []) + [0]) + lat
        for x in ([FLAGS] if mn in L.FLAG_SET else []) + ([] if mn in ('cmp', 'cmn', 'tst', 'ccmp', 'ccmn') else [int(ops[0][1:])]):
            d[x] = t
    return max(d.values(), default=0)


def shortest(task, limit, kept, seconds=10, timeout=10000):
    """(the best program of at most `limit` instructions or None, [lengths searched to the end], lines z3 could not decide)"""
    pts, done, unknown = task.samples(24), set(), 0
    start, cs = 1, task.constants
    for _ in range(12):
        want = [L.evaluate(task.expr, {f'v{i}': x for i, x in enumerate(p)}) for p in pts]
        text = f'{task.k} {len(pts)} {task.care:x} {start} {limit} {seconds} {len(cs)} {int(task.flags_free)}\n' + ' '.join(f'{c:x}' for c in cs) + '\n' + \
            '\n'.join(' '.join(f'{x:x}' for x in [*p, w]) for p, w in zip(pts, want)) + '\n'
        r = subprocess.run([engine()], input=text, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f'a64win: exit {r.returncode}')
        good, again, length = [], [], None
        for line in r.stdout.split('\n'):
            m = re.match(r'(done|late) (\d+)', line)
            if m:
                length = int(m.group(2))
                if m.group(1) == 'done':
                    done.add(length)
                continue
            if not line or len(good) >= 40 or 'div ' in line and not task.divides:      # a division is slower than what it would replace
                continue
            expr, ins = program(line, task.k)
            if any((L.evaluate(expr, {f'v{i}': x for i, x in enumerate(p)}) ^ w) & task.care for p, w in zip(pts, want)):
                raise RuntimeError(f'the search and santa lift read "{line}" differently: please report it')
            if len(again) >= 6 or any((L.evaluate(expr, {f'v{i}': x for i, x in enumerate(p)}) ^ w) & task.care for p, w in again):
                continue                                             # an input already found refutes it too
            v = task.prove(expr, timeout)
            if v is True:
                good.append(ins)
            elif v is None:
                unknown += 1
                if unknown > 6 and not good:
                    break
            else:
                again.append((v, L.evaluate(task.expr, {f'v{i}': x for i, x in enumerate(v)})))
        if good:
            price = lambda ins: (len(ins) - sum(1 for s in ins if (c := re.match(r'mov x\d+, x(\d+)$', s)) and not (int(c.group(1)) < task.k and kept[int(c.group(1))])), depth(ins), sum(map(len, ins)))
            good.sort(key=price)
            if price(good[0])[0] <= limit:
                return (good[0], price(good[0])[0]), sorted(done), unknown
            return None, sorted(done), unknown
        if not again:
            return None, sorted(done), unknown
        if length and length > start:
            start = length
        pts = (pts[:2] + [v for v, _ in again] + pts[2:])[:48]
    return None, sorted(done), unknown


def familiar(s):
    """the usual name of an instruction that has one: csinc x0, xzr, xzr, hs is cset x0, lo"""
    mn, rest = s.split(None, 1)
    o = L.split_ops(rest)
    if mn in ('csinc', 'csinv', 'csneg') and o[1] == o[2] and not (mn == 'csneg' and o[1][1:] == 'zr'):
        c = L.CONDS[L.CONDS.index(o[3]) ^ 1]
        return f"{ {'csinc': 'cset', 'csinv': 'csetm'}[mn]} {o[0]}, {c}" if o[1][1:] == 'zr' else f"c{mn[2:]} {o[0]}, {o[1]}, {c}"
    if mn in ('sub', 'orn') and o[1] in ('xzr', 'wzr'):
        return ('neg ' if mn == 'sub' else 'mvn ') + ', '.join([o[0], *o[2:]])
    return s


def rename(ins, names, k, dst):
    """the program in the block's registers; results in between are called t0, t1, ..."""
    last = target(ins[-1])
    f = lambda m: m.group(1) + (names[int(m.group(2))] if int(m.group(2)) < k else str(dst) if int(m.group(2)) == last else f't{int(m.group(2)) - k}')
    out = [REG.sub(f, s.replace(' #0', '') if re.search(r', (lsl|[us]xt\w) #0$', s) and 'xt' in s else re.sub(r', lsl #0$', '', s)) for s in ins]
    return [familiar(s) for s in out if not (m := re.match(r'mov (x\w+), (x\w+)$', s)) or m.group(1) != m.group(2)]


def pattern(before, after, facts):
    """the same find in other registers, for counting"""
    names = {}
    f = lambda m: m.group(1) + names.setdefault(m.group(2), chr(97 + len(names) % 26) + str(len(names) // 26 or ''))
    return ' ; '.join(REG.sub(f, s) for s in before) + '  =>  ' + ' ; '.join(REG.sub(f, s) for s in after) + ('   when ' + REG.sub(f, facts) if facts else '')


class Found:
    """one value of the text, and the groups that compute it: [(instructions, values they read, key, kept)]"""
    __slots__ = ('t', 'groups', 'after')

    def __init__(self, t, groups, after):
        self.t, self.groups, self.after = t, groups, after


def questions(text, lo=None, hi=None, size=5, deep=False, returns=8, live=None):
    """([Found], counts): what to ask about the text. A key says everything the answer depends on, so equal keys are asked once."""
    from . import neonwin as N
    if lo is None and re.search(r'^\s*\.macro\b', text, re.M):
        raise SystemExit('santa window: the file has .macro definitions, and their bodies are not code where they stand. '
                         'Assemble it and give the output of objdump -d (or pick macro-free --lines)')
    text = re.sub(r'^"([^"\n]+)":', lambda m: re.sub(r'[^\w.$]', '_', m.group(1)) + ':', text, flags=re.M)      # Mach-O quotes symbols
    code = N.parse(text, lo, hi)
    count = collections.Counter({'instructions': len(code), 'values': 0, 'groups': 0})
    if not code:
        return [], count
    bl, succ = N.blocks(code)
    if lo is not None:                                               # what follows a cut-out range is unknown
        succ = [[None] if b == len(code) and code[b - 1].mn not in ('ret', 'br') else s for (a, b), s in zip(bl, succ)]
    out = live_out(code, bl, succ, returns)
    if live is not None:
        out = [set(live) if None in s else o for o, s in zip(out, succ)]
    asked = []
    for n, (a, b) in enumerate(bl):
        nodes, after = graph(code, a, b, out[n], returns)
        for t in reversed([x for x in nodes if x.kind == 'op' and x.dst is not None]):
            count['values'] += 1
            if t.other is not None and (t.other.uses or t.other.escapes) or not (t.uses or t.escapes):
                continue
            groups = []
            now = after[t.pos].get(FLAGS)
            later = [x for x in ([now] if now else [x for x in nodes if x.kind == 'in' and x.dst == FLAGS])
                     if x.last > t.pos or x.escapes]                 # flags somebody still reads: no compare may go here
            for inside in cones(t, size):
                reads = outside(inside)
                if any(s.dst == FLAGS or s.kind == 'flags' for s in reads) or len(reads) > 5 or all(s.value is not None for s in reads):
                    continue
                if any(FLAGS in x.src and x.src[FLAGS] not in inside for x in inside):
                    continue
                expr = expression(t, inside, {id(s): L.V(f'v{i}') for i, s in enumerate(reads)})
                kept = tuple(s.last > t.pos for s in reads)
                key = (expr, t.care, tuple(s.value for s in reads), tuple(s.zeros if s.value is None else 0 for s in reads), kept,
                       min(len(inside) - 1, 3 if deep else 2), tuple(numbers([x.text for x in inside])), any('div ' in x.text for x in inside),
                       all(x in inside for x in later))
                groups.append((inside, reads, key))
            count['groups'] += len(groups)
            if groups:
                asked.append(Found(t, groups, after))
    return asked, count


def answer(key, seconds=10, timeout=10000):
    """((program, instructions) or None, lengths searched to the end, candidates z3 could not decide)"""
    expr, care, fixed, zeros, kept, limit, cs, divides, flags_free = key
    return shortest(Task(expr, len(fixed), care, fixed, zeros, cs, divides, flags_free), limit, kept, seconds, timeout=timeout)


def _worker(x):
    k, key, seconds = x
    try:
        return k, answer(key, seconds)
    except Exception as e:                                           # one odd group must not stop a long run
        return k, (None, [], 0, f'{type(e).__name__}: {e}')


def solve(keys, memo, jobs=1, seconds=10, budget=None, log=None):
    """answers for the keys, in the order given, into memo; stops handing out new ones after `budget` seconds"""
    keys = [k for k in dict.fromkeys(keys) if k not in memo]
    end = time.monotonic() + budget if budget else None
    engine()                                                         # build it once, before the workers need it
    if jobs <= 1 or len(keys) < 4:
        for k in keys:
            if end and time.monotonic() > end:
                break
            memo[k] = answer(k, seconds)
        return
    import multiprocessing as mp
    with mp.get_context('fork' if sys.platform.startswith('linux') else 'spawn').Pool(jobs) as pool:
        def feed():
            for n, k in enumerate(keys):
                if end and time.monotonic() > end:
                    return
                gate.acquire()
                yield n, k, seconds
        import threading
        gate = threading.Semaphore(4 * jobs)                         # imap would otherwise take every key at once
        for done, (n, r) in enumerate(pool.imap_unordered(_worker, feed()), 1):
            gate.release()
            memo[keys[n]] = r
            if log and done % 500 == 0:
                log(f'  {done:,} of {len(keys):,} groups')


def finds(asked, memo, log=print):
    """the hits: for each value the group that saves most, and no instruction in two of them"""
    hits, taken = [], set()
    for f in asked:
        t, best = f.t, None
        if id(t) in taken:
            continue
        for inside, reads, key in f.groups:
            r = memo.get(key)
            if r and r[0] and not any(id(x) in taken for x in inside) and (best is None or len(inside) - r[0][1] > best[0]):
                best = len(inside) - r[0][1], inside, reads, r[0]
        if best is None:
            continue
        _, inside, reads, (ins, cost) = best
        taken |= {id(x) for x in inside}
        # an input is still in its register when only instructions of the group, which go away, have written that register since
        group = {id(x) for x in inside}
        written = lambda s: any(id(new) != id(old) and id(new) not in group for new, old in
                                ((f.after[p].get(s.dst), f.after[p - 1].get(s.dst)) for p in range(max(s.pos, 0) + 1, t.pos)) if new is not None and new is not s)
        copies = {id(v): r for r, v in (f.after[t.pos - 1] if t.pos else {}).items()}
        held = {id(s): s.dst if not written(s) else copies[id(s)] for s in reads if not written(s) or id(s) in copies}
        used = {r for r in regs_in(' '.join(ins)) if r < len(reads)}
        names = [str(held.get(id(s), s.dst)) for s in reads]
        gone = [f'x{s.dst}' for i, s in enumerate(reads) if i in used and id(s) not in held]
        new, before = rename(ins, names, len(reads), t.dst), [x.text for x in inside]
        facts = '; '.join(f'x{names[i]} is {s.value:#x}' if s.value is not None else f'x{names[i]} < {(M64 ^ s.zeros) + 1:#x}' if (M64 ^ s.zeros) & (M64 ^ s.zeros) + 1 == 0
                          else f'x{names[i]} has bits {s.zeros:#x} zero' for i, s in enumerate(reads) if i in used and (s.value is not None or s.zeros))
        h = {'lines': [x.no for x in inside], 'before': before, 'after': new, 'result': f'x{t.dst}', 'instructions': [len(inside), cost], 'cycles': [depth(before), depth(ins)],
             'care': f'{t.care:#x}', 'overwritten_inputs': gone, 'facts': facts, 'pattern': pattern(before, new, facts), 'proof': 'z3, every input'}
        hits.append(h)
        show(h, log)
    return hits


def run(text, lo=None, hi=None, size=5, deep=False, seconds=10, returns=8, memo=None, log=print, live=None):
    """(hits, counts) over one text"""
    memo = {} if memo is None else memo
    asked, count = questions(text, lo, hi, size, deep, returns, live)
    before = len(memo)
    solve([k for f in asked for _, _, k in f.groups], memo, 1, seconds)
    count['distinct'] = len(memo) - before
    return finds(asked, memo, log), count


def show(h, log):
    log(f'lines {", ".join(map(str, h["lines"]))}: {h["instructions"][0]} -> {h["instructions"][1]} instruction(s), {h["cycles"][0]} -> {h["cycles"][1]} cycles, {h["result"]}  [proved, z3]')
    for x in h['before']:
        log(f'    - {x}')
    for x in h['after']:
        log(f'    + {x}')
    if sum(1 for x in h['after']) > h['instructions'][1]:
        log('      the mov is not counted: its source is not needed afterwards, so the result can stay in that register')
    if h['overwritten_inputs']:
        log(f'      {", ".join(h["overwritten_inputs"])} overwritten by then: keep a copy or move the new code up')
    if h['facts']:
        log(f'      holds because {h["facts"]}')
    if int(h['care'], 16) != M64:
        log(f'      only the bits {h["care"]} of the result are used')


# ---------------------------------------------------------------- the model against the hardware

def forms():
    """every instruction form santa lift models, on registers 1, 2, 3 -> 0 (0 holds a value before)"""
    out = []
    for r, W in (('x', 64), ('w', 32)):
        d, a, b, c = (f'{r}{i}' for i in range(4))
        ks = sorted({0, 1, 7, W // 2, W - 1})
        out += [f'mov {d}, #0x1234', f'mov {d}, #-5', f'mov {d}, {a}', f'movz {d}, #0xabcd, lsl #16', f'movn {d}, #0x12', f'movn {d}, #0xabcd, lsl #16', f'movk {d}, #0xbeef', f'movk {d}, #0xbeef, lsl #16']
        for mn in ('add', 'sub', 'adds', 'subs'):
            out += [f'{mn} {d}, {a}, #0', f'{mn} {d}, {a}, #4095', f'{mn} {d}, {a}, #7, lsl #12']
            out += [f'{mn} {d}, {a}, {b}'] + [f'{mn} {d}, {a}, {b}, {s} #{k}' for s in ('lsl', 'lsr', 'asr') for k in ks]
            out += [f'{mn} {d}, {a}, w2, {e} #{k}' for e in ('uxtb', 'uxth', 'uxtw', 'sxtb', 'sxth', 'sxtw') for k in (0, 1, 4)]
        for mn in ('and', 'orr', 'eor', 'ands'):
            out += [f'{mn} {d}, {a}, #{m:#x}' for m in ((0xFF, 0x7FFFFFFE, 0x55555555) if W == 32 else (0xFF, 0x0F0F0F0F0F0F0F0F, 0x8000000000000001))]
        for mn in ('and', 'orr', 'eor', 'ands', 'bic', 'orn', 'eon', 'bics'):
            out += [f'{mn} {d}, {a}, {b}'] + [f'{mn} {d}, {a}, {b}, {s} #{k}' for s in ('lsl', 'lsr', 'asr', 'ror') for k in ks]
        for mn in ('cmp', 'cmn'):
            out += [f'{mn} {a}, #0', f'{mn} {a}, #4095', f'{mn} {a}, #1, lsl #12', f'{mn} {a}, {b}', f'{mn} {a}, {b}, lsl #3', f'{mn} {a}, {b}, asr #{W - 1}', f'{mn} {a}, w2, sxtb', f'{mn} {a}, w2, uxtw #2']
        out += [f'tst {a}, #0xff', f'tst {a}, {b}', f'tst {a}, {b}, ror #5']
        out += [f'{mn} {d}, {a}' + s for mn in ('mvn', 'neg', 'negs') for s in ('', ', lsl #3', f', asr #{W - 1}', ', lsr #1')] + [f'mvn {d}, {a}, ror #9']
        out += [f'{mn} {d}, {a}, {b}' for mn in ('adc', 'adcs', 'sbc', 'sbcs')] + [f'ngc {d}, {a}', f'ngcs {d}, {a}']
        for q in L.CONDS:
            out += [f'{mn} {d}, {a}, {b}, {q}' for mn in ('csel', 'csinc', 'csinv', 'csneg')] + [f'{mn} {d}, {a}, {q}' for mn in ('cinc', 'cinv', 'cneg')] + [f'cset {d}, {q}', f'csetm {d}, {q}']
            out += [f'ccmp {a}, {b}, #{CCMP % 16}, {q}' for CCMP in (0, 6, 9)] + [f'ccmp {a}, #7, #4, {q}', f'ccmn {a}, {b}, #3, {q}', f'ccmn {a}, #31, #8, {q}']
        out += [f'{mn} {d}, {a}, #{k}' for mn in ('lsl', 'lsr', 'asr', 'ror') for k in ks if k] + [f'{mn} {d}, {a}, {b}' for mn in ('lsl', 'lsr', 'asr', 'ror', 'lslv', 'rorv')]
        out += [f'extr {d}, {a}, {b}, #{k}' for k in ks]
        for mn in ('ubfx', 'sbfx', 'ubfiz', 'sbfiz', 'bfi', 'bfxil'):
            out += [f'{mn} {d}, {a}, #{l}, #{w}' for l, w in ((0, 1), (0, W - 1), (3, 5), (W // 2, W // 2), (W - 1, 1), (W - 9, 8))]
        out += [f'bfc {d}, #4, #9', f'sxtb {d}, w1', f'sxth {d}, w1', f'rbit {d}, {a}', f'rev {d}, {a}', f'rev16 {d}, {a}', f'clz {d}, {a}', f'cls {d}, {a}']
        out += [f'{mn} {d}, {a}, {b}' for mn in ('mul', 'mneg', 'udiv', 'sdiv')] + [f'{mn} {d}, {a}, {b}, {c}' for mn in ('madd', 'msub')]
    out += ['uxtb w0, w1', 'uxth w0, w1', 'sxtw x0, w1', 'rev32 x0, x1', 'umulh x0, x1, x2', 'smulh x0, x1, x2'] + [f'{u}mull x0, w1, w2' for u in 'us'] + [f'{u}mnegl x0, w1, w2' for u in 'us']
    out += [f'{u}m{o}l x0, w1, w2, x3' for u in 'us' for o in ('add', 'sub')] + [f'crc32{c}{s} w0, w1, {"x" if s == "x" else "w"}2' for c in ('', 'c') for s in 'bhwx']
    return out


def check_model(n=2000, log=print, seed=88172645463325252):
    """every form on random registers and flags, on this machine: (results compared, [(instruction, inputs, got, want)])"""
    if platform.machine() not in ('arm64', 'aarch64'):
        raise SystemExit('santa window --arm --check-model runs the instructions: it needs an AArch64 machine')
    fs = forms()
    funcs, table = [], []
    for i in range(0, len(fs), 100):                                 # small functions: one huge one takes the compiler minutes
        body = '\n'.join(f'  __asm__ volatile("ldp x0, x1, [%0]\\nldp x2, x3, [%0, #16]\\nldr x4, [%0, #32]\\nmsr nzcv, x4\\n{t}\\nmrs x4, nzcv\\nstp x0, x4, [%1]\\n"::"r"(x),"r"(o + {2 * j}):"x0","x1","x2","x3","x4","cc","memory");'
                         for j, t in enumerate(fs[i:i + 100], i))
        funcs.append(f'static void f{i}(uint64_t *x, uint64_t *o) {{\n{body}\n}}')
        table.append(f'f{i}(x, o);')
    src = ('#include <stdint.h>\n#include <stdio.h>\n' + f'static uint64_t s={seed}ull;static uint64_t r(void){{s^=s<<13;s^=s>>7;s^=s<<17;return s;}}\n' + '\n'.join(funcs) +
           f'\nint main(void){{ static uint64_t o[{2 * len(fs)}]; for(int n=0;n<{n};n++){{ uint64_t x[5]; for(int i=0;i<4;i++) {{ x[i]=r(); switch(r()&15) {{ case 0: x[i]=0; break; case 1: x[i]=~0ull; break; case 2: x[i]=x[i?i-1:0]; break; '
           'case 3: x[i]=1ull<<(r()&63); break; case 4: x[i]>>=r()&63; break; case 5: x[i]=(uint64_t)((int64_t)x[i]>>(r()&63)); break; case 6: x[i]=0x80000000ull; break; case 7: x[i]=r()&31; break; } } x[4]=(r()&15)<<28;\n'
           + '\n'.join(table) + f'\nfwrite(x,8,5,stdout); fwrite(o,8,{2 * len(fs)},stdout); }} return 0; }}\n')
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, 'm.c'), 'w').write(src)
        cc = [os.environ.get('CC', 'cc'), '-O1', '-w', '-o', os.path.join(d, 'm'), os.path.join(d, 'm.c')]
        r = subprocess.run(cc, capture_output=True, text=True)
        if r.returncode:
            r = subprocess.run(cc + ['-march=armv8.2-a+crc'], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit('santa window --arm --check-model: ' + r.stderr[:800])
        raw = subprocess.run([os.path.join(d, 'm')], capture_output=True, check=True).stdout
    env0 = {f'x{i}': L.V(f'x{i}') for i in range(4)}
    models = []
    for t in fs:
        m = L.Machine(flags=True)
        m.regs, m.flags = dict(env0), ('nzcv', *(L.V(k) for k in 'nzcv'))
        m.step(0, t)
        models.append((m.regs['x0'], L.nzcv(m.flags)))
    step, bad, checked = 8 * (5 + 2 * len(fs)), [], 0
    for at in range(0, len(raw), step):
        q = [int.from_bytes(raw[at + 8 * i:at + 8 * i + 8], 'little') for i in range(step // 8)]
        env = {**{f'x{i}': q[i] for i in range(4)}, **{k: q[4] >> s & 1 for k, s in zip('nzcv', (31, 30, 29, 28))}}
        for i, (t, (e, f)) in enumerate(zip(fs, models)):
            want = L.evaluate(e, env), sum(L.evaluate(x, env) << s for x, s in zip(f, (31, 30, 29, 28)))
            got = q[5 + 2 * i], q[6 + 2 * i] & 0xF0000000
            checked += 1
            if got != want and len(bad) < 20:
                bad.append((t, {k: hex(v) for k, v in env.items()}, tuple(map(hex, got)), tuple(map(hex, want))))
    log(f'{len(fs)} instruction forms, {checked:,} results and their flags: {"all equal to the model" if not bad else "DIFFERENT"}')
    for x in bad:
        log(f'  {x}')
    return checked, bad


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa window', description=__doc__.split('\n\n')[0])
    ap.add_argument('file', nargs='*')
    ap.add_argument('--lines', help='A:B, only these lines')
    ap.add_argument('--live', help='with --lines: the registers needed afterwards, such as x0,x3 (default: all)')
    ap.add_argument('--returns', type=int, default=8, choices=range(9), metavar='N', help='results a function may return in x0-x7 (default 8, the most the calling convention allows)')
    ap.add_argument('--max-size', type=int, default=5, help='instructions in a group (default 5)')
    ap.add_argument('--deep', action='store_true', help='also look for 3 instructions (slower; constants in the middle from a list)')
    ap.add_argument('--seconds', type=float, default=10, help='at most this long on one group and length (default 10)')
    from . import par
    par.add_flag(ap)
    ap.add_argument('--budget', type=float, metavar='S', help='start no new search after S seconds; the most frequent groups go first')
    ap.add_argument('--top', type=int, default=20, help='show the N most frequent finds at the end (default 20)')
    ap.add_argument('--quiet', action='store_true', help='only the summary')
    ap.add_argument('--json', help='write the hits here')
    ap.add_argument('--check-model', action='store_true', help='run every modelled instruction on this AArch64 machine')
    a = ap.parse_args(argv)
    par.use_flag(a)
    if a.check_model:
        return 1 if check_model()[1] else 0
    if not a.file:
        ap.error('give an assembly file')
    lo, hi = map(int, a.lines.split(':')) if a.lines else (None, None)
    live = {FLAGS if x == FLAGS else int(x.strip()[1:]) for x in a.live.split(',')} if a.live else None
    memo, everything, asked = {}, [], []
    for f in a.file:
        asked.append((f, *questions(open(f, errors='replace').read(), lo, hi, a.max_size, a.deep, a.returns, live)))
    often = collections.Counter(k for _, q, _ in asked for x in q for _, _, k in x.groups)
    if len(a.file) > 1:
        print(f'{len(a.file)} files, {sum(c["instructions"] for _, _, c in asked):,} instructions: {sum(often.values()):,} groups, {len(often):,} different', flush=True)
    solve([k for k, _ in often.most_common()], memo, par.jobs(), a.seconds, a.budget, print)
    for f, q, count in asked:
        hits = finds(q, memo, (lambda *_: None) if a.quiet else print)
        everything.append({'file': f, 'count': dict(count), 'hits': hits})
        if len(a.file) < 20 or hits:
            print(f'{f}: {count["values"]} values, {count["groups"]} groups, {len(hits)} with a shorter form', flush=True)
    late = sum(1 for k, r in memo.items() if not r[0] and k[5] not in r[1])
    undecided = sum(1 for r in memo.values() if not r[0] and r[2])
    print(f'{len(memo):,} of {len(often):,} different groups answered' + (f'; {late} stopped by --seconds' if late else '') + (f'; {undecided} with candidates z3 could not decide' if undecided else ''))
    for r in {r[3] for r in memo.values() if len(r) > 3}:
        print(f'  an error, please report it: {r}')
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(everything, fh, indent=1)
    c = collections.Counter(h['pattern'] for x in everything for h in x['hits'])
    if len(c) > 1:
        print(f'the {min(a.top, len(c))} most frequent of {len(c)}:')
        for p, k in c.most_common(a.top):
            print(f'{k:6}  {p}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
