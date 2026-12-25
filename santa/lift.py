"""AI-assisted (Claude), human review required.

santa lift: lift an AArch64 basic block from our own .S files into a function, and prove it equals a model.

The book's Lean theorems are about models of the kernels; the benchmarks run the .S files. This closes the
gap one basic block at a time, in the style of Myreen, Gordon and Slind's "decompilation into logic": read
the block's instructions from the source file, turn each into its effect on 64-bit registers, compose them
into one expression per output register, and then

  * evaluate it, and compare that with the real instructions on the M2 (`--hwgen` writes a harness that runs
    the block exactly as written; `--hwcompare` checks its output, on all inputs, not just the model's),
  * prove it equal to a model under the block's precondition with Z3 (bit-vectors, every input at once),
  * or, without Z3, test it on every structured input class plus random words (labelled "tested"),
  * and write it out for Lean: `--lean` gives the lifted expressions, `--lean-arm` the block as
    `Santa.Arm.Instr`s (whose meaning is defined in Lean) with one theorem per input class, proved by
    `santa_bv` with the kernel checking everything (standard axioms only).

The instruction set is AArch64's general-register arithmetic, on X and W registers (a W result zeroes the
top half): moves, add/sub with every operand form, logic, shifts and rotates (a register amount is taken mod
the width, as the hardware does), bit fields, multiplies and divides, bit and byte reversal, leading-zero
counts, crc32. With flags=True also compares, conditional selects and compares, and add/sub with carry; without
it an instruction that touches the flags stops the lift, because a caller that ignores the flags would be
wrong. `santa window --arm --check-model` runs every form on the machine it is on. A load `ldr xN, [...]`
becomes a fresh input `mem_xN`. Anything else (branches, stores) stops the lift with the line number: a block
is straight-line data flow.

    santa lift day7-digits            # Day 7's DIGITS macro (8-digit SWAR parse) against its model
    santa lift day7-key               # Day 7's first-name key extraction against its model
    santa lift FILE --macro NAME      # print the lifted expressions of any macro
    santa lift FILE --lines 118:126   # ... or of a line range
"""
import argparse
import os
import random
import re
import sys

M64 = (1 << 64) - 1
M32 = (1 << 32) - 1


class Unsupported(Exception):
    pass


# ---------------------------------------------------------------- expressions

def C(v):
    return ('const', v & M64)


def V(name):
    return ('var', name)


def simp(e, memo=None):
    """Constant folding only (keeps the expressions small and the Lean output readable)."""
    if e[0] in ('const', 'var'):
        return e
    memo = {} if memo is None else memo           # flags use a value several times: visit it once
    if id(e) not in memo:
        memo[id(e)] = _simp(e, memo)
    return memo[id(e)]


def _simp(e, memo):
    args = [simp(a, memo) for a in e[1:]]
    if all(a[0] == 'const' for a in args):
        return C(evaluate((e[0],) + tuple(args), {}))
    return (e[0],) + tuple(args)


def signed(x):
    return x - (1 << 64) if x >> 63 else x


def crc32(acc, val, size, poly):
    """crc32{b,h,w,x} (poly 0xEDB88320) and crc32c{b,h,w,x} (0x82F63B78): size bytes, lowest first"""
    x = (acc ^ val & ((1 << 8 * size) - 1)) & M64
    for _ in range(8 * size):
        x = x >> 1 ^ (poly if x & 1 else 0)
    return x & M32


def evaluate(e, env, memo=None):
    op = e[0]
    if op == 'const':
        return e[1]
    if op == 'var':
        return env[e[1]] & M64
    memo = {} if memo is None else memo
    if id(e) not in memo:
        memo[id(e)] = _value(op, [evaluate(x, env, memo) for x in e[1:]])
    return memo[id(e)]


def _value(op, a):
    if op == 'add':
        return (a[0] + a[1]) & M64
    if op == 'sub':
        return (a[0] - a[1]) & M64
    if op == 'mul':
        return (a[0] * a[1]) & M64
    if op == 'and':
        return a[0] & a[1]
    if op == 'or':
        return a[0] | a[1]
    if op == 'xor':
        return a[0] ^ a[1]
    if op == 'not':
        return ~a[0] & M64
    if op == 'shl':                      # amount already reduced by the instruction's semantics
        return (a[0] << a[1]) & M64 if a[1] < 64 else 0
    if op == 'lshr':
        return a[0] >> a[1] if a[1] < 64 else 0
    if op == 'ashr':
        x = a[0] - (1 << 64) if a[0] >> 63 else a[0]
        return (x >> min(a[1], 63)) & M64
    if op == 'rbit':
        return int(f'{a[0]:064b}'[::-1], 2)
    if op == 'clz':
        return 64 - a[0].bit_length()
    if op == 'rev':
        return int.from_bytes(a[0].to_bytes(8, 'little'), 'big')
    if op == 'eqz':
        return int(a[0] == 0)
    if op == 'ult':
        return int(a[0] < a[1])
    if op == 'ite':
        return a[1] if a[0] else a[2]
    if op == 'udiv':                     # a division by zero gives 0 on AArch64
        return a[0] // a[1] if a[1] else 0
    if op == 'sdiv':
        x, y = signed(a[0]), signed(a[1])
        q = abs(x) // abs(y) if y else 0
        return (-q if (x < 0) != (y < 0) else q) & M64
    if op == 'umulh':
        return a[0] * a[1] >> 64
    if op == 'smulh':
        return (signed(a[0]) * signed(a[1]) >> 64) & M64
    if op == 'crc32':
        return crc32(*a)
    raise ValueError(op)


def show(e):
    op = e[0]
    if op == 'const':
        return hex(e[1])
    if op == 'var':
        return e[1]
    sym = {'add': '+', 'sub': '-', 'mul': '*', 'and': '&', 'or': '|', 'xor': '^', 'shl': '<<', 'lshr': '>>'}
    if op in sym:
        return f'({show(e[1])} {sym[op]} {show(e[2])})'
    return f'{op}({", ".join(show(a) for a in e[1:])})'


# ---------------------------------------------------------------- parsing

def strip_comments(text):
    text = re.sub(r'/\*.*?\*/', lambda m: '\n' * m.group(0).count('\n'), text, flags=re.S)
    return [re.sub(r'//.*', '', ln) for ln in text.split('\n')]


def macro_lines(path, name):
    lines = strip_comments(open(path).read())
    out, on = [], False
    for i, ln in enumerate(lines, 1):
        s = ln.strip()
        if re.match(rf'\.macro\s+{re.escape(name)}\b', s):
            on = True
            continue
        if on and s.startswith('.endm'):
            return out
        if on:
            out.append((i, s))
    raise ValueError(f'macro {name} not found in {path}')


def range_lines(path, a, b):
    lines = strip_comments(open(path).read())
    return [(i, lines[i - 1].strip()) for i in range(a, b + 1)]


def split_ops(s):
    out, depth, cur = [], 0, ''
    for ch in s:
        if ch == '[':
            depth += 1
        elif ch == ']':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur.strip())
            cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def imm(tok):
    t = tok.strip()
    assert t.startswith('#'), tok
    t = t[1:].strip()
    m = re.fullmatch(r"'(.)'", t)
    if m:
        return ord(m.group(1))
    if not re.fullmatch(r'[0-9a-fA-FxX\s+\-*()<>]+', t):
        raise Unsupported(f'immediate {tok}')
    return eval(t, {'__builtins__': {}}, {})


# ---------------------------------------------------------------- semantics

EXTENDS = {f'{a}xt{b}' for a in 'us' for b in 'bhwx'}
FLAG_SET = {'cmp', 'cmn', 'tst', 'adds', 'subs', 'ands', 'bics', 'negs', 'adcs', 'sbcs', 'ngcs', 'ccmp', 'ccmn'}
FLAG_USE = {'adc', 'adcs', 'sbc', 'sbcs', 'ngc', 'ngcs', 'csel', 'csinc', 'csinv', 'csneg', 'cset', 'csetm', 'cinc', 'cinv', 'cneg', 'ccmp', 'ccmn'}


def sext(e, bits):
    """the low `bits` bits of e as a signed number, in 64 bits"""
    return e if bits == 64 else ('ashr', ('shl', e, C(64 - bits)), C(64 - bits))


def flip(e):
    return ('xor', e, C(1))


def flags_of(kind, a, b, w, carry=None):
    """What a compare leaves: ('sub' | 'add', a, b, width) for a - b or a + b; with a carry in, or of a logic
    result ('logic', r, None, width), or spelled out as ('nzcv', n, z, c, v). a, b are zero-extended to 64 bits."""
    if carry is None:
        return kind, a, b, w
    if kind == 'sub':                                      # a - b - !carry = a + ~b + carry
        b = ('xor', b, C(M32 if w == 32 else M64))
    m = C(M32 if w == 32 else M64)
    r = ('and', ('add', ('add', a, b), carry), m)
    if w == 32:
        c = ('lshr', ('add', ('add', a, b), carry), C(32))
    else:
        c = ('ite', carry, flip(('ult', a, r)), ('ult', r, a))
        c = simp(c)
    v = ('and', ('lshr', ('and', ('xor', a, r), ('xor', b, r)), C(w - 1)), C(1))
    return 'nzcv', ('lshr', r, C(w - 1)), ('eqz', r), c, v


def nzcv(f):
    """(n, z, c, v), each an expression that is 0 or 1"""
    if f[0] == 'nzcv':
        return f[1:]
    kind, a, b, w = f
    m = C(M32 if w == 32 else M64)
    if kind == 'logic':
        return ('lshr', a, C(w - 1)), ('eqz', a), C(0), C(0)
    if kind == 'add':
        return flags_of('add', a, b, w, C(0))[1:]
    r = ('and', ('sub', a, b), m)
    v = ('and', ('lshr', ('and', ('xor', a, b), ('xor', a, r)), C(w - 1)), C(1))
    return ('lshr', r, C(w - 1)), ('eqz', r), flip(('ult', a, b)), v


CONDS = ('eq', 'ne', 'hs', 'lo', 'mi', 'pl', 'vs', 'vc', 'hi', 'ls', 'ge', 'lt', 'gt', 'le')      # each odd one is the opposite of the one before
ALIAS = {'cs': 'hs', 'cc': 'lo'}


def condition(f, name):
    """an expression that is 1 when the condition holds, else 0"""
    name = ALIAS.get(name.lower(), name.lower())
    if name in ('al', 'nv'):
        return C(1)
    k = CONDS.index(name)
    if k & 1:
        return simp(flip(condition(f, CONDS[k - 1])))
    if f[0] == 'sub' and name in ('eq', 'hs', 'hi', 'ge', 'gt'):      # the readable forms
        _, a, b, w = f
        s = C(1 << (w - 1))
        if name in ('ge', 'gt'):
            a, b = ('xor', a, s), ('xor', b, s)
        return simp({'eq': lambda: ('eqz', ('xor', a, b)), 'hs': lambda: flip(('ult', a, b)), 'ge': lambda: flip(('ult', a, b)),
                     'hi': lambda: ('ult', b, a), 'gt': lambda: ('ult', b, a)}[name]())
    n, z, c, v = nzcv(f)
    ge = flip(('xor', n, v))
    return simp({'eq': z, 'hs': c, 'mi': n, 'vs': v, 'hi': ('and', c, flip(z)), 'ge': ge, 'gt': ('and', ge, flip(z))}[name])


class Machine:
    def __init__(self, init=None, flags=False):
        self.use_flags = flags   # False: an instruction that sets or reads the flags is refused
        self.flags = None        # what the last compare left (flags_of)
        self.regs = {}           # 'x5' -> expr
        self.inputs = []
        self.init = dict(init or {})

    def read(self, r):
        r = r.lower()
        if r in ('xzr', 'wzr'):
            return C(0)
        if not re.fullmatch(r'[xw]([12]?\d|30)', r):           # sp, sym@PAGEOFF, v0, ...
            raise Unsupported(f'operand {r}')
        n = 'x' + r[1:]
        if n not in self.regs:
            if n in self.init:
                self.regs[n] = C(self.init[n])
            else:
                self.regs[n] = V(n)
                self.inputs.append(n)
        e = self.regs[n]
        return simp(('and', e, C(M32))) if r[0] == 'w' else e

    def write(self, r, e):
        r = r.lower()
        if r in ('xzr', 'wzr'):
            return
        n = 'x' + r[1:]
        self.regs[n] = simp(('and', e, C(M32)) if r[0] == 'w' else e)

    def operand2(self, toks, w):
        """The flexible second operand: #imm, or a register with an optional shift."""
        t = toks[0]
        if t.startswith('#'):
            v = imm(t)
            if len(toks) > 1 and re.match(r'lsl\s+#', toks[1]):
                v <<= imm(toks[1].split(None, 1)[1])
            return C(v & (M32 if w else M64))
        e = self.read(t)
        if len(toks) > 1:
            kind, amt = (toks[1].split(None, 1) + ['#0'])[:2]
            k = imm(amt)
            e = self.extended(e, kind.lower(), k) if kind.lower() in EXTENDS else self.shifted(e, kind.lower(), k, w)
            if w:
                e = ('and', e, C(M32))
        return simp(e)

    @staticmethod
    def extended(e, kind, k):
        bits = {'b': 8, 'h': 16, 'w': 32, 'x': 64}[kind[3]]
        e = sext(e, bits) if kind[0] == 's' else ('and', e, C((1 << bits) - 1))
        return ('shl', e, C(k))

    @staticmethod
    def shifted(e, kind, k, w):
        """e (a W value is zero-extended) shifted by the expression or number k, below the width"""
        k = k if isinstance(k, tuple) else C(k)
        if kind == 'ror':
            width = 32 if w else 64
            back = ('and', ('sub', C(width), k), C(width - 1))
            return ('or', ('lshr', e, k), ('shl', e, back))
        if kind == 'asr' and w:
            e = sext(e, 32)
        return ({'lsl': 'shl', 'lsr': 'lshr', 'asr': 'ashr'}[kind], e, k)

    def flag_input(self, line_no, s):
        if not self.use_flags:
            raise Unsupported(f'line {line_no}: {s} (flags)')
        if self.flags is None:
            raise Unsupported(f'line {line_no}: {s} reads flags set before the block')
        return self.flags

    def step(self, line_no, s):
        if not s or s.endswith(':') and ' ' not in s:
            return
        s = re.sub(r'^\w+:\s*', '', s)            # a label before the instruction
        if not s:
            return
        parts = s.split(None, 1)
        mn = parts[0].lower()
        ops = split_ops(parts[1]) if len(parts) > 1 else []
        d = ops[0] if ops else ''
        w = d.lower().startswith('w')
        width = 32 if w else 64
        mask = M32 if w else M64
        R = self.read
        if mn == 'ldr' and d.lower().startswith('x'):
            for r in re.findall(r'\b[xw]\d+\b', ops[1]):     # the address registers are inputs too
                R(r)
            n = 'mem_' + d.lower()
            self.inputs.append(n)
            self.regs[d.lower()] = V(n)
            return
        if any(o.lower() in ('sp', 'wsp') for o in ops):
            raise Unsupported(f'line {line_no}: {s} (stack pointer)')
        flagged = mn in FLAG_SET or mn in FLAG_USE
        if flagged and not self.use_flags:
            raise Unsupported(f'line {line_no}: {s} (flags)')
        full = lambda e: ('and', e, C(M32)) if w else e

        def logic_flags(e):
            self.flags = ('logic', simp(full(e)), None, width)
        # ---- moves
        if mn == 'mov':
            src = self.operand2(ops[1:], w) if ops[1].startswith('#') else R(ops[1])
            return self.write(d, src)
        if mn in ('movz', 'movn'):
            v = self.operand2(ops[1:], w)
            return self.write(d, v if mn == 'movz' else ('not', v))
        if mn == 'movk':
            v = imm(ops[1])
            sh = imm(ops[2].split(None, 1)[1]) if len(ops) > 2 else 0
            keep = mask & ~(0xFFFF << sh)
            return self.write(d, ('or', ('and', R(d), C(keep)), C(v << sh)))
        if mn in ('mvn', 'neg', 'negs'):
            e = self.operand2(ops[1:], w)
            if mn == 'negs':
                self.flags = flags_of('sub', C(0), e, width)
            return self.write(d, ('not', e) if mn == 'mvn' else ('sub', C(0), e))
        # ---- add, sub and logic, and their compares
        if mn in ('cmp', 'cmn', 'tst'):
            a, b = R(ops[0]), self.operand2(ops[1:], w)
            if mn == 'tst':
                return logic_flags(('and', a, b))
            self.flags = flags_of('sub' if mn == 'cmp' else 'add', a, b, width)
            return
        base = mn[:-1] if mn in ('adds', 'subs', 'ands', 'bics') else mn
        if base in ('add', 'sub', 'and', 'orr', 'eor', 'bic', 'orn', 'eon'):
            a = R(ops[1])
            b = self.operand2(ops[2:], w)
            if base in ('bic', 'orn', 'eon'):
                e = ({'bic': 'and', 'orn': 'or', 'eon': 'xor'}[base], a, ('not', b))
            else:
                e = ({'add': 'add', 'sub': 'sub', 'and': 'and', 'orr': 'or', 'eor': 'xor'}[base], a, b)
            if base != mn:
                if base in ('add', 'sub'):
                    self.flags = flags_of(base, a, b, width)
                else:
                    logic_flags(e)
            return self.write(d, e)
        if mn in ('adc', 'adcs', 'sbc', 'sbcs', 'ngc', 'ngcs'):
            carry = nzcv(self.flag_input(line_no, s))[2]
            a, b = (C(0), R(ops[1])) if mn.startswith('ngc') else (R(ops[1]), R(ops[2]))
            kind = 'add' if mn.startswith('adc') else 'sub'
            if mn.endswith('s'):
                self.flags = flags_of(kind, a, b, width, carry)
            return self.write(d, ('add', ('add', a, b if kind == 'add' else ('not', b)), carry))
        # ---- conditional select and compare
        if mn in ('csel', 'csinc', 'csinv', 'csneg', 'cset', 'csetm', 'cinc', 'cinv', 'cneg'):
            f = self.flag_input(line_no, s)
            c = condition(f, ops[-1])
            if mn in ('cset', 'csetm'):
                return self.write(d, c if mn == 'cset' else ('sub', C(0), c))
            a, b = (R(ops[1]), R(ops[2])) if len(ops) == 4 else (R(ops[1]), R(ops[1]))
            if len(ops) == 3:                                             # cinc d, n, c: n + 1 when c holds
                c = simp(flip(c))
            other = {'inc': ('add', b, C(1)), 'inv': ('not', b), 'neg': ('sub', C(0), b)}.get(mn[-3:], b)
            return self.write(d, ('ite', c, a, other))
        if mn in ('ccmp', 'ccmn'):
            f = self.flag_input(line_no, s)
            a, b = R(ops[0]), self.operand2(ops[1:2], w)
            c, given = condition(f, ops[3]), imm(ops[2])
            new = nzcv(flags_of('sub' if mn == 'ccmp' else 'add', a, b, width))
            self.flags = ('nzcv', *(simp(('ite', c, x, C(given >> k & 1))) for x, k in zip(new, (3, 2, 1, 0))))
            return
        # ---- shifts, rotates and bit fields
        if mn in ('lsl', 'lsr', 'asr', 'ror', 'lslv', 'lsrv', 'asrv', 'rorv'):
            a = R(ops[1])
            k = C(imm(ops[2]) % width) if ops[2].startswith('#') else ('and', R(ops[2]), C(width - 1))      # taken mod the width
            return self.write(d, self.shifted(a, mn[:3], simp(k), w))
        if mn == 'extr':
            k = imm(ops[3])
            return self.write(d, ('or', ('lshr', R(ops[2]), C(k)), ('shl', R(ops[1]), C(width - k)) if k else C(0)))
        if mn in ('ubfx', 'ubfiz', 'sbfx', 'sbfiz', 'bfi', 'bfxil', 'bfc'):
            a = C(0) if mn == 'bfc' else R(ops[1])
            lsb, wid = imm(ops[-2]), imm(ops[-1])
            fm = (1 << wid) - 1
            if mn in ('ubfx', 'sbfx'):
                e = ('lshr', a, C(lsb))
                return self.write(d, ('and', e, C(fm)) if mn == 'ubfx' else sext(e, wid))
            if mn in ('ubfiz', 'sbfiz'):
                return self.write(d, ('shl', ('and', a, C(fm)) if mn == 'ubfiz' else sext(a, wid), C(lsb)))
            field = ('and', ('lshr', a, C(lsb)), C(fm)) if mn == 'bfxil' else ('shl', ('and', a, C(fm)), C(lsb))
            keep = mask & ~(fm if mn == 'bfxil' else fm << lsb)
            return self.write(d, ('or', ('and', R(d), C(keep)), field))
        if mn in ('sxtb', 'sxth', 'sxtw', 'uxtb', 'uxth', 'uxtw'):
            return self.write(d, self.extended(R(ops[1]), mn, 0))
        # ---- multiply and divide
        if mn in ('mul', 'mneg'):
            p = ('mul', R(ops[1]), R(ops[2]))
            return self.write(d, p if mn == 'mul' else ('sub', C(0), p))
        if mn in ('madd', 'msub'):
            p = ('mul', R(ops[1]), R(ops[2]))
            return self.write(d, ('add' if mn == 'madd' else 'sub', R(ops[3]), p))
        if mn in ('umull', 'smull', 'umaddl', 'smaddl', 'umsubl', 'smsubl', 'umnegl', 'smnegl'):
            a, b = (sext(R(o), 32) if mn[0] == 's' else R(o) for o in ops[1:3])
            p = ('mul', a, b)
            if 'neg' in mn:
                p = ('sub', C(0), p)
            elif mn[1:] != 'mull':
                p = ('add' if 'add' in mn else 'sub', R(ops[3]), p)
            return self.write(d, p)
        if mn in ('umulh', 'smulh', 'udiv', 'sdiv'):
            a, b = R(ops[1]), R(ops[2])
            if mn == 'sdiv' and w:
                a, b = sext(a, 32), sext(b, 32)
            return self.write(d, (mn, a, b))
        # ---- counting and reversing
        if mn in ('rbit', 'rev'):
            e = (mn, R(ops[1]))
            return self.write(d, ('lshr', e, C(32)) if w else e)
        if mn in ('rev16', 'rev32'):
            a = R(ops[1])
            e = ('or', ('lshr', ('and', a, C(0xFF00FF00FF00FF00)), C(8)), ('shl', ('and', a, C(0x00FF00FF00FF00FF)), C(8)))
            if mn == 'rev32':
                e = ('or', ('lshr', ('and', e, C(0xFFFF0000FFFF0000)), C(16)), ('shl', ('and', e, C(0x0000FFFF0000FFFF)), C(16)))
            return self.write(d, e)
        if mn in ('clz', 'cls'):
            a = R(ops[1])
            if mn == 'cls':                                    # the bits below the top one that repeat it
                a = sext(a, 32) if w else a
                return self.write(d, ('sub', ('clz', ('xor', a, ('ashr', a, C(1)))), C(33 if w else 1)))
            return self.write(d, ('sub', ('clz', a), C(32)) if w else ('clz', a))
        m = re.fullmatch(r'crc32(c?)([bhwx])', mn)
        if m:
            size, poly = {'b': 1, 'h': 2, 'w': 4, 'x': 8}[m.group(2)], 0x82F63B78 if m.group(1) else 0xEDB88320
            return self.write(d, ('crc32', R(ops[1]), R(ops[2]), C(size), C(poly)))
        raise Unsupported(f'line {line_no}: {s}')


def lift(lines, init=None, flags=False):
    """flags: also follow compares and what reads them (the caller must then care whether m.flags is needed later)"""
    m = Machine(init, flags)
    for no, s in lines:
        m.step(no, s)
    return m


# ---------------------------------------------------------------- to Z3 and to Lean

def to_z3(e, env, memo=None):
    import z3
    if e[0] == 'const':
        return z3.BitVecVal(e[1], 64)
    if e[0] == 'var':
        return env[e[1]]
    memo = {} if memo is None else memo
    if id(e) not in memo:
        memo[id(e)] = _z3_value(e, [to_z3(x, env, memo) for x in e[1:]])
    return memo[id(e)]


def _z3_value(e, a):
    import z3
    op = e[0]
    one = lambda c: z3.If(c, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    if op == 'eqz':
        return one(a[0] == 0)
    if op == 'ult':
        return one(z3.ULT(a[0], a[1]))
    if op == 'ite':
        return z3.If(a[0] != 0, a[1], a[2])
    if op in ('udiv', 'sdiv'):
        return z3.If(a[1] == 0, z3.BitVecVal(0, 64), z3.UDiv(a[0], a[1]) if op == 'udiv' else a[0] / a[1])
    if op in ('umulh', 'smulh'):
        wide = z3.ZeroExt if op == 'umulh' else z3.SignExt
        return z3.Extract(127, 64, wide(64, a[0]) * wide(64, a[1]))
    if op == 'rev':
        return z3.Concat(*[z3.Extract(8 * i + 7, 8 * i, a[0]) for i in range(8)])
    if op == 'crc32':
        size, poly = e[3][1], e[4][1]
        x = a[0] ^ a[1] & z3.BitVecVal((1 << 8 * size) - 1, 64)
        for _ in range(8 * size):
            x = z3.LShR(x, 1) ^ z3.If(z3.Extract(0, 0, x) == 1, z3.BitVecVal(poly, 64), z3.BitVecVal(0, 64))
        return x & z3.BitVecVal(M32, 64)
    if op == 'add':
        return a[0] + a[1]
    if op == 'sub':
        return a[0] - a[1]
    if op == 'mul':
        return a[0] * a[1]
    if op == 'and':
        return a[0] & a[1]
    if op == 'or':
        return a[0] | a[1]
    if op == 'xor':
        return a[0] ^ a[1]
    if op == 'not':
        return ~a[0]
    if op == 'shl':
        return a[0] << a[1]
    if op == 'lshr':
        return z3.LShR(a[0], a[1])
    if op == 'ashr':
        return a[0] >> a[1]
    if op == 'rbit':
        return z3.Concat(*[z3.Extract(i, i, a[0]) for i in range(64)])
    if op == 'clz':
        x = a[0]
        r = z3.BitVecVal(64, 64)
        for i in range(64):                         # highest set bit wins: scan from bit 0 up
            r = z3.If(z3.Extract(i, i, x) == 1, z3.BitVecVal(63 - i, 64), r)
        return r
    raise ValueError(op)


def to_lean(e):
    op = e[0]
    if op == 'const':
        return f'(0x{e[1]:X}#64)'
    if op == 'var':
        return e[1]
    a = [to_lean(x) for x in e[1:]]
    sym = {'add': '+', 'sub': '-', 'mul': '*', 'and': '&&&', 'or': '|||', 'xor': '^^^', 'shl': '<<<',
           'lshr': '>>>'}
    if op in sym:
        return f'({a[0]} {sym[op]} {a[1]})'
    if op == 'not':
        return f'(~~~{a[0]})'
    if op == 'ashr':
        return f'({a[0]}.sshiftRight\' {a[1]})'
    if op == 'rbit':
        return f'({a[0]}.reverse)'
    if op == 'clz':
        return f'({a[0]}.clz)'
    if op == 'eqz':
        return f'(if {a[0]} = 0#64 then 1#64 else 0#64)'
    if op == 'ult':
        return f'(if {a[0]} < {a[1]} then 1#64 else 0#64)'
    if op == 'ite':
        return f'(if {a[0]} = 0#64 then {a[2]} else {a[1]})'
    if op == 'udiv':                                       # BitVec division by 0 is 0 in Lean, as on AArch64
        return f'({a[0]} / {a[1]})'
    if op == 'sdiv':
        return f'({a[0]}.sdiv {a[1]})'
    if op in ('umulh', 'smulh'):
        wide = 'setWidth' if op == 'umulh' else 'signExtend'
        return f'(({a[0]}.{wide} 128 * {a[1]}.{wide} 128).extractLsb\' 64 64)'
    if op == 'rev':
        return '(' + ' ++ '.join(f'{a[0]}.extractLsb\' {8 * i} 8' for i in range(8)) + ')'
    raise ValueError(op)


# ---------------------------------------------------------------- presets: blocks of Day 7, with their models

AOL = os.environ.get('AOL', os.path.join(os.path.dirname(__file__), '..', '..', 'advent_of_lean'))
DAY7 = os.path.join(AOL, '07', 'asm', 'day07_aarch64.S')
DAY7_INIT = {'x9': 0x4040404040404040, 'x10': 0x3030303030303030, 'x11': 0xF0F0F0F0F0F0F0F0,
             'x12': 0x000000FF000000FF, 'x13': 0x000F424000000064, 'x14': 0x0000271000000001,
             'x17': M64}


def digits_model(word, x5):
    """Day 7's number at x5: the bytes before the first one whose high nibble differs from 3 (at most 8) are
    decimal digits. Returns (value, x5 + len), or None outside the precondition (len >= 1, digits 0-9)."""
    bs = word.to_bytes(8, 'little')
    n = 0
    while n < 8 and (bs[n] ^ 0x30) & 0xF0 == 0:
        n += 1
    if n == 0 or any(b > 0x39 for b in bs[:n]):
        return None
    return int(bs[:n].decode()), (x5 + n) & M64


def key_model(word, L):
    """Day 7's first name: letters have bit 6 set; the name is the bytes before the first byte without it.
    Returns (key = the name's bytes, q = L + length, 32 bits), or None if every byte has bit 6 (no end)."""
    bs = word.to_bytes(8, 'little')
    n = next((i for i, b in enumerate(bs) if not b & 0x40), None)
    if n is None:
        return None
    return word & ((1 << (8 * n)) - 1), (L + n) & M32


PRESETS = {
    'day7-digits': dict(src=lambda: macro_lines(DAY7, 'DIGITS'), outs=('x7', 'x5'),
                        model=lambda env: digits_model(env['mem_x7'], env['x5']),
                        doc="DIGITS: Day 7's eight-digit SWAR parse (ldr, eor, and, rbit, clz, shifts, mul, madd)"),
    'day7-key': dict(src=lambda: [(n, s) for n, s in range_lines(DAY7, 118, 126)
                                  if not s.startswith('str')], outs=('x6', 'x7'),
                     model=lambda env: key_model(env['mem_x6'], env['x1']),
                     doc="pass 1: the first name's key and its end (bic, rbit, clz, and, lsl, bic, add)"),
}


def digits_cases():
    """Every length 1..8, each with digits and terminators chosen over all classes, plus the edges."""
    rnd = random.Random(7)
    terms = [b for b in range(256) if (b ^ 0x30) & 0xF0]
    for n in range(1, 9):
        for _ in range(4000):
            ds = [0x30 + rnd.randrange(10) for _ in range(n)]
            rest = [rnd.choice(terms)] + [rnd.randrange(256) for _ in range(7 - n)] if n < 8 else []
            yield int.from_bytes(bytes(ds + rest), 'little')
        yield int.from_bytes(bytes([0x39] * n + [0x0A] * (8 - n)), 'little')
        yield int.from_bytes(bytes([0x30] * n + [0x2C] * (8 - n)), 'little')


def key_cases():
    rnd = random.Random(8)
    for n in range(8):
        for _ in range(4000):
            name = [0x40 | rnd.randrange(64) for _ in range(n)]
            end = rnd.randrange(256) & ~0x40
            rest = [rnd.randrange(256) for _ in range(7 - n)]
            yield int.from_bytes(bytes(name + [end] + rest), 'little')


def check_preset(name, use_z3=None):
    """Returns (ok, evidence, message)."""
    P = PRESETS[name]
    m = lift(P['src'](), DAY7_INIT)
    outs = [m.regs[o] for o in P['outs']]
    if use_z3 is None:
        try:
            import z3  # noqa: F401
            use_z3 = True
        except ImportError:
            use_z3 = False
    if use_z3:
        return _z3_check(name, m, outs)
    cases = digits_cases() if name == 'day7-digits' else key_cases()
    rnd = random.Random(1)
    n = 0
    for wd in cases:
        env = {v: rnd.getrandbits(64) for v in m.inputs}
        env['mem_x7' if name == 'day7-digits' else 'mem_x6'] = wd
        want = P['model'](env)
        if want is None:
            continue
        got = tuple(evaluate(e, env) for e in outs)
        n += 1
        if got != tuple(want):
            return False, 'tested', f'{name}: word {wd:#018x}: lifted {got}, model {want}'
    return True, 'tested', f'{name}: lifted block equals the model on {n} inputs (every length, all byte classes)'


def _z3_check(name, m, outs):
    import z3
    env = {v: z3.BitVec(v, 64) for v in m.inputs}
    zo = [to_z3(e, env) for e in outs]
    s = z3.Solver()
    if name == 'day7-digits':
        W, x5 = env['mem_x7'], env['x5']
        byte = [z3.Extract(8 * i + 7, 8 * i, W) for i in range(8)]
        for n in range(1, 9):
            s.push()
            for i in range(n):
                s.add(z3.UGE(byte[i], 0x30), z3.ULE(byte[i], 0x39))
            if n < 8:
                s.add((byte[n] ^ 0x30) & 0xF0 != 0)
            val = z3.BitVecVal(0, 64)
            for i in range(n):
                val = val * 10 + z3.ZeroExt(56, byte[i] - 0x30)
            s.add(z3.Or(zo[0] != val, zo[1] != x5 + n))
            if s.check() != z3.unsat:
                return False, 'proved', f'{name}: length {n}: counterexample {s.model()}'
            s.pop()
        return True, 'proved (Z3)', f'{name}: equals the model for every word and pointer, lengths 1..8'
    if name == 'day7-key':
        W, L = env['mem_x6'], env['x1']
        byte = [z3.Extract(8 * i + 7, 8 * i, W) for i in range(8)]
        for n in range(8):
            s.push()
            for i in range(n):
                s.add(z3.Extract(6, 6, byte[i]) == 1)
            s.add(z3.Extract(6, 6, byte[n]) == 0)
            key = W & z3.BitVecVal((1 << (8 * n)) - 1, 64)
            q = (L + n) & z3.BitVecVal(M32, 64)
            s.add(z3.Or(zo[0] != key, zo[1] != q))
            if s.check() != z3.unsat:
                return False, 'proved', f'{name}: length {n}: counterexample {s.model()}'
            s.pop()
        return True, 'proved (Z3)', f'{name}: equals the model for every word and line offset, lengths 0..7'
    raise ValueError(name)


def lean_text(name):
    P = PRESETS[name]
    m = lift(P['src'](), DAY7_INIT)
    args = ' '.join(f'({v} : BitVec 64)' for v in m.inputs)
    outs = ', '.join(to_lean(m.regs[o]) for o in P['outs'])
    return (f'/-- {P["doc"]}, lifted by `santa lift {name}` from {os.path.basename(DAY7)}. -/\n'
            f'def {name.replace("-", "_")} {args} : {" × ".join(["BitVec 64"] * len(P["outs"]))} :=\n'
            f'  ({outs})\n')


HW_SETUP = {   # how the harness sets each input register: a C expression in B (buffer address), W, L
    'day7-digits': {'x5': 'B'},
    'day7-key': {'x19': 'B - L', 'x1': 'L'},
}
MEM = {'day7-digits': 'mem_x7', 'day7-key': 'mem_x6'}


def _movimm(reg, v):
    out = [f'    movz {reg}, #{v & 0xFFFF:#x}']
    for k in (16, 32, 48):
        if (v >> k) & 0xFFFF:
            out.append(f'    movk {reg}, #{(v >> k) & 0xFFFF:#x}, lsl #{k}')
    return out


def hw_files(name):
    """(assembly, C) for running the real block on the M2: `_santa_blk(io)` reads the input registers from
    io[0..], runs the block exactly as written in the .S file, and stores the outputs after them."""
    P = PRESETS[name]
    lines = [s for _, s in P['src']() if s]
    m = lift(P['src'](), DAY7_INIT)
    regs = [v for v in m.inputs if not v.startswith('mem_')]
    asm = ['.text', '.globl _santa_blk', '.p2align 2', '_santa_blk:',
           '    stp x29, x30, [sp, #-112]!', '    stp x19, x20, [sp, #16]', '    stp x21, x22, [sp, #32]',
           '    stp x23, x24, [sp, #48]', '    stp x25, x26, [sp, #64]', '    stp x27, x28, [sp, #80]',
           '    str x0, [sp, #96]', '    mov x29, x0']
    for r, v in DAY7_INIT.items():
        asm += _movimm(r, v)
    for i, r in enumerate(regs):
        asm.append(f'    ldr {r}, [x29, #{8 * i}]')
    asm += ['    ' + s for s in lines]
    asm.append('    ldr x29, [sp, #96]')
    for i, o in enumerate(P['outs']):
        asm.append(f'    str {o}, [x29, #{8 * (len(regs) + i)}]')
    asm += ['    ldp x19, x20, [sp, #16]', '    ldp x21, x22, [sp, #32]', '    ldp x23, x24, [sp, #48]',
            '    ldp x25, x26, [sp, #64]', '    ldp x27, x28, [sp, #80]', '    ldp x29, x30, [sp], #112', '    ret', '']
    setup = HW_SETUP[name]
    n = len(regs) + len(P['outs'])
    c = ['#include <stdio.h>', '#include <stdint.h>', '#include <inttypes.h>',
         'void santa_blk(uint64_t *io);', 'int main(void) {',
         '  static uint64_t buf[4]; uint64_t W, L;',
         '  while (scanf("%" SCNx64 " %" SCNx64, &W, &L) == 2) {',
         f'    uint64_t io[{n}] = {{0}}, B = (uint64_t)&buf[1]; buf[1] = W;']
    for i, r in enumerate(regs):
        c.append(f'    io[{i}] = {setup.get(r, "0x5a5a5a5a5a5a5a5aULL ^ W")};')
    c.append('    santa_blk(io);')
    c.append('    printf("%016" PRIx64, W);')
    c.append(f'    for (int i = 0; i < {n}; i++) printf(" %016" PRIx64, io[i]);')
    c += ['    printf("\\n");', '  }', '  return 0;', '}', '']
    return '\n'.join(asm), '\n'.join(c), regs


def hw_cases(name, count=20000):
    rnd = random.Random(11)
    gen = digits_cases() if name == 'day7-digits' else key_cases()
    out = []
    for wd in gen:
        out.append(f'{wd:x} {rnd.randrange(1 << 20):x}')
        if len(out) >= count:
            break
    for _ in range(2000):                    # and arbitrary words, outside any precondition
        out.append(f'{rnd.getrandbits(64):x} {rnd.randrange(1 << 20):x}')
    return '\n'.join(out) + '\n'


def hw_compare(name, text):
    """Lifted expressions against the hardware's outputs, on every line (all inputs, not just the
    precondition's: the lifter claims the instructions' meaning, the model is a separate claim)."""
    P = PRESETS[name]
    m = lift(P['src'](), DAY7_INIT)
    regs = [v for v in m.inputs if not v.startswith('mem_')]
    outs = [m.regs[o] for o in P['outs']]
    n = 0
    for ln in text.split('\n'):
        f = ln.split()
        if not f:
            continue
        vals = [int(x, 16) for x in f]
        env = dict(zip(regs, vals[1:1 + len(regs)]))
        env[MEM[name]] = vals[0]
        got = vals[1 + len(regs):]
        want = [evaluate(e, env) for e in outs]
        if got != want:
            return False, f'{name}: inputs {env}: hardware {[hex(x) for x in got]}, lifted {[hex(x) for x in want]}'
        n += 1
    return n > 0, f'{name}: lifted block equals the M2 on {n} inputs'


# ---------------------------------------------------------------- to Santa.Arm instructions (Lean)

def _reg(r):
    r = r.lower()
    return 31 if r in ('xzr', 'wzr') else int(r[1:])


def arm_instr(s):
    """One line of assembly as a `Santa.Arm.Instr` term, or None for a load (its result is a block input).
    The meaning of the instruction is not decided here: only which constructor the text names."""
    s = re.sub(r'^\w+:\s*', '', s).strip()
    if not s:
        return None
    mn, rest = (s.split(None, 1) + [''])[:2]
    mn = mn.lower()
    ops = split_ops(rest)
    if mn == 'ldr':
        return None
    sf = 'true' if ops[0].lower().startswith('x') else 'false'
    d = _reg(ops[0])

    def sh(toks):
        if len(toks) < 2:
            return '.lsl 0'
        kind, amt = toks[1].split(None, 1)
        return f'.{kind.lower()} {imm(amt)}'
    if mn in ('add', 'sub', 'and', 'orr', 'eor', 'bic'):
        n = _reg(ops[1])
        if ops[2].startswith('#'):
            if mn == 'bic':
                raise Unsupported(s)
            v = imm(ops[2])
            if len(ops) > 3:
                v <<= imm(ops[3].split(None, 1)[1])
            return f'.{mn}i {sf} {d} {n} {v & M64:#x}'
        return f'.{"and" if mn == "and" else mn} {sf} {d} {n} {_reg(ops[2])} {sh(ops[2:])}'
    if mn in ('lsl', 'lsr'):
        if ops[2].startswith('#'):
            return f'.{mn}i {sf} {d} {_reg(ops[1])} {imm(ops[2])}'
        return f'.{mn}v {sf} {d} {_reg(ops[1])} {_reg(ops[2])}'
    if mn == 'mov':
        if ops[1].startswith('#'):
            return f'.movi {sf} {d} {imm(ops[1]) & M64:#x}'
        return f'.mov {sf} {d} {_reg(ops[1])}'
    if mn == 'movz':
        v = imm(ops[1]) << (imm(ops[2].split(None, 1)[1]) if len(ops) > 2 else 0)
        return f'.movi {sf} {d} {v:#x}'
    if mn == 'movk':
        return f'.movk {d} {imm(ops[1]):#x} {imm(ops[2].split(None, 1)[1]) if len(ops) > 2 else 0}'
    if mn == 'mul':
        return f'.mul {sf} {d} {_reg(ops[1])} {_reg(ops[2])}'
    if mn in ('madd', 'msub'):
        return f'.{mn} {sf} {d} {_reg(ops[1])} {_reg(ops[2])} {_reg(ops[3])}'
    if mn == 'ubfx':
        return f'.ubfx {sf} {d} {_reg(ops[1])} {imm(ops[2])} {imm(ops[3])}'
    if mn in ('rbit', 'clz'):
        return f'.{mn} {d} {_reg(ops[1])}'
    raise Unsupported(s)


ARM_CASES = {
    # inputs: register -> Lean name; constants come from DAY7_INIT
    'day7-key': dict(ins={1: 'x1', 6: 'mem'}),
    'day7-digits': dict(ins={5: 'x5', 7: 'mem'}),
}


def lean_arm(name):
    """A Lean file: the block as `Santa.Arm.Instr`s, and one theorem per input class proved by `santa_bv`."""
    P = PRESETS[name]
    lines = [s for _, s in P['src']()]
    instrs = [i for i in (arm_instr(s) for s in lines) if i]
    ins = ARM_CASES[name]['ins']
    ident = name.replace('-', '_')
    out = ['import Santa.Arm', 'import Santa.BlastTactic', '', 'set_option maxHeartbeats 0',
           'set_option Elab.async false', '', 'open Santa.Arm', '',
           f'/-- {P["doc"]}; generated by `santa lift {name} --lean-arm` from {os.path.basename(DAY7)}. -/',
           f'def {ident}_block : List Instr :=', '  [' + ',\n   '.join(instrs) + ']', '']
    args = ' '.join(f'({v} : BitVec 64)' for v in ins.values())
    conds = [f'if r = {r} then {v}' for r, v in ins.items()]
    conds += [f'if r = {int(k[1:])} then {v:#x}#64' for k, v in DAY7_INIT.items()]
    out.append(f'def {ident}_in {args} : Regs := fun r =>')
    out.append('  ' + ' else '.join(conds) + ' else 0')
    out.append('')
    call = f'run ({ident}_in {" ".join(ins.values())}) {ident}_block'
    unf = (f'  simp (config := {{ decide := true }}) only [{ident}_block, run, exec, wr, rd, narrow, shifted, '
           f'{ident}_in, M32, if_true, if_false]')
    if name == 'day7-key':
        for n in range(8):
            hyps = ' '.join(f'(h{i} : (mem >>> {8 * i + 6}) &&& 1 = 1)' for i in range(n))
            out += [f'theorem {ident}_len{n} {args} {hyps} (hn : (mem >>> {8 * n + 6}) &&& 1 = 0) :',
                    f'    {call} 6 = mem &&& {(1 << (8 * n)) - 1:#x} ∧',
                    f'    {call} 7 = (x1 + {n}) &&& 0xFFFFFFFF := by', unf, '  santa_bv', '']
    else:
        for n in range(1, 9):
            byte = lambda i: f'((mem >>> {8 * i}) &&& 0xFF)'
            hyps = ' '.join(f'(d{i} : 0x30 ≤ {byte(i)} ∧ {byte(i)} ≤ 0x39)' for i in range(n))
            if n < 8:
                hyps += f' (t : ({byte(n)} ^^^ 0x30) &&& 0xF0 ≠ 0)'
            val = ' + '.join(f'({byte(i)} - 0x30) * {10 ** (n - 1 - i)}' for i in range(n))
            out += [f'theorem {ident}_len{n} {args} {hyps} :',
                    f'    {call} 7 = {val} ∧ {call} 5 = x5 + {n} := by', unf, '  santa_bv', '']
    return '\n'.join(out) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa lift', description=__doc__.split('\n\n')[1])
    ap.add_argument('target', help='a preset (' + ', '.join(PRESETS) + ') or an assembly file')
    ap.add_argument('--macro')
    ap.add_argument('--lines', help='a:b')
    ap.add_argument('--lean', action='store_true', help='print the Lean definition of a preset')
    ap.add_argument('--lean-arm', action='store_true',
                    help='print a Lean file: the block as Santa.Arm instructions and its theorems (santa_bv)')
    ap.add_argument('--no-z3', action='store_true', help='test instead of proving')
    ap.add_argument('--hwgen', metavar='DIR', help='write blk.S, main.c and cases.txt for the M2 check')
    ap.add_argument('--hwcompare', metavar='FILE', help="compare the harness's output with the lifted block")
    a = ap.parse_args(argv)
    if a.target in PRESETS and a.hwgen:
        asm, c, _ = hw_files(a.target)
        os.makedirs(a.hwgen, exist_ok=True)
        for fn, txt in (('blk.S', asm), ('main.c', c), ('cases.txt', hw_cases(a.target))):
            with open(os.path.join(a.hwgen, fn), 'w') as f:
                f.write(txt)
        print(f'wrote {a.hwgen}/blk.S, main.c, cases.txt')
        return 0
    if a.target in PRESETS and a.hwcompare:
        ok, msg = hw_compare(a.target, open(a.hwcompare).read())
        print(('OK ' if ok else 'FAIL ') + msg)
        return 0 if ok else 1
    if a.target in PRESETS:
        if a.lean_arm:
            print(lean_arm(a.target), end='')
            return 0
        if a.lean:
            print(lean_text(a.target))
            return 0
        m = lift(PRESETS[a.target]['src'](), DAY7_INIT)
        for o in PRESETS[a.target]['outs']:
            print(f'{o} = {show(m.regs[o])}')
        ok, ev, msg = check_preset(a.target, use_z3=False if a.no_z3 else None)
        print(f'{"OK" if ok else "FAIL"} [{ev}] {msg}')
        return 0 if ok else 1
    lines = macro_lines(a.target, a.macro) if a.macro else range_lines(a.target, *map(int, a.lines.split(':')))
    m = lift(lines, flags=True)
    print('inputs:', ', '.join(m.inputs))
    for r, e in sorted(m.regs.items()):
        if e != V(r):
            print(f'{r} = {show(e)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
