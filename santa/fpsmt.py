"""z3 floating point for SANTA's all-input claims (proposal P3). AI-assisted (Claude), human review required.

    from santa import fpsmt
    f = fpsmt.c_formula('(uint64_t)((sqrt((double)(8 * q + 1)) + 1.0) * 0.5)')   # q -> z3 term
    fpsmt.find_decrease(f, bits=51)       # ('proved', None) | ('counterexample', q) | ('timeout', binades left)

* `c_formula(text, var='q')`: a C expression in one uint64_t variable, as `santa fpexact` takes it, to a function
  from a 64-bit z3 bit-vector to a z3 term with C's semantics: `uint64_t` arithmetic wraps mod 2^64; doubles are
  IEEE binary64 with round-to-nearest-even; `(double)` of an integer rounds to nearest even; `(uint64_t)` of a
  double truncates toward zero; `sqrt` and `fma` round once (correctly rounded, as IEEE 754 requires and as glibc
  and the M2 do); `floor`, `ceil`, `trunc` round to integral. `float` is binary32 in the same way. A name the
  parser does not know (cbrt, exp, log) raises `Unsupported`: z3 has no such operation, so no proof.
* `mode(ftz=False, daz=False)`: flush-to-zero and denormals-are-zero, as explicit wrappers on results and
  operands (`flush`), for `santa ftz`.
* `find_decrease(f, bits, timeout_ms)`: is there q with q + 1 < 2^bits and f(q) > f(q + 1)? Monotone over the
  integers is exactly "no such q". Split by binade of q (one query per [2^k, 2^(k+1))), each with its own timeout;
  a binade that times out is reported, never counted as proved.
"""
import re

FLOAT64 = (11, 53)
FLOAT32 = (8, 24)


class Unsupported(Exception):
    pass


def _z3():
    import z3
    return z3


# ---------------------------------------------------------------- a C expression parser (one variable)

TOKEN = re.compile(r'\s*(?:(?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?(?:ULL|UL|LL|ull|ul|ll|[uUlLfF])?|0[xX][0-9a-fA-F]+(?:ULL|UL|LL|ull|ul|ll|[uUlL])?)'
                   r'|(?P<name>[A-Za-z_]\w*)|(?P<op><<|>>|[-+*/%()&|^~,?:<>]))')

TYPES = {'double', 'float', 'uint64_t', 'int64_t', 'uint32_t', 'int32_t', 'unsigned', 'long'}


def tokenize(text):
    text = text.replace('__builtin_', '')
    out, i = [], 0
    while i < len(text):
        if text[i:].strip() == '':
            break
        m = TOKEN.match(text, i)
        if not m or m.end() == i:
            raise Unsupported(f'cannot read {text[i:i + 12]!r}')
        out.append(m.group('num') or m.group('name') or m.group('op'))
        i = m.end()
    return out


class Val:
    """a typed z3 term: kind 'u64' (BitVec 64, unsigned), 'i64' (signed), 'f64', 'f32'"""
    mono, why = None, ''          # unused here; lets MonoParser's overrides accept plain values

    def __init__(self, kind, term):
        self.kind, self.term = kind, term


class Parser:
    def __init__(self, tokens, q, flush=None):
        self.t, self.i, self.q = tokens, 0, q
        self.flush = flush or (lambda v: v)
        self.z3 = _z3()

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self, want=None):
        tok = self.peek()
        if want is not None and tok != want:
            raise Unsupported(f'expected {want!r}, found {tok!r}')
        self.i += 1
        return tok

    # conversions
    def as_float(self, v, kind='f64'):
        z3 = self.z3
        eb, sb = FLOAT64 if kind == 'f64' else FLOAT32
        srt = z3.FPSort(eb, sb)
        if v.kind == kind:
            return v
        if v.kind in ('f64', 'f32'):
            return Val(kind, self.flush(z3.fpFPToFP(z3.RNE(), v.term, srt)))
        if v.kind == 'u64':
            return Val(kind, z3.fpToFPUnsigned(z3.RNE(), v.term, srt))
        return Val(kind, z3.fpSignedToFP(z3.RNE(), v.term, srt))

    def as_int(self, v, kind='u64'):
        z3 = self.z3
        if v.kind in ('u64', 'i64'):
            return Val(kind, v.term)
        # C: conversion of a double to an integer truncates toward zero
        conv = z3.fpToUBV if kind == 'u64' else z3.fpToSBV
        return Val(kind, conv(z3.RTZ(), v.term, z3.BitVecSort(64)))

    def unify(self, a, b):
        if a.kind in ('f64', 'f32') or b.kind in ('f64', 'f32'):
            k = 'f64' if 'f64' in (a.kind, b.kind) else 'f32'
            return self.as_float(a, k), self.as_float(b, k)
        k = 'u64' if 'u64' in (a.kind, b.kind) else 'i64'
        return Val(k, a.term), Val(k, b.term)

    # grammar: expr := add (shifts and bit operations are not in fpexact's formulas)
    def expr(self):
        v = self.add()
        while self.peek() in ('&', '|', '^', '<<', '>>'):
            op = self.take()
            w = self.add()
            a, b = self.unify(v, w)
            if a.kind not in ('u64', 'i64'):
                raise Unsupported(f'{op} on a floating-point value')
            z3 = self.z3
            t = {'&': lambda x, y: x & y, '|': lambda x, y: x | y, '^': lambda x, y: x ^ y,
                 '<<': lambda x, y: x << y,
                 '>>': lambda x, y: z3.LShR(x, y) if a.kind == 'u64' else x >> y}[op](a.term, b.term)
            v = Val(a.kind, t)
        return v

    def add(self):
        v = self.mul()
        while self.peek() in ('+', '-'):
            op = self.take()
            v = self.arith(op, v, self.mul())
        return v

    def mul(self):
        v = self.unary()
        while self.peek() in ('*', '/', '%'):
            op = self.take()
            v = self.arith(op, v, self.unary())
        return v

    def arith(self, op, x, y):
        z3 = self.z3
        a, b = self.unify(x, y)
        if a.kind in ('f64', 'f32'):
            f = {'+': z3.fpAdd, '-': z3.fpSub, '*': z3.fpMul, '/': z3.fpDiv}.get(op)
            if f is None:
                raise Unsupported('% on a floating-point value')
            return Val(a.kind, self.flush(f(z3.RNE(), a.term, b.term)))
        if op == '/':
            t = z3.UDiv(a.term, b.term) if a.kind == 'u64' else a.term / b.term
        elif op == '%':
            t = z3.URem(a.term, b.term) if a.kind == 'u64' else z3.SRem(a.term, b.term)
        else:
            t = {'+': a.term + b.term, '-': a.term - b.term, '*': a.term * b.term}[op]
        return Val(a.kind, t)

    def unary(self):
        z3 = self.z3
        tok = self.peek()
        if tok == '-':
            self.take()
            v = self.unary()
            return Val(v.kind, z3.fpNeg(v.term) if v.kind in ('f64', 'f32') else -v.term)
        if tok == '+':
            self.take()
            return self.unary()
        if tok == '(' and self.i + 1 < len(self.t) and self.t[self.i + 1] in TYPES:
            self.take('(')
            ty = []
            while self.peek() in TYPES:
                ty.append(self.take())
            self.take(')')
            v = self.unary()
            ty = ' '.join(ty)
            if ty == 'double':
                return self.as_float(v, 'f64')
            if ty == 'float':
                return self.as_float(v, 'f32')
            if ty in ('uint64_t', 'unsigned long', 'unsigned long long'):
                return self.as_int(v, 'u64')
            if ty in ('int64_t', 'long', 'long long'):
                return self.as_int(v, 'i64')
            raise Unsupported(f'the cast ({ty})')
        return self.atom()

    def atom(self):
        z3 = self.z3
        tok = self.take()
        if tok == '(':
            v = self.expr()
            self.take(')')
            return v
        if tok is None:
            raise Unsupported('the formula ended early')
        if re.match(r'(\d|\.\d|0[xX])', tok):
            body = re.sub(r'(ULL|UL|LL|ull|ul|ll|[uUlL])$', '', tok)
            if re.fullmatch(r'0[xX][0-9a-fA-F]+|\d+', body):
                return Val('u64', z3.BitVecVal(int(body, 0), 64))
            if body[-1] in 'fF':
                return Val('f32', z3.FPVal(float(body[:-1]), z3.FPSort(*FLOAT32)))
            return Val('f64', z3.FPVal(float(body), z3.FPSort(*FLOAT64)))
        if tok == self.qname:
            return Val('u64', self.q)
        if self.peek() == '(':
            self.take('(')
            args = [self.expr()]
            while self.peek() == ',':
                self.take(',')
                args.append(self.expr())
            self.take(')')
            return self.call(tok, args)
        raise Unsupported(f'the name {tok!r}')

    def call(self, name, args):
        z3 = self.z3
        single = name.endswith('f') and name[:-1] in ('sqrt', 'fma', 'floor', 'ceil', 'trunc')
        base = name[:-1] if single else name
        kind = 'f32' if single else 'f64'
        a = [self.as_float(x, kind) for x in args]
        if base == 'sqrt' and len(a) == 1:
            return Val(kind, self.flush(z3.fpSqrt(z3.RNE(), a[0].term)))
        if base == 'fma' and len(a) == 3:
            return Val(kind, self.flush(z3.fpFMA(z3.RNE(), a[0].term, a[1].term, a[2].term)))
        rm = {'floor': z3.RTN, 'ceil': z3.RTP, 'trunc': z3.RTZ}.get(base)
        if rm and len(a) == 1:
            return Val(kind, z3.fpRoundToIntegral(rm(), a[0].term))
        raise Unsupported(f'{name}: z3 has no such operation, so no proof')


def c_formula(text, var='q', flush=None):
    """the C expression as a function of a 64-bit z3 bit-vector, returning its uint64_t value (a double result is
    converted as `(uint64_t)` would)"""
    toks = tokenize(text)

    def f(q):
        p = Parser(toks, q, flush)
        p.qname = var
        v = p.expr()
        if p.peek() is not None:
            raise Unsupported(f'unread {p.peek()!r}')
        return p.as_int(v, 'u64').term
    f(_z3().BitVec(var, 64))         # parse once now, so Unsupported is raised here
    return f


# ---------------------------------------------------------------- FTZ / DAZ

def flush_fn(ftz=False, daz=False):
    """results (FTZ) or operands (DAZ) that are subnormal become zero of the same sign; one wrapper for both, since
    each result is the next operation's operand"""
    if not (ftz or daz):
        return None
    z3 = _z3()

    def flush(t):
        return z3.If(z3.fpIsSubnormal(t), z3.If(z3.fpIsNegative(t), z3.fpMinusZero(t.sort()), z3.fpPlusZero(t.sort())), t)
    return flush


# ---------------------------------------------------------------- monotonicity by structure

class Mono:
    """a parse node for the structural proof: its z3 term, its kind, and whether it is constant ('const') or
    non-decreasing in q ('inc') on [lo, hi]; `why` says what failed"""
    def __init__(self, kind, term, mono, why=''):
        self.kind, self.term, self.mono, self.why = kind, term, mono, why


class MonoParser(Parser):
    """the same grammar, deciding monotonicity node by node. Every IEEE operation rounds monotonically (a correctly
    rounded result of a larger exact value is never smaller), so a node built by a monotone operation from monotone
    arguments is monotone, given side conditions: integer + and * do not wrap, a subtraction subtracts a constant
    and does not go below zero, a product's varying factors are non-negative, sqrt's argument is non-negative, and
    a cast to uint64_t sees a value in [0, 2^64). A non-decreasing node takes its least and greatest values at q = lo
    and q = hi, so each side condition is decided by evaluating the node there."""

    def __init__(self, tokens, q, lo, hi):
        super().__init__(tokens, q)
        self.lo, self.hi = lo, hi

    def at(self, term, qv):
        z3 = self.z3
        return z3.simplify(z3.substitute(term, (self.q, z3.BitVecVal(qv, 64))))

    def ival(self, term, qv):
        return self.at(term, qv).as_long()

    def fneg(self, term, qv):
        z3 = self.z3
        v = self.at(term, qv)
        return z3.is_true(z3.simplify(z3.Or(z3.fpIsNegative(v), z3.fpIsNaN(v)))) and \
            not z3.is_true(z3.simplify(z3.fpIsZero(v)))

    def fbad(self, term, qv):
        z3 = self.z3
        v = self.at(term, qv)
        return z3.is_true(z3.simplify(z3.Or(z3.fpIsNaN(v), z3.fpIsInf(v))))

    @staticmethod
    def join(*ms):
        if any(m.mono is None for m in ms):
            return None
        return 'inc' if any(m.mono == 'inc' for m in ms) else 'const'

    def nonneg(self, m):
        if m.kind in ('u64',):
            return True
        if m.kind == 'i64':
            return self.at(m.term, self.lo).as_signed_long() >= 0
        return not self.fneg(m.term, self.lo)

    # conversions
    def as_float(self, v, kind='f64'):
        out = super().as_float(Val(v.kind, v.term), kind)
        return Mono(kind, out.term, v.mono, v.why)

    def as_int(self, v, kind='u64'):
        out = super().as_int(Val(v.kind, v.term), kind)
        if v.kind in ('u64', 'i64'):
            return Mono(kind, out.term, v.mono, v.why)
        if v.mono is None:
            return Mono(kind, out.term, None, v.why)
        if not self.nonneg(v):
            return Mono(kind, out.term, None, 'a cast to an integer of a negative value')
        z3 = self.z3
        top = self.at(v.term, self.hi)
        big = z3.FPVal(2.0 ** 64, v.term.sort())
        if self.fbad(v.term, self.hi) or z3.is_true(z3.simplify(z3.fpGEQ(top, big))):
            return Mono(kind, out.term, None, 'a cast to uint64_t of a value at or above 2^64')
        return Mono(kind, out.term, v.mono)

    def unify(self, a, b):
        if a.kind in ('f64', 'f32') or b.kind in ('f64', 'f32'):
            k = 'f64' if 'f64' in (a.kind, b.kind) else 'f32'
            return self.as_float(a, k), self.as_float(b, k)
        k = 'u64' if 'u64' in (a.kind, b.kind) else 'i64'
        return Mono(k, a.term, a.mono, a.why), Mono(k, b.term, b.mono, b.why)

    def expr(self):
        v = self.add()
        if self.peek() in ('&', '|', '^', '<<', '>>'):
            raise Unsupported('bit operations: no monotonicity rule')
        return v

    def arith(self, op, x, y):
        z3 = self.z3
        a, b = self.unify(x, y)
        t = Parser.arith(self, op, Val(a.kind, a.term), Val(b.kind, b.term)).term
        mono = self.join(a, b)
        why = a.why or b.why
        if mono is None:
            return Mono(a.kind, t, None, why)
        if a.kind in ('u64', 'i64'):
            if op == '+':
                if self.ival(a.term, self.hi) + self.ival(b.term, self.hi) >= 1 << 64:
                    return Mono(a.kind, t, None, 'integer + wraps past 2^64 in the range')
            elif op == '*':
                if self.ival(a.term, self.hi) * self.ival(b.term, self.hi) >= 1 << 64:
                    return Mono(a.kind, t, None, 'integer * wraps past 2^64 in the range')
            elif op == '-':
                if b.mono != 'const' or self.ival(a.term, self.lo) < self.ival(b.term, self.lo):
                    return Mono(a.kind, t, None, 'an integer subtraction of a varying value, or below zero')
            elif op == '/':
                if b.mono != 'const' or self.ival(b.term, self.lo) == 0:
                    return Mono(a.kind, t, None, 'an integer division by a varying value or zero')
            else:
                return Mono(a.kind, t, None, '% is not monotone')
            return Mono(a.kind, t, mono)
        if op == '+':
            return Mono(a.kind, t, mono)
        if op == '-':
            return Mono(a.kind, t, mono if b.mono == 'const' else None, 'subtraction of a varying value')
        if op == '*':
            if (a.mono == 'const' and self.nonneg(a) and self.nonneg(b)) or \
                    (b.mono == 'const' and self.nonneg(b) and self.nonneg(a)) or (self.nonneg(a) and self.nonneg(b)):
                return Mono(a.kind, t, mono)
            return Mono(a.kind, t, None, 'a product with a factor that may be negative')
        if op == '/':
            if b.mono == 'const' and self.nonneg(b) and not z3.is_true(z3.simplify(z3.fpIsZero(self.at(b.term, self.lo)))):
                return Mono(a.kind, t, mono)
            return Mono(a.kind, t, None, 'a division by a varying, negative or zero value')
        return Mono(a.kind, t, None, f'{op}')

    def unary(self):
        tok = self.peek()
        if tok == '-':
            self.take()
            v = self.unary()
            z3 = self.z3
            t = z3.fpNeg(v.term) if v.kind in ('f64', 'f32') else -v.term
            return Mono(v.kind, t, 'const' if v.mono == 'const' else None, 'negation')
        if tok == '+':
            self.take()
            return self.unary()
        if tok == '(' and self.i + 1 < len(self.t) and self.t[self.i + 1] in TYPES:
            self.take('(')
            ty = []
            while self.peek() in TYPES:
                ty.append(self.take())
            self.take(')')
            v = self.unary()
            ty = ' '.join(ty)
            if ty == 'double':
                return self.as_float(v, 'f64')
            if ty == 'float':
                return self.as_float(v, 'f32')
            if ty in ('uint64_t', 'unsigned long', 'unsigned long long'):
                return self.as_int(v, 'u64')
            if ty in ('int64_t', 'long', 'long long'):
                return self.as_int(v, 'i64')
            raise Unsupported(f'the cast ({ty})')
        return self.atom()

    def atom(self):
        tok = self.peek()
        if tok == '(':
            self.take('(')
            v = self.expr()
            self.take(')')
            return v
        if tok == self.qname:
            self.take()
            return Mono('u64', self.q, 'inc')
        if tok is not None and re.match(r'(\d|\.\d|0[xX])', tok):
            v = Parser.atom(self)
            return Mono(v.kind, v.term, 'const')
        if tok is not None and self.i + 1 < len(self.t) and self.t[self.i + 1] == '(':
            name = self.take()
            self.take('(')
            args = [self.expr()]
            while self.peek() == ',':
                self.take(',')
                args.append(self.expr())
            self.take(')')
            return self.mcall(name, args)
        raise Unsupported(f'the name {tok!r}')

    def mcall(self, name, args):
        single = name.endswith('f') and name[:-1] in ('sqrt', 'fma', 'floor', 'ceil', 'trunc')
        base = name[:-1] if single else name
        kind = 'f32' if single else 'f64'
        a = [self.as_float(x, kind) for x in args]
        t = Parser.call(self, name, [Val(x.kind, x.term) for x in a]).term
        mono = self.join(*a)
        why = next((x.why for x in a if x.why), '')
        if mono is None:
            return Mono(kind, t, None, why)
        if base == 'sqrt':
            return Mono(kind, t, mono if self.nonneg(a[0]) else None, 'sqrt of a value that may be negative')
        if base == 'fma':
            if self.nonneg(a[0]) and self.nonneg(a[1]):
                return Mono(kind, t, mono)
            return Mono(kind, t, None, 'fma with a factor that may be negative')
        return Mono(kind, t, mono)               # floor, ceil, trunc


def prove_monotone(text, bits, lo=0, var='q'):
    """(True, '') when the structure proves q -> formula non-decreasing on [lo, 2^bits - 1]; else (False, why)"""
    z3 = _z3()
    hi = (1 << bits) - 1
    p = MonoParser(tokenize(text), z3.BitVec(var, 64), lo, hi)
    p.qname = var
    try:
        v = p.expr()
        if p.peek() is not None:
            return False, f'unread {p.peek()!r}'
        v = p.as_int(v, 'u64')
    except Unsupported as e:
        return False, str(e)
    if v.mono is None:
        return False, v.why or 'not established'
    return True, ''


# ---------------------------------------------------------------- monotonicity by direct queries

def find_decrease(f, bits, timeout_ms=60000, lo_bit=0, log=None):
    """('proved', None) if f(q) <= f(q + 1) for every q with q + 1 < 2^bits; ('counterexample', q) with
    f(q) > f(q + 1); or ('timeout', [binades left open]). One query per binade of q."""
    z3 = _z3()
    q = z3.BitVec('q', 64)
    open_ = []
    ranges = [(0, 1)] + [(1 << k, 1 << (k + 1)) for k in range(max(lo_bit, 0), bits)]
    for a, b in ranges:
        b = min(b, (1 << bits) - 1)              # q + 1 < 2^bits
        if a >= b:
            continue
        s = z3.SolverFor('QF_FPBV') if hasattr(z3, 'SolverFor') else z3.Solver()
        s.set('timeout', timeout_ms)
        s.add(z3.UGE(q, a), z3.ULT(q, b), z3.UGT(f(q), f(q + 1)))
        r = s.check()
        if log:
            log(f'binade [{a}, {b}): {r}')
        if r == z3.sat:
            return 'counterexample', s.model()[q].as_long()
        if r != z3.unsat:
            open_.append((a, b))
    return ('timeout', open_) if open_ else ('proved', None)


# ---------------------------------------------------------------- subnormals (santa ftz --prove)

def ftz_query(expr, vars_, double=False, timeout_ms=60000):
    """Is there an input in the domain for which an input or an intermediate result is subnormal? Each var is
    (lo, hi, quantum): lo <= v <= hi, and v a multiple of the quantum when it is a power of two (0: any value).
    Returns ('proved', None): FTZ and DAZ cannot change the result; ('counterexample', {var: value, '_at': text});
    ('timeout', None); or ('unsupported', why)."""
    import ast
    import math
    z3 = _z3()
    srt = z3.FPSort(*(FLOAT64 if double else FLOAT32))
    rne = z3.RNE()
    env, dom = {}, []
    for name, (lo, hi, q) in vars_.items():
        v = z3.FP(name, srt)
        env[name] = v
        dom += [z3.Not(z3.fpIsNaN(v)), z3.fpGEQ(v, z3.FPVal(lo, srt)), z3.fpLEQ(v, z3.FPVal(hi, srt))]
        if q and q != math.inf:
            m, e = math.frexp(q)
            if m != 0.5:
                return 'unsupported', f'the quantum of {name} ({q}) is not a power of two'
            k = z3.fpDiv(rne, v, z3.FPVal(q, srt))           # exact for a power of two above the subnormals
            dom.append(z3.fpEQ(z3.fpRoundToIntegral(z3.RTZ(), k), k))
    inter = [(f'input {n}', v) for n, v in env.items()]

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return z3.FPVal(float(n.value), srt)
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise Unsupported(f'unknown variable {n.id}')
            return env[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return z3.fpNeg(ev(n.operand))
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            op = {ast.Add: z3.fpAdd, ast.Sub: z3.fpSub, ast.Mult: z3.fpMul, ast.Div: z3.fpDiv}.get(type(n.op))
            if op is None:
                raise Unsupported(ast.unparse(n))
            r = op(rne, a, b)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            f, args = n.func.id, [ev(x) for x in n.args]
            if f == 'sqrt':
                r = z3.fpSqrt(rne, args[0])
            elif f == 'fma':
                r = z3.fpFMA(rne, *args)
            elif f in ('abs', 'fabs'):
                r = z3.fpAbs(args[0])
            elif f in ('min', 'fmin'):
                r = z3.fpMin(*args)
            elif f in ('max', 'fmax'):
                r = z3.fpMax(*args)
            elif f in ('floor', 'ceil', 'trunc'):
                r = z3.fpRoundToIntegral({'floor': z3.RTN, 'ceil': z3.RTP, 'trunc': z3.RTZ}[f](), args[0])
            else:
                raise Unsupported(f)
        else:
            raise Unsupported(ast.unparse(n))
        inter.append((ast.unparse(n), r))
        return r

    try:
        ev(ast.parse(expr, mode='eval'))
    except (Unsupported, SyntaxError) as e:
        return 'unsupported', str(e)
    s = z3.Solver()
    s.set('timeout', timeout_ms)
    s.add(*dom)
    s.add(z3.Or([z3.fpIsSubnormal(t) for _, t in inter]))
    r = s.check()
    if r == z3.unsat:
        return 'proved', None
    if r == z3.sat:
        m = s.model()
        out = {}
        for n, v in env.items():
            val = m.eval(v, model_completion=True)
            if z3.is_true(z3.simplify(z3.fpIsNaN(val))):
                out[n] = math.nan
            else:
                neg0 = z3.is_true(z3.simplify(z3.And(z3.fpIsZero(val), z3.fpIsNegative(val))))
                out[n] = -0.0 if neg0 else float(z3.simplify(z3.fpToReal(val)).as_fraction())
        out['_at'] = next(t for t, x in inter if z3.is_true(m.eval(z3.fpIsSubnormal(x), model_completion=True)))
        return 'counterexample', out
    return 'timeout', None


# ---------------------------------------------------------------- fpcert's rounding rules at full precision

def fpcert_rules(p, timeout_ms=60000):
    """Check santa fpcert's rules R1, R2, R3 and R5 as z3 floating-point queries with p-bit significands (24: float,
    53: double), in the IEEE format with that significand. Exactness is stated without real numbers: an operation is
    exact exactly when rounding down and rounding up give the same float. Returns [(rule, statement, verdict)]:
    'proved' (the negation is unsat), 'counterexample', or 'timeout'. R4 (the sqrt gap) mixes real division with
    floating point and is not attempted; it stays proved on paper and tested exhaustively for p <= 12."""
    z3 = _z3()
    eb = {24: 8, 53: 11}.get(p)
    if eb is None:
        raise ValueError('p must be 24 or 53')
    S = z3.FPSort(eb, p)
    rne, rtn, rtp = z3.RNE(), z3.RTN(), z3.RTP()
    emax = (1 << (eb - 1)) - 1
    out = []

    def run(rule, text, assumptions, claim):
        s = z3.Solver()
        s.set('timeout', timeout_ms)
        s.add(*assumptions)
        s.add(z3.Not(claim))
        r = s.check()
        out.append((rule, text, 'proved' if r == z3.unsat else 'counterexample' if r == z3.sat else 'timeout'))

    def exact(op, *args):
        return z3.fpEQ(op(rtn, *args), op(rtp, *args))

    # R1: an integer N with 0 <= N <= 2^p converts exactly (rounding down and up agree)
    N = z3.BitVec('N', 64)
    run('R1', f'an integer N with 0 <= N <= 2^{p} converts to a float exactly',
        [z3.ULE(N, 1 << p)], z3.fpEQ(z3.fpToFPUnsigned(rtn, N, S), z3.fpToFPUnsigned(rtp, N, S)))
    # R2: Sterbenz, for positive finite floats (the signs flip together)
    x, y = z3.FPs('x y', S)
    two = z3.FPVal(2.0, S)
    half_max = z3.FPVal(2.0 ** emax, S)                 # 2x and 2y are exact below this
    pos = [z3.fpIsPositive(x), z3.fpIsPositive(y), z3.Not(z3.fpIsInf(x)), z3.Not(z3.fpIsInf(y)),
           z3.Not(z3.fpIsNaN(x)), z3.Not(z3.fpIsNaN(y)), z3.fpLT(x, half_max), z3.fpLT(y, half_max)]
    run('R2', 'if 0 < y/2 <= x <= 2y (finite floats), x - y is exact',
        pos + [z3.fpLEQ(y, z3.fpMul(rne, two, x)), z3.fpLEQ(x, z3.fpMul(rne, two, y))], exact(z3.fpSub, x, y))
    # R3: multiplying by 2 or 1/2 is exact away from overflow and underflow
    big = z3.FPVal(2.0 ** emax, S)
    small = z3.FPVal(2.0 ** (2 - emax), S)              # twice the smallest normal: halving stays normal
    run('R3', 'multiplying a float with 2^(2-emax) <= |x| < 2^emax by 2 or by 1/2 is exact',
        [z3.Not(z3.fpIsNaN(x)), z3.fpLT(z3.fpAbs(x), big), z3.fpGEQ(z3.fpAbs(x), small)],
        z3.And(exact(z3.fpMul, x, two), exact(z3.fpMul, x, z3.FPVal(0.5, S))))
    # R5: halving a step; m = 2k + 1 and m + 2 as exact floats (below 2^p)
    k = z3.BitVec('k', 64)
    s_ = z3.FP('s', S)
    half, one = z3.FPVal(0.5, S), z3.FPVal(1.0, S)
    m = z3.fpToFPUnsigned(rne, 2 * k + 1, S)
    m2 = z3.fpToFPUnsigned(rne, 2 * k + 3, S)
    want = z3.fpToFPUnsigned(rne, k + 1, S)
    pre = [z3.ULT(k, (1 << (p - 1)) - 1), z3.fpGEQ(s_, m), z3.fpLT(s_, m2)]
    flo = lambda t: z3.fpRoundToIntegral(rtn, t)
    run('R5', f'for odd m with m + 2 < 2^{p} and a float s in [m, m + 2): floor(fl(fl(s + 1) * 0.5)) = (m + 1) / 2, '
              f'and the same with fma(s, 0.5, 0.5)',
        pre, z3.And(z3.fpEQ(flo(z3.fpMul(rne, z3.fpAdd(rne, s_, one), half)), want),
                    z3.fpEQ(flo(z3.fpFMA(rne, s_, half, half)), want)))
    return out
