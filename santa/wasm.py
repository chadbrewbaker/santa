"""santa wasm: superoptimizing WebAssembly modules.  AI-assisted (Claude), human review required.

    santa wasm stats MODULE.wasm [--top N]
        functions by size, instruction mix, and how much of each function is straight-line integer code
        (the part `window` can rewrite)
    santa wasm window MODULE.wasm [--func REGEX] [--max-size 5] [--seconds 2] [--top N]
                                  [--write OUT.wasm] [--check CMD]
        straight-line i32/i64 windows of every function (wasm2wat), each window's outputs (the values it leaves
        on the stack and the final value of each local it writes) as z3 terms over the values it reads, then
        a bottom-up enumeration with observational equivalence for shorter expressions of each output; a hit
        is proved equal for every input by z3 before it is used. The enumeration is bounded on both sides
        (after SuperStack, PLDI 2024, which tightens the original length as a bound with a greedy solution):
        above by SANTA's e-graph (rewrite, extract, prove: a shorter term lowers the limit and is kept if the
        enumeration finds nothing below it), below by the inputs the output depends on (d of them need 2d - 1
        nodes of unary and binary operations: an output already that short is not searched). --no-bounds
        searches as before. Outputs whose tree is over 1,000 nodes (locals reused across a long window) are
        kept as they are. --write rewrites the windows that got
        shorter, assembles with wat2wasm and runs --check CMD ({wasm} = the new module) on the result.
    santa wasm opt MODULE.wasm --check CMD --bench CMD [--flags "-O3;-O4;..."] [--runs 7] [--explain]
        binaryen wasm-opt over flag sets: each output must pass --check CMD ({wasm} = the module), then
        --bench CMD's `timing part P: N ns` lines (bench/wasm/main.c --bench) are summed, best of --runs. The
        best set is confirmed in alternating runs against the input (--pairs); --explain then swaps each
        function of the winner alone into an -O3 build to find the one that carries the gain (with its diff)
        and tries single passes after -O3 that reproduce it
    santa wasm ports FILE.c|MANIFEST.json ...
        native SIMD / assembly code (#if __aarch64__ / __SSE2__ / __AVX... chains with no __wasm branch, and
        files that include arm_neon.h or immintrin.h unconditionally) in a solution and its includes
    santa wasm profile | cpuprof | engine | gap
        block / branch / value / memory counters, source lines by DWARF, V8 samples, Cranelift's machine code,
        and the share of each function in wasm against native (santa/wasm_prof.py)
    santa wasm prove MODULE.wasm --spec F.py:NAME | prove-c KERNEL.c --spec F.py:NAME
        z3 semantics of WebAssembly, SIMD128 included: a kernel export proved against a scalar spec for every
        input (santa/wasm_sym.py)
    santa wasm synth SPEC [--ops LIST] [--max-len 6] [--width 32] [--timeout MS] [--out F.wat]
        santa synth's CEGIS over a spec with the integer ops WebAssembly has as single instructions, the
        program as a WAT function, assembled with wat2wasm and run in wasmtime on every input of the spec's
        domain (the engine checks the translation, not only z3)

Windows never cross control flow, memory, calls, traps (div/rem) or global writes, and locals written in a
window are all kept as outputs (no liveness), so a rewrite is equal on every path by construction. Instruction
count is the cost; the engines re-optimize, so a shorter window is a smaller module first and a faster one only
if bench/wasm.sh says so.
"""
import itertools
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

M32, M64 = (1 << 32) - 1, (1 << 64) - 1
WIDTH = {'i32': 32, 'i64': 64}


WABT_MIN = (1, 0, 34)     # 1.0.34 round-trips santa's instrumented modules; 1.0.27 (Ubuntu 22.04) writes memory
                          # operands wasmtime rejects ("unknown memory 8")
_WABT_OK = {}


def tool(name):
    p = shutil.which(name)
    if p and name in ('wasm2wat', 'wat2wasm', 'wasm-objdump'):
        if p not in _WABT_OK:
            v = subprocess.run([p, '--version'], capture_output=True, text=True).stdout.strip()
            nums = tuple(int(x) for x in re.findall(r'\d+', v)[:3])
            _WABT_OK[p] = (not nums or nums >= WABT_MIN, v)
        ok, v = _WABT_OK[p]
        if not ok:
            raise SystemExit(f'MISSING TOOL: {name}\nsanta wasm needs wabt {".".join(map(str, WABT_MIN))} or newer; '
                             f'{p} is {v}')
    if not p:
        # the first line in the form santa all reads as a missing tool, not a failure
        raise SystemExit(f'MISSING TOOL: {name}\nsanta wasm needs {name} (binaryen: wasm-opt; wabt: wasm2wat, '
                         f'wat2wasm, wasm-objdump)')
    return p


_ENABLE = {}
SKIP_FEATURES = {'compact-imports'}


def wat2wasm_enable():
    """wat2wasm's flags for every feature santa uses: --enable-all, minus the encodings wasmtime and the browsers do not
    read yet. wabt 1.0.37+ counts the compact-imports proposal in --enable-all and then writes grouped imports
    (leading byte 0x7F), which wasmtime refuses ("compact imports proposal disabled")."""
    w = tool('wat2wasm')
    if w not in _ENABLE:
        h = subprocess.run([w, '--help'], capture_output=True, text=True).stdout
        flags = sorted(set(re.findall(r'--enable-([a-z0-9-]+)', h)) - {'all'} - SKIP_FEATURES)
        # wabt has no --disable-X for a feature that is off by default, so name the others one by one
        _ENABLE[w] = [f'--enable-{f}' for f in flags] if 'compact-imports' in h and flags else ['--enable-all']
    return _ENABLE[w]


# ---------------------------------------------------------------- semantics: python (for enumeration) and z3

def _s(x, W):
    return x - (1 << W) if x >> (W - 1) else x


def _clz(x, W):
    return W - x.bit_length()


def _ctz(x, W):
    return W if x == 0 else (x & -x).bit_length() - 1


def _rotl(a, b, W):
    b &= W - 1
    m = (1 << W) - 1
    return ((a << b) | (a >> (W - b))) & m if b else a


BIN = {   # name: (python f(a, b, W) -> value, result type 'same' or 'i32')
    'add': (lambda a, b, W: (a + b) & ((1 << W) - 1), 'same'),
    'sub': (lambda a, b, W: (a - b) & ((1 << W) - 1), 'same'),
    'mul': (lambda a, b, W: (a * b) & ((1 << W) - 1), 'same'),
    'and': (lambda a, b, W: a & b, 'same'),
    'or': (lambda a, b, W: a | b, 'same'),
    'xor': (lambda a, b, W: a ^ b, 'same'),
    'shl': (lambda a, b, W: (a << (b & (W - 1))) & ((1 << W) - 1), 'same'),
    'shr_u': (lambda a, b, W: a >> (b & (W - 1)), 'same'),
    'shr_s': (lambda a, b, W: (_s(a, W) >> (b & (W - 1))) & ((1 << W) - 1), 'same'),
    'rotl': (lambda a, b, W: _rotl(a, b, W), 'same'),
    'rotr': (lambda a, b, W: _rotl(a, (W - (b & (W - 1))) & (W - 1), W), 'same'),
    'eq': (lambda a, b, W: int(a == b), 'i32'),
    'ne': (lambda a, b, W: int(a != b), 'i32'),
    'lt_u': (lambda a, b, W: int(a < b), 'i32'),
    'gt_u': (lambda a, b, W: int(a > b), 'i32'),
    'le_u': (lambda a, b, W: int(a <= b), 'i32'),
    'ge_u': (lambda a, b, W: int(a >= b), 'i32'),
    'lt_s': (lambda a, b, W: int(_s(a, W) < _s(b, W)), 'i32'),
    'gt_s': (lambda a, b, W: int(_s(a, W) > _s(b, W)), 'i32'),
    'le_s': (lambda a, b, W: int(_s(a, W) <= _s(b, W)), 'i32'),
    'ge_s': (lambda a, b, W: int(_s(a, W) >= _s(b, W)), 'i32'),
}
UN = {
    'clz': (lambda a, W: _clz(a, W), 'same'),
    'ctz': (lambda a, W: _ctz(a, W), 'same'),
    'popcnt': (lambda a, W: bin(a).count('1'), 'same'),
    'eqz': (lambda a, W: int(a == 0), 'i32'),
    'extend8_s': (lambda a, W: _s(a & 255, 8) & ((1 << W) - 1), 'same'),
    'extend16_s': (lambda a, W: _s(a & 0xffff, 16) & ((1 << W) - 1), 'same'),
}
CONV = {   # full name: (from, to, python f)
    'i32.wrap_i64': ('i64', 'i32', lambda a: a & M32),
    'i64.extend_i32_u': ('i32', 'i64', lambda a: a),
    'i64.extend_i32_s': ('i32', 'i64', lambda a: _s(a, 32) & M64),
    'i64.extend32_s': ('i64', 'i64', lambda a: _s(a & M32, 32) & M64),
}
COMMUTATIVE = {'add', 'mul', 'and', 'or', 'xor', 'eq', 'ne'}


def z_bin(op, a, b, W):
    import z3
    one, zero = z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)
    k = lambda c: z3.If(c, one, zero)
    sh = b & (W - 1)
    return {
        'add': lambda: a + b, 'sub': lambda: a - b, 'mul': lambda: a * b, 'and': lambda: a & b, 'or': lambda: a | b,
        'xor': lambda: a ^ b, 'shl': lambda: a << sh, 'shr_u': lambda: z3.LShR(a, sh), 'shr_s': lambda: a >> sh,
        'rotl': lambda: z3.RotateLeft(a, sh), 'rotr': lambda: z3.RotateRight(a, sh),
        'eq': lambda: k(a == b), 'ne': lambda: k(a != b), 'lt_u': lambda: k(z3.ULT(a, b)), 'gt_u': lambda: k(z3.UGT(a, b)),
        'le_u': lambda: k(z3.ULE(a, b)), 'ge_u': lambda: k(z3.UGE(a, b)), 'lt_s': lambda: k(a < b),
        'gt_s': lambda: k(a > b), 'le_s': lambda: k(a <= b), 'ge_s': lambda: k(a >= b),
    }[op]()


def z_un(op, a, W):
    import z3
    from .synth import z_lzcnt, z_popcnt
    if op == 'clz':
        return z_lzcnt(a, W)
    if op == 'popcnt':
        return z_popcnt(a, W)
    if op == 'ctz':
        r = z3.BitVecVal(W, W)
        for i in reversed(range(W)):
            r = z3.If(z3.Extract(i, i, a) == 1, z3.BitVecVal(i, W), r)
        return r
    if op == 'eqz':
        return z3.If(a == 0, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
    if op == 'extend8_s':
        return z3.SignExt(W - 8, z3.Extract(7, 0, a))
    if op == 'extend16_s':
        return z3.SignExt(W - 16, z3.Extract(15, 0, a))
    raise KeyError(op)


def z_conv(name, a):
    import z3
    return {'i32.wrap_i64': lambda: z3.Extract(31, 0, a), 'i64.extend_i32_u': lambda: z3.ZeroExt(32, a),
            'i64.extend_i32_s': lambda: z3.SignExt(32, a),
            'i64.extend32_s': lambda: z3.SignExt(32, z3.Extract(31, 0, a))}[name]()


# ---------------------------------------------------------------- expression trees
# ('leaf', type, wat_line, key) | ('const', type, value) | ('bin', type, op, x, y) | ('un', type, op, x)
# | ('conv', type, name, x) | ('select', type, x, y, c)

def ty(e):
    return e[1]


def size(e):
    k = e[0]
    if k == 'leaf' and len(e) > 4:                          # a load: its address is re-emitted with it
        return 1 + size(e[4])
    if k in ('leaf', 'const'):
        return 1
    return 1 + sum(size(c) for c in e[3:] if isinstance(c, tuple)) if k in ('bin', 'un', 'conv') else \
        1 + size(e[2]) + size(e[3]) + size(e[4])


def evalp(e, env):
    k = e[0]
    if k == 'leaf':
        return env[e[3]]
    if k == 'const':
        return e[2]
    if k == 'bin':
        x, y = e[3], e[4]
        return BIN[e[2]][0](evalp(x, env), evalp(y, env), WIDTH[ty(x)])
    if k == 'un':
        return UN[e[2]][0](evalp(e[3], env), WIDTH[ty(e[3])])
    if k == 'conv':
        return CONV[e[2]][2](evalp(e[3], env))
    if k == 'select':
        return evalp(e[2], env) if evalp(e[4], env) else evalp(e[3], env)
    raise KeyError(k)


def evalz(e, zenv):
    import z3
    k = e[0]
    if k == 'leaf':
        return zenv[e[3]]
    if k == 'const':
        return z3.BitVecVal(e[2], WIDTH[e[1]])
    if k == 'bin':
        return z_bin(e[2], evalz(e[3], zenv), evalz(e[4], zenv), WIDTH[ty(e[3])])
    if k == 'un':
        return z_un(e[2], evalz(e[3], zenv), WIDTH[ty(e[3])])
    if k == 'conv':
        return z_conv(e[2], evalz(e[3], zenv))
    if k == 'select':
        return z3.If(evalz(e[4], zenv) != 0, evalz(e[2], zenv), evalz(e[3], zenv))
    raise KeyError(k)


def leaves(e, out=None):
    out = {} if out is None else out
    if e[0] == 'leaf':
        out[e[3]] = e
    elif e[0] in ('bin', 'un', 'conv'):
        for c in e[3:]:
            leaves(c, out)
    elif e[0] == 'select':
        for c in e[2:]:
            leaves(c, out)
    return out


def consts(e, out=None):
    out = set() if out is None else out
    if e[0] == 'const':
        out.add((e[1], e[2]))
    elif e[0] in ('bin', 'un', 'conv'):
        for c in e[3:]:
            consts(c, out)
    elif e[0] == 'select':
        for c in e[2:]:
            consts(c, out)
    return out


def emit(e):
    """the expression as WAT lines (post-order)"""
    k = e[0]
    if k == 'leaf':
        return (emit(e[4]) if len(e) > 4 else []) + [e[2]]
    if k == 'const':
        v = e[2]
        return [f'{e[1]}.const {_s(v, WIDTH[e[1]])}']
    if k == 'bin':
        return emit(e[3]) + emit(e[4]) + [f'{ty(e[3])}.{e[2]}']
    if k == 'un':
        return emit(e[3]) + [f'{ty(e[3])}.{e[2]}']
    if k == 'conv':
        return emit(e[3]) + [e[2]]
    if k == 'select':
        return emit(e[2]) + emit(e[3]) + emit(e[4]) + ['select']
    raise KeyError(k)


# ---------------------------------------------------------------- WAT parsing and windows

HEAD = re.compile(r'^\s*\(func (\$\S+|\(;\d+;\))')
PURE = re.compile(r'^(i32|i64)\.(\w+)$')


class Func:
    def __init__(self, name, start):
        self.name, self.start, self.params, self.locals, self.body = name, start, [], [], []   # body: (line_no, text)

    @property
    def types(self):
        return self.params + self.locals


def parse_wat(text):
    """functions of wasm2wat output: name, param and local types, and the instruction lines with their numbers"""
    funcs, cur = [], None
    lines = text.split('\n')
    for n, line in enumerate(lines):
        m = HEAD.match(line)
        if m:
            cur = Func(m.group(1), n)
            funcs.append(cur)
            for grp in re.findall(r'\(param ([^)]*)\)', line):
                cur.params += [t for t in grp.split() if t in WIDTH or t in ('f32', 'f64', 'v128')]
            continue
        if cur is None:
            continue
        s = line.strip()
        if s.startswith('(local'):
            cur.locals += [t for t in s.strip('()').split()[1:] if t in WIDTH or t in ('f32', 'f64', 'v128')]
            continue
        if line.startswith('  (') and not line.startswith('    '):
            cur = None                                         # the next module field
            continue
        if s and not s.startswith(';;'):
            cur.body.append((n, s.split(' ;;')[0].strip().rstrip(')') if s.endswith(')') and s.count('(') < s.count(')')
                             else s.split(' ;;')[0].strip()))
    return funcs, lines


def _imm_int(tok):
    return int(tok, 0) if not tok.startswith('-') else -int(tok[1:], 0)


class Window:
    def __init__(self, func, idx):
        self.func, self.idx = func, idx            # idx: indices into func.body
        self.outs = []                             # [('stack', expr) ...] then [('local', i, expr) ...]
        self.best = None                           # rewritten (lines, new_size) or None


def liveness(func):
    """live-out locals after each instruction of a function (structured control flow: block, loop, if/else,
    br, br_if, br_table, return), by the usual backward fixed point"""
    body = [s_.split() for _, s_ in func.body]
    n = len(body)
    match, nest, stack = {}, [], []
    for i, ps in enumerate(body):
        op = ps[0] if ps else ''
        nest.append(list(stack))
        if op in ('block', 'loop', 'if'):
            stack.append(i)
            match[i] = [None, None, op]
        elif op == 'else' and stack:
            match[stack[-1]][0] = i
        elif op == 'end' and stack:
            match[stack.pop()][1] = i

    def target(i, lab):
        encl = nest[i]
        if lab >= len(encl):
            return None                                       # the function's own label: exit
        c = encl[-1 - lab]
        return c + 1 if match[c][2] == 'loop' else (match[c][1] or n - 1) + 1
    succ = []
    for i, ps in enumerate(body):
        op = ps[0] if ps else ''
        nxt = [i + 1] if i + 1 < n else []
        if op == 'br':
            t = target(i, int(ps[1]))
            succ.append([t] if t is not None and t < n else [])
        elif op == 'br_if':
            t = target(i, int(ps[1]))
            succ.append(nxt + ([t] if t is not None and t < n else []))
        elif op == 'br_table':
            ts = [target(i, int(x)) for x in ps[1:] if x.isdigit()]
            succ.append([t for t in ts if t is not None and t < n])
        elif op in ('return', 'unreachable'):
            succ.append([])
        elif op == 'if':
            e, end, _ = match[i]
            succ.append(nxt + [(e + 1) if e is not None else end])
        elif op == 'else':
            c = nest[i][-1] if nest[i] else None
            succ.append([match[c][1]] if c is not None and match[c][1] is not None else nxt)
        else:
            succ.append(nxt)
    use, defs = [], []
    for ps in body:
        op = ps[0] if ps else ''
        k = int(ps[1]) if op.startswith('local.') and len(ps) > 1 and ps[1].isdigit() else None
        use.append({k} if op == 'local.get' and k is not None else set())
        defs.append({k} if op in ('local.set', 'local.tee') and k is not None else set())
    live_in = [set() for _ in range(n)]
    live_out = [set() for _ in range(n)]
    changed = True
    while changed:
        changed = False
        for i in reversed(range(n)):
            lo = set().union(*[live_in[j] for j in succ[i]]) if succ[i] else set()
            li = use[i] | (lo - defs[i])
            if lo != live_out[i] or li != live_in[i]:
                live_out[i], live_in[i] = lo, li
                changed = True
    return live_out


def windows(func, live=None):
    """maximal straight-line runs of pure integer instructions (loads included: nothing in a window writes
    memory), cut where a run would read a stack value that was pushed before it. Outputs: the values left on
    the stack, and the locals written that are live after the window (all of them without live)"""
    out = []
    i, body = 0, func.body
    while i < len(body):
        stack, locs, idx = [], {}, []
        j = i
        while j < len(body) and step(body[j][1], stack, locs, func) is not None:
            idx.append(j)
            j += 1
        if len(idx) >= 3:
            w = Window(func, idx)
            keep = live[idx[-1]] if live is not None else set(locs)
            w.outs = [('stack', e) for e in stack] + [('local', k, e) for k, e in sorted(locs.items()) if k in keep]
            w.dead = sorted(k for k in locs if k not in keep)
            if w.outs:
                out.append(w)
        i = j + 1                     # body[j] is impure or reads below the window: no window starts there either
    return out


def expr_key(e):
    k = e[0]
    if k == 'leaf':
        return e[3]
    if k == 'const':
        return f'{e[1]}:{e[2]}'
    return '(' + ' '.join([k, e[1], str(e[2]) if k != 'select' else ''] +
                          [expr_key(c) for c in e[3 if k != 'select' else 2:] if isinstance(c, tuple)]) + ')'


def window_bytes(lines):
    """encoded size: opcode, LEB128 immediates"""
    def leb(v, signed):
        n = 1
        while True:
            b, v = v & 0x7f, v >> 7
            if (not signed and v == 0) or (signed and ((v == 0 and not b & 0x40) or (v == -1 and b & 0x40))):
                return n
            n += 1
    tot = 0
    for ln in lines:
        ps = ln.split()
        tot += 1
        for x in ps[1:]:
            if '=' in x:
                tot += leb(int(x.split('=')[1], 0), False)
            elif re.match(r'^-?(0x)?[0-9a-f]+$', x):
                tot += leb(_imm_int(x), ps[0].endswith('.const'))
        if ps[0].endswith('.load') or '.load' in ps[0]:
            if not any(x.startswith('align=') for x in ps[1:]):
                tot += 1
            if not any(x.startswith('offset=') for x in ps[1:]):
                tot += 1
    return tot


def step(s, stack, locs, func):
    """symbolically execute one instruction; None if it is not pure integer code or reads below the window"""
    parts = s.split()
    op = parts[0]
    types = func.types

    def pop(n):
        if len(stack) < n:
            return None
        r = stack[-n:]
        del stack[-n:]
        return r
    if op == 'nop':
        return True
    if op in ('local.get', 'local.set', 'local.tee'):
        k = int(parts[1]) if parts[1].isdigit() else None
        if k is None or k >= len(types) or types[k] not in WIDTH:
            return None
        if op == 'local.get':
            stack.append(locs.get(k, ('leaf', types[k], f'local.get {k}', f'l{k}')))
            return True
        if not stack:
            return None
        v = stack.pop() if op == 'local.set' else stack[-1]
        locs[k] = v
        return True
    if op == 'global.get':
        return None                                            # its type is in the module header: leave it out
    mm = re.match(r'^(i32|i64)\.load(8_[su]|16_[su]|32_[su])?$', op)
    if mm:                                                     # an opaque value of its address expression
        if not stack or stack[-1][1] != 'i32':
            return None
        a = stack.pop()
        stack.append(('leaf', mm.group(1), s, f'{s}@{expr_key(a)}', a))
        return True
    if op == 'drop':
        return pop(1) is not None or None
    if op == 'select' and len(parts) == 1:
        v = pop(3)
        if v is None or v[0][1] != v[1][1] or v[2][1] != 'i32':
            if v:
                stack.extend(v)
            return None
        stack.append(('select', v[0][1], v[0], v[1], v[2]))
        return True
    if op in CONV:
        f, t, _ = CONV[op]
        if not stack or stack[-1][1] != f:
            return None
        stack.append(('conv', t, op, stack.pop()))
        return True
    m = PURE.match(op)
    if not m:
        return None
    T, name = m.groups()
    if name == 'const':
        v = _imm_int(parts[1]) & ((1 << WIDTH[T]) - 1)
        stack.append(('const', T, v))
        return True
    if name in BIN:
        v = pop(2)
        if v is None:
            return None
        if v[0][1] != T or v[1][1] != T:
            stack.extend(v)
            return None
        stack.append(('bin', T if BIN[name][1] == 'same' else 'i32', name, v[0], v[1]))
        return True
    if name in UN:
        if not stack or stack[-1][1] != T:
            return None
        stack.append(('un', T if UN[name][1] == 'same' else 'i32', name, stack.pop()))
        return True
    return None


# ---------------------------------------------------------------- enumeration

EDGE32 = [0, 1, 2, 3, 7, 8, 31, 32, 63, 255, 256, 0x7fffffff, 0x80000000, M32, M32 - 1]


def tests_for(ins, rng, n=48):
    vecs = []
    for t in range(n):
        env = {}
        for key, e in ins.items():
            W = WIDTH[e[1]]
            r = rng.random()
            if t < 8:
                v = [0, 1, (1 << W) - 1, 1 << (W - 1), 2, 255, 0x5555555555555555, 7][t] & ((1 << W) - 1)
            elif r < 0.25:
                v = rng.choice(EDGE32) & ((1 << W) - 1)
            elif r < 0.5:
                v = rng.randrange(0, 64)
            else:
                v = rng.getrandbits(W)
            env[key] = v
        vecs.append(env)
    return vecs


PROOFS = None      # a list: when set (window --cert), each proof's (claim, z3 assertions) goes in for santa/cert_sat.py


def prove(a, b, ins):
    import z3
    zenv = {k: z3.BitVec(k, WIDTH[e[1]]) for k, e in ins.items()}
    from . import canary
    s = canary.Solver()
    s.set('timeout', 20000)
    s.add(evalz(a, zenv) != evalz(b, zenv))
    r = s.check()
    if r == z3.unsat and PROOFS is not None:
        PROOFS.append((f'[{"; ".join(emit(a))}] = [{"; ".join(emit(b))}] for every input', list(s.assertions())))
    return r == z3.unsat


def enumerate_best(target, limit, seconds, rng):
    """the smallest expression (size < limit) equal to target, proved; None if none found in time"""
    ins = leaves(target)
    vecs = tests_for(ins, rng)
    want = (ty(target), tuple(evalp(target, v) for v in vecs))
    pool = list(ins.values())
    cs = set(consts(target))
    for T in {ty(target)} | {e[1] for e in pool}:
        W = WIDTH[T]
        for v in (0, 1, 2, (1 << W) - 1, W - 1):
            cs.add((T, v))
    extra = set()
    for T, v in cs:                                           # neighbours of the window's own constants
        W = WIDTH[T]
        for u in (v - 1, v + 1, (v << 1), v >> 1, (~v)):
            extra.add((T, u & ((1 << W) - 1)))
    cs |= extra
    pool += [('const', T, v) for T, v in sorted(cs)]
    deadline = time.time() + seconds
    seen = {}
    by_size = {1: []}
    for e in pool:
        sig = (ty(e), tuple(evalp(e, v) for v in vecs))
        if sig not in seen:
            seen[sig] = e
            by_size[1].append((e, sig[1]))
            if sig == want and size(e) < limit and prove(e, target, ins):
                return e
    for s in range(2, limit):
        by_size[s] = []
        cand = []
        for e, sv in by_size[s - 1]:
            T = ty(e)
            W = WIDTH[T]
            for op, (f, rt) in UN.items():
                cand.append((('un', T if rt == 'same' else 'i32', op, e), [f(x, W) for x in sv]))
            for name, (f_, t_, g) in CONV.items():
                if t_ != T and f_ == T:
                    cand.append((('conv', t_, name, e), [g(x) for x in sv]))
        for i in range(1, s - 1):
            for a, av in by_size[i]:
                T = ty(a)
                W = WIDTH[T]
                for b, bv in by_size[s - 1 - i]:
                    if ty(b) != T:
                        continue
                    for op, (f, rt) in BIN.items():
                        if op in COMMUTATIVE and i > s - 1 - i:
                            continue
                        cand.append((('bin', T if rt == 'same' else 'i32', op, a, b), [f(x, y, W) for x, y in zip(av, bv)]))
                if time.time() > deadline:
                    return None
        for e, sv in cand:
            sig = (ty(e), tuple(sv))
            if sig in seen:
                continue
            seen[sig] = e
            by_size[s].append((e, sig[1]))
            if sig == want:
                if prove(e, target, ins):
                    return e
        if time.time() > deadline or len(seen) > 400000:
            return None
    return None


def canon(e, names=None):
    """e with its leaves renamed in order of appearance: windows that compute the same thing share a search"""
    names = {} if names is None else names
    k = e[0]
    if k == 'leaf':
        n = names.setdefault(e[3], f'x{len(names)}')
        return ('leaf', e[1], n, n)
    if k == 'const':
        return e
    if k in ('bin', 'un', 'conv'):
        return e[:3] + tuple(canon(c, names) for c in e[3:])
    return e[:2] + tuple(canon(c, names) for c in e[2:])


def rename(e, back):
    k = e[0]
    if k == 'leaf':
        return back[e[3]]
    if k == 'const':
        return e
    if k in ('bin', 'un', 'conv'):
        return e[:3] + tuple(rename(c, back) for c in e[3:])
    return e[:2] + tuple(rename(c, back) for c in e[2:])


MEMO = {}
STATS = {'outputs': 0, 'skipped_lower_bound': 0, 'egraph_shorter': 0, 'egraph_kept': 0, 'egraph_proved_optimal': 0,
         'limit_lowered': 0, 'enumerated': 0, 'enumeration_hits': 0, 'seconds_enumerating': 0.0, 'too_large': 0}
BOUNDS = True


HUGE = 1000          # outputs whose tree is bigger stay as they are


def tree_size(e, memo=None):
    """size(e) without walking shared subterms twice: a window that reuses locals gives outputs whose tree is
    exponential in the window (4.7 million nodes from 267 distinct ones in a wasi-libc window)"""
    memo = {} if memo is None else memo
    k = id(e)
    if k in memo:
        return memo[k]
    t = e[0]
    if t == 'leaf':
        v = 1 + (tree_size(e[4], memo) if len(e) > 4 else 0)
    elif t == 'const':
        v = 1
    elif t in ('bin', 'un', 'conv'):
        v = 1 + sum(tree_size(c, memo) for c in e[3:] if isinstance(c, tuple))
    else:
        v = 1 + tree_size(e[2], memo) + tree_size(e[3], memo) + tree_size(e[4], memo)
    memo[k] = v
    return v


def lower_bound(target, rng):
    """a lower bound on the size of any expression of the enumerator's grammar (unary and binary operations over
    the leaves and constants, a leaf counted 1) equal to target. An input the output depends on must be read, and
    d such inputs need d - 1 binary operations to meet: 2d - 1. Dependence is observed: flipping the input changes
    the output on a sampled input, so d never overcounts. With one input and an output that is not that input or
    a constant on the samples, at least one operation: 2"""
    ins = leaves(target)
    vecs = tests_for(ins, rng, 24)
    base = [evalp(target, v) for v in vecs]
    d = 0
    for k, e in ins.items():
        M = (1 << WIDTH[e[1]]) - 1
        for v, b in zip(vecs, base):
            if any(evalp(target, dict(v, **{k: u & M})) != b for u in (v[k] ^ 0x5a5a5a5a5a5a5a5b, v[k] + 1)):
                d += 1
                break
    if d >= 2:
        return 2 * d - 1
    if len(set(base)) == 1:
        return 1                                              # constant on the samples
    for k, e in ins.items():
        if ty(e) == ty(target) and all(v[k] == b for v, b in zip(vecs, base)):
            return 1
    return 2


def egraph_bound(e):
    """SuperStack's greedy bound, by SANTA's e-graph: the cheapest term after its rewrites (identities, constant
    folding and reassociation, interval facts of the term itself), if shorter and proved equal by z3"""
    from .egraph import EGraph
    try:
        g = EGraph()
        r = g.add(e)
        g.rebuild()
        g.reanalyze()
        g.saturate()
        b = g.extract(r)
    except (KeyError, ValueError, RecursionError):
        return None
    if b is None or size(b) >= size(e) or not set(leaves(b)) <= set(leaves(e)):
        return None
    return b if prove(b, e, leaves(e)) else None


def best_for(e, max_size, seconds, rng):
    sz = tree_size(e)
    if sz <= 1:
        return e
    if sz > HUGE:
        STATS['too_large'] += 1
        return e
    names = {}
    c = canon(e, names)
    key = (c, min(sz, max_size + 1), BOUNDS)
    if key not in MEMO:
        STATS['outputs'] += 1
        limit = min(sz, max_size + 1)
        ub = None
        if BOUNDS:
            ub = egraph_bound(c)
            if ub is not None:
                STATS['egraph_shorter'] += 1
                if size(ub) < limit:
                    limit = size(ub)
                    STATS['limit_lowered'] += 1
            lb = lower_bound(c, random.Random(7))
        else:
            lb = 1
        hit = None
        if lb >= limit:                                       # nothing of the grammar below the limit
            STATS['skipped_lower_bound'] += 1
            if ub is not None and size(ub) <= lb:
                STATS['egraph_proved_optimal'] += 1
        else:
            t = time.time()
            hit = enumerate_best(c, limit, seconds, rng)
            STATS['seconds_enumerating'] += time.time() - t
            STATS['enumerated'] += 1
            STATS['enumeration_hits'] += hit is not None
        if hit is None and ub is not None:
            hit = ub
            STATS['egraph_kept'] += 1
        MEMO[key] = hit
    hit = MEMO[key]
    if hit is None:
        return e
    back = {names[k]: lf for k, lf in leaves(e).items()}
    return rename(hit, back)


def optimize_window(w, max_size, seconds, rng):
    """the window as new lines if shorter, else None. Stack outputs first (in order), then each local's value
    and its local.set, ordered so no expression reads a local already overwritten"""
    old = len(w.idx)
    # outputs too large to search are emitted as they are: if they alone are as long as the window, nothing can win
    # (and emitting them would build millions of lines)
    if sum(t for t in (tree_size(o[-1]) for o in w.outs) if t > HUGE) >= old:
        return None
    exprs = []
    for o in w.outs:
        exprs.append((o, best_for(o[-1], max_size, seconds, rng)))
    stack_part = [b for o, b in exprs if o[0] == 'stack']
    local_part = [(o[1], b) for o, b in exprs if o[0] == 'local']
    # an output that is the local's own entry value needs no code
    local_part = [(k, b) for k, b in local_part if not (b[0] == 'leaf' and b[3] == f'l{k}')]
    order, pending = [], list(local_part)
    while pending:
        for i, (k, b) in enumerate(pending):
            readers = [kk for kk, bb in pending if kk != k and f'l{k}' in leaves(bb)]
            if not readers:
                order.append((k, b))
                pending.pop(i)
                break
        else:
            return None                                        # a cycle: would need a temporary
    new = []
    for b in stack_part:
        new += emit(b)
    for k, b in order:
        new += emit(b) + [f'local.set {k}']
    # a load can trap: every load of the window must still be done
    olds = [w.func.body[i][1] for i in w.idx]
    # a load can trap, and costs a memory access: every load of the window is still done, and no more of them
    ol, nl = [x for x in olds if '.load' in x], [x for x in new if '.load' in x]
    if not set(ol) <= set(nl) or len(nl) > len(ol):
        return None
    if (len(new), window_bytes(new)) < (old, window_bytes(olds)):
        return new
    return None


def closers(line):
    """the parentheses wasm2wat closes at the end of an instruction's line (the function's own, after its last
    instruction), which parse_wat leaves off the instruction"""
    s = line.split(' ;;')[0].rstrip()
    return ')' * (s.count(')') - s.count('(')) if s.endswith(')') and s.count('(') < s.count(')') else ''


def rewrite_wat(lines, wins):
    out = list(lines)
    for w in sorted(wins, key=lambda w: -w.func.body[w.idx[0]][0]):
        ns = [w.func.body[i][0] for i in w.idx]
        indent = re.match(r'^\s*', out[ns[0]]).group(0)
        tail = ''.join(closers(out[n]) for n in ns)      # a window ending a function keeps the function's ')'
        for n in ns[1:]:
            out[n] = None
        new = [indent + x for x in w.best] or [indent]
        new[-1] += tail
        out[ns[0]] = '\n'.join(new)
    return '\n'.join(x for x in out if x is not None and x.strip() != '')


# ---------------------------------------------------------------- commands

# wasm <-> text. Natively these are wabt's wasm2wat and wat2wasm; where there are no subprocesses (Pyodide in a
# browser) the page sets them to wabt.js with set_tools(), the same library, so the text is the same.
TOOLS = {}


def set_tools(wasm2wat=None, wat2wasm=None):
    """wasm2wat(bytes) -> text, wat2wasm(text) -> bytes; None keeps the native tool"""
    if wasm2wat is not None:
        TOOLS['wasm2wat'] = wasm2wat
    if wat2wasm is not None:
        TOOLS['wat2wasm'] = wat2wasm


def wasm_to_wat(data):
    if 'wasm2wat' in TOOLS:
        return TOOLS['wasm2wat'](bytes(data))
    with tempfile.NamedTemporaryFile(suffix='.wasm', delete=False) as fh:
        fh.write(bytes(data))
    try:
        return subprocess.run([tool('wasm2wat'), fh.name], capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(fh.name)


def wat_to_wasm(text):
    """the module wat2wasm --enable-all assembles from text; ValueError with its message if it fails"""
    if 'wat2wasm' in TOOLS:
        return bytes(TOOLS['wat2wasm'](text))
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, 'm.wat'), os.path.join(d, 'm.wasm')
        with open(src, 'w') as fh:
            fh.write(text)
        r = subprocess.run([tool('wat2wasm'), *wat2wasm_enable(), src, '-o', out], capture_output=True, text=True)
        if r.returncode:
            raise ValueError(r.stderr.strip()[:400])
        with open(out, 'rb') as fh:
            return fh.read()


def wat_of(module):
    """the text of a module: a path, or the module's bytes"""
    if isinstance(module, (bytes, bytearray, memoryview)):
        return wasm_to_wat(module)
    if 'wasm2wat' in TOOLS:
        with open(module, 'rb') as fh:
            return wasm_to_wat(fh.read())
    return subprocess.run([tool('wasm2wat'), module], capture_output=True, text=True, check=True).stdout


class WindowResult:
    """what window_search found: the windows it shortened (with their old and new text), the counts the CLI prints,
    and the rewritten module's text and bytes when asked for"""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def hit_rows(self):
        return [{'func': w.func.name, 'line': w.func.body[w.idx[0]][0] + 1,
                 'was': [w.func.body[i][1] for i in w.idx], 'now': list(w.best)} for w in self.hits]


def window_search(module, func='', max_size=5, seconds=2.0, limit=4000, budget=150.0, liveness_on=True,
                  bounds=True, write=False, progress=None):
    """santa wasm window on a module (a path or its bytes). write: also assemble the rewritten module (wat and
    wasm bytes, and the original's bytes through the same assembler, to compare sizes like with like).
    progress(searched, total, hits) is called after every window (the page shows it)."""
    global BOUNDS
    BOUNDS = bounds
    funcs, lines = parse_wat(wat_of(module))
    rng = random.Random(1)
    allw = [w for f in funcs if re.search(func, f.name) for w in windows(f, liveness(f) if liveness_on else None)]
    allw.sort(key=lambda w: -len(w.idx))
    t0 = time.time()
    hits = []
    searched = 0
    for w in allw[:limit]:
        if time.time() - t0 > budget:
            break
        searched += 1
        new = optimize_window(w, max_size, seconds, rng)
        if new is not None:
            w.best = new
            hits.append(w)
        if progress is not None:
            progress(searched, min(len(allw), limit), len(hits))
    r = WindowResult(funcs=funcs, lines=lines, windows=allw, hits=hits, searched=searched, seconds=time.time() - t0,
                     limit=limit, distinct=len(MEMO), stats=dict(STATS), bounds=bounds, liveness=liveness_on,
                     saved=sum(len(w.idx) - len(w.best) for w in hits),
                     bytes_saved=sum(window_bytes([w.func.body[i][1] for i in w.idx]) - window_bytes(w.best)
                                     for w in hits),
                     wat=None, wasm=None, base_wasm=None, write_error=None)
    if write and hits:
        r.wat = rewrite_wat(lines, hits)
        try:
            r.wasm = wat_to_wasm(r.wat)
            r.base_wasm = wat_to_wasm('\n'.join(lines))     # wat2wasm drops custom sections: compare like with like
        except ValueError as e:
            r.write_error = str(e)
    return r


def window_report(name, r, top=20):
    """the lines `santa wasm window` prints"""
    out = [f'{name}: {len(r.funcs)} functions, {len(r.windows)} straight-line windows of 3+ instructions '
           f'({sum(len(w.idx) for w in r.windows)} instructions), {r.searched} searched in {r.seconds:.0f} s'
           + (' (budget reached)' if r.searched < min(len(r.windows), r.limit) else '') + f', {r.distinct} distinct outputs',
           f'{len(r.hits)} window(s) shorter, {r.saved} instruction(s) and {r.bytes_saved} byte(s) fewer; every rewrite '
           f'proved equal by z3' + ('; dead locals (liveness) dropped' if r.liveness else '')]
    st = r.stats
    if r.bounds:
        out.append(f'bounds: {st["outputs"]} distinct outputs; {st["skipped_lower_bound"]} not searched (lower bound at '
                   f'the limit), {st["egraph_shorter"]} shortened by the e-graph ({st["limit_lowered"]} lowering the search '
                   f'limit, {st["egraph_proved_optimal"]} of them proved optimal by the lower bound), {st["enumerated"]} '
                   f'enumerated ({st["enumeration_hits"]} hits, {st["seconds_enumerating"]:.0f} s); {st["too_large"]} '
                   f'outputs over {HUGE} nodes as trees kept as they are')
    for w in sorted(r.hits, key=lambda w: len(w.best) - len(w.idx))[:top]:
        old = [w.func.body[i][1] for i in w.idx]
        out.append(f'\n  {w.func.name} line {w.func.body[w.idx[0]][0] + 1}: {len(old)} -> {len(w.best)}')
        out.append('    was: ' + '; '.join(old))
        out.append('    now: ' + '; '.join(w.best))
    return '\n'.join(out)


def cmd_window(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='santa wasm window')
    ap.add_argument('module')
    ap.add_argument('--func', default='')
    ap.add_argument('--max-size', type=int, default=5)
    ap.add_argument('--seconds', type=float, default=2.0, help='enumeration budget per output')
    ap.add_argument('--top', type=int, default=20)
    ap.add_argument('--write')
    ap.add_argument('--check')
    ap.add_argument('--limit', type=int, default=4000, help='windows examined at most')
    ap.add_argument('--budget', type=float, default=150, help='seconds in all; the longest windows go first')
    ap.add_argument('--no-liveness', action='store_true', help='keep every local a window writes')
    ap.add_argument('--no-bounds', action='store_true', help='enumerate every output up to its own size, as before '
                    '(no e-graph upper bound, no lower bound)')
    ap.add_argument('--cert', metavar='DIR', help='LRAT-certify every rewrite proof into DIR/window_certs.lean '
                    '(evidence: SAT-certified, encoding trusted; check with santa leancert)')
    a = ap.parse_args(argv)
    global PROOFS
    PROOFS = [] if a.cert else None
    r = window_search(a.module, a.func, a.max_size, a.seconds, a.limit, a.budget, not a.no_liveness,
                      not a.no_bounds, write=bool(a.write))
    print(window_report(a.module, r, a.top))
    if a.cert:
        from . import cert_sat
        res, text = cert_sat.certify_many(PROOFS, 'window_', None)
        PROOFS = None
        made = [x for x in res if x['ok']]
        print(f'\ncertificates: {len(made)} of {len(res)} distinct proofs ({sum(x["clauses"] for x in made)} clauses, '
              f'{sum(x["steps"] for x in made)} LRAT steps)')
        for x in res:
            if not x['ok']:
                print(f'  kept the z3 label: {x["claim"]}: {x["why"]}')
        if text:
            os.makedirs(a.cert, exist_ok=True)
            path = os.path.join(a.cert, 'window_certs.lean')
            with open(path, 'w') as fh:
                fh.write(text)
            print(f'wrote {path}; check it with: python3 -m santa leancert {path}')
    if a.write and r.hits:
        if r.write_error:
            print(f'wat2wasm failed: {r.write_error}')
            return 1
        with open(a.write, 'wb') as fh:
            fh.write(r.wasm)
        print(f'\nwrote {a.write}: {len(r.base_wasm)} -> {len(r.wasm)} bytes (both through wat2wasm, which drops '
              f'the custom sections of the {os.path.getsize(a.module)}-byte input)')
        if a.check:
            c = subprocess.run(a.check.replace('{wasm}', shlex.quote(a.write)), shell=True)
            print('check: ' + ('passed' if c.returncode == 0 else f'FAILED (exit {c.returncode})'))
            return c.returncode
    return 0


def timing(out):
    v = [int(x) for x in re.findall(r'^timing part \d+:\s*(\d+) ns', out, re.M)]
    return sum(v) if v else None


DEFAULT_FLAGS = ['(none)', '-O1', '-O2', '-O3', '-O4', '-Os', '-Oz', '-O3 --converge', '-O4 --converge',
                 '-O3 --flatten --rereloop -O3', '-O3 --low-memory-unused --fast-math', '-O3 --precompute-propagate -O3']


def bench_once(bench, module):
    b = subprocess.run(bench.replace('{wasm}', shlex.quote(module)), shell=True, capture_output=True, text=True)
    return timing(b.stdout)


def paired(bench, a, b, pairs=5):
    """alternating runs of two modules: (b faster in how many pairs, the median a/b ratio)"""
    wins, ratios = 0, []
    for _ in range(pairs):
        ta, tb = bench_once(bench, a), bench_once(bench, b)
        if ta and tb:
            wins += tb < ta
            ratios.append(ta / tb)
    ratios.sort()
    return wins, (ratios[len(ratios) // 2] if ratios else None), len(ratios)


def confirmed(wins, ratio, n, min_gain=1.03):
    return n > 0 and wins >= n - 1 and ratio is not None and ratio >= min_gain


EXPLAIN_PASSES = ['remove-unused-brs', 'optimize-instructions', 'code-folding', 'merge-blocks', 'simplify-locals',
                  'precompute-propagate', 'licm', 'inlining-optimizing', 'code-pushing', 'local-cse', 'merge-locals',
                  'optimize-added-constants-propagate', 'rse', 'vacuum', 'reorder-locals', 'coalesce-locals',
                  'dae-optimizing', 'flatten --rereloop', 'tuple-optimization', 'heap2local', 'pick-load-signs',
                  'simplify-globals-optimizing', 'once-reduction', 'directize', 'optimize-casts', 'gufa-optimizing']


def wat_funcs(wat):
    """function texts of a module, by index"""
    parts = wat.split('\n  (func ')
    head, funcs = parts[0], parts[1:]
    tail = ''
    if funcs:
        last = funcs[-1].split('\n  (', 1)
        funcs[-1] = last[0]
        tail = '\n  (' + last[1] if len(last) > 1 else ''
    return head, funcs, tail


def explain(module, winner_flags, base_flags, check, bench, pairs=5, passes=None, top=3):
    """why a wasm-opt flag set wins: (1) the functions whose winner version alone carries the gain (the base
    module with one function swapped in, timed against the base in alternating runs), with the change; (2)
    single passes after the base that reproduce it"""
    import difflib
    wo = tool('wasm-opt')
    tmp = tempfile.mkdtemp(prefix='santa_explain_')
    base, win = os.path.join(tmp, 'base.wasm'), os.path.join(tmp, 'win.wasm')
    for out_, fl in ((base, base_flags), (win, winner_flags)):
        if fl == '(none)':
            shutil.copy(module, out_)
        else:
            subprocess.run([wo, module, '-o', out_] + shlex.split(fl), check=True, capture_output=True)
    w0, r0, n0 = paired(bench, base, win, pairs)
    print(f'explain {winner_flags!r} against {base_flags!r}: winner faster in {w0} of {n0} pairs, '
          f'{r0:.2f}x' if r0 else 'explain: no timings')
    hb, fb, tb = wat_funcs(wat_of(base))
    hw, fw, tw = wat_funcs(wat_of(win))
    found = []
    if len(fb) != len(fw):
        print(f'  functions: {len(fb)} after {base_flags!r}, {len(fw)} after {winner_flags!r}: the flag sets '
              'inline or remove different functions, so no one-function swap; passes only')
    else:
        diff = [i for i in range(len(fb)) if fb[i] != fw[i]]
        print(f'  {len(diff)} of {len(fb)} functions differ; swapping each into the base alone:')
        for i in diff:
            hyb = os.path.join(tmp, f'h{i}.wasm')
            src = hb + ''.join('\n  (func ' + (fw[j] if j == i else fb[j]) for j in range(len(fb))) + tb
            open(hyb + '.wat', 'w').write(src)
            r = subprocess.run([tool('wat2wasm'), *wat2wasm_enable(), hyb + '.wat', '-o', hyb], capture_output=True, text=True)
            if r.returncode:
                continue
            w, ratio, n = paired(bench, base, hyb, pairs)
            mark = 'carries it' if confirmed(w, ratio, n) else ''
            print(f'    func {fb[i].split()[0]}: {ratio:.2f}x ({w} of {n} pairs) {mark}' if ratio else
                  f'    func {i}: no timing')
            if mark:
                found.append((ratio, i))
        for ratio, i in sorted(found, reverse=True)[:top]:
            d = list(difflib.unified_diff(fb[i].split('\n'), fw[i].split('\n'), lineterm='', n=1))
            print(f'\n  func {fb[i].split()[0]} ({ratio:.2f}x), {base_flags!r} -> {winner_flags!r}:')
            print('\n'.join('    ' + x for x in d[2:42]) + ('\n    ...' if len(d) > 42 else ''))
    hits = []
    for ps in (passes or EXPLAIN_PASSES):
        out = os.path.join(tmp, 'p.wasm')
        r = subprocess.run([wo, base, '-o', out] + [f'--{x}' if not x.startswith('-') else x for x in ps.split()],
                           capture_output=True, text=True)
        if r.returncode or open(out, 'rb').read() == open(base, 'rb').read():
            continue
        c = subprocess.run(check.replace('{wasm}', shlex.quote(out)), shell=True, capture_output=True)
        if c.returncode:
            print(f'    pass {ps}: WRONG ANSWERS')
            continue
        w, ratio, n = paired(bench, base, out, max(3, pairs - 2))
        if confirmed(w, ratio, n):
            hits.append((ratio, ps))
    print('  single passes after the base that reproduce a gain: ' +
          (', '.join(f'{ps} {r:.2f}x' for r, ps in sorted(hits, reverse=True)) if hits else 'none'))
    shutil.rmtree(tmp, ignore_errors=True)
    return found, hits


def cmd_opt(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='santa wasm opt')
    ap.add_argument('module')
    ap.add_argument('--check', required=True)
    ap.add_argument('--bench', required=True)
    ap.add_argument('--flags', help='";"-separated flag sets (default: a dozen -O levels and passes)')
    ap.add_argument('--runs', type=int, default=7)
    ap.add_argument('--keep', help='write the fastest module that passed here')
    ap.add_argument('--pairs', type=int, default=5, help='alternating runs that confirm the best flag set')
    ap.add_argument('--explain', action='store_true',
                    help='then locate the gain: one-function swaps and single passes (against --explain-base)')
    ap.add_argument('--explain-base', default='-O3')
    a = ap.parse_args(argv)
    flags = a.flags.split(';') if a.flags else DEFAULT_FLAGS
    wo = tool('wasm-opt')
    tmp = tempfile.mkdtemp(prefix='santa_wasmopt_')
    rows = []
    for i, fl in enumerate(flags):
        out = os.path.join(tmp, f'm{i}.wasm')
        if fl == '(none)':
            shutil.copy(a.module, out)
        else:
            r = subprocess.run([wo, a.module, '-o', out] + shlex.split(fl), capture_output=True, text=True)
            if r.returncode:
                rows.append((fl, None, None, 'wasm-opt: ' + r.stderr.strip().split('\n')[-1][:100]))
                continue
        r = subprocess.run(a.check.replace('{wasm}', shlex.quote(out)), shell=True, capture_output=True, text=True)
        if r.returncode:
            rows.append((fl, os.path.getsize(out), None, 'WRONG ANSWERS'))
            continue
        best = None
        for _ in range(a.runs):
            b = subprocess.run(a.bench.replace('{wasm}', shlex.quote(out)), shell=True, capture_output=True, text=True)
            t = timing(b.stdout)
            if t is not None:
                best = t if best is None else min(best, t)
        rows.append((fl, os.path.getsize(out), best, 'ok' if best is not None else 'no timing lines'))
        print(f'  {fl:40s} {os.path.getsize(out):8d} bytes  ' + (f'{best:10d} ns' if best else rows[-1][3]),
              file=sys.stderr, flush=True)
    base = next((r[2] for r in rows if r[0] == '(none)' and r[2]), None)
    print(f'{a.module}: wasm-opt flag sets, answers checked, sum of the parts\' median ns, best of {a.runs}')
    print(f'  {"flags":40s} {"bytes":>8s} {"ns":>10s}  {"vs input":>8s}')
    for fl, sz, t, st in sorted(rows, key=lambda r: (r[2] is None, r[2] or 0)):
        rel = f'{base / t:7.2f}x' if base and t else ''
        print(f'  {fl:40s} {sz if sz else "":>8} {t if t else st:>10}  {rel:>8}')
    ok = [r for r in rows if r[2]]
    best = min(ok, key=lambda r: r[2]) if ok else None
    if best and best[0] != '(none)':
        bmod = os.path.join(tmp, f'm{flags.index(best[0])}.wasm')
        w, ratio, n = paired(a.bench, a.module, bmod, a.pairs)
        verdict = 'confirmed' if confirmed(w, ratio, n) else 'NOT confirmed (noise)'
        print(f'best {best[0]!r}: {verdict}: faster in {w} of {n} alternating pairs, median {ratio:.2f}x' if ratio
              else f'best {best[0]!r}: no paired timings')
        if a.explain and confirmed(w, ratio, n):
            explain(a.module, best[0], a.explain_base if a.explain_base != best[0] else '(none)', a.check, a.bench,
                    a.pairs)
    if ok and a.keep:
        fl = min(ok, key=lambda r: r[2])[0]
        shutil.copy(os.path.join(tmp, f'm{flags.index(fl)}.wasm'), a.keep)
        print(f'kept {fl} as {a.keep}')
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


def cmd_stats(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='santa wasm stats')
    ap.add_argument('module')
    ap.add_argument('--top', type=int, default=15)
    a = ap.parse_args(argv)
    funcs, _ = parse_wat(wat_of(a.module))
    named = sum(1 for f in funcs if f.name.startswith('$'))
    mix = {}
    rows = []
    for f in funcs:
        ws = windows(f)
        straight = sum(len(w.idx) for w in ws)
        simd = sum(1 for _, s in f.body if s.startswith(('v128', 'i8x16', 'i16x8', 'i32x4', 'i64x2', 'f32x4', 'f64x2')))
        for _, s in f.body:
            k = s.split()[0].split('.')[0]
            mix[k] = mix.get(k, 0) + 1
        rows.append((len(f.body), f.name, straight, simd))
    tot = sum(r[0] for r in rows)
    print(f'{a.module}: {os.path.getsize(a.module)} bytes, {len(funcs)} functions ({named} named; bench/wasm.sh keeps '
          f'the name section), {tot} instructions')
    print('  ' + ', '.join(f'{k} {v}' for k, v in sorted(mix.items(), key=lambda kv: -kv[1])[:12]))
    print(f'  {"instrs":>7s} {"straight":>8s} {"simd":>5s}  function')
    for n, name, st, sd in sorted(rows, reverse=True)[:a.top]:
        print(f'  {n:7d} {st:8d} {sd:5d}  {name}')
    return 0


# ---------------------------------------------------------------- synth -> WAT

# single WebAssembly instructions. synth's shl / shr / sar give 0 (or the sign) for amounts of the width or
# more, as x86 and AArch64 do; WebAssembly takes the amount mod the width: shlm / shrm / sarm, not those
WASM_OPS = 'add,sub,and,or,xor,mul,shli,shri,sari,shlm,shrm,sarm,rotl,rotr,lzcnt,ctz,popcnt,eqz,ltu,eq'
OPMAP = {'add': 'add', 'sub': 'sub', 'and': 'and', 'or': 'or', 'xor': 'xor', 'mul': 'mul', 'shli': 'shl',
         'shri': 'shr_u', 'sari': 'shr_s', 'shlm': 'shl', 'shrm': 'shr_u', 'sarm': 'shr_s', 'rotl': 'rotl',
         'rotr': 'rotr', 'lzcnt': 'clz', 'ctz': 'ctz', 'popcnt': 'popcnt', 'eqz': 'eqz', 'ltu': 'lt_u',
         'lts': 'lt_s', 'eq': 'eq', 'ne': 'ne'}
UNARY_W = ('lzcnt', 'ctz', 'popcnt', 'eqz')


def prog_to_wat(prog, n_in, W, name='f'):
    """a santa synth program as a WAT function: each value used once, right after it is made, stays on the
    stack; the others go through locals"""
    T = 'i32' if W == 32 else 'i64'
    uses = {}
    for k, (op, i, j, c) in enumerate(prog):
        for x in ((i,) if op in UNARY_W + ('not', 'neg', 'shli', 'shri', 'sari') else (i, j)):
            if x >= 0:
                uses[x] = uses.get(x, 0) + 1
    body = []
    on_stack = None
    for k, (op, i, j, c) in enumerate(prog):
        v = n_in + k

        def fetch(x, const):
            nonlocal on_stack
            if x == -1:
                return [f'{T}.const {_s(const & ((1 << W) - 1), W)}']
            if on_stack == x:
                on_stack = None
                return []
            return [f'local.get {x}']
        if op in ('shli', 'shri', 'sari'):
            code = fetch(i, c) + [f'{T}.const {c & (W - 1)}', f'{T}.{OPMAP[op]}']
        elif op in UNARY_W:
            code = fetch(i, c) + [f'{T}.{OPMAP[op]}']
        elif op == 'not':
            code = fetch(i, c) + [f'{T}.const -1', f'{T}.xor']
        elif op == 'andn':
            code = fetch(i, c) + fetch(j, c) + [f'{T}.const -1', f'{T}.xor', f'{T}.and']
        elif op == 'neg':
            code = [f'{T}.const 0'] + fetch(i, c) + [f'{T}.sub']
        else:
            code = fetch(i, c) + fetch(j, c) + [f'{T}.{OPMAP[op]}']
        assert on_stack is None, 'a value left for this op was not its first operand'
        body += code
        last = k == len(prog) - 1
        nxt = prog[k + 1] if not last else None
        if not last:
            if uses.get(v, 0) == 1 and nxt[1] == v and nxt[0] != 'neg':
                on_stack = v
            else:
                body.append(f'local.set {v}')
    locs = ' '.join([T] * (len(prog) - 1))
    params = ' '.join([T] * n_in)
    wat = (f'(module\n  (func ${name} (export "{name}") (param {params}) (result {T})' +
           (f'\n    (local {locs})' if locs else '') + '\n    ' + '\n    '.join(body) + '))\n')
    return wat, len(body)


def cmd_synth(argv):
    import argparse
    from . import synth as S
    ap = argparse.ArgumentParser(prog='santa wasm synth')
    ap.add_argument('spec', choices=sorted(S.SPECS))
    ap.add_argument('--ops', default=WASM_OPS)
    ap.add_argument('--width', type=int, default=32, choices=(32, 64))
    ap.add_argument('--min-len', type=int, default=1)
    ap.add_argument('--max-len', type=int, default=6)
    ap.add_argument('--timeout', type=int, default=None, help='z3 ms per query')
    ap.add_argument('--out')
    ap.add_argument('--bytes', action='store_true',
                    help='at --max-len, the program of fewest code bytes (constants cost their LEB128 length)')
    from . import par
    par.add_flag(ap)
    a = ap.parse_args(argv)
    par.use_flag(a)
    bad = [o for o in a.ops.split(',') if o not in OPMAP and o not in ('not', 'andn', 'neg')]
    if bad:
        print(f'not single WebAssembly instructions here: {", ".join(bad)}')
        return 2
    spec = S.SPECS[a.spec]
    # instruction cost of each op in WebAssembly: one, plus the extra instructions of not / andn / neg and the
    # i32.const of an immediate shift (constant operands of other ops are a const too, but CEGIS can't see that)
    cost = {o: 1 for o in a.ops.split(',')}
    cost.update({'not': 2, 'neg': 2, 'andn': 3, 'shli': 2, 'shri': 2, 'sari': 2})
    prog, proofs = S.cegis(spec, a.ops.split(','), W=a.width, min_len=a.min_len, max_len=a.max_len,
                           timeout_ms=a.timeout, cost=cost if a.bytes else None)
    if prog is None:
        print(f'{a.spec}: no program up to length {a.max_len} over {a.ops}')
        return 1
    wat, n = prog_to_wat(prog, spec['inputs'], a.width)
    body = [x.strip() for x in wat.split('\n') if x.startswith('    ') and not x.strip().startswith('(local')]
    print(f'{a.spec}: {len(prog)} ops, {n} WebAssembly instructions, {window_bytes([x.rstrip(")") for x in body])} '
          f'bytes of code')
    print(wat)
    if a.out:
        with open(a.out, 'w') as fh:
            fh.write(wat)
    return engine_check(wat, spec, a.width)


def engine_check(wat, spec, W):
    """assemble and run the function in wasmtime on every input of the spec's domain"""
    try:
        import wasmtime
    except ImportError:
        print('engine check skipped: uv run --with wasmtime santa wasm ...')
        return 0
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, 'f.wat'), os.path.join(d, 'f.wasm')
        open(src, 'w').write(wat)
        r = subprocess.run([tool('wat2wasm'), src, '-o', out], capture_output=True, text=True)
        if r.returncode:
            print('wat2wasm: ' + r.stderr.strip()[:300])
            return 1
        eng = wasmtime.Engine()
        store = wasmtime.Store(eng)
        inst = wasmtime.Instance(store, wasmtime.Module.from_file(eng, out), [])
        f = inst.exports(store)['f']
        n = bad = 0
        mask = (1 << W) - 1
        dom = spec['domain']() if 'domain' in spec else None
        if dom is None:
            rng = random.Random(7)
            dom = (tuple(rng.getrandbits(W) for _ in range(spec['inputs'])) for _ in range(20000))
        for x in dom:
            care = spec.get('care', mask)                      # the bits the spec defines
            got = f(store, *[_s(v & mask, W) for v in x]) & care
            n += 1
            if got != spec['py'](*x) & care:
                bad += 1
        print(f'wasmtime: {n} inputs, {bad} wrong ({os.path.getsize(out)} bytes)')
        return 1 if bad else 0


# ---------------------------------------------------------------- port finder

ARCH = re.compile(r'__aarch64__|__ARM_NEON|__ARM_FEATURE|__SSE\w*|__AVX\w*|__x86_64__|__i386__|__BMI\w*|__POPCNT__')
WASM = re.compile(r'__wasm')
FUNC = re.compile(r'^(?:static\s+|inline\s+|extern\s+)*[A-Za-z_][\w\s\*]*?\b([A-Za-z_]\w*)\s*\([^;]*$')


def c_closure(path, seen=None):
    """a C file and the files it #includes with quotes, recursively"""
    seen = [] if seen is None else seen
    path = os.path.normpath(path)
    if path in seen or not os.path.exists(path):
        return seen
    seen.append(path)
    for line in open(path, errors='replace'):
        m = re.match(r'\s*#\s*include\s+"([^"]+)"', line)
        if m:
            c_closure(os.path.join(os.path.dirname(path), m.group(1)), seen)
    return seen


def port_sites(path):
    """preprocessor chains that choose a native SIMD / assembly path (aarch64, SSE, AVX, ...) with no
    WebAssembly branch: each with its lines, conditions, the function it is in, and what the wasm build gets
    (the #else, or nothing)"""
    lines = open(path, errors='replace').read().split('\n')
    out, stack = [], []
    func = None
    for i, line in enumerate(lines):                         # a native intrinsics header outside any #if
        m = re.match(r'\s*#\s*include\s*<(arm_neon\.h|immintrin\.h|emmintrin\.h|x86intrin\.h)>', line)
        if m:
            depth = 0
            for x in lines[:i]:
                d = re.match(r'\s*#\s*(if|ifdef|ifndef|endif)\b', x)
                if d:
                    depth += -1 if d.group(1) == 'endif' else 1
            if depth <= 0:
                out.append({'file': path, 'line': i + 1, 'end': len(lines), 'func': None,
                            'paths': [m.group(1)], 'else': False, 'lines': len(lines), 'whole': True})
    for i, line in enumerate(lines):
        if not line.startswith((' ', '\t', '#', '/', '*', '}')) and line.strip():
            m = FUNC.match(line)
            if m:
                func = m.group(1)
        d = re.match(r'\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)', line)
        if not d:
            continue
        kind, cond = d.group(1), d.group(2).split('//')[0].split('/*')[0].strip()
        if kind in ('if', 'ifdef', 'ifndef'):
            stack.append({'start': i + 1, 'conds': [cond], 'else': None, 'func': func, 'body': 0})
        elif kind == 'elif' and stack:
            stack[-1]['conds'].append(cond)
        elif kind == 'else' and stack:
            stack[-1]['else'] = i + 1
        elif kind == 'endif' and stack:
            g = stack.pop()
            text = ' '.join(g['conds'])
            body = [x for x in lines[g['start']:i] if x.strip() and not x.lstrip().startswith(('#', '//'))]
            if ARCH.search(text) and not WASM.search(text) and len(body) >= 3 and g['func'] != 'main':
                out.append({'file': path, 'line': g['start'], 'end': i + 1, 'func': g['func'],
                            'paths': sorted(set(ARCH.findall(text))), 'else': g['else'] is not None,
                            'lines': i + 1 - g['start']})
    return out


def find_ports(paths):
    sites = []
    for p in paths:
        for f in c_closure(p):
            sites += port_sites(f)
    seen, uniq = set(), []
    for s_ in sites:
        k = (s_['file'], s_['line'])
        if k not in seen:
            seen.add(k)
            uniq.append(s_)
    return uniq


def describe_port(s_, root=None):
    f = os.path.relpath(s_['file'], root) if root else s_['file']
    if s_.get('whole'):
        return f'{f}: the whole file (includes <{s_["paths"][0]}> unconditionally)'
    return (f'{f}:{s_["line"]}-{s_["end"]}' + (f' in {s_["func"]}' if s_['func'] else '') +
            f' ({", ".join(s_["paths"])}; ' + ('wasm takes the #else' if s_['else'] else 'wasm gets nothing') + ')')


def cmd_ports(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='santa wasm ports')
    ap.add_argument('files', nargs='+', help='C files or santa.json manifests (their solution and its includes)')
    a = ap.parse_args(argv)
    paths, root = [], None
    for f in a.files:
        if f.endswith('.json'):
            from . import manifest as M
            m = M.load(f)
            root = m.root
            paths.append(m.file(m.get('solution') or m['sources'][0]))
        else:
            paths.append(f)
    sites = find_ports(paths)
    print(f'{len(sites)} native SIMD / assembly site(s) without a WebAssembly branch')
    for s_ in sites:
        print('  ' + describe_port(s_, root))
    return 0


def main(argv):
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__.strip())
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd in ('prove', 'prove-c'):
        from . import wasm_sym
        return wasm_sym.cmd_prove(rest, from_c=cmd == 'prove-c')
    fn = {'window': cmd_window, 'opt': cmd_opt, 'stats': cmd_stats, 'synth': cmd_synth, 'ports': cmd_ports}.get(cmd)
    if cmd in ('superan', 'eqsat'):
        from . import superan
        return {'superan': superan.cmd_superan, 'eqsat': superan.cmd_eqsat}[cmd](rest)
    if cmd in ('profile', 'cpuprof', 'engine', 'gap'):
        from . import wasm_prof
        return {'profile': wasm_prof.cmd_profile, 'cpuprof': wasm_prof.cmd_cpuprof, 'engine': wasm_prof.cmd_engine,
                'gap': wasm_prof.cmd_gap}[cmd](rest)
    if not fn:
        print(f'santa wasm: unknown subcommand {cmd} (window, opt, stats, synth, prove, prove-c)')
        return 2
    return fn(rest)
