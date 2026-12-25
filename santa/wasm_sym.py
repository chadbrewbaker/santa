"""santa wasm prove: z3 semantics of straight-line WebAssembly, SIMD128 included.  AI-assisted (Claude), human
review required.

    santa wasm prove MODULE.wasm --spec FILE.py:NAME [--func EXPORT] [--timeout MS]
    santa wasm prove-c KERNEL.c --spec FILE.py:NAME [--cflags "..."]     (builds the kernel module first)

A kernel is an exported function whose control flow is fixed by its constant arguments (a step of a SIMD loop,
a routine for one constant kind of operation, a loop of a constant trip count): branches, loops, br_table and
calls are followed when their conditions simplify to constants. The interpreter runs its body over z3 terms: i32/i64,
v128 as 128-bit vectors (every lane op of the SIMD proposal that integer code uses), memory as a byte array
holding the module's data segments, globals at their initial values. The spec says what the arguments are and
what must hold afterwards:

    SPEC = {
        'args': [('in', 'c', 16), ('in', 'v', 16), ('out', 'rep', 16), ('i32', 'lim')],   # buffers and scalars
        'pre':  lambda e: z3.ULE(e['lim'], 16),                     # optional: what the caller guarantees
        'post': lambda e, out, ret: z3.And(...),                    # what the kernel must do
    }

e['c'] is a list of 8-bit terms (an 'in' buffer), e['lim'] a 32-bit term; out['rep'] is what the kernel left in
that buffer (8-bit terms; an 'inout' buffer is both); ret is the result (None for void). 'post' may also be
given as 'expect': lambda e: {'rep': [terms...], 'ret': term} for equalities. The proof is for every value of
every input byte and scalar that satisfies 'pre': "verified by Z3", or a counterexample with its bytes.
"""
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

import z3

from . import wasm as W
from . import canary

SHAPE = {'i8x16': (8, 16), 'i16x8': (16, 8), 'i32x4': (32, 4), 'i64x2': (64, 2)}


class Unsupported(Exception):
    pass


class Fork(Exception):
    def __init__(self, cond):
        self.cond = cond


# ---------------------------------------------------------------- lanes

def lanes(v, w):
    return [z3.Extract(w * i + w - 1, w * i, v) for i in range(128 // w)]


def pack(ls):
    return z3.simplify(z3.Concat(*reversed(ls))) if len(ls) > 1 else ls[0]


def ones(w):
    return z3.BitVecVal((1 << w) - 1, w)


def mask(c, w):
    return z3.If(c, ones(w), z3.BitVecVal(0, w))


def sat_s(x, w, ow):          # x is wide (ow > w bits): clamp to signed w
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    return z3.Extract(w - 1, 0, z3.If(x < lo, z3.BitVecVal(lo, ow), z3.If(x > hi, z3.BitVecVal(hi, ow), x)))


def sat_u(x, w, ow, signed_in=True):
    hi = (1 << w) - 1
    lt0 = (x < 0) if signed_in else z3.BoolVal(False)
    return z3.Extract(w - 1, 0, z3.If(lt0, z3.BitVecVal(0, ow),
                                      z3.If(z3.UGT(x, hi) if not signed_in else x > hi, z3.BitVecVal(hi, ow), x)))


LANE_BIN = {
    'add': lambda a, b, w: a + b, 'sub': lambda a, b, w: a - b, 'mul': lambda a, b, w: a * b,
    'min_s': lambda a, b, w: z3.If(a < b, a, b), 'min_u': lambda a, b, w: z3.If(z3.ULT(a, b), a, b),
    'max_s': lambda a, b, w: z3.If(a > b, a, b), 'max_u': lambda a, b, w: z3.If(z3.UGT(a, b), a, b),
    'avgr_u': lambda a, b, w: z3.Extract(w - 1, 0, z3.LShR(z3.ZeroExt(1, a) + z3.ZeroExt(1, b) + 1, 1)),
    'add_sat_s': lambda a, b, w: sat_s(z3.SignExt(1, a) + z3.SignExt(1, b), w, w + 1),
    'sub_sat_s': lambda a, b, w: sat_s(z3.SignExt(1, a) - z3.SignExt(1, b), w, w + 1),
    'add_sat_u': lambda a, b, w: sat_u(z3.ZeroExt(1, a) + z3.ZeroExt(1, b), w, w + 1, signed_in=False),
    'sub_sat_u': lambda a, b, w: z3.If(z3.ULT(a, b), z3.BitVecVal(0, w), a - b),
    'eq': lambda a, b, w: mask(a == b, w), 'ne': lambda a, b, w: mask(a != b, w),
    'lt_s': lambda a, b, w: mask(a < b, w), 'lt_u': lambda a, b, w: mask(z3.ULT(a, b), w),
    'gt_s': lambda a, b, w: mask(a > b, w), 'gt_u': lambda a, b, w: mask(z3.UGT(a, b), w),
    'le_s': lambda a, b, w: mask(a <= b, w), 'le_u': lambda a, b, w: mask(z3.ULE(a, b), w),
    'ge_s': lambda a, b, w: mask(a >= b, w), 'ge_u': lambda a, b, w: mask(z3.UGE(a, b), w),
    'q15mulr_sat_s': lambda a, b, w: sat_s((z3.SignExt(16, a) * z3.SignExt(16, b) + 0x4000) >> 15, 16, 32),
}
LANE_UN = {
    'neg': lambda a, w: -a, 'abs': lambda a, w: z3.If(a < 0, -a, a),
    'popcnt': lambda a, w: W.z_un('popcnt', a, w),
}


# ---------------------------------------------------------------- module parsing

def unescape(s):
    out, i = bytearray(), 0
    while i < len(s):
        if s[i] == '\\':
            if re.match(r'[0-9a-fA-F]{2}', s[i + 1:i + 3]):
                out.append(int(s[i + 1:i + 3], 16))
                i += 3
                continue
            out.append(ord({'n': '\n', 't': '\t', '"': '"', "'": "'", '\\': '\\'}.get(s[i + 1], s[i + 1])))
            i += 2
            continue
        out += s[i].encode()
        i += 1
    return bytes(out)


class Module:
    def __init__(self, path):
        self.text = W.wat_of(path)
        self.funcs, self.lines = W.parse_wat(self.text)
        self.data = []                                       # (address, bytes)
        for m in re.finditer(r'\(data (?:\$\S+ |\(;\d+;\) )?\(i32\.const (-?\d+)\) ((?:"(?:[^"\\]|\\.)*"\s*)+)\)', self.text):
            blob = b''.join(unescape(x) for x in re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(2)))
            self.data.append((int(m.group(1)) & 0xffffffff, blob))
        self.globals, self.global_names = {}, {}
        for i, m in enumerate(re.finditer(r'\(global (\$\S+ |\(;\d+;\) )?\((?:mut )?(i32|i64)\) \((?:i32|i64)\.const (-?\d+)\)\)', self.text)):
            self.globals[i] = (m.group(2), int(m.group(3)))
            if m.group(1) and m.group(1).startswith('$'):
                self.global_names[m.group(1).strip()] = i       # unstripped modules name their globals
        self.n_imports = len(re.findall(r'^\s*\(import "[^"]*" "[^"]*" \(func', self.text, re.M))
        mm = re.search(r'\(memory (?:\$\S+ |\(;\d+;\) )?(\d+)', self.text)
        self.pages = int(mm.group(1)) if mm else 1

    def result_of(self, f):
        line = self.lines[f.start]
        return bool(re.search(r'\(result ', line))

    def func(self, export):
        m = re.search(r'\(export "' + re.escape(export) + r'" \(func (\$[^\s)]+|\d+)\)\)', self.text)
        if not m:
            raise SystemExit(f'no exported function {export}')
        ref = m.group(1)
        for k, f in enumerate(self.funcs):
            if f.name == ref or (ref.isdigit() and k == int(ref) - self.n_imports):
                return f
        raise SystemExit(f'function {ref} not found')


# ---------------------------------------------------------------- the interpreter

class Machine:
    def gidx(self, ref):
        return self.mod.global_names[ref] if ref.startswith('$') else int(ref)

    def __init__(self, mod):
        self.mod = mod
        mem = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
        for addr, blob in mod.data:
            for i, b in enumerate(blob):
                if b:
                    mem = z3.Store(mem, z3.BitVecVal(addr + i, 32), z3.BitVecVal(b, 8))
        self.mem = mem
        self.globals = {i: z3.BitVecVal(v, W.WIDTH[t]) for i, (t, v) in mod.globals.items()}
        self.budget = 2_000_000
        self.matches = {}
        self.assume = None

    def load(self, addr, n):
        bs = [z3.Select(self.mem, addr + i) for i in range(n)]
        return z3.simplify(z3.Concat(*reversed(bs))) if n > 1 else bs[0]

    def store(self, addr, val, n):
        for i in range(n):
            self.mem = z3.Store(self.mem, addr + i, z3.Extract(8 * i + 7, 8 * i, val))

    def run(self, f, args, depth=0):
        """execute f; control flow must be decided by values that simplify to constants (the kernel's
        constant arguments, trip counts): symbolic data flows, a symbolic branch is Unsupported"""
        if depth > 32:
            raise Unsupported('call depth over 32')
        types = f.types
        locs = {}
        for i, t in enumerate(types):
            locs[i] = args[i] if i < len(args) else z3.BitVecVal(0, 128 if t == 'v128' else W.WIDTH.get(t, 32))
        body = [(n, re.sub(r'\s*\(;.*?;\)', '', ln).strip()) for n, ln in f.body]
        match = self._match(f, body)
        st, labels = [], []                                  # labels: (kind, start, end, height, arity)
        pc = 0
        while pc < len(body):
            self.budget -= 1
            if self.budget < 0:
                raise Unsupported('over the step budget (a loop with a symbolic or huge trip count?)')
            n, line = body[pc]
            parts = line.split()
            if not parts:
                pc += 1
                continue
            op = parts[0]
            if op == 'nop':
                pc += 1
                continue
            if op in ('block', 'loop', 'if'):
                arity = len(re.findall(r'\(result ([^)]*)\)', line)[0].split()) if '(result' in line else 0
                if op == 'if':
                    c = self.concrete(st.pop(), n, line)
                    labels.append(('if', pc, match[pc][1], len(st), arity))
                    if not c:                                # to the else-arm, or past the end
                        pc = match[pc][0] + 1 if match[pc][0] is not None else match[pc][1]
                        continue
                else:
                    labels.append((op, pc, match[pc][1], len(st), arity))
                pc += 1
                continue
            if op == 'else':                                 # the then-arm ran to its end: leave the if
                pc = labels[-1][2]
                continue
            if op == 'end':
                if labels:
                    labels.pop()
                pc += 1
                continue
            if op in ('br', 'br_if', 'br_table'):
                if op == 'br_if' and not self.concrete(st.pop(), n, line):
                    pc += 1
                    continue
                if op == 'br_table':
                    targets = [int(x) for x in parts[1:] if x.isdigit()]
                    i = self.concrete(st.pop(), n, line, exact=True)
                    lab = targets[min(i, len(targets) - 1)]
                else:
                    lab = int(parts[1])
                if lab >= len(labels):                      # to the function's own label: return
                    break
                kind, start, end_, height, arity = labels[-1 - lab]
                vals = st[len(st) - (0 if kind == 'loop' else arity):] if arity or kind != 'loop' else []
                del st[height:]
                if kind == 'loop':
                    del labels[len(labels) - lab:]
                    pc = start + 1
                else:
                    st.extend(vals)
                    del labels[len(labels) - 1 - lab:]
                    pc = end_ + 1
                continue
            if op == 'return':
                break
            if op == 'call':
                if parts[1].isdigit():
                    ix = int(parts[1]) - self.mod.n_imports
                    if ix < 0:
                        raise Unsupported(f'line {n + 1}: {line}: a call to an import')
                    callee = self.mod.funcs[ix]
                else:
                    callee = next(g for g in self.mod.funcs if g.name == parts[1])
                np_ = len(callee.params)
                a = st[len(st) - np_:] if np_ else []
                del st[len(st) - np_:]
                r = self.run(callee, a, depth + 1)
                if self.mod.result_of(callee) and r is not None:
                    st.append(r)
                pc += 1
                continue
            if op in ('call_indirect', 'unreachable'):
                raise Unsupported(f'line {n + 1}: {line}')
            self.step(op, parts, st, locs, n, line)
            pc += 1
        return st[-1] if st else None

    def concrete(self, v, n, line, exact=False):
        """a branch value: a constant, or decided by the path's assumptions, else Fork (the prover splits).
        exact (br_table): the value itself must be fixed; otherwise zero / nonzero is enough"""
        v = z3.simplify(v)
        if z3.is_bv_value(v):
            return v.as_long()
        if self.assume is None:
            raise Unsupported(f'line {n + 1}: {line}: a branch on a symbolic value')
        sv = z3.Solver()
        sv.add(self.assume)
        if sv.check() != z3.sat:
            raise Unsupported(f'line {n + 1}: an infeasible path')
        x = sv.model().eval(v, model_completion=True).as_long()
        if exact:
            sv.add(v != x)
            if sv.check() == z3.unsat:
                return x
            raise Fork(v == x)
        sv.add((v == 0) if x else (v != 0))
        if sv.check() == z3.unsat:
            return x
        raise Fork(v != 0)

    def _match(self, f, body):
        """for each block/loop/if: (its else, its end)"""
        if f.name in self.matches:
            return self.matches[f.name]
        out, stack = {}, []
        for i, (n, line) in enumerate(body):
            op = line.split()[0] if line else ''
            if op in ('block', 'loop', 'if'):
                stack.append(i)
                out[i] = [None, None]
            elif op == 'else':
                out[stack[-1]][0] = i
            elif op == 'end' and stack:
                out[stack.pop()][1] = i
        self.matches[f.name] = out
        return out

    def step(self, op, parts, st, locs, n, line):
        def pop():
            return st.pop()
        imm = dict(p.split('=') for p in parts[1:] if '=' in p)
        off = int(imm.get('offset', '0'), 0)
        if op == 'local.get':
            st.append(locs[int(parts[1])])
            return
        if op == 'local.set':
            locs[int(parts[1])] = pop()
            return
        if op == 'local.tee':
            locs[int(parts[1])] = st[-1]
            return
        if op == 'global.get':
            st.append(self.globals[self.gidx(parts[1])])
            return
        if op == 'global.set':
            self.globals[self.gidx(parts[1])] = pop()
            return
        if op == 'drop':
            pop()
            return
        if op == 'select':
            c, b, a = pop(), pop(), pop()
            st.append(z3.If(c != 0, a, b))
            return
        if op == 'memory.fill':
            ln, val, dst = pop(), pop(), pop()
            ln = z3.simplify(ln)
            if not z3.is_bv_value(ln):
                raise Unsupported(f'line {n + 1}: memory.fill of a symbolic length')
            for i in range(ln.as_long()):
                self.mem = z3.Store(self.mem, dst + i, z3.Extract(7, 0, val))
            return
        if op == 'memory.copy':
            ln, src, dst = pop(), pop(), pop()
            ln = z3.simplify(ln)
            if not z3.is_bv_value(ln):
                raise Unsupported(f'line {n + 1}: memory.copy of a symbolic length')
            vals = [z3.Select(self.mem, src + i) for i in range(ln.as_long())]
            for i, v in enumerate(vals):
                self.mem = z3.Store(self.mem, dst + i, v)
            return
        m = re.match(r'^(i32|i64)\.load(8|16|32)?(_[su])?$', op)
        if m:
            T, sz, sg = m.groups()
            Wd = W.WIDTH[T]
            nb = int(sz or Wd) // 8
            v = self.load(pop() + off, nb)
            if nb * 8 < Wd:
                v = (z3.SignExt if sg == '_s' else z3.ZeroExt)(Wd - nb * 8, v)
            st.append(v)
            return
        m = re.match(r'^(i32|i64)\.store(8|16|32)?$', op)
        if m:
            T, sz = m.groups()
            v, a = pop(), pop()
            nb = int(sz or W.WIDTH[T]) // 8
            self.store(a + off, z3.Extract(nb * 8 - 1, 0, v), nb)
            return
        if op.startswith('v128.') or op.split('.')[0] in SHAPE:
            v = self.simd(op, parts, st, off, n, line)
            if v is not None:
                st.append(v)
            return
        if op in W.CONV:
            st.append(W.z_conv(op, pop()))
            return
        m = W.PURE.match(op)
        if m:
            T, name = m.groups()
            Wd = W.WIDTH[T]
            if name == 'const':
                st.append(z3.BitVecVal(W._imm_int(parts[1]) & ((1 << Wd) - 1), Wd))
                return
            if name in W.BIN:
                b, a = pop(), pop()
                st.append(W.z_bin(name, a, b, Wd))
                return
            if name in W.UN:
                st.append(W.z_un(name, pop(), Wd))
                return
            if name in ('div_u', 'rem_u', 'div_s', 'rem_s'):
                b, a = pop(), pop()
                st.append({'div_u': z3.UDiv, 'rem_u': z3.URem, 'div_s': lambda x, y: x / y,
                           'rem_s': z3.SRem}[name](a, b))
                return
        raise Unsupported(f'line {n + 1}: {line}')

    def simd(self, op, parts, st, off, n, line):
        pop = st.pop
        if op == 'v128.load':
            return self.load(pop() + off, 16)
        m = re.match(r'^v128\.load(8|16|32|64)_(splat|zero)$', op)
        if m:
            w = int(m.group(1))
            v = self.load(pop() + off, w // 8)
            return pack([v] * (128 // w)) if m.group(2) == 'splat' else z3.ZeroExt(128 - w, v)
        m = re.match(r'^v128\.load(8x8|16x4|32x2)_([su])$', op)
        if m:
            w, k = (int(x) for x in m.group(1).split('x'))
            v = self.load(pop() + off, 8)
            ext = z3.SignExt if m.group(2) == 's' else z3.ZeroExt
            return pack([ext(w, x) for x in lanes(z3.ZeroExt(64, v), w)[:k]])
        if op == 'v128.store':
            v, a = pop(), pop()
            self.store(a + off, v, 16)
            return None
        m = re.match(r'^v128\.(load|store)(8|16|32|64)_lane$', op)
        if m:                                      # (address, vector) and a lane index: one lane from or to memory
            w = int(m.group(2))
            lane = int(parts[-1])
            v, a = pop(), pop()
            ls = lanes(v, w)
            if m.group(1) == 'load':
                ls[lane] = self.load(a + off, w // 8)
                return pack(ls)
            self.store(a + off, ls[lane], w // 8)
            return None
        if op == 'v128.const':
            w, k = SHAPE[parts[1]]
            vals = [W._imm_int(x) & ((1 << w) - 1) for x in parts[2:2 + k]]
            return pack([z3.BitVecVal(x, w) for x in vals])
        if op == 'v128.not':
            return ~pop()
        if op in ('v128.and', 'v128.or', 'v128.xor', 'v128.andnot'):
            b, a = pop(), pop()
            return {'v128.and': a & b, 'v128.or': a | b, 'v128.xor': a ^ b, 'v128.andnot': a & ~b}[op]
        if op == 'v128.bitselect':
            c, b, a = pop(), pop(), pop()
            return (a & c) | (b & ~c)
        if op == 'v128.any_true':
            return z3.If(pop() != 0, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
        if op == 'i8x16.shuffle':
            idx = [int(x) for x in parts[1:17]]
            b, a = pop(), pop()
            src = lanes(a, 8) + lanes(b, 8)
            return pack([src[i] for i in idx])
        if op == 'i8x16.swizzle':
            s, a = pop(), pop()
            al = lanes(a, 8)
            out = []
            for x in lanes(s, 8):
                r = z3.BitVecVal(0, 8)
                for j in reversed(range(16)):
                    r = z3.If(x == j, al[j], r)
                out.append(r)
            return pack(out)
        sh, name = op.split('.', 1)
        w, k = SHAPE[sh]
        if name == 'splat':
            v = pop()
            return pack([z3.Extract(w - 1, 0, v) if v.size() >= w else z3.ZeroExt(w - v.size(), v)] * k)
        m = re.match(r'^extract_lane(_[su])?$', name)
        if m:
            v = lanes(pop(), w)[int(parts[1])]
            if w < 32:
                return (z3.SignExt if m.group(1) == '_s' else z3.ZeroExt)(32 - w, v)
            return v
        if name == 'replace_lane':
            x, v = pop(), pop()
            ls = lanes(v, w)
            ls[int(parts[1])] = z3.Extract(w - 1, 0, x)
            return pack(ls)
        if name in LANE_BIN:
            b, a = pop(), pop()
            return pack([LANE_BIN[name](x, y, w) for x, y in zip(lanes(a, w), lanes(b, w))])
        if name in LANE_UN:
            return pack([LANE_UN[name](x, w) for x in lanes(pop(), w)])
        if name in ('shl', 'shr_s', 'shr_u'):
            c, a = pop(), pop()
            c = z3.Extract(w - 1, 0, c & (w - 1)) if w <= 32 else z3.ZeroExt(w - 32, c & (w - 1))
            f = {'shl': lambda x: x << c, 'shr_s': lambda x: x >> c, 'shr_u': lambda x: z3.LShR(x, c)}[name]
            return pack([f(x) for x in lanes(a, w)])
        if name == 'all_true':
            return z3.If(z3.And([x != 0 for x in lanes(pop(), w)]), z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
        if name == 'bitmask':
            bits = [z3.Extract(w - 1, w - 1, x) for x in lanes(pop(), w)]
            return z3.ZeroExt(32 - k, z3.Concat(*reversed(bits))) if k > 1 else z3.ZeroExt(31, bits[0])
        m = re.match(r'^(extend|extmul)_(low|high)_i(8|16|32)x\d+_([su])$', name)
        if m:
            kind, half, sw, sg = m.groups()
            sw = int(sw)
            ext = (z3.SignExt if sg == 's' else z3.ZeroExt)
            pick = (lambda ls: ls[:len(ls) // 2]) if half == 'low' else (lambda ls: ls[len(ls) // 2:])
            if kind == 'extend':
                return pack([ext(sw, x) for x in pick(lanes(pop(), sw))])
            b, a = pop(), pop()
            return pack([ext(sw, x) * ext(sw, y) for x, y in zip(pick(lanes(a, sw)), pick(lanes(b, sw)))])
        m = re.match(r'^extadd_pairwise_i(8|16)x\d+_([su])$', name)
        if m:
            sw = int(m.group(1))
            ext = z3.SignExt if m.group(2) == 's' else z3.ZeroExt
            ls = lanes(pop(), sw)
            return pack([ext(sw, ls[2 * i]) + ext(sw, ls[2 * i + 1]) for i in range(len(ls) // 2)])
        m = re.match(r'^narrow_i(16|32)x\d+_([su])$', name)
        if m:
            sw = int(m.group(1))
            b, a = pop(), pop()
            f = (lambda x: sat_s(x, w, sw)) if m.group(2) == 's' else (lambda x: sat_u(x, w, sw))
            return pack([f(x) for x in lanes(a, sw) + lanes(b, sw)])
        if name == 'dot_i16x8_s':
            b, a = pop(), pop()
            la, lb = lanes(a, 16), lanes(b, 16)
            return pack([z3.SignExt(16, la[2 * i]) * z3.SignExt(16, lb[2 * i]) +
                         z3.SignExt(16, la[2 * i + 1]) * z3.SignExt(16, lb[2 * i + 1]) for i in range(4)])
        raise Unsupported(f'line {n + 1}: {line}')


# ---------------------------------------------------------------- proving

def load_spec(ref):
    path, _, name = ref.rpartition(':')
    if not path:
        raise SystemExit('--spec FILE.py:NAME')
    g = {'z3': z3, '__file__': path}
    exec(compile(open(path).read(), path, 'exec'), g)
    return g[name]


def prove(module, spec, export='k', timeout=600000):
    """'verified by Z3' with the term counts, or a counterexample; returns (ok, message)"""
    mod = Module(module)
    f = mod.func(export)
    mach = Machine(mod)
    base = (mod.pages * 65536) - 0x8000                  # buffers at the top of memory, 4 KB apart
    env, args, bufs = {}, [], {}
    for k, a in enumerate(spec['args']):
        kind, name = a[0], a[1]
        if kind in ('in', 'out', 'inout'):
            ptr = base + 0x1000 * k
            n_ = a[2]
            env[name + '_ptr'] = ptr
            bufs[name] = (ptr, n_, kind)
            if kind in ('in', 'inout'):
                bs = [z3.BitVec(f'{name}[{i}]', 8) for i in range(n_)]
                env[name] = bs
                for i, b in enumerate(bs):
                    mach.mem = z3.Store(mach.mem, z3.BitVecVal(ptr + i, 32), b)
            args.append(z3.BitVecVal(ptr, 32))
        elif kind in ('i32', 'i64'):
            v = z3.BitVec(name, W.WIDTH[kind])
            env[name] = v
            args.append(v)
        elif kind == 'const':
            args.append(z3.BitVecVal(a[2] & 0xffffffff, 32))
        else:
            raise SystemExit(f'unknown argument kind {kind}')
    pre = spec['pre'](env) if 'pre' in spec else z3.BoolVal(True)
    paths, done, results = [[]], 0, []
    while paths:
        path = paths.pop()
        m2 = Machine(mod)
        m2.mem = mach.mem
        m2.assume = z3.And([pre] + path)
        try:
            ret = m2.run(f, args)
        except Unsupported as e:
            return False, f'unsupported: {e}'
        except Fork as fk:
            if len(path) >= 6 or done + len(paths) > 64:
                return False, 'unsupported: more than 64 paths'
            paths += [path + [fk.cond], path + [z3.Not(fk.cond)]]
            continue
        done += 1
        out = {name: [z3.simplify(z3.Select(m2.mem, z3.BitVecVal(ptr + i, 32))) for i in range(n_)]
               for name, (ptr, n_, kind) in bufs.items() if kind in ('out', 'inout')}
        results.append((path, out, ret))
    for path, out, ret in results:
        ok, msg = _check(spec, env, out, ret, z3.And([pre] + path), bufs, export, f, timeout)
        if not ok:
            return False, msg + (f' (on the path where {z3.And(path)})' if path else '')
    return True, msg + (f'; {len(results)} paths' if len(results) > 1 else '')


def _split_check(spec, env, out, assume, timeout):
    """by cases, for kernels whose lanes defeat the solver (division by constants, digit tests): a lane's
    inputs take every value of 'values', each listed scalar every value of its range, and each case is
    simplified (most become true) or solved. A lane whose terms are lane 0's with its inputs renamed (the same
    code on other bytes) follows by symmetry. spec['split'] = {'buf': 'src', 'lane_bytes': 2,
    'values': range(10000), 'scalars': {'d1': range(10)}}"""
    import itertools
    sp = spec['split']
    (oname, exp), = spec['expect'](env).items()
    got = out[oname]
    lb, src = sp['lane_bytes'], env[sp['buf']]
    nl = len(got) // lb
    conj = [z3.And([got[i] == exp[i] for i in range(L * lb, (L + 1) * lb)]) for L in range(nl)]
    lane_vars = [src[L * lb:(L + 1) * lb] for L in range(nl)]
    scal = list((sp.get('scalars') or {}).items())
    enumerate_lanes = [0]
    for L in range(1, nl):
        ren = list(zip(lane_vars[L], lane_vars[0]))
        same = all(z3.eq(z3.simplify(z3.substitute(x, *ren)), z3.simplify(y)) for x, y in
                   ((got[L * lb + k], got[k]) for k in range(lb))) and \
            all(z3.eq(z3.simplify(z3.substitute(x, *ren)), z3.simplify(y)) for x, y in
                ((exp[L * lb + k], exp[k]) for k in range(lb)))
        if not same:
            enumerate_lanes.append(L)
    cases = 0
    for L in enumerate_lanes:
        for x in sp['values']:
            sub = [(v, z3.BitVecVal((x >> (8 * k)) & 255, 8)) for k, v in enumerate(lane_vars[L])]
            cx = z3.substitute(conj[L], *sub)
            ax = None
            for combo in itertools.product(*[r for _, r in scal]):
                sub2 = [(env[nm], z3.BitVecVal(val, env[nm].size())) for (nm, _), val in zip(scal, combo)]
                c = z3.simplify(z3.substitute(cx, *sub2)) if sub2 else z3.simplify(cx)
                cases += 1
                if z3.is_true(c):
                    continue
                if ax is None:
                    ax = z3.substitute(assume, *sub)
                sv = canary.Solver()
                sv.set('timeout', timeout)
                sv.add(z3.substitute(ax, *sub2) if sub2 else ax)
                sv.add(z3.Not(c))
                r = sv.check()
                if r == z3.unsat:
                    continue
                if r == z3.sat:
                    return False, (f'COUNTEREXAMPLE: lane {L} = {x}, ' +
                                   ', '.join(f'{nm} = {val}' for (nm, _), val in zip(scal, combo)) +
                                   (f', {sv.model()}' if sv.model() else ''))
                return False, f'unknown ({sv.reason_unknown()}) at lane {L} = {x}'
    sym = nl - len(enumerate_lanes)
    return True, (f'verified by Z3 by cases: lane{"s" if len(enumerate_lanes) > 1 else ""} '
                  f'{",".join(map(str, enumerate_lanes))} over {len(sp["values"])} values' +
                  ''.join(f' x {nm} {len(r)}' for nm, r in scal) + f' ({cases} cases)' +
                  (f', {sym} lanes by symmetry (lane 0\'s terms with their inputs renamed)' if sym else ''))


def _check(spec, env, out, ret, assume, bufs, export, f, timeout):
    """each conjunct of the postcondition on its own (lane by lane for 'expect'): smaller queries"""
    if 'split' in spec:
        return _split_check(spec, env, out, assume, timeout)
    if 'expect' in spec:
        conds = []
        for name, vals in spec['expect'](env).items():
            if name == 'ret':
                conds.append(ret == vals)
            else:
                conds += [x == y for x, y in zip(out[name], vals)]
    else:
        conds = [spec['post'](env, out, ret)]
    if spec.get('group'):                                    # bytes of one value together: 'group': 8
        g = spec['group']
        conds = [z3.And(conds[i:i + g]) for i in range(0, len(conds), g)]
    nin = sum(n_ for (_, n_, kind) in bufs.values() if kind != 'out')
    for post in conds:
        s = canary.Solver()
        s.set('timeout', timeout)
        s.add(assume)
        s.add(z3.Not(post))
        r = s.check()
        if r == z3.unsat:
            continue
        if r == z3.sat:
            mdl = s.model()
            show = []
            for name, v in env.items():
                if isinstance(v, list):
                    show.append(f'{name} = ' + ' '.join(f'{mdl.eval(b, model_completion=True).as_long():02x}' for b in v))
                elif not isinstance(v, int):
                    show.append(f'{name} = {mdl.eval(v, model_completion=True).as_long()}')
            got = {name: ' '.join(f'{mdl.eval(b, model_completion=True).as_long():02x}' for b in vals)
                   for name, vals in out.items()}
            return False, 'COUNTEREXAMPLE: ' + '; '.join(show) + ' -> ' + \
                '; '.join(f'{k} = {v}' for k, v in got.items()) + \
                (f'; ret = {mdl.eval(ret, model_completion=True)}' if ret is not None else '')
        return False, f'unknown ({s.reason_unknown()}) for {post}'[:300]
    return True, (f'verified by Z3: {export} meets the spec for every input ({nin} symbolic bytes, '
                  f'{sum(1 for a in spec["args"] if a[0] in ("i32", "i64"))} scalars; {len(conds)} conjuncts), '
                  f'{len(f.body)} instructions')


def build_kernel(src, out, cflags=''):
    """a kernel C file as a module: clang for wasm32-wasi (or zig cc, from the ziglang package, imported or
    through uv, as bench/wasm.sh finds it), no libc start, every exported function kept; a machine with none of
    them says MISSING TOOL"""
    sysroot = os.environ.get('WASI_SYSROOT')
    if not sysroot:
        for s in ('/usr', '/opt/wasi-sdk/share/wasi-sysroot', '/opt/homebrew/share/wasi-sysroot'):
            if os.path.exists(os.path.join(s, 'lib', 'wasm32-wasi', 'libc.a')):
                sysroot = s
                break
    flags = ['-O2', '-msimd128', '-mbulk-memory', '-std=gnu11', '-w', '-nostartfiles', '-Wl,--no-entry',
             '-Wl,--allow-undefined', '-o', out, src] + shlex.split(cflags)
    if os.environ.get('WASM_CC') or sysroot:
        cmd = shlex.split(os.environ.get('WASM_CC', 'clang')) + ['--target=wasm32-wasi'] + \
            ([f'--sysroot={sysroot}'] if sysroot else []) + flags
    else:
        try:
            import ziglang  # noqa: F401
            zig = [sys.executable, '-m', 'ziglang']
        except ImportError:
            zig = ['uv', 'run', '-q', '--no-project', '--with', 'ziglang', 'python', '-m', 'ziglang'] \
                if shutil.which('uv') else None
        if not zig:
            print('MISSING TOOL: wasi-libc (no clang with a wasm32-wasi sysroot, no ziglang package, no uv)')
            raise SystemExit(3)
        # zig's linker spells --allow-undefined as --import-symbols (bench/wasm.sh adjusts its flags the same way)
        cmd = zig + ['cc', '--target=wasm32-wasi', '-s'] + \
            ['-Wl,--import-symbols' if x == '-Wl,--allow-undefined' else x for x in flags]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        if 'unable to create target' in r.stderr or 'No available targets' in r.stderr:
            print('MISSING TOOL: clang-wasm32')
            raise SystemExit(3)
        raise SystemExit('kernel build failed: ' + r.stderr.strip()[:600])


def cmd_prove(argv, from_c=False):
    import argparse
    ap = argparse.ArgumentParser(prog='santa wasm prove' + ('-c' if from_c else ''))
    ap.add_argument('src')
    ap.add_argument('--spec', required=True, help='FILE.py:NAME (several: comma-separated, each for its --func)')
    ap.add_argument('--func', default=None, help='the export (default: the spec\'s "func", else k)')
    ap.add_argument('--timeout', type=int, default=600000)
    ap.add_argument('--cflags', default='')
    a = ap.parse_args(argv)
    module = a.src
    tmp = None
    if from_c:
        tmp = tempfile.mkdtemp(prefix='santa_kernel_')
        module = os.path.join(tmp, 'k.wasm')
        build_kernel(a.src, module, a.cflags)
    bad = 0
    for ref in a.spec.split(','):
        spec = load_spec(ref)
        specs = spec if isinstance(spec, list) else [spec]
        for sp in specs:
            fn = a.func or sp.get('func', 'k')
            ok, msg = prove(module, sp, fn, a.timeout)
            print(f'{sp.get("name", fn)}: {msg}', flush=True)
            bad += not ok
    return 1 if bad else 0
