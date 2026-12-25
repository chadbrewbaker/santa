"""santa waste: which instructions of a kernel run and change nothing about its answer.
AI-assisted (Claude), human review required.

    python3 -m santa waste run PROGRAM --fn NAME [ARG...] [--call N] [--top K] [--json OUT]
    python3 -m santa waste rule 'If(v <= k, v*m + a, v)' --hi 9999 [--params k,m,a] [--emit OUT.c]     (santa/waste_rule.py)

run: PROGRAM is a static AArch64 Linux program (cc -static; -g adds source lines). Call N of NAME is run instruction by
instruction in santa emu, on any host, and every value is followed back from the answer: the registers NAME returns (those its caller goes on to read; --ret says it outright), and the
memory it wrote that the program reads afterwards. An instruction is

    useful    when its result reaches the answer,
    control   when it only decides a branch,
    idle      when neither: the run would have given the same answer without it.

One more rule makes this see through bookkeeping: an instruction whose result equals one of its inputs is a copy of that input for this run
(p += 0, a mask that clears nothing, a select that keeps the old value), and a store of the value already there is no
store. So a compaction step that keeps no lane, or a second mark on a marked square, comes out idle.

Per loop the report gives the idle share and where the idle iterations are:

    ends early    they come in one run at the end (or the start): find that point once, instead of testing in every step
    same store    the store repeats what is there, and how often the step before wrote the same address
    round trip    a pass loads what the pass before it stored: keep it in registers
    scattered     no pattern: a filter in front may still help

It is evidence from one run, not a proof. The facts a rewrite needs (does idle stay idle? does f ascend?) are for `santa waste rule`,
z3 and the kernel's tests; docs/WASTE.md has the method and what it found.
"""
import argparse
import array
import bisect
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from collections import Counter, defaultdict

FLAGS = 'nzcv'


def symbols(elf):
    """[(address, size, name)] of the functions, and {name: address}"""
    d, base = elf.data, elf.base
    shoff, = struct.unpack_from('<Q', d, 40)
    shentsize, shnum = struct.unpack_from('<HH', d, 58)
    sec = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * shentsize) for i in range(shnum)]
    out = []
    for s in sec:
        if s[1] != 2:                                     # SHT_SYMTAB
            continue
        strs = sec[s[6]][4]
        for o in range(s[4], s[4] + s[5], 24):
            name, info, _, _, value, size = struct.unpack_from('<IBBHQQ', d, o)
            if value and info & 15 in (0, 2):
                e = d.index(b'\0', strs + name)
                n = d[strs + name:e].decode(errors='replace')
                if n and not n.startswith('$'):
                    out.append((base + value, size if info & 15 == 2 else 0, n))
    return sorted(out)


def plain_names(syms, fn):
    """[(address, symbol)] of the C++ functions a plain name (compute_hints, or ns::compute_hints) can mean"""
    tool = shutil.which('c++filt') or shutil.which('llvm-cxxfilt')
    cand = [(a, n) for a, _, n in syms if n.startswith(('_Z', '__Z')) and fn.split('::')[-1] in n]
    if not tool or not cand:
        return []
    from .hot import short
    out = subprocess.run([tool], input='\n'.join(n for _, n in cand), capture_output=True, text=True).stdout.split('\n')
    return [c for c, d in zip(cand, out) if short(d) == fn or short(d).endswith('::' + fn)]


class Code:
    """decoded instructions by address: registers read and written, by whole register"""

    def __init__(self, uc_read):
        import capstone
        self.cs = capstone.Cs(capstone.CS_ARCH_ARM64, capstone.CS_MODE_ARM)
        self.cs.detail = True
        self.C, self.read, self.at = capstone, uc_read, {}

    @staticmethod
    def reg(name):
        """one name for each physical register; None for the zero register"""
        if name in ('xzr', 'wzr'):
            return None
        if name in ('sp', 'wsp'):
            return 'sp'
        m = re.fullmatch(r'([wxbhsdqv])(\d+)', name)
        if m:
            return ('x' if m.group(1) in 'wx' else 'v') + m.group(2)
        return {'fp': 'x29', 'lr': 'x30', 'nzcv': FLAGS}.get(name, name)

    ATOMIC = re.compile(r'^(ld|st)(add|clr|eor|set|smax|smin|umax|umin)(a|l|al)?[bh]?$')
    ONE_WAY = re.compile(r'^(lsl|lsr|asr|ror|[su]bfx|[su]bfiz|[su]xt[bhw]|adds|subs|ands|bics|negs|[su]mov|xar|rax1|aesmc|aesimc)$')

    def corrected(self, mn, text, rs, ws):
        """what capstone 5 gets wrong, found by running every form of instruction from random states (tests/test_insn_table.py)"""
        ops = [self.reg(x) for x in re.findall(r'\b(?:[wxbhsdqv]\d+|[wx]zr|w?sp)\b', text.partition(' ')[2])]
        if not ops:
            return (rs | {'x30'} if mn == 'ret' else rs), ws      # ret alone returns to x30, which capstone does not list
        m = self.ATOMIC.match(mn)
        if m and '[' in text:                                    # ldadd xs, xt, [xn]: the old value goes to xt; stadd has no xt
            return {ops[0], ops[-1]}, ({ops[1]} if m.group(1) == 'ld' else set())
        if mn.startswith('swp') and len(ops) == 3:
            return {ops[0], ops[2]}, {ops[1]}
        if mn.startswith('casp'):
            return set(ops), set(ops[:2])
        if mn.startswith('cas'):
            return set(ops), {ops[0]}
        if mn == 'fjcvtzs':
            return rs, ws | {ops[0], FLAGS}
        if mn == 'dc':
            return rs | {ops[0]}, ws
        if self.ONE_WAY.match(mn):                               # writes its first operand, and reads it only if it is named again
            return (rs - {ops[0]}) | set(ops[1:]), ws | {ops[0]}
        if re.match(r'^(ld|st)[1-4]r?$', mn) and '],' in text:   # the step in a register
            return rs | {self.reg(x) for x in re.findall(r'\],\s*(x\d+)', text)}, ws
        return rs, ws

    def get(self, pc):
        i = self.at.get(pc)
        if i is None:
            from . import neonwin as N
            ins = next(self.cs.disasm(self.read(pc, 4), pc), None)
            if ins is None:
                raise SystemExit(f'santa waste: cannot decode {self.read(pc, 4).hex()} at {pc:#x}')
            r, w = ins.regs_access()
            rs = {self.reg(ins.reg_name(x)) for x in r}
            ws = {self.reg(ins.reg_name(x)) for x in w}
            text = f'{ins.mnemonic} {ins.op_str}'.strip()
            # vector registers from the reader santa window --neon uses: it knows which instructions keep part of the destination
            mn = ins.mnemonic
            p = N.parse('\t' + text)
            if p and mn not in ('bl', 'blr', 'ret', 'br', 'svc'):
                vr, vw, _ = N.effects(p[0])
                rs = {x for x in rs if x is None or x[0] != 'v'} | {f'v{k}' for k in vr}
                ws = {x for x in ws if x is None or x[0] != 'v'} | {f'v{k}' for k in vw}
            if mn in ('adds', 'subs', 'ands', 'bics', 'cmp', 'cmn', 'tst', 'ccmp', 'ccmn', 'fcmp', 'fcmpe', 'negs', 'adcs', 'sbcs'):
                ws.add(FLAGS)
            if mn in ('csel', 'csinc', 'csinv', 'csneg', 'cset', 'csetm', 'cinc', 'cinv', 'cneg', 'ccmp', 'ccmn', 'fcsel', 'adc', 'sbc', 'adcs', 'sbcs',
                      'fccmp') or mn.startswith('b.'):
                rs.add(FLAGS)
            if mn in ('cmp', 'cmn', 'tst', 'ccmp', 'ccmn', 'fcmp', 'fcmpe', 'fccmp', 'fccmpe', 'cbz', 'cbnz', 'tbz', 'tbnz'):
                rs |= {x for x in ws if x != FLAGS}               # capstone calls the first operand of a comparison written: it is read
                ws = {FLAGS} if mn[0] != 't' and mn[0] != 'c' or mn in ('cmp', 'cmn', 'tst', 'ccmp', 'ccmn') else set()
            if mn in ('movk', 'bfi', 'bfxil', 'bfm'):
                rs |= {x for x in ws if x and x[0] == 'x'}
            branch = 'cond' if mn.startswith('b.') or mn in ('cbz', 'cbnz', 'tbz', 'tbnz') else 'ind' if mn in ('br', 'blr', 'ret') else \
                     'jump' if mn in ('b', 'bl') else None
            rs, ws = self.corrected(mn, text, rs, ws)
            rs.discard(None), ws.discard(None)
            i = self.at[pc] = (tuple(sorted(rs)), tuple(sorted(ws)), branch, text, mn)
        return i


ELEM = {'x': 8, 'w': 4, 'q': 16, 'd': 8, 's': 4, 'h': 2, 'b': 1}


def elem(text):
    """bytes of one register of a plain load or store, or 0: emulators cut a pair, or a 16-byte register, into accesses each in its own way"""
    m = re.match(r'(?:ldr|ldur|ldp|str|stur|stp) ([xwqdshb])(?:\d|zr)', text)
    return ELEM[m.group(1)] if m else 0


def by_register(acc, n):
    """accesses [(address, size, old)] cut the way the registers are"""
    if not n or all(a[1] == n for a in acc):
        return acc
    size = sum(a[1] for a in acc)
    if size % n or any(p[0] + p[1] != q[0] for p, q in zip(acc, acc[1:])):
        return acc
    old, a = b''.join(x[2] for x in acc if len(x) > 2), acc[0][0]
    return [(a + k, n, old[k:k + n])[:len(acc[0])] for k in range(0, size, n)]


class Lists:
    """many short lists of node numbers end to end in one array: a trace of millions of instructions has one for each"""

    def __init__(self, off=None, flat=None):
        self.off, self.flat = off if off is not None else array.array('q', [0]), flat if flat is not None else array.array('i')

    def append(self, x):
        self.flat.extend(x)
        self.off.append(len(self.flat))

    def __len__(self):
        return len(self.off) - 1

    def __getitem__(self, i):
        i = i if i >= 0 else i + len(self)
        return tuple(self.flat[self.off[i]:self.off[i + 1]])

    def __iter__(self):
        return (self[i] for i in range(len(self)))


RESULTS = ('x0', 'x1', 'v0', 'v1', 'v2', 'v3')     # where a function may leave what it returns


def read_by_caller(code, pc):
    """which of RESULTS the code at pc, where a call returned to, can read. A function leaves old values in the registers it does not return anything in; to call
    them results would make all the work behind them look useful. x0 and v0 count unless the caller overwrites them first, or reads the other one;
    x1 and v1 to v3 (a pair, or a struct of floats) only when it reads them before its next call"""
    read, kept, todo, seen = set(), set(), [(pc, frozenset(RESULTS))], set()
    while todo and len(seen) < 2000:
        pc, left = todo.pop()
        if (pc, left) in seen:
            continue
        seen.add((pc, left))
        rs, ws, branch, text, mn = code.get(pc)
        read |= left & set(rs)
        left = left - set(ws) - read
        if not left:
            continue
        if mn in ('bl', 'blr', 'ret', 'br', 'svc'):
            kept |= left
            continue
        if branch in ('cond', 'jump'):
            todo.append((int(text.rsplit('#', 1)[1], 0), left))
        if branch != 'jump':
            todo.append((pc + 4, left))
    first = {'x0', 'v0'}
    return read | (first & kept if not first & read else set())


class Trace:
    def __init__(self):
        self.pc, self.deps, self.copy, self.same_store, self.stores, self.loads = array.array('Q'), Lists(), [], set(), {}, {}
        self.control, self.ret, self.after = [], [], set()        # ret: the steps whose results the caller reads from registers
        self.results, self.back = {}, None                        # the steps that left a value in a result register, and where the call returns to
        self.val, self.via = {}, {}          # with values=True: what each instruction wrote {register: value}, and what it read [(register or 'mem', from, value)]


def trace(program, fn, args=(), call=1, limit=60_000_000, stdin=b'', files=None, values=False, engine=None, after=None, ret=None):
    """the call, and in T.ret what it returned: in the registers named in ret, else in those the caller goes on to read"""
    T, code, syms = _trace(program, fn, args, call, limit, stdin, files, values, engine, after)
    live = set(ret) if ret is not None else read_by_caller(code, T.back)
    if ret is None and not live & set(T.results) and not T.after:
        live = {'x0', 'v0'}                                        # nothing it did is looked at (a benchmark that drops the answer): then the answer is what it would be
    T.ret = [n for r, n in T.results.items() if r in live]
    return T, code, syms


def _trace(program, fn, args, call, limit, stdin, files, values, engine, after):
    """(Trace, Code, symbols) of the given call of fn. values: also what every instruction wrote. after: also what the program reads later of the
    memory the call wrote (default: when values are not asked for). values='raw': copies are not seen through, every step depends on
    the steps it reads from"""
    after = not values if after is None else after
    from . import emu, qtrace
    engine = engine or os.environ.get('SANTA_ENGINE') or 'auto'
    try:
        import capstone  # noqa: F401
    except ImportError as e:
        raise SystemExit(f'santa waste run needs capstone (uv run --with capstone santa waste run ...): {e}')
    if engine == 'auto':
        engine = 'qemu' if qtrace.find()[0] else 'unicorn'
    data = open(program, 'rb').read()
    try:
        elf = emu.Elf(data)
    except ValueError as e:
        raise SystemExit(f'santa waste: {program}: {e}')
    if elf.machine != emu.EM_AARCH64:
        raise SystemExit('santa waste run reads AArch64 programs (build with an AArch64 cc -static)')
    syms = symbols(elf)
    entry = next((a for a, _, n in syms if n == fn), None)
    if entry is None:
        hit = plain_names(syms, fn)
        if len(hit) == 1:
            entry = hit[0][0]
        elif hit:
            raise SystemExit(f'santa waste: several functions are called {fn}: ' + ', '.join(n for _, n in hit[:6]))
    if entry is None:
        near = sorted({n for _, _, n in syms if fn.lower() in n.lower()})[:6]
        raise SystemExit(f'santa waste: no function {fn} in {program}' + (f'; there are {", ".join(near)}' if near else ' (stripped, or inlined: mark it noinline)'))
    if engine == 'qemu':
        T, code = qtrace.trace(program, data, elf, entry, args, call, limit, stdin, files, values, after, Trace, Code, FLAGS)
        if not T.done:
            raise SystemExit(f'santa waste: call {call} of {fn} did not return ({len(T.pc):,} instructions traced)')
        return T, code, syms
    try:
        import unicorn
        from unicorn import arm64_const as A
    except ImportError as e:
        raise SystemExit(f'santa waste run needs unicorn (uv run --with unicorn santa waste run ...), or a QEMU of version 9.2 or later on Linux (santa qtrace): {e}')
    be = emu.backend(emu.ARCH_ARM64, emu.MODE_ARM)
    uc = getattr(be, 'uc', None)
    if not hasattr(uc, 'hook_add'):
        raise SystemExit('santa waste run needs the native unicorn package')
    uc.ctl_set_cpu_model(A.UC_CPU_ARM64_MAX)                  # dot products, sha3 and the rest
    m = emu.Linux(data, [program, *args], stdin=stdin, files=files, uc=be)
    code, T = Code(lambda a, n: bytes(uc.mem_read(a, n))), Trace()
    ids = {**{f'x{i}': getattr(A, f'UC_ARM64_REG_X{i}') for i in range(31)}, **{f'v{i}': getattr(A, f'UC_ARM64_REG_Q{i}') for i in range(32)},
           'sp': A.UC_ARM64_REG_SP, FLAGS: A.UC_ARM64_REG_NZCV}
    st = {'n': 0, 'on': False, 'done': False, 'ret': None, 'sp': 0, 'last': None}
    regdef, memdef, slots = {}, {}, {}
    rr = uc.reg_read

    def finish():
        """the instruction that has just run: what did it make of its inputs?"""
        node, rs, vals, ws, mem = st['last']
        st['last'] = None
        srcs = {regdef[r] for r in rs if r in regdef}
        e = elem(code.at[T.pc[node]][3])
        mem = {k: by_register(v, e) for k, v in mem.items()}
        for a, n in mem['r']:
            T.loads.setdefault(node, []).append((a, n))
            srcs |= {memdef[b] for b in range(a, a + n) if b in memdef}
        T.deps.append(srcs)
        if values:
            T.via[node] = [(r, regdef[r], v) for r, v in vals if r in regdef] + ([(FLAGS, regdef[FLAGS], None)] if FLAGS in rs and FLAGS in regdef else []) + \
                [('mem', j, None) for j in {memdef[b] for a, n in mem['r'] for b in range(a, a + n) if b in memdef}]
        same = bool(mem['w'])
        for a, n, old in mem['w']:
            new = bytes(uc.mem_read(a, n))
            T.stores.setdefault(node, []).append((a, n))
            if new != old:
                same = False
        if same:
            T.same_store.add(node)
        if mem['w'] and (values or not same):                     # who needs whom (values): a store that repeats a value is a store all the same
            for a, n, _ in mem['w']:
                for b in range(a, a + n):
                    memdef[b] = node
        moved = {}
        if values and values != 'raw':                           # a value put away in memory and fetched again is the same value: see through a save and restore
            text = code.at[T.pc[node]][4]
            for a, n, _ in mem['w']:
                b = bytes(uc.mem_read(a, n))
                r = next((r for r, v in vals if v.to_bytes(16, 'little')[:n] == b), None) if text[:2] == 'st' else None
                for x in range(a, a + n):
                    slots.pop(x, None)
                if r is not None:
                    slots[a] = (n, regdef.get(r), node)
            if text in ('ldr', 'ldp', 'ldur'):
                for a, n in mem['r']:
                    t = slots.get(a)
                    if t and t[0] == n and all(memdef.get(x) == t[2] for x in range(a, a + n)):
                        moved[bytes(uc.mem_read(a, n))] = (n, t[1])
        for w in ws:
            if w == FLAGS or w not in ids:
                regdef[w] = node
                continue
            v = rr(ids[w])
            if values:
                T.val.setdefault(node, {})[w] = v
            twin = next((r for r, x in vals if x == v and r[0] == w[0]), None) if not mem['r'] and values != 'raw' else None
            back_ = next((d for b, (n, d) in moved.items() if v == int.from_bytes(b, 'little')), False) if moved else False
            if back_ is not False:
                if back_ is None:
                    regdef.pop(w, None)
                else:
                    regdef[w] = back_
            elif twin is not None:
                T.copy.append(node)
                if twin in regdef:
                    regdef[w] = regdef[twin]
                else:
                    regdef.pop(w, None)
            else:
                regdef[w] = node

    def on_code(_, pc, n, ud):
        if st['done']:
            return
        if not st['on']:
            st.update(on=True, ret=rr(ids['x30']), sp=rr(ids['sp']))
        if st['last'] is not None:
            finish()
        if pc == st['ret'] and rr(ids['sp']) == st['sp']:
            st['done'] = True
            T.results, T.back = {r: regdef[r] for r in RESULTS if r in regdef}, st['ret']
            T.wrote, T.sp = dict(memdef), st['sp']
            uc.emu_stop()
            return
        rs, ws, br, _, _ = code.get(pc)
        node = len(T.pc)
        T.pc.append(pc)
        if br in ('cond', 'ind'):
            T.control.append(node)
        st['last'] = (node, rs, [(r, rr(ids[r])) for r in rs if r in ids and r != FLAGS], ws, {'r': [], 'w': []})
        if node > limit:
            uc.emu_stop()

    def on_read(_, kind, a, n, v, ud):
        if st['on'] and not st['done']:
            if st['last']:
                st['last'][4]['r'].append((a, n))
        elif st['done']:
            for b in range(a, a + n):
                if b in T.wrote:
                    T.after.add(T.wrote[b])

    def on_write(_, kind, a, n, v, ud):
        if st['on'] and not st['done']:
            if st['last']:
                st['last'][4]['w'].append((a, n, bytes(uc.mem_read(a, n))))
        elif st['done']:
            for b in range(a, a + n):
                T.wrote.pop(b, None)
    def at_entry(_, pc, n, ud):
        st['n'] += 1
        if st['n'] == call:
            uc.emu_stop()

    def go(pc):
        m.fault, m.entry = None, pc
        uc.ctl_flush_tb()                                     # code translated before a hook was added runs without it
        m.run()

    # three runs: at full speed to the call (one hook, on the function's first instruction), every instruction inside it, then only the memory accesses
    h = uc.hook_add(unicorn.UC_HOOK_CODE, at_entry, begin=entry, end=entry)
    m.run()
    uc.hook_del(h)
    if st['n'] == call:
        h = uc.hook_add(unicorn.UC_HOOK_CODE, on_code)
        uc.hook_add(unicorn.UC_HOOK_MEM_READ, on_read)
        uc.hook_add(unicorn.UC_HOOK_MEM_WRITE, on_write)
        go(entry)
        uc.hook_del(h)
        if st['done'] and not after:
            return T, code, syms
        if st['done']:
            go(st['ret'])
            if m.exit_code is None:
                raise SystemExit(f'santa waste: the program did not finish after the call, so what it reads is not known: {m.fault}')
    if not st['done']:
        raise SystemExit(f'santa waste: call {call} of {fn} did not return ({st["n"]} call(s) seen, {len(T.pc):,} instructions traced)')
    return T, code, syms


def back(T, roots):
    """the nodes whose results the roots depend on"""
    seen, todo = bytearray(len(T.pc)), [r for r in roots]
    off, flat = T.deps.off, T.deps.flat
    while todo:
        n = todo.pop()
        if not seen[n]:
            seen[n] = 1
            for k in range(off[n], off[n + 1]):
                if not seen[flat[k]]:
                    todo.append(flat[k])
    return seen


def loops(T, code):
    """[(header, last address)]: targets of backward branches taken, widest range per header"""
    out, seen = {}, set()
    it = iter(T.pc)
    a = next(it, None)
    for b in it:
        if b <= a and (a, b) not in seen:
            seen.add((a, b))
            if code.at[a][2] in ('cond', 'jump') and code.at[a][4] != 'bl':
                out[b] = max(out.get(b, 0), a)
        a = b
    return sorted(out.items())


def places(T):
    """{address: the steps of the trace at which it ran}"""
    out = {}
    for i, p in enumerate(T.pc):
        a = out.get(p)
        if a is None:
            a = out[p] = array.array('i')
        a.append(i)
    return out


def iterations(T, h, last, at=None):
    """entries of the loop: [[(start, end)]], end exclusive"""
    at = at or places(T)
    out = []
    for s in at[h]:
        again = s and h <= T.pc[s - 1] <= last
        if again and out:
            out[-1][-1][1] = s
        else:
            out.append([])
        out[-1].append([s, None])
    inside = [a for p, a in at.items() if h <= p <= last]
    for k, e in enumerate(out):                                # the last iteration of an entry: up to the last instruction inside before the next entry
        nxt = out[k + 1][0][0] if k + 1 < len(out) else len(T.pc)
        e[-1][1] = max(a[j - 1] for a in inside if (j := bisect.bisect_left(a, nxt))) + 1
    return out


KIND = ('idle', 'control', 'useful')


def analyse(T, code):
    """(for each step 0 idle, 1 control, 2 useful; the loops; the counts of each loop's own instructions)"""
    n = len(T.pc)
    data, control = back(T, [*T.ret, *sorted(T.after)]), back(T, [d for c in T.control for d in T.deps[c]] + list(T.control))
    kind = bytes(2 if d else 1 if c else 0 for d, c in zip(data, control))
    useful, idle = array.array('i', [0]), array.array('i', [0])     # how many before each step
    u = z = 0
    for k in kind:
        u += k == 2
        z += k == 0
        useful.append(u)
        idle.append(z)
    ls, at = loops(T, code), places(T)
    inner = {}
    for pc in at:
        c = [(l - h, h) for h, l in ls if h <= pc <= l]
        inner[pc] = min(c)[1] if c else None
    own = defaultdict(Counter)
    for pc, a in at.items():
        for k, m in Counter(kind[i] for i in a).items():
            own[inner[pc]][KIND[k]] += m
    rows = []
    for h, last in ls:
        ents = iterations(T, h, last, at)
        idle_it, tail, head, total, lens = 0, 0, 0, 0, []
        for e in ents:
            f = [useful[b] == useful[a] and 2 * (idle[b] - idle[a]) >= b - a for a, b in e]
            total += len(f); idle_it += sum(f); lens.append(len(f))
            t = next((k for k, x in enumerate(reversed(f)) if not x), len(f))
            tail += t
            if t < len(f):
                head += next((k for k, x in enumerate(f) if not x), 0)
        mem = sorted(i for pc, a in at.items() if inner[pc] == h and code.at[pc][4][:2] in ('ld', 'st', 'ca', 'sw', 'dc') for i in a)
        st = [i for i in mem if i in T.stores]
        same = [i for i in st if i in T.same_store]
        where, again = {}, 0
        for i in st:
            again += i in T.same_store and where.get(T.pc[i]) == T.stores[i][0][0]
            where[T.pc[i]] = T.stores[i][0][0]
        # loads that read what the iteration before stored
        trips, k = 0, 0
        for e in ents:
            prev = set()
            for a, b in e:
                now = set()
                k = bisect.bisect_left(mem, a, k)
                while k < len(mem) and mem[k] < b:
                    i = mem[k]
                    k += 1
                    if any((x >> 3) in prev for x, _ in T.loads.get(i, ())):
                        trips += 1
                    for x, m in T.stores.get(i, ()):
                        now |= {y >> 3 for y in range(x, x + m, 8)}
                prev = now
        c = own[h]
        rows.append({'header': h, 'last': last, 'instructions': sum(c.values()), 'idle': c['idle'], 'control': c['control'], 'entries': len(ents), 'iterations': total,
                     'idle_iterations': idle_it, 'idle_at_end': tail, 'idle_at_start': head, 'stores': len(st), 'same_stores': len(same),
                     'same_as_previous_address': again, 'round_trip_loads': trips})
    return kind, rows, own


def verdict(r):
    """the patterns of one loop, in words"""
    out, it = [], max(1, r['iterations'])
    if r['iterations'] and r['idle_iterations'] == r['iterations']:
        out.append(f'whole loop: its {it:,} iterations only steer branches, no value of theirs reaches the answer')
    elif r['idle_iterations'] >= .1 * it:
        n, end, start = r['idle_iterations'], r['idle_at_end'], r['idle_at_start']
        what = f'{n:,} of {it:,} iterations ({n / it:.0%}) change nothing but when the loop stops'
        if end >= .5 * n:
            out.append(f'ends early: {what}, ' + ('and they come' if end >= .95 * n else f'{end:,} of them') + ' at the end of each entry')
        elif start >= .8 * n:
            out.append(f'starts late: {what}, and they come at the start of each entry')
        else:
            out.append(f'scattered: {what}' + (f', {end:,} of them at the end' if end >= .3 * n else ''))
    if r['same_stores'] >= .1 * max(1, r['stores']) and r['same_stores'] >= 8:
        out.append(f'same store: {r["same_stores"]:,} of {r["stores"]:,} stores write what is already there' +
                   (f', {r["same_as_previous_address"]:,} right after the same address' if r['same_as_previous_address'] >= .1 * r['same_stores'] else ''))
    if r['round_trip_loads'] >= it / 2 and it >= 8:
        out.append(f'round trip: {r["round_trip_loads"] / it:.1f} loads an iteration read what the one before stored')
    return out


def lines_of(program, pcs):
    tool = shutil.which('llvm-symbolizer') and ['llvm-symbolizer', f'--obj={program}', '--output-style=GNU', '--functions=none', '--no-inlines'] or \
        shutil.which('addr2line') and ['addr2line', '-e', program]
    if not tool or not pcs:                                       # without an address both tools would wait for one on standard input
        return {}
    r = subprocess.run([*tool, *map(hex, pcs)], capture_output=True, text=True)
    out = [x for x in r.stdout.split('\n') if x.strip()]
    return {p: re.sub(r'^.*/', '', l).split(' (')[0] for p, l in zip(pcs, out) if '?' not in l} if len(out) == len(pcs) else {}


GUESS, WIDTH = 18.7, 3.5                                         # cycles a wrong guess costs (M2 Ultra, measured), instructions a cycle


def price(r):
    """(idle instructions, what it would cost to test every iteration and jump over the idle ones, in instructions). A test that goes either way is guessed wrong as
    often as its rarer side comes; idle iterations in one run at the end need no such test"""
    it, bad = r['iterations'], r['idle_iterations']
    if bad >= .1 * max(1, it) and max(r['idle_at_end'], r['idle_at_start']) >= .8 * bad:
        return r['idle'], 2 * r['entries']
    share = max(bad / max(1, it), r['same_stores'] / max(1, r['stores']))
    return r['idle'], it * (2 + min(share, 1 - share) * GUESS * WIDTH)


def lead(rows, n):
    """the loop worth a look, in words, or why there is none"""
    big = [r for r in rows if r['findings'] and r['idle'] >= .15 * n]
    if not big:
        return 'LEAD: none. No loop has both a pattern and idle work worth 15% of the call.'
    r = max(big, key=lambda r: r['idle'] - min(r['idle'], price(r)[1]))
    idle, cost = price(r)
    if cost < .5 * idle:
        return f'LEAD: the loop at {r["where"]}: {idle / n:.0%} of the call is idle there, and leaving it out costs about {cost / n:.1%}.'
    return (f'LEAD: the loop at {r["where"]}: {idle / n:.0%} of the call is idle there, but a test in every iteration would cost about {cost / n:.0%}. So not by skipping one by one: know before the loop what is idle '
            '(a list of what changed, a bound, larger pieces), or let each iteration carry less (santa bits).')


def report(program, fn, T, code, syms, top=8, log=print):
    kind, rows, own = analyse(T, code)
    n, c = len(T.pc), Counter({KIND[k]: m for k, m in Counter(kind).items()})
    log(f'{fn}: {n:,} instructions; {c["useful"] / n:.0%} reach the answer, {c["control"] / n:.0%} only decide branches, {c["idle"] / n:.0%} idle')
    if c['useful'] < .02 * n:
        log('  the answer is counted through branches here, which this analysis does not follow into values: read the findings as weak')
    rows = [r for r in rows if r['instructions'] or verdict(r)]
    rows.sort(key=lambda r: -r['idle'])
    src = lines_of(program, [r['header'] for r in rows[:top]])
    addrs = [a for a, _, _ in syms]
    for r in rows[:top]:
        f = syms[max(0, bisect.bisect_right(addrs, r['header']) - 1)]
        at = f'{f[2]}+{r["header"] - f[0]:#x}' + (f' ({src[r["header"]]})' if r['header'] in src else '')
        r['where'], r['findings'] = at, verdict(r)
        log(f'  loop at {at}: {r["instructions"]:,} instructions ({r["instructions"] / n:.0%} of the call), {r["idle"] / max(1, r["instructions"]):.0%} idle, '
            f'{r["iterations"]:,} iterations in {r["entries"]:,} entries')
        for v in r['findings']:
            log(f'      {v}')
    log(lead(rows[:top], n))
    return {'program': program, 'function': fn, 'instructions': n, 'kinds': dict(c), 'loops': rows}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['rule']:
        from . import waste_rule
        return waste_rule.main(argv[1:])
    if argv[:1] == ['run']:
        argv = argv[1:]
    ap = argparse.ArgumentParser(prog='santa waste run', description=__doc__.split('\n\n')[0], epilog='santa waste rule --help: prove and apply the rewrite')
    ap.add_argument('program')
    ap.add_argument('args', nargs='*', help='arguments of the program')
    ap.add_argument('--fn', required=True)
    ap.add_argument('--call', type=int, default=1, help='which call of the function (default the first)')
    ap.add_argument('--file', action='append', default=[], metavar='NAME=PATH', help='a file the program may open')
    ap.add_argument('--ret', help='the registers the answer is in, such as x0 or x0,x1; none for a void function (default: those the caller reads)')
    ap.add_argument('--stdin')
    ap.add_argument('--top', type=int, default=8)
    ap.add_argument('--limit', type=int, default=60_000_000, help='give up after so many instructions (a million take about 60 MB)')
    ap.add_argument('--json')
    ap.add_argument('--engine', choices=('auto', 'qemu', 'unicorn'), default=None, help='what runs the program (santa qtrace; default: qemu if there is one)')
    a = ap.parse_args(argv)
    files = {n: open(p, 'rb').read() for n, p in (x.split('=', 1) for x in a.file)}
    T, code, syms = trace(a.program, a.fn, a.args, a.call, a.limit, open(a.stdin, 'rb').read() if a.stdin else b'', files, engine=a.engine, ret=a.ret and a.ret.split(','))
    r = report(a.program, a.fn, T, code, syms, a.top)
    if a.json:
        json.dump(r, open(a.json, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
