"""santa tv: translation validation of AArch64 object code (docs/TASKGRAPH4.md N64, TASKGRAPH5.md).

    python3 -m santa tv disasm OBJ.o --out NAME            NAME.s (llvm-objdump, Apple syntax) and NAME.bin
    python3 -m santa tv check PRESET NAME.s NAME.bin --lengths 1,5,16 [--entry SYM] [--mutants K]
    python3 -m santa tv presets
    python3 -m santa tv disasm OBJ.o --out NAME --x86     (x86-64 objects: objdump -M intel; santa/tv_x86.py)

The object code itself is run, instruction by instruction: input bytes are z3 variables (restricted to the
preset's alphabet), pointers and sizes concrete, every store recorded. A branch on a symbolic condition splits
the run into paths, each with its condition. The result (the return register, or the bytes stored) must equal
the preset's reference for every input of each length, on every path: z3 proves it or gives a counterexample.
`--mutants K` then changes K instructions one at a time (a compare's condition, an unzip's half, an add's
sign) and checks each mutant is refuted at one of the lengths: a proof that a broken copy would not pass.

What it does not do: loops with a symbolic trip count (the lengths are concrete; `santa tv loop`, santa/tv_loop.py,
validates a scalar loop for every trip count with a Horn-clause invariant), or memory at symbolic
addresses beyond table lookups. x86-64 is a subset (SSE2/AVX2, the x86-* presets; santa/tv_x86.py). Cost grows with the length: Day 2's part 1 at 31 letters took 25
minutes of z3.

Presets (references written from the C, not from the assembly):
  day02-part1, day02-part2   02/asm/day02_aarch64.S against 02/day02.c's closed forms
  uyvy420, yuyv420           FFmpeg's ff_uyvytoyuv420_neon / ff_yuyvtoyuv420_neon against the C reference
                             (lengths are widths; height 2 and 3 are both run)
"""
import argparse
import copy
import os
import random
import re
import shutil
import subprocess
import sys

try:
    import z3
    from . import canary
except ImportError:          # santa's other commands do not need z3
    z3 = None


def bv(x, w=64):
    return z3.BitVecVal(x & ((1 << w) - 1), w)


def conc(e):
    e = z3.simplify(e)
    if not z3.is_bv_value(e):
        raise ValueError('symbolic value where a concrete one is needed: %s' % e)
    return e.as_long()


def is_conc(e):
    return z3.is_bv_value(z3.simplify(e))


# ---------------------------------------------------------------- loading

INS = re.compile(r'^\s*([0-9a-f]+):\s+(\S+)\s*(.*)$')
RELOC = re.compile(r'^\s+([0-9a-f]+):\s+ARM64_RELOC_(PAGE21|PAGEOFF12)\s+(\S+)')
SYM = re.compile(r'^([0-9a-f]+) <([\w.$]+)>:')


def load(dis_path, bin_path=None):
    """(code {addr: (mnemonic, operands)}, relocs {addr: target}, symbols {name: addr}, text bytes)"""
    code, relocs, syms = {}, {}, {}
    lines = open(dis_path).read().split('\n')
    for l in lines:
        m = SYM.match(l)
        if m:
            syms[m.group(2)] = int(m.group(1), 16)
    for l in lines:
        m = RELOC.match(l)
        if m:
            relocs[int(m.group(1), 16)] = m.group(3)
            continue
        m = INS.match(l)
        if m and 'ARM64_RELOC' not in l:
            ops = re.sub(r'\s*(//|;).*$', '', m.group(3)).strip()
            code[int(m.group(1), 16)] = (m.group(2), ops)
    relocs = {a: syms.get(s, syms.get('_' + s, 0)) for a, s in relocs.items()}
    text = open(bin_path, 'rb').read() if bin_path else b''
    return code, relocs, syms, text


BARE = re.compile(r'^(\s*)([0-9a-f]+):(\s+)(udot|sdot|usdot)\s*$')


def _fill_bare(dis, tool, obj):
    """LLVM 18's Apple-syntax printer drops the operands of udot/sdot: take them from the generic printer
    and write them the Apple way (udot.4s v6, v16, v4)"""
    if not any(BARE.match(l) for l in dis.split('\n')):
        return dis
    gen = subprocess.run([tool, '-d', '--no-show-raw-insn', '--triple=aarch64', '--mattr=+dotprod', obj],
                         capture_output=True, text=True).stdout
    full = {}
    for l in gen.split('\n'):
        m = re.match(r'^\s*([0-9a-f]+):\s+(udot|sdot|usdot)\s+(v\d+)\.(\w+),\s*(v\d+)\.\w+,\s*(v\d+)\.\w+(\[\d+\])?', l)
        if m:
            full[m.group(1)] = f'{m.group(2)}.{m.group(4)}\t{m.group(3)}, {m.group(5)}, {m.group(6)}{m.group(7) or ""}'
    out = []
    for l in dis.split('\n'):
        m = BARE.match(l)
        out.append(f'{m.group(1)}{m.group(2)}:{m.group(3)}{full[m.group(2)]}' if m and m.group(2) in full else l)
    return '\n'.join(out)


def _macho_section(path, sectname):
    """the bytes of a section of a 64-bit Mach-O object, by name (__text, __const, ...), or None"""
    import struct
    b = open(path, 'rb').read()
    if b[:4] != b'\xcf\xfa\xed\xfe':
        return None
    ncmds = struct.unpack_from('<I', b, 16)[0]
    off = 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from('<II', b, off)
        if cmd == 0x19:                          # LC_SEGMENT_64
            nsects = struct.unpack_from('<I', b, off + 64)[0]
            so = off + 72
            for _ in range(nsects):
                sname = b[so:so + 16].rstrip(b'\0').decode()
                addr, ssize, soff = struct.unpack_from('<QQI', b, so + 32)
                if sname == sectname:
                    return b[soff:soff + ssize]
                so += 80
        off += size
    return None


def disasm(obj, out):
    """NAME.s and NAME.bin from an object file, with llvm-objdump / llvm-objcopy (any version on PATH)."""
    tool = next((t for t in ('llvm-objdump', 'llvm-objdump-20', 'llvm-objdump-19', 'llvm-objdump-18') if shutil.which(t)), None)
    if tool is None and shutil.which('objdump') and 'LLVM' in subprocess.run(['objdump', '--version'],
                                                                             capture_output=True, text=True).stdout:
        tool = 'objdump'                       # macOS: Xcode's objdump is LLVM's
    cp = next((t for t in ('llvm-objcopy', 'llvm-objcopy-20', 'llvm-objcopy-19', 'llvm-objcopy-18') if shutil.which(t)), None)
    if not tool:
        raise RuntimeError('needs llvm-objdump (or an LLVM objdump)')
    dis = subprocess.run([tool, '-dr', '--no-show-raw-insn', '--triple=arm64-apple-macos', '--mattr=+dotprod', obj],
                         capture_output=True, text=True, check=True).stdout
    dis = _fill_bare(dis, tool, obj)
    # data symbols (tables in __const / .rodata) as "ADDR <name>:" lines, so load() resolves relocations to them
    symt = subprocess.run([tool, '-t', obj], capture_output=True, text=True).stdout
    extra = []
    for l in symt.split('\n'):
        m = re.match(r'^([0-9a-f]+)\s+\S+\s+O\s+(\S+)\s+(\S+)$', l)
        if m and not m.group(3).startswith(('ltmp', '.L')):
            extra.append(f'{m.group(1)} <{m.group(3)}>:')
    if extra:
        dis += '\n# data symbols\n' + '\n'.join(extra) + '\n'
    open(out + '.s', 'w').write(dis)
    # the image: every allocated section at its address (code and tables), zero between
    hdr = subprocess.run([tool, '-h', obj], capture_output=True, text=True).stdout
    image = bytearray()
    import tempfile
    for l in hdr.split('\n'):
        m = re.match(r'^\s*\d+\s+(\S+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+(TEXT|DATA|BSS)?', l)
        if not m or int(m.group(2), 16) == 0:
            continue
        name, size, vma = m.group(1), int(m.group(2), 16), int(m.group(3), 16)
        if vma > (1 << 20) or (m.group(4) == 'BSS'):
            continue
        sect = name if name.startswith('.') else ('__TEXT,' + name if name in ('__text', '__const', '__cstring')
                                                    else '__DATA,' + name)
        if cp:
            with tempfile.NamedTemporaryFile(delete=False) as t:
                tmp = t.name
            if subprocess.run([cp, '--dump-section', f'{sect}={tmp}', obj], capture_output=True).returncode:
                continue
            data = open(tmp, 'rb').read()
            os.unlink(tmp)
        else:                                  # no objcopy (macOS): read the section out of the Mach-O file
            data = _macho_section(obj, name)
            if data is None:
                continue
        if len(image) < vma:
            image += bytes(vma - len(image))
        image[vma:vma + len(data)] = data
    open(out + '.bin', 'wb').write(bytes(image))
    return out + '.s', out + '.bin'


# ---------------------------------------------------------------- the machine

def _join(bs):
    """bytes (low first) as one value; when they are the consecutive slices of one w-bit expression, that
    expression itself (so arithmetic split into bytes and put back together stays arithmetic for z3)"""
    k = len(bs)
    if k == 1:
        return bs[0]
    src = None
    for j, b in enumerate(bs):
        if not (z3.is_app_of(b, z3.Z3_OP_EXTRACT) and b.params() == [8 * j + 7, 8 * j]):
            break
        e = b.arg(0)
        if src is None:
            src = e
        elif not e.eq(src):
            break
    else:
        if src is not None and src.size() == 8 * k:
            return src
    return z3.Concat(*reversed(bs))


def lanes(v, w):
    k = w // 8
    return [_join(v[i * k:(i + 1) * k]) if k > 1 else v[i] for i in range(16 // k)]


def unlanes(ls, w):
    k = w // 8
    # wider lanes stay as raw slices of one simplified expression: _join puts them back without loss
    return [z3.Extract(8 * j + 7, 8 * j, z3.simplify(x)) if k > 1 else z3.simplify(x) for x in ls for j in range(k)]


def pmul8(a, b):
    r = z3.BitVecVal(0, 8)
    for i in range(8):
        r = r ^ z3.If(z3.Extract(i, i, b) == 1, a << i, z3.BitVecVal(0, 8))
    return r


def avg_round(x, y):
    return z3.Extract(8, 1, z3.ZeroExt(1, x) + z3.ZeroExt(1, y) + 1)


class Fork(Exception):
    def __init__(self, cond, taken, fall):
        self.cond, self.taken, self.fall = cond, taken, fall


class Machine:
    def __init__(self, code, relocs, mem_sym):
        self.code, self.relocs, self.mem_sym = code, relocs, mem_sym
        self.x = {i: bv(0) for i in range(32)}
        self.v = {i: [bv(0, 8)] * 16 for i in range(32)}
        self.flags = dict(N=0, Z=0, C=0, V=0)
        self.symcmp = None               # (a, b, width) of the last compare on symbolic values
        self.mem, self.stores, self.steps = {}, {}, 0
        self.symmem = None               # a z3 array: loads at symbolic addresses read it (santa/tv_loop.py)
        self.skip_stop = None            # a stop pc to run through once (a loop iteration starts at its head)

    def clone(self):
        m = copy.copy(self)
        m.x, m.v, m.mem, m.stores, m.flags = dict(self.x), dict(self.v), dict(self.mem), dict(self.stores), dict(self.flags)
        return m

    # registers and memory
    def rd(self, r):
        if r in ('xzr', 'wzr'):
            return bv(0)
        n = 31 if r == 'sp' else int(r[1:])
        val = self.x[n]
        return z3.ZeroExt(32, z3.Extract(31, 0, val)) if r[0] == 'w' else val

    def wr(self, r, val):
        if r in ('xzr', 'wzr'):
            return
        n = 31 if r == 'sp' else int(r[1:])
        if r[0] == 'w':
            val = z3.ZeroExt(32, z3.Extract(31, 0, val))
        self.x[n] = z3.simplify(val)

    def load8(self, a):
        if not isinstance(a, int):
            return z3.Select(self.symmem, a)
        return self.mem[a] if a in self.mem else self.mem_sym(a)

    def store8(self, a, e):
        e = z3.simplify(e)
        self.mem[a] = e
        self.stores[a] = e

    @staticmethod
    def imm(s):
        return int(s.strip().lstrip('#'), 0)

    def operand(self, ops, width):
        ops = [o.strip() for o in ops]
        if ops[0].startswith('#'):
            val = bv(self.imm(ops[0]))
            if len(ops) > 1 and ops[1].startswith('lsl'):
                val = val << self.imm(ops[1].split()[1])
            return val
        val = self.rd(ops[0])
        if len(ops) > 1:
            kind = ops[1].split()
            k, amt = kind[0], (self.imm(kind[1]) if len(kind) > 1 else 0)
            if k == 'sxtw':
                val = z3.SignExt(32, z3.Extract(31, 0, val)) << amt
            elif k == 'uxtw':
                val = z3.ZeroExt(32, z3.Extract(31, 0, val)) << amt
            elif k == 'lsl':
                val = val * (1 << amt)          # = val << amt; a product keeps z3's sum-of-monomials form
            elif k == 'lsr':
                val = z3.LShR(val, amt)
            elif k == 'asr':
                val = val >> amt
            else:
                raise NotImplementedError(ops[1])
        return val

    def setflags_sub(self, a, b, w):
        if not (is_conc(a) and is_conc(b)):
            self.symcmp = (a, b, w)
            return
        self.symcmp = None
        a, b = conc(a) & ((1 << w) - 1), conc(b) & ((1 << w) - 1)
        r = (a - b) & ((1 << w) - 1)
        sa, sb, sr = a >> (w - 1), b >> (w - 1), r >> (w - 1)
        self.flags = dict(N=sr, Z=int(r == 0), C=int(a >= b), V=int(sa != sb and sr != sa))

    def setflags_logic(self, r, w):
        if not is_conc(r):
            self.symcmp = (r, bv(0), w)
            return
        self.symcmp = None
        r = conc(r) & ((1 << w) - 1)
        self.flags = dict(N=r >> (w - 1), Z=int(r == 0), C=0, V=0)

    def cond_expr(self, c):
        """the condition as a z3 Bool (from the last symbolic compare) or a Python bool"""
        if self.symcmp is not None:
            a, b, w = self.symcmp
            a, b = z3.Extract(w - 1, 0, a), z3.Extract(w - 1, 0, b)
            return {'eq': a == b, 'ne': a != b, 'hs': z3.UGE(a, b), 'lo': z3.ULT(a, b), 'hi': z3.UGT(a, b),
                    'ls': z3.ULE(a, b), 'lt': a < b, 'ge': a >= b, 'gt': a > b, 'le': a <= b}[c]
        f = self.flags
        return {'eq': f['Z'] == 1, 'ne': f['Z'] == 0, 'lt': f['N'] != f['V'], 'ge': f['N'] == f['V'],
                'gt': f['Z'] == 0 and f['N'] == f['V'], 'le': f['Z'] == 1 or f['N'] != f['V'],
                'hs': f['C'] == 1, 'lo': f['C'] == 0, 'mi': f['N'] == 1, 'pl': f['N'] == 0,
                'hi': f['C'] == 1 and f['Z'] == 0, 'ls': f['C'] == 0 or f['Z'] == 1}[c]

    @staticmethod
    def vregs(s):
        return [int(r.strip()[1:]) for r in s.strip(' {}').split(',')]

    def addr(self, memop):
        m = re.match(r'\[(\w+)(?:,\s*(#?)(-?\w+))?\]', memop.strip())
        base = m.group(1)
        off = 0
        if m.group(3):
            off = int(m.group(3), 0) if m.group(2) else None
        a = self.rd(base)
        a = conc(a) if self.symmem is None or is_conc(a) else z3.simplify(a)
        if off is None:
            idx = self.rd(m.group(3))
            return base, a, idx
        return base, a + off, None

    def writeback(self, ops, memop, base, a):
        """post-index ([xn], #imm: xn += imm after the access) and pre-index ([xn, #imm]!: xn = the address)
        writeback (added for santa slothy: SLOTHY's loop shapes use post-incremented loads)"""
        k = ops.index(memop)
        if memop.rstrip().endswith('!'):
            self.wr(base, a)
        elif len(ops) > k + 1 and ops[k + 1].lstrip().startswith('#'):
            self.wr(base, self.rd(base) + self.imm(ops[k + 1]))

    def run(self, pc, max_steps=2000000):
        while True:
            if pc in getattr(self, 'stops', ()) and pc != self.skip_stop:
                self.pc = pc
                return
            self.skip_stop = None
            self.steps += 1
            if self.steps > max_steps:
                raise RuntimeError('too many steps')
            mn, opstr = self.code[pc]
            ops = [o.strip() for o in re.split(r',(?![^{]*\})(?![^\[]*\])', opstr)] if opstr else []
            nxt = pc + 4
            w = 32 if ops and ops[0][:1] == 'w' else 64
            if mn == 'ret':
                return
            elif mn == 'nop':
                pass
            elif mn == 'adrp':
                self.wr(ops[0], bv(self.relocs[pc]))
            elif mn == 'add' and pc in self.relocs:
                pass                                  # the low half of adrp + add: adrp gave the exact address
            elif mn == 'sxtw':
                self.wr(ops[0], z3.SignExt(32, z3.Extract(31, 0, self.rd(ops[1]))))
            elif mn in ('and', 'ands', 'bic', 'orr', 'eor'):
                a, b = self.rd(ops[1]), self.operand(ops[2:], w)
                r = {'and': a & b, 'ands': a & b, 'bic': a & ~b, 'orr': a | b, 'eor': a ^ b}[mn]
                self.wr(ops[0], r)
                if mn == 'ands':
                    self.setflags_logic(self.rd(ops[0]), w)
            elif mn == 'tst':
                self.setflags_logic(self.rd(ops[0]) & self.operand(ops[1:], w), w)
            elif mn in ('add', 'sub', 'adds', 'subs'):
                a, b = self.rd(ops[1]), self.operand(ops[2:], w)
                r = a + b if mn.startswith('add') else a - b
                if mn == 'subs':
                    self.setflags_sub(a, b, w)
                elif mn == 'adds':
                    self.setflags_sub(a, -b, w)
                self.wr(ops[0], r)
            elif mn == 'cmp':
                self.setflags_sub(self.rd(ops[0]), self.operand(ops[1:], w), w)
            elif mn == 'cmn':
                self.setflags_sub(self.rd(ops[0]), -self.operand(ops[1:], w), w)
            elif mn in ('asr', 'lsr', 'lsl'):
                a, k = self.rd(ops[1]), self.imm(ops[2])
                if w == 32:
                    a32 = z3.Extract(31, 0, a)
                    self.wr(ops[0], z3.ZeroExt(32, {'asr': a32 >> k, 'lsr': z3.LShR(a32, k), 'lsl': a32 << k}[mn]))
                else:
                    self.wr(ops[0], {'asr': a >> k, 'lsr': z3.LShR(a, k), 'lsl': a << k}[mn])
            elif mn == 'mov' and not ops[0].startswith('v'):
                self.wr(ops[0], self.operand(ops[1:], w))
            elif mn == 'madd':
                self.wr(ops[0], self.rd(ops[1]) * self.rd(ops[2]) + self.rd(ops[3]))
            elif mn in ('cinc', 'csel', 'cset'):
                c = self.cond_expr(ops[-1])
                c = c if not isinstance(c, bool) else z3.BoolVal(c)
                if mn == 'cinc':
                    self.wr(ops[0], z3.If(c, self.rd(ops[1]) + 1, self.rd(ops[1])))
                elif mn == 'cset':
                    self.wr(ops[0], z3.If(c, bv(1), bv(0)))
                else:
                    self.wr(ops[0], z3.If(c, self.rd(ops[1]), self.rd(ops[2])))
            elif mn in ('cbz', 'cbnz'):
                val = self.rd(ops[0])
                tgt = int(ops[1].split()[0], 16)
                if is_conc(val):
                    if (conc(val) == 0) == (mn == 'cbz'):
                        nxt = tgt
                else:
                    c = val == 0 if mn == 'cbz' else val != 0
                    raise Fork(z3.simplify(c), tgt, pc + 4)
            elif mn == 'b':
                nxt = int(ops[0].split()[0], 16)
            elif mn.startswith('b.'):
                c = self.cond_expr(mn[2:])
                tgt = int(ops[0].split()[0], 16)
                if isinstance(c, bool):
                    nxt = tgt if c else nxt
                else:
                    raise Fork(z3.simplify(c), tgt, pc + 4)
            elif mn in ('ldrb', 'strb', 'ldrsw'):
                base, a, idx = self.addr(ops[1])
                if mn == 'ldrsw':
                    b = [self.load8(a + i) for i in range(4)]
                    self.wr(ops[0], z3.SignExt(32, z3.Concat(*reversed(b))))
                elif mn == 'ldrb' and idx is not None and not is_conc(idx):
                    val = z3.BitVecVal(0, 8)            # a table lookup at a symbolic index
                    for t in range(256):
                        if a + t not in self.mem and self.mem_sym(a + t, probe=True) is None:
                            continue
                        val = z3.If(idx == t, self.load8(a + t), val)
                    self.wr(ops[0], z3.ZeroExt(56, val))
                else:
                    if idx is not None:
                        a += conc(idx)
                    if mn == 'ldrb':
                        self.wr(ops[0], z3.ZeroExt(56, self.load8(a)))
                    else:
                        self.store8(a, z3.Extract(7, 0, self.rd(ops[0])))
                if len(ops) > 2:
                    self.wr(base, self.rd(base) + self.imm(ops[2]))
            elif mn in ('ldr', 'ldp') and ops[0][0] == 'q':
                regs = [int(o[1:]) for o in ops if re.match(r'^q\d+$', o)]
                memop = next(o for o in ops if o.startswith('['))
                base, a, idx = self.addr(memop)
                if idx is not None:
                    a += conc(idx)
                for k, r in enumerate(regs):
                    self.v[r] = [self.load8(a + 16 * k + i) for i in range(16)]
                self.writeback(ops, memop, base, a)
            elif mn in ('ld1.16b', 'ld4.16b', 'st1.16b', 'st2.16b'):
                regs = self.vregs(ops[0])
                base, a, _ = self.addr(ops[1])
                n = len(regs)
                if mn == 'ld1.16b':
                    for k, r in enumerate(regs):
                        self.v[r] = [self.load8(a + 16 * k + i) for i in range(16)]
                elif mn == 'ld4.16b':
                    for k, r in enumerate(regs):
                        self.v[r] = [self.load8(a + 4 * i + k) for i in range(16)]
                elif mn == 'st1.16b':
                    for k, r in enumerate(regs):
                        for i in range(16):
                            self.store8(a + 16 * k + i, self.v[r][i])
                else:
                    for i in range(16):
                        for k, r in enumerate(regs):
                            self.store8(a + n * i + k, self.v[r][i])
                if len(ops) > 2:
                    self.wr(base, self.rd(base) + self.imm(ops[2]))
            elif mn.startswith('movi.'):
                d, imm = int(ops[0][1:]), int(ops[1].lstrip('#'), 0)
                if len(ops) > 2 and ops[2].startswith('lsl'):
                    imm <<= self.imm(ops[2].split()[1])
                lane = {'movi.8h': 16, 'movi.4h': 16, 'movi.4s': 32, 'movi.2s': 32, 'movi.16b': 8, 'movi.8b': 8}.get(mn)
                if lane:
                    self.v[d] = unlanes([bv(imm, lane)] * (128 // lane), lane)
                else:                                   # movi.2d / d: a 64-bit byte mask, as written
                    self.v[d] = [bv((imm >> (8 * (i % 8))) & 255, 8) for i in range(16)]
            elif mn == 'ldr' and ops[0][0] == 'd':
                memop = next(o for o in ops if o.startswith('['))
                base, a, idx = self.addr(memop)
                if idx is not None:
                    a += conc(idx)
                self.v[int(ops[0][1:])] = [self.load8(a + i) for i in range(8)] + [bv(0, 8)] * 8
                self.writeback(ops, memop, base, a)
            elif mn in ('ushll.8h', 'uxtl.8h') and (mn == 'uxtl.8h' or self.imm(ops[2]) == 0):
                a = self.v[int(ops[1][1:])]
                self.v[int(ops[0][1:])] = unlanes([z3.ZeroExt(8, a[i]) for i in range(8)], 16)
            elif mn in ('ushll2.8h', 'uxtl2.8h') and (mn == 'uxtl2.8h' or self.imm(ops[2]) == 0):
                a = self.v[int(ops[1][1:])]                 # the upper eight bytes (santa slothy's 16-byte steps)
                self.v[int(ops[0][1:])] = unlanes([z3.ZeroExt(8, a[8 + i]) for i in range(8)], 16)
            elif mn in ('umlal.4s', 'umlal2.4s'):
                d = int(ops[0][1:])
                a, b, acc = lanes(self.v[int(ops[1][1:])], 16), lanes(self.v[int(ops[2][1:])], 16), lanes(self.v[d], 32)
                o = 4 if mn == 'umlal2.4s' else 0
                self.v[d] = unlanes([acc[i] + z3.ZeroExt(16, a[o + i]) * z3.ZeroExt(16, b[o + i]) for i in range(4)], 32)
            elif mn == 'udot.4s':
                d = int(ops[0][1:])
                a, b, acc = self.v[int(ops[1][1:])], self.v[int(ops[2][1:])], lanes(self.v[d], 32)
                self.v[d] = unlanes([acc[i] + sum(z3.ZeroExt(24, a[4 * i + k]) * z3.ZeroExt(24, b[4 * i + k])
                                                  for k in range(4)) for i in range(4)], 32)
            elif mn in ('add.8h', 'add.4s', 'add.2d', 'sub.8h', 'sub.4s'):
                w2 = {'8h': 16, '4s': 32, '2d': 64}[mn.split('.')[1]]
                a, b = lanes(self.v[int(ops[1][1:])], w2), lanes(self.v[int(ops[2][1:])], w2)
                self.v[int(ops[0][1:])] = unlanes([x + y if mn.startswith('add') else x - y for x, y in zip(a, b)], w2)
            elif mn in ('uzp1.16b', 'uzp2.16b', 'zip1.16b', 'zip2.16b', 'urhadd.16b', 'mov.16b', 'pmul.16b',
                        'cmhs.16b', 'cmhi.16b', 'cmeq.16b', 'sub.16b', 'add.16b', 'and.16b', 'orr.16b',
                        'eor.16b', 'ext.16b', 'umin.16b', 'umax.16b'):
                d = int(ops[0][1:])
                s = [self.v[int(o[1:])] for o in ops[1:] if re.match(r'^v\d+$', o)]
                a = s[0]
                b = s[1] if len(s) > 1 else None
                ff, zz = bv(255, 8), bv(0, 8)
                r = {
                    'mov.16b': lambda: list(a),
                    'urhadd.16b': lambda: [avg_round(x, y) for x, y in zip(a, b)],
                    'uzp1.16b': lambda: (a + b)[0::2],
                    'uzp2.16b': lambda: (a + b)[1::2],
                    'zip1.16b': lambda: [e for p in zip(a[:8], b[:8]) for e in p],
                    'zip2.16b': lambda: [e for p in zip(a[8:], b[8:]) for e in p],
                    'pmul.16b': lambda: [pmul8(x, y) for x, y in zip(a, b)],
                    'cmhs.16b': lambda: [z3.If(z3.UGE(x, y), ff, zz) for x, y in zip(a, b)],
                    'cmhi.16b': lambda: [z3.If(z3.UGT(x, y), ff, zz) for x, y in zip(a, b)],
                    'cmeq.16b': lambda: [z3.If(x == y, ff, zz) for x, y in zip(a, b)],
                    'sub.16b': lambda: [x - y for x, y in zip(a, b)],
                    'add.16b': lambda: [x + y for x, y in zip(a, b)],
                    'and.16b': lambda: [x & y for x, y in zip(a, b)],
                    'orr.16b': lambda: [x | y for x, y in zip(a, b)],
                    'eor.16b': lambda: [x ^ y for x, y in zip(a, b)],
                    'umin.16b': lambda: [z3.If(z3.ULE(x, y), x, y) for x, y in zip(a, b)],
                    'umax.16b': lambda: [z3.If(z3.UGE(x, y), x, y) for x, y in zip(a, b)],
                    'ext.16b': lambda: (a + b)[self.imm(ops[3]):self.imm(ops[3]) + 16],
                }[mn]()
                self.v[d] = [z3.simplify(e) for e in r]
            elif mn in ('smax.16b', 'smin.16b'):
                a, b = self.v[int(ops[1][1:])], self.v[int(ops[2][1:])]
                f = (lambda x, y: z3.If(x >= y, x, y)) if mn == 'smax.16b' else (lambda x, y: z3.If(x <= y, x, y))
                self.v[int(ops[0][1:])] = [z3.simplify(f(x, y)) for x, y in zip(a, b)]
            elif mn in ('cmgt.16b', 'cmge.16b', 'cmlt.16b') and len(ops) == 3 and ops[2].startswith('#'):
                a, k = self.v[int(ops[1][1:])], bv(self.imm(ops[2]), 8)
                c = {'cmgt.16b': lambda x: x > k, 'cmge.16b': lambda x: x >= k, 'cmlt.16b': lambda x: x < k}[mn]
                self.v[int(ops[0][1:])] = [z3.simplify(z3.If(c(x), bv(255, 8), bv(0, 8))) for x in a]
            elif mn in ('bit.16b', 'bif.16b', 'bsl.16b'):
                d = int(ops[0][1:])
                dv, n_, m_ = self.v[d], self.v[int(ops[1][1:])], self.v[int(ops[2][1:])]
                if mn == 'bit.16b':      # d = (n & m) | (d & ~m)
                    r = [(x & mm) | (y & ~mm) for y, x, mm in zip(dv, n_, m_)]
                elif mn == 'bif.16b':    # d = (d & m) | (n & ~m)
                    r = [(y & mm) | (x & ~mm) for y, x, mm in zip(dv, n_, m_)]
                else:                    # d = (n & d) | (m & ~d)
                    r = [(x & y) | (z & ~y) for y, x, z in zip(dv, n_, m_)]
                self.v[d] = [z3.simplify(e) for e in r]
            elif mn == 'uadalp.8h':
                d = int(ops[0][1:])
                a, acc = self.v[int(ops[1][1:])], lanes(self.v[d], 16)
                self.v[d] = unlanes([acc[i] + z3.ZeroExt(8, a[2 * i]) + z3.ZeroExt(8, a[2 * i + 1]) for i in range(8)], 16)
            elif mn == 'uaddlv.8h':
                a = lanes(self.v[int(ops[1][1:])], 16)
                self.v[int(ops[0][1:])] = unlanes([sum((z3.ZeroExt(16, x) for x in a), bv(0, 32))], 32) + [bv(0, 8)] * 12
            elif mn == 'dup.16b':
                self.v[int(ops[0][1:])] = [z3.simplify(z3.Extract(7, 0, self.rd(ops[1])))] * 16
            elif mn == 'uaddlp.8h':
                a = self.v[int(ops[1][1:])]
                self.v[int(ops[0][1:])] = unlanes([z3.ZeroExt(8, a[2 * i]) + z3.ZeroExt(8, a[2 * i + 1]) for i in range(8)], 16)
            elif mn == 'uadalp.4s':
                d = int(ops[0][1:])
                a, acc = lanes(self.v[int(ops[1][1:])], 16), lanes(self.v[d], 32)
                self.v[d] = unlanes([acc[i] + z3.ZeroExt(16, a[2 * i]) + z3.ZeroExt(16, a[2 * i + 1]) for i in range(4)], 32)
            elif mn == 'addv.4s':
                a = lanes(self.v[int(ops[1][1:])], 32)
                self.v[int(ops[0][1:])] = unlanes([a[0] + a[1] + a[2] + a[3]], 32) + [bv(0, 8)] * 12
            elif mn == 'umaxv.16b':
                a = self.v[int(ops[1][1:])]
                mx = a[0]
                for e in a[1:]:
                    mx = z3.If(z3.UGT(e, mx), e, mx)
                self.v[int(ops[0][1:])] = [z3.simplify(mx)] + [bv(0, 8)] * 15
            elif mn == 'fmov':
                self.wr(ops[0], z3.ZeroExt(32, _join(self.v[int(ops[1][1:])][:4])))
            else:
                raise NotImplementedError('%s %s' % (mn, opstr))
            pc = nxt


def explore(m, entry, assume, max_paths=4096):
    """every path from entry: [(path conditions, final machine)]"""
    work, finals = [(m, entry, [])], []
    while work:
        mm, pc, path = work.pop()
        try:
            mm.run(pc)
            finals.append((path, mm))
        except Fork as f:
            for cond, dest in ((f.cond, f.taken), (z3.Not(f.cond), f.fall)):
                s = z3.Solver()
                s.add(assume + path + [cond])
                if s.check() != z3.unsat:
                    m2 = mm.clone()
                    m2.symcmp = None
                    work.append((m2, dest, path + [cond]))
            if len(work) + len(finals) > max_paths:
                raise RuntimeError('more than %d paths' % max_paths)
    return finals


# ---------------------------------------------------------------- presets

def _day02(part):
    letters_alpha = b'roygbv'

    def setup(n, text):
        P = 0x100000
        xs = [z3.BitVec('c%d' % i, 8) for i in range(n)]

        def mem_sym(a, probe=False):
            if P <= a < P + n:
                return xs[a - P]
            if a < len(text):
                return bv(text[a], 8)
            if probe:
                return None
            raise RuntimeError('read outside the program and the tables: %#x' % a)
        assume = [z3.Or([x == c for c in letters_alpha]) for x in xs]
        return mem_sym, {0: P, 1: n}, assume, xs

    def reference(n, xs):
        B = lambda k: z3.BitVecVal(k, 64)
        col = lambda x: z3.If(x == ord('r'), B(0), z3.If(x == ord('o'), B(1), z3.If(x == ord('y'), B(2),
                        z3.If(x == ord('g'), B(3), z3.If(x == ord('b'), B(4), B(5))))))
        if part == 1:
            laps, prev = B(0), B(0)
            for x in xs:
                c = col(x)
                laps = laps + z3.If(z3.ULE(c, prev), B(1), B(0))
                prev = c
            return 6 * laps + prev
        mk = B(0)
        for c, key in ((1, 5), (2, 4), (3, 3), (4, 2), (5, 1)):
            present = z3.Or([x == letters_alpha[c] for x in xs])
            mk = z3.If(z3.And(present, z3.UGT(B(key), mk)), B(key), mk)
        return B(6 * n) - mk

    return dict(entry='_d2_part%d' % part, setup=setup, reference=reference, result='x0',
                about='02/asm/day02_aarch64.S d2_part%d against 02/day02.c' % part)


def _yuv420(fmt):
    yo, uo, vo = (1, 0, 2) if fmt == 'uyvy' else (0, 1, 3)

    def check_shape(code, relocs, syms, text, entry, w, h):
        SRC, Y, U, V, SP = 0x100000, 0x400000, 0x600000, 0x700000, 0x900000
        ss, ls, cs = 2 * w + 32, w + 16, (w + 1) // 2 + 16
        cache = {}

        def mem_sym(a, probe=False):
            if a not in cache:
                cache[a] = z3.BitVec('m_%x' % a, 8)
            return cache[a]
        m = Machine(code, relocs, mem_sym)
        for i, val in enumerate((Y, U, V, SRC, w, h, ls, cs)):
            m.x[i] = bv(val)
        m.x[31] = bv(SP)
        for i in range(4):
            m.mem[SP + i] = bv((ss >> (8 * i)) & 255, 8)
        finals = explore(m, entry, [])
        spec = {}
        cw = (w + 1) // 2
        for y in range(h):
            row = SRC + y * ss
            for i in range(w):
                spec[Y + y * ls + i] = mem_sym(row + 2 * i + yo)
            if y & 1:
                prev, r = row - ss, y // 2
                for i in range(cw):
                    spec[U + r * cs + i] = avg_round(mem_sym(prev + 4 * i + uo), mem_sym(row + 4 * i + uo))
                    spec[V + r * cs + i] = avg_round(mem_sym(prev + 4 * i + vo), mem_sym(row + 4 * i + vo))
        for path, mm in finals:
            if set(mm.stores) != set(spec):
                return False, 'stores %d bytes, the C %d (%d outside, %d missing)' % (
                    len(mm.stores), len(spec), len(set(mm.stores) - set(spec)), len(set(spec) - set(mm.stores)))
            s = z3.Solver()
            s.add(path + [z3.Or([mm.stores[a] != spec[a] for a in spec] or [z3.BoolVal(False)])])
            if s.check() != z3.unsat:
                return False, 'a stored byte differs'
        return True, 'equal for every input (%d paths)' % len(finals)

    return dict(entry='_ff_%stoyuv420_neon' % fmt, shape=check_shape,
                about='FFmpeg ff_%stoyuv420_neon against %stoyuv420_c' % (fmt, fmt))


def _d5_sum():
    """Day 5's d5_sum: the sum of v over reach[v] = 1, reach a 0/1 byte per v. The length is fixed in the
    code (mov x8, #10048); a proof at length n patches that immediate, so n must be a multiple of the
    step (16 bytes for the udot loop, 8 for the uxtl/umlal one)."""
    def setup(n, text):
        P = 0x100000
        # each reach byte is 0 or 1: one bit, zero-extended (the precondition as structure, not as a constraint:
        # z3 bit-blasts 1 bit per byte instead of 8)
        xs = [z3.ZeroExt(7, z3.BitVec('r%d' % i, 1)) for i in range(n)]

        def mem_sym(a, probe=False):
            if P <= a < P + n:
                return xs[a - P]
            if a < len(text):
                return bv(text[a], 8)
            if probe:
                return None
            raise RuntimeError('read outside reach and the tables: %#x' % a)
        return mem_sym, {0: P}, [], xs

    def reference(n, xs):
        return z3.ZeroExt(32, sum((z3.ZeroExt(24, x) * v for v, x in enumerate(xs)), z3.BitVecVal(0, 32)))

    def patch(code, n):
        c = dict(code)
        for a, (mn, ops) in c.items():
            if mn == 'mov' and re.match(r'x8,\s*#0x2740\b', ops):
                c[a] = (mn, f'x8, #{n:#x}')
        return c
    return dict(entry='_d5_sum', setup=setup, reference=reference, result='x0', bits=32, patch=patch, linear=True,
                about='05/asm/day05_aarch64.S d5_sum (udot or uxtl/umlal) against its contract: sum of v over reach[v]')


def _d4_p1k():
    """Day 4's d4_p1k: for each line (8 doubled cell codes; 2c for a color, 0x7e '?', 0x14 a doubled
    newline), its least period p (cells in one class mod p never two different colors; cells from the first
    newline on count as '?'), summed as p - 1 over 16 lines a group. The length is the number of groups."""
    codes = [2 * c for c in b'roygbv?'] + [0x14]

    def setup(n, text):
        P = 0x100000
        # each byte is one of the 8 codes: a 3-bit choice, so the domain is structure, not constraints
        def code_of(k):
            e = bv(codes[7], 8)
            for i in range(6, -1, -1):
                e = z3.If(k == i, bv(codes[i], 8), e)
            return e
        xs = [code_of(z3.BitVec('s%d' % i, 3)) for i in range(128 * n)]

        def mem_sym(a, probe=False):
            if P <= a < P + 128 * n:
                return xs[a - P]
            if a < len(text):
                return bv(text[a], 8)
            if probe:
                return None
            raise RuntimeError('read outside slots and the tables: %#x' % a)
        return mem_sym, {0: P, 1: n}, [], xs

    def reference(n, xs):
        total = z3.BitVecVal(0, 64)
        for line in range(16 * n):
            c = xs[8 * line:8 * line + 8]
            eff, ended = [], z3.BoolVal(False)
            for x in c:
                ended = z3.Or(ended, x == 0x14)
                eff.append(z3.If(ended, bv(0x7e, 8), x))
            color = [z3.UGE(e, 0xc4) for e in eff]
            conf = {(i, j): z3.And(color[i], color[j], eff[i] != eff[j]) for i in range(8) for j in range(i + 1, 8)}
            good = [z3.Not(z3.Or([conf[i, j] for (i, j) in conf if (j - i) % q == 0] or [z3.BoolVal(False)]))
                    for q in range(1, 8)]
            p = z3.BitVecVal(8, 64)
            for q in range(7, 0, -1):
                p = z3.If(good[q - 1], z3.BitVecVal(q, 64), p)
            total = total + p - 1
        return total
    def custom(code, relocs, syms, text, e, n):
        """a cut-point proof: (1) at the loop's uadalp, byte lane k of v0 is p_k - 1 for line k, checked lane
        by lane (each query sees one line's 8 bytes); (2) from that cut to the return, with v0 any 16 bytes per
        group, the result is the sum of those bytes (sums of products: a polynomial identity)"""
        cut = next(a for a in sorted(code) if a >= e and code[a][0] == 'uadalp.8h')
        lat = [a for a in sorted(code) if a >= cut and code[a][0] == 'ret'][0]
        mem_sym, regs, assume, xs = setup(1, text)
        m = Machine(code, relocs, mem_sym)
        for r, val in regs.items():
            m.x[r] = bv(val)
        m.x[31] = bv(0x900000)
        m.stops = {cut}
        fin = explore(m, e, assume)
        if len(fin) != 1 or getattr(fin[0][1], 'pc', None) != cut:
            return False, 'did not reach the accumulation in one path'
        v0 = fin[0][1].v[0]
        for k in range(16):
            want = z3.Extract(7, 0, reference(1, xs[8 * k:8 * k + 8] + [bv(0x14, 8)] * 120) -
                              reference(1, [bv(0x14, 8)] * 128))
            sv = canary.Solver()
            sv.add(v0[k] != want)
            if sv.check() != z3.unsat:
                return False, f'line {k}: the per-line count differs'
        # (2) the step at the cut: v31's halfword lanes gain the byte pairs of v0 (any bytes, any v31)
        ts = [z3.BitVec(f't{k}', 8) for k in range(16)]
        acc = [z3.BitVec(f'a{i}', 16) for i in range(8)]
        zero = lambda a, probe=False: bv(text[a], 8) if a < len(text) else bv(0, 8)
        m2 = Machine(code, relocs, zero)
        m2.v[0], m2.v[31] = list(ts), unlanes(acc, 16)
        m2.stops = {cut + 4}
        m2.run(cut)
        got = lanes(m2.v[31], 16)
        for i in range(8):
            want = acc[i] + z3.ZeroExt(8, ts[2 * i]) + z3.ZeroExt(8, ts[2 * i + 1])
            if not z3.is_true(z3.simplify(got[i] == want)):
                sv = canary.Solver()
                sv.add(got[i] != want)
                if sv.check() != z3.unsat:
                    return False, 'the accumulation step differs'
        # (3) the exit: the result is the sum of v31's halfword lanes
        done = next(a for a in sorted(code) if a > cut and code[a][0] == 'uaddlv.8h')
        m3 = Machine(code, relocs, zero)
        m3.v[31] = unlanes(acc, 16)
        m3.run(done)
        want = sum((z3.ZeroExt(16, x) for x in acc), z3.BitVecVal(0, 32))
        if not (z3.simplify(z3.Extract(31, 0, m3.x[0]) - want, som=True).eq(z3.BitVecVal(0, 32))):
            return False, 'the final sum differs'
        return True, ('every line\'s count at the cut, the accumulation step and the final sum: equal for every '
                      'input (any number of groups below 4681, where no halfword lane can wrap)')
    return dict(entry='_d4_p1k', setup=setup, reference=reference, result='x0', bits=32, custom=custom,
                about='04/asm/day04_aarch64.S d4_p1k against its contract: sum over lines of (least period - 1)')


PRESETS = {'day04-p1k': _d4_p1k, 'day05-sum': _d5_sum, 'day02-part1': lambda: _day02(1), 'day02-part2': lambda: _day02(2),
           'uyvy420': lambda: _yuv420('uyvy'), 'yuyv420': lambda: _yuv420('yuyv')}
from . import tv_x86 as _x86          # noqa: E402
PRESETS.update(_x86.PRESETS)


def check(preset, code, relocs, syms, text, n, entry=None, cert=None):
    """(proved, message) for one length (a width, for the yuv presets: heights 2 to 5). With cert=DIR each path's
    z3 proof also gets an LRAT certificate checked by Lean (santa/cert_sat.py); the shape and custom presets, and paths
    closed by polynomial normalization, keep the z3 label."""
    p = PRESETS[preset]()
    e = syms.get(entry or p['entry'], min(code))     # a listing of one function may carry no symbol line
    if 'shape' in p:
        for h in (2, 3, 4, 5):          # 4 and 5: the loop over row pairs runs more than once
            ok, msg = p['shape'](code, relocs, syms, text, e, n, h)
            if not ok:
                return False, f'height {h}: {msg}'
        return True, msg
    if 'custom' in p:
        return p['custom'](code, relocs, syms, text, e, n)
    if 'patch' in p:
        code = p['patch'](code, n)
    mem_sym, regs, assume, xs = p['setup'](n, text)
    m = Machine(code, relocs, mem_sym)
    for r, val in regs.items():
        m.x[r] = bv(val)
    m.x[31] = bv(0x900000)
    finals = explore(m, e, assume)
    want = p['reference'](n, xs)
    bits = p.get('bits', 64)
    if bits < 64:
        want = z3.Extract(bits - 1, 0, want)
    certs = []
    for k, (path, mm) in enumerate(finals):
        got = z3.Extract(bits - 1, 0, mm.rd(p['result']))
        if p.get('linear') and not path:
            # both sides are sums of products: equal as polynomials over Z/2^bits is a proof for every input;
            # a nonzero difference is checked on random inputs (a refutation) before the solver is asked
            d = z3.simplify(got - want, som=True)
            if z3.is_bv_value(d) and d.as_long() == 0:
                certs.append('polynomial identity (z3 simplify, not certified)')
                continue
            rnd = random.Random(n)
            leaves = sorted({str(v): v for x in xs for v in _vars(x)}.values(), key=str)
            for _ in range(32):
                sub = [(v, z3.BitVecVal(rnd.getrandbits(v.size()), v.size())) for v in leaves]
                if z3.simplify(z3.substitute(d, *sub)).as_long() != 0:
                    return False, 'counterexample: differs on a random input'
        s = canary.Solver()
        s.add(assume + path + [got != want])
        r = s.check()
        if r == z3.sat:
            return False, 'counterexample: ' + ''.join(chr(s.model().eval(x, model_completion=True).as_long() & 255) for x in xs)
        if r != z3.unsat:
            return False, 'z3: unknown'
        if cert:
            from . import cert_sat
            certs.append(cert_sat.certify_and_check(list(s.assertions()), f'tv_{preset}_n{n}_path{k}',
                                                    f'santa tv {preset} n = {n}, path {k}: equal to the reference', cert))
    msg = 'equal for every input (%d paths)' % len(finals)
    if cert:
        msg += ''.join(f'\n    path {k}: {c}' for k, c in enumerate(certs))
    return True, msg


def _vars(e):
    """the uninterpreted constants of a z3 expression"""
    out, todo = [], [e]
    while todo:
        x = todo.pop()
        if z3.is_const(x) and x.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            out.append(x)
        else:
            todo += list(x.children())
    return out


SWAPS = [('cmhs.16b', 'cmhi.16b'), ('uzp1.16b', 'uzp2.16b'), ('zip1.16b', 'zip2.16b'), ('add.16b', 'sub.16b'),
         ('umlal.4s', 'umlal2.4s'), ('add.8h', 'sub.8h'), ('tst', 'cmn'), ('ushll.8h', 'ushll2.8h'),
         ('b.hi', 'b.hs'), ('b.lo', 'b.ls'), ('b.eq', 'b.ne'), ('cinc', 'csel'), ('umin.16b', 'umax.16b')]


def function_end(code, syms, entry):
    """the next code symbol's address after entry (data symbols and local labels left out), or None"""
    after = [a for n, a in syms.items() if a > entry and a in code and not n.startswith(('.', 'ltmp', 'L'))]
    return min(after) if after else None


def mutants(code, entry, k, seed=1, end=None):
    """up to k (address, mutated code) pairs, each one instruction of the function at entry changed"""
    rnd = random.Random(seed)
    cands = []
    for a, (mn, ops) in sorted(code.items()):
        if a < entry or (end is not None and a >= end):
            continue
        for x, y in SWAPS:
            if mn == x or mn == y:
                if mn in ('cinc', 'csel'):
                    continue
                cands.append((a, (y if mn == x else x, ops)))
    rnd.shuffle(cands)
    out = []
    for a, ins in cands[:k]:
        c = dict(code)
        c[a] = ins
        out.append((a, c))
    return out


def main(argv=None):
    if argv and argv[0] == 'loop':
        from . import tv_loop
        return tv_loop.main(argv[1:])
    ap = argparse.ArgumentParser(prog='santa tv', description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    pd = sub.add_parser('disasm')
    pd.add_argument('obj')
    pd.add_argument('--out', required=True)
    pd.add_argument('--x86', action='store_true', help='an x86-64 object (GNU objdump, Intel syntax)')
    pc = sub.add_parser('check')
    pc.add_argument('preset', choices=sorted(PRESETS))
    pc.add_argument('dis')
    pc.add_argument('bin', nargs='?')
    pc.add_argument('--lengths', required=True)
    pc.add_argument('--entry')
    pc.add_argument('--mutants', type=int, default=0)
    pc.add_argument('--cert', metavar='DIR', help='LRAT-certify each path proof into DIR and check it with Lean')
    sub.add_parser('presets')
    a = ap.parse_args(argv)
    if a.cmd == 'presets':
        for k in sorted(PRESETS):
            print(f'{k:12s} {PRESETS[k]()["about"]}')
        return 0
    if a.cmd == 'disasm':
        print('wrote %s and %s' % (_x86.disasm(a.obj, a.out) if a.x86 else disasm(a.obj, a.out)))
        return 0
    if z3 is None:
        print('santa tv needs z3: uv run --with z3-solver santa tv ...')
        return 2
    if a.preset in _x86.PRESETS:
        return main_x86(a)
    code, relocs, syms, text = load(a.dis, a.bin)
    ns = [int(x) for x in a.lengths.split(',')]
    allok = True
    for n in ns:
        ok, msg = check(a.preset, code, relocs, syms, text, n, a.entry, cert=a.cert)
        print(f'{a.preset} n = {n:4d}: {"PROVED" if ok else "FAILED"} ({msg})', flush=True)
        allok &= ok
    if a.mutants:
        e = syms.get(a.entry or PRESETS[a.preset]()['entry'], min(code))
        killed = 0
        ms = mutants(code, e, a.mutants, end=function_end(code, syms, e))
        for addr, mc in ms:
            dead = False
            for n in ns:
                try:
                    ok, _ = check(a.preset, mc, relocs, syms, text, n, a.entry)
                except Exception:
                    ok = False                        # a mutant that crashes the run is caught too
                if not ok:
                    dead = True
                    break
            killed += dead
            print(f'  mutant at {addr:#x} ({mc[addr][0]}): {"refuted" if dead else "SURVIVED"}', flush=True)
        print(f'{killed} of {len(ms)} mutants refuted at these lengths')
    return 0 if allok else 1


def main_x86(a):
    code, syms, text, nxt = _x86.load(a.dis, a.bin)
    ns = [int(x) for x in a.lengths.split(',')]
    allok = True
    for n in ns:
        ok, msg = _x86.check(a.preset, code, syms, text, nxt, n, a.entry)
        print(f'{a.preset} n = {n:4d}: {"PROVED" if ok else "FAILED"} ({msg})', flush=True)
        allok &= ok
    if a.mutants:
        e = syms.get(a.entry or _x86.PRESETS[a.preset]()['entry'], min(code))
        ms = _x86.mutants(code, e, a.mutants, end=_x86.function_end(syms, e))
        killed = 0
        for addr, mc in ms:
            dead = False
            for n in ns:
                try:
                    ok, _ = _x86.check(a.preset, mc, syms, text, nxt, n, a.entry)
                except Exception:
                    ok = False
                if not ok:
                    dead = True
                    break
            killed += dead
            print(f'  mutant at {addr:#x} ({mc[addr][0]}): {"refuted" if dead else "SURVIVED"}', flush=True)
        print(f'{killed} of {len(ms)} mutants refuted at these lengths')
    return 0 if allok else 1


if __name__ == '__main__':
    sys.exit(main())
