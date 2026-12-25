"""santa tv for x86-64: the SSE2/AVX2 subset FFmpeg's uyvytoyuv420 helpers use. AI-assisted (Claude), human
review required.

    python3 -m santa tv disasm OBJ.o --out NAME --x86          NAME.s (objdump -M intel) and NAME.bin
    python3 -m santa tv check x86-uyvy-y-sse2 NAME.s NAME.bin --lengths 1,15,16,17,40 [--mutants K]

The same method as the AArch64 machine (santa/tv.py): the object code runs instruction by instruction, input
bytes are z3 variables, pointers and counts concrete, every store recorded, and the stores must equal the C
reference's for every input. Flags are concrete (the trip counts are), so branches never split here.

Instructions: mov, movzx, lea, add, sub, inc, dec, shr, cmp, test, jcc, jmp, ret, vzeroupper; movdqu, movdqa,
vmovdqu (loads and stores), psrlw, packuswb, packsswb, pcmpeqw, pand, pavgb, paddb and their VEX forms
(128 and 256 bits; a memory source is allowed), vpermq, vpermd. Legacy SSE keeps a ymm register's upper half;
VEX zeroes it, as the hardware does.

Also xor (registers), vmovd r32 xmm, and for examples/isa3's d5_sum: pxor, paddw/d, psubw/d, pmaddwd,
pmovzxbw, pshufd, vextracti128.

Presets (references from the C comments of the FFmpeg patch, santa/experiments/ffmpeg_simd):
  x86-d5-sum-avx2                       examples/isa3/d5_sum_avx2.S: the sum of v over reach[v] = 1 (0/1 bytes)
  x86-uyvy-y-sse2, x86-uyvy-y-avx2      dst[i] = src[2 i + 1], i < count
  x86-uyvy-uv-sse2, x86-uyvy-uv-avx2    u[i] = (s0[4 i] + s1[4 i] + 1) >> 1, v[i] likewise at 4 i + 2
"""
import copy
import random
import re
import shutil
import subprocess

try:
    import z3
    from . import canary
except ImportError:
    z3 = None

INS = re.compile(r'^\s*([0-9a-f]+):\s+([a-z][\w.]*)\s*(.*)$')
SYM = re.compile(r'^([0-9a-f]+) <([\w.$]+)>:')

GPR = ['rax', 'rcx', 'rdx', 'rbx', 'rsp', 'rbp', 'rsi', 'rdi'] + [f'r{i}' for i in range(8, 16)]
SUB = {}
for _i, (_q, _d, _w, _b) in enumerate([('rax', 'eax', 'ax', 'al'), ('rcx', 'ecx', 'cx', 'cl'), ('rdx', 'edx', 'dx', 'dl'),
                                       ('rbx', 'ebx', 'bx', 'bl'), ('rsp', 'esp', 'sp', 'spl'), ('rbp', 'ebp', 'bp', 'bpl'),
                                       ('rsi', 'esi', 'si', 'sil'), ('rdi', 'edi', 'di', 'dil')]):
    SUB[_q], SUB[_d], SUB[_w], SUB[_b] = (_q, 64), (_q, 32), (_q, 16), (_q, 8)
for _i in range(8, 16):
    SUB[f'r{_i}'], SUB[f'r{_i}d'], SUB[f'r{_i}w'], SUB[f'r{_i}b'] = (f'r{_i}', 64), (f'r{_i}', 32), (f'r{_i}', 16), (f'r{_i}', 8)


def bv(x, w=64):
    return z3.BitVecVal(x & ((1 << w) - 1), w)


def conc(e):
    e = z3.simplify(e)
    if not z3.is_bv_value(e):
        raise ValueError('symbolic value where a concrete one is needed: %s' % e)
    return e.as_long()


def is_x86_listing(text):
    return 'x86-64' in text[:2000] or bool(re.search(r'\b(rdi|rsi|xmm\d|ymm\d)\b', text[:20000]))


RELOC = re.compile(r'^\s*([0-9a-f]+):\s+R_X86_64_(PC32|PLT32)\s+([.\w$]+)([+-]0x[0-9a-f]+)?')
SECTION = re.compile(r'^# section (\S+) at 0x([0-9a-f]+)$')


def load(dis_path, bin_path=None):
    """(code {addr: (mnemonic, operands, rip_target or None)}, syms {name: addr}, text bytes, next {addr: addr}).
    Relocations (objdump -r) against sections placed in the image (`# section NAME at ADDR` lines, written by
    disasm) resolve rip-relative operands to their real targets."""
    code, syms, relocs, sections = {}, {}, {}, {}
    for l in open(dis_path).read().split('\n'):
        m = SECTION.match(l)
        if m:
            sections[m.group(1)] = int(m.group(2), 16)
            continue
        m = RELOC.match(l)
        if m:
            relocs[int(m.group(1), 16)] = (m.group(3), int(m.group(4) or '0', 16))
            continue
        m = SYM.match(l)
        if m:
            syms[m.group(2)] = int(m.group(1), 16)
            continue
        m = INS.match(l)
        if m:
            ops = m.group(3)
            rip = re.search(r'#\s*([0-9a-f]+)\s*<', ops)
            ops = re.sub(r'\s*#.*$', '', ops)
            ops = re.sub(r'\s*<[^>]*>', '', ops).strip()
            code[int(m.group(1), 16)] = (m.group(2), ops, int(rip.group(1), 16) if rip else None)
    addrs = sorted(code)
    nxt = {a: b for a, b in zip(addrs, addrs[1:] + [addrs[-1] + 16 if addrs else 0])}
    for off, (sym, add) in relocs.items():
        base = sections.get(sym, syms.get(sym))
        if base is None:
            continue
        ins = max((a for a in addrs if a <= off), default=None)
        if ins is None or 'rip' not in code[ins][1]:
            continue
        mn, ops, _ = code[ins]
        code[ins] = (mn, ops, base + add + (nxt[ins] - off))
    text = open(bin_path, 'rb').read() if bin_path else b''
    return code, syms, text, nxt


def disasm(obj, out):
    if not shutil.which('objdump') or not shutil.which('objcopy'):
        raise RuntimeError('needs GNU objdump and objcopy')
    dis = subprocess.run(['objdump', '-dr', '-M', 'intel', '--no-show-raw-insn', obj], capture_output=True, text=True,
                         check=True).stdout
    # the image: .text at 0, then each read-only data section, 64-aligned; their addresses noted for load()
    import os
    import tempfile
    image = bytearray()
    notes = []
    for sect in ('.text', '.rodata', '.rodata.cst16', '.rodata.cst32', '.data'):
        with tempfile.NamedTemporaryFile(delete=False) as t:
            tmp = t.name
        r = subprocess.run(['objcopy', '-O', 'binary', '-j', sect, obj, tmp], capture_output=True)
        data = open(tmp, 'rb').read() if r.returncode == 0 else b''
        os.unlink(tmp)
        if not data:
            continue
        if sect != '.text':
            image += bytes((-len(image)) % 64)
            notes.append(f'# section {sect} at {len(image):#x}')
        image += data
    open(out + '.s', 'w').write(dis + ('\n' + '\n'.join(notes) + '\n' if notes else ''))
    open(out + '.bin', 'wb').write(bytes(image))
    return out + '.s', out + '.bin'


def split_ops(s):
    out, depth, cur = [], 0, ''
    for ch in s:
        depth += ch == '['
        depth -= ch == ']'
        if ch == ',' and depth == 0:
            out.append(cur.strip())
            cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


class Machine:
    def __init__(self, code, text, nxt, mem_sym):
        self.code, self.text, self.nxt, self.mem_sym = code, text, nxt, mem_sym
        self.r = {g: bv(0) for g in GPR}
        self.v = {i: [bv(0, 8)] * 32 for i in range(16)}
        self.vw = {}            # register -> (k, words): the k-byte lane values its bytes were cut from
        self.flags = {}
        self.mem, self.stores, self.steps = {}, {}, 0

    def clone(self):
        m = copy.copy(self)
        m.r, m.v, m.mem, m.stores, m.flags = dict(self.r), dict(self.v), dict(self.mem), dict(self.stores), dict(self.flags)
        m.vw = dict(self.vw)
        return m

    # registers
    def rd(self, name):
        q, w = SUB[name]
        x = self.r[q]
        return z3.ZeroExt(64 - w, z3.Extract(w - 1, 0, x)) if w < 64 else x

    def wr(self, name, val):
        q, w = SUB[name]
        val = z3.simplify(val)
        if w == 64:
            self.r[q] = val
        elif w == 32:
            self.r[q] = z3.simplify(z3.ZeroExt(32, z3.Extract(31, 0, val)))
        else:
            old = self.r[q]
            self.r[q] = z3.simplify(z3.Concat(z3.Extract(63, w, old), z3.Extract(w - 1, 0, val)))

    # memory
    def load8(self, a):
        if a in self.mem:
            return self.mem[a]
        return self.mem_sym(a)

    def store8(self, a, e):
        e = z3.simplify(e)
        self.mem[a] = e
        self.stores[a] = e

    def addr(self, op, pc):
        m = re.search(r'\[([^\]]+)\]', op)
        inner = m.group(1).replace(' ', '')
        if inner.startswith('rip'):
            return self.code[pc][2]
        total = 0
        for term in re.findall(r'[+-]?[^+-]+', inner):
            sign = -1 if term.startswith('-') else 1
            term = term.lstrip('+-')
            if '*' in term:
                reg, sc = term.split('*')
                total += sign * conc(self.rd(reg)) * int(sc, 0)
            elif term in SUB:
                total += sign * conc(self.rd(term))
            else:
                total += sign * int(term, 0)
        return total & ((1 << 64) - 1)

    @staticmethod
    def width(op):
        for k, w in (('BYTE', 8), ('WORD', 16), ('DWORD', 32), ('QWORD', 64), ('XMMWORD', 128), ('YMMWORD', 256)):
            if op.startswith(k + ' PTR'):
                return w
        return None

    def src(self, op, pc, w=64):
        """a scalar operand's value, w bits"""
        if '[' in op:
            a = self.addr(op, pc)
            k = (self.width(op) or w) // 8
            bs = [self.load8(a + i) for i in range(k)]
            return z3.ZeroExt(64 - 8 * k, z3.Concat(*reversed(bs))) if k > 1 else z3.ZeroExt(56, bs[0])
        if op in SUB:
            return self.rd(op)
        return bv(int(op, 0))

    def vsrc(self, op, pc, nbytes):
        if '[' in op:
            a = self.addr(op, pc)
            return [self.load8(a + i) for i in range(nbytes)]
        m = re.match(r'[xy]mm(\d+)', op)
        return list(self.v[int(m.group(1))][:nbytes])

    def lanes(self, op, pc, nb, k):
        """the operand as nb / k little-endian k-byte words; a register written by a lane operation of the same width
        gives back those words themselves (z3's normal form does not rebuild a word from its bytes, so sums of
        products stay polynomials only this way)"""
        if '[' not in op:
            n = int(re.match(r'[xy]mm(\d+)', op).group(1))
            c = self.vw.get(n)
            if c and c[0] == k and len(c[1]) * k >= nb:
                return c[1][:nb // k]
        bs = self.vsrc(op, pc, nb)
        return [z3.simplify(z3.Concat(*reversed(bs[i:i + k]))) for i in range(0, nb, k)]

    def vwr_words(self, op, words, k, vex):
        words = [z3.simplify(w) for w in words]
        self.vwr(op, [z3.Extract(8 * j + 7, 8 * j, w) for w in words for j in range(k)], vex)
        n = int(re.match(r'[xy]mm(\d+)', op).group(1))
        if len(words) * k == 32 or vex:
            self.vw[n] = (k, words + [bv(0, 8 * k)] * ((32 - len(words) * k) // k))

    def vwr(self, op, bs, vex):
        n = int(re.match(r'[xy]mm(\d+)', op).group(1))
        self.vw.pop(n, None)
        bs = [z3.simplify(b) for b in bs]
        if len(bs) == 32:
            self.v[n] = bs
        elif vex:
            self.v[n] = bs + [bv(0, 8)] * 16
        else:
            self.v[n] = bs + list(self.v[n][16:])

    def setflags(self, res, w, cf=None, of=None):
        r = res & ((1 << w) - 1)
        self.flags = {'ZF': r == 0, 'SF': bool(r >> (w - 1)), 'CF': cf, 'OF': of}

    def jcc(self, mn):
        f = self.flags
        return {'je': f['ZF'], 'jz': f['ZF'], 'jne': not f['ZF'], 'jnz': not f['ZF'],
                'jl': f['SF'] != f['OF'], 'jge': f['SF'] == f['OF'], 'jg': (not f['ZF']) and f['SF'] == f['OF'],
                'jle': f['ZF'] or f['SF'] != f['OF'], 'jb': f['CF'], 'jae': not f['CF'], 'ja': not f['CF'] and not f['ZF'],
                'jbe': f['CF'] or f['ZF'], 'js': f['SF'], 'jns': not f['SF']}[mn]

    def run(self, pc, max_steps=2000000):
        while True:
            self.steps += 1
            if self.steps > max_steps:
                raise RuntimeError('too many steps')
            mn, opstr, _ = self.code[pc]
            ops = split_ops(opstr)
            nxt = self.nxt[pc]
            vex = mn.startswith('v')
            base = mn[1:] if vex and mn not in ('vzeroupper',) else mn
            if mn == 'ret' or (mn in ('repz', 'rep', 'bnd') and opstr.strip() == 'ret'):
                return
            if mn in ('nop', 'endbr64', 'vzeroupper'):
                if mn == 'vzeroupper':
                    for i in range(16):
                        self.v[i] = self.v[i][:16] + [bv(0, 8)] * 16
            elif mn == 'jmp':
                nxt = int(ops[0], 16)
            elif mn.startswith('j'):
                if self.jcc(mn):
                    nxt = int(ops[0], 16)
            elif mn in ('add', 'sub', 'cmp') and ops[0] in SUB:
                w = SUB[ops[0]][1]
                a, b = conc(self.rd(ops[0])), conc(self.src(ops[1], pc, w))
                mask = (1 << w) - 1
                if mn == 'add':
                    r = (a + b) & mask
                    sa, sb, sr = a >> (w - 1), b >> (w - 1), r >> (w - 1)
                    self.setflags(r, w, a + b > mask, sa == sb and sr != sa)
                else:
                    r = (a - b) & mask
                    sa, sb, sr = a >> (w - 1), b >> (w - 1), r >> (w - 1)
                    self.setflags(r, w, a < b, sa != sb and sr != sa)
                if mn != 'cmp':
                    self.wr(ops[0], bv(r))
            elif mn in ('inc', 'dec'):
                w = SUB[ops[0]][1]
                a = conc(self.rd(ops[0]))
                mask = (1 << w) - 1
                r = (a + 1 if mn == 'inc' else a - 1) & mask
                cf = self.flags.get('CF')
                of = (r == 1 << (w - 1)) if mn == 'inc' else (a == 1 << (w - 1))
                self.setflags(r, w, cf, of)
                self.wr(ops[0], bv(r))
            elif mn == 'xor' and ops[0] in SUB:
                w = SUB[ops[0]][1]
                r = conc(self.rd(ops[0])) ^ conc(self.src(ops[1], pc, w))
                self.setflags(r, w, False, False)
                self.wr(ops[0], bv(r))
            elif base == 'movd' and ops[0] in SUB:          # vmovd r32, xmm: the low dword
                self.wr(ops[0], z3.ZeroExt(32, self.lanes(ops[1], pc, 16, 4)[0]))
            elif mn == 'test':
                w = SUB[ops[0]][1]
                r = conc(self.rd(ops[0])) & conc(self.src(ops[1], pc, w))
                self.setflags(r, w, False, False)
            elif mn == 'shr':
                w = SUB[ops[0]][1]
                k = int(ops[1], 0) if len(ops) > 1 else 1
                self.wr(ops[0], z3.LShR(z3.Extract(w - 1, 0, self.rd(ops[0])), k) if w < 64 else z3.LShR(self.rd(ops[0]), k))
            elif mn == 'lea':
                inner = re.search(r'\[([^\]]+)\]', ops[1]).group(1).replace(' ', '')
                total = bv(0)
                for term in re.findall(r'[+-]?[^+-]+', inner):
                    sign = -1 if term.startswith('-') else 1
                    term = term.lstrip('+-')
                    if '*' in term:
                        reg, sc = term.split('*')
                        t = self.rd(reg) * int(sc, 0)
                    elif term in SUB:
                        t = self.rd(term)
                    else:
                        t = bv(int(term, 0))
                    total = total + t if sign > 0 else total - t
                self.wr(ops[0], total)
            elif mn == 'movzx':
                self.wr(ops[0], self.src(ops[1], pc, 8))
            elif mn == 'mov':
                if '[' in ops[0]:
                    a = self.addr(ops[0], pc)
                    w = self.width(ops[0]) or SUB[ops[1]][1]
                    val = self.src(ops[1], pc, w)
                    for i in range(w // 8):
                        self.store8(a + i, z3.Extract(8 * i + 7, 8 * i, val))
                else:
                    self.wr(ops[0], self.src(ops[1], pc, SUB[ops[0]][1]))
            elif base in ('movdqu', 'movdqa', 'movups', 'movaps'):
                nb = 32 if 'ymm' in opstr else 16
                if '[' in ops[0]:
                    a = self.addr(ops[0], pc)
                    for i, b in enumerate(self.vsrc(ops[1], pc, nb)):
                        self.store8(a + i, b)
                else:
                    self.vwr(ops[0], self.vsrc(ops[1], pc, nb), vex)
            else:
                self.simd(mn, base, ops, pc, vex)
            pc = nxt

    def simd(self, mn, base, ops, pc, vex):
        nb = 32 if 'ymm' in ops[0] else 16
        if vex and len(ops) >= 3:
            dst, a_op, b_op, rest = ops[0], ops[1], ops[2], ops[3:]
        else:
            dst, a_op, b_op, rest = ops[0], ops[0], ops[1], ops[2:]
        if base == 'pmovzxbw':                          # (v)pmovzxbw dst, src: nb / 2 bytes to words
            src = ops[1]
            bs = self.vsrc(src, pc, nb // 2)
            return self.vwr(dst, [b for x in bs for b in (x, bv(0, 8))], vex)
        if base == 'extracti128':                       # vextracti128 xmm, ymm, imm
            Y = self.lanes(ops[1], pc, 32, 4)
            k = int(ops[2], 0) & 1
            return self.vwr_words(dst, Y[4 * k:4 * k + 4], 4, True)
        if base == 'pshufd':                            # (v)pshufd dst, src, imm: per 128-bit lane
            src = ops[1]
            imm = int(ops[2], 0)
            S = self.lanes(src, pc, nb, 4)
            out = []
            for lane in range(nb // 16):
                out += [S[4 * lane + ((imm >> (2 * j)) & 3)] for j in range(4)]
            return self.vwr_words(dst, out, 4, vex)
        A = self.vsrc(a_op, pc, nb)
        if base in ('psrlw',) and re.fullmatch(r'0x[0-9a-f]+|\d+', b_op):
            k = int(b_op, 0)
            out = []
            for i in range(0, nb, 2):
                w16 = z3.Concat(A[i + 1], A[i])
                r = z3.LShR(w16, k) if k < 16 else bv(0, 16)
                out += [z3.Extract(7, 0, r), z3.Extract(15, 8, r)]
            return self.vwr(dst, out, vex)
        if base in ('vpermq',) or mn == 'vpermq':
            imm = int(b_op, 0)
            q = [A[8 * i:8 * i + 8] for i in range(4)]
            return self.vwr(dst, [b for j in range(4) for b in q[(imm >> (2 * j)) & 3]], vex)
        B = self.vsrc(b_op, pc, nb)
        if base == 'permd' or mn == 'vpermd':           # vpermd dst, idx, src
            idx = [conc(z3.Concat(*reversed(A[4 * j:4 * j + 4]))) & 7 for j in range(8)]
            return self.vwr(dst, [B[4 * idx[j] + t] for j in range(8) for t in range(4)], vex)
        if base == 'pxor':
            if a_op == b_op:                            # the zeroing idiom: zero for every input
                return self.vwr(dst, [bv(0, 8)] * nb, vex)
            return self.vwr(dst, [x ^ y for x, y in zip(A, B)], vex)
        if base in ('paddw', 'psubw', 'paddd', 'psubd'):
            k = 2 if base.endswith('w') else 4
            X, Y = self.lanes(a_op, pc, nb, k), self.lanes(b_op, pc, nb, k)
            return self.vwr_words(dst, [x + y if base.startswith('padd') else x - y for x, y in zip(X, Y)], k, vex)
        if base == 'pmaddwd':                           # signed 16 x 16 products, adjacent pairs added, 32-bit lanes
            def sx(lo, hi):
                w16 = z3.Concat(hi, lo)
                top = z3.simplify(z3.Extract(7, 7, hi))
                # a word whose sign bit is the constant 0 (a zero-extended byte) is its own zero extension: keeps the
                # sum a polynomial that z3's normal form can compare
                return z3.ZeroExt(16, w16) if z3.is_bv_value(top) and top.as_long() == 0 else z3.SignExt(16, w16)
            out = []
            for i in range(0, nb, 4):
                out.append(sx(A[i], A[i + 1]) * sx(B[i], B[i + 1]) + sx(A[i + 2], A[i + 3]) * sx(B[i + 2], B[i + 3]))
            return self.vwr_words(dst, out, 4, vex)
        if base == 'pand':
            return self.vwr(dst, [x & y for x, y in zip(A, B)], vex)
        if base == 'pavgb':
            return self.vwr(dst, [z3.Extract(8, 1, z3.ZeroExt(1, x) + z3.ZeroExt(1, y) + 1) for x, y in zip(A, B)], vex)
        if base == 'paddb':
            return self.vwr(dst, [x + y for x, y in zip(A, B)], vex)
        if base == 'pcmpeqw':
            out = []
            for i in range(0, nb, 2):
                eq = z3.And(A[i] == B[i], A[i + 1] == B[i + 1])
                out += [z3.If(eq, bv(255, 8), bv(0, 8))] * 2
            return self.vwr(dst, out, vex)
        if base in ('packuswb', 'packsswb'):
            out = []
            for lane in range(nb // 16):
                for src in (A, B):
                    for i in range(8):
                        lo, hi = src[16 * lane + 2 * i], src[16 * lane + 2 * i + 1]
                        w16 = z3.Concat(hi, lo)
                        if base == 'packuswb':
                            out.append(z3.If(w16 < 0, bv(0, 8), z3.If(w16 > 255, bv(255, 8), z3.Extract(7, 0, w16))))
                        else:
                            out.append(z3.If(w16 < -128, bv(128, 8), z3.If(w16 > 127, bv(127, 8), z3.Extract(7, 0, w16))))
            return self.vwr(dst, out, vex)
        raise NotImplementedError('%s %s' % (mn, ', '.join(ops)))


# ---------------------------------------------------------------- presets

def _uyvy(kind, isa):
    entry = f'uyvy_extract_{"y" if kind == "y" else "uv_avg"}_{isa}'

    def check(code, syms, text, nxt, e, n):
        S0, S1, D, U, V, SP = 0x100000, 0x200000, 0x400000, 0x600000, 0x700000, 0x900000
        cache = {}

        def mem_sym(a):
            if 0x100000 <= a < 0x300000:
                if a not in cache:
                    cache[a] = z3.BitVec('m_%x' % a, 8)
                return cache[a]
            if a < len(text):
                return bv(text[a], 8)
            raise RuntimeError('read outside the inputs and the program: %#x' % a)
        m = Machine(code, text, nxt, mem_sym)
        m.r['rsp'] = bv(SP)
        if kind == 'y':
            m.r['rdi'], m.r['rsi'], m.r['rdx'] = bv(S0), bv(D), bv(n)
            spec = {D + i: mem_sym(S0 + 2 * i + 1) for i in range(n)}
        else:
            m.r['rdi'], m.r['rsi'], m.r['rdx'], m.r['rcx'], m.r['r8'] = bv(S0), bv(S1), bv(U), bv(V), bv(n)
            avg = lambda x, y: z3.Extract(8, 1, z3.ZeroExt(1, x) + z3.ZeroExt(1, y) + 1)
            spec = {}
            for i in range(n):
                spec[U + i] = avg(mem_sym(S0 + 4 * i), mem_sym(S1 + 4 * i))
                spec[V + i] = avg(mem_sym(S0 + 4 * i + 2), mem_sym(S1 + 4 * i + 2))
        m.run(e)
        if set(m.stores) != set(spec):
            return False, 'stores %d bytes, the C %d (%d outside, %d missing)' % (
                len(m.stores), len(spec), len(set(m.stores) - set(spec)), len(set(spec) - set(m.stores)))
        s = z3.Solver()
        s.add(z3.Or([m.stores[a] != spec[a] for a in spec] or [z3.BoolVal(False)]))
        if s.check() != z3.unsat:
            return False, 'a stored byte differs'
        return True, 'equal for every input'
    return dict(entry=entry, check=check, isa='x86',
                about=f'FFmpeg uyvy_extract_{"y" if kind == "y" else "uv_avg"}_{isa} (x86) against its C comment')


def _d5_sum_avx2():
    """examples/isa3/d5_sum_avx2.S: the sum of v over reach[v] = 1 (each reach byte 0 or 1, one z3 bit zero-extended,
    as in the AArch64 day05-sum preset), in eax. The length is the loop's cmp immediate (10048); a proof at length
    n patches it, so n is a multiple of 32."""
    def check(code, syms, text, nxt, e, n):
        if n % 32:
            return False, 'the length must be a multiple of 32'
        code = {a: ((mn, re.sub(r'^rax,0x2740$', f'rax,{n:#x}', ops), rip) if mn == 'cmp' else (mn, ops, rip))
                for a, (mn, ops, rip) in code.items()}
        R = 0x100000
        xs = [z3.ZeroExt(7, z3.BitVec('r%d' % i, 1)) for i in range(n)]

        def mem_sym(a):
            if R <= a < R + n:
                return xs[a - R]
            if a < len(text):
                return bv(text[a], 8)
            raise RuntimeError('read outside reach and the tables: %#x' % a)
        m = Machine(code, text, nxt, mem_sym)
        m.r['rsp'] = bv(0x900000)
        m.r['rdi'] = bv(R)
        m.run(e)
        if m.stores:
            return False, 'stores %d bytes; the contract stores none' % len(m.stores)
        hi = z3.simplify(z3.Extract(63, 32, m.r['rax']))
        if not (z3.is_bv_value(hi) and hi.as_long() == 0):
            return False, 'the upper half of rax is not zero'
        got = z3.Extract(31, 0, m.r['rax'])
        want = sum((z3.ZeroExt(24, x) * v for v, x in enumerate(xs)), z3.BitVecVal(0, 32))
        d = z3.simplify(got - want, som=True)
        if z3.is_bv_value(d) and d.as_long() == 0:
            return True, 'equal for every input (polynomial identity, z3 simplify, not certified)'
        s = canary.Solver()
        s.add(got != want)
        r = s.check()
        if r == z3.unsat:
            return True, 'equal for every input (z3)'
        return False, 'counterexample' if r == z3.sat else 'z3: unknown'
    return dict(entry='d5_sum_avx2', check=check, isa='x86',
                about='examples/isa3/d5_sum_avx2.S against the d5_sum contract: sum of v over reach[v]')


PRESETS = {'x86-d5-sum-avx2': _d5_sum_avx2, 'x86-uyvy-y-sse2': lambda: _uyvy('y', 'sse2'), 'x86-uyvy-y-avx2': lambda: _uyvy('y', 'avx2'),
           'x86-uyvy-uv-sse2': lambda: _uyvy('uv', 'sse2'), 'x86-uyvy-uv-avx2': lambda: _uyvy('uv', 'avx2')}


def check(preset, code, syms, text, nxt, n, entry=None):
    p = PRESETS[preset]()
    e = syms.get(entry or p['entry'], min(code))
    return p['check'](code, syms, text, nxt, e, n)


SWAPS = [('vpaddd', 'vpsubd'), ('vpaddw', 'vpsubw'), ('jb', 'jbe'), ('pavgb', 'paddb'), ('vpavgb', 'vpaddb'), ('packuswb', 'packsswb'), ('vpackuswb', 'vpacksswb'),
         ('jge', 'jg'), ('jl', 'jle')]


def mutants(code, entry, k, seed=1, end=None):
    rnd = random.Random(seed)
    cands = []
    for a, (mn, ops, rip) in sorted(code.items()):
        if a < entry or (end is not None and a >= end):
            continue
        for x, y in SWAPS:
            if mn in (x, y):
                cands.append((a, (y if mn == x else x, ops, rip)))
                break
    rnd.shuffle(cands)
    out = []
    for a, ins in cands[:k]:
        c = dict(code)
        c[a] = ins
        out.append((a, c))
    return out


def function_end(syms, entry):
    """the next top-level symbol's address after entry (local .labels are part of the function)"""
    after = [a for s, a in syms.items() if a > entry and '.' not in s]
    return min(after) if after else None
