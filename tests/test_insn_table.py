# AI-assisted (Claude), human review required.
"""What each instruction reads and writes, by experiment: run it from random states, see which registers change and which ones matter, and hold that against
the table santa waste, indep and same go by. A register the table misses is a dependence lost without a word."""
import importlib.util
import json
import os
import random
import re

import pytest

have = all(importlib.util.find_spec(m) for m in ('unicorn', 'capstone'))
pytestmark = pytest.mark.skipif(not have, reason='needs unicorn and capstone')
FORMS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'insn_forms.json')))
R = [f'x{i}' for i in range(31)] + ['sp'] + [f'v{i}' for i in range(32)] + ['nzcv']
BASE, SIZE, CODE = 0x20000000, 0x400000, 0x1000


class Machine:
    def __init__(self):
        import unicorn
        from unicorn import arm64_const as A
        self.U, self.A = unicorn, A
        self.uc = uc = unicorn.Uc(unicorn.UC_ARCH_ARM64, unicorn.UC_MODE_ARM)
        uc.ctl_set_cpu_model(A.UC_CPU_ARM64_MAX)
        uc.reg_write(A.UC_ARM64_REG_CPACR_EL1, 3 << 20)
        self.id = {**{f'x{i}': getattr(A, f'UC_ARM64_REG_X{i}') for i in range(31)}, **{f'v{i}': getattr(A, f'UC_ARM64_REG_Q{i}') for i in range(32)},
                   'sp': A.UC_ARM64_REG_SP, 'nzcv': A.UC_ARM64_REG_NZCV}
        self.rnd = random.Random(5)
        self.fill = bytes(self.rnd.randrange(256) for _ in range(4096)) * (SIZE // 4096)
        uc.mem_map(CODE, 0x1000)
        uc.mem_map(BASE, SIZE)
        uc.mem_write(BASE, self.fill)
        self.acc = []
        uc.hook_add(unicorn.UC_HOOK_MEM_READ | unicorn.UC_HOOK_MEM_WRITE, lambda u, k, a, n, v, d: self.acc.append((k, a, n)))

    def new(self, xs, old, memory):
        """old with new random values in the registers xs"""
        r, s = self.rnd, dict(old)
        for x in xs:
            if x[0] == 'v':
                s[x] = r.getrandbits(128)
            elif x == 'nzcv':
                s[x] = old.get(x, 0) ^ r.randrange(1, 16) << 28
            elif memory or x == 'sp':
                s[x] = BASE + 0x200000 + 16 * r.randrange(0, 2048) if x not in old or old[x] > 5000 else old[x] ^ r.randrange(1, 64)
            else:
                s[x] = r.getrandbits(64)
        return s

    def run(self, code, s):
        uc = self.uc
        uc.reg_write_batch([(self.id[r], s[r]) for r in R])
        self.acc.clear()
        uc.mem_write(CODE, code)
        try:
            uc.emu_start(CODE, CODE + 4, count=1)
        except self.U.UcError:
            return None
        out = dict(zip(R, uc.reg_read_batch([self.id[r] for r in R])))
        inside = [(k, a, n) for k, a, n in self.acc if BASE <= a < BASE + SIZE - 64]
        mem = [(k, a, n, bytes(uc.mem_read(a, n))) for k, a, n in inside]
        for k, a, n in inside:
            uc.mem_write(a, self.fill[a - BASE:a - BASE + n])
        return out, mem

    @staticmethod
    def differs(r, z, s, q, xs):
        if z is None or z[1] != r[1]:
            return True
        return any(z[0][y] != r[0][y] and (y not in xs or r[0][y] != s[y] or z[0][y] != q[y]) for y in R)

    def observe(self, code, named):
        """(clean runs, registers read, registers written)"""
        rd, wr, ok, memory = set(), set(), 0, True
        rest = [x for x in R if x not in named]
        for t in range(5):
            s = self.new(R, {}, True)
            for x in named:
                if t % 2 and x[0] == 'x' and self.rnd.random() < .4:
                    s[x] = self.rnd.randrange(4096)
            r = self.run(code, s)
            if r is None:
                continue
            memory = bool(r[1])
            if not memory:
                s = self.new([x for x in R if x != 'sp'], s, False)
                r = self.run(code, s)
                if r is None:
                    continue
            ok += 1
            wr |= {x for x in R if r[0][x] != s[x]}
            for x in named:
                for _ in range(0 if x in rd else 8):
                    q = self.new([x], s, memory)
                    if self.differs(r, self.run(code, q), s, q, [x]):
                        rd.add(x)
                        break
            q = self.new(rest, s, memory)
            if self.differs(r, self.run(code, q), s, q, rest):
                for x in rest:
                    q = self.new([x], s, memory)
                    if self.differs(r, self.run(code, q), s, q, [x]):
                        rd.add(x)
        return ok, rd, wr


def test_no_register_is_missed():
    from santa.waste import Code
    m, bad, tried = Machine(), [], 0
    for hexed, text in FORMS:
        code = bytes.fromhex(hexed)
        rs, ws, _, _, mn = Code(lambda a, n, c=code: c).get(0)
        named = [x for x in R if x in rs or x in ws]
        ok, rd, wr = m.observe(code, named)
        if not ok:                                                # newer than this unicorn, or a memory form that wants another address
            continue
        tried += 1
        if rd - set(rs):
            bad.append(f'{text}: reads {sorted(rd - set(rs))}, the table does not say so')
        if wr - set(ws):
            bad.append(f'{text}: writes {sorted(wr - set(ws))}, the table does not say so')
        if Code.ONE_WAY.match(mn) and mn not in ('ands', 'bics') and re.match(r'\S+ ([wxv])(\d+)', text):
            d = Code.reg(re.match(r'\S+ (\w+)', text).group(1))
            if d in rs and d not in rd:
                bad.append(f'{text}: does not read {d}, the table says it does')
    assert not bad, '\n'.join(bad)
    assert tried > .8 * len(FORMS)
