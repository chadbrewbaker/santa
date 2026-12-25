"""santa window FILE.s (santa/a64win.py): the reader, the facts it uses, the search, and the model of the instructions.
AI-assisted (Claude), human review required."""
import platform
import random

import pytest

z3 = pytest.importorskip('z3')

from santa import a64win as A, lift as L, neonwin as N  # noqa: E402

try:
    A.engine()
except SystemExit as e:
    pytest.skip(str(e), allow_module_level=True)


def eff(t):
    return A.effects(N.parse('\t' + t)[0])


def test_who_reads_and_writes_what():
    F = A.FLAGS
    for text, reads, writes, whole in [
            ('ldr x0, [x1], #8', {1}, {0, 1}, False), ('ldr x0, [x1, x2, lsl #3]', {1, 2}, {0}, True), ('ldp x0, x1, [sp], #16', set(), {0, 1}, True),
            ('ldr w3, [x4, #4]!', {4}, {3, 4}, False), ('str x0, [x1], #8', {0, 1}, {1}, False), ('stp x0, x1, [x2, #16]!', {0, 1, 2}, {2}, False), ('strb w0, [x1, x2]', {0, 1, 2}, set(), False),
            ('stadd x2, [x3]', {2, 3}, set(), False), ('ldadd x1, x2, [x3]', {1, 2, 3}, {1, 2, 3}, False), ('casal x1, x2, [x3]', {1, 2, 3}, {1, 2, 3}, False),
            ('ld1 {v0.16b}, [x0], #16', {0}, {0}, False), ('st1 {v0.16b}, [x0], x2', {0, 2}, {0}, False), ('umov w8, v0.b[3]', set(), {8}, True), ('fmov x8, d0', set(), {8}, True),
            ('dup v0.16b, w8', {8}, set(), True), ('fcmp d0, d1', set(), {F}, True), ('cmp x0, #3', {0}, {F}, True), ('csel x0, x1, x2, hi', {1, 2, F}, {0}, True), ('b.hi foo', {F}, set(), True),
            ('cbz w3, foo', {3}, set(), True), ('tbnz x3, #5, foo', {3}, set(), True), ('movk x0, #1', {0}, {0}, True), ('bfi x0, x1, #3, #4', {0, 1}, {0}, True), ('adrp x0, foo@PAGE', set(), {0}, True),
            ('add x0, x1, foo@PAGEOFF', {1}, {0}, True), ('add x29, sp, #16', set(), {29}, True), ('subs xzr, x1, x2', {1, 2}, {F}, True), ('mystery x1, x2', {1, 2, F}, {1, 2, F}, False)]:
        assert eff(text) == (reads, writes, whole), text
    assert set(range(8)) <= eff('ret')[0] and {0, 8, 18, F} <= eff('bl foo')[1] and 19 not in eff('bl foo')[1]


def test_an_address_is_not_a_number():
    for t in ('add x0, x1, foo@PAGEOFF', 'add x0, x1, :lo12:foo', 'add x0, x1, #0', 'mov x0, sp', 'ldr x0, [x1]', 'and v0.16b, v1.16b, v2.16b'):
        assert A.modelled(N.parse('\t' + t)[0]) is None, t


def hits(body, **kw):
    kw.setdefault('returns', 1)
    return A.run('f:\n' + body + '\n ret\n', log=lambda *_: None, **kw)[0]


def test_a_value_somebody_else_needs_is_not_removed():
    assert hits(' lsl x8, x1, #3\n add x0, x0, x8')[0]['instructions'] == [2, 1]
    assert not hits(' lsl x8, x1, #3\n add x0, x0, x8\n str x8, [x2]')
    assert not hits(' lsl x8, x1, #3\n cbz x2, 1f\n add x0, x0, x8\n ret\n1:\n mov x0, x8')


def test_only_the_bits_that_are_used_matter():
    body = ' and w8, w1, #0xffff\n eor w8, w8, w2\n strb w8, [x3]'
    (h,) = hits(body)
    assert h['care'] == '0xff' and h['instructions'] == [2, 1] and h['after'][0].startswith('eor')
    assert not hits(body.replace('strb', 'str'))


def test_flags_that_are_still_read_are_not_overwritten():
    """3 instructions, or 2 with a compare; the branch after them reads an older compare"""
    body = ' {}\n sub w8, w0, #6\n and w8, w8, #0x3\n eor w0, w8, #1\n {}'
    q = lambda *x: [k for f in A.questions('f:\n' + body.format(*x) + '\n ret\n1:\n ret\n')[0] for *_, k in f.groups]
    assert all(k[-1] for k in q('nop', 'nop')) and not any(k[-1] for k in q('cmp x1, x2', 'b.hi 1f'))


def plant(rnd, k):
    """a random program of one or two instructions over k registers, in forms the search says it covers"""
    r = lambda n: f'x{rnd.randrange(n)}'
    forms = [lambda d, n: f'add x{d}, {r(n)}, {r(n)}, lsl #{rnd.randrange(1, 64)}', lambda d, n: f'sub x{d}, {r(n)}, #{rnd.randrange(1, 4096)}', lambda d, n: f'eor x{d}, {r(n)}, {r(n)}, ror #{rnd.randrange(1, 64)}',
             lambda d, n: f'and x{d}, {r(n)}, #{rnd.choice([0xff, 0xf0f0f0f0f0f0f0f0, 0x7ffffff8, 0x8080808080808080]):#x}', lambda d, n: f'ubfx x{d}, {r(n)}, #{rnd.randrange(1, 30)}, #{rnd.randrange(1, 30)}',
             lambda d, n: f'sbfx x{d}, {r(n)}, #{rnd.randrange(1, 30)}, #{rnd.randrange(1, 30)}', lambda d, n: f'orn x{d}, {r(n)}, {r(n)}', lambda d, n: f'mul x{d}, {r(n)}, {r(n)}', lambda d, n: f'rev x{d}, {r(n)}',
             lambda d, n: f'extr x{d}, {r(n)}, {r(n)}, #{rnd.randrange(1, 64)}', lambda d, n: f'add x{d}, {r(n)}, w{rnd.randrange(n)}, sxtb #2', lambda d, n: f'madd x{d}, {r(n)}, {r(n)}, {r(n)}',
             lambda d, n: f'bfi {(w := rnd.choice("xw"))}{rnd.randrange(n)}, {w}{rnd.randrange(n)}, #{rnd.randrange(1, 16)}, #{rnd.randrange(1, 16)}', lambda d, n: f'bfxil {(w := rnd.choice("xw"))}{rnd.randrange(n)}, {w}{rnd.randrange(n)}, #{rnd.randrange(16)}, #{rnd.randrange(1, 16)}',
             lambda d, n: f'umull x{d}, w{rnd.randrange(n)}, w{rnd.randrange(n)}', lambda d, n: f'eor w{d}, w{rnd.randrange(n)}, #0x7f7f7f7f', lambda d, n: f'ror w{d}, w{rnd.randrange(n)}, #{rnd.randrange(1, 32)}', lambda d, n: f'lsl x{d}, {r(n)}, {r(n)}',
             lambda d, n: f'clz x{d}, {r(n)}', lambda d, n: f'asr x{d}, {r(n)}, #{rnd.randrange(1, 64)}', lambda d, n: f'add w{d}, w{rnd.randrange(n)}, w{rnd.randrange(n)}, lsr #{rnd.randrange(1, 32)}']
    a = rnd.choice(forms)(k, k)
    b = rnd.choice(forms)(k + 1, k + 1)
    if a.startswith('bf'):                                          # the last instruction then: its first register is an input too
        return [a]
    return [a] if rnd.random() < .3 or f'{k},' not in b.split(' ', 2)[2] + ',' else [a, b]


@pytest.mark.parametrize('dot', ['b.', 'b'])
@pytest.mark.parametrize('cond', L.CONDS)
def test_a_branch_as_gcc_writes_it(dot, cond):
    """GCC writes bhi, others b.hi. Read as no branch at all, it hid that .L1 needs x8 and that the flags are used: `neg` was taken away"""
    code = N.parse(f'f:\n cmp w1, #15\n neg w8, w0\n {dot}{cond} .L1\n cmp w0, #0\n csel w0, w8, w0, lt\n ret\n.L1:\n sub w0, w0, w8\n ret\n')
    assert code[2].mn == f'b.{cond}' and A.effects(code[2]) == ({A.FLAGS}, set(), True)
    assert N.blocks(code) == ([(0, 3), (3, 6), (6, 8)], [[1, 2], [], []])
    hits, _ = A.run('\n'.join(('f:' if k == 0 else '.L1:' if k == 6 else '') + '\t' + i.text for k, i in enumerate(code)), returns=1, log=lambda *_: None)
    assert not any('neg w8, w0' in h['before'] for h in hits)


def test_what_only_looks_like_a_branch():
    assert [i.mn for i in N.parse('\tbl f\n\tbic x0, x1, x2\n\tbfi x0, x1, #3, #4\n\tbr x3\n\tbti c\n\tbcax v0.16b, v1.16b, v2.16b, v3.16b')] == ['bl', 'bic', 'bfi', 'br', 'bti', 'bcax']


@pytest.mark.parametrize('seed', range(24))
def test_the_search_finds_a_program_that_is_there(seed):
    rnd = random.Random(seed)
    k = rnd.choice((1, 2))
    ins = plant(rnd, k)
    expr, _ = A.program('; '.join(ins), k)
    task = A.Task(expr, k, L.M64, [None] * k, [0] * k, tuple(A.numbers(ins)))
    best, done, _ = A.shortest(task, len(ins), [False] * k, seconds=60)
    assert best and best[1] <= len(ins), (ins, best, done)
    new, _ = A.program('; '.join(best[0]), k)
    for _ in range(200):
        env = {f'v{i}': rnd.getrandbits(64) for i in range(k)}
        assert L.evaluate(new, env) == L.evaluate(expr, env), (ins, best)


def test_every_form_lifts_and_says_what_it_does():
    fs = A.forms()
    assert len(fs) > 1300 and len({f.split()[0] for f in fs}) > 80
    env = {f'x{i}': z3.BitVec(f'x{i}', 64) for i in range(4)} | {k: z3.BitVec(k, 64) for k in 'nzcv'}
    rnd = random.Random(5)
    for t in rnd.sample(fs, 150):                                  # the value python computes is the one z3 computes
        m = L.Machine(flags=True)
        m.regs, m.flags = {f'x{i}': L.V(f'x{i}') for i in range(4)}, ('nzcv', *(L.V(k) for k in 'nzcv'))
        m.step(0, t)
        for e in (L.simp(m.regs['x0']), *map(L.simp, L.nzcv(m.flags))):
            v = {f'x{i}': rnd.choice((0, 1, L.M64, 1 << 63, 1 << 31, rnd.getrandbits(64), rnd.getrandbits(7))) for i in range(4)} | {k: rnd.getrandbits(1) for k in 'nzcv'}
            got = z3.simplify(z3.substitute(L.to_z3(e, env), *((env[k], z3.BitVecVal(x, 64)) for k, x in v.items())))
            assert got.as_long() == L.evaluate(e, v), (t, v)


@pytest.mark.skipif(platform.machine() not in ('arm64', 'aarch64'), reason='runs the instructions: needs an AArch64 machine')
def test_the_model_is_the_machine():
    checked, bad = A.check_model(100, log=lambda *_: None)
    assert checked > 100_000 and not bad
