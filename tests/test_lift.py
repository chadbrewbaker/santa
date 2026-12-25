"""santa lift: instruction semantics, and the lifted Day 7 blocks against their models (Z3 when installed, else
structured tests). The hardware comparison runs on the M2 (`--hwgen`, `--hwcompare`; docs/LOG.md)."""
import os
import random

import pytest

from santa import lift as L

HAVE_AOL = os.path.exists(L.DAY7)


def run(lines, env, init=None):
    m = L.lift(list(enumerate(lines, 1)), init)
    return {r: L.evaluate(e, env) for r, e in m.regs.items()}, m


def test_basic_semantics():
    r, _ = run(['add x0, x1, x2, lsl #3', 'sub x3, x1, #5', 'eor x4, x1, x2', 'bic x5, x1, x2',
                'mul x6, x1, x2', 'madd x7, x1, x2, x0', 'ubfx x8, x1, #8, #4', 'lsr x9, x1, #60'],
               {'x1': 0x1234_5678_9ABC_DEF0, 'x2': 3})
    x1 = 0x1234_5678_9ABC_DEF0
    assert r['x0'] == (x1 + 24) & L.M64
    assert r['x3'] == x1 - 5
    assert r['x4'] == x1 ^ 3 and r['x5'] == x1 & ~3 & L.M64
    assert r['x6'] == (x1 * 3) & L.M64 and r['x7'] == (r['x0'] + x1 * 3) & L.M64
    assert r['x8'] == (x1 >> 8) & 0xF and r['x9'] == x1 >> 60


def test_register_shift_amount_is_mod_width():
    r, _ = run(['lsl x0, x1, x2', 'lsl w3, w1, w2'], {'x1': 5, 'x2': 64 + 3})
    assert r['x0'] == 5 << 3
    assert r['x3'] == 5 << 3            # 67 mod 32 = 3


def test_w_results_zero_the_top():
    r, _ = run(['add w0, w1, w2', 'add w3, w1, w2, lsr #3'], {'x1': 0xFFFF_FFFF_FFFF_FFF0, 'x2': 0x20})
    assert r['x0'] == 0x10
    assert r['x3'] == (0xFFFF_FFF0 + (0x20 >> 3)) & L.M32


def test_rbit_clz_movk():
    r, _ = run(['rbit x0, x1', 'clz x2, x1', 'movz x3, #0x64', 'movk x3, #0x4240, lsl #32'], {'x1': 1})
    assert r['x0'] == 1 << 63 and r['x2'] == 63 and r['x3'] == 0x4240_0000_0064
    r, _ = run(['clz x2, x1'], {'x1': 0})
    assert r['x2'] == 64


def test_unsupported_stops_with_the_line():
    with pytest.raises(L.Unsupported, match='line 2'):
        L.lift([(1, 'add x0, x0, #1'), (2, 'cmp x0, #3')])


def test_inputs_include_load_addresses():
    m = L.lift([(1, 'ldr x6, [x19, x1]'), (2, 'add x0, x6, #1')])
    assert m.inputs == ['x19', 'x1', 'mem_x6']


@pytest.mark.skipif(not HAVE_AOL, reason='needs advent_of_lean next to santa')
@pytest.mark.parametrize('name', list(L.PRESETS))
def test_presets_match_models(name):
    ok, ev, msg = L.check_preset(name)
    assert ok, msg


@pytest.mark.skipif(not HAVE_AOL, reason='needs advent_of_lean next to santa')
def test_mutation_is_caught():
    """Change one constant in the lifted DIGITS block: the check must fail."""
    P = L.PRESETS['day7-digits']
    lines = [(n, s.replace('#0xfffffffffffffff8', '#0xfffffffffffffff0')) for n, s in P['src']()]
    m = L.lift(lines, L.DAY7_INIT)
    bad = 0
    for wd in L.digits_cases():
        env = {'mem_x7': wd, 'x5': 1000}
        want = L.digits_model(wd, 1000)
        if want and (L.evaluate(m.regs['x7'], env), L.evaluate(m.regs['x5'], env)) != want:
            bad += 1
    assert bad > 0


@pytest.mark.skipif(not HAVE_AOL, reason='needs advent_of_lean next to santa')
def test_hw_harness_and_compare_roundtrip():
    asm, c, regs = L.hw_files('day7-key')
    assert '_santa_blk' in asm and 'bic x7, x9, x6' in ' '.join(asm.split()) and 'santa_blk(io)' in c
    # a synthetic "hardware" output produced by the lifter itself must compare equal
    m = L.lift(L.PRESETS['day7-key']['src'](), L.DAY7_INIT)
    rnd = random.Random(3)
    lines = []
    for _ in range(50):
        W, Lv, B = rnd.getrandbits(64), rnd.randrange(1 << 20), 0x10000
        env = {'x19': B - Lv, 'x1': Lv, 'mem_x6': W}
        outs = [L.evaluate(m.regs[o], env) for o in ('x6', 'x7')]
        lines.append(' '.join(f'{v:016x}' for v in [W, env['x19'], env['x1']] + outs))
    ok, msg = L.hw_compare('day7-key', '\n'.join(lines))
    assert ok, msg


@pytest.mark.skipif(not HAVE_AOL, reason='needs advent_of_lean next to santa')
def test_lean_text():
    t = L.lean_text('day7-key')
    assert 'def day7_key (x19 : BitVec 64) (x1 : BitVec 64) (mem_x6 : BitVec 64)' in t
    assert '.clz' in t and '.reverse' in t


@pytest.mark.skipif(not HAVE_AOL, reason='needs advent_of_lean next to santa')
def test_arm_instr_text():
    assert L.arm_instr('bic     x7, x9, x6') == '.bic true 7 9 6 .lsl 0'
    assert L.arm_instr('add     w7, w1, w7, lsr #3') == '.add false 7 1 7 .lsr 3'
    assert L.arm_instr('lsl     x8, x17, x8') == '.lslv true 8 17 8'
    assert L.arm_instr('and     x8, x7, #0x78') == '.andi true 8 7 0x78'
    assert L.arm_instr('movk    x13, #0x4240, lsl #32') == '.movk 13 0x4240 32'
    assert L.arm_instr('1:      ldr     x6, [x19, x1]') is None
    t = L.lean_arm('day7-key')
    assert t.count('theorem day7_key_len') == 8 and 'santa_bv' in t
    assert L.lean_arm('day7-digits').count('theorem day7_digits_len') == 8
