# AI-assisted (Claude), human review required. The ten superoptimization features (docs/LOG.md 2026-12-10),
# on synthetic specs and synthetic assembly only.
import os

import pytest

from santa import ops as O
from santa import synth

z3 = pytest.importorskip('z3')
np = pytest.importorskip('numpy')


# op table: transfer functions are sound, and a broken one is caught
def test_known_bits_sound_and_broken_caught():
    for op in ('add', 'sub', 'and', 'xor', 'mul', 'shli', 'sari', 'lzcnt', 'min'):
        n, cex = O.check_kb(op, 4)
        assert n > 0 and cex is None, op
    for op in ('addb', 'pmulb'):
        assert O.check_kb(op, 16, samples=200)[1] is None

    def broken(op, args, W, const=None):
        v, m = O.kb(op, args, W, const)
        return (v | 1, m & ~1)                    # claims bit 0 is always 1
    assert O.check_kb('add', 4, f=broken)[1] is not None


def test_floor_and_feature_tags():
    assert O.floor(['add', 'add', 'add'], 'm2') == 0.5          # 3 ALU ops on 6 ALUs, 3 of 8 issue
    assert O.floor(['mul'], 'm2') == 0.5 and O.floor(['ternlog'], 'm2') is None
    assert O.FEATURE['x86']['gf2aff'] == 'gfni' and O.FEATURE['a64']['pmulb'] == 'neon'


def test_pmulb_matches_neon8():
    from santa.grammars import neon8
    for a in (0, 1, 0x6f, 0x72, 0xff):
        for b in (24, 25, 0x80, 0xff):
            assert synth.py_op('pmulb', a, b, 0, 8) == neon8.BINARY['pmul'](a, b)


# enumerator (features 0, 1, 2, 4)
X2 = {'inputs': 2, 'width': 8, 'py': lambda x, y: ((x ^ y) * 3) & 255,
      'domain': lambda: ((x, y) for x in range(0, 256, 5) for y in range(0, 256, 7))}


def test_enum_finds_and_prunes():
    from santa import enum as E
    en = E.Enumerator(X2, ['xor', 'add', 'mul', 'shli'], 8, bank=4096)
    best, found = en.run(3, log=lambda *_: None)
    assert best and len(best[1]) == 2
    assert en.stats.pruned['demanded'] > 0                  # one-input operands cannot meet a two-input spec
    en2 = E.Enumerator(X2, ['xor', 'add', 'mul', 'shli'], 8, bank=4096, prune=())
    best2, _ = en2.run(3, log=lambda *_: None)
    assert len(best2[1]) == len(best[1])


def test_enum_floor_objective():
    from santa import enum as E
    spec = {'inputs': 1, 'width': 8, 'py': lambda x: (x * 9) & 255, 'domain': lambda: ((x,) for x in range(256))}
    en = E.Enumerator(spec, ['add', 'shli', 'mul'], 8, objective='floor', machine='m2')
    best, found = en.run(2, log=lambda *_: None)
    assert best is not None and best[0] <= 0.5


# feature 5
def test_what_would_help(capsys):
    from santa import core
    spec = {'inputs': 1, 'width': 8, 'py': lambda x: bin(x).count('1'), 'domain': lambda: ((x,) for x in range(256))}

    class A:
        seed, timeout = 1, None
    rows = core.what_would_help(spec, ['add', 'and', 'shri'], 8, 1, ['popcnt', 'lzcnt'], A())
    by = {r['relax']: r for r in rows}
    assert by['+popcnt']['exists'] is True and by['+lzcnt']['exists'] is False


# feature 9
def test_ladder_monotone_and_gfni():
    from santa import ladder
    rows, first = ladder.ladder(synth.SPECS['d02-rot'], 'x86', 8, 2, log=lambda *_: None)
    lengths = [r.get('length') for r in rows if r.get('length')]
    assert lengths == sorted(lengths, reverse=True) and first == 'gfni' and rows[-1]['length'] == 1


# feature 3
def test_bidirectional_prev_byte():
    from santa import bidir, shuffle as S
    isa = S.avx512()
    names, text = 'P,C', S.PRESETS['prev-byte'][1]['avx512']
    target = S.parse_target(text, names.split(','))
    inputs = [tuple(r * S.STRIDE + j for j in range(isa.V)) for r in range(2)]
    res = bidir.search(isa, inputs, target, 2, log=lambda *_: None)
    prog, ok = bidir.realize(isa, res, target)
    assert res['length'] == 2 and ok


# feature 6
def test_rules_check_harvest_match(tmp_path):
    from santa import rules as R
    assert R.check(R.SEED, log=lambda *_: None) == 0
    rule, msg = R.harvest('t', '(x ^ y) ^ y', 'x')
    assert rule and rule['pre'] is None
    assert R.harvest('bad', 'x + 1', 'x')[0] is None
    b = {}
    assert R.match(['and', '?x', ['not', '?y']], ('and', ('not', ('var', 'b')), ('var', 'a')), b)
    assert b['?x'] == ('var', 'a')
    asm = tmp_path / 'k.S'
    asm.write_text('    and x5, x6, x7\n    bic x5, x5, x8\n    eor x9, x5, x10\n')
    bl, hits = R.apply(str(asm), R.SEED)
    assert hits and hits[0][0] == 'andnot-disjoint' and hits[0][3] == 'refuted'


# feature 7
def test_window_needs_the_precondition(tmp_path):
    from santa import window as Wn
    asm = tmp_path / 'k.S'
    asm.write_text('    orr x3, x1, x2\n    orr x3, x3, x0\n    and x4, x3, #0x80\n')
    found, _ = Wn.run(str(asm), 1, 3, 3, None, live={'x4'}, log=lambda *_: None)
    assert not found
    found, _ = Wn.run(str(asm), 1, 3, 3, 'ULT(x0, 0x80)', live={'x4'}, log=lambda *_: None)
    assert any(f['lines'] == (1, 3) and len(f['after']) == 2 for f in found)
    assert Wn.logical_imm(0x80) and Wn.logical_imm(0x4040404040404040) and not Wn.logical_imm(0x1234)
    assert Wn.a64_cost([('sub', -1, 0, 1)]) == 2 and Wn.a64_cost([('add', 0, -1, 3)]) == 1


# feature 8
def test_recur_associative_and_latency():
    from santa import recur
    spec = {'inputs': 2, 'width': 8, 'carried': [0], 'py': lambda s, x: (s + (x & 3)) & 255,
            'domain': lambda: ((s, x) for s in range(0, 256, 15) for x in range(256))}
    assert recur.associative(spec, 8) == 'add'
    prog = [('and', 1, -1, 3), ('add', 0, 2, 0)]
    assert recur.carried_latency(prog, 2, [0], 'm2') == 1


# feature 10
def test_cost_model_elimination():
    from santa import costmodel as C
    assert C.eliminated('a64', 'mov', 'x1, x2') == 'move' and C.eliminated('a64', 'mov', 'x1, #5') is None
    assert C.eliminated('a64', 'orr', 'v1.16b, v2.16b, v2.16b') == 'vector move'
    assert C.eliminated('x86', 'xorl', '%eax,%eax') == 'zero' and C.eliminated('x86', 'xorl', '%eax,%ebx') is None
    assert C.eliminated('x86', 'vpxor', '%xmm1,%xmm1,%xmm1') == 'zero'
