"""Shorter dependency chains and several results in the z3 search, santa window --neon, fsm, interleave, phash.
AI-assisted (Claude), human review required."""
import itertools
import os
import platform
import random
import re
import subprocess

import pytest

z3 = pytest.importorskip('z3')
from santa import core, neonwin as N, ops as O, par, synth  # noqa: E402

quiet = lambda *_: None


# ---------------------------------------------------------------- the search: chains and several results

SUM4 = {'inputs': 4, 'width': 4, 'py': lambda a, b, c, d: a + b + c + d & 15, 'domain': lambda: itertools.product((0, 1, 6, 15), repeat=4)}


def chains(n_in, ops, L, table, on):
    """(program function table, cycles) of every program of L instructions without constants, written without the solver"""
    dom = list(itertools.product(range(4), repeat=n_in))
    f = {'add': lambda a, b: a + b & 3, 'xor': lambda a, b: a ^ b, 'mul': lambda a, b: a * b & 3}
    level = [([tuple(x[i] for x in dom) for i in range(n_in)], [0 if on is None or i in on else None for i in range(n_in)])]
    for _ in range(L):
        new = []
        for vals, at in level:
            for op in ops:
                for i, j in itertools.combinations_with_replacement(range(len(vals)), 2):
                    src = [t for t in (at[i], at[j]) if t is not None]
                    new.append((vals + [tuple(map(f[op], vals[i], vals[j]))], at + [max(src) + table[op] if src else None]))
        level = new
    return [(v[-1], a[-1] or 0) for v, a in level]


@pytest.mark.parametrize('on', [None, [0]])
def test_least_chain_agrees_with_brute_force(on):
    table = {'add': 1, 'xor': 1, 'mul': 3}
    best = {}
    for L in (1, 2, 3):
        for t, d in chains(2, table, L, table, on):
            best[t] = min(best.get(t, 99), d)
    rng = random.Random(4)
    dom = list(itertools.product(range(4), repeat=2))
    for t in rng.sample(sorted(best), 12):
        m = dict(zip(dom, t))
        spec = {'inputs': 2, 'width': 2, 'py': lambda x, y: m[x, y], 'domain': lambda: iter(dom)}
        front, least = core.fastest(spec, list(table), 2, 3, 'xeon', on, log=quiet)
        assert least and [d for _, d, _ in front] == sorted({d for _, d, _ in front}, reverse=True)
        n, d, p = front[-1]
        assert d == synth.latency(p, 2, O.latencies(list(table), 'xeon'), on, 2) and d <= best[t]          # constants can only help
        assert all(synth.run_prog(p, x, 2) == m[x] for x in dom)


@pytest.mark.parametrize('jobs,warm', [('1', 60.0), ('3', 0.0)])
def test_chains_in_parts(monkeypatch, jobs, warm):
    monkeypatch.setenv('SANTA_JOBS', jobs)
    monkeypatch.setattr(par, 'WARM', warm)
    front, least = core.fastest(SUM4, ['add'], 4, 4, log=quiet)
    assert least and front[-1][:2] == (3, 2)                          # a tree, not a chain of three
    front, least = core.fastest(SUM4, ['add'], 4, 4, on=[2], log=quiet)
    assert least and front[-1][:2] == (3, 1)                          # the carried one is added last


@pytest.mark.parametrize('jobs,warm', [('1', 60.0), ('3', 0.0)])
def test_two_results_share_work(monkeypatch, jobs, warm):
    monkeypatch.setenv('SANTA_JOBS', jobs)
    monkeypatch.setattr(par, 'WARM', warm)
    spec = {'inputs': 2, 'outputs': 2, 'width': 4, 'py': lambda a, b: (min(a, b), max(a, b)), 'domain': lambda: itertools.product(range(16), repeat=2)}
    prog, proofs = synth.cegis(spec, ['add', 'sub', 'xor', 'min'], 4, 1, 4, log=quiet)
    assert len(prog) == 3 and [k for k, _ in proofs] == [1, 2]        # alone: 1 and 2 at least, max having no op here
    assert all(synth.run_prog(prog, (a, b), 4) == (min(a, b), max(a, b)) for a in range(16) for b in range(16))
    assert synth.show(prog, 2, 'ab', 4)[-1].startswith('results ')
    prog, _ = synth.cegis(spec, ['min', 'max'], 4, 1, 4, log=quiet)
    assert len(prog) == 2
    # a result may be an input, and both may be one value
    same = dict(spec, py=lambda a, b: (a, a))
    prog, _ = synth.cegis(dict(same, py=lambda a, b: (a, a ^ b)), ['xor'], 4, 1, 2, log=quiet)
    assert len(prog) == 1 and prog.outs == (0, 2)
    import pickle
    p2 = pickle.loads(pickle.dumps(prog))
    assert p2 == prog and p2.outs == prog.outs


# ---------------------------------------------------------------- santa window --neon

def hits(asm, **kw):
    h, count = N.run(asm, log=quiet, **{'returns': 0, **kw})
    return [([re.sub(r' .*', '', x) for x in e['before']], [re.sub(r' .*', '', x) for x in e['after']]) for e in h], h, count


def test_neon_model_equals_the_solver_encoding():
    rng = random.Random(1)
    for op in O.LANE_OPS + ('eor3', 'bcax', 'bsl'):
        for w in (8, 16):
            for _ in range(40):
                a, b, d = (rng.choice([0, 1, (1 << w) - 1, 1 << (w - 1), rng.getrandbits(w)]) for _ in range(3))
                k, v = rng.randrange(w), lambda x: z3.BitVecVal(x, w)
                want = synth.py_op(op, a, b, k, w, d if op in synth.TERNARY else None)
                assert z3.simplify(synth.z_op(op, v(a), v(b), v(k), w, d=v(d))).as_long() == want


@pytest.mark.skipif(platform.machine() not in ('arm64', 'aarch64'), reason='runs NEON instructions')
def test_neon_model_equals_the_hardware():
    checked, bad = N.check_model(200, log=quiet)
    assert checked > 50000 and not bad


def test_neon_finds_what_should_be_found():
    out, h, _ = hits('''_f:
	ldp q0, q1, [x0]
	ldr q2, [x0, #32]
	and.16b v3, v0, v1
	cmhi.8h v6, v0, v1
	bic.16b v4, v2, v0
	cmeq v7.8h, v0.8h, v1.8h
	orr.16b v3, v3, v4
	orr v6.16b, v6.16b, v7.16b
	stp q3, q6, [x1]
	ret
''')
    assert out == [(['and.16b', 'bic.16b', 'orr.16b'], ['bsl.16b']), (['cmhi.8h', 'cmeq', 'orr'], ['cmhs.8h'])]
    assert h[0]['lines'] == [4, 6, 8] and h[1]['width'] == 16


def test_neon_leaves_values_that_are_used_elsewhere():
    body = '\tldp q0, q1, [x0]\n\tldr q2, [x0, #32]\n\teor.16b v3, v0, v1\n\teor.16b v4, v3, v2\n%s'
    found = lambda tail: len(hits('_f:\n' + body % tail)[0])
    assert found('\tstr q4, [x1]\n\tret\n') == 1
    assert len(hits('_f:\n' + body % '\tstr q4, [x1]\n\tret\n', returns=4)[0]) == 0         # v3 may be a result
    assert found('\tstp q3, q4, [x1]\n\tret\n') == 0                                 # v3 is stored
    assert found('\tstr q4, [x1]\n\tcbz x2, Lb\n\tret\nLb:\n\tstr q3, [x1]\n\tret\n') == 0          # used after a branch
    assert found('\tstr q4, [x1]\n\tcbz x2, Lb\n\tret\nLb:\n\tmovi.16b v3, #0\n\tstr q3, [x1]\n\tret\n') == 1       # overwritten first
    assert found('\tstr q4, [x1]\n\tcbz x2, Lelse_in_another_file\n\tret\n') == 0             # nothing is known there
    assert found('\tstr q4, [x1]\n\tret\n'.replace('ret', 'br x9')) == 0
    assert found('\tmov.s v3[1], w3\n\tstr q4, [x1]\n\tstr q3, [x2]\n\tret\n') == 0             # a partial write keeps the rest
    assert found('\tudot v5.4s, v3.16b, v0.16b\n\tstp q4, q5, [x1]\n\tret\n') == 0             # read by an instruction it does not model
    loop = '_f:\n\tldp q0, q1, [x0]\n\tldr q3, [x0, #32]\nLl:\n\teor.16b v4, v3, v1\n\teor.16b v3, v0, v1\n\teor.16b v4, v4, v3\n\tstr q4, [x1], #16\n\tsubs x2, x2, #1\n\tb.ne Ll\n\tret\n'
    assert not any('eor.16b v3, v0, v1' in x['before'] for x in hits(loop)[1])            # v3 goes round the loop


def test_neon_facts_are_only_used_when_true():
    # ~(mask) & x == x where the mask is 0; with a compare mask, (m & a) | (~m & b) by sign shift is a bsl on m itself
    f = '_f:\n\tldp q0, q1, [x0]\n\tldr q2, [x0, #32]\n\t%s\n\tsshr.16b v4, v3, #7\n\tand.16b v4, v4, v0\n\tstp q4, q3, [x1]\n\tret\n'
    got = hits(f % 'cmgt.16b v3, v1, v2')
    assert got[0][0][0] == ['sshr.16b', 'and.16b'] and len(got[0][0][1]) == 1 and 'compare mask' in got[1][0]['facts'][0]
    # whichever one-instruction form the solver meets first (bsl on a value still needed would cost a copy)
    assert all(N.run(f % 'cmgt.16b v3, v1, v2', log=quiet, returns=0)[0] for _ in range(12))
    assert hits(f % 'add.16b v3, v1, v2')[0] == []
    g = '_f:\n\tldp q0, q1, [x0]\n\t%s\n\tsub.8h v3, v0, v2\n\tand.16b v4, v3, v1\n\tstr q4, [x1]\n\tret\n'
    assert len(hits(g % 'movi.2d v2, #0')[0]) == 1 and hits(g % 'ldr q2, [x2]')[0] == []


def test_neon_objdump_and_macros():
    dis = '0000000000000000 <f>:\n   0:\tad400400 \tldp\tq0, q1, [x0]\n   4:\t3dc00802 \tldr\tq2, [x0, #32]\n   8:\t6e211c03 \teor\tv3.16b, v0.16b, v1.16b\n' \
          '   c:\t6e221c64 \teor\tv4.16b, v3.16b, v2.16b\n  10:\t3c810424 \tstr\tq4, [x1], #16\n  14:\t54000001 \tb.ne\t0 <f>  // b.any\n  18:\td65f03c0 \tret\n'
    assert len(hits(dis)[0]) == 1
    with pytest.raises(SystemExit, match='macro'):
        N.run('.macro m a\n\teor v0.16b, v1.16b, v2.16b\n.endm\n', log=quiet)


# ---------------------------------------------------------------- santa fsm

# ---------------------------------------------------------------- santa interleave

# ---------------------------------------------------------------- santa phash

def test_neon_counts_the_copy_an_overwriting_instruction_needs():
    asm = '_f:\n\tldp q0, q1, [x0]\nLl:\n\tldr q2, [x1], #16\n\tushr.16b v3, v2, #2\n\tadd.16b v3, v3, v1\n\tstr q3, [x3], #16\n\tsubs x2, x2, #1\n\tb.ne Ll\n\tret\n'
    assert hits(asm)[0] == []                                       # usra would destroy v1, which the loop needs again
    assert hits(asm.replace('Ll:\n', '').replace('\tsubs x2, x2, #1\n\tb.ne Ll\n', ''))[0] == [(['ushr.16b', 'add.16b'], ['usra.16b'])]
