# AI-assisted (Claude), human review required.
"""The question santa search asks z3: operations share circuits, and programs that are longer than they need to be are left out. Neither may
change an answer."""
import itertools
import random

import pytest

z3 = pytest.importorskip('z3')
from santa import par, synth  # noqa: E402

W = 4
OPS = ['add', 'sub', 'and', 'or', 'xor', 'andn', 'not', 'neg', 'mul', 'shl', 'shr', 'sar', 'shli', 'shri', 'sari', 'min', 'eq', 'orn', 'smax',
       'eor3', 'bcax', 'bsl', 'mla', 'mls', 'uaba', 'sli', 'sri', 'usra', 'max', 'smin', 'cmeq', 'cmhi', 'cmhs', 'cmgt', 'cmge', 'cmtst', 'uabd',
       'uqadd', 'uqsub', 'uhadd', 'urhadd', 'ltu', 'lts', 'ne']


def every_program(ops, n_in, L, w):
    """all programs of L instructions as synth writes them, needless ones too"""
    def one(k):
        regs = range(n_in + k)
        for op in ops:
            consts = range(1 << w)
            if op in synth.UNARY:
                for i in regs:
                    for c in (range(w) if op in synth.SHIFT_IMM else [0]):
                        yield op, i, -1, c
            elif op in synth.SHIFT_TWO:
                yield from ((op, i, j, c) for i in regs for j in regs for c in range(w))
            elif op in synth.TERNARY:
                for i, j, d in itertools.product([-1, *regs], repeat=3):
                    if max(i, j, d) >= 0:
                        yield from ((op, i, j, c | (d + 1) << w) for c in (consts if -1 in (i, j, d) else [0]))
            else:
                for i, j in itertools.product([-1, *regs], repeat=2):
                    if max(i, j) >= 0:
                        yield from ((op, i, j, c) for c in (consts if -1 in (i, j) else [0]))
    yield from itertools.product(*[list(one(k)) for k in range(L)])


@pytest.mark.parametrize('ops', [OPS, OPS[:6], ['add', 'sub'], ['mul', 'mls'], ['shl', 'sari'], ['xor', 'bsl', 'not'], ['shli', 'shr', 'neg', 'mla'],
                                 ['usra', 'sli'], ['mul', 'usra', 'shr'], ['uhadd', 'urhadd'], ['cmgt', 'smin'], ['uabd', 'add'], ['uqadd', 'cmhs', 'ne']])
@pytest.mark.parametrize('w', [1, 4, 8])
def test_the_shared_circuits_compute_what_the_programs_do(ops, w):
    r = random.Random(w)
    q = synth.Synth(dict(inputs=3, py=lambda *x: 0), 1, ops, w)
    x = [z3.BitVec(f'x{i}', w) for i in range(3)]
    q.add_example([0, 0, 0])
    for _ in range(300):
        op, i, j, c = r.choice(list(itertools.islice(every_program([r.choice(ops)], 3, 1, w), r.randrange(1, 400))))[0]
        x = [r.choice([0, 1, -1, 1 << w - 1, w, r.getrandbits(w)]) & ((1 << w) - 1) for _ in range(3)]
        n = len(q.s.assertions())
        q.add_example(x)
        got = q.s.assertions()[n].arg(0)
        dk, ck = synth.third(op, c, w)
        put = [(q.opv[0], ops.index(op)), (q.av[0], i), (q.bv[0], j), (q.cv[0], ck)] + [(v, -1 if dk is None else dk) for v in q.dv[:1]]
        got = z3.simplify(z3.substitute(got, *[(v, z3.BitVecVal(u, v.size())) for v, u in put]))
        assert got.as_long() == synth.run_prog([(op, i, j, c)], x, w), (op, i, j, c, x)


def least(f, ops, n_in, w, most):
    """the least length over ops that gives f on every input, by listing all programs"""
    xs = list(itertools.product(range(1 << w), repeat=n_in))
    want = [f(*x) for x in xs]
    for L in range(1, most + 1):
        for p in every_program(ops, n_in, L, w):
            if all(synth.run_prog(p, x, w) == y for x, y in zip(xs, want)):
                return L


def found(f, ops, n_in, w, most, seed=1):
    spec = dict(inputs=n_in, width=w, py=f, domain=lambda: itertools.product(range(1 << w), repeat=n_in))
    prog, proofs = synth.cegis(spec, ops, w, 1, most, seed, log=lambda *_: None)
    assert prog is not None or [p[0] for p in proofs] == list(range(1, most + 1))
    return None if prog is None else len(prog)


@pytest.mark.parametrize('split', [False, True])
def test_least_lengths_against_a_list_of_all_programs(split, monkeypatch):
    monkeypatch.setenv('SANTA_JOBS', '1')
    if split:
        monkeypatch.setattr(par, 'WARM', 0.0)                              # every length in parts
    r, seen = random.Random(4), []
    for _ in range(8 if split else 25):
        ops = r.sample(['add', 'sub', 'and', 'or', 'xor', 'andn', 'mul', 'shli', 'shri', 'not', 'min', 'eq'], 3)
        if r.random() < .6:                                                    # a target that some program reaches
            p = r.choice(list(itertools.islice(every_program(ops, 1, 2, 2), 0, None, 7)))
            t = [synth.run_prog(p, (x,), 2) for x in range(4)]
        else:
            t = [r.randrange(4) for _ in range(4)]
        n = least(lambda x: t[x], ops, 1, 2, 2)
        assert found(lambda x: t[x], ops, 1, 2, 2) == n, (ops, t)
        seen.append(n)
    assert {1, 2} <= set(seen) or split


CONSTANTS = [(lambda x: 1, ['and', 'add']),                    # (x & 0) + 1: the result itself is a constant
             (lambda x: x << 1 & 3, ['sli', 'xor'])]           # sli into x ^ x: the insert keeps its shift amount where the 0 would go


@pytest.mark.parametrize('f, ops', CONSTANTS)
def test_a_constant_that_needs_its_own_instruction(f, ops, monkeypatch):
    # x & 0 or x ^ x is needless almost everywhere; here it is the only way in two instructions
    assert least(f, ops, 1, 2, 2) == found(f, ops, 1, 2, 2) == 2
    monkeypatch.setattr(synth, 'needless_level', lambda *a: 2)                 # leaving out too much is noticed
    assert found(f, ops, 1, 2, 2) is None


def test_both_ways_of_asking_agree(monkeypatch):
    monkeypatch.setenv('SANTA_JOBS', '1')
    r = random.Random(9)
    for _ in range(12):
        ops, t = r.sample(OPS, 6), [r.randrange(16) for _ in range(16)]
        p = [('add', 0, -1, r.randrange(1, 16)), (r.choice(['xor', 'and', 'or', 'sub']), 0, 1, 0)]
        if r.random() < .7:
            ops, t = sorted({*ops, 'add', p[1][0]}), [synth.run_prog(p, (x,), 4) for x in range(16)]
        got = []
        for share in (True, False):
            monkeypatch.setattr(synth.Synth, 'share', share)
            monkeypatch.setattr(synth, 'needless_level', synth_level if share else lambda *a: 0)
            got.append(found(lambda x: t[x], ops, 1, 4, 2))
        assert got[0] == got[1], (ops, t)


synth_level = synth.needless_level
