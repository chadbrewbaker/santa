"""eor3, bcax and bsl: three-operand logic in the synthesis search. AI-assisted (Claude), human review required."""
import itertools
import random

import pytest

z3 = pytest.importorskip('z3')
from santa import core, ops as O, par, recur, synth  # noqa: E402

W = 2
OPS = ['add', 'not', 'eor3', 'bcax', 'bsl']
DOM = list(itertools.product(range(4), repeat=2))
F = {'eor3': lambda a, b, c: a ^ b ^ c, 'bcax': lambda a, b, c: a ^ (b & (3 - c)), 'bsl': lambda a, b, c: (a & b) | ((3 - a) & c)}


def reachable(L):
    """every table over DOM that L instructions compute, written without santa; each instruction has one constant"""
    level = {(tuple(x for x, _ in DOM), tuple(y for _, y in DOM))}
    for _ in range(L):
        new = set()
        for vals in level:
            for k in range(4):
                src = list(dict.fromkeys(vals)) + [(k,) * 16]
                new |= {vals + (tuple(3 - a for a in v),) for v in vals}
                new |= {vals + (tuple((a + b) & 3 for a, b in zip(u, v)),) for u in src for v in src}
                new |= {vals + (tuple(map(f, u, v, w)),) for f in F.values() for u in src for v in src for w in src}
        level = new
    return {v[-1] for v in level}


def spec_of(t):
    m = dict(zip(DOM, t))
    return {'inputs': 2, 'width': W, 'py': lambda x, y: m[x, y], 'domain': lambda: iter(DOM)}


@pytest.fixture(scope='module')
def tables():
    return reachable(1), reachable(2)


@pytest.mark.parametrize('jobs,warm', [('1', 60.0), ('1', 0.0), ('3', 0.0)])
def test_search_agrees_with_brute_force(tables, monkeypatch, jobs, warm):
    monkeypatch.setenv('SANTA_JOBS', jobs)
    monkeypatch.setattr(par, 'WARM', warm)
    one, two = tables
    rng = random.Random(5)
    sample = rng.sample(sorted(one), 6) + rng.sample(sorted(two - one), 8)
    sample += [t for t in (tuple(rng.randrange(4) for _ in range(16)) for _ in range(3))]
    # near misses: one value of a reachable table changed
    sample += [t[:5] + ((t[5] + 1) & 3,) + t[6:] for t in rng.sample(sorted(two), 4)]
    for t in sample:
        prog, proofs = synth.cegis(spec_of(t), OPS, W, 1, 2, log=lambda *_: None)
        assert (len(prog) if prog else None) == (1 if t in one else 2 if t in two else None), t
        assert prog is None or all(synth.run_prog(prog, x, W) == y for x, y in zip(DOM, t))


def test_the_models_agree():
    rng = random.Random(2)
    for op in synth.TERNARY:
        for w in (8, 64):
            for _ in range(20):
                a, b, c = (rng.getrandbits(w) for _ in range(3))
                v = [z3.BitVecVal(x, w) for x in (a, b, c)]
                z = z3.simplify(synth.z_op(op, v[0], v[1], v[0], w, d=v[2])).as_long()
                assert z == synth.py_op(op, a, b, 0, w, c)
        assert O.check_kb3(op, 2)[1] is None
        assert op == 'uaba' or synth.lean_expr(op, 'a', 'b', 0, 8, 'c').count('c') == 1

    def broken(op, args, W, const=None):
        v, m = O.kb(op, args, W, const)
        return (v | 1, m & ~1)
    assert O.check_kb3('bsl', 2, f=broken)[1] is not None


def test_the_third_operand_is_read():
    """a carried value that enters only as the third operand is on the carried path"""
    prog = [('bcax', 0, 1, 3 << 8), ('eor3', 0, 1, 4 << 8)]          # t0 = bcax(x0, x1, x2); t1 = eor3(x0, x1, t0)
    assert synth.show(prog, 3, None, 8) == ['t0 = bcax(x0, x1, x2)', 't1 = eor3(x0, x1, t0)']
    assert recur.carried_latency(prog, 3, [2], 'm2', 8) == 4
    assert O.floor(['eor3'], 'm2') and O.floor(['eor3'], 'xeon') is None


def test_refused_where_there_is_no_such_instruction():
    from santa import window
    with pytest.raises(SystemExit, match='three-operand'):
        core.main_search(['d05-oct', '--engine', 'enum', '--ops', 'add,bsl'])
    with pytest.raises(SystemExit, match='vector'):
        window.run('x.s', 1, 2, extra_ops=('eor3',))
