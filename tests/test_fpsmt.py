"""Proposal P3: proofs over all inputs instead of sampling (santa/fpsmt.py and the --prove paths of fpexact, ftz,
fpcert, swar and tnum). AI-assisted (Claude), human review required."""
import shutil

import pytest

z3 = pytest.importorskip('z3')
from santa import fpcert, fpexact, fpsmt, swar, tnum  # noqa: E402

PLANT = '(uint64_t)((double)(q * 34359738368ULL))'      # wraps at q = 2^29: one decrease among 2^30 pairs


@pytest.mark.skipif(not (shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')), reason='no C compiler')
def test_plant_missed_by_sampling_caught_by_prove():
    # the acceptance test: 2^20 random (q, q + 1) pairs miss the one decrease, the lint passes it, --prove finds it
    res = fpexact.run(PLANT, 'n', 0, 30, beyond=0, samples=1 << 20)
    assert res['sampled_decreases'] == 0
    assert res['monotone'][0]
    pr = fpexact.prove(PLANT, 30, timeout_s=60)
    assert pr['verdict'] == 'counterexample' and pr['q'] == (1 << 29) - 1


def test_structure_refuses_what_it_cannot_prove():
    assert not fpsmt.prove_monotone(PLANT, 30)[0]
    assert 'cbrt' in fpsmt.prove_monotone('(uint64_t)cbrt((double)q)', 40)[1]
    assert not fpsmt.prove_monotone('(uint64_t)((double)q * -1.0 + 1e30)', 20)[0]
    assert not fpsmt.prove_monotone('(uint64_t)(1000.0 - sqrt((double)q))', 20)[0]


def test_c_formula_semantics():
    f = fpsmt.c_formula('(uint64_t)((sqrt((double)(8 * q + 1)) + 1.0) * 0.5)')
    for q in (0, 1, 2, 3, 5, 6, 10 ** 6, (1 << 51) - 1):
        got = z3.simplify(f(z3.BitVecVal(q, 64))).as_long()
        assert got == int((((8 * q + 1) ** 0.5) + 1.0) * 0.5)


def test_ftz_prove():
    assert fpsmt.ftz_query('x/32768.0*g', {'x': (-32768.0, 32767.0, 1.0), 'g': (0.5, 2.0, 2.0 ** -7)})[0] == 'proved'
    v, x = fpsmt.ftz_query('a*b + c', {'a': (-1.0, 1.0, 0.0), 'b': (-1.0, 1.0, 0.0), 'c': (-1.0, 1.0, 0.0)})
    assert v == 'counterexample' and '_at' in x and set(x) == {'a', 'b', 'c', '_at'}


def test_fpcert_rules_single_precision():
    res = fpsmt.fpcert_rules(24, 120000)
    assert [r for r, _, v in res if v != 'proved'] == []


def test_tnum_sound_at_64_bits_and_a_broken_add_is_caught(monkeypatch):
    assert all(v == 'proved' for _, v in tnum.smt_soundness(64, 120000))

    def bad_add(self, o):                       # forgets the carries (chi)
        f = self._full()
        sv = (self.v + o.v) & f
        mu = self.m | o.m
        return tnum.Tnum(sv & ~mu, mu, self.w)
    monkeypatch.setattr(tnum.Tnum, '__add__', bad_add)
    res = dict(tnum.smt_soundness(16, 60000))
    assert res['add'] == 'counterexample'


def test_swar_full_width():
    assert swar.smt_prove('day5-oct')[0] == 'proved'
    assert swar.smt_prove('gather8')[0] == 'proved'
    v, x = swar.smt_prove('day6-token', ('pairs',))
    assert v == 'counterexample' and set(x) == {'d0', 'd1', 'd2', 'd3'}
