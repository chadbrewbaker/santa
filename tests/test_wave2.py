"""Tests for the techniques of task graph 2 (N26-N40) that made it into SANTA."""
import pytest

from santa import accept as A
from santa import numth as N
from santa import tables as Tb
from santa import transpose as T


# N26: capacity beats Kraft on RGB deinterleave
def test_deinterleave3_needs_six():
    for V in (8, 16, 64):
        b, why = T.deinterleave3_bound(V)
        assert b == 6 and 'cannot serve' in why
    assert T.gather_bound([[f'in{k // 64}' for k in range(192)][c::3] for c in range(3)], 64)[0] == 5


# N28: one multiply never combines three decimal fields
@pytest.mark.parametrize('fields,weights', [([(0, 9), (8, 9), (16, 9)], [100, 10, 1]),
                                            ([(0, 99), (16, 99), (32, 99)], [10000, 100, 1]),
                                            ([(0, 99), (16, 99), (32, 99), (48, 99)], [10 ** 6, 10 ** 4, 100, 1])])
def test_three_or_more_decimal_fields_impossible(fields, weights):
    assert N.any_shift_multi(fields, weights)[0] == 'impossible'


def test_two_fields_left_to_enumeration():
    assert N.any_shift_multi([(0, 9), (8, 9)], [10, 1])[0] == 'unknown'


def test_any_shift_multi_agrees_with_brute_force_on_small_problems():
    import random
    rnd = random.Random(5)
    for _ in range(25):
        D = rnd.choice([3, 5, 7])
        fields = [(0, D), (rnd.choice([3, 4, 5]), D), (rnd.choice([7, 8, 9]), D)]
        weights = [rnd.randint(1, 9) for _ in range(3)]
        verdict, _ = N.any_shift_multi(fields, weights, width=16)
        if verdict == 'impossible':
            t = max(1, sum(c * d for c, (_, d) in zip(weights, fields)).bit_length())
            for s in range(0, 16 - t + 1):
                for M in range(1 << min(16, s + t)):
                    assert not N.pack_brute(M, fields, weights, s, t, 16)


# N33: derivations between tables
def test_derive_finds_or_and_zip(tmp_path):
    shl = [b for m in range(256) for b in Tb.spec_pack_clear(m, 0)]
    shh = [b for m in range(256) for b in Tb.spec_pack_clear(m, 8)]
    half = Tb.byte_table_for_halves()
    ct = [b for m in range(256) for b in Tb.spec_pack_halves(m)]
    p = tmp_path / 't.S'
    body = []
    for name, vals in (('shl', shl), ('shh', shh), ('half', half), ('ct', ct)):
        body.append(f'{name}:')
        body += ['  .byte ' + ', '.join(map(str, vals[i:i + 16])) for i in range(0, len(vals), 16)]
    p.write_text('\n'.join(body) + '\n')
    found = {(y, how.split(' (')[0]) for y, how, _ in Tb.derive(str(p))}
    assert ('shh', 'shl | 8') in found
    assert ('ct', 'zip(half, half | 1)') in found


# N39: acceptance
def test_accept_paired_and_floor():
    before = [100.0] * 9
    after = [98.9, 99.0, 98.8, 99.1, 98.7, 99.0, 98.9, 99.2, 98.8]
    r = A.paired(before, after)
    assert r['verdict'] == 'ACCEPT' and r['faster_pairs'] == 9 and r['p'] < 0.01
    assert A.paired([1, 1, 1], [0.95, 0.95, 0.95])['verdict'] == 'UNDECIDED'     # 3 pairs can never decide
    assert A.least_pairs() == 6
    u = A.unpaired([10, 11, 12], [7, 8, 9])
    assert u['verdict'] == 'UNDECIDED' and abs(u['least_possible_p'] - 0.1) < 1e-9


# N31 / N38: need z3
def test_day7_masks_are_needed():
    pytest.importorskip('z3')
    from santa import resolve as R
    st, cs = R.day7_digits8(True, True)
    assert st == 'sat'
    assert R.day7_digits8(True, False)[0] == 'unsat'
    assert R.day7_digits8(False, True)[0] == 'unsat'


def test_wire_step_one_instruction_only_madd():
    z3 = pytest.importorskip('z3')
    from santa import resolve as R
    fams = [f for f in R.default_families(z3, 32) if f[0].split()[0] in ('extr', 'madd', 'lslv', 'orr', 'add')]
    works = R.one_instruction(R.day6_wire_cases(z3), families=fams)
    assert [n for n, lat in works] == ['madd ow, a, b']


def test_table_or_compute_matches_day4():
    assert Tb.table_or_compute(2048, 24021 * 2, 1)[0] == 'table'      # N33: the derived table was slower
    assert Tb.table_or_compute(1 << 20, 64 * 1024, 1)[0] == 'compute'


# accept, tightened (2026-12-09): ties dropped, min gain, family correction, observed-effect pairs, order
def test_accept_ties_are_dropped():
    before = [100.0] * 9
    after = [100.0, 100.0, 100.0, 97, 97, 97, 97, 97, 97]      # 3 ties, 6 faster: p = 2/64 on the 6
    r = A.paired(before, after)
    assert r['ties'] == 3 and r['faster_pairs'] == 6 and abs(r['p'] - 2 / 64) < 1e-12


def test_accept_min_gain_and_family():
    before = [100.0] * 9
    small = [99.6, 99.5, 99.7, 99.6, 99.6, 99.5, 99.6, 99.7, 99.6]     # 0.4% faster on every pair
    assert A.paired(before, small)['verdict'] == 'NOT WORTH IT'
    assert A.paired(before, small, min_gain=0)['verdict'] == 'ACCEPT'
    eight = [97.0] * 8 + [101.0]                                        # 8/9: p = 0.039
    assert A.paired(before, eight)['verdict'] == 'ACCEPT'
    assert A.paired(before, eight, family=10)['verdict'] == 'UNDECIDED'
    assert A.holm([0.001, 0.04, 0.03], 0.05) == [True, False, False]
    assert A.holm([0.001, 0.02, 0.01], 0.05) == [True, True, True]


def test_pairs_needed_follows_the_observed_effect():
    assert A.pairs_needed(9, 9) == 6
    assert A.pairs_needed(7, 9) > A.pairs_needed(9, 9)
    assert A.pairs_needed(3, 6) is None
    r = A.paired([100.0] * 9, [97, 97, 97, 97, 97, 97, 103, 103, 97.5])
    assert r['verdict'] == 'UNDECIDED' and r['pairs_needed'] > 9


def test_bench_job_rotates_the_order():
    from santa import bench as Bn
    text = Bn.job([('a', 'cc -o {out} a.c'), ('b', 'cc -o {out} b.c')], '{exe}', 'ns', rounds=4)
    firsts = [l.split()[0] for l in text.splitlines() if l.startswith('$T/')]
    assert firsts == ['$T/a', '$T/b', '$T/b', '$T/a', '$T/b', '$T/a', '$T/a', '$T/b']
