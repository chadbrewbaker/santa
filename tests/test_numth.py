# AI-assisted (Claude), human review required.
"""Tests for santa magic / modlin / pack and the floor objective of santa shuffle.
python3 -m pytest tests/test_numth.py"""
import itertools, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pytest
from fractions import Fraction
from santa import numth as N
from santa import shuffle as S


# ---------------------------------------------------------------- Farey neighbours and magic numbers

@pytest.mark.parametrize('seed', range(30))
def test_farey_neighbours_brute(seed):
    rng = random.Random(seed)
    a, b, n = rng.randint(0, 50), rng.randint(1, 40), rng.randint(1, 60)
    (pL, qL), (pR, qR) = N.farey_neighbours(a, b, n)
    x = Fraction(a, b)
    fr = {Fraction(p, q) for q in range(1, n + 1) for p in range(0, (a // b + 2) * q + 1)}
    assert Fraction(pL, qL) == max(f for f in fr if f <= x)
    assert Fraction(pR, qR) == min(f for f in fr if f > x)
    assert qL <= n and qR <= n


@pytest.mark.parametrize('seed', range(60))
def test_magic_matches_brute_force(seed):
    rng = random.Random(seed)
    a, b, n, s = rng.randint(0, 7), rng.randint(1, 30), rng.randint(1, 300), rng.randint(0, 14)
    r = N.magic(a, b, n, s)
    brute = [m for m in range(0, (2 << s) * (a // b + 2)) if N.magic_check(m, a, b, n, s)]
    assert (r['count'], r['lo'] if brute else None, r['hi'] if brute else None) == \
        (len(brute), brute[0] if brute else None, brute[-1] if brute else None)


def test_magic_known_constants():
    r = N.magic(1, 10, 9999, 16)
    assert (r['lo'], r['count'], r['x_low'], r['x_high']) == (6554, 1, 10, 9999)       # D.10, certified by 2 inputs
    assert N.magic(1, 10, 9999, 15)['lo'] == 3277                                       # the NEON sqdmulh constant
    r = N.magic(1, 10, 65535, 19)
    assert (r['lo'], r['count']) == (52429, 1)                                          # compilers' 0xCCCD >> 19
    assert N.magic(1, 10, 65535, 18)['count'] == 0


# ---------------------------------------------------------------- Z/2^w systems

@pytest.mark.parametrize('seed', range(80))
def test_mod2w_matches_brute_force(seed):
    rng = random.Random(seed)
    w = rng.randint(1, 4)
    n, m = rng.randint(1, 3), rng.randint(1, 4)
    A = [[rng.randint(-9, 9) for _ in range(n)] for _ in range(m)]
    b = [rng.randint(-9, 9) for _ in range(m)]
    M = 1 << w
    brute = [x for x in itertools.product(range(M), repeat=n)
             if all((sum(a * xi for a, xi in zip(r, x)) - bb) % M == 0 for r, bb in zip(A, b))]
    sol = N.solve_mod2w(A, b, w)
    assert sol['count'] == len(brute)
    if brute:
        assert sorted(N.solutions_mod2w(sol)) == sorted(brute)


def test_gf2_case_agrees_with_theorem_15_3():
    """w = 1 is GF(2): a rank-r system in n unknowns has 2^(n-r) solutions when consistent."""
    A = [[1, 0, 1], [0, 1, 1], [1, 1, 0]]               # rank 2 over GF(2)
    assert N.solve_mod2w(A, [1, 1, 0], 1)['count'] == 2


def test_day1_udot_weights():
    rows, rhs, names, w = N.example_day1_udot()
    sol = N.solve_mod2w(rows, rhs, w)
    sols = list(N.solutions_mod2w(sol, limit=1 << 22))
    assert sol['count'] == len(sols) == 1024
    assert {x[:3] for x in sols} == {(100, 10, 1)}      # the digit weights are forced mod 2^10


# ---------------------------------------------------------------- packed fields

@pytest.mark.parametrize('seed', range(120))
def test_pack_criterion_is_exact(seed):
    rng = random.Random(seed)
    nf = rng.randint(1, 3)
    ks = sorted(rng.sample(range(0, 10), nf)); ks[0] = 0
    fields = [(k, rng.randint(1, 5)) for k in ks]
    weights = [rng.randint(0, 6) for _ in fields]
    t = max(1, sum(c * D for c, (_, D) in zip(weights, fields)).bit_length())
    s = rng.randint(0, 6)
    W = s + t + rng.randint(0, 3)
    brute = [M for M in range(1 << (s + t)) if N.pack_brute(M, fields, weights, s, t, W)]
    assert brute == [M for M in range(1 << (s + t)) if N.pack_ok(M, fields, weights, s, t)]
    assert brute == sorted(N.pack_enumerate(fields, weights, s, t))
    assert set(N.pack_lll(fields, weights, s, t)) <= set(brute)


@pytest.mark.parametrize('seed', range(120))
def test_pair_certificate_agrees_with_enumeration(seed):
    """'Impossible at every shift' must agree with exhaustive search over the shifts we can enumerate,
    and 'possible' must be witnessed at some shift."""
    rng = random.Random(seed)
    k1 = rng.randint(1, 6)
    fields = [(0, rng.randint(1, 9)), (k1, rng.randint(1, 9))]
    weights = [rng.randint(0, 12), rng.randint(0, 12)]
    t = max(1, sum(c * D for c, (_, D) in zip(weights, fields)).bit_length())
    possible, _ = N.pair_possible_any_shift(fields[0], fields[1], weights[0], weights[1], t)
    found = any(N.pack_enumerate(fields, weights, s, t) for s in range(0, 21))
    assert found == possible


def test_known_packs():
    assert N.pack_enumerate([(0, 99), (16, 99)], [100, 1], 16, 14) == [0x640001]        # Days 5 and 6
    assert N.pack_enumerate([(0, 9), (8, 9)], [10, 1], 8, 7) == [0xA01]                 # two ASCII digits
    t = 13                                                                               # octal read as decimal
    assert not N.pair_possible_any_shift((0, 7), (3, 7), 1, 10, t)[0]


# ---------------------------------------------------------------- superoptimizing against the port floor

def test_floor_objective_prefers_two_cheap_shuffles():
    isa = S.avx512()
    names = ['P', 'C']
    target = S.parse_target(S.PRESETS['prev-byte'][1]['avx512'], names)
    inputs = [tuple(r * S.STRIDE + j for j in range(64)) for r in range(2)]
    res, start = S.search(isa, inputs, target, 2, tables=True, all_lengths=True, max_solutions=200)
    assert res.length == 1                                      # vpermi2b is shortest ...
    best = min((S.slot_floor(isa, [st[0] for st in steps] + [final[0]]), len(steps) + 1)
               for steps, final in res.programs)
    assert best == (1, 2)                                       # ... but valignq + vpshldq is cheaper
    assert S.least_floor_of_length(isa, 3) >= best[0]           # so nothing longer can win


def test_pack_enumerate_does_not_overflow_int64():
    # regression: with e * D past 2^63 the numpy path accepted 0x1388000000 for 10000 a + b at shift 23
    from santa import numth as N
    fields, weights = [(0, 9999), (32, 9999)], [10000, 1]
    assert N.pack_enumerate(fields, weights, 23, 27) == []
    sols = N.pack_enumerate(fields, weights, 32, 27)
    assert sols == [0x271000000001]
    assert N.pack_enumerate([(0, 99), (32, 99)], [1000000, 100], 30, 27) == [0x3d09000000019]


@pytest.mark.parametrize('seed', range(8))
def test_pack_second_field_finds_what_trying_every_e0_finds(seed):
    # the pure-Python enumeration solves the second field's residue wrap by wrap instead of trying every e_0
    rng = random.Random(seed)
    for _ in range(150):
        ks = sorted(rng.sample(range(1, 12), rng.choice([1, 1, 2])))
        fields = [(0, rng.randint(0, 20))] + [(k, rng.randint(0, 20)) for k in ks]
        weights = [rng.randint(0, 40) for _ in fields]
        s, t = rng.randint(1, 14), rng.randint(1, 8)
        n = ((1 << s) - 1) // max(fields[0][1], 1) + 1
        M = lambda e: ((weights[0] << s) + e) % (1 << (s + t))
        every = [M(e) for e in range(n) if N.pack_ok(M(e), fields, weights, s, t)]
        assert [M(e) for e in N.pack_second_field(fields, weights, s, t, n) if N.pack_ok(M(e), fields, weights, s, t)] == every


def test_pack_enumerate_without_numpy_matches_numpy(monkeypatch):
    import builtins
    cases = [([(0, 7), (3, 7)], [1, 10], s, t) for s in range(4, 16) for t in (3, 6)]
    cases += [([(0, 9), (8, 9)], [10, 1], 20, 7), ([(0, 99), (16, 99)], [100, 1], 24, 14)]
    want = [N.pack_enumerate(*c) for c in cases]
    real = builtins.__import__
    monkeypatch.setattr(builtins, '__import__', lambda name, *a, **k: (_ for _ in ()).throw(ImportError(name)) if name == 'numpy' else real(name, *a, **k))
    assert [N.pack_enumerate(*c) for c in cases] == want
