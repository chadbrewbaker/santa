"""santa tnum: transfer functions sound (and optimal where claimed) at width 4, exhaustively; the block-wise lane
check agrees with listing every lane value."""
import itertools
import random

import pytest

from santa import swar
from santa.tnum import Tnum, blocks, complement, intervals_of, lane_validator, day1_lanes, range_lanes

W = 4
F = (1 << W) - 1


def all_tnums(w=W):
    for m in range(1 << w):
        for v in range(1 << w):
            if v & m == 0:
                yield Tnum(v, m, w)


def best(values, w=W):
    vs = list(values)
    t = Tnum.const(vs[0], w)
    for x in vs[1:]:
        t = t.join(Tnum.const(x, w))
    return t


CONCRETE = {
    'add': lambda x, y: (x + y) & F,
    'sub': lambda x, y: (x - y) & F,
    'and': lambda x, y: x & y,
    'or': lambda x, y: x | y,
    'xor': lambda x, y: x ^ y,
    'mul': lambda x, y: (x * y) & F,
}
ABSTRACT = {
    'add': lambda a, b: a + b, 'sub': lambda a, b: a - b, 'and': lambda a, b: a & b,
    'or': lambda a, b: a | b, 'xor': lambda a, b: a ^ b, 'mul': lambda a, b: a * b,
}


@pytest.mark.parametrize('op', list(CONCRETE))
def test_sound_exhaustive_w4(op):
    ts = list(all_tnums())
    for a, b in itertools.product(ts, ts):
        r = ABSTRACT[op](a, b)
        for x in a.members():
            for y in b.members():
                assert CONCRETE[op](x, y) in r, (op, a, b, x, y, r)


@pytest.mark.parametrize('op', ['add', 'sub', 'and', 'or', 'xor'])
def test_optimal_exhaustive_w4(op):
    ts = list(all_tnums())
    for a, b in itertools.product(ts, ts):
        want = best(CONCRETE[op](x, y) for x in a.members() for y in b.members())
        assert ABSTRACT[op](a, b) == want, (op, a, b)


def test_shifts_and_not_sound_w4():
    for a in all_tnums():
        for k in range(W):
            assert all(((x << k) & F) in (a << k) for x in a.members())
            assert all((x >> k) in (a >> k) for x in a.members())
        assert all((~x & F) in ~a for x in a.members())


def test_sound_random_w64():
    rnd = random.Random(15)
    for _ in range(3000):
        ms = [rnd.getrandbits(64) & rnd.getrandbits(64) & rnd.getrandbits(64) for _ in range(2)]
        a, b = (Tnum(rnd.getrandbits(64), m) for m in ms)
        for _ in range(4):
            x = a.v | (rnd.getrandbits(64) & a.m)
            y = b.v | (rnd.getrandbits(64) & b.m)
            M = (1 << 64) - 1
            assert (x + y) & M in a + b
            assert (x - y) & M in a - b
            assert (x * y) & M in a * b
            assert x & y in a & b and x | y in a | b and x ^ y in a ^ b


def test_blocks_cover_exactly():
    rnd = random.Random(3)
    for _ in range(300):
        L = rnd.choice([4, 8, 10])
        lo = rnd.randrange(1 << L)
        hi = rnd.randrange(lo, 1 << L)
        got = sorted(x for b in blocks(lo, hi, L) for x in b.members())
        assert got == list(range(lo, hi + 1))
        assert len(blocks(lo, hi, L)) <= 2 * L


def test_from_range_and_complement():
    t = Tnum.from_range(0x30, 0x39, 8)
    assert all(x in t for x in range(0x30, 0x3A)) and t.size() == 16
    assert complement([(3, 5), (9, 9)], 4) == [(0, 2), (6, 8), (10, 15)]
    assert intervals_of({1, 2, 3, 7}) == [(1, 3), (7, 7)]


def test_day1_agrees_with_listing():
    for short, ref in ((False, swar.day1_valid), (True, swar.day1_valid_short)):
        ok, _, n = lane_validator(8, day1_lanes(short), 7)
        assert ok and ref()[0]
        assert n < 8 * 256


def _random_lane(rnd, L):
    kinds = []
    for _ in range(rnd.randint(1, 3)):
        k = rnd.choice(['add', 'sub', 'id', 'xor'])
        if k == 'add':
            kinds.append(('add', (1 << L) - 1, rnd.randrange(1 << L)))
        elif k == 'sub':
            kinds.append(('sub', rnd.randrange(1 << L)))
        elif k == 'xor':
            kinds.append(('xor', rnd.randrange(1 << L)))
        else:
            kinds.append(('id',))
    lo = rnd.randrange(1 << L)
    hi = min((1 << L) - 1, lo + rnd.randrange(1 << (L - 2)))
    return kinds, lo, hi


def test_verdicts_match_listing_random():
    """Complete, not just sound: same verdict as listing on random checks, including ones that pass."""
    rnd = random.Random(7)
    L = 8
    passed = 0
    for i in range(400):
        if i % 4 == 0:      # a family that often passes: the range check with random bounds
            lo = rnd.randrange(0x7F)
            hi = rnd.randrange(lo, 0x80)
            terms = range_lanes(L, lo, hi)[0][0]
        else:
            terms, lo, hi = _random_lane(rnd, L)
        ok_t, _, _ = lane_validator(L, [(terms, [(lo, hi)])], L - 1)
        ok_l, _ = swar.lane_validator(L, [(terms, set(range(lo, hi + 1)))], L - 1)
        assert ok_t == ok_l, (terms, lo, hi)
        passed += ok_t
    assert passed > 50


def test_wide_lanes():
    for L in (16, 32, 64):
        ok, msg, n = lane_validator(L, range_lanes(L, 0x30, 0x39, nlanes=2), L - 1)
        assert ok, msg
        assert n < 500
    # a wrong constant is caught with a witness, at 32 bits
    terms = [('add', (1 << 32) - 1, (1 << 31) - 1 - 0x3A), ('sub', 0x30)]
    ok, msg, _ = lane_validator(32, [(terms, [(0x30, 0x39)])], 31)
    assert ok is False and '0x3a' in msg


def test_cli_runs(capsys):
    from santa.tnum import main
    assert main(['day1']) == 0
    assert 'listing agrees: True' in capsys.readouterr().out
    assert main(['range', '--lanes', '16']) == 0
