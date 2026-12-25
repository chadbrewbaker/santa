import random

import pytest

from santa import swar
from santa.swar import Form, Unprovable, fields

M64 = (1 << 64) - 1


@pytest.mark.parametrize('name', sorted(swar.EXAMPLES))
def test_examples_prove(name):
    steps, r, want, ok = swar.prove(name)
    assert ok and r.t == want


def _eval(form, xs):
    return sum(c * xs[v] for v, c in form.t.items())


def test_forms_agree_with_machine_arithmetic():
    rnd = random.Random(7)
    names = [f'd{i}' for i in range(8)]
    for _ in range(2000):
        xs = {n: rnd.randint(0, 9) for n in names}
        w = sum(xs[n] << (8 * i) for i, n in enumerate(names))
        d, _ = fields(names, 8, 9)
        f = d * 10 + (d >> 8)
        assert _eval(f, xs) == (w * 10 + (w >> 8)) & M64
        g = f & 0x000000FF000000FF
        assert _eval(g, xs) == ((w * 10 + (w >> 8)) & M64) & 0x000000FF000000FF


def test_digits8_matches_c_formula():
    rnd = random.Random(1)

    def d8(d):
        d = (d * 10 + (d >> 8)) & M64
        a = ((d & 0x000000FF000000FF) * (100 + (1000000 << 32))) & M64
        b = (((d >> 16) & 0x000000FF000000FF) * (1 + (10000 << 32))) & M64
        return ((a + b) & M64) >> 32

    for _ in range(5000):
        ds = [rnd.randint(0, 9) for _ in range(8)]
        assert d8(sum(x << (8 * i) for i, x in enumerate(ds))) == int(''.join(map(str, ds)))


def test_carry_is_caught():
    # bytes up to 255 doubled: a byte can carry into its neighbour, so the field is not provable
    d, _ = fields(['a', 'b'], 8, 255)
    with pytest.raises(Unprovable):
        (d * 2) & 0xFF00


def test_overflowing_field_is_caught():
    d, _ = fields(['a', 'b'], 8, 9)
    with pytest.raises(Unprovable):
        (d * 30) & 0xFF   # 9 * 30 = 270 does not fit a byte


def test_wrong_constant_gives_wrong_value_not_a_false_proof():
    names = [f'd{i}' for i in range(8)]
    d, _ = fields(names, 8, 9)
    d = d * 10 + (d >> 8)
    a = (d & 0x000000FF000000FF) * (100 + (100000 << 32))      # 10^5, should be 10^6
    b = ((d >> 16) & 0x000000FF000000FF) * (1 + (10000 << 32))
    r = (a + b) >> 32
    assert r.t != {f'd{i}': 10 ** (7 - i) for i in range(8)}


def test_wrap_is_caught():
    d, _ = fields(['a'], 64, M64)
    with pytest.raises(Unprovable):
        d * 2 + d


@pytest.mark.parametrize('name', sorted(swar.FORMS))
def test_forms_prove(name):
    steps, results, pre, ok = swar.prove_form(name)
    assert ok


@pytest.mark.parametrize('name', sorted(swar.LANES))
def test_lane_lemmas_prove(name):
    ok, msg = swar.LANES[name]()
    assert ok, msg


def test_positions_limit_is_16_bits_minus_7():
    assert swar.positions_limit() == 65528
    with pytest.raises(Unprovable):
        swar.positions(65529)


def test_validator_lemma_against_whole_words():
    # Day 1: the word test agrees with "every byte in place" on random words near the valid ones
    rnd = random.Random(3)
    good = b'0123456789'
    for _ in range(20000):
        bs = bytearray(rnd.choice(good) for _ in range(8))
        bs[3] = bs[7] = 10
        for _ in range(rnd.choice([0, 0, 1, 2])):
            bs[rnd.randrange(8)] = rnd.randrange(256)
        x = int.from_bytes(bs, 'little')
        flag = (((x + 0x7546464675464646) & M64) | ((x - 0x0A3030300A303030) & M64) | x) & 0x8080808080808080
        valid = all(48 <= bs[i] <= 57 for i in (0, 1, 2, 4, 5, 6)) and bs[3] == 10 and bs[7] == 10
        assert (flag == 0) == valid


def test_validator_catches_a_missing_flag():
    # without the subtraction, a byte below '0' (here 0x00) is not flagged
    dig = ([('add', 0xFF, 0x46), ('id',)], set(range(0x30, 0x3A)))
    ok, msg = swar.lane_validator(8, [dig], 7)
    assert not ok and 'not flagged' in msg


def test_day1_valid_or_x_is_redundant():
    ok, msg = swar.day1_valid_short()
    assert ok, msg


def test_token_classes_need_bit4():
    ok, msg = swar.day6_token_classes(b'\n,-:0123456789')     # ':' has bit 4 set
    assert not ok and 'bit 4' in msg


def test_pruner_finds_the_known_dead_parts():
    assert swar.prune('day1-valid')[1] == [('X',)]
    assert swar.prune('day1-ids')[1] == [('id1',)]
    assert swar.prune('day5-oct')[1] == [('d3',)]
    assert swar.prune('day7-digits8')[1] == []
    assert swar.prune('day4-zero-bytes')[1] == []
    assert not swar._OFF


def test_resolver_finds_the_mask_free_oct():
    assert swar.resolve_oct() == [1, 2, 20, 200]


def test_solve_combo_refuses_non_integer():
    v, _ = fields(['a', 'b'], 8, 9)
    assert swar.solve_combo([v], {'a': 1, 'b': 128}) is None


def test_mechanized_lane_programs_match_the_lean_file():
    """santa swar names Lean theorems for two lane programs: the Lean programs must be santa's terms, the theorems must
    exist, and their statements must hold (sampled here; proved in lean/Santa/LanesSwar.lean)."""
    import random
    import re
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lean = open(os.path.join(root, 'lean', 'Santa', 'LanesSwar.lean')).read()
    for name, (thm, _) in swar.MECHANIZED.items():
        assert f'theorem {thm.split(".")[-1]} ' in lean, thm

    def terms(prog):
        body = re.search(rf'def {prog} : Prog := ⟨\[(.*?)\], (true|false)⟩', lean)
        out = []
        for t in body.group(1).split(', .'):
            w = t.lstrip('.').split()
            out.append({'addm': lambda: ('add', int(w[1], 16), int(w[2], 16)), 'id': lambda: ('id',),
                        'const': lambda: ('const', int(w[1], 16)), 'sub': lambda: ('sub', int(w[1], 16))}[w[0]]())
        return out, body.group(2) == 'true'
    assert terms('zeroBytesProg') == (swar.DAY4_ZB_TERMS, True)
    assert terms('degwProg') == (swar.DAY6_DEGW_TERMS, False)
    rnd = random.Random(1)
    M = (1 << 64) - 1
    for _ in range(2000):
        v = rnd.getrandbits(64) & rnd.choice([M, 0xff00ff00ff00ff00, 0x00ffff0000ffff00, M ^ (0xff << 8 * rnd.randrange(8))])
        zb = (((v & 0x7f7f7f7f7f7f7f7f) + 0x7f7f7f7f7f7f7f7f) | v | 0x7f7f7f7f7f7f7f7f) ^ M
        for i in range(8):
            assert (zb >> (8 * i + 7) & 1) == ((v >> 8 * i & 0xff) == 0)
        W = v | rnd.choice([0, 0xffff << 16 * rnd.randrange(4)])
        f = W ^ M
        t = ((f & 0x7fff7fff7fff7fff) + 0x7fff7fff7fff7fff) | f
        for i in range(4):
            assert (t >> (16 * i + 15) & 1) == ((W >> 16 * i & 0xffff) != 0xffff)
