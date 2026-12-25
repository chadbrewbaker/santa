# AI-assisted (Claude), human review required.
"""Tests for santa shuffle and its group-theory core.   python3 -m pytest tests/test_shuffle.py"""
import itertools, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pytest
from santa import groups as G
from santa import shuffle as S


# ---------------------------------------------------------------- Schreier-Sims against brute force

def closure(gens, n):
    ident = tuple(range(n))
    seen, todo = {ident}, [ident]
    while todo:
        c = todo.pop()
        for g in gens:
            e = G.mul(c, g)
            if e not in seen:
                seen.add(e); todo.append(e)
    return seen


@pytest.mark.parametrize('seed', range(40))
def test_schreier_sims_matches_brute_force(seed):
    rng = random.Random(seed)
    n = rng.randint(3, 7)
    gens = []
    for _ in range(rng.randint(1, 3)):
        p = list(range(n))
        if rng.random() < 0.5:                       # often a small cycle, so groups vary in size
            i, j = rng.sample(range(n), 2); p[i], p[j] = p[j], p[i]
        else:
            rng.shuffle(p)
        gens.append(tuple(p))
    full = closure(gens, n)
    bsgs = G.BSGS(gens, n)
    assert bsgs.order() == len(full)
    for p in itertools.permutations(range(n)):
        assert bsgs.contains(p) == (p in full)


def test_known_orders():
    cyc = tuple(list(range(1, 8)) + [0])
    swap = (1, 0) + tuple(range(2, 8))
    assert G.BSGS([cyc, swap], 8).order() == 40320                    # S_8
    assert G.BSGS([cyc], 8).order() == 8                              # C_8
    refl = tuple((-i) % 8 for i in range(8))
    assert G.BSGS([cyc, refl], 8).order() == 16                       # D_8
    assert G.BSGS([], 5).order() == 1


# ---------------------------------------------------------------- index maps against the definitions

def tokens(names, V):
    return [tuple(r * S.STRIDE + j for j in range(V)) for r in range(len(names))]


def op(isa, name):
    return next(o for o in isa.ops if o.name == name)


def test_neon_maps():
    isa = S.neon()
    a, b = tokens('AB', 16)
    assert op(isa, 'ext #15').apply(a, b) == (a[15],) + b[:15]
    assert op(isa, 'zip1.16b').apply(a, b) == tuple(x for i in range(8) for x in (a[i], b[i]))
    assert op(isa, 'uzp2.16b').apply(a, b) == a[1::2] + b[1::2]
    assert op(isa, 'trn1.8h').apply(a, b)[:4] == (a[0], a[1], b[0], b[1])
    assert op(isa, 'rev64.16b').apply(a) == a[7::-1] + a[15:7:-1]
    assert op(isa, 'rev32.8h').apply(a)[:4] == (a[2], a[3], a[0], a[1])


def test_avx512_maps():
    isa = S.avx512()
    a, b = tokens('AB', 64)
    # valignq hi, lo, 7: the low source's last qword, then the high source's first seven
    assert op(isa, 'valignq 7').apply(a, b) == b[56:] + a[:56]
    # vpshldq a, b, 8: in each qword, b's top byte then a's low seven bytes
    assert op(isa, 'vpshldq 8').apply(a, b)[:8] == (b[7],) + a[:7]
    # vpalignr hi, lo, 1: per lane (hi:lo) >> 8
    assert op(isa, 'vpalignr 1').apply(a, b)[:16] == b[1:16] + (a[0],)
    assert op(isa, 'vpunpcklbw').apply(a, b)[:4] == (a[0], b[0], a[1], b[1])
    assert op(isa, 'vpunpckhqdq').apply(a, b)[:16] == a[8:16] + b[8:16]
    assert op(isa, 'vshufi64x2 0x1b').apply(a, b) == a[48:64] + a[32:48] + b[16:32] + b[0:16]
    assert op(isa, 'vpshufd 0x1b').apply(a)[:16] == a[12:16] + a[8:12] + a[4:8] + a[0:4]
    assert op(isa, 'vpslldq 1').apply(a)[:2] == (S.ZERO, a[0])


# ---------------------------------------------------------------- search

def run(isa, preset, **kw):
    names_s, targets, _ = S.PRESETS[preset]
    names = names_s.split(',')
    target = S.parse_target(targets[isa.name], names)
    res, start = S.search(isa, tokens(names, isa.V), target, **kw)
    for steps, final in res.programs:                               # every program replays to the target
        v = S.replay(isa, start, steps, final, target)
        assert all(t is None or v[i] == t for i, t in enumerate(target))
    return res


def test_avx512_prev_byte_is_two_fixed_shuffles():
    """Appendix D, D.6: valignq 7 then vpshldq 8, and no single fixed shuffle does it."""
    res = run(S.avx512(), 'prev-byte', tables=False, max_len=2)
    assert res.length == 2 and res.exhausted == 1
    found = {tuple(o.name for o in [s[0] for s in steps] + [final[0]]) for steps, final in res.programs}
    assert ('valignq 7', 'vpshldq 8') in found


def test_avx512_prev_byte_with_tables_is_one_vpermi2b():
    res = run(S.avx512(), 'prev-byte', max_len=2)
    assert res.length == 1 and any(final[0].name == 'vpermi2b' for _, final in res.programs)


def test_avx512_reverse_needs_more_than_two_fixed_shuffles():
    res = run(S.avx512(), 'reverse', tables=False, max_len=2)
    assert res.length is None and res.exhausted == 2


@pytest.mark.parametrize('seed', range(25))
def test_pruning_never_changes_the_answer(seed):
    """Dropping results that hold no needed byte must not change the shortest length."""
    rng = random.Random(seed)
    isa = S.neon()
    a, b = tokens('AB', 16)
    pool = list(a) + list(b) + [S.ZERO]
    target = [rng.choice(pool) if rng.random() < 0.6 else None for _ in range(16)]
    r1, _ = S.search(isa, [a, b], target, max_len=2, tables=False)
    r2, _ = S.search(isa, [a, b], target, max_len=2, tables=False, prune=False)
    assert (r1.length, r1.exhausted) == (r2.length, r2.exhausted)


def test_parse_target():
    t = S.parse_target('P15 C0..2 _ 0 A3..1 A0..4:2', ['P', 'C', 'A'])
    P, C, A = 0, S.STRIDE, 2 * S.STRIDE
    assert t == [P + 15, C, C + 1, C + 2, None, S.ZERO, A + 3, A + 2, A + 1, A, A + 2, A + 4]


# ---------------------------------------------------------------- group mode

def test_neon_group():
    isa = S.neon()
    rep = S.group_report(isa, list(range(15, -1, -1)))       # byte reverse
    assert rep['order'] == 2048 and rep['contains target'] and rep['distance'] == 2 and rep['diameter'] == 8


def test_avx512_group_has_no_byte_reverse():
    rep = S.group_report(S.avx512(full=False), list(range(63, -1, -1)))
    assert not rep['contains target']


# ---------------------------------------------------------------- several outputs, carried values, blends

def _day2_x7(ctx):
    isa = S.avx512(full=False)
    names = ['P', 'C']
    inputs = [tuple(r * S.STRIDE + j for j in range(64)) for r in range(2)]
    inputs.append(tuple(S.parse_target('P63 P0..62', names)))          # R, carried from the last block
    targets = [S.parse_target('P63 C0..62', names), S.parse_target('C63 C0..62', names)]
    progs, _ = S.search_multi(isa, inputs, targets, max_len=2)
    return min(S.cost(isa, [st[0] for st in p], ctx)['cycles per use, at least (Theorem 4.3)'] for p in progs), progs


def test_day2_x7_blend_keeps_the_floor():
    best, progs = _day2_x7({'p0': 2, 'p5': 1})
    assert best == 2.5
    assert any([st[0].name for st in p] == ['vpermb', 'vpblendmb'] for p in progs)


def test_blend_final_needs_every_byte_from_one_of_two():
    isa = S.avx512(full=False)
    bl = [o for o in isa.ops if o.kind == 'blend'][0]
    a = tuple(range(64))
    b = tuple(1024 + j for j in range(64))
    assert S._table_final(bl, (a, b), [0] + list(range(1025, 1088)), isa) == (0, 1)
    assert S._table_final(bl, (a, b), [1] + list(range(1025, 1088)), isa) is None   # byte 1 at position 0


def test_context_adds_to_the_port_floor():
    isa = S.avx512(full=False)
    vp = [o for o in isa.ops if o.name == 'vpermb'][0]
    assert S.cost(isa, [vp])['cycles per use, at least (Theorem 4.3)'] == 1
    assert S.cost(isa, [vp], {'p5': 2})['cycles per use, at least (Theorem 4.3)'] == 3


def test_day2_block_is_optimal_in_the_component_model():
    best, rows, lb = S.block_floor(S.DAY2_BLOCK)
    assert best[0] == 2.5 == lb
    assert S.floor_certificate(3, 1, 1)[0] == 3


def test_avx512_port0_shuffles_stay_in_their_qword():
    isa = S.avx512(full=True)
    A = tuple(range(64)); B = tuple(1024 + j for j in range(64))
    for op in isa.ops:
        if op.kind == 'fixed' and op.ports.get('p0') and not op.ports.get('p5'):
            out = op.apply(A, B if op.nsrc == 2 else None)
            assert all(t is None or t == S.ZERO or (t % 1024) // 8 == i // 8 for i, t in enumerate(out))


def test_simd_group_isa():
    from santa import shuffle as S
    isa = S.simd()
    names = ['P', 'C']
    ins = [tuple(r * S.STRIDE + j for j in range(32)) for r in range(2)]
    r = S.search(isa, ins, S.parse_target('P31 C0..30', names), max_len=3)[0]
    assert r.length == 3 and r.exhausted == 2
    r = S.search(isa, ins[:1], S.parse_target('A31..0', ['A']), max_len=2)[0]
    assert r.length == 1 and r.programs[0][1][0].name == 'simd_shuffle_xor 31'
