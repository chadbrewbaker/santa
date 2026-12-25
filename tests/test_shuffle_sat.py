"""Proposal P6: shortest shuffle programs by SAT (santa/shuffle_sat.py). AI-assisted (Claude), human review required."""
import pytest

from santa import cert_sat, shuffle as S, shuffle_sat as Q

pytestmark = pytest.mark.skipif(cert_sat.solver()[0] != 'native', reason='needs a native CaDiCaL')


def setup(isa, names, text):
    target = S.parse_target(text, names)
    return [tuple(r * S.STRIDE + j for j in range(isa.V)) for r in range(len(names))], target


def test_agrees_with_breadth_first_search_on_the_presets():
    assert all(ok for *_, ok in Q.agree(log=None))


def test_random_neon_targets_agree_with_breadth_first_search():
    import random
    rnd = random.Random(3)
    isa = S.neon()
    fixed = [op for op in isa.ops if op.kind == 'fixed']
    inputs = [tuple(r * S.STRIDE + j for j in range(16)) for r in range(2)]
    for _ in range(12):
        # a target some random program of 1 to 3 shuffles makes, so the shortest length is at most 3
        vals = list(inputs)
        for _ in range(rnd.randint(1, 3)):
            op = rnd.choice(fixed)
            vals.append(op.apply(rnd.choice(vals), rnd.choice(vals)))
        target = list(vals[-1])
        res, _ = S.search(isa, inputs, target, max_len=3, tables=False)
        sat_len = next(L for L in range(1, 4) if Q.solve(isa, inputs, target, L)['sat'])
        assert res.length == sat_len


def test_a_found_program_replays_and_new_results_past_the_search_limit():
    isa = S.neon()
    # the 4x4 byte transpose of one register: none of length 3 or less (search agrees), one of length 4 (new)
    inputs, target = setup(isa, ['A'], 'A0 A4 A8 A12 A1 A5 A9 A13 A2 A6 A10 A14 A3 A7 A11 A15')
    assert S.search(isa, inputs, target, max_len=3, tables=False)[0].length is None
    assert not any(Q.solve(isa, inputs, target, L)['sat'] for L in (1, 2, 3))
    r = Q.solve(isa, inputs, target, 4)
    assert r['sat'] and Q.meets(Q.replay(isa, inputs, r['program']), target) and len(r['program']) == 4


def test_core_target_is_a_sound_weakening():
    isa = S.neon()
    inputs, target = setup(isa, ['A'], ' '.join(f'A{(3 * i) % 16}' for i in range(16)))
    core = Q.core_target(isa, inputs, target, 2)
    assert sum(t is not None for t in core) < 16
    assert all(c is None or c == t for c, t in zip(core, target))
    assert all(Q.unsat(isa, inputs, core, L) for L in (1, 2))


def test_python_lrat_check_accepts_and_rejects():
    isa = S.neon()
    inputs, target = setup(isa, ['A'], ' '.join(f'A{(3 * i) % 16}' for i in range(16)))
    c, _ = Q.encode(isa, inputs, target, 2)
    lrat = cert_sat.run_cadical(c.dimacs())
    acts = cert_sat.trim(cert_sat.parse_lrat(lrat, len(c.clauses)), len(c.clauses))
    assert cert_sat.check_lrat(c.clauses, acts)[0]
    j = next(i for i, a in enumerate(acts) if a[0] == 'rup' and len(a[3]) >= 2)
    bad = acts[:j] + [(acts[j][0], acts[j][1], acts[j][2], acts[j][3][:-1])] + acts[j + 1:]
    assert not cert_sat.check_lrat(c.clauses, bad)[0]
