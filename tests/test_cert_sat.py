"""LRAT certificates for bit-vector UNSAT (santa/cert_sat.py, proposal P1). AI-assisted (Claude), human review required.

A false claim is refused, a true one gets a certificate that Lean's kernel accepts with standard axioms only,
and the same certificate with one hint removed is rejected.
"""
import os
import re
import shutil

import pytest

z3 = pytest.importorskip('z3')
from santa import cert_sat, leancert  # noqa: E402

needs_solver = pytest.mark.skipif(cert_sat.solver()[0] is None, reason='no CaDiCaL')
needs_lean = pytest.mark.skipif(shutil.which('lake') is None and not os.path.exists(os.path.expanduser('~/.elan/bin/lake')),
                                reason='no lake')


def andor8():
    x, y = z3.BitVecs('x y', 8)
    return [(x & y) + (x | y) != x + y]


def test_parse_lrat():
    text = '5 -2 0 3 4 0\n5 d 3 0\n6 1 0 5 1 0\n7 0 6 5 2 0\n8 1 0 1 0\n'
    assert cert_sat.parse_lrat(text, 4) == [('rup', 5, [-2], [3, 4]), ('del', 5, [], [3]), ('rup', 6, [1], [5, 1]),
                                            ('empty', 7, [], [6, 5, 2])]
    with pytest.raises(ValueError):
        cert_sat.parse_lrat('5 1 0 -3 4 0\n', 4)


def test_packing_round_trip():
    import random
    rnd = random.Random(1)
    clauses = [[rnd.choice([-1, 1]) * rnd.randint(1, 300) for _ in range(rnd.randint(0, 6))] for _ in range(200)]
    for k in (10, 16):
        ds = [cert_sat.clause_digits(c) for c in clauses]
        assert [cert_sat.unpack(n, k, 8) for n in cert_sat.pack(ds, k)] == ds
    # the Lean example in LratPack.lean: addEmpty 3 [1, 2] in base 4 is 158
    assert cert_sat.pack([cert_sat.step_digits(('empty', 3, [], [1, 2]))], 2) == [158]


def test_dimacs_header_counts_every_variable():
    text, nv, clauses = cert_sat.to_dimacs(andor8())
    assert nv >= max(abs(i) for c in clauses for i in c)
    assert text.splitlines()[0] == f'p cnf {nv} {len(clauses)}'


def test_constants_true_and_false_are_handled():
    # newer z3's Goal.dimacs() wrote Not(True) as `-1 0` with only `c 1 true` saying what variable 1 is, which made
    # the CNF satisfiable; reading the goal's formulas, Not(True) is the empty clause
    x = z3.BitVec('x', 64)
    _, _, clauses = cert_sat.to_dimacs([(x + x) ^ (x << 1) != x - x])
    assert [] in clauses


@needs_solver
def test_false_claim_refused(tmp_path):
    x = z3.BitVec('x', 8)
    r = cert_sat.certify([x * 2 != x + 1], 'bad', 'x*2 = x+1', str(tmp_path))
    assert not r['ok'] and 'satisfiable' in r['why']


@needs_solver
def test_clause_cap(tmp_path):
    r = cert_sat.certify(andor8(), 'capped', 'cap', str(tmp_path), max_clauses=10)
    assert not r['ok'] and 'cap' in r['why']


@needs_solver
def test_proof_size_cap(tmp_path):
    r = cert_sat.certify(andor8(), 'big', 'cap', str(tmp_path), max_kernel=100)
    assert not r['ok'] and 'keeps its current label' in r['why']
    assert (tmp_path / 'big.cnf').exists() and (tmp_path / 'big.lrat').exists()


@needs_solver
@needs_lean
def test_certificate_checks_and_tampering_fails(tmp_path):
    r = cert_sat.certify(andor8(), 'andor8', '(x & y) + (x | y) = x + y, 8 bits', str(tmp_path / 'good'))
    assert r['ok'] and r['clauses'] > 100
    ok, out = leancert.check(r['path'])
    assert ok, out
    assert 'ofReduceBool' not in out and 'sorryAx' not in out
    # remove one hint from the first RUP step that has two or more, pack it again, and check a copy
    main = r['path']
    data = os.path.join(os.path.dirname(main), 'SantaCerts', r['name'], 'Data.lean')
    target = data if os.path.exists(data) else main
    src = open(target).read()
    k, fuel = map(int, re.search(r'Santa\.LratPack\.cnf (\d+) (\d+) clauses', src).groups())
    for m in re.finditer(r'def p\d+ : List Nat := \[([^\]]*)\]', src):
        nums = [int(x) for x in m.group(1).split(',')]
        for j, n in enumerate(nums):
            d = cert_sat.unpack(n, k, fuel)
            if d[0] == 1 and len(d) - 3 - (d[2] - 1) >= 2:
                nums[j] = cert_sat.pack([d[:-1]], k)[0]
                break
        else:
            continue
        break
    else:
        pytest.fail('no RUP step with two hints')
    bad = src[:m.start(1)] + ', '.join(map(str, nums)) + src[m.end(1):]
    shutil.copytree(os.path.dirname(main), tmp_path / 'bad')
    p = tmp_path / 'bad' / os.path.relpath(target, os.path.dirname(main))
    p.write_text(bad)
    p = tmp_path / 'bad' / os.path.basename(main)
    ok, out = leancert.check(str(p))
    assert not ok


def test_lean_bitvec_statements():
    x, y = z3.BitVecs('x y', 8)
    assert cert_sat.lean_bitvec([x * 3 != x + x + x]) == '∀ (x : BitVec 8), ¬ (((x * (3#8)) ≠ ((x + x) + x)))'
    s = cert_sat.lean_bitvec([z3.Extract(3, 0, x) == z3.Extract(3, 0, z3.LShR(y, 2)), z3.ULT(x, y)])
    assert "BitVec.extractLsb' 0 4 x" in s and '(x < y)' in s
    w = z3.BitVec('w', 32)
    assert cert_sat.lean_bitvec([w != w]) is None              # 32 input bits: over the exhaustive bound
    a, b = z3.BitVecs('a b', 16)
    assert cert_sat.lean_bitvec([a != b]) is None              # 32 in all


@needs_lean
def test_spec_checked_and_false_spec_rejected(tmp_path):
    x = z3.BitVec('x', 8)
    st = cert_sat.lean_bitvec([x * 3 != x + x + x])
    good = leancert.write(str(tmp_path), 'mul3_spec', cert_sat.spec_text('mul3_spec', st, 'x*3 = x+x+x'))
    ok, out = leancert.check(good)
    assert ok, out
    bad_st = st.replace('(3#8)', '(5#8)')                       # x*5 = x+x+x is false
    bad = leancert.write(str(tmp_path), 'mul5_spec', cert_sat.spec_text('mul5_spec', bad_st, 'false'))
    ok, out = leancert.check(bad)
    assert not ok
