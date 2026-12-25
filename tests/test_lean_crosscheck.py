"""AI-assisted (Claude), human review required. The Python tools agree with the Lean statements about them (lean/Santa/SignTest.lean, FpExact.lean)."""
from santa import accept, fpexact


def test_sign_test_matches_lean():
    # SignTest.nine_of_nine, seven_of_nine: p = 2/512 and 92/512
    assert accept.sign_p(9, 9) * 512 == 2 and accept.sign_p(7, 9) * 512 == 92
    # SignTest.leastPairs_five_percent, leastPairs_one_percent
    assert accept.least_pairs(0.05) == 6 and accept.least_pairs(0.01) == 8
    # SignTest.too_few_pairs: with 5 pairs or fewer nothing is below 0.05
    assert all(accept.sign_p(w, n) >= 0.05 for n in range(6) for w in range(n + 1))


def test_fpexact_checks_both_ends_as_lean_checkEnds():
    # FpExact.checkEnds checks f(lo n) = n and f(lo(n + 1) - 1) = n; the C loop does the same: a formula wrong
    # only at an interval's last point is caught
    r = fpexact.run('(q == 9 ? 3 : (uint64_t)((sqrt((double)(8 * q + 1)) + 1.0) * 0.5))', '(n - 1) * n / 2', 1, 10, beyond=0)
    assert r['failures'] == 1 and r['first'] == (4, 9, 3)
