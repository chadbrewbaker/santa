"""santa accept: pairs_needed against a brute-force scan, and fast where the scan was slow. AI-assisted
(Claude), human review required."""
import time

from santa import accept


def brute(wins, n, alpha, cap):
    if n == 0 or 2 * wins == n:
        return None
    for m in range(1, cap + 1):
        if accept.sign_p(-(-m * max(wins, n - wins) // n), m) < alpha:
            return m
    return None


def test_matches_brute_force():
    for n in range(1, 21):
        for w in range(n + 1):
            for a in (0.05, 0.025):
                assert accept.pairs_needed(w, n, a, cap=500) == brute(w, n, a, 500), (w, n, a)


def test_near_half_is_fast():
    t = time.time()
    assert accept.pairs_needed(14, 25) == 259          # job 4103's log: the old scan took minutes
    assert time.time() - t < 10
