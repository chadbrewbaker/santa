# AI-assisted (Claude), human review required.
import shutil

import pytest

from santa import fpexact as X

pytestmark = pytest.mark.skipif(not (shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')),
                                reason='no C compiler')


def test_a_wrong_formula_is_caught():
    # single precision: 8q + 1 is not exact past 2^24, so the step goes wrong well below 2^40
    r = X.run('(uint64_t)((sqrtf((float)(8 * q + 1)) + 1.0f) * 0.5f)', '(n - 1) * n / 2', 1, 40, beyond=0)
    assert r['failures'] > 0
    n, q, f = r['first']
    assert f != n and (n - 1) * n // 2 <= q < n * (n + 1) // 2


def test_monotone_lint():
    assert X.monotone_lint('(uint64_t)((sqrt((double)(8 * q + 1)) + 1.0) * 0.5)')[0]
    assert X.monotone_lint('(uint64_t)fma(sqrt((double)q), 0.5, 1e-3)')[0]
    assert not X.monotone_lint('(uint64_t)(100 - sqrt((double)q))')[0]          # subtraction
    assert not X.monotone_lint('(uint64_t)(1.0 / sqrt((double)q))')[0]          # division by q
    assert not X.monotone_lint('(uint64_t)sin((double)q)')[0]                   # unknown function
