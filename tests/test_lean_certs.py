"""santa pack --lean and santa magic --lean (proposal P4): every certificate builds with the standard axioms only,
and changing a certified constant breaks it. AI-assisted (Claude), human review required."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from santa import leancert, numth  # noqa: E402

pytestmark = pytest.mark.skipif(leancert.lake() is None, reason='lake (Lean) not installed')


def built(tmp_path, cert):
    name, text = cert
    return leancert.check(leancert.write(str(tmp_path), name, text))


def tamper(cert, old, new):
    name, text = cert
    i = text.index('theorem cert')
    j = text.index(old, i)
    return name, text[:j] + new + text[j + len(old):]


PACKS = [([(0, 9), (8, 9)], [10, 1]), ([(0, 99), (16, 99)], [100, 1]), ([(0, 3), (2, 3), (4, 3)], [1, 4, 16])]


@pytest.mark.parametrize('fields,weights', PACKS)
def test_pack_certificates_build_and_tampering_breaks_them(tmp_path, fields, weights):
    t = max(1, sum(c * D for c, (_, D) in zip(weights, fields)).bit_length())
    for s in range(0, 40):
        sols = numth.pack_enumerate(fields, weights, s, t)
        if sols:
            break
    M = sols[0]
    cert = leancert.pack_lean(M, fields, weights, s, t)
    ok, out = built(tmp_path, cert)
    assert ok, out
    ok, _ = built(tmp_path / 'm', tamper(cert, f'{M} * (', f'{M + 1} * ('))
    assert not ok
    ok, _ = built(tmp_path / 'c', tamper(cert, f'{weights[0]} * d0', f'{weights[0] + 1} * d0'))
    assert not ok


def test_pack_refuses_a_multiplier_that_fails():
    assert leancert.pack_lean(2562, [(0, 9), (8, 9)], [10, 1], 8, 7) is None


@pytest.mark.parametrize('a,b,N,m,s', [(1, 10, 16383, 6554, 16), (3, 5, 1000, 1229, 11),
                                         (1, 2, 50, 2089, 12)])           # the last needs the exhaustive form
def test_magic_certificates_build_and_tampering_breaks_them(tmp_path, a, b, N, m, s):
    assert numth.magic_check(m, a, b, N, s)
    cert = leancert.magic_lean(a, b, N, m, s)
    assert ('magic_all' in cert[1]) == (N * (m * b - a * (1 << s)) >= 1 << s)
    ok, out = built(tmp_path, cert)
    assert ok, out
    ok, _ = built(tmp_path / 'x', tamper(cert, f'x ≤ {N}', f'x ≤ {N + 7000}'))
    assert not ok


def test_check_refuses_sorry_and_native_decide(tmp_path):
    name, text = leancert.magic_lean(1, 10, 16383, 6554, 16)
    assert not built(tmp_path, (name, text.replace('(by decide) (by decide) (by decide)', 'sorry sorry sorry')))[0]
    assert not built(tmp_path / 'n', (name, text.replace('(by decide)', '(by native_decide)')))[0]
