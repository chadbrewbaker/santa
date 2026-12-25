# AI-assisted (Claude), human review required.
"""Claims that were false until the review of 2026-12-21, and brute-force checks of the engines that made them."""
import itertools
import os
import random
import shutil

import pytest

from santa import accept

z3 = pytest.importorskip('z3')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
needs_wabt = pytest.mark.skipif(not (shutil.which('wasm2wat') and shutil.which('wat2wasm')), reason='needs wabt')
needs_cc = pytest.mark.skipif(not shutil.which('cc'), reason='needs cc')

# (name, signature, body of the reference, body of a version that is NOT the same function, how the proof says so)
UNEQUAL = [
    ('writes a byte the other leaves alone', 'void f(const uint8_t *in, uint8_t *out)', 'out[0] = in[0];', 'out[0] = in[0]; out[1] = 0;', 'out[1]'),
    ('writes past the buffer', 'void f(const uint8_t *in, uint8_t *out)', 'out[0] = in[0];', 'out[0] = in[0]; out[20] = 7;', 'outside the 16-byte buffer'),
    ('reads past the buffer', 'int f(const uint8_t *in)', 'return in[0];', 'return in[0] + in[17];', 'reads past the end'),
]


def pair(tmp_path, sig, a, b):
    out = []
    for n, body in (('a', a), ('b', b)):
        p = tmp_path / f'{n}.c'
        p.write_text(f'#include <stdint.h>\n{sig} {{ {body} }}\n')
        out.append(str(p))
    return out


def brute(expr, ranges):
    """(every subexpression fits in W signed / unsigned bits is judged by the caller) values of every node over all inputs"""
    import ast
    nodes = [ast.unparse(n) for n in ast.walk(ast.parse(expr, mode='eval').body) if isinstance(n, ast.BinOp)]
    code = [compile(n, 'e', 'eval') for n in nodes]
    lo = hi = 0
    for vals in itertools.product(*[range(a, b + 1) for a, b in ranges.values()]):
        env = dict(zip(ranges, vals))
        for c in code:
            v = eval(c, {}, env)
            lo, hi = min(lo, v), max(hi, v)
    return lo, hi


def test_nothing_shorter_knows_long_shifts():
    from santa import explain as X
    two = X.parse('(x << 5) << 4')                            # x << 9 is shorter
    assert X.nothing_shorter(two, two, None)[0] == 'cannot tell'
    s = X.parse('(x << 3) + x')                               # and this still holds at every width
    v, text = X.nothing_shorter(s, s, None)
    assert v == 'proved' and 'every wider width' in text
    from santa import synth
    assert synth.transfers(['shli', 'add']) == (False, ['shli']) and synth.transfers(['shli', 'zero', 'add'])[0]


def test_nothing_shorter_with_a_condition_uses_inputs_that_meet_it_wide():
    from santa import explain as X
    seen = []
    from santa import synth
    real = synth.cegis
    try:
        synth.cegis = lambda spec, *a, **k: (seen.append(list(spec['domain']())), real(spec, *a, **k))[1]
        e = X.parse('(x ^ y) + (x & y)')
        X.nothing_shorter(e, e, 'x + y < 16', timeout_s=20)
    finally:
        synth.cegis = real
    assert seen and all(x + y < 16 for x, y in seen[0])         # 200 + 72 wraps to 16 at 8 bits, never at 32


def test_sequential_test_keeps_its_error_rate():
    rng = random.Random(5)
    wrong = 0
    for _ in range(3000):
        b, a = ([100 * rng.lognormvariate(0, .05) for _ in range(60)] for _ in range(2))
        wrong += accept.sprt(b, a, min_gain=0)['verdict'] in ('ACCEPT', 'REJECT')
    assert wrong / 3000 < 0.06                                  # 8.6% before; the nominal level is 5%
