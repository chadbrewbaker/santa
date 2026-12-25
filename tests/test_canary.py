# AI-assisted (Claude), human review required.
"""santa canary: every quick answer against z3, on random questions small enough for z3 to settle at once."""
import collections
import random

import pytest

z3 = pytest.importorskip('z3')
from santa import canary  # noqa: E402


def test_equalities_that_need_few_inputs():
    x, y, z = z3.BitVecs('x y z', 64)
    for a, b, most in ((100 * x + 100 * y, ((x + y) * 25) << 2, 200), ((x + y) * (x - y), x * x - y * y, 20000), ((x & y) + (x | y), x + y, 400),
                       ((x * x & y * z) + (x * x | y * z), x * x + y * z, 400),                           # products become fresh variables
                       (x ^ z3.LShR(x, 7) ^ (x << 9), (x << 9) ^ (z3.LShR(x, 7) ^ x), 400)):
        kind, n = canary.quick([a != b])
        assert kind == 'unsat' and n < most
        assert canary.quick([a + (z & 1) * z3.If(z == 77, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64)) != b])[0] != 'unsat'


def test_the_solver_that_tries_the_quick_steps():
    w = z3.BitVec('w', 64)
    lane = lambda i: z3.ZeroExt(56, z3.Extract(8 * i + 7, 8 * i, w)) - 48
    slow = sum((lane(i) * 10 ** (7 - i) for i in range(8)), z3.BitVecVal(0, 64))
    d = w - 0x3030303030303030
    d = (d * 10 + z3.LShR(d, 8)) & 0x00ff00ff00ff00ff
    d = (d * 100 + z3.LShR(d, 16)) & 0x0000ffff0000ffff
    for add, want in ((0, z3.unsat), (z3.If(w == 0x3132333435363738, z3.BitVecVal(1, 64), z3.BitVecVal(0, 64)), z3.sat)):
        s = canary.Solver()
        s.set('timeout', 20000)
        s.add(*[z3.ULE(lane(i), 9) for i in range(8)])
        s.add(slow + add != (d * 10000 + z3.LShR(d, 32)) & 0xffffffff)
        assert s.check() == want
        assert want == z3.sat and s.model()[w].as_long() == 0x3132333435363738 or s.how.endswith('inputs decide')

