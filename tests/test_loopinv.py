"""Proposal P5.1: known-bits and interval loop invariants (santa/loopinv.py). AI-assisted (Claude), human review
required."""
import ast
import glob
import os
import random
import shutil

import pytest

z3 = pytest.importorskip('z3')
from santa import loopinv  # noqa: E402
from santa.tnum import Tnum  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_concrete(prog, env, n):
    w = prog['w']
    mask = (1 << w) - 1
    ops = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.BitAnd: lambda a, b: a & b,
           ast.BitOr: lambda a, b: a | b, ast.BitXor: lambda a, b: a ^ b, ast.LShift: lambda a, b: a << b,
           ast.RShift: lambda a, b: a >> b, ast.Mult: lambda a, b: a * b}

    def ev(e, env):
        if isinstance(e, ast.Constant):
            return e.value & mask
        if isinstance(e, ast.Name):
            return env[e.id]
        if isinstance(e, ast.UnaryOp):
            return ~ev(e.operand, env) & mask
        return ops[type(e.op)](ev(e.left, env), ev(e.right, env)) & mask
    for _ in range(n):
        for v, e in prog['body']:
            env[v] = ev(e, env)
        yield dict(env)


def test_known_bits_need_no_widening_and_intervals_widen_to_masks():
    prog = loopinv.parse('width 16\ninit i = 0\nbody\n  i = (i + 4) & 0x00fc\n')
    inv, rounds = loopinv.fixpoint(prog)
    t, i = inv['i']
    assert repr(t) == 'Tnum(00000000xxxxxx00)' and (i.lo, i.hi) == (0, 0xfc)

