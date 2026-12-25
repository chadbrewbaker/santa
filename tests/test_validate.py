# AI-assisted (Claude), human review required.
import pytest

pytest.importorskip('z3')
import z3  # noqa: E402

from santa import validate as Vd  # noqa: E402

BLOCK = [(1, 'add   x2, x0, x0, lsl #2'), (2, 'add   w2, w2, #3'), (3, 'and   x3, x1, #0xff'),
         (4, 'lsr   x4, x1, #8'), (5, 'and   x4, x4, #0xff'), (6, 'orr   x3, x4, x3, lsl #8')]


def test_a_correct_block_is_verified():
    spec = {'outs': ('x2', 'x3'), 'model': lambda e: [(e['x0'] * 5 + 3) & 0xffffffff,
                                                      (e['x1'] & 0xff) << 8 | z3.LShR(e['x1'], 8) & 0xff]}
    ok, msg = Vd.validate(BLOCK, spec)
    assert ok and msg.startswith('verified by Z3')


def test_a_wrong_model_gets_a_counterexample():
    ok, msg = Vd.validate(BLOCK, {'outs': ('x2',), 'model': lambda e: [e['x0'] * 5 + 3]})
    assert not ok and msg.startswith('counterexample') and 'x0 = ' in msg


def test_a_precondition_can_make_it_hold():
    spec = {'outs': ('x2',), 'model': lambda e: [e['x0'] * 5 + 3], 'pre': lambda e: z3.ULT(e['x0'], 1000)}
    assert Vd.validate(BLOCK, spec)[0]


def test_an_unwritten_register_is_reported():
    ok, msg = Vd.validate(BLOCK, {'outs': ('x9',), 'model': lambda e: [e['x0']]})
    assert not ok and 'not written' in msg
