# AI-assisted (Claude), human review required.
"""santa/everywidth.py against every value at small widths, and against z3 at large ones."""
import itertools
import json
import random

import pytest

from santa import everywidth as E


CODE = {}


def ev(text, env, W):
    """a Python reading of the rule language at width W, written apart from the machine"""
    M = (1 << W) - 1

    class B:
        def __init__(s, v): s.v = v & M
        def sg(s): return s.v - (1 << W) if s.v >> (W - 1) else s.v
        def __add__(s, o): return B(s.v + g(o))
        __radd__ = __add__
        def __sub__(s, o): return B(s.v - g(o))
        def __rsub__(s, o): return B(g(o) - s.v)
        def __mul__(s, o): return B(s.v * g(o))
        __rmul__ = __mul__
        def __and__(s, o): return B(s.v & g(o))
        def __or__(s, o): return B(s.v | (g(o) & M))
        def __xor__(s, o): return B(s.v ^ (g(o) & M))
        __rand__, __ror__, __rxor__ = __and__, __or__, __xor__
        def __invert__(s): return B(~s.v)
        def __neg__(s): return B(-s.v)
        def __lshift__(s, k): return B(s.v << k)
        def __rshift__(s, k): return B(s.sg() >> k)
        def __eq__(s, o): return s.v == g(o) & M
        def __ne__(s, o): return s.v != g(o) & M
        def __lt__(s, o): return s.sg() < B(g(o)).sg()
        def __le__(s, o): return s.sg() <= B(g(o)).sg()

    def g(x): return x.v if isinstance(x, B) else x
    u = lambda x: g(x) & M
    G = {'LShR': lambda x, k: B(x.v >> k), 'ULT': lambda a, b: u(a) < u(b), 'ULE': lambda a, b: u(a) <= u(b), 'UGT': lambda a, b: u(a) > u(b),
         'UGE': lambda a, b: u(a) >= u(b), 'And': lambda *t: all(t), 'Or': lambda *t: any(t), 'Not': lambda t: not t, 'WIDTH': W}
    r = eval(CODE.setdefault(text, compile(text, 'rule', 'eval')), G, {k: B(v) for k, v in env.items()})
    return r if isinstance(r, bool) else u(r)


def holds(l, r, pre, names, W, env):
    return bool(pre) and not ev(pre, env, W) or ev(l, env, W) == ev(r, env, W)


def brute(l, r, pre, names, W):
    return all(holds(l, r, pre, names, W, dict(zip(names, v))) for v in itertools.product(range(1 << W), repeat=len(names)))


TRUE = [('x + y', '(x ^ y) + 2 * (x & y)', None), ('x - y', '(x ^ y) - ((~x & y) << 1)', None), ('x & -x', 'x & ~(x - 1)', None), ('-x', '~x + 1', None),
        ('LShR(x, 3) << 3', 'x & -8', None), ('(x & y) + LShR(x ^ y, 1)', 'x + LShR(y - x, 1)', 'ULE(x, y)'), ('x - (x & y)', 'x & ~y', None),
        ('x | y', 'x + y', '(x & y) == 0'), ('5 * x + 3 * y', '4 * (x + y) + (x - y)', None)]


@pytest.mark.parametrize('l,r,pre', TRUE)
def test_true_at_every_width(l, r, pre):
    d = E.decide(l, r, pre)
    assert d['from'] == 1 and not d['fails']


def test_a_number_that_is_only_wrong_in_wide_words():
    d = E.decide('x + y', '(x + y) ^ (x & y & (1 << 40))'.replace('(1 << 40)', str(1 << 40)))
    assert d['from'] is None and d['fails'][0] == 41
    W, v = d['example']
    assert W == 41 and not holds('x + y', f'(x + y) ^ (x & y & {1 << 40})', None, 'xy', W, v)


def test_true_only_from_some_width_on():
    d = E.decide('(x >> 2) + (y >> 2)', '((x & -4) >> 2) + ((y & -4) >> 2)')      # up to 2 bits the sign is one of the bits masked out
    assert d['fails'] == [1, 2] and d['from'] == 3
    assert E.say(d, 8).startswith('every width from 3 up') and E.say(d).startswith('FALSE at widths 1, 2; true from 3 up')
    d = E.decide('x & 7', 'x & 15', 'ULT(x, 8)')
    assert d['from'] == 1
    d = E.decide('x & 0', '1', 'x == 3')                                    # false wherever x can be 3
    assert d['from'] is None
    d = E.decide('x + 256', 'x + 512', None)                                # both constants are 0 up to 8 bits
    assert d['fails'][0] == 9 and d['from'] is None
    d = E.decide('LShR(x, 4)', '0 * x', 'ULT(x, 16)')
    assert d['from'] == 1 or d['fails'] == [4]


def random_expr(rnd, depth, names):
    if depth == 0 or rnd.random() < .15:
        return rnd.choice(names) if rnd.random() < .75 else str(rnd.choice([0, 1, 2, 3, 5, 7, 12, -1, -4]))
    a, b = random_expr(rnd, depth - 1, names), random_expr(rnd, depth - 1, names)
    return rnd.choice([lambda: f'({a} + {b})', lambda: f'({a} - {b})', lambda: f'({a} & {b})', lambda: f'({a} | {b})', lambda: f'({a} ^ {b})', lambda: f'(~(x ^ {a}))', lambda: f'(-(x + {a}))',
                       lambda: f'((x + {a}) << {rnd.randrange(3)})', lambda: f'LShR(x ^ {a}, {rnd.randrange(1, 4)})', lambda: f'((y + {a}) >> {rnd.randrange(1, 4)})', lambda: f'({rnd.choice([3, 5, 6, 10])} * (y ^ {a}))',
                       lambda: f'((x - {a}) >> (WIDTH - 1))', lambda: f'LShR(y + {a}, WIDTH - 1)', lambda: f'((x ^ {a}) << (WIDTH - 1))', lambda: f'({a} ^ (1 << (WIDTH - 1)))'])()


@pytest.mark.parametrize('seed', range(4))
def test_against_every_value_at_small_widths(seed):
    """the widths where it fails, exactly: random pairs, half of them made equal in the low bits or under a condition so that both answers occur"""
    rnd, seen = random.Random(seed), {True: 0, False: 0}
    for _ in range(40):
        names = ['x', 'y']
        l, r = random_expr(rnd, 2, names), random_expr(rnd, 2, names)
        k = rnd.randrange(5)
        if k == 0:
            l, r = f'({l}) + ({r})', f'(({l}) ^ ({r})) + 2 * (({l}) & ({r}))'
        elif k == 1:
            l, r = f'({l}) - ({r})', f'({l}) + ~({r}) + 1'
        elif k == 2:
            l, r = f'({l}) & {rnd.choice([1, 3, 4])}', f'({r}) & {rnd.choice([1, 3, 4])}'
        pre = rnd.choice([None, None, 'x == y', 'ULT(x, y)', 'x < y', 'And((x & y) == 0, ULE(y, 5))', 'Or(x == 0, Not(x <= y))', 'UGE(x, 9)', 'x != y'])
        l, r = f'(x ^ x) + {l}', f'(x ^ x) + {r}'
        d = E.decide(l, r, pre, names)
        for W in range(1, 6):
            b = brute(l, r, pre, names, W)
            seen[b] += 1
            assert b == (W not in d['fails']), (l, r, pre, W)
        if d['example']:
            W, v = d['example']
            assert not holds(l, r, pre, names, W, v), (l, r, pre)
    assert min(seen.values()) > 20


def test_against_z3_at_wide_words():
    z3 = pytest.importorskip('z3')
    from santa import rules
    rnd = random.Random(9)
    for _ in range(25):
        l, r = '(x ^ x) + ' + random_expr(rnd, 2, ['x', 'y']), '(x ^ x) + ' + random_expr(rnd, 2, ['x', 'y'])
        if rnd.random() < .5:
            l, r = f'({l}) + ({r})', f'(({l}) | ({r})) + (({l}) & ({r}))'
        d = E.decide(l, r, None, ['x', 'y'])
        for W in (13, 32):
            got = rules.prove({'vars': ['x', 'y'], 'lhs': l, 'rhs': r}, W)[0]
            assert got == 'unknown' or (got == 'proved') == (W not in d['fails']), (l, r, W)


def test_the_shipped_rules_and_the_command(capsys):
    from santa import rules
    assert rules.check(rules.load()) == 0
    out = capsys.readouterr().out
    assert out.count('every width') == len(rules.load())
    assert rules.main(['check']) == 0
    assert rules.main(['prove', '--lhs', 'x + y', '--rhs', '(x | y) + (x & y)']) == 0
    assert 'every width' in capsys.readouterr().out
    assert rules.main(['prove', '--lhs', 'x + y', '--rhs', 'x | y']) == 1
    assert 'x = 1' in capsys.readouterr().out


@pytest.mark.parametrize('l,why', [('x * y', 'product'), ('x << y', 'shift by a variable'), ('x // 3', 'division'), ('LShR(x, 31)', 'guessed bits'), ('x >> (WIDTH - 2)', 'WIDTH')])
def test_what_is_not_covered_says_so(l, why):
    with pytest.raises(E.NotCovered, match=why):
        E.decide(l, 'x', None)


def test_the_rules_santa_explain_uses():
    """every one of them, except where a shift amount is a symbol"""
    pytest.importorskip('z3')
    from santa import explain
    left = []
    for name, _, l, r, pre in explain.LIBRARY:
        try:
            assert E.decide(l, r, pre)['from'] == 1, name
        except E.NotCovered:
            left.append(name)
    assert left == ['shl-add-self', 'shl-shl', 'shr-shr']


def test_the_sign_at_every_width():
    s = '(x >> (WIDTH - 1))'
    assert E.decide(f'(x ^ {s}) - {s}', '-x', 'x < 0')['from'] == 1                       # abs
    assert E.decide('LShR((x & ~y) | (~(x ^ y) & (x - y)), WIDTH - 1)', '1', 'x < y')['from'] == 1
    assert E.decide('x ^ (1 << (WIDTH - 1))', 'x + (1 << (WIDTH - 1))')['from'] == 1
    assert E.decide(f'(x ^ {s}) + {s}', '-x', 'x < 0')['from'] is None


def test_a_rule_with_its_condition_left_out_is_refused():
    lhs, rhs, low = '(x + c) + ((d - x) & m)', '(x + c + m) & ~m', '(m & (m + 1)) == 0'
    assert E.decide(lhs, rhs, f'And({low}, ((c + d) & m) == 0)')['from'] == 1
    assert E.decide(lhs, rhs, low)['from'] is None
    assert E.decide(lhs, rhs, '((c + d) & m) == 0')['from'] is None
