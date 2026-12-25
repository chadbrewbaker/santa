"""Proposal P5.4: rule-set confluence (santa/confluence.py). AI-assisted (Claude), human review required."""
import pytest

pytest.importorskip('z3')
from santa import confluence, rules  # noqa: E402

OR_ZERO = {'name': 'or-zero', 'lhs': 'p | x', 'rhs': 'p', 'pre': 'x == 0'}


def test_unify_and_commutation():
    a = confluence.parse('x & ~y')
    b = confluence.parse('(p | q) & h')
    sols = confluence.unify(a, b, {})
    assert sols and all(confluence.canon(confluence.subst(a, s)) == confluence.canon(confluence.subst(b, s))
                        for s in sols)
    assert confluence.unify(confluence.parse('x + 1'), confluence.parse('1 + y'), {})       # commuted


def test_stored_rules_have_one_unjoined_pair_that_is_semantically_equal():
    res = confluence.check(rules.load())
    assert all(ok for _, ok, _ in res['terminating'])
    bad = [p for p in res['pairs'] if p['verdict'] == 'NOT joined']
    assert len(bad) == 1 and bad[0]['semantically_equal'] and not res['confluent']
    assert set(bad[0]['rules']) == {'andnot-disjoint', 'or-term-masked-out'}
    assert bad[0]['missing']
    ties = [p for p in res['pairs'] if p['verdict'] == 'tie']
    # ~a & ~b with a = b, and (p | x) & h with both p & h and x & h zero: equal results of equal cost
    assert {p['rules'] for p in ties} == {('andnot-disjoint', 'andnot-disjoint'),
                                          ('or-term-masked-out', 'or-term-masked-out')}


def test_completion_leaves_only_ties():
    res = confluence.check(rules.load() + [OR_ZERO])
    assert res['confluent_up_to_ties'] and not any(p['verdict'] == 'NOT joined' for p in res['pairs'])


def test_a_wrong_rule_is_called_wrong_and_a_growing_rule_is_not_terminating():
    wrong = [{'name': 'and-self', 'lhs': 'x & x', 'rhs': 'x', 'pre': None},
             {'name': 'bad-and', 'lhs': 'x & y', 'rhs': 'y', 'pre': None}]                 # unsound on purpose
    res = confluence.check(wrong)
    assert any(p['verdict'] == 'NOT joined' and not p['semantically_equal'] for p in res['pairs'])
    grow = confluence.check([{'name': 'grow', 'lhs': 'x', 'rhs': 'x | 0', 'pre': None}])
    assert not grow['confluent'] and grow['terminating'][0][1] is False
