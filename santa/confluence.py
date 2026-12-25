"""santa rules --confluence: does the order the rules are applied in matter? (proposal P5.4)

Every rule in the rules file is proved sound (`santa rules check`), so any order gives a correct result; confluence
asks whether it gives the *same* result, so the output of `santa rules apply` does not depend on the order.

* Termination: every rule must make its term strictly cheaper: (operators, nodes) compared lexicographically. Then
  no rewriting sequence is infinite (a well-founded order).
* Critical pairs: wherever one rule's left side unifies with a non-variable subterm of another's (or its own, at a
  different position), commuted operands of & | ^ + * included, the overlap term rewrites two ways. Each pair carries
  the conjunction of both rules' preconditions; a pair whose condition is unsatisfiable (z3, 64 bits) never arises.
* Joining: both results are rewritten to normal form, a rule applying only where z3 proves its precondition from the
  pair's condition; joined when the normal forms are equal modulo the order of commutative operands.

Joined pairs and termination give confluence by Newman's lemma (zoo ct-newman), for conditional rules in the sense
that the conditions are carried along. An unjoined pair is reported with its condition, a z3 check that the two
results are equal there (so a rule is missing, not wrong), and the rule that would join it, oriented by the cost:
one step of Knuth-Bendix completion. A pair whose results are equal there and of equal cost is a tie: no rule can
orient it, and only the choice between two equal terms depends on the order ("confluent up to ties"). AI-assisted (Claude), human review required.
"""
import ast
import itertools

COMM = {'and', 'or', 'xor', 'add', 'mul'}
BIN = {ast.BitAnd: 'and', ast.BitOr: 'or', ast.BitXor: 'xor', ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul',
       ast.LShift: 'shl', ast.RShift: 'ashr'}
CALL = {'LShR': 'lshr', 'UDiv': 'udiv', 'URem': 'urem'}


# ---------------------------------------------------------------- terms

def parse(text):
    """a rule's Python text as a term: ('?', name) for a variable, ('#', n) for a number, (op, args...)"""
    def go(n):
        if isinstance(n, ast.Name):
            return ('?', n.id)
        if isinstance(n, ast.Constant):
            return ('#', n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in BIN:
            return (BIN[type(n.op)], go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Invert):
            return ('not', go(n.operand))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return ('neg', go(n.operand))
        if isinstance(n, ast.Call) and getattr(n.func, 'id', None) in CALL:
            return (CALL[n.func.id],) + tuple(go(a) for a in n.args)
        raise ValueError(f'not a term: {ast.unparse(n)}')
    return go(ast.parse(text, mode='eval').body)


def show(t):
    if t[0] == '?':
        return t[1]
    if t[0] == '#':
        return str(t[1])
    sym = {'and': '&', 'or': '|', 'xor': '^', 'add': '+', 'sub': '-', 'mul': '*', 'shl': '<<', 'ashr': '>>'}
    if t[0] in sym:
        return f'({show(t[1])} {sym[t[0]]} {show(t[2])})'
    if t[0] == 'not':
        return f'~{show(t[1])}'
    if t[0] == 'neg':
        return f'-{show(t[1])}'
    return f'{ {"lshr": "LShR", "udiv": "UDiv", "urem": "URem"}[t[0]] }({", ".join(show(a) for a in t[1:])})'


def cost(t):
    if t[0] in ('?', '#'):
        return (0, 1)
    ops, nodes = 1, 1
    for a in t[1:]:
        o, n = cost(a)
        ops, nodes = ops + o, nodes + n
    return ops, nodes


def variables(t, out=None):
    out = set() if out is None else out
    if t[0] == '?':
        out.add(t[1])
    elif t[0] != '#':
        for a in t[1:]:
            variables(a, out)
    return out


def rename(t, suffix):
    if t[0] == '?':
        return ('?', t[1] + suffix)
    if t[0] == '#':
        return t
    return (t[0],) + tuple(rename(a, suffix) for a in t[1:])


def subst(t, s):
    if t[0] == '?':
        return subst(s[t[1]], s) if t[1] in s else t
    if t[0] == '#':
        return t
    return (t[0],) + tuple(subst(a, s) for a in t[1:])


def occurs(v, t, s):
    t = subst(t, s)
    return t == ('?', v) or (t[0] not in ('?', '#') and any(occurs(v, a, s) for a in t[1:]))


def unify(a, b, s):
    """most general unifiers of a and b extending s, commuted operands included: a list"""
    a, b = subst(a, s), subst(b, s)
    if a == b:
        return [s]
    if a[0] == '?':
        return [] if occurs(a[1], b, s) else [{**s, a[1]: b}]
    if b[0] == '?':
        return unify(b, a, s)
    if a[0] == '#' or b[0] == '#' or a[0] != b[0] or len(a) != len(b):
        return []
    orders = [b[1:]] + ([b[1:][::-1]] if a[0] in COMM else [])
    out = []
    for args in orders:
        sols = [s]
        for x, y in zip(a[1:], args):
            sols = [s3 for s2 in sols for s3 in unify(x, y, s2)]
        out += sols
    return out


def positions(t, path=()):
    if t[0] in ('?', '#'):
        return
    yield path, t
    for i, a in enumerate(t[1:], 1):
        yield from positions(a, path + (i,))


def replace(t, path, new):
    if not path:
        return new
    i = path[0]
    return t[:i] + (replace(t[i], path[1:], new),) + t[i + 1:]


def canon(t):
    """commutative operands in a fixed order, so that equal-up-to-commutation terms compare equal"""
    if t[0] in ('?', '#'):
        return t
    args = tuple(canon(a) for a in t[1:])
    if t[0] in COMM:
        args = tuple(sorted(args, key=repr))
    return (t[0],) + args


# ---------------------------------------------------------------- z3

def to_z3(t, W=64):
    import z3
    if t[0] == '?':
        return z3.BitVec(t[1], W)
    if t[0] == '#':
        return z3.BitVecVal(t[1], W)
    a = [to_z3(x, W) for x in t[1:]]
    return {'and': lambda: a[0] & a[1], 'or': lambda: a[0] | a[1], 'xor': lambda: a[0] ^ a[1],
            'add': lambda: a[0] + a[1], 'sub': lambda: a[0] - a[1], 'mul': lambda: a[0] * a[1],
            'shl': lambda: a[0] << a[1], 'ashr': lambda: a[0] >> a[1], 'not': lambda: ~a[0], 'neg': lambda: -a[0],
            'lshr': lambda: z3.LShR(a[0], a[1]), 'udiv': lambda: z3.UDiv(a[0], a[1]),
            'urem': lambda: z3.URem(a[0], a[1])}[t[0]]()


def pre_z3(rule, s, W=64):
    """the rule's precondition with its variables bound by the substitution s"""
    import z3
    if not rule.get('pre'):
        return z3.BoolVal(True)
    env = {v: to_z3(subst(('?', v + rule['_sfx']), s), W) for v in rule['_vars']}
    env.update({'LShR': z3.LShR, 'ULT': z3.ULT, 'ULE': z3.ULE, 'UGT': z3.UGT, 'UGE': z3.UGE, 'And': z3.And,
                'Or': z3.Or, 'Not': z3.Not, 'UDiv': z3.UDiv, 'URem': z3.URem})
    return eval(rule['pre'], {'__builtins__': {}}, env)


def valid(hyp, goal, timeout_ms=20000):
    import z3
    from . import canary
    sv = canary.Solver()
    sv.set('timeout', timeout_ms)
    sv.add(hyp, z3.Not(goal))
    return sv.check() == z3.unsat


def satisfiable(c, timeout_ms=20000):
    import z3
    sv = z3.Solver()
    sv.set('timeout', timeout_ms)
    sv.add(c)
    return sv.check() != z3.unsat


# ---------------------------------------------------------------- rewriting under a condition

def prepare(rules):
    out = []
    for i, r in enumerate(rules):
        try:
            lhs, rhs = parse(r['lhs']), parse(r['rhs'])
        except (ValueError, SyntaxError) as e:
            out.append(dict(r, _skip=str(e)))
            continue
        out.append(dict(r, _lhs=lhs, _rhs=rhs, _vars=sorted(variables(lhs) | variables(rhs)), _sfx=''))
    return out


def rewrite_once(t, rules, cond):
    """one rewrite step somewhere in t (outermost first) whose precondition z3 proves from cond, or None"""
    for path, sub in positions(t):
        for k, r in enumerate(rules):
            if '_skip' in r:
                continue
            sfx = f'_{k}r'
            rr = dict(r, _sfx=sfx)
            lhs, rhs = rename(r['_lhs'], sfx), rename(r['_rhs'], sfx)
            for s in match(lhs, sub):
                if valid(cond, pre_z3(rr, s)):
                    return replace(t, path, subst(rhs, s)), r['name']
    return None


def match(pat, t, s=None):
    """one-way matching (the pattern's variables only), commuted operands included"""
    s = {} if s is None else s
    if pat[0] == '?':
        if pat[1] in s:
            return [s] if canon(s[pat[1]]) == canon(t) else []
        return [{**s, pat[1]: t}]
    if pat[0] == '#' or t[0] in ('?', '#'):
        return [s] if pat == t else []
    if pat[0] != t[0] or len(pat) != len(t):
        return []
    orders = [t[1:]] + ([t[1:][::-1]] if pat[0] in COMM else [])
    out = []
    for args in orders:
        sols = [s]
        for x, y in zip(pat[1:], args):
            sols = [s3 for s2 in sols for s3 in match(x, y, s2)]
        out += sols
    return out


def normal_form(t, rules, cond, limit=50):
    steps = []
    for _ in range(limit):
        r = rewrite_once(t, rules, cond)
        if r is None:
            return t, steps
        t, name = r
        steps.append(name)
    return t, steps + ['(step limit)']


def _plain(t):
    """variable names without the _1 / _2 renaming suffix, to recognise one overlap found from both sides"""
    if t[0] == '?':
        return ('?', t[1].rsplit('_', 1)[0])
    if t[0] == '#':
        return t
    return (t[0],) + tuple(_plain(a) for a in t[1:])


# ---------------------------------------------------------------- the check

def check(rules_raw, log=print):
    """{'terminating': [(rule, ok, costs)], 'pairs': [...], 'confluent': bool}"""
    import z3
    rules = prepare(rules_raw)
    term = []
    for r in rules:
        if '_skip' in r:
            term.append((r['name'], None, r['_skip']))
            continue
        cl, cr = cost(r['_lhs']), cost(r['_rhs'])
        term.append((r['name'], cr < cl, f'{cl} -> {cr}'))
    pairs = []
    seen = set()                                          # an overlap found from both sides is one pair
    live = [r for r in rules if '_skip' not in r]
    for (i, r1), (j, r2) in itertools.product(enumerate(live), repeat=2):
        l1, rhs1 = rename(r1['_lhs'], '_1'), rename(r1['_rhs'], '_1')
        l2, rhs2 = rename(r2['_lhs'], '_2'), rename(r2['_rhs'], '_2')
        for path, sub in positions(l1):
            # a rule overlapping itself at the root is a real pair once operands may be commuted (x & y -> y
            # read as y & x gives x); the identical overlap joins at once
            for s in unify(sub, l2, {}):
                over = subst(l1, s)
                t1 = subst(rhs1, s)
                t2 = subst(replace(l1, path, rhs2), s)
                key = (frozenset((r1['name'], r2['name'])), repr(canon(_plain(over))),
                       frozenset((repr(canon(_plain(t1))), repr(canon(_plain(t2))))))
                if key in seen:
                    continue
                seen.add(key)
                cond = z3.And(pre_z3(dict(r1, _sfx='_1'), s), pre_z3(dict(r2, _sfx='_2'), s))
                entry = {'rules': (r1['name'], r2['name']), 'at': path, 'term': show(over), 'cond': cond}
                if not satisfiable(cond):
                    entry.update(verdict='infeasible')
                    pairs.append(entry)
                    continue
                n1, s1 = normal_form(t1, live, cond)
                n2, s2 = normal_form(t2, live, cond)
                entry.update(left=show(n1), right=show(n2), via=(s1, s2))
                if canon(n1) == canon(n2):
                    entry['verdict'] = 'joined'
                else:
                    same = valid(cond, to_z3(n1) == to_z3(n2))
                    big, small = (n1, n2) if cost(n1) > cost(n2) else (n2, n1)
                    tie = same and cost(n1) == cost(n2)
                    entry.update(verdict='tie' if tie else 'NOT joined', semantically_equal=same,
                                 missing=f'{show(big)} -> {show(small)}' if cost(big) != cost(small) else None)
                pairs.append(entry)
    terminating = all(ok for _, ok, _ in term if ok is not None)
    confluent = terminating and all(p['verdict'] in ('joined', 'infeasible') for p in pairs)
    upto = terminating and all(p['verdict'] != 'NOT joined' for p in pairs)
    return {'terminating': term, 'pairs': pairs, 'confluent': confluent, 'confluent_up_to_ties': upto}


def report(res):
    lines = ['termination (each rule makes the term cheaper: (operators, nodes)):']
    for name, ok, why in res['terminating']:
        lines.append(f'  {name}: ' + ('skipped (' + why + ')' if ok is None else ('decreasing ' if ok else 'NOT decreasing ') + why))
    lines.append(f'critical pairs: {len(res["pairs"])}')
    for p in res['pairs']:
        head = f'  {p["rules"][0]} x {p["rules"][1]} at {list(p["at"]) or "the root"} on {p["term"]}: {p["verdict"]}'
        if p['verdict'] == 'joined':
            head += f' (both to {p["left"]})'
        elif p['verdict'] == 'tie':
            head += (f'\n      one order gives {p["left"]}, the other {p["right"]}: equal under {p["cond"]} and of '
                     f'equal cost, so no rule can orient them; which one comes out depends on the order')
        elif p['verdict'] == 'NOT joined':
            head += (f'\n      one order gives {p["left"]}, the other {p["right"]}, under {p["cond"]}'
                     f'\n      equal there by z3: {p["semantically_equal"]} (so {"a rule is missing" if p["semantically_equal"] else "a rule is WRONG"})'
                     + (f'\n      completion: add {p["missing"]} under that condition' if p.get('missing') else ''))
        lines.append(head)
    lines.append('confluent (Newman: terminating, every critical pair joins): ' + ('yes' if res['confluent'] else 'NO'))
    if not res['confluent']:
        lines.append('confluent up to ties (pairs left only between equal-cost terms equal under their condition): '
                     + ('yes' if res['confluent_up_to_ties'] else 'NO'))
    return lines
