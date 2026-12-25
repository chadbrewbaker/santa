"""santa rules: rewrites SANTA found, kept as general rules with preconditions, proved, and replayed (feature 6).

    python3 -m santa rules check   [--rules FILE]          re-prove every stored rule: at widths 8, 16, 32, 64 with z3, and at every width with a
                                                           finite machine (santa/everywidth.py) where the rule's operations allow it
    python3 -m santa rules prove   --lhs EXPR --rhs EXPR [--pre COND]     one identity, the same two ways; nothing is stored.
                                                           x >> (WIDTH - 1) is the sign, 1 << (WIDTH - 1) the top bit
    python3 -m santa rules check --confluence              does the order of rewriting matter? (santa/confluence.py)
    python3 -m santa rules harvest --name N --lhs EXPR --rhs EXPR [--pre COND] [--source TEXT]
                                   generalize: constants become symbols when the rule holds for all of them;
                                   drop each precondition that is not needed; prove; append to the file
    python3 -m santa rules apply   KERNEL.S [--rules FILE]   match every rule in every straight-line block of an
                                   AArch64 file (santa lift), and prove or refute its precondition there

A rule is Python over z3 bit-vectors: lhs and rhs are expressions in its variables (lower case: values;
upper case: constants), pre a condition or None. `check` proves "pre implies lhs == rhs" at every width in
`widths` for all values of every variable. `apply` lifts each maximal run of liftable instructions, and for
every expression node whose shape matches a rule's pattern (structural, commuted operands included) asks z3
whether the precondition holds for the block's inputs: proved (the rewrite is safe there), or refuted with a
counterexample (the inputs the block admits break it), or unknown. A precondition that holds only because
of facts outside the block (a value range from the loop) is refuted here: the block alone does not show it.
AI-assisted (Claude), human review required.
"""
import argparse
import json
import os
import re
import sys

from . import lift

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, 'rules', 'rules.json')

SEED = [
    {'name': 'andnot-disjoint', 'vars': ['x', 'y'], 'lhs': 'x & ~y', 'rhs': 'x', 'pre': '(x & y) == 0',
     'pattern': ['and', '?x', ['not', '?y']],
     'source': "Day 9 v5 update: toOn = off2 & dm & ~on2 is off2 & dm, since on2 & off2 = 0 on valid tiles "
               "(santa bitcare, 2026-12-09)"},
    {'name': 'or-term-masked-out', 'vars': ['p', 'x', 'h'], 'lhs': '(p | x) & h', 'rhs': 'p & h', 'pre': '(x & h) == 0',
     'pattern': ['and', ['or', '?p', '?x'], '?h'],
     'source': "Day 1 format check: (X + A) | (X - B) | X tested against the flag bits H; X never has a flag bit "
               "set (ASCII), so the third term goes (santa swar day1-valid --prune, 2026-12-07)"},
    {'name': 'oct-masks-resolved', 'vars': ['v'],
     'lhs': 'v + 2 * (LShR(v, 3) & 7) + 36 * (LShR(v, 6) & 7) + 488 * (LShR(v, 9) & 7)',
     'rhs': 'v + 2 * LShR(v, 3) + 20 * LShR(v, 6) + 200 * LShR(v, 9)', 'pre': 'ULT(v, 4096)',
     'pattern': None, 'semantic': True, 'widths': [16, 32, 64],
     'source': "Day 5 [oct]: every mask removed, the constants re-solved (santa swar day5-oct --prune, 2026-12-07)"},
]


def load(path=DEFAULT):
    if not os.path.exists(path):
        return list(SEED)
    return json.load(open(path))['rules']


def save(rules, path=DEFAULT):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({'schema': 'santa.rules/1', 'note': 'Rewrites as rules with preconditions (santa rules). '
               'AI-assisted (Claude), human review required.', 'rules': rules}, open(path, 'w'), indent=1)


def _env(names, W):
    import z3
    return {n: z3.BitVec(n, W) for n in names}


def _eval(text, env):
    import z3
    g = {'LShR': z3.LShR, 'ULT': z3.ULT, 'ULE': z3.ULE, 'UGT': z3.UGT, 'UGE': z3.UGE, 'And': z3.And, 'Or': z3.Or,
         'Not': z3.Not}
    return eval(text, g, dict(env))


def prove(rule, W):
    """('proved' | 'refuted' | 'unknown', counterexample or None)."""
    import z3
    from . import canary
    names = list(rule['vars']) + sorted(set(re.findall(r'\b[A-Z]\w*\b', ' '.join([rule['lhs'], rule['rhs'], rule.get('pre') or ''])))
                                       - {'LShR', 'ULT', 'ULE', 'UGT', 'UGE', 'And', 'Or', 'Not', 'WIDTH'})
    env = _env(names, W)
    values = {**env, 'WIDTH': W}
    s = canary.Solver()
    s.set('timeout', 60000)
    if rule.get('pre'):
        s.add(_eval(rule['pre'], values))
    s.add(_eval(rule['lhs'], values) != _eval(rule['rhs'], values))
    r = s.check()
    if r == z3.unsat:
        return 'proved', None
    if r == z3.sat:
        m = s.model()
        return 'refuted', {n: m.eval(v, model_completion=True).as_long() for n, v in env.items()}
    return 'unknown', None


def check(rules, log=print):
    bad = 0
    for r in rules:
        res = {W: prove(r, W)[0] for W in r.get('widths', [8, 16, 32, 64])}
        ok = all(v == 'proved' for v in res.values())
        bad += not ok
        good, phrase, _ = every_width(r)
        clash = [W for W, v in res.items() if good is not None and v != 'unknown' and (v == 'proved') != (W not in good['fails'])]
        if clash:                                                           # two provers that disagree: one of them is wrong
            raise SystemExit(f'santa rules: z3 and the finite machine disagree on {r["name"]} at widths {clash}: please report this')
        if good is not None and good['from'] is not None and good['from'] <= min(res):
            bad -= not ok                                                   # z3 may have given up; the machine did not
            ok = True
        elif good is not None:
            bad += ok
            ok = False
        log(f'  {r["name"]:22s} {"proved" if ok else "NOT PROVED"} at widths ' +
            ', '.join(f'{W}' + ('' if v == 'proved' else f' ({v})') for W, v in res.items()) + '; ' + phrase)
    return bad


def check_library(log=print):
    """the general rules santa explain rewrites with, at every width"""
    from . import everywidth, explain
    good, left, bad = 0, [], []
    for name, _, lhs, rhs, pre in explain.LIBRARY:
        try:
            ok = everywidth.decide(lhs, rhs, pre)['from'] == 1
            good, bad = good + ok, bad + [name] * (not ok)
        except everywidth.NotCovered:
            left.append(name)
    log(f'  the rules of santa explain: {good} of {len(explain.LIBRARY)} proved at every width'
        + (f'; not covered: {", ".join(left)}' if left else '') + (f'; FALSE: {", ".join(bad)}' if bad else ''))
    return len(bad)


def every_width(rule):
    """(santa/everywidth.py's answer or None, a phrase, the values that break it or None)"""
    from . import everywidth
    try:
        d = everywidth.decide(rule['lhs'], rule['rhs'], rule.get('pre'))
    except everywidth.NotCovered as e:
        return None, f'every width: not covered ({e})', None
    return d, everywidth.say(d, min(rule.get('widths', [1]))), d['example']


def harvest(name, lhs, rhs, pre=None, source='', widths=(8, 16, 32, 64)):
    """Generalize a concrete rewrite: each numeric constant (other than 0, 1 and shift amounts) shared by lhs and
    rhs becomes a symbol if the rule still holds; then drop each conjunct of pre that is not needed."""
    vars_ = sorted(set(re.findall(r'\b[a-z]\w*\b', lhs + rhs + (pre or ''))) - {'and', 'or', 'not'})
    rule = {'name': name, 'vars': vars_, 'lhs': lhs, 'rhs': rhs, 'pre': pre, 'pattern': None, 'semantic': True,
            'source': source, 'widths': list(widths)}
    if any(prove(rule, W)[0] != 'proved' for W in widths):
        return None, 'the concrete rewrite does not hold'
    consts = [c for c in dict.fromkeys(re.findall(r'(?<![\w.])(\d+|0x[0-9a-fA-F]+)(?![\w.])', lhs + ' ' + rhs))
              if int(c, 0) not in (0, 1)]
    for i, c in enumerate(consts):
        sym = f'C{i}'
        trial = dict(rule, lhs=re.sub(rf'(?<![\w.]){re.escape(c)}(?![\w.])', sym, rule['lhs']),
                     rhs=re.sub(rf'(?<![\w.]){re.escape(c)}(?![\w.])', sym, rule['rhs']))
        if all(prove(trial, W)[0] == 'proved' for W in widths):
            rule = trial
    if pre:
        parts = [p.strip() for p in re.split(r'\band\b', pre)]
        keep = list(parts)
        for p in parts:
            rest = [q for q in keep if q != p]
            trial = dict(rule, pre=' and '.join(f'({q})' for q in rest) if rest else None)
            if trial['pre'] and ' and ' in trial['pre']:
                trial['pre'] = 'And(' + ', '.join(rest) + ')'
            if all(prove(trial, W)[0] == 'proved' for W in widths):
                keep = rest
                rule = trial
    return rule, 'proved'


# ---------------------------------------------------------------- apply over lifted AArch64

def blocks(path):
    """Maximal runs of instructions santa lift can lift, as [(first line, last line, Machine)]."""
    lines = lift.strip_comments(open(path).read())
    out, cur, start = [], [], None

    def flush():
        if len(cur) >= 2:
            try:
                out.append((start, cur[-1][0], lift.lift(cur)))
            except Exception:
                pass
    for i, ln in enumerate(lines, 1):
        s = ln.strip()
        if not s or s.endswith(':') or s.startswith('.') or s.startswith('#'):
            if s.endswith(':') or s.startswith('.'):
                flush(); cur, start = [], None
            continue
        try:
            lift.lift(cur + [(i, s)])
            if start is None:
                start = i
            cur.append((i, s))
        except Exception:
            flush()
            cur, start = [], None
    flush()
    return out


def match(pat, e, bind):
    if isinstance(pat, str) and pat.startswith('?'):
        if pat in bind:
            return bind[pat] == e
        bind[pat] = e
        return True
    if not isinstance(e, tuple) or not isinstance(pat, list) or e[0] != pat[0] or len(e) != len(pat):
        return False
    if len(pat) == 3 and e[0] in ('and', 'or', 'xor', 'add', 'mul'):
        b2 = dict(bind)
        if match(pat[1], e[1], b2) and match(pat[2], e[2], b2):
            bind.update(b2)
            return True
        b3 = dict(bind)
        if match(pat[1], e[2], b3) and match(pat[2], e[1], b3):
            bind.update(b3)
            return True
        return False
    return all(match(p, x, bind) for p, x in zip(pat[1:], e[1:]))


def subexprs(e, seen=None):
    seen = set() if seen is None else seen
    if not isinstance(e, tuple) or id(e) in seen:
        return
    seen.add(id(e))
    yield e
    for x in e[1:]:
        yield from subexprs(x, seen)


def vars_of(e, out=None):
    out = set() if out is None else out
    if isinstance(e, tuple):
        if e[0] == 'var':
            out.add(e[1])
        for x in e[1:]:
            vars_of(x, out)
    return out


def apply(path, rules, log=print):
    import z3
    hits = []
    bl = blocks(path)
    for lo, hi, m in bl:
        env = {v: z3.BitVec(v, 64) for v in m.inputs}
        exprs = [e for r, e in m.regs.items()]
        nodes = []
        seen = set()
        for e in exprs:
            for x in subexprs(e, seen):
                nodes.append(x)
        for rule in rules:
            if rule.get('pattern'):
                for x in nodes:
                    b = {}
                    if match(rule['pattern'], x, b):
                        zb = {k[1:]: lift.to_z3(v, env) for k, v in b.items()}
                        s = z3.Solver()
                        s.set('timeout', 10000)
                        s.add(z3.Not(_eval(rule['pre'], zb)) if rule.get('pre') else z3.BoolVal(False))
                        r = s.check()
                        status = 'proved' if r == z3.unsat else 'refuted' if r == z3.sat else 'unknown'
                        hit = (rule['name'], lo, hi, status, lift.show(x)[:90])
                        if hit not in hits:
                            hits.append(hit)
            elif rule.get('semantic'):
                for x in nodes:
                    vs = vars_of(x)
                    if len(vs) != 1 or len(rule['vars']) != 1:
                        continue
                    v = next(iter(vs))
                    zv = {rule['vars'][0]: env[v]}
                    s = z3.Solver()
                    s.set('timeout', 10000)
                    if rule.get('pre'):
                        s.add(_eval(rule['pre'], zv))
                    s.add(lift.to_z3(x, env) != _eval(rule['lhs'], zv))
                    if s.check() == z3.unsat:
                        hit = (rule['name'], lo, hi, 'proved (semantic match)', lift.show(x)[:90])
                        if hit not in hits:
                            hits.append(hit)
    return bl, hits


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa rules')
    ap.add_argument('cmd', choices=['check', 'prove', 'harvest', 'apply', 'list'])
    ap.add_argument('target', nargs='*')
    ap.add_argument('--rules', default=DEFAULT)
    ap.add_argument('--name')
    ap.add_argument('--lhs')
    ap.add_argument('--rhs')
    ap.add_argument('--pre')
    ap.add_argument('--source', default='')
    ap.add_argument('--confluence', action='store_true', help='with check: also whether the order of rewriting matters '
                    '(critical pairs, santa/confluence.py)')
    a = ap.parse_args(argv)
    if a.cmd == 'prove':
        if not a.lhs or not a.rhs:
            ap.error('prove needs --lhs and --rhs')
        rule = {'name': 'this', 'vars': sorted(set(re.findall(r'\b[a-z]\w*\b', ' '.join([a.lhs, a.rhs, a.pre or ''])))), 'lhs': a.lhs, 'rhs': a.rhs, 'pre': a.pre}
        d, phrase, example = every_width(rule)
        print(phrase)
        if example:
            W, v = example
            print(f'  at width {W}: ' + ', '.join(f'{k} = {x}' for k, x in v.items()))
        if d is not None:
            return 0 if d['from'] == 1 else 1
        res = {W: prove(rule, W) for W in (8, 16, 32, 64)}
        for W, (v, m) in res.items():
            print(f'  z3 at width {W}: {v}' + (' at ' + ', '.join(f'{k} = {x}' for k, x in m.items()) if m else ''))
        return 0 if all(v == 'proved' for v, _ in res.values()) else 1
    rules = load(a.rules)
    if a.confluence:
        from . import confluence
        res = confluence.check(rules)
        print('\n'.join(confluence.report(res)))
        return 0 if res['confluent'] else 1
    if a.cmd == 'list':
        for r in rules:
            print(f'{r["name"]}: {r["lhs"]}  ->  {r["rhs"]}' + (f'   if {r["pre"]}' if r.get('pre') else '') +
                  f'\n    from: {r.get("source", "")}')
        return 0
    if a.cmd == 'check':
        bad = check(rules)
        return 1 if bad + (check_library() if a.rules == DEFAULT else 0) else 0
    if a.cmd == 'harvest':
        rule, msg = harvest(a.name, a.lhs, a.rhs, a.pre, a.source)
        if rule is None:
            print(f'not harvested: {msg}'); return 1
        rule['every_width'] = every_width(rule)[1]
        rules = [r for r in rules if r['name'] != rule['name']] + [rule]
        save(rules, a.rules)
        print(f'harvested {rule["name"]}: {rule["lhs"]} -> {rule["rhs"]}' + (f' if {rule["pre"]}' if rule.get('pre') else '')
              + f' (proved at widths {rule["widths"]}; {rule["every_width"]}); {a.rules}')
        return 0
    total = 0
    for path in a.target:
        bl, hits = apply(path, rules)
        print(f'{path}: {len(bl)} straight-line blocks lifted, {len(hits)} rule match(es)')
        for name, lo, hi, status, text in hits:
            print(f'    lines {lo}-{hi}: {name}: precondition {status}: {text}')
        total += len(hits)
    return 0


if __name__ == '__main__':
    sys.exit(main())
