"""santa bitcare: simplify a straight-line bitwise program where its outputs only matter on a care set.

A bit-parallel kernel computes the same Boolean function in every bit lane, so one lane says it all: the program
is checked on every assignment of its input bits (at most 2^20), restricted to the valid ones, and an output only
has to agree where its care condition holds. Each operation is tried replaced by one of its operands, by its first
operand without the negation (andn x,y -> x), or by a constant; a rewrite is kept when every output agrees on the
care set, and the search repeats until nothing more goes (greedy, so the result is a local minimum: "no single
operation can be removed", not "shortest").

Program text, one statement a line:
    inputs uK uO dK dO
    valid  (uO <= uK) and (dO <= dK)          # Python over the input bits (0 or 1)
    t = and(uO, dO)                            # ops: and or xor andn (a & ~b) not
    out su care (not uK)                       # an output and the condition (Python over inputs) where it matters

    python3 -m santa bitcare PROGRAM_FILE
AI-assisted (Claude), human review required.
"""
import itertools
import re
import sys

OPS = {
    'and': lambda a, b: a & b, 'or': lambda a, b: a | b, 'xor': lambda a, b: a ^ b,
    'andn': lambda a, b: a & (1 - b), 'not': lambda a: 1 - a,
}


def parse(text):
    prog = {'inputs': [], 'valid': 'True', 'stmts': [], 'outs': []}
    for raw in text.splitlines():
        line = raw.split('#')[0].strip()
        if not line:
            continue
        if line.startswith('inputs '):
            prog['inputs'] = line.split()[1:]
        elif line.startswith('valid '):
            prog['valid'] = line[6:].strip()
        elif line.startswith('out '):
            m = re.match(r'out\s+(\w+)(?:\s+care\s+(.*))?$', line)
            prog['outs'].append((m.group(1), m.group(2) or 'True'))
        else:
            m = re.match(r'(\w+)\s*=\s*(\w+)\(([^)]*)\)$', line)
            if not m or m.group(2) not in OPS:
                raise ValueError(f'bad statement: {raw}')
            prog['stmts'].append((m.group(1), m.group(2), [a.strip() for a in m.group(3).split(',')]))
    return prog


def points(prog):
    """The valid assignments, each with its care flags per output."""
    ins = prog['inputs']
    if len(ins) > 20:
        raise ValueError('at most 20 inputs')
    out = []
    for bits in itertools.product((0, 1), repeat=len(ins)):
        env = dict(zip(ins, bits))
        if eval(prog['valid'], {}, env):
            out.append((env, [bool(eval(c, {}, env)) for _, c in prog['outs']]))
    return out


def run(stmts, env, consts=None):
    v = dict(env)
    for name, op, args in stmts:
        if consts and name in consts:
            v[name] = consts[name]
        elif op == 'id':
            v[name] = v[args[0]]
        else:
            v[name] = OPS[op](*[v[a] for a in args])
    return v


def agrees(prog, stmts, pts, want):
    for (env, care), w in zip(pts, want):
        v = run(stmts, env)
        for k, (o, _) in enumerate(prog['outs']):
            if care[k] and v[o] != w[k]:
                return False
    return True


def live(prog, stmts):
    """Statements an output depends on."""
    need = {o for o, _ in prog['outs']}
    keep = []
    for name, op, args in reversed(stmts):
        if name in need:
            keep.append((name, op, args))
            if op != 'const':
                need.update(args)
    return list(reversed(keep))


def ops_count(stmts):
    return sum(1 for _, op, _ in stmts if op not in ('id', 'const'))


def simplify(prog):
    """Greedy: returns (statements, list of rewrites as text)."""
    pts = points(prog)
    base = [run(prog['stmts'], env) for env, _ in pts]
    want = [[v[o] for o, _ in prog['outs']] for v in base]
    stmts = list(prog['stmts'])
    done = []
    changed = True
    while changed:
        changed = False
        for i, (name, op, args) in enumerate(stmts):
            if op in ('id', 'const'):
                continue
            cands = [('id', [a], f'{name} = {a}') for a in args]
            if op == 'andn':
                cands.insert(0, ('id', [args[0]], f'{name} = {args[0]} (drop the & ~{args[1]})'))
            for c in (0, 1):
                cands.append(('const', [str(c)], f'{name} = {c}'))
            for nop, nargs, text in cands:
                trial = stmts[:i] + [(name, nop, nargs)] + stmts[i + 1:]
                if nop == 'const':
                    trial[i] = (name, 'id', ['__c' + nargs[0]])
                ok = True
                for (env, care), w in zip(pts, want):
                    e = dict(env, __c0=0, __c1=1)
                    v = run(trial, e)
                    if any(care[k] and v[o] != w[k] for k, (o, _) in enumerate(prog['outs'])):
                        ok = False
                        break
                if ok:
                    stmts = trial
                    done.append(text)
                    changed = True
                    break
    return live(prog, stmts), done


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__.strip())
        return 0 if argv else 2
    prog = parse(open(argv[0]).read())
    before = ops_count(live(prog, prog['stmts']))
    stmts, done = simplify(prog)
    after = ops_count(stmts)
    print(f'{len(points(prog))} valid assignments of {len(prog["inputs"])} inputs; {before} live ops -> {after}')
    for d in done:
        print('  ' + d)
    return 0


if __name__ == '__main__':
    sys.exit(main())
