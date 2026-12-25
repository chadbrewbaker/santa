"""santa search / unique / nogo / cost: the headline commands, over the CEGIS engine in santa.synth.

    python3 -m santa search SPEC [--ops OPS] [--max-len N] [--width W] [--record OUT.json]
    python3 -m santa nogo   SPEC --len K [--ops OPS]          # no program of K instructions or fewer
    python3 -m santa unique SPEC [--len L] [--ops OPS]         # every program of the least length L
    python3 -m santa cost   ASM --arch a64|x86 --trips N --profile m2|xeon
    python3 -m santa specs                                     # the registered specs and op sets

SPEC is a registered name (`santa specs`) or FILE.py:NAME, a Python file defining a dict NAME with the keys
inputs (how many), width, py (the lane function), domain (a generator of input tuples: the checked range),
and optionally care (the output bits that matter), names, doc.

Every answer names its grammar (the ops, the width, how many programs it holds at each length before the
constants, which are solver holes) and its evidence:

  * a program found: "tested exhaustively" over the spec's domain;
  * a length refuted: "searched": z3 found no opcodes, operands and constants agreeing on a subset of the
    domain, so none agrees on all of it (for the grammar and the length; see synth's notes on widths);
  * unique: "searched", the count of programs of the least length up to synth's symmetry rules (commutative
    operands in order, independent neighbours in opcode order, no dead code).

With --record the answer is also written as a JSON result record (santa.record).
AI-assisted (Claude), human review required.
"""
import argparse
import functools
import importlib.util
import os
import sys
import time

from . import ops as O, record, synth


def load_spec(name):
    """(name, spec dict) from a registered name or FILE.py:NAME."""
    if name in synth.SPECS:
        return name, synth.SPECS[name]
    if ':' in name:
        path, var = name.rsplit(':', 1)
        if os.path.exists(path):
            sp = importlib.util.spec_from_file_location('santa_user_spec', path)
            mod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(mod)
            if not hasattr(mod, var):
                have = [k for k, v in vars(mod).items() if isinstance(v, dict) and 'py' in v]
                raise SystemExit(f'{path} has no {var}' + (f'; it has {", ".join(have)}' if have else ', nor any other spec'))
            return var, checked(name, getattr(mod, var))
        raise SystemExit(f'no such file: {path}')
    hint = f'; which spec of that file? {name}:NAME' if name.endswith('.py') else ', or give FILE.py:NAME'
    raise SystemExit(f'unknown spec {name!r}: see `santa specs`{hint}')


def checked(name, spec):
    """A user's spec, or one line saying what is wrong with it. With one input, the domain may give plain numbers:
    range(256) means (0,), (1,), ..."""
    def bad(why):
        raise SystemExit(f'{name}: {why}')
    if not isinstance(spec, dict):
        bad('a spec is a dict with inputs, py and domain (and usually width)')
    lack = [k for k in ('inputs', 'py', 'domain') if k not in spec]
    if lack:
        bad(f'the spec lacks {", ".join(map(repr, lack))}' + (
            '; domain is a function that gives every input the program must be right on, such as lambda: range(256)' if 'domain' in lack else ''))
    n, dom = spec['inputs'], spec['domain']
    if not callable(dom):
        bad('domain must be a function: write lambda: ... in front of it')
    first = next(iter(dom()), None)
    if first is None:
        bad('domain gives no inputs')
    if n == 1 and hasattr(first, '__index__'):
        @functools.wraps(dom)                              # the record's hash still reads the source the user wrote
        def tuples():
            return ((x,) for x in dom())
        spec, first = dict(spec, domain=tuples), (first,)
    if not isinstance(first, (tuple, list)) or len(first) != n:
        bad(f'inputs is {n}, so domain must give tuples of {n} number{"s" if n > 1 else ""}; its first item is {first!r}')
    try:
        out = spec['py'](*first)
    except Exception as e:
        bad(f'py failed on the first input {tuple(first)}: {type(e).__name__}: {e}')
    if not (isinstance(out, (tuple, list)) if spec.get('outputs', 1) > 1 else hasattr(out, '__index__')):
        bad(f'py must return {"a tuple of whole numbers" if spec.get("outputs", 1) > 1 else "a whole number"}; on {tuple(first)} it returned {out!r}')
    return spec


def ops_of(text):
    """An op list: names and op-set names (`scalar,mulhu`), in order, without repeats."""
    out = []
    for part in text.split(','):
        for op in synth.OPSETS.get(part, part).split(','):
            if op and op not in out:
                out.append(op)
    known = {*synth.ALL_OPS, *synth.TERNARY}
    for op in out:
        if op not in known:
            import difflib
            near = difflib.get_close_matches(op, [*known, *synth.OPSETS], n=3)
            raise SystemExit(f'no operation or op set called {op}' + (f' (did you mean {" or ".join(near)}?)' if near else '') + ': santa specs lists the sets, santa ops list the operations')
    return out


def grammar_size(n_in, ops, L):
    """Programs of length L in synth's grammar before constants: for each instruction, each opcode with each
    choice of operands (inputs, earlier results, or the constant hole; a binary op may not take two
    constants, a ternary one three). Synth's symmetry rules prune further; this is the plain count."""
    total = 1
    for k in range(L):
        srcs = n_in + k
        per = 0
        for op in ops:
            per += srcs if op in synth.UNARY else (srcs + 1) ** (3 if op in synth.TERNARY else 2) - 1
        total *= per
    return total


def grammar(spec, ops, W, upto):
    return {'ops': ops, 'width': W, 'inputs': spec['inputs'],
            'programs_before_constants': {str(L): grammar_size(spec['inputs'], ops, L) for L in range(1, upto + 1)},
            'constant': f'one {W}-bit hole per instruction (filled by z3)'}


def _quiet(*_):
    pass


def search(name, spec, ops, W, min_len=1, max_len=6, seed=1, timeout_ms=None, log=print):
    t0 = time.time()
    lines = []
    prog, proofs = synth.cegis(spec, ops, W, min_len, max_len, seed, log=lambda m: (lines.append(m), log(m)),
                               timeout_ms=timeout_ms)
    out = {'refuted': [{'length': L, 'examples': n, 'evidence': 'searched'} for L, n in proofs],
           'seconds': round(time.time() - t0, 2), 'log': lines}
    if prog is not None:
        out['program'] = synth.show(prog, spec['inputs'], spec.get('names'), W)
        out['length'] = len(prog)
        out['evidence'] = 'tested exhaustively'
        out['raw'] = [list(i) for i in prog]
    return out


def unique(name, spec, ops, W, L, limit=1000, seed=1, timeout_ms=None):
    """Every program of length L (up to synth's symmetry rules) that agrees with the spec on its domain:
    CEGIS with each verified program blocked. Returns (programs, complete)."""
    import random
    synth.check_ops(ops, W)
    from . import cert_sat, par
    dom = list(spec['domain']())
    rng = random.Random(seed)
    examples = [rng.choice(dom) for _ in range(4)]
    q = synth.Synth(spec, L, ops, W, timeout_ms)
    q.one_form_each()
    for x in examples:
        q.add_example(x)
    found, t0 = [], time.time()
    whole = cert_sat.PROOFS is not None            # a certificate is of the last query, so the search stays in one piece
    while len(found) < limit:
        prog = q.solve() if whole else q.solve_within(par.WARM - (time.time() - t0))
        if prog is None:
            return found, True
        if prog == 'unknown':
            return (found, False) if whole else par.every(spec, dom, L, ops, W, examples, limit, timeout_ms)
        cex = synth.verify(spec, prog, W)
        if cex is not None:
            examples.append(tuple(cex))
            q.add_example(tuple(cex))
            continue
        found.append(prog)
        q.block_last()
    return found, False


def fastest(spec, ops, W, max_len, machine='m2', on=None, seed=1, timeout_ms=None, log=print):
    """Shortest programs, then ever shorter dependency chains at up to max_len instructions: [(length, cycles, program)],
    each with fewer cycles than the one before and the least length for that; and whether the last is proved least
    (no program of up to max_len has a shorter chain). on: count only chains from these inputs (a carried value)."""
    table, front = O.latencies(ops, machine), []
    bound, lo = None, 1
    while bound is None or bound >= 0:
        lat = None if bound is None else {'of': table, 'on': on, 'max': bound}
        prog, proofs = synth.cegis(spec, ops, W, lo, max_len, seed, log=_quiet, timeout_ms=timeout_ms, lat=lat)
        if prog is None:
            return front, len(proofs) == max_len - lo + 1
        d = synth.latency(prog, spec['inputs'], table, on, W)
        front.append((len(prog), d, prog))
        log(f'{len(prog)} instruction(s), {d} cycle(s): ' + '; '.join(synth.show(prog, spec['inputs'], spec.get('names'), W)))
        # lengths below this one have no program at all, or none with so short a chain
        bound, lo = d - 1, len(prog)
    return front, True


def main_search(argv, cmd='search'):
    ap = argparse.ArgumentParser(prog=f'santa {cmd}')
    ap.add_argument('spec')
    ap.add_argument('--ops', default='avx512')
    ap.add_argument('--width', type=int)
    ap.add_argument('--min-len', type=int, default=1)
    ap.add_argument('--max-len', type=int, default=6)
    ap.add_argument('--len', type=int, help='nogo: refute every length up to this; unique: the length')
    ap.add_argument('--limit', type=int, default=1000, help='unique: stop after this many programs')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--timeout', type=int, help='ms per solver call')
    ap.add_argument('--record', help='write the JSON result record here')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--engine', choices=['cegis', 'enum'], default='cegis',
                    help='search: cegis (z3 fills every constant; refutations are proofs) or enum (bottom-up)')
    ap.add_argument('--prune', default='known-bits,range,demanded', help='enum: abstract pruning, or none')
    ap.add_argument('--dedupe', default='behaviour,commute', help='enum: dedupe, or none')
    ap.add_argument('--bank', type=int, default=4096, help='enum: bank size (exhaustive when the domain fits)')
    ap.add_argument('--objective', choices=['length', 'floor', 'latency'], default='length',
                    help='search: fewest instructions, least port floor (enum), or shortest dependency chain')
    ap.add_argument('--carried', metavar='I,J', help='--objective latency: count only chains from these inputs (0 is the first)')
    ap.add_argument('--machine', default='m2', choices=['m2', 'xeon'])
    ap.add_argument('--what-would-help', action='store_true', help='nogo: which single additions make one exist')
    ap.add_argument('--cert', metavar='DIR', help='LRAT-certify every unsat answer of the synthesis solver (the '
                    'refuted lengths of nogo, the last query of unique) into DIR/<cmd>_<spec>.lean')
    ap.add_argument('--pool', default='eor3,bcax,bsl,ternlog,gf2aff,dot4,pmulb,mul,mulhu,lzcnt,popcnt,addb,subb,min,max,shl,shr,sar,andn',
                    help='nogo --what-would-help: the ops to try adding')
    from . import par
    par.add_flag(ap)
    a = ap.parse_args(argv)
    par.use_flag(a)
    name, spec = load_spec(a.spec)
    ops = ops_of(a.ops)
    W = spec.get('width', a.width or 32)
    log = _quiet if a.quiet else (lambda m: print('  ' + m))
    print(f'{name}: {spec.get("doc", "")}')
    print(f'grammar: ops {",".join(ops)}; width {W}; constants are {W}-bit solver holes')
    if a.cert:
        from . import cert_sat
        cert_sat.PROOFS = []
    if cmd == 'nogo':
        K = a.len or a.max_len
        res = search(name, spec, ops, W, 1, K, a.seed, a.timeout, log)
        g = grammar(spec, ops, W, K)
        if 'program' in res:
            print(f'NOT a nogo: a program of {res["length"]} instruction(s) exists:')
            for l in res['program']:
                print('  ' + l)
            ok, answer = False, {'nogo': False, **res}
        elif len(res['refuted']) == K:
            print(f'nogo: no program of {K} instruction(s) or fewer in this grammar, with any constants '
                  f'(evidence: searched; {", ".join(str(r["examples"]) + " examples at length " + str(r["length"]) for r in res["refuted"])})')
            ok, answer = True, {'nogo': True, 'up_to': K, **res}
            if a.what_would_help:
                answer['what_would_help'] = what_would_help(spec, ops, W, K, ops_of(a.pool), a)
        else:
            print('undecided: the solver gave up (timeout)')
            ok, answer = False, {'nogo': None, **res}
    elif cmd == 'unique':
        L = a.len
        if L is None:
            res = search(name, spec, ops, W, a.min_len, a.max_len, a.seed, a.timeout, _quiet)
            if 'program' not in res:
                print('no program up to --max-len'); return 1
            L = res['length']
        progs, complete = unique(name, spec, ops, W, L, a.limit, a.seed, a.timeout)
        g = grammar(spec, ops, W, L)
        shown = [synth.show(p, spec['inputs'], spec.get('names'), W) for p in progs]
        word = 'exactly' if complete else 'at least'
        print(f'{word} {len(progs)} program(s) of length {L} (up to operand order of commutative ops and the '
              f'order of independent neighbours)' + ('' if complete else ' (stopped: --limit or timeout)'))
        for p in shown[:20]:
            print('  ' + '; '.join(p))
        ok, answer = True, {'length': L, 'count': len(progs), 'complete': complete, 'programs': shown,
                            'evidence': 'searched' if complete else 'searched (incomplete)'}
    elif a.objective == 'latency':
        on = None if a.carried is None else [int(x) for x in a.carried.split(',')]
        print(f'shortest first, then shorter dependency chains ({a.machine} latencies' + (f', chains from input {a.carried} only' if on else '') + ')')
        front, least = fastest(spec, ops, W, a.max_len, a.machine, on, a.seed, a.timeout, log)
        g = grammar(spec, ops, W, a.max_len)
        ok = bool(front)
        if ok:
            print(f'least latency: {front[-1][1]} cycle(s), {front[-1][0]} instruction(s) (evidence: ' +
                  (f'searched, no program of {a.max_len} or fewer is faster)' if least else 'a timeout left faster programs open)'))
        else:
            print(f'no program of {a.max_len} instruction(s) or fewer' + ('' if least else ' found (timeout)'))
        answer = {'front': [{'length': n, 'cycles': d, 'program': synth.show(p, spec['inputs'], spec.get('names'), W)}
                            for n, d, p in front], 'least': least, 'evidence': 'searched' if least else 'searched (incomplete)'}
    elif a.engine == 'enum' or a.objective == 'floor':
        if set(ops) & {*synth.TERNARY, *O.LANE_OPS}:
            raise SystemExit(f'--engine enum has no three-operand or lane-only NEON ops ({", ".join((*synth.TERNARY, *O.LANE_OPS))}): use the default engine')
        res = enum_search(spec, ops, W, a, log)
        g = grammar(spec, ops, W, res.get('length', a.max_len))
        g['constants'] = 'from the pool, except the last instruction\'s (solved exactly)'
        ok, answer = 'program' in res, res
    else:
        res = search(name, spec, ops, W, a.min_len, a.max_len, a.seed, a.timeout, log)
        g = grammar(spec, ops, W, res.get('length', a.max_len))
        if 'program' not in res:
            print(f'no program of {a.max_len} instruction(s) or fewer')
            ok, answer = False, res
        else:
            print(f'shortest: {res["length"]} instruction(s) (evidence: tested exhaustively over the domain; '
                  f'shorter lengths: searched)')
            for l in res['program']:
                print('  ' + l)
            ok, answer = True, res
    if a.cert:
        path = cert_sat.finish(a.cert, f'{cmd}_{name}')
        if path:
            answer['certificates'] = path
    if a.record:
        record.write(a.record, record.make(cmd, name, spec, g, answer, argv))
        print(f'record: {a.record}')
    return 0 if ok else 1


def what_would_help(spec, ops, W, K, pool, a):
    """Feature 5: after a nogo at K, each single op from the pool added (and used), and length K + 1."""
    rows = []
    print(f'what would help (each row a search; "among the single additions tried": pairs are not tested):')
    for op in pool:
        if op in ops:
            continue
        try:
            synth.check_ops(ops + [op], W)
        except ValueError as e:
            rows.append({'relax': f'+{op}', 'exists': None, 'note': str(e)})
            print(f'  +{op:8s} not applicable: {e}')
            continue
        prog, proofs = synth.cegis(spec, ops + [op], W, 1, K, a.seed, log=_quiet, timeout_ms=a.timeout, must=op)
        if prog is None and len(proofs) < K:
            rows.append({'relax': f'+{op}', 'exists': None, 'note': 'timeout'})
            print(f'  +{op:8s} undecided (timeout)')
        elif prog is None:
            rows.append({'relax': f'+{op}', 'exists': False, 'evidence': 'searched'})
            print(f'  +{op:8s} none of {K} or fewer using it (searched)')
        else:
            text = synth.show(prog, spec['inputs'], spec.get('names'), W)
            rows.append({'relax': f'+{op}', 'exists': True, 'length': len(prog), 'program': text,
                         'evidence': 'tested exhaustively'})
            print(f'  +{op:8s} YES, {len(prog)} instruction(s): ' + '; '.join(text))
    prog, proofs = synth.cegis(spec, ops, W, K + 1, K + 1, a.seed, log=_quiet, timeout_ms=a.timeout)
    if prog is not None:
        text = synth.show(prog, spec['inputs'], spec.get('names'), W)
        rows.append({'relax': f'length {K + 1}', 'exists': True, 'program': text, 'evidence': 'tested exhaustively'})
        print(f'  length {K + 1}: YES: ' + '; '.join(text))
    else:
        rows.append({'relax': f'length {K + 1}', 'exists': False if len(proofs) == 1 else None})
        print(f'  length {K + 1}: ' + ('none (searched)' if proofs else 'undecided'))
    return rows


def enum_search(spec, ops, W, a, log):
    from . import enum as E
    prune = () if a.prune == 'none' else tuple(a.prune.split(','))
    dedupe = () if a.dedupe == 'none' else tuple(a.dedupe.split(','))
    en = E.Enumerator(spec, ops, W, a.bank, prune, dedupe, objective=a.objective, machine=a.machine)
    best, found = en.run(a.max_len, log=log)
    st = en.stats
    bank = f'{len(en.bank)} points ({"the whole domain" if en.exhaustive else "sampled from " + str(len(en.domain))})'
    print(f'enum: bank {bank}; {st.built:,} values built, {st.kept:,} kept, {st.dropped_behaviour:,} dropped as '
          f'equal on the bank, {st.dropped_commute:,} commuted duplicates skipped; last-instruction constants: '
          f'{st.final_tried:,} tried, pruned {st.pruned}, {st.solved:,} solved; classes per length {st.classes}; '
          f'{st.seconds:.1f} s')
    res = {'engine': 'enum', 'bank': bank, 'stats': {'built': st.built, 'kept': st.kept,
           'dropped_behaviour': st.dropped_behaviour, 'dropped_commute': st.dropped_commute,
           'final_tried': st.final_tried, 'pruned': st.pruned, 'solved': st.solved,
           'classes': {str(k): v for k, v in st.classes.items()}, 'seconds': round(st.seconds, 2)}}
    if best is None:
        print(f'no program of {a.max_len} instruction(s) or fewer with pool constants (not a nogo: use santa nogo)')
        return res
    cost, prog, cid = best
    res['program'] = synth.show(prog, spec['inputs'], spec.get('names'), W)
    res['length'] = len(prog)
    res['raw'] = [list(i) for i in prog]
    res['evidence'] = 'tested exhaustively'
    if a.objective == 'floor':
        from . import ops as O
        res['floor'] = cost
        print(f'cheapest by port floor on {a.machine}: {cost:.3g} cycles per execution, {len(prog)} instruction(s) '
              f'(among {len(found)} verified programs up to length {a.max_len})')
        for c2, p2, _ in sorted(found, key=lambda t: (t[0], len(t[1])))[:5]:
            print(f'    floor {c2:.3g}, {len(p2)} instr: ' + '; '.join(synth.show(p2, spec['inputs'], spec.get('names'), W)))
    else:
        print(f'found: {len(prog)} instruction(s) (evidence: tested exhaustively over the domain)')
    for l in res['program']:
        print('  ' + l)
    return res


def main_cost(argv):
    if '--model' in argv or '--compiled' in argv:
        from . import costmodel
        return costmodel.main(argv)
    from . import floorgen
    return floorgen.main(['floor', *argv] if argv and argv[0] not in ('loops', 'floor', 'demo', 'profiles') else argv)


def main_specs(argv):
    for k, v in synth.SPECS.items():
        print(f'{k:16} {v.get("doc", "")}')
    print('op sets: ' + '; '.join(f'{k} = {v}' for k, v in synth.OPSETS.items()))
    return 0
