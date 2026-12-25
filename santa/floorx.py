"""floorgen extensions (perf-book requests 3, 4, 5, 10). AI-assisted (Claude), human review required.

  santa floorgen ceiling DIS --func F --profile inorder [--bound HEADER=N ...] [--call-cost NAME=C ...]
                             [--lean OUT.lean --check]
      Theorem 5.3's ceiling: on a core where instruction k starts the next at most c_k cycles after it starts
      (the profile's "cost" table: an in-order profile), a run takes at most the sum of c along its path. The
      worst path is an integer program over edge counts (implicit path enumeration, Li and Malik 1995): flow
      in = flow out at every block, one entry, and each loop's header runs at most N times per entry
      (--bound HEADER=N, the header's address in hex; --trips N bounds a function's only loop). A conditional
      branch costs branch_taken on its taken edge and branch_not_taken on its fall-through. The program is
      solved with z3; the Lean certificate states the bound over every edge count satisfying the constraints
      and is proved by omega.

  santa floorgen inflight (DIS --func F | --asm BODY.s) --profile m2
      The in-flight check (SimdPipes.full_rate_needs_chains: p pipes of latency L need p * L independent chains
      for full rate). Per instruction class, the carried accumulator chains in the loop and the ops on each; a
      class whose chains need more cycles than its pipes do is flagged ("fmla: 4 chains, needs 16: at most 1/4
      of peak"). `floorgen floor` prints the same check.

  santa floorgen floor ... now also prints
      * the dual vector y of each floor (Theorem 3.2 is weak LP duality: floor = y . T with y >= 0 and
        y . cap <= 1 for every cycle), written to the Lean file with a one-line `decide` check;
      * the branch row: data-dependent conditional branches in the loop (a branch whose condition comes from a
        load in the same iteration), times trips, times the profile's misprediction penalty and --mispredict
        (default 0.5, random data). It is not a floor: a predictable input pays none of it.

  santa floorgen branchless DIS --func F
      Hammocks (a forward conditional branch over a short block of data-flow instructions) and diamonds
      (if-else) in the function, rewritten as the block computed into scratch registers plus csel, and checked
      with z3 through santa lift's semantics: every register the branch could change gets the same value on
      both paths, for all inputs. Blocks with loads, stores, calls or flag writes are refused (a load the
      branch guarded could fault when hoisted).
"""
import re
from fractions import Fraction
from math import gcd

from . import floorgen as fg


# ---------------------------------------------------------------- CFG

COND_A64 = re.compile(r'^(b\..+|cbn?z|tbn?z)$')


def branch_target(ops):
    m = re.search(r'(?:^|[\s,])(?:0x)?([0-9a-f]+)\s*$', ops)
    return int(m.group(1), 16) if m else None


def cfg(ins, arch='a64'):
    """basic blocks [(start index, end index)], and edges [(src block, dst block or 'exit', kind)] with
    kind in taken / fall / jump / ret; block 0 is the entry"""
    addr = {a: i for i, (a, _, _) in enumerate(ins)}
    cond = COND_A64 if arch == 'a64' else re.compile(r'^j(?!mp)[a-z]+$')
    uncond = ('b',) if arch == 'a64' else ('jmp',)
    leaders = {0}
    for i, (a, mn, ops) in enumerate(ins):
        if cond.match(mn) or mn in uncond:
            t = branch_target(ops)
            if t in addr:
                leaders.add(addr[t])
            leaders.add(i + 1)
        elif mn in ('ret', 'retq'):
            leaders.add(i + 1)
    leaders = sorted(l for l in leaders if l < len(ins))
    blocks = [(s, (leaders[k + 1] - 1) if k + 1 < len(leaders) else len(ins) - 1) for k, s in enumerate(leaders)]
    bof = {s: k for k, (s, _) in enumerate(blocks)}
    edges = []
    for k, (s, e) in enumerate(blocks):
        a, mn, ops = ins[e]
        nxt = k + 1 if k + 1 < len(blocks) else 'exit'
        if cond.match(mn):
            t = branch_target(ops)
            edges.append((k, bof.get(addr.get(t), 'exit'), 'taken'))
            edges.append((k, nxt, 'fall'))
        elif mn in uncond:
            t = branch_target(ops)
            edges.append((k, bof.get(addr.get(t), 'exit'), 'jump'))
        elif mn in ('ret', 'retq'):
            edges.append((k, 'exit', 'ret'))
        else:
            edges.append((k, nxt, 'fall'))
    return blocks, edges


def back_edges(blocks, edges):
    """edges to a block at or before the source (loop back edges in compiler layout)"""
    return [e for e in edges if e[1] != 'exit' and e[1] <= e[0]]


def loop_body(blocks, edges, header, tail):
    """blocks of the natural loop of back edge tail -> header"""
    preds = {}
    for s, d, _ in edges:
        if d != 'exit':
            preds.setdefault(d, []).append(s)
    body, stack = {header, tail}, [tail]
    while stack:
        b = stack.pop()
        if b == header:
            continue
        for p in preds.get(b, []):
            if p not in body:
                body.add(p)
                stack.append(p)
    return body


# ---------------------------------------------------------------- the ceiling

CALL_NAMES = {}


def call_names(text):
    """{address: callee} from objdump text (parse_objdump drops the <name> annotations)"""
    out = {}
    for l in (text or '').splitlines():
        m = re.match(r'^\s*([0-9a-f]+):.*\b(?:bl|call|callq)\s+\S*\s*<([^>+@]+)', l)
        if m:
            out[int(m.group(1), 16)] = m.group(2)
    return out


def ins_cost(prof, arch, mn, ops, call_cost, a=None):
    cost = prof['cost']
    if mn in ('bl', 'blr', 'call', 'callq'):
        name = CALL_NAMES.get(a, ops.strip())
        for k, v in call_cost.items():
            if k in (name, '*'):
                return v
        raise SystemExit(f'call {mn} {ops} ({name}): give its worst cost with --call-cost NAME=CYCLES')
    if mn in ('ret', 'retq'):
        return cost.get('ret', cost['branch_taken'])
    cls = fg.classify_a64 if arch == 'a64' else fg.classify_x86
    _, lat = cls(mn, ops)
    if lat not in cost:
        raise SystemExit(f'{mn} {ops}: class {lat} has no cost in profile {prof["key"]}')
    return cost[lat]


def ceiling(ins, prof, bounds, call_cost=None, trips=None):
    """{'U', 'blocks', 'edges', 'counts', 'loops', 'costs', ...}: the worst-path bound by IPET (z3 Optimize)"""
    import z3
    arch = prof['arch']
    call_cost = call_cost or {}
    blocks, edges = cfg(ins, arch)
    cond = COND_A64 if arch == 'a64' else re.compile(r'^j(?!mp)[a-z]+$')
    # cost of a block without its terminating branch, and the branch cost per edge
    bcost, ecost = [], []
    for s, e in blocks:
        c = 0
        for i in range(s, e + 1):
            a, mn, ops = ins[i]
            if i == e and (cond.match(mn) or mn in ('b', 'jmp')):
                continue
            c += ins_cost(prof, arch, mn, ops, call_cost, a)
        bcost.append(c)
    for s, d, kind in edges:
        ecost.append(bcost[s] + {'taken': prof['cost']['branch_taken'], 'jump': prof['cost']['branch_taken'],
                                 'fall': prof['cost']['branch_not_taken'] if cond.match(ins[blocks[s][1]][1]) else 0,
                                 'ret': 0}[kind])
    # a block with no outgoing edge cannot happen; every block's cost is charged on its out-edges
    x = [z3.Int(f'x{i}') for i in range(len(edges))]
    entry = z3.Int('entry')
    opt = z3.Optimize()
    cons = [entry == 1]
    for v in x:
        cons.append(v >= 0)
    for k in range(len(blocks)):
        inn = [x[i] for i, (s, d, _) in enumerate(edges) if d == k] + ([entry] if k == 0 else [])
        out = [x[i] for i, (s, d, _) in enumerate(edges) if s == k]
        cons.append(z3.Sum(inn) == z3.Sum(out) if inn else z3.Sum(out) == 0)
    loops = []
    be = back_edges(blocks, edges)
    by_addr = {ins[s][0]: k for k, (s, _) in enumerate(blocks)}
    if trips is not None and not bounds:
        if len({d for _, d, _ in be}) != 1:
            raise SystemExit(f'{len(be)} back edges: give --bound HEADER=N per loop header')
        bounds = {ins[blocks[be[0][1]][0]][0]: trips}
    for h_addr, n in bounds.items():
        if h_addr not in by_addr:
            raise SystemExit(f'--bound {h_addr:x}: not the start of a block; headers: '
                             + ', '.join(f'{ins[blocks[d][0]][0]:x}' for _, d, _ in be))
        h = by_addr[h_addr]
        tails = [s for s, d, _ in be if d == h]
        if not tails:
            raise SystemExit(f'--bound {h_addr:x}: no back edge to it')
        body = set()
        for t in tails:
            body |= loop_body(blocks, edges, h, t)
        inside_in = [i for i, (s, d, _) in enumerate(edges) if d == h and s in body]
        entry_in = [i for i, (s, d, _) in enumerate(edges) if d == h and s not in body]
        hin = [x[i] for i in inside_in + entry_in] + ([entry] if h == 0 else [])
        ent = [x[i] for i in entry_in] + ([entry] if h == 0 else [])
        cons.append(z3.Sum(hin) <= n * z3.Sum(ent))
        loops.append(dict(header=h, addr=h_addr, bound=n, body=sorted(body), entry_edges=entry_in, back_edges=inside_in))
    unbounded = {d for _, d, _ in be} - {l['header'] for l in loops}
    if unbounded:
        raise SystemExit('loops without a bound (give --bound HEADER=N): ' +
                         ', '.join(f'{ins[blocks[h][0]][0]:x}' for h in sorted(unbounded)))
    opt.add(*cons)
    obj = z3.Sum([c * v for c, v in zip(ecost, x)])
    hnd = opt.maximize(obj)
    if opt.check() != z3.sat:
        raise SystemExit('the flow constraints have no solution')
    m = opt.model()
    U = m.eval(obj).as_long()
    counts = [m.eval(v).as_long() for v in x]
    # worst cost of one trip round each loop: the most expensive cycle through the header within its body
    per_trip = {}
    for l in loops:
        best = 0
        for t in l['back_edges']:
            s0 = edges[t][0]
            # longest path header -> s0 inside the body (DAG once back edges are removed), then the back edge
            order = sorted(l['body'])
            dist = {l['header']: 0}
            for b in order:
                if b not in dist:
                    continue
                for i, (s, d, _) in enumerate(edges):
                    if s == b and d in l['body'] and d > s:
                        dist[d] = max(dist.get(d, -1), dist[b] + ecost[i])
            if s0 in dist:
                best = max(best, dist[s0] + ecost[t])
        per_trip[l['addr']] = best
    return dict(U=U, blocks=blocks, edges=edges, ecost=ecost, counts=counts, loops=loops, per_trip=per_trip,
                cons=cons, ins=ins)


def ceiling_lean(res, ns, title, prof):
    """core Lean: for every edge count vector satisfying the flow and bound constraints, cost <= U (omega)"""
    E = res['edges']
    xs = [f'x{i}' for i in range(len(E))]
    hyps = []
    nb = len(res['blocks'])
    for k in range(nb):
        inn = [f'x{i}' for i, (s, d, _) in enumerate(E) if d == k] + (['1'] if k == 0 else [])
        out = [f'x{i}' for i, (s, d, _) in enumerate(E) if s == k]
        hyps.append(f'({" + ".join(inn) or "0"} = {" + ".join(out) or "0"})')
    for l in res['loops']:
        hin = [f'x{i}' for i in l['back_edges'] + l['entry_edges']] + (['1'] if l['header'] == 0 else [])
        ent = [f'x{i}' for i in l['entry_edges']] + (['1'] if l['header'] == 0 else [])
        hyps.append(f'({" + ".join(hin)} ≤ {l["bound"]} * ({" + ".join(ent)}))')
    cost = ' + '.join(f'{c} * x{i}' for i, c in enumerate(res['ecost']) if c) or '0'
    L = ['/-', title, 'Generated by `python3 -m santa floorgen ceiling`. AI-assisted (Claude), human review required.', '',
         f'Core: {prof["name"]}.', f'Costs: {prof.get("cost_source", "")}', '',
         'x_i is how many times edge i is taken in a run (implicit path enumeration). Theorem 5.3 (proved on paper:',
         'the gaps between starts add up) turns the cost sum along the run into a bound on its cycles; this file',
         'proves that no edge-count vector the program can produce has a cost sum above the ceiling.', '']
    for i, (s, d, kind) in enumerate(E):
        a0 = res['ins'][res['blocks'][s][0]][0]
        dd = 'exit' if d == 'exit' else f'{res["ins"][res["blocks"][d][0]][0]:x}'
        L.append(f'  x{i}: block {a0:x} -> {dd} ({kind}), cost {res["ecost"][i]}')
    for l in res['loops']:
        L.append(f'  loop at {l["addr"]:x}: header runs at most {l["bound"]} times per entry; worst trip {res["per_trip"][l["addr"]]} cycles')
    L += ['-/', '', f'namespace {ns}', '',
          f'theorem ceiling ({" ".join(xs)} : Nat)']
    for h in hyps:
        L.append(f'    (_ : {h})')
    L.append(f'    : {cost} ≤ {res["U"]} := by')
    L.append('  omega')
    L += ['', f'end {ns}', '']
    return '\n'.join(L)


# ---------------------------------------------------------------- in-flight chains

def chains(rows, prof):
    """{latclass: dict(chains, ops_per_chain, ops, pipes, lat)} for carried accumulators: a register that an
    instruction both reads and writes, its class taken from those instructions"""
    arch = prof['arch']
    acc = {}
    count = {}
    for r in rows:
        d, u = fg.defs_uses(arch, r['mn'], r['ops'])
        count[r['latclass']] = count.get(r['latclass'], 0) + 1
        for reg in set(d) & set(u):
            acc.setdefault(reg, []).append(r)
    out = {}
    for reg, rs in acc.items():
        cls = rs[0]['latclass']
        if any(x['latclass'] != cls for x in rs) or cls in ('load', 'vload', 'store', 'branch'):
            continue
        o = out.setdefault(cls, dict(chains=0, ops_per_chain=0, regs=[], lat=rs[0]['lat'], res=rs[0]['res']))
        o['chains'] += 1
        o['ops_per_chain'] = max(o['ops_per_chain'], len(rs))
        o['regs'].append(reg)
    for cls, o in out.items():
        caps = [prof['resources'][k]['cap'] for k in o['res'] if k in prof['resources'] and k != 'issue']
        o['pipes'] = min(caps) if caps else prof['resources'].get('issue', {}).get('cap', 1)
        o['ops'] = count.get(cls, 0)
        o['need'] = o['pipes'] * o['lat']
        o['chain_cycles'] = o['ops_per_chain'] * o['lat']        # per iteration, the longest chain's latency
        o['pipe_cycles'] = Fraction(o['ops'], o['pipes'])         # per iteration, the class's pipes
    return out


def inflight_report(rows, tot, prof):
    ch = chains(rows, prof)
    top = max((Fraction(v, prof['resources'][k]['cap']) for k, v in tot.items() if k in prof['resources']), default=0)
    lines = []
    for cls, o in sorted(ch.items()):
        bound = o['chain_cycles']
        if bound > o['pipe_cycles'] and bound > top:
            share = o['pipe_cycles'] / bound
            lines.append(f'    {cls}: {o["chains"]} chain(s) of {o["ops_per_chain"]} op(s), needs {o["need"]} '
                         f'({o["pipes"]} pipes x latency {o["lat"]}): at most {share} of peak; '
                         f'the chains take {bound} cycles per iteration, the pipes {float(o["pipe_cycles"]):g}')
        else:
            lines.append(f'    {cls}: {o["chains"]} chain(s), ok ({o["pipes"]} x {o["lat"]} = {o["need"]} in flight is enough here)')
    return lines, ch


# ---------------------------------------------------------------- the dual vector

def dual(tot, prof, trips, entries=1):
    """y >= 0 with sum_k y_k cap_k <= 1 maximizing sum_k y_k T_k: one-hot 1/cap on the binding resource here
    (each class has fixed slots, so the LP's optimum is a vertex). Returned scaled to integers: (w, D, keys)
    with y = w / D."""
    R = prof['resources']
    keys = sorted(k for k in tot if k in R)
    slots = lambda k: tot[k] * trips - (entries if k == 'taken' else 0)
    best = max(keys, key=lambda k: Fraction(slots(k), R[k]['cap']))
    y = {k: (Fraction(1, R[k]['cap']) if k == best else Fraction(0)) for k in keys}
    D = 1
    for v in y.values():
        D = D * v.denominator // gcd(D, v.denominator)
    w = [int(y[k] * D) for k in keys]
    T = [slots(k) for k in keys]
    cap = [R[k]['cap'] for k in keys]
    F = -(-sum(a * b for a, b in zip(w, T)) // D)
    return dict(keys=keys, w=w, D=D, T=T, cap=cap, floor=F, binding=best)


def dual_lean(d, pn):
    dot = lambda a, b: ' + '.join(f'{x} * {y}' for x, y in zip(a, b))
    return [f'/-- `{pn}` dual certificate: y = w / {d["D"]} over ({", ".join(d["keys"])}); y . cap <= 1 per cycle,',
            f'and y . T rounded up is the floor {d["floor"]}. -/',
            f'theorem {pn}_dual : {dot(d["w"], d["cap"])} ≤ {d["D"]} ∧ {d["D"]} * {d["floor"] - 1} < {dot(d["w"], d["T"])} := by decide',
            '']


# ---------------------------------------------------------------- the branch row

FLAGSET = ('cmp', 'cmn', 'tst', 'subs', 'adds', 'ands', 'bics', 'ccmp', 'ccmn', 'fcmp', 'test', 'cmpq', 'cmpl', 'testq', 'testl')


def data_branches(rows, arch='a64'):
    """conditional branches in the body other than the last (the loop's own), whose condition depends on a
    value loaded in this iteration"""
    loaded = set()
    flags_from_load = False
    out = []
    for i, r in enumerate(rows):
        mn = r['mn']
        d, u = fg.defs_uses(arch, mn, r['ops'])
        tainted = mn.startswith('ld') or (arch == 'x86' and '(' in r['ops'] and not mn.startswith('j')) or any(x in loaded for x in u)
        if mn in FLAGSET or mn.startswith('cmp') or mn.startswith('test'):
            flags_from_load = tainted
        is_cond = (COND_A64.match(mn) if arch == 'a64' else re.match(r'^j(?!mp)[a-z]+$', mn))
        if is_cond and i != len(rows) - 1:
            dep = flags_from_load if mn.startswith('b.') or mn.startswith('j') else any(x in loaded for x in u)
            if dep:
                out.append(r)
        for x in d:
            if tainted:
                loaded.add(x)
            else:
                loaded.discard(x)
    return out


def branch_row(rows, prof, trips, rate=0.5):
    bp = prof.get('branch_penalty') or {}
    br = data_branches(rows, prof['arch'])
    pen = bp.get('cycles', 0)
    return dict(branches=br, count=len(br), penalty=pen, rate=rate, cycles=len(br) * trips * rate * pen,
                measured=bp.get('measured'), source=bp.get('source', 'no penalty in this profile'))


# ---------------------------------------------------------------- branchless candidates

FLAG_WRITERS = re.compile(r'^(cmp|cmn|tst|subs|adds|ands|bics|negs|ngcs|adcs|sbcs|ccmp|ccmn|fcmp)$')
FLAG_READERS = re.compile(r'^(b\..+|csel|csinc|csinv|csneg|cset|csetm|cinc|cinv|cneg|adc|sbc|adcs|sbcs|ccmp|ccmn|fcsel)$')
INVERT = {'eq': 'ne', 'ne': 'eq', 'cs': 'cc', 'hs': 'lo', 'cc': 'cs', 'lo': 'hs', 'mi': 'pl', 'pl': 'mi',
          'vs': 'vc', 'vc': 'vs', 'hi': 'ls', 'ls': 'hi', 'ge': 'lt', 'lt': 'ge', 'gt': 'le', 'le': 'gt'}
SCRATCH = ['x9', 'x10', 'x11', 'x12', 'x13', 'x14', 'x15', 'x16', 'x17']


def _regs(ops):
    return {('x' + r[1:]) for r in re.findall(r'\b[xw]\d+\b', ops)}


def branchless(ins, max_block=6):
    """[(description, original lines, candidate lines, verdict)] for hammocks and diamonds in a function"""
    from . import lift
    import z3
    blocks, edges = cfg(ins, 'a64')
    addr = {a: i for i, (a, _, _) in enumerate(ins)}
    used = set()
    for _, _, ops in ins:
        used |= _regs(ops)
    free = [r for r in SCRATCH if r not in used]
    out = []
    for i, (a, mn, ops) in enumerate(ins):
        if not mn.startswith('b.'):
            continue
        t = branch_target(ops)
        if t is None or t not in addr or addr[t] <= i:
            continue
        cc = mn[2:]
        if cc not in INVERT:
            continue
        j = addr[t]
        then = ins[i + 1:j]
        els, join = [], j
        if then and then[-1][1] == 'b':                    # a diamond: then-block ends in b JOIN, else-block runs to JOIN
            jt = branch_target(then[-1][2])
            if jt in addr and addr[jt] > j:
                els = ins[j:addr[jt]]
                then = then[:-1]
                join = addr[jt]
        if not then or len(then) > max_block or len(els) > max_block:
            continue
        sides = [then] + ([els] if els else [])
        bad = [x for s in sides for x in s if x[1] in ('ldr', 'ldrb', 'ldrh', 'ldp', 'str', 'strb', 'strh', 'stp', 'bl', 'blr', 'ret')
               or x[1].startswith('b') and x[1] not in ('bic',) or FLAG_WRITERS.match(x[1])]
        if bad:
            continue
        if any(addr.get(branch_target(o)) is not None and i < addr[branch_target(o)] < join and addr[branch_target(o)] not in (j, join)
               for _, m, o in ins if (m.startswith('b') and m != 'bic' and branch_target(o) is not None)):
            continue                                      # another branch lands inside the region
        try:
            mt = lift.lift([(k, f'{m} {o}') for k, (_, m, o) in enumerate(then)])
            me = lift.lift([(k, f'{m} {o}') for k, (_, m, o) in enumerate(els)]) if els else lift.Machine()
        except lift.Unsupported:
            continue
        written = sorted(set(mt.regs) | set(me.regs), key=lambda r: int(r[1:]))
        written = [r for r in written if not (r in mt.inputs and mt.regs.get(r) == ('var', r) and me.regs.get(r, ('var', r)) == ('var', r))]
        need = len(written) * (2 if els else 1)
        if need > len(free):
            continue
        # the candidate: each side computed into scratch registers (its own writes renamed), then one csel per register
        def rename(side, names):
            ren, lines = {}, []
            for _, m, o in side:
                def sub(mo, ren=ren):
                    r = mo.group(0)
                    n = 'x' + r[1:]
                    return (r[0] + ren[n][1:]) if n in ren else r
                parts = o.split(',', 1)
                src = re.sub(r'\b[xw]\d+\b', sub, parts[1]) if len(parts) > 1 else ''
                dreg = parts[0].strip()
                dn = 'x' + dreg[1:] if re.match(r'^[xw]\d+$', dreg) else None
                if dn in names:
                    ren[dn] = names[dn]
                    dreg = dreg[0] + names[dn][1:]
                lines.append(f'{m} {dreg}' + (f', {src.strip()}' if src else ''))
            return lines
        fr = iter(free)
        tn = {r: next(fr) for r in written}
        en = {r: next(fr) for r in written} if els else {}
        cand = rename(then, tn) + (rename(els, en) if els else [])
        # the branch is taken (cond true) -> skip `then` (keep r, or take the else value)
        for r in written:
            keep = en[r] if els else r
            cand.append(f'csel {r}, {keep}, {tn[r]}, {cc}')
        # check with z3: for every register the region may change, both paths agree under either condition
        try:
            mc = lift.lift([(k, l) for k, l in enumerate(rename(then, tn) + (rename(els, en) if els else []))])
        except lift.Unsupported:
            continue
        names = set()
        for mach in (mt, me, mc):
            names |= set(mach.inputs)
        env = {n: z3.BitVec(n, 64) for n in names | set(written)}
        c = z3.Bool('cond')
        s = z3.Solver()
        diff = []
        for r in written:
            orig_t = lift.to_z3(mt.regs.get(r, ('var', r)), env)
            orig_e = lift.to_z3(me.regs.get(r, ('var', r)), env)
            new_t = lift.to_z3(mc.regs.get(tn[r], ('var', tn[r])), env)
            new_e = lift.to_z3(mc.regs.get(en[r], ('var', en[r])), env) if els else env[r]
            diff.append(z3.If(c, orig_e, orig_t) != z3.If(c, new_e, new_t))
        # and the scratch registers must not be read before written in the candidate
        clean = not (set(mc.inputs) & set(free))
        s.add(z3.Or(*diff))
        verdict = 'verified by z3' if clean and s.check() == z3.unsat else 'FAILED'
        # flags must still be valid at each csel: no flag writer in the region (refused above), so they are
        kind = 'diamond' if els else 'hammock'
        orig = [f'{a:x}: {mn} {ops}'] + [f'{x[0]:x}: {x[1]} {x[2]}' for x in ins[i + 1:join]]
        out.append(dict(kind=kind, at=a, cond=cc, original=orig, candidate=cand, verdict=verdict, written=written))
    return out


# ---------------------------------------------------------------- chains through memory (perf-book Ch 12, memory order violations)

def _mem_a64(ops):
    m = re.search(r'\[([^\]]*)\]', ops)
    return m.group(1).replace(' ', '') if m else None


def memchains(rows, arch='a64'):
    """read-modify-write of one address in the loop body: [(load row, store row, address, ops between)]. When
    consecutive iterations hit the same address (a histogram's equal keys), each update waits for the previous
    store to reach the next load: a carried chain through memory that the register recurrence does not see."""
    out = []
    if arch == 'a64':
        for i, r in enumerate(rows):
            if not (r['mn'].startswith('ldr') or r['mn'].startswith('ldur')):
                continue
            addr = _mem_a64(r['ops'])
            if not addr or '!' in r['ops'] or re.search(r'\],', r['ops']):
                continue
            dst = fg.regs_a64(fg.split_ops(r['ops'])[0])
            areg = set(re.findall(r'\b[xw]\d+\b|\bsp\b', addr))
            areg = {('x' + a[1:]) if a[0] == 'w' else a for a in areg}
            tainted = set(dst)
            for j in range(i + 1, len(rows)):
                s = rows[j]
                d, u = fg.defs_uses(arch, s['mn'], s['ops'])
                if s['mn'].startswith('st') and _mem_a64(s['ops']) == addr:
                    val = fg.regs_a64(fg.split_ops(s['ops'])[0])
                    if set(val) & tainted:
                        out.append((r, s, addr, j - i - 1))
                    break
                if set(d) & areg:
                    break
                if set(u) & tainted:
                    tainted |= set(d)
    else:
        for i, r in enumerate(rows):
            o = fg.split_ops(r['ops'])
            if o and '(' in o[-1] and not r['mn'].startswith('mov') and not r['mn'].startswith('vmov') \
                    and not r['mn'].startswith('cmp') and not r['mn'].startswith('test'):
                out.append((r, r, o[-1].replace(' ', ''), 0))      # add/inc/sub to memory: load + op + store in one
                continue
            if r['mn'].startswith('mov') and o and '(' in o[0]:
                addr, dst = o[0].replace(' ', ''), fg.regs_x86(o[-1])
                tainted = set(dst)
                for j in range(i + 1, len(rows)):
                    s = rows[j]; so = fg.split_ops(s['ops'])
                    if s['mn'].startswith('mov') and so and so[-1].replace(' ', '') == addr:
                        if set(fg.regs_x86(so[0])) & tainted:
                            out.append((r, s, addr, j - i - 1))
                        break
                    d, u = fg.defs_uses(arch, s['mn'], s['ops'])
                    if set(u) & tainted:
                        tainted |= set(d)
    return out


def memchain_report(rows, tot, prof, trips):
    """lines: the chain, its cost when every iteration hits one address, and the number of partial tables that
    hides it (enough independent chains to cover the forward latency at the loop's resource floor)"""
    mc = memchains(rows, prof['arch'])
    if not mc:
        return []
    sf = (prof.get('store_forward') or {})
    L = sf.get('cycles')
    R = prof['resources']
    per_iter = max((Fraction(v, R[k]['cap']) for k, v in tot.items() if k in R), default=Fraction(1))
    lines = []
    for ld, st, addr, between in mc:
        if L:
            k = max(2, -(-int(L) // max(1, int(-(-per_iter // 1)))))
            k = 1 << (k - 1).bit_length()                  # a power of two: the tables index by i & (k - 1)
            lines.append(f'    {ld["addr"]:x}..{st["addr"]:x}: read-modify-write of [{addr}] ({between} op(s) between): when '
                         f'consecutive iterations hit one address each waits about {L} cycles for store-to-load forwarding '
                         f'({sf.get("source", "")}): worst input about {L * trips:.0f} cycles against the floor; '
                         f'{k} partial tables (iteration i updates table i & {k - 1}, summed at the end) hide it, if {k} copies of the '
                         f'table still fit in L1: the copies multiply its footprint and the merge reads them all (a 64K-entry '
                         f'table measured slower split than not on noisy input)')
        else:
            lines.append(f'    {ld["addr"]:x}..{st["addr"]:x}: read-modify-write of [{addr}]: a carried chain through memory on '
                         f'repeated addresses (no store-forward latency in this profile)')
    return lines


# ---------------------------------------------------------------- unfusing a multiply-add on the chain (perf-book Ch 12)

def unfuse(rows, prof):
    """carried accumulators whose chain runs through a fused multiply-add (the accumulator is the addend): a
    separate multiply (off the chain) and add shortens the chain from the fused latency to the add's. Exact for
    integer madd; for floating point the rounding changes (one rounding becomes two)."""
    out = []
    lat = prof['latency']
    for cls, o in chains(rows, prof).items():
        if cls in ('fma', 'madd', 'simd_mul') and o['ops_per_chain'] >= 1:
            add = lat.get('fp', 3) if cls == 'fma' else lat.get('alu', 1) if cls == 'madd' else lat.get('simd', 2)
            if add < o['lat']:
                out.append(dict(cls=cls, chains=o['chains'], regs=o['regs'], fused=o['lat'], add=add,
                                exact=cls != 'fma', ops_per_chain=o['ops_per_chain']))
    return out


def unfuse_report(rows, prof, trips):
    lines = []
    for u in unfuse(rows, prof):
        before = u['fused'] * u['ops_per_chain']
        after = u['add'] * u['ops_per_chain']
        lines.append(f'    {u["cls"]} accumulator(s) {", ".join(u["regs"])}: the chain waits {u["fused"]} cycles per fused op; '
                     f'as a multiply then an add, {u["add"]}: {before} -> {after} cycles per iteration on the chain'
                     + (' (exact: integer)' if u['exact'] else ' (changes rounding: one rounding becomes two; check with '
                        'santa fpexact or allow it with -ffp-contract=off on this loop)'))
    return lines
