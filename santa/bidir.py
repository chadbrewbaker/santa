"""Meet-in-the-middle shuffle search (feature 3): forward from the inputs, backward from the target, joined.

A forward state is the set of registers built so far (as santa shuffle's search). A backward state is a set
of requirements: partial rows (byte position -> token) that registers must hold. Going backward through a
fixed shuffle turns one requirement into requirements on its sources: each required output byte names the
source byte that must hold it, and the rest become don't-care. A forward state at depth f joins a backward
state at depth b when every requirement is met by one of its registers; the program then has at most f + b
instructions and is replayed from the inputs to confirm it.

What it claims. A program found is checked by replay, as in the one-way search. A length with nothing found is
not claimed impossible here: the backward side treats its requirements as independent (a value shared by two
of them is built twice), so the exhaustive claims stay with the one-way search.

    python3 -m santa shuffle search --isa avx512 --preset prev-byte --bidirectional [--split B]
AI-assisted (Claude), human review required.
"""
import itertools
import time

from .shuffle import ZERO


def back_step(op, req, V):
    """The source requirements of a fixed op for one requirement (a frozenset of (pos, token)); None if the op
    cannot produce it (it zeroes a byte that must hold a token, or needs one source byte to hold two)."""
    px, py = {}, {}
    for i, t in req:
        c = op.imap[i]
        if c < 0:
            if t != ZERO:
                return None
            continue
        d, k = (px, c) if c < V else (py, c - V)
        if d.setdefault(k, t) != t:
            return None
    out = [frozenset(px.items())] if px else []
    if op.nsrc == 2 and py:
        out.append(frozenset(py.items()))
    return out


def met(req, regs_items):
    return any(req <= it for it in regs_items)


def search(isa, inputs, target, max_len=4, split=None, max_states=500_000, log=print):
    t0 = time.time()
    V = isa.V
    fixed = [op for op in isa.ops if op.kind == 'fixed']
    goal = frozenset((i, t) for i, t in enumerate(target) if t is not None)
    start = tuple(tuple(v) for v in inputs)
    B = split if split is not None else (max_len + 1) // 2
    Fmax = max_len - B                                  # the forward side never goes deeper than this
    # backward levels: depth b -> {frozenset of requirements: steps}, steps = [(op, req)] from the goal down
    back = {0: {frozenset([goal]): []}}
    for b in range(1, B + 1):
        nxt = {}
        for reqs, steps in back[b - 1].items():
            for r in reqs:
                rest = reqs - {r}
                for op in fixed:
                    srcs = back_step(op, r, V)
                    if srcs is None:
                        continue
                    key = frozenset(rest | set(srcs))
                    if key not in nxt:
                        nxt[key] = steps + [(op, r, tuple(srcs))]
                        if len(nxt) > max_states:
                            raise RuntimeError(f'backward frontier over {max_states} at depth {b}')
        back[b] = nxt
        log(f'  backward depth {b}: {len(nxt):,} requirement sets')
    fwd = {0: {frozenset(start): (start, [])}}
    sizes = {'forward': [1], 'backward': [len(back[b]) for b in range(B + 1)]}
    for L in range(1, max_len + 1):
        for b in range(min(B, L), -1, -1):
            f = L - b
            if f > Fmax:
                continue
            while f not in fwd:
                prev = fwd[max(fwd)]
                nxt = {}
                for values, steps in prev.values():
                    n = len(values)
                    for op in fixed:
                        pairs = ((x, None) for x in range(n)) if op.nsrc == 1 else itertools.product(range(n), repeat=2)
                        for x, y in pairs:
                            v = op.apply(values[x], None if y is None else values[y])
                            if v in values:
                                continue
                            key = frozenset(values + (v,))
                            if key not in nxt:
                                nxt[key] = (values + (v,), steps + [(op, x, y)])
                                if len(nxt) > max_states:
                                    raise RuntimeError(f'forward frontier over {max_states} at depth {max(fwd) + 1}')
                fwd[max(fwd) + 1] = nxt
                sizes['forward'].append(len(nxt))
                log(f'  forward depth {max(fwd)}: {len(nxt):,} states')
            for values, steps in fwd[f].values():
                items = [frozenset(enumerate(v)) for v in values]
                for reqs, bsteps in back[b].items():
                    if all(met(r, items) for r in reqs):
                        return {'length': L, 'forward': f, 'backward': b, 'fsteps': steps, 'bsteps': bsteps,
                                'values': values, 'sizes': sizes, 'seconds': time.time() - t0}
    return {'length': None, 'sizes': sizes, 'seconds': time.time() - t0}


def realize(isa, res, target):
    """Turn a join into a straight-line program and replay it: forward steps, then the backward ops from the
    deepest requirement up, each reading the register that meets each of its source requirements."""
    regs = list(res['values'])
    prog = list(res['fsteps'])
    have = {}                                          # requirement -> register index

    def find(req):
        if req in have:
            return have[req]
        for i, v in enumerate(regs):
            if req <= frozenset(enumerate(v)):
                return i
        return None
    for op, req, srcs in reversed(res['bsteps']):
        idx = [find(s) for s in srcs]
        if any(i is None for i in idx):
            return None
        x = idx[0]
        y = idx[1] if len(idx) > 1 else (x if op.nsrc == 2 else None)
        v = op.apply(regs[x], None if y is None else regs[y])
        regs.append(v)
        prog.append((op, x, y))
        have[req] = len(regs) - 1
    final = regs[-1] if res['bsteps'] else next(v for v in regs if all(t is None or v[i] == t for i, t in enumerate(target)))
    ok = all(t is None or final[i] == t for i, t in enumerate(target))
    return prog, ok
