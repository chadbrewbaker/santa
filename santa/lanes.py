"""santa lanes: exhaustive searches over NEON 8-bit lane programs (santa/grammars/neon8.py), for toys 6 and 8.

The setting (restated): six colours r o y g b v, stored as their ASCII letters, sit on a cycle in the order
o y g b v r (`rot` o 1, y 2, g 3, b 4, v 5, r 6). A walk over a string of colours costs a lap at every step
to a colour whose rot is at most the current one's. A 16-letter block is processed lane by lane, and `ext`
hands each lane the previous letter, so a lane only ever sees the pair (previous, current): 36 pairs. A
block is correct exactly when it is correct on those 36 pairs, so these searches are exact for their grammar.

  santa lanes order     Search A (toy 6): every single instruction, with every constant in a register, that
                        maps the six letters to bytes in cycle order: ascending from some colour, descending
                        from some colour, and ascending from orange (what a minimum over rot needs).
  santa lanes block     Search B (toy 8): blocks [map] -> ext -> [combine] -> accumulate (or a fused
                        accumulate taking both lanes), the map at most one instruction. A block is correct
                        when every lane adds a * lap(p, c) + G(c) - G(p) + e (mod 256) for some a != 0, some
                        function G and some constant e: the G terms cancel over a string, so the counter
                        determines the laps. Reports the fewest instructions and every shape tried.

Constants live in registers set up before the loop, so a constant operand costs nothing per block.
AI-assisted (Claude), human review required.
"""
import argparse
import itertools
import sys
import time

from .grammars import neon8

CYCLE = 'oygbvr'
ROT = {c: i + 1 for i, c in enumerate(CYCLE)}
LET = [ord(c) for c in CYCLE]


# ---------------------------------------------------------------- the one-instruction maps

def maps():
    """Every one-instruction map of a lane x, with constants in registers: yields (text, values on o y g b v r).
    Forms: op(x, c), op(c, x), op(x), op(x, #k), acc(c1, x, c2), acc(c1, c2, x), acc(x, c1, c2),
    acc#(c, x, #k), acc#(x, c, #k)."""
    for name, kind, f in neon8.forms():
        if kind == 'B':
            for c in range(256):
                yield f'{name} x, #{c}', tuple(f(x, c) for x in LET)
                yield f'{name} #{c}, x', tuple(f(c, x) for x in LET)
        elif kind in ('U', 'I'):
            yield f'{name} x' if kind == 'U' else name.replace(' #', ' x, #'), tuple(f(x) for x in LET)
        elif kind == 'A':
            for c1 in range(256):
                for c2 in range(256):
                    yield f'{name} d=#{c1}, x, #{c2}', tuple(f(c1, x, c2) for x in LET)
                    yield f'{name} d=#{c1}, #{c2}, x', tuple(f(c1, c2, x) for x in LET)
                    yield f'{name} d=x, #{c1}, #{c2}', tuple(f(x, c1, c2) for x in LET)
        else:
            base, _, k = name.partition(' #')
            for c in range(256):
                yield f'{base} d=#{c}, x, #{k}', tuple(f(c, x) for x in LET)
                yield f'{base} d=x, #{c}, #{k}', tuple(f(x, c) for x in LET)


def cyclic(vals, descending=False, start=None):
    """True if the values, listed in cycle order o y g b v r, strictly increase (or decrease) around the cycle
    from some colour (or from `start`)."""
    starts = [CYCLE.index(start)] if start else range(6)
    for s in starts:
        v = [vals[(s + i) % 6] for i in range(6)]
        if all((v[i] > v[i + 1]) if descending else (v[i] < v[i + 1]) for i in range(5)):
            return True
    return False


def search_order():
    t0 = time.time()
    n = 0
    hits = {'ascending from some colour': [], 'descending from some colour': [], 'ascending from orange': []}
    for text, v in maps():
        n += 1
        if cyclic(v):
            hits['ascending from some colour'].append((text, v))
        if cyclic(v, descending=True):
            hits['descending from some colour'].append((text, v))
        if cyclic(v, start='o'):
            hits['ascending from orange'].append((text, v))
    return n, hits, time.time() - t0


# ---------------------------------------------------------------- blocks

PAIRS = [(p, c) for p in range(6) for c in range(6)]           # indices into CYCLE: (previous, current)
LAP = [1 if ROT[CYCLE[c]] <= ROT[CYCLE[p]] else 0 for p, c in PAIRS]


def counts_laps(d):
    """d: the 36 deltas (mod 256), in PAIRS order. True if d = a*lap + G(c) - G(p) + e with a != 0.
    On the diagonal lap = 1, so d(x, x) = a + e for every x; for p != c exactly one of (p, c), (c, p) is a lap,
    so d(p, c) + d(c, p) = a + 2e: a and e follow, then G, then every pair is checked."""
    k = d[0]                                                     # d(o, o) = a + e
    for x in range(1, 6):
        if d[x * 6 + x] != k:
            return False
    s = (d[0 * 6 + 1] + d[1 * 6 + 0]) & 255                      # a + 2e
    e = (s - k) & 255
    a = (k - e) & 255
    if a == 0:
        return False
    G = [0] * 6
    for c in range(1, 6):                                        # G(o) = 0; pair (o, c)
        G[c] = (d[c] - a * LAP[c] - e) & 255
    for i, (p, c) in enumerate(PAIRS):
        if d[i] != (a * LAP[i] + G[c] - G[p] + e) & 255:
            return False
    return True


def binary_forms():
    """Combines and fused accumulates: one instruction reading the previous and current lanes (P, C).
    Yields (text, f(P, C) -> value, kind) with kind 'combine' (a value to accumulate) or 'fused' (the
    accumulator's delta, independent of the accumulator)."""
    for name, kind, f in neon8.forms():
        if kind == 'B':
            yield f'{name} P, C', (lambda f: lambda P, C: f(P, C))(f), 'combine'
            yield f'{name} C, P', (lambda f: lambda P, C: f(C, P))(f), 'combine'
        elif kind == 'A':
            for c in range(256):                                 # a constant accumulator register: a combine
                yield f'{name} d=#{c}, P, C', (lambda f, c: lambda P, C: f(c, P, C))(f, c), 'combine'
                yield f'{name} d=#{c}, C, P', (lambda f, c: lambda P, C: f(c, C, P))(f, c), 'combine'
            if name != 'bsl':                                    # acc + g(P, C): fused, delta independent of acc
                yield f'{name} acc, P, C', (lambda f: lambda P, C: f(0, P, C))(f), 'fused'
                yield f'{name} acc, C, P', (lambda f: lambda P, C: f(0, C, P))(f), 'fused'
        elif kind == 'AI':
            base, _, k = name.partition(' #')
            for c in range(256):
                yield f'{base} d=#{c}, P, #{k} (C unused)', None, 'skip'


def accumulates():
    """acc' = acc + phi(h): every accumulate form whose delta does not depend on acc, as (text, phi table)."""
    out = [('add acc, acc, h', bytes(range(256))), ('sub acc, acc, h', bytes((-h) & 255 for h in range(256)))]
    for name, kind, f in neon8.forms():
        if kind == 'AI':
            phi = bytes(f(0, h) for h in range(256))
            if all(f(acc, h) == (acc + phi[h]) & 255 for acc in range(0, 256, 17) for h in range(256)):
                out.append((f'{name.replace(" #", " acc, h, #")}', phi))
        elif kind == 'A' and name != 'bsl':
            for c in range(256):
                phi = bytes(f(0, h, c) for h in range(256))
                out.append((f'{name} acc, h, #{c}', phi))
                phi2 = bytes(f(0, c, h) for h in range(256))
                if phi2 != phi:
                    out.append((f'{name} acc, #{c}, h', phi2))
    seen, uniq = set(), []
    for t, phi in out:
        if phi not in seen:
            seen.add(phi); uniq.append((t, phi))
    return uniq


def search_block():
    """Exact for 2 and 3 instructions over the whole grammar; for 4, every map x binary combine (both operand
    orders) x {add, sub} (enough to exhibit and count the 4-instruction blocks of the classic shape).
    Maps that are not one-to-one on the six letters are skipped: if two letters map to the same byte, the
    pairs between them look like the diagonal, which forces a = 0 (see counts_laps)."""
    import operator
    t0 = time.time()
    raw = tuple(LET)
    mp = {raw: 'no map (raw letters)'}
    for text, v in maps():
        if len(set(v)) == 6:
            mp.setdefault(v, text)
    combs = [(t, f, k) for t, f, k in binary_forms() if k != 'skip']
    accs = accumulates()
    tables = {}
    for name, kind, f in neon8.forms():
        if kind == 'B':
            tables[name] = neon8.table(f, 'B')
    stats = {'one-to-one maps': len(mp) - 1, 'combine forms': sum(k == 'combine' for _, _, k in combs),
             'fused forms': sum(k == 'fused' for _, _, k in combs), 'accumulate forms (distinct deltas)': len(accs)}
    found = {2: [], 3: [], 4: []}
    tried = {2: 0, 3: 0, 4: 0}
    # 2 and 3 instructions: [map] ext fused, and ext combine accumulate (no map)
    for v, mtext in mp.items():
        mcost = 0 if v == raw else 1
        for ctext, f, kind in combs:
            if kind != 'fused':
                continue
            tried[2 + mcost] += 1
            if counts_laps(tuple(f(v[p], v[c]) for p, c in PAIRS)):
                found[2 + mcost].append(f'{mtext}; ext; {ctext}')
    for ctext, f, kind in combs:
        if kind != 'combine':
            continue
        h = bytes(f(raw[p], raw[c]) for p, c in PAIRS)
        for atext, phi in accs:
            tried[3] += 1
            if counts_laps(h.translate(phi)):
                found[3].append(f'no map; ext; {ctext}; {atext}')
    # 4 instructions: map ext combine accumulate, the combine binary and the accumulate add or sub
    neg = bytes((-x) & 255 for x in range(256))
    for v, mtext in mp.items():
        if v == raw:
            continue
        idx_pc = operator.itemgetter(*[v[p] * 256 + v[c] for p, c in PAIRS])
        idx_cp = operator.itemgetter(*[v[c] * 256 + v[p] for p, c in PAIRS])
        for name, T in tables.items():
            for order, get in (('P, C', idx_pc), ('C, P', idx_cp)):
                h = bytes(get(T))
                for atext, d in (('add acc, acc, h', h), ('sub acc, acc, h', h.translate(neg))):
                    tried[4] += 1
                    if counts_laps(d):
                        found[4].append(f'{mtext}; ext; {name} {order}; {atext}')
    return stats, tried, found, time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa lanes')
    ap.add_argument('cmd', choices=['order', 'block'])
    ap.add_argument('--show', type=int, default=10)
    a = ap.parse_args(argv)
    sz = neon8.size()
    print(f'grammar: neon8, {sz["instructions"]} instructions, {sz["forms"]} forms (santa grammar check neon8), '
          f'constants in registers')
    if a.cmd == 'order':
        n, hits, sec = search_order()
        print(f'search A: {n:,} one-instruction maps of the six letters ({sec:.1f} s)')
        for k, v in hits.items():
            texts = sorted({t for t, _ in v})
            print(f'  {k}: {len(texts)}' + (': ' + ', '.join(texts[:a.show]) if texts else ' (none)'))
            for t, vals in v[:3]:
                print(f'      {t}: o y g b v r -> {", ".join(map(str, vals))}')
        return 0
    stats, tried, found, sec = search_block()
    print('search B: ' + '; '.join(f'{k} {v:,}' for k, v in stats.items()) + f' ({sec:.0f} s)')
    scope = {2: 'every block (exact)', 3: 'every block (exact)',
             4: 'maps x binary combines x {add, sub} only'}
    for L in (2, 3, 4):
        print(f'  {L} instructions ({scope[L]}): {tried[L]:,} blocks tried, {len(found[L])} correct')
        for t in found[L][:a.show]:
            print(f'      {t}')
    least = min([L for L in (2, 3, 4) if found[L]], default=None)
    print(f'fewest instructions per block: {least}' if least else 'no correct block of 4 or fewer')
    return 0


if __name__ == '__main__':
    sys.exit(main())
