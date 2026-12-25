# AI-assisted (Claude), human review required. Maps on small sets inside santa: fsm above 16 states (rank), fsm --gpu (the monoid), jump --map (cycles and tails), shuffle monoid.
import itertools
import math
import os
import random
import shutil

import pytest

from santa import shuffle as S

PY = r"""#include <stdint.h>
/* Python's comments and strings, 18 states */
uint8_t step(uint8_t s, uint8_t b) {
  if (s == 0) return b == '#' ? 1 : b == '\'' ? 2 : b == '"' ? 10 : 0;
  if (s == 1) return b == '\n' ? 0 : 1;
  uint8_t o = s < 10 ? 2 : 10, q = o == 2 ? '\'' : '"';
  switch (s - o) { case 0: return b == q ? o + 1 : b == '\n' ? 0 : b == '\\' ? o + 3 : o + 2; case 1: return b == q ? o + 4 : step(0, b); case 2: return b == q || b == '\n' ? 0 : b == '\\' ? o + 3 : o + 2;
    case 3: return o + 2; case 4: return b == q ? o + 6 : b == '\\' ? o + 5 : o + 4; case 5: return o + 4; case 6: return b == q ? o + 7 : b == '\\' ? o + 5 : o + 4; default: return b == q ? 0 : b == '\\' ? o + 5 : o + 4; } }
int code(uint8_t s) { return s == 0; }
"""

CLEX = r"""#include <stdint.h>
/* C: 0 code 1 slash 2 line 3 line\ 4 block 5 block* 6 str 7 str\ 8 chr 9 chr\ */
uint8_t step(uint8_t s, uint8_t b) { switch (s) { case 0: return b == '/' ? 1 : b == '"' ? 6 : b == '\'' ? 8 : 0; case 1: return b == '/' ? 2 : b == '*' ? 4 : b == '"' ? 6 : b == '\'' ? 8 : 0;
 case 2: return b == '\n' ? 0 : b == '\\' ? 3 : 2; case 3: return 2; case 4: return b == '*' ? 5 : 4; case 5: return b == '/' ? 0 : b == '*' ? 5 : 4;
 case 6: return b == '"' || b == '\n' ? 0 : b == '\\' ? 7 : 6; case 7: return 6; case 8: return b == '\'' || b == '\n' ? 0 : b == '\\' ? 9 : 8; default: return 8; } }
"""


def random_machine(r, n, rank, kinds):
    maps = []
    for _ in range(kinds):
        im = r.sample(range(n), r.randint(1, rank))
        maps.append([r.choice(im) for _ in range(n)])
    return [maps[r.randrange(kinds)] for _ in range(256)]


def test_shuffle_monoid_against_plain_search():
    isa = S.neon()
    only = ['zip1', 'rev64']
    gens = [g for _, g in S.monoid_generators(isa, only)]
    seen, level, d = {tuple(range(16))}, [tuple(range(16))], {tuple(range(16)): 0}
    while level:
        nxt = []
        for v in level:
            for g in gens:
                w = tuple(16 if j == 16 else v[j] for j in g)
                if w not in d:
                    d[w] = d[v] + 1
                    nxt.append(w)
        level = nxt
    r = S.monoid_report(isa, None, only)
    assert r['complete'] and r['size'] == len(d) and r['depth'] == max(d.values()) and sum(r['by_rank'].values()) == len(d)
    rnd = random.Random(2)
    for w in rnd.sample(sorted(d), 25):
        r = S.monoid_report(isa, list(w), only)
        assert len(r['path']) == d[w]
    names = dict(S.monoid_generators(isa, only))
    v = tuple(range(16))
    for p in r['path']:
        v = tuple(v[j] for j in names[p])
    assert v == w
    out = 0
    for _ in range(40):
        w = tuple(rnd.randrange(16) for _ in range(16))
        r = S.monoid_report(isa, list(w), only)
        assert (r['path'] is None) == (w not in d) and (w in d or r['complete'])
        out += w not in d
    assert out > 30

