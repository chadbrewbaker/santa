# AI-assisted (Claude), human review required. NEON 8-bit grammar, the lane searches, the toys file.
import json
import os

from santa import lanes
from santa.grammars import neon8
from santa.toys import load


def test_model_spot_checks():
    B = neon8.BINARY
    assert B['pmul'](0x6f, 25) == 231 and B['pmul'](ord('r'), 25) == 194       # the book's map
    assert B['ushl'](0x80, 0xff) == 0x40 and B['sshl'](0x80, 0xff) == 0xc0     # shift right by 1 (b = -1)
    assert B['urshl'](3, 0xff) == 2 and B['srshl'](0xff, 0xff) == 0             # rounding
    assert B['sqadd'](0x7f, 1) == 0x7f and B['uqsub'](1, 2) == 0
    assert neon8.UNARY['cls'](0) == 7 and neon8.UNARY['clz'](0) == 8 and neon8.UNARY['abs'](0x80) == 0x80


def test_counts_laps():
    lap = [l for l in lanes.LAP]
    assert lanes.counts_laps(tuple((5 * l + 9) & 255 for l in lap))
    assert not lanes.counts_laps(tuple(0 for _ in lap))                        # a = 0
    g = [0, 3, 7, 1, 250, 9]
    assert lanes.counts_laps(tuple((255 * lanes.LAP[i] + g[c] - g[p]) & 255 for i, (p, c) in enumerate(lanes.PAIRS)))


def test_pmul25_orders_the_cycle():
    v = tuple(neon8.BINARY['pmul'](x, 25) for x in lanes.LET)
    assert lanes.cyclic(v) and not lanes.cyclic(v, start='o')


def test_expected_toys_file():
    toys = load()
    ids = [t['id'] for t in toys]
    assert len(ids) == len(set(ids)) and {'6', '8'} <= set(ids)
    assert all(t['expect'] and t['argv'] for t in toys)
