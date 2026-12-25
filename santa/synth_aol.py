# AI-assisted (Claude), human review required. Moved from costkit (costkit/synth_aol.py, 2026-12-09).
"""Synthesis specs for the toys: lane-level identities from Advent of Lean kernels (days 1-9), restated in
SANTA's own words (no puzzle text), registered into synth.SPECS."""
import itertools

DIG = [0x30 + i for i in range(10)]


def _d01_dom():
    for a, b, c in itertools.product(DIG, repeat=3):
        yield (a | b << 8 | c << 16 | 0x0a << 24,)


def _d01_id(w):
    a, b, c = w & 255, (w >> 8) & 255, (w >> 16) & 255
    return 100 * (a - 48) + 10 * (b - 48) + (c - 48)


def _d02_dom():
    for ch in b'oygbvr':
        yield (ch,)


ROT = {ord('o'): 1, ord('y'): 2, ord('g'): 3, ord('b'): 4, ord('v'): 5, ord('r'): 6}

CELLS = b'roygbv?'


def _d04_dom():
    for x, y in itertools.product(CELLS, repeat=2):
        yield (x, y)


def _d04_conf(x, y):
    return 0x80 if (x != ord('?') and y != ord('?') and x != y) else 0


def _d03_dom():
    for a in range(256):
        for b in range(256):
            yield (a, b)


def _d05_oct_dom():
    for v in range(4096):
        yield (v,)


def _d05_oct(v):
    d1, d2, d3 = (v >> 3) & 7, (v >> 6) & 7, (v >> 9) & 7
    return v + 2 * d1 + 36 * d2 + 488 * d3



def _d08_dom():
    # (n, q) with q in step n's copy: tri(n - 1) <= q < tri(n), for n = 1 .. 120 (7260 points)
    for n in range(1, 121):
        for q in range((n - 1) * n // 2, n * (n + 1) // 2):
            yield (n, q)


def _d09_dom():
    for a, b, c, d in itertools.product(range(2), repeat=4):
        yield (a, b, c, d)


def _th2(a, b, c, d):
    return int(a + b + c + d >= 2)


P13 = (1 << 13) - 1


def _d07_mof_dom():
    # |v| < 2^13 as a 16-bit two's-complement word
    for v in range(-P13, P13 + 1):
        yield (v & 0xffff,)


def _d07_mof(w):
    v = w - 0x10000 if w & 0x8000 else w
    return (v if v >= 0 else P13 + v) & 0xffff


def _d11_pair_dom():
    for a, b in itertools.product(DIG, repeat=2):
        yield (a | b << 8,)


def _d11_acc_dom():
    for v in range(0, 656, 7):
        for t in range(100):
            yield (v, t)


SPECS_AOL = {
    # 2026-12-14 (santa all, phase 6 specs for the days that had none)
    'd07-mof': {'inputs': 1, 'width': 16, 'py': _d07_mof, 'domain': _d07_mof_dom, 'names': ['v'], 'ops': 'add,sub,and,or,xor,andn,not,shli,shri,sari',
                'doc': 'Day 7: a signed v with |v| < p into [0, p], p = 2^13 - 1 (the mod-p lift mof, at width 16)'},
    'd11-pair': {'inputs': 1, 'width': 16, 'py': lambda w: 10 * ((w & 255) - 48) + ((w >> 8) - 48), 'care': 0x7f,
                 'domain': _d11_pair_dom, 'names': ['w'],
                 'doc': 'Day 11: two digit bytes "ab" (a at byte 0) -> 10a + b (num2\'s step)'},
    'd11-acc': {'inputs': 2, 'width': 16, 'carried': [0], 'py': lambda v, t: (100 * v + t) & 0xffff,
                'domain': _d11_acc_dom, 'names': ['v', 't'],
                'doc': 'Day 11: num2\'s accumulator v <- 100 v + t (t, the pair\'s value, computed ahead)'},

    'd01-id': {'inputs': 1, 'width': 32, 'py': _d01_id, 'domain': _d01_dom, 'names': ['w'], 'care': 0x3ff,
               'doc': 'Day 1: record "abc\\n" (a at byte 0) -> 100a + 10b + c (low 10 bits)'},
    'd02-rot': {'inputs': 1, 'width': 8, 'py': lambda c: ROT[c], 'domain': _d02_dom, 'names': ['c'], 'care': 0x07,
                'doc': 'Day 2: letter -> rot (o 1, y 2, g 3, b 4, v 5, r 6), low 3 bits'},
    'd03-pair1': {'inputs': 2, 'width': 8, 'py': lambda a, b: a & (a >> 1) & b & (b >> 1), 'domain': _d03_dom,
                  'names': ['a', 'b'], 'doc': 'Day 3: squares of side 1 on rows a, b: a & a>>1 & b & b>>1'},
    'd04-conflict': {'inputs': 2, 'width': 8, 'py': _d04_conf, 'domain': _d04_dom, 'names': ['x', 'y'], 'care': 0x80,
                     'doc': 'Day 4: raw cells x, y (r o y g b v ?) -> bit 7 set iff both colors and different'},
    'd05-oct': {'inputs': 1, 'width': 16, 'py': _d05_oct, 'domain': _d05_oct_dom, 'names': ['v'],
                'doc': 'Day 5 [oct]: v < 4096 -> v + 2 d1 + 36 d2 + 488 d3 (the octal digits read as decimal)'},
    'd08-jump': {'inputs': 2, 'width': 32, 'py': lambda n, q: ((n + 4) * (n - 1) // 2 - q) & 0xffffffff,
                 'domain': _d08_dom, 'names': ['n', 'q'],
                 'doc': 'Day 8: q in step n\'s copy (tri(n-1) <= q < tri(n)) -> the position it copies, '
                        '(n - 1) + (n - 1 - (q - tri(n - 1))) = (n + 4)(n - 1)/2 - q'},
    # 2026-12-08: at width 16, lengths 1-3 refuted (494 s); length 4 open after an hour; the 5-op form above
    # (add, sub, mul, shri, sub) checked on the whole domain. Width 32 took 46 s for length 2 alone.
    'd08-jump16': {'inputs': 2, 'width': 16, 'py': lambda n, q: ((n + 4) * (n - 1) // 2 - q) & 0xffff,
                   'domain': _d08_dom, 'names': ['n', 'q'],
                   'doc': 'Day 8: d08-jump at width 16 (the domain fits: q < 7260)'},
    # Day 9's row update asks "at least two of the four sides" twice per row (connected; not connected). The
    # grammar for it is bitwise (and or xor andn not), so one bit is every bit: a refutation at width 1 holds
    # at every width (every op commutes with truncation: santa's Truncation.lean, refutation_transfers).
    # 2026-12-14: 7 is the least length in this grammar: experiments/th2/th2_exhaustive.c tries every program
    # of 1-6 instructions (canonical order, no dead or repeated values) and finds none; santa synth refutes 5
    # (20 s). The 7-instruction form, (a&b)|(c&d)|((a|b)&(c|d)), is the one 09/perf/day09_fast.c uses.
    'd09-th2': {'inputs': 4, 'width': 1, 'ops': 'and,or,xor,andn,not', 'py': _th2, 'domain': _d09_dom, 'names': ['a', 'b', 'c', 'd'],
                'doc': 'Day 9: at least two of four bits set (bit-sliced: per bit of four row masks)'},
}


# santa vec lanes for hot loops that are lanes of arithmetic (santa all phase 6; `santa vec EXPR --lanes 4`)
VEC_AOL = {
    '10': [{'expr': 'max(max(a[i] >> 16, b[i] >> 16), c[i] >> 16)', 'type': 'u32',
            'doc': 'Day 10 search_fast: per direction, the largest robot distance in the packed step tables '
                   '(step[p][0..3] are adjacent: one vector per robot)'}],
    '12': [{'expr': 'min(r[i], s + z[i])', 'type': 's32',
            'doc': 'Day 12 prog_room: one min-plus relaxation row of the 4 x 4 closure (the kernel is u64: NEON '
                   'has no 64-bit min, so u64 needs cmhi + bsl or 32-bit distances)'}],
}
