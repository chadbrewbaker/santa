# AI-assisted (Claude), human review required.
"""Schedules: of the instructions of a loop, and of jobs on several workers. Each row has a best answer that can be worked out by hand;
below them, random loops and random graphs are held against a brute force that shares no code with SANTA."""
import itertools
import math
import random
import re

import pytest

# ---------------------------------------------------------------- the instructions of a loop, on an Apple M2: `santa sched`

LOOPS = {
    # name: (the loop, cycles for the busiest unit, cycles around the longest chain, cycles of the best schedule)
    'follow a list': ('''
        ldr x0, [x0]
        ''', None, 3, 3),                                      # the next address comes out of memory: 3 cycles a step, whatever else is free
    'a polynomial': ('''
        madd x3, x3, x4, x5
        ''', None, 3, 3),                                      # every step multiplies the last result
    'a dot product': ('''
        ldr q4, [x0], #16
        ldr q5, [x1], #16
        fmla v0.4s, v4.4s, v5.4s
        ''', 0.67, 4, 4),                                      # 4 floats in 4 cycles: all wait for the one sum in v0
    'a dot product with four sums': ('''
        ldp q4, q5, [x0], #32
        ldp q6, q7, [x1], #32
        ldp q16, q17, [x0], #32
        ldp q18, q19, [x1], #32
        fmla v0.4s, v4.4s, v6.4s
        fmla v1.4s, v5.4s, v7.4s
        fmla v2.4s, v16.4s, v18.4s
        fmla v3.4s, v17.4s, v19.4s
        ''', 2.67, 4, 4),                                      # the same 4 cycles for 16 floats: four times as fast
    'read 128 bytes': ('''
        ldp q0, q1, [x0]
        ldp q2, q3, [x0, #32]
        ldp q4, q5, [x0, #64]
        ldp q6, q7, [x0, #96]
        add x0, x0, #128
        ''', 2.67, 1, 4),                                      # 8 loads on 3 units would be 3 cycles, but a pair needs two units at once: one pair a cycle
}


FORMS = ['fmla v{a}.4s, v{b}.4s, v{c}.4s', 'fadd v{a}.4s, v{b}.4s, v{c}.4s', 'fmul v{a}.4s, v{b}.4s, v{c}.4s', 'eor v{a}.16b, v{b}.16b, v{c}.16b',
         'add v{a}.4s, v{b}.4s, v{c}.4s', 'ldr q{a}, [x9]', 'ldp q{a}, q{d}, [x9]']


def best_by_brute_force(needs, caps, edges):
    """fewest cycles between rounds: for every way to place the instructions in the cycles of a round, is there room, and can every result be there in time?"""
    n = len(needs)
    for ii in itertools.count(1):
        for at in itertools.product(range(ii), repeat=n):
            if any(sum(needs[i].get(u, 0) for i in range(n) if at[i] == s) > cap for u, cap in caps.items() for s in range(ii)):
                continue
            rounds, again = [0] * n, True                      # whole rounds to wait before each: longest paths, by repeated correction
            for _ in range(n + 1):
                again = False
                for i, j, wait, later in edges:
                    r = rounds[i] - later + math.ceil((wait + at[i] - at[j]) / ii)
                    if r > rounds[j]:
                        rounds[j], again = r, True
                if not again:
                    return ii


def test_random_loops_against_brute_force():
    pytest.importorskip('ortools')
    from santa import floorgen, sched
    rng, seen = random.Random(5), set()
    for _ in range(60):
        lines = [rng.choice(FORMS).format(a=(a := rng.randrange(4)), b=rng.randrange(4), c=rng.randrange(4), d=(a + 1) % 4) for _ in range(rng.randint(2, 4))]
        ins, skipped = sched.rows_from_lines(lines)
        assert not skipped
        prof = floorgen.load_profile('m2')
        rows, _, fused = floorgen.body_profile(ins, 'a64', prof)
        sched.measured_latencies(rows)
        edges = sched.graph(rows, 'a64')
        caps = {k: r['cap'] for k, r in prof['resources'].items()}
        needs = [{**{k: v for k, v in r['res'].items() if k in caps}, 'issue': 1} for r in rows]
        r = sched.analyse(ins, 'm2', seconds=5)
        assert r['ii'] == best_by_brute_force(needs, caps, edges), lines
        # a schedule goes round and round, so it does not matter with which instruction the round begins
        k = rng.randrange(len(lines))
        assert sched.analyse(sched.rows_from_lines(lines[k:] + lines[:k])[0], 'm2', seconds=5)['ii'] == r['ii'], lines
        seen.add((r['ii'] > r['lower_bound'], r['rec_mii'] > r['res_mii']))
    assert {(False, True), (False, False)} <= seen             # loops bound by a chain, and loops bound by a unit


# ---------------------------------------------------------------- jobs on several workers: `santa tasks best`

GRAPHS = {
    # name: (hours of each job, which waits for which, workers, hours of the best plan)
    'five toys':              ([3, 3, 2, 2, 2], [], 2, 6),                                         # longest first takes 7
    'one after the other':    ([2, 2, 2], [(0, 1), (1, 2)], 3, 6),                                 # more workers cannot help
    'split and join':         ([1, 4, 4, 4, 4, 1], [(0, k) for k in range(1, 5)] + [(k, 5) for k in range(1, 5)], 2, 10),
    'Graham 1969, 3 workers': ([3, 2, 2, 2, 4, 4, 4, 4, 9], [(0, 8), (3, 4), (3, 5), (3, 6), (3, 7)], 3, 12),
    'Graham 1969, 4 workers': ([3, 2, 2, 2, 4, 4, 4, 4, 9], [(0, 8), (3, 4), (3, 5), (3, 6), (3, 7)], 4, 12),      # his example: a careless plan gets worse with a fourth, 15
}


def hours_of(plan, cost, before):
    """carry a plan out as written: each worker does its jobs in order, and waits for the jobs that must come first"""
    end, free = {}, [0] * len(plan)
    todo = [list(p) for p in plan]
    assert sorted(j for p in plan for j in p) == list(range(len(cost)))
    while any(todo):
        moved = False
        for w, jobs in enumerate(todo):
            while jobs and all(a in end for a, b in before if b == jobs[0]):
                j = jobs.pop(0)
                free[w] = end[j] = max([free[w], *(end[a] for a, b in before if b == j)]) + cost[j]
                moved = True
        assert moved, 'the plan waits for itself'
    return max(end.values())


def by_turns(order, workers, cost, before):
    """the plan that gives each job, in this order, to the worker who can start it first"""
    end, free, plan = {}, [0] * workers, [[] for _ in range(workers)]
    for j in order:
        ready = max([0, *(end[a] for a, b in before if b == j)])
        w = min(range(workers), key=lambda k: (max(free[k], ready), -free[k]))
        free[w] = end[j] = max(free[w], ready) + cost[j]
        plan[w].append(j)
    yield plan


STEPS = r'''
    #include "mc_tasks.h"
    /* x = 3 x + k for k = 0, 1, 2, ...: every step needs the one before */
    static unsigned long x;
    static void *tk_setup(long n) { x = 1; return &x; }
    static void tk_graph(void *state, long n) { for (int k = 0; k < n; k++) { int t = tk_add(0, k, 0, 0); EDGE } }
    static void tk_do(void *state, int kind, long k, long b, long c) { x = 3 * x + k; }
    static unsigned long tk_digest(void *state) { return x; }
    '''


# ---------------------------------------------------------------- which test comes first: `santa branches plan`
