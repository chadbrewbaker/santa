"""Recurrence floors by cycle improvement with a potentials certificate (proposal P5.3): the same maximum cycle mean
as enumerating every simple cycle, potentials that check exactly, and a floorgen Lean file that proves both
directions. AI-assisted (Claude), human review required."""
import os
import random
import re
import shutil
import subprocess
import sys
from fractions import Fraction

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from santa import floorgen as fg  # noqa: E402


def enumerate_mcm(nodes, edges):
    """every simple cycle (the method floorgen used before)"""
    best = None
    idx = {v: i for i, v in enumerate(nodes)}

    def dfs(start, v, path, w):
        nonlocal best
        for (a, b), wt in edges.items():
            if a != v:
                continue
            if b == start:
                m = Fraction(w + wt, len(path))
                best = m if best is None or m > best else best
            elif idx[b] > idx[start] and b not in path:
                dfs(start, b, path + [b], w + wt)
    for v in nodes:
        dfs(v, v, [v], 0)
    return best


@pytest.mark.parametrize('seed', range(5))
def test_cycle_improvement_matches_enumeration_and_certifies(seed):
    rng = random.Random(seed)
    for _ in range(300):
        n = rng.randint(1, 8)
        nodes = [f'r{i}' for i in range(n)]
        edges = {(a, b): rng.randint(0, 12) for a in nodes for b in nodes if rng.random() < 0.3}
        c = fg.max_cycle_mean(nodes, edges)
        want = enumerate_mcm(nodes, edges)
        if want is None:
            assert c is None
            continue
        assert c['lam'] == want
        p, q = c['p'], c['q']
        assert all(q * w - p <= c['pi'][b] - c['pi'][a] for (a, b), w in edges.items())
        cyc = c['cycle']
        k = len(cyc)
        assert all((cyc[i], cyc[(i + 1) % k]) in edges for i in range(k))
        assert Fraction(c['latency'], k) == want


lean = fg.find_lean()

