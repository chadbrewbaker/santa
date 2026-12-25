"""Permutation groups for shuffle instructions: Schreier-Sims (order, membership) and Cayley-graph
distances. AI-assisted (Claude), human review required.

A permutation p is a tuple: p[i] is the image of i. mul(p, q) applies q first, then p.
"""
from collections import deque


def mul(p, q):
    return tuple(p[i] for i in q)


def inv(p):
    r = [0] * len(p)
    for i, x in enumerate(p):
        r[x] = i
    return tuple(r)


class BSGS:
    """A base and strong generating set, by the deterministic Schreier-Sims algorithm: every Schreier
    generator of every level sifts to the identity once the loop ends, which is the textbook test that
    the strong generating set is complete."""

    def __init__(self, gens, n):
        self.n = n
        self.id = tuple(range(n))
        self.base = []
        self.strong = []
        for g in gens:
            g = tuple(g)
            if g != self.id and g not in self.strong:
                self.strong.append(g)
        if self.strong:
            self._extend_base(self.strong[0])
        self._complete()

    def _extend_base(self, g):
        for x in range(self.n):
            if g[x] != x and x not in self.base:
                self.base.append(x)
                return

    def _level_gens(self, i):
        fixed = self.base[:i]
        return [s for s in self.strong if all(s[b] == b for b in fixed)]

    def _transversal(self, i):
        b = self.base[i]
        t = {b: self.id}
        queue = deque([b])
        gens = self._level_gens(i)
        while queue:
            x = queue.popleft()
            for s in gens:
                y = s[x]
                if y not in t:
                    t[y] = mul(s, t[x])
                    queue.append(y)
        return t

    def _sift(self, g, trans):
        for i, b in enumerate(self.base):
            x = g[b]
            if x not in trans[i]:
                return g, i
            g = mul(inv(trans[i][x]), g)
        return g, len(self.base)

    def _complete(self):
        changed = True
        while changed:
            changed = False
            # every strong generator must move some base point (or the base is too short)
            for s in self.strong:
                if all(s[b] == b for b in self.base):
                    self._extend_base(s)
            trans = [self._transversal(i) for i in range(len(self.base))]
            for i in range(len(self.base)):
                gens = self._level_gens(i)
                for x, ux in list(trans[i].items()):
                    for s in gens:
                        h = mul(inv(trans[i][s[x]]), mul(s, ux))       # a Schreier generator
                        r, _ = self._sift(h, trans)
                        if r != self.id:
                            self.strong.append(r)
                            if all(r[b] == b for b in self.base):
                                self._extend_base(r)
                            changed = True
                            break
                    if changed:
                        break
                if changed:
                    break
        self.trans = [self._transversal(i) for i in range(len(self.base))]

    def order(self):
        o = 1
        for t in self.trans:
            o *= len(t)
        return o

    def contains(self, g):
        r, _ = self._sift(tuple(g), self.trans)
        return r == self.id


def cayley_distances(gens, n, limit=2_000_000):
    """Breadth-first search of the Cayley graph from the identity, applying a generator after the
    current element (state c, generator g -> mul(c, g)). Returns {perm: (distance, last generator
    index, previous perm)}, or None if the group has more than `limit` elements."""
    ident = tuple(range(n))
    seen = {ident: (0, None, None)}
    queue = deque([ident])
    while queue:
        c = queue.popleft()
        d = seen[c][0]
        for k, g in enumerate(gens):
            e = mul(c, g)
            if e not in seen:
                if len(seen) >= limit:
                    return None
                seen[e] = (d + 1, k, c)
                queue.append(e)
    return seen
