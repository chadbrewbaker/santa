"""A small e-graph for integer WebAssembly terms: union-find, hash-consing, an e-class analysis of constants
and unsigned intervals, facts (interval refinements and equalities) that can be added per program point,
fork() for one version per point (flow-sensitive equality saturation: Arbore, Cheung, Willsey, "Equality
Saturation as an Abstract Interpretation", 2026), local rewrite rules run to a fixed point, and lossless
pruning before extraction (Sun, Ye, Li, "Not All E-Graph Cycles Are Equal", 2026: local-dead e-nodes by a
B-visit that forbids their own class, root-context-dead ones by productivity and reachability, with sampled
class orders certifying liveness inside cycles).  AI-assisted (Claude), human review required.

Terms use santa.wasm's tuples: ('leaf', T, line, key[, addr]) | ('const', T, v) | ('bin', T, op, a, b) |
('un', T, op, a) | ('conv', T, name, a) | ('select', T, a, b, c). Only the integer ops of santa.wasm.
"""
import copy
import itertools
import random

from . import wasm as W

WIDTH = W.WIDTH


def full(T):
    return (0, (1 << WIDTH[T]) - 1)


class EGraph:
    def __init__(self):
        self.parent = []          # union-find over class ids
        self.nodes = {}           # class id -> set of nodes; a node is (kind, T, op, children tuple, payload)
        self.memo = {}            # node -> class id
        self.ty = {}              # class id -> type
        self.iv = {}              # class id -> (lo, hi) unsigned
        self.const = {}           # class id -> value
        self.leafs = {}           # class id -> leaf tuple (for extraction)
        self.pending = []

    # ------------------------------------------------------------ core
    def find(self, a):
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def fork(self):
        """an independent version (the fact set of one program point grows on its own copy)"""
        return copy.deepcopy(self)

    def canon(self, node):
        k, T, op, ch, pay = node
        return (k, T, op, tuple(self.find(c) for c in ch), pay)

    def add_node(self, node):
        node = self.canon(node)
        if node in self.memo:
            return self.find(self.memo[node])
        cid = len(self.parent)
        self.parent.append(cid)
        self.nodes[cid] = {node}
        self.memo[node] = cid
        self.ty[cid] = node[1]
        self.iv[cid] = full(node[1])
        if node[0] == 'const':
            self.const[cid] = node[4]
            self.iv[cid] = (node[4], node[4])
        if node[0] == 'leaf':
            self.leafs[cid] = node[4]
        self.analyze(cid)
        return cid

    def add(self, e):
        """a term as a class id"""
        k = e[0]
        if k == 'const':
            return self.add_node(('const', e[1], None, (), e[2]))
        if k == 'leaf':
            return self.add_node(('leaf', e[1], e[3], (), e))
        if k == 'bin':
            return self.add_node(('bin', e[1], e[2], (self.add(e[3]), self.add(e[4])), None))
        if k == 'un':
            return self.add_node(('un', e[1], e[2], (self.add(e[3]),), None))
        if k == 'conv':
            return self.add_node(('conv', e[1], e[2], (self.add(e[3]),), None))
        if k == 'select':
            return self.add_node(('select', e[1], None, (self.add(e[2]), self.add(e[3]), self.add(e[4])), None))
        raise KeyError(k)

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return a
        if len(self.nodes[a]) < len(self.nodes[b]):
            a, b = b, a
        self.parent[b] = a
        self.nodes[a] |= self.nodes.pop(b)
        lo = max(self.iv[a][0], self.iv[b][0])
        hi = min(self.iv[a][1], self.iv[b][1])
        self.iv[a] = (lo, hi)
        if b in self.const:
            self.const[a] = self.const[b]
        if b in self.leafs and a not in self.leafs:
            self.leafs[a] = self.leafs[b]
        self.pending.append(a)
        return a

    def rebuild(self):
        """restore congruence after unions"""
        while self.pending:
            self.pending = []
            memo = {}
            for cid in list(self.nodes):
                if self.find(cid) != cid:
                    continue
                new = set()
                for n in self.nodes[cid]:
                    cn = self.canon(n)
                    new.add(cn)
                    if cn in memo and self.find(memo[cn]) != cid:
                        self.pending.append((memo[cn], cid))
                    memo[cn] = cid
                self.nodes[cid] = new
            self.memo = memo
            pairs = [p for p in self.pending if isinstance(p, tuple)]
            self.pending = []
            for a, b in pairs:
                self.union(a, b)
        self.memo = {self.canon(n): self.find(c) for c, ns in self.nodes.items() if self.find(c) == c for n in ns}

    # ------------------------------------------------------------ analysis: constants and unsigned intervals
    def node_iv(self, n):
        k, T, op, ch, pay = n
        Wd = WIDTH[T]
        M = (1 << Wd) - 1
        if k == 'const':
            return (pay, pay)
        if k == 'leaf':
            return full(T)
        ivs = [self.iv[self.find(c)] for c in ch]
        if k == 'bin':
            (al, ah), (bl, bh) = ivs
            A = self.const.get(self.find(ch[0]))
            B = self.const.get(self.find(ch[1]))
            if A is not None and B is not None:
                v = W.BIN[op][0](A, B, WIDTH[self.ty[self.find(ch[0])]])
                return (v, v)
            if op == 'add':
                return (al + bl, ah + bh) if ah + bh <= M else full(T)
            if op == 'sub':
                return (al - bh, ah - bl) if al >= bh else full(T)
            if op == 'mul':
                return (al * bl, ah * bh) if ah * bh <= M else full(T)
            if op == 'and':
                return (0, min(ah, bh))
            if op == 'or':
                return (max(al, bl), (1 << max(ah, bh).bit_length()) - 1)
            if op == 'xor':
                return (0, (1 << max(ah, bh).bit_length()) - 1)
            if op == 'shr_u' and B is not None:
                s = B & (Wd - 1)
                return (al >> s, ah >> s)
            if op == 'shl' and B is not None:
                s = B & (Wd - 1)
                return (al << s, ah << s) if ah << s <= M else full(T)
            if op in ('eq', 'ne', 'lt_u', 'gt_u', 'le_u', 'ge_u', 'lt_s', 'gt_s', 'le_s', 'ge_s'):
                return (0, 1)
            return full(T)
        if k == 'un':
            (al, ah), = ivs
            A = self.const.get(self.find(ch[0]))
            if A is not None:
                v = W.UN[op][0](A, WIDTH[self.ty[self.find(ch[0])]])
                return (v, v)
            if op in ('clz', 'ctz', 'popcnt'):
                return (0, WIDTH[self.ty[self.find(ch[0])]])
            if op == 'eqz':
                return (0, 1)
            return full(T)
        if k == 'conv':
            (al, ah), = ivs
            if op == 'i64.extend_i32_u':
                return (al, ah)
            if op == 'i32.wrap_i64':
                return (al, ah) if ah <= 0xffffffff else full(T)
            return full(T)
        if k == 'select':
            (al, ah), (bl, bh), (cl, ch_) = ivs
            if cl > 0:
                return (al, ah)
            if ch_ == 0:
                return (bl, bh)
            return (min(al, bl), max(ah, bh))
        return full(T)

    def analyze(self, cid):
        cid = self.find(cid)
        lo, hi = self.iv[cid]
        for n in self.nodes[cid]:
            l2, h2 = self.node_iv(n)
            lo, hi = max(lo, l2), min(hi, h2)
        if lo > hi:                    # contradictory facts: an unreachable point; keep the bound as is
            lo, hi = self.iv[cid]
        self.iv[cid] = (lo, hi)
        if lo == hi and cid not in self.const:
            self.const[cid] = lo

    def reanalyze(self, rounds=4):
        for _ in range(rounds):
            before = dict(self.iv)
            for cid in list(self.nodes):
                if self.find(cid) == cid:
                    self.analyze(cid)
            if before == self.iv:
                break

    # ------------------------------------------------------------ facts
    def assume(self, e, truth=True):
        """a branch condition holds (truth) or not at this point: equalities become unions, comparisons with a
        constant become interval bounds; a conjunction of 0/1 values splits"""
        c = self.add(e)
        self._assume(c, truth)
        self.rebuild()
        self.reanalyze()

    def _assume(self, c, truth):
        c = self.find(c)
        T = self.ty[c]
        if not truth:
            self.union(c, self.add_node(('const', T, None, (), 0)))
        elif self.iv[c][1] == 1:                     # a 0/1 value that is true
            self.union(c, self.add_node(('const', T, None, (), 1)))
        for n in list(self.nodes.get(c, ())):
            k, _, op, ch, _ = n
            if k == 'un' and op == 'eqz':
                x = self.find(ch[0])
                if truth:
                    self.union(x, self.add_node(('const', self.ty[x], None, (), 0)))
                else:
                    lo, hi = self.iv[x]
                    self.iv[x] = (max(lo, 1), hi)
            if k != 'bin':
                continue
            a, b = self.find(ch[0]), self.find(ch[1])
            A, B = self.const.get(a), self.const.get(b)
            if op == 'and' and truth and self.iv[a][1] == 1 and self.iv[b][1] == 1:
                self._assume(a, True)
                self._assume(b, True)
            if op == 'or' and not truth:
                self._assume(a, False)
                self._assume(b, False)
            pos = {'eq': 'eq', 'ne': 'ne', 'lt_u': 'lt_u', 'le_u': 'le_u', 'gt_u': 'gt_u', 'ge_u': 'ge_u'}
            neg = {'eq': 'ne', 'ne': 'eq', 'lt_u': 'ge_u', 'le_u': 'gt_u', 'gt_u': 'le_u', 'ge_u': 'lt_u'}
            if op not in pos:
                continue
            o = pos[op] if truth else neg[op]
            if o == 'eq':
                self.union(a, b)
                continue
            for x, k_, o2 in ((a, B, o), (b, A, {'lt_u': 'gt_u', 'gt_u': 'lt_u', 'le_u': 'ge_u', 'ge_u': 'le_u',
                                                  'ne': 'ne'}[o])):
                if k_ is None:
                    continue
                lo, hi = self.iv[self.find(x)]
                if o2 == 'lt_u':
                    hi = min(hi, k_ - 1)
                elif o2 == 'le_u':
                    hi = min(hi, k_)
                elif o2 == 'gt_u':
                    lo = max(lo, k_ + 1)
                elif o2 == 'ge_u':
                    lo = max(lo, k_)
                elif o2 == 'ne' and k_ == lo:
                    lo += 1
                elif o2 == 'ne' and k_ == hi:
                    hi -= 1
                if lo <= hi:
                    self.iv[self.find(x)] = (lo, hi)
                    if lo == hi:
                        self.union(self.find(x), self.add_node(('const', self.ty[self.find(x)], None, (), lo)))

    # ------------------------------------------------------------ rewriting
    def const_node(self, T, v):
        return self.add_node(('const', T, None, (), v & ((1 << WIDTH[T]) - 1)))

    def saturate(self, iters=6, limit=4000):
        for _ in range(iters):
            if sum(len(v) for v in self.nodes.values()) > limit:
                break
            todo = []
            for cid, ns in list(self.nodes.items()):
                if self.find(cid) != cid:
                    continue
                if cid in self.const and not any(n[0] == 'const' for n in ns):
                    todo.append((cid, self.const_node(self.ty[cid], self.const[cid])))
                for n in list(ns):
                    for other in self.rules(cid, n):
                        todo.append((cid, other))
            changed = False
            for a, b in todo:
                if self.find(a) != self.find(b):
                    self.union(a, b)
                    changed = True
            self.rebuild()
            self.reanalyze()
            if not changed:
                break

    def rules(self, cid, n):
        """classes equal to node n (of class cid) by one rewrite"""
        k, T, op, ch, _ = n
        out = []
        f = self.find
        Wd = WIDTH[T]
        M = (1 << Wd) - 1
        if k == 'bin':
            a, b = f(ch[0]), f(ch[1])
            A, B = self.const.get(a), self.const.get(b)
            ia, ib = self.iv[a], self.iv[b]
            if op in ('add', 'mul', 'and', 'or', 'xor', 'eq', 'ne'):
                out.append(self.add_node(('bin', T, op, (b, a), None)))
            if B == 0 and op in ('add', 'sub', 'or', 'xor', 'shl', 'shr_u', 'shr_s', 'rotl', 'rotr'):
                out.append(a)
            if B == 1 and op == 'mul':
                out.append(a)
            if (B == 0 and op in ('and', 'mul')) or (a == b and op in ('sub', 'xor')):
                out.append(self.const_node(T, 0))
            if a == b and op in ('and', 'or'):
                out.append(a)
            if a == b and op in ('eq', 'le_u', 'ge_u', 'le_s', 'ge_s'):
                out.append(self.const_node('i32', 1))
            if a == b and op in ('ne', 'lt_u', 'gt_u', 'lt_s', 'gt_s'):
                out.append(self.const_node('i32', 0))
            if op == 'and' and B is not None and B == M:
                out.append(a)
            if op == 'and' and B is not None and ia[1] & ~B & M == 0 and (B + 1) & B == 0:
                out.append(a)                                  # x & (2^k - 1) = x when x < 2^k
            if op == 'shr_u' and B is not None and ia[1] >> (B & (Wd - 1)) == 0:
                out.append(self.const_node(T, 0))
            if op in ('lt_u', 'gt_u', 'le_u', 'ge_u', 'eq', 'ne'):
                (al, ah), (bl, bh) = ia, ib
                dec = {'lt_u': (ah < bl, al >= bh), 'le_u': (ah <= bl, al > bh), 'gt_u': (al > bh, ah <= bl),
                       'ge_u': (al >= bh, ah < bl), 'eq': (False, ah < bl or bh < al),
                       'ne': (ah < bl or bh < al, False)}[op]
                if dec[0]:
                    out.append(self.const_node('i32', 1))
                if dec[1]:
                    out.append(self.const_node('i32', 0))
            dual = {'eq': 'ne', 'ne': 'eq', 'lt_u': 'ge_u', 'ge_u': 'lt_u', 'gt_u': 'le_u', 'le_u': 'gt_u',
                    'lt_s': 'ge_s', 'ge_s': 'lt_s', 'gt_s': 'le_s', 'le_s': 'gt_s'}.get(op)
            if dual:                                          # a comparison known false makes its dual true
                for args in ((a, b),) + (((b, a),) if dual in ('eq', 'ne') else ()):
                    d = self.memo.get(self.canon(('bin', 'i32', dual, args, None)))
                    if d is not None and self.const.get(f(d)) is not None:
                        out.append(self.const_node('i32', 1 - self.const[f(d)]))
            if op == 'mul' and B is not None and B and B & (B - 1) == 0:
                out.append(self.add_node(('bin', T, 'shl', (a, self.const_node(T, B.bit_length() - 1)), None)))
            if op == 'sub' and B is not None:
                out.append(self.add_node(('bin', T, 'add', (a, self.const_node(T, -B)), None)))
            if B is not None and op in ('add', 'and', 'or', 'xor'):
                for m in self.nodes.get(a, ()):            # (x op c1) op c2 -> x op (c1 op c2)
                    if m[0] == 'bin' and m[2] == op:
                        c1 = self.const.get(f(m[3][1]))
                        if c1 is not None:
                            v = W.BIN[op][0](c1, B, Wd)
                            out.append(self.add_node(('bin', T, op, (f(m[3][0]), self.const_node(T, v)), None)))
            if B is not None and op in ('shl', 'shr_u'):
                for m in self.nodes.get(a, ()):
                    if m[0] == 'bin' and m[2] == op:
                        c1 = self.const.get(f(m[3][1]))
                        if c1 is not None and (c1 & (Wd - 1)) + (B & (Wd - 1)) < Wd:
                            out.append(self.add_node(('bin', T, op, (f(m[3][0]),
                                                                    self.const_node(T, (c1 & (Wd - 1)) + (B & (Wd - 1)))),
                                                      None)))
        elif k == 'un':
            a = f(ch[0])
            if op == 'eqz':
                lo, hi = self.iv[a]
                if lo > 0:
                    out.append(self.const_node('i32', 0))
                for m in self.nodes.get(a, ()):            # eqz(eqz(x)) = (x != 0) for a 0/1 x: x
                    if m[0] == 'un' and m[2] == 'eqz':
                        x = f(m[3][0])
                        if self.iv[x][1] <= 1 and self.ty[x] == 'i32':
                            out.append(x)
        elif k == 'conv':
            a = f(ch[0])
            if op == 'i32.wrap_i64':
                for m in self.nodes.get(a, ()):
                    if m[0] == 'conv' and m[2] in ('i64.extend_i32_u', 'i64.extend_i32_s'):
                        out.append(f(m[3][0]))
            if op == 'i64.extend_i32_s' and self.iv[a][1] < 0x80000000:
                out.append(self.add_node(('conv', T, 'i64.extend_i32_u', (a,), None)))
        elif k == 'select':
            a, b, c = (f(x) for x in ch)
            if self.iv[c][0] > 0:
                out.append(a)
            if self.iv[c][1] == 0:
                out.append(b)
            if a == b:
                out.append(a)
        return out

    # ------------------------------------------------------------ pruning (Sun, Ye, Li) and extraction
    def classes(self):
        return [c for c in self.nodes if self.find(c) == c]

    def visit(self, forbid=None):
        """B-visit: the productive classes (some e-node of each has all children productive), never producing
        class `forbid`"""
        prod = set()
        changed = True
        allnodes = [(c, n) for c in self.classes() for n in self.nodes[c]]
        while changed:
            changed = False
            for c, n in allnodes:
                if c in prod or c == forbid:
                    continue
                if all(self.find(x) in prod for x in n[3]):
                    prod.add(c)
                    changed = True
        return prod

    def sccs(self):
        """strongly connected components of the class dependency graph (Tarjan, iterative)"""
        g = {c: {self.find(x) for n in self.nodes[c] for x in n[3]} for c in self.classes()}
        index, low, on, st, out, cnt = {}, {}, set(), [], [], [0]
        for root in g:
            if root in index:
                continue
            work = [(root, iter(sorted(g[root])))]
            index[root] = low[root] = cnt[0]
            cnt[0] += 1
            st.append(root)
            on.add(root)
            while work:
                v, it = work[-1]
                for w in it:
                    if w not in index:
                        index[w] = low[w] = cnt[0]
                        cnt[0] += 1
                        st.append(w)
                        on.add(w)
                        work.append((w, iter(sorted(g[w]))))
                        break
                    if w in on:
                        low[v] = min(low[v], index[w])
                else:
                    work.pop()
                    if work:
                        low[work[-1][0]] = min(low[work[-1][0]], low[v])
                    if low[v] == index[v]:
                        comp = set()
                        while True:
                            w = st.pop()
                            on.discard(w)
                            comp.add(w)
                            if w == v:
                                break
                        out.append(comp)
        return out, g

    def prune(self, root, samples=24, seed=1):
        """lossless pruning for extracting `root`: drop local-dead e-nodes (a child not producible without the
        node's own class), then root-context-dead ones (exact when acyclic; inside cycles only e-nodes that no
        sampled class order certifies AND that an exhaustive check of small SCCs proves dead). Returns stats."""
        root = self.find(root)
        before = sum(len(self.nodes[c]) for c in self.classes())
        comps, g = self.sccs()
        cyclic = {c for comp in comps for c in comp if len(comp) > 1 or c in g[c]}
        prod = self.visit()
        removed_ld = 0
        for c in self.classes():
            if c not in prod:
                continue
            pa = self.visit(forbid=c) if c in cyclic else prod
            keep = {n for n in self.nodes[c] if all(self.find(x) in pa and self.find(x) != c for x in n[3])}
            removed_ld += len(self.nodes[c]) - len(keep)
            self.nodes[c] = keep
        # root-context: productive children, reachable from the root
        prod = self.visit()
        live = {}
        for c in self.classes():
            live[c] = {n for n in self.nodes[c] if all(self.find(x) in prod for x in n[3])}
        reach, todo = set(), [root]
        while todo:
            c = todo.pop()
            if c in reach or c not in live:
                continue
            reach.add(c)
            for n in live[c]:
                todo += [self.find(x) for x in n[3]]
        comps, g = self.sccs()
        still_cyclic = any(len(comp) > 1 or next(iter(comp)) in g[next(iter(comp))] for comp in comps
                           if comp & reach)
        removed_rc = 0
        for c in self.classes():
            if c not in reach:
                removed_rc += len(self.nodes[c])
                self.nodes[c] = set()
            else:
                removed_rc += len(self.nodes[c]) - len(live[c])
                self.nodes[c] = live[c]
        if still_cyclic:                       # certify by sampled topological orders; keep the uncertified
            rng = random.Random(seed)
            certified = set()
            cls = [c for c in self.classes() if c in reach]
            for _ in range(samples):
                order = cls[:]
                rng.shuffle(order)
                pos = {c: i for i, c in enumerate(order)}
                ok = {c: {n for n in self.nodes[c] if all(pos.get(self.find(x), -1) < pos[c] for x in n[3])}
                      for c in cls}
                sub_prod = set()
                for c in sorted(cls, key=lambda c: pos[c]):
                    if any(all(self.find(x) in sub_prod for x in n[3]) for n in ok[c]):
                        sub_prod.add(c)
                if root in sub_prod:
                    for c in cls:
                        certified |= {n for n in ok[c] if all(self.find(x) in sub_prod for x in n[3])}
            self.uncertified = sum(len(self.nodes[c]) for c in cls) - len(certified)
        else:
            self.uncertified = 0
        after = sum(len(self.nodes[c]) for c in self.classes())
        return {'before': before, 'local_dead': removed_ld, 'root_context_dead': removed_rc, 'after': after,
                'cyclic_after': still_cyclic, 'uncertified': self.uncertified}

    def extract(self, root):
        """the cheapest term of root (instructions: 1 per node, a load leaf its address too): a cost fixed point,
        acyclic because every node costs at least 1"""
        best = {}
        changed = True
        while changed:
            changed = False
            for c in sorted(self.classes()):
                # nodes are a set: visit them in a fixed order so that ties (x + 3 against 3 + x) are broken the
                # same way under every PYTHONHASHSEED; the first node of least cost wins
                for n in sorted(self.nodes[c], key=lambda n: (n[0], n[2] or '', tuple(self.find(x) for x in n[3]), repr(n[4]))):
                    if not all(self.find(x) in best for x in n[3]):
                        continue
                    leaf_cost = W.size(n[4]) if n[0] == 'leaf' else 1
                    cost = leaf_cost + sum(best[self.find(x)][0] for x in n[3])
                    if c not in best or cost < best[c][0]:
                        best[c] = (cost, n)
                        changed = True
        root = self.find(root)
        if root not in best:
            return None

        def build(c):
            n = best[self.find(c)][1]
            k, T, op, ch, pay = n
            if k == 'const':
                return ('const', T, pay)
            if k == 'leaf':
                return pay
            if k == 'bin':
                return ('bin', T, op, build(ch[0]), build(ch[1]))
            if k in ('un', 'conv'):
                return (k, T, op, build(ch[0]))
            return ('select', T, build(ch[0]), build(ch[1]), build(ch[2]))
        return build(root)
