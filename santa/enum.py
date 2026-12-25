"""santa enum: a bottom-up enumerator over santa.ops, with a shared candidate record and pluggable prunings.

    python3 -m santa search SPEC --engine enum [--ops OPS] [--max-len N] [--prune known-bits,range,demanded|none]
                            [--dedupe behaviour,commute|none] [--bank N] [--objective length|floor --machine m2]

How it searches. Values are built from the inputs and a constant pool (0, 1, -1, the spec's constants found
by the solver step below, powers of two, byte masks, small integers) by applying one op at a time; each
value is a program (a DAG: shared subterms are counted once). A value is evaluated on a bank of inputs: the
whole domain when it has at most --bank points (default 4096), else the domain's edge points, a random sample
and every counterexample found. The last instruction may take a constant that no pool holds: for xor, add,
sub, and, or, andn, mul (odd), shifts and min/max it is solved exactly from the bank; candidates whose
abstract value already rules the spec out are dropped first (feature 1, `--prune`):

  known-bits  the op applied to the operand's known bits on the bank and an unknown constant fixes an output
              bit that the spec lets vary, or the other way (a bit the spec fixes is fixed otherwise);
  range       the abstract output range misses a value the spec takes;
  demanded    the spec depends on an input that the operand's program never reads.

Every candidate that matches the spec on the bank is checked on the whole domain (exhaustive) and the first
that holds is returned. Feature 2 (`--dedupe`): `behaviour` keeps one value per signature on the bank (with
the bank exhaustive this loses nothing; with a sampled bank the result says so), `commute` builds each
commutative op once per operand pair.

What it proves. A found program: tested exhaustively on the domain. A length with nothing found: nothing in
the pool-constant grammar (constants other than the last instruction's come from the pool), so it is not a
nogo; `santa nogo` (CEGIS, every constant a solver hole) is the proof. With --objective floor every program
up to --max-len is collected and the cheapest by port floor on --machine is returned; a value whose own floor
is already at least the best complete program's is cut (the floor never drops as instructions are added).
AI-assisted (Claude), human review required.
"""
import hashlib
import time
from dataclasses import dataclass, field

import numpy as np

from . import ops as O
from . import synth


@dataclass
class Candidate:
    """The shared candidate record: one program over the bank."""
    expr: tuple                     # ('in', i) | ('const', c) | (op, a_id, b_id_or_None, c)
    nodes: frozenset                # the ids of every instruction in the DAG (its length is len(nodes))
    sig: bytes                      # the outputs on the bank (uint64 little-endian), the behaviour signature
    inputs: frozenset               # which inputs it reads
    ops_used: tuple = ()            # the opcodes of its instructions, for the cost
    floor: float = 0.0


@dataclass
class Stats:
    built: int = 0
    kept: int = 0
    dropped_behaviour: int = 0
    dropped_commute: int = 0
    final_tried: int = 0
    pruned: dict = field(default_factory=lambda: {'known-bits': 0, 'range': 0, 'demanded': 0})
    solved: int = 0
    classes: dict = field(default_factory=dict)
    seconds: float = 0.0


def np_op(op, a, b, c, W):
    """Vectorized op over uint64 arrays (b may be None for unary, c an int constant)."""
    M = np.uint64((1 << W) - 1) if W < 64 else np.uint64(0xffffffffffffffff)
    if op == 'add': return (a + b) & M
    if op == 'sub': return (a - b) & M
    if op == 'and': return a & b
    if op == 'or': return a | b
    if op == 'xor': return a ^ b
    if op == 'andn': return a & ~b & M
    if op == 'not': return ~a & M
    if op == 'neg': return (np.uint64(0) - a) & M
    if op == 'mul': return (a * b) & M
    if op in ('shli', 'shri', 'sari'):
        k = np.uint64(c & (W - 1))
        if op == 'shli': return (a << k) & M
        if op == 'shri': return a >> k
        sgn = (a >> np.uint64(W - 1)) & np.uint64(1)
        fill = (M ^ (M >> k)) if c & (W - 1) else np.uint64(0)
        return ((a >> k) | (sgn * fill)) & M
    if op in ('shl', 'shr', 'sar', 'min', 'max', 'mulhu', 'lzcnt', 'popcnt', 'addb', 'subb', 'pmulb', 'ternlog',
              'dot4', 'gf2aff'):
        f = np.frompyfunc(lambda x, y: synth.py_op(op, int(x), int(y), c, W), 2, 1)
        return f(a, b if b is not None else np.zeros_like(a)).astype(np.uint64)
    raise KeyError(op)


def pool_constants(spec, W, extra=()):
    M = (1 << W) - 1
    cs = {0, 1, M, 2, 3, 4, 5, 7, 8, 10, 15, 16, 31, 48, 63, 64, 127, 128, 255}
    cs |= {1 << k for k in range(W)} | {(1 << k) - 1 for k in range(1, W + 1)}
    if W >= 16:
        cs |= {int('01' * (W // 8), 16) * b & M for b in (0x0f, 0x30, 0x7f, 0x80, 0xff, 0x01)}
    cs |= {x & M for x in extra}
    return sorted(c & M for c in cs)


class Enumerator:
    def __init__(self, spec, ops, W, bank=4096, prune=('known-bits', 'range', 'demanded'),
                 dedupe=('behaviour', 'commute'), pool=None, seed=1, objective='length', machine='m2'):
        self.spec, self.ops, self.W = spec, list(ops), W
        self.M = (1 << W) - 1
        self.prune, self.dedupe = set(prune), set(dedupe)
        self.objective, self.machine = objective, machine
        dom = list(spec['domain']())
        self.domain = dom
        self.exhaustive = len(dom) <= bank
        if self.exhaustive:
            pts = dom
        else:
            rnd = np.random.default_rng(seed)
            idx = rnd.choice(len(dom), size=bank, replace=False)
            pts = [dom[i] for i in sorted(set(idx.tolist()) | {0, len(dom) - 1})]
        self.set_bank(pts)
        self.pool = pool if pool is not None else pool_constants(spec, W)
        self.stats = Stats()
        self.care = spec.get('care', self.M)
        # spec facts over the whole domain (feature 1)
        outs = [spec['py'](*x) & self.care for x in dom]
        ones = zeros = 0
        for y in outs:
            ones |= y
            zeros |= ~y & self.care
        self.spec_varies = ones & zeros
        self.spec_fixed1 = ones & ~zeros & self.care
        self.spec_lo, self.spec_hi = min(outs), max(outs)
        n_in = spec['inputs']
        self.spec_reads = set()
        for i in range(n_in):                           # the spec depends on input i if changing it changes some output
            seen = {}
            for x, y in zip(dom, outs):
                key = x[:i] + x[i + 1:]
                if key in seen and seen[key] != y:
                    self.spec_reads.add(i)
                    break
                seen.setdefault(key, y)

    def set_bank(self, pts):
        self.bank = pts
        n_in = self.spec['inputs']
        self.cols = [np.array([x[i] for x in pts], dtype=np.uint64) for i in range(n_in)]
        self.target = np.array([self.spec['py'](*x) & self.spec.get('care', self.M) for x in pts], dtype=np.uint64)
        self.care_np = np.uint64(self.spec.get('care', self.M))

    # ------------------------------------------------------------ helpers
    def sig(self, arr):
        return hashlib.blake2b(arr.tobytes(), digest_size=16).digest()

    def matches(self, arr):
        return bool(np.array_equal(arr & self.care_np, self.target))

    def program(self, cid):
        """The instruction list of value cid, in topological order, as synth-style tuples (op, i, j, c)."""
        order, idmap = [], {}
        n_in = self.spec['inputs']

        def visit(v):
            if v in idmap:
                return idmap[v]
            e = self.vals[v].expr
            if e[0] == 'in':
                idmap[v] = e[1]
                return e[1]
            if e[0] == 'const':
                return ('c', e[1])
            op, a, b, c = e
            ia = visit(a)
            ib = visit(b) if b is not None else None
            cc = c
            if isinstance(ia, tuple):
                ia, cc = -1, ia[1]
            if isinstance(ib, tuple):
                ib, cc = -1, ib[1]
            if ib is None:
                ib = -1
            order.append((op, ia, ib, cc if cc is not None else 0))
            idmap[v] = n_in + len(order) - 1
            return idmap[v]
        visit(cid)
        return order

    def verify(self, prog):
        f, care = self.spec['py'], self.care
        for x in self.domain:
            if synth.run_prog(prog, x, self.W) & care != f(*x) & care:
                return x
        return None

    def kb_of(self, arr):
        """Known bits of a value across the bank (the join of its bank outputs)."""
        ones = int(np.bitwise_or.reduce(arr)) if len(arr) else 0
        allones = int(np.bitwise_and.reduce(arr)) if len(arr) else 0
        m = (ones ^ allones) & self.M
        return (allones & ~m & self.M, m)

    # ------------------------------------------------------------ final instruction with a solved constant
    def solve_last(self, op, a, swapped=False):
        """Constants c with op(a, c) (or op(c, a) when swapped) equal to the target on the bank."""
        t, M = self.target, self.M
        care = int(self.care_np)
        if op in ('xor', 'add', 'sub') and (self.W > 8 or care == M):
            if op == 'xor': d = (t ^ a)
            elif op == 'add': d = (t - a)
            else: d = (a - t) if not swapped else (t + a)
            d = d & np.uint64(M)
            if care != M:
                d = d & self.care_np
            u = np.unique(d)
            return [int(u[0])] if len(u) == 1 else []
        if op in ('and', 'or', 'andn'):
            c1 = c0 = 0                                   # bits that must be 1 / must be 0 in c
            ai = a
            for bit in range(self.W):
                if not care >> bit & 1:
                    continue
                bb = np.uint64(1 << bit)
                ab = (ai & bb) != 0
                tb = (t & bb) != 0
                if op == 'and':                           # t = a & c
                    if np.any(tb & ~ab): return []
                    if np.any(ab & tb): c1 |= 1 << bit
                    if np.any(ab & ~tb): c0 |= 1 << bit
                elif op == 'or':
                    if np.any(ab & ~tb): return []
                    if np.any(~ab & tb): c1 |= 1 << bit
                    if np.any(~ab & ~tb): c0 |= 1 << bit
                else:                                     # andn: t = a & ~c  (not swapped)
                    if swapped: return []
                    if np.any(tb & ~ab): return []
                    if np.any(ab & tb): c0 |= 1 << bit
                    if np.any(ab & ~tb): c1 |= 1 << bit
                if c1 & c0 & (1 << bit):
                    return []
            return [c1]
        if op in ('shli', 'shri', 'sari'):
            return [k for k in range(self.W) if self.matches(np_op(op, a, None, k, self.W))]
        if self.W <= 8 and op in ('mul', 'and', 'or', 'andn', 'min', 'max', 'shl', 'shr', 'sar', 'mulhu', 'addb',
                                  'subb', 'pmulb', 'xor', 'add', 'sub'):
            hits = []                                     # small width: every constant, exactly
            for c in range(1 << self.W):
                cc = np.full_like(a, c)
                x, y = (cc, a) if swapped else (a, cc)
                if self.matches(np_op(op, x, y, 0, self.W)):
                    hits.append(c)
            return hits[:4]
        if op == 'mul':
            nz = a != 0
            cands = set()
            for i in np.nonzero(nz)[0][:4].tolist():
                ai, ti = int(a[i]), int(t[i])
                if ai & 1:
                    cands.add(ti * pow(ai, -1, 1 << self.W) & M)
            return [c for c in cands if self.matches(np_op('mul', a, np.full_like(a, c), 0, self.W))]
        return []

    def abstract_ok(self, op, a_arr, a_inputs):
        """Feature 1: may op(a, unknown constant) still meet the spec? (sound: rejects only when no constant works)"""
        if 'demanded' in self.prune and not (self.spec_reads <= set(a_inputs)):
            self.stats.pruned['demanded'] += 1
            return False
        W = self.W
        akb = self.kb_of(a_arr)
        if op in ('shli', 'shri', 'sari'):
            out = O.kb(op, [akb], W, None)
        elif op in synth.UNARY:
            return True
        else:
            out = O.kb(op, [akb, O.kb_top(W)], W)
        v, m = out
        care = int(self.care_np)
        if 'known-bits' in self.prune:
            known = ~m & care & self.M
            if known & self.spec_varies or (known & (v ^ self.spec_fixed1) & ~self.spec_varies & care):
                self.stats.pruned['known-bits'] += 1
                return False
        if 'range' in self.prune and care == self.M:
            if v > self.spec_lo or (v | m) < self.spec_hi:
                self.stats.pruned['range'] += 1
                return False
        return True

    # ------------------------------------------------------------ the search
    def run(self, max_len=4, time_limit=None, log=print):
        t0 = time.time()
        W, M = self.W, self.M
        n_in = self.spec['inputs']
        self.vals = []
        seen = {}
        by_len = {0: []}

        def add(expr, nodes, arr, inputs, ops_used):
            s = self.sig(arr) if 'behaviour' in self.dedupe else None
            new_len = len(nodes) + (0 if expr[0] in ('in', 'const') else 1)
            if s is not None and s in seen:
                old = self.vals[seen[s]]
                if len(old.nodes) <= new_len:
                    self.stats.dropped_behaviour += 1
                    return None
            vid = len(self.vals)
            nodes = nodes | ({vid} if expr[0] not in ('in', 'const') else frozenset())
            c = Candidate(expr, frozenset(nodes), s or b'', frozenset(inputs), tuple(ops_used),
                          O.floor(ops_used, self.machine) or 0.0 if ops_used else 0.0)
            self.vals.append(c)
            self.arrs.append(arr)
            if expr[0] in ('in', 'const'):
                self.subs.append(frozenset())
            if s is not None:
                seen[s] = vid
            self.stats.kept += 1
            return vid

        self.arrs = []
        self.subs = []
        for i in range(n_in):
            add(('in', i), frozenset(), self.cols[i], {i}, ())
            by_len[0].append(len(self.vals) - 1)
        consts = []
        for c in self.pool:
            vid = add(('const', c), frozenset(), np.full(len(self.bank), c, dtype=np.uint64), set(), ())
            if vid is not None:
                consts.append(vid)
        leaves = list(by_len[0])
        best = None                                         # (floor or length, prog, cid)
        found = []

        def consider(cid):
            nonlocal best
            prog = self.program(cid)
            cex = self.verify(prog)
            if cex is not None:
                if not self.exhaustive:
                    self.set_bank(self.bank + [cex])
                    self.arrs = None                      # bank changed: signatures are stale; restart length
                return False
            cost = self.vals[cid].floor if self.objective == 'floor' else len(prog)
            found.append((cost, prog, cid))
            if best is None or cost < best[0]:
                best = (cost, prog, cid)
            return True

        for L in range(1, max_len + 1):
            by_len[L] = []
            built_here = 0
            # pairs (a, b) whose DAG has L - 1 instructions: b drawn from a's own subterms, the inputs and the
            # pool (it adds nothing), or from the values of exactly the missing length (disjoint from a)
            for op in self.ops:
                unary = op in synth.UNARY
                imm = op in synth.SHIFT_IMM
                comm = op in O.COMMUTES and 'commute' in self.dedupe
                for k in range(L):
                    for a in by_len[k]:
                        va = self.vals[a]
                        if unary and not imm:
                            if k != L - 1:
                                continue
                            cands = [(a, None, 0)]
                        elif imm:
                            if k != L - 1:
                                continue
                            cands = [(a, None, kk) for kk in range(1, W)]
                        else:
                            r = L - 1 - k
                            if r == 0:
                                bs = list(self.subs[a]) + leaves + consts
                            else:
                                bs = by_len.get(r, []) if r < L else []
                            cands = []
                            for b in bs:
                                if comm and r == 0 and b in self.subs[a] and False:
                                    pass
                                if comm and r > 0 and r == k and b < a:
                                    self.stats.dropped_commute += 1
                                    continue
                                cands.append((a, b, 0))
                                if not comm:
                                    cands.append((b, a, 0))
                        for x, y, kk in cands:
                            if not self.vals[x].inputs and (y is None or not self.vals[y].inputs):
                                continue
                            nodes = self.vals[x].nodes | (self.vals[y].nodes if y is not None else frozenset())
                            if len(nodes) != L - 1:
                                continue
                            used = self.vals[x].ops_used + (self.vals[y].ops_used if y is not None else ()) + (op,)
                            if self.objective == 'floor' and best is not None:
                                f = O.floor(used, self.machine)
                                if f is None or f >= best[0]:
                                    continue
                            arr = np_op(op, self.arrs[x], self.arrs[y] if y is not None else None, kk, W)
                            self.stats.built += 1
                            built_here += 1
                            if L == max_len and self.objective == 'length' and not self.matches(arr):
                                continue                  # the last length: only a match matters, keep nothing
                            ins = self.vals[x].inputs | (self.vals[y].inputs if y is not None else frozenset())
                            vid = add((op, x, y, kk if (unary or imm) else None), nodes, arr, ins, used)
                            if vid is None:
                                continue
                            self.subs.append(self.subs[x] | (self.subs[y] if y is not None else frozenset())
                                             | {x} | ({y} if y is not None else set()))
                            by_len[L].append(vid)
                            if self.matches(arr) and consider(vid) and self.objective == 'length':
                                self.stats.seconds = time.time() - t0
                                return best, found
                            if self.arrs is None:
                                return self._restart(max_len, time_limit, log, t0)
                        if time_limit and time.time() - t0 > time_limit:
                            self.stats.seconds = time.time() - t0
                            return best, found
            # final instruction with a solved constant: op(a, c) for a of length L - 1
            for op in self.ops:
                if op in synth.UNARY and op not in synth.SHIFT_IMM:
                    continue
                if op not in ('xor', 'add', 'sub', 'and', 'or', 'andn', 'mul', 'shli', 'shri', 'sari') and not (
                        self.W <= 8 and op in ('min', 'max', 'shl', 'shr', 'sar', 'mulhu', 'addb', 'subb', 'pmulb')):
                    continue
                for a in [v for k in range(L) for v in by_len[k] if len(self.vals[v].nodes) == L - 1]:
                    va = self.vals[a]
                    for swapped in ((False, True) if op in ('sub', 'shl', 'shr', 'sar', 'andn') else (False,)):
                        self.stats.final_tried += 1
                        if self.prune and not self.abstract_ok(op, self.arrs[a], va.inputs):
                            continue
                        for c in self.solve_last(op, self.arrs[a], swapped):
                            self.stats.solved += 1
                            if op in synth.SHIFT_IMM:
                                expr, k = (op, a, None, c), c
                                arr = np_op(op, self.arrs[a], None, c, W)
                            else:
                                cv = add(('const', c), frozenset(), np.full(len(self.bank), c, dtype=np.uint64), set(), ())
                                if cv is None:
                                    cv = seen[self.sig(np.full(len(self.bank), c, dtype=np.uint64))]
                                x, y = (cv, a) if swapped else (a, cv)
                                expr = (op, x, y, None)
                                arr = np_op(op, self.arrs[x], self.arrs[y], 0, W)
                            used = va.ops_used + (op,)
                            vid = len(self.vals)
                            self.vals.append(Candidate(expr, va.nodes | {vid}, self.sig(arr), va.inputs, used,
                                                       O.floor(used, self.machine) or 0.0))
                            self.arrs.append(arr)
                            self.subs.append(self.subs[a] | {a})
                            if self.matches(arr) and consider(vid) and self.objective == 'length':
                                self.stats.seconds = time.time() - t0
                                return best, found
                            if self.arrs is None:
                                return self._restart(max_len, time_limit, log, t0)
            self.stats.classes[L] = len(by_len[L])
            log(f'length {L}: {built_here:,} values built, {len(by_len[L]):,} classes kept'
                + (f'; best so far floor {best[0]:.3g}' if best and self.objective == 'floor' else ''))
            if best and self.objective == 'length':
                break
        self.stats.seconds = time.time() - t0
        return best, found

    def _restart(self, max_len, time_limit, log, t0):
        log(f'  counterexample added to the bank ({len(self.bank)} points); restarting')
        best, found = self.run(max_len, time_limit, log)
        return best, found
