"""Is an identity of machine words true at every width? Decided by a finite machine that reads the words least bit first.

AI-assisted (Claude), human review required. Used by `santa rules check` and `santa rules prove`.

Bit i of x + y depends on the bits up to i only through a carry. So do - & | ^ ~, a multiplication by a constant (its carry is below the constant),
and == and the comparisons (what the bits so far say). An identity built from them is a machine with finitely many states, whatever the width; it is
true at every width exactly when no reachable state, taken as the end of the word, breaks it. (H. S. Warren, "Functions realizable with word-parallel
logical and two's-complement addition instructions", CACM 1977, for the functions; S. Bhat, L. Stefanesco, C. Hughes, T. Grosser, "Certified Decision
Procedures for Width-Independent Bitvector Predicates", OOPSLA 2025, for this as a decision procedure, verified in Lean. This one is not verified.)

A right shift by a constant k needs bits not read yet: the machine guesses the next k, drops the guess when a bit turns out otherwise, and at the end of
the word the guessed bits past the top must be 0 (LShR) or copies of the sign (>>). That is exact too, at 2^k times the states.

WIDTH stands for the width: x >> (WIDTH - 1) is the sign spread over the word, LShR(x, WIDTH - 1) the top bit, 1 << (WIDTH - 1) the word with only the top
bit set. One guess each: the sign, or that this bit is the last.

Not covered, and said so: a product of two variables, a shift by a variable, division, remainder.
A constant is cut to the width, as in z3 and C; a shift by the width or more gives 0 (or all sign bits).
"""
import itertools
import re


class NotCovered(Exception):
    pass


class Node:
    """an expression; equal expressions are one object"""
    table = {}

    def __new__(cls, op, *a):
        k = (op, *a)
        if k not in cls.table:
            n = cls.table[k] = object.__new__(cls)
            n.op, n.a = op, a
        return cls.table[k]

    def __hash__(self): return id(self)
    def __add__(self, o): return Node('+', self, word(o))
    def __radd__(self, o): return Node('+', word(o), self)
    def __sub__(self, o): return Node('-', self, word(o))
    def __rsub__(self, o): return Node('-', word(o), self)
    def __and__(self, o): return Node('&', self, word(o))
    def __rand__(self, o): return Node('&', word(o), self)
    def __or__(self, o): return Node('|', self, word(o))
    def __ror__(self, o): return Node('|', word(o), self)
    def __xor__(self, o): return Node('^', self, word(o))
    def __rxor__(self, o): return Node('^', word(o), self)
    def __invert__(self): return Node('~', self)
    def __neg__(self): return Node('-', word(0), self)
    def __lshift__(self, k): return Node('last', self) if top(k) else Node('*', self, 1 << amount(k))
    def __rshift__(self, k): return shifted('sar', self, k)

    def __mul__(self, o):
        o = word(o)
        if o.op == 'const':
            return Node('*', self, o.a[0])
        if self.op == 'const':
            return Node('*', o, self.a[0])
        raise NotCovered('a product of two variables')
    __rmul__ = __mul__

    def _no(self, *_):
        raise NotCovered('division or remainder')
    __floordiv__ = __truediv__ = __mod__ = __rfloordiv__ = __rmod__ = __div__ = _no

    def __eq__(self, o): return Test('eq', self, word(o))
    def __ne__(self, o): return Test('not', Test('eq', self, word(o)))
    def __lt__(self, o): return Test('slt', self, word(o))
    def __gt__(self, o): return Test('slt', word(o), self)
    def __ge__(self, o): return Test('not', Test('slt', self, word(o)))
    def __le__(self, o): return Test('not', Test('slt', word(o), self))


class Width:
    """WIDTH - less"""
    def __init__(self, less=0): self.less = less
    def __sub__(self, k): return Width(self.less + k)
    def __add__(self, k): return Width(self.less - k)

    def _no(self, *_):
        raise NotCovered('WIDTH other than as a shift by WIDTH - 1')
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __radd__ = __rsub__ = __mul__ = __rmul__ = _no

    def __rlshift__(self, x): return word(x) << self


class Test:
    """a condition on whole words"""
    def __init__(self, op, *a): self.op, self.a = op, a
    def __bool__(self): raise NotCovered('and / or between conditions: write And(..), Or(..)')


def word(x):
    if isinstance(x, Node):
        return x
    if isinstance(x, bool) or not isinstance(x, int):
        raise NotCovered(f'{x!r} is not a word')
    return Node('const', x)


def top(k):
    """is this shift by WIDTH - 1?"""
    if isinstance(k, Width) and k.less != 1:
        raise NotCovered('a shift by WIDTH other than WIDTH - 1')
    return isinstance(k, Width)


def amount(k):
    if isinstance(k, Node) and k.op == 'const':
        k = k.a[0]
    if not isinstance(k, int) or k < 0:
        raise NotCovered('a shift by a variable')
    return k


def shifted(op, x, k):
    x = word(x)
    if top(k):
        return Node('sign' if op == 'sar' else 'top', x)
    k = amount(k)
    return Node(op, x, k) if k else x


WORDS = {'WIDTH': Width(), 'LShR': lambda x, k: shifted('shr', x, k), 'ULT': lambda a, b: Test('ult', word(a), word(b)), 'UGT': lambda a, b: Test('ult', word(b), word(a)),
         'UGE': lambda a, b: Test('not', Test('ult', word(a), word(b))), 'ULE': lambda a, b: Test('not', Test('ult', word(b), word(a))),
         'And': lambda *t: Test('and', *t), 'Or': lambda *t: Test('or', *t), 'Not': lambda t: Test('not', t)}


def parse(text, names):
    return eval(text, {'__builtins__': {}, **WORDS}, {n: Node('var', n) for n in names})


class Machine:
    """states: a tuple of small integers. step(state, bits) gives the next one, or None when a guess about a later bit was wrong."""

    def __init__(self, pre, goal, names):
        self.names = names
        order, tests, seen = [], [], set()

        def go(n):
            if n in seen:
                return
            seen.add(n)
            for c in n.a:
                if isinstance(c, Node):
                    go(c)
            order.append(n)

        def go_test(t):
            for c in t.a:
                go(c) if isinstance(c, Node) else go_test(c)
            if t.op in ('eq', 'ult', 'slt'):
                tests.append(t)
        for t in (pre, goal):
            if t is not None:
                go_test(t)
        # one window of guessed bits for each shifted expression, as long as its longest shift
        self.window = {}
        for n in order:
            if n.op in ('shr', 'sar'):
                k = (n.a[0], n.op)
                self.window[k] = max(self.window.get(k, 0), n.a[1])
        L, init, name = [], [], {n: f'b{i}' for i, n in enumerate(order)}

        def slot(first):
            init.append(first)
            return len(init) - 1
        self.win_slot, guess = {}, {}
        for j, ((e, op), k) in enumerate(self.window.items()):
            self.win_slot[e, op] = slot(None)
            guess[e, op] = f'g{j}'
            L.append(f'w{j} = s[{self.win_slot[e, op]}] | g{j} << {k}')
        # the sign of each expression whose sign is used, guessed; and whether this bit is the last, guessed
        self.guess_slot, self.last_slot = {}, None
        for n in order:
            if n.op in ('sign', 'top') and n.a[0] not in self.guess_slot:
                self.guess_slot[n.a[0]] = slot(None)
        if any(n.op == 'last' for n in order):
            self.last_slot = slot(0)
            guess['last'] = 'last'
            L.append(f'if s[{self.last_slot}]: return None')
        nxt, wn = {}, {k: f'w{j}' for j, k in enumerate(self.window)}
        for n in order:
            b, o = name[n], n.op
            x = [name[c] for c in n.a if isinstance(c, Node)]
            if o == 'var':
                L.append(f'{b} = v{names.index(n.a[0])}')
            elif o == 'const':
                i = slot(n.a[0])
                L.append(f'{b} = s[{i}] & 1')
                nxt[i] = f's[{i}] >> 1'
            elif o in '&|^':
                L.append(f'{b} = {x[0]} {o} {x[1]}')
            elif o == '~':
                L.append(f'{b} = 1 - {x[0]}')
            elif o in '+-*':
                i = slot(1 if o == '-' else 0)
                L.append(f't{i} = s[{i}] + ' + (f'{x[0]} + {x[1]}' if o == '+' else f'{x[0]} + 1 - {x[1]}' if o == '-' else f'{x[0]} * {n.a[1]}'))
                L.append(f'{b} = t{i} & 1')
                nxt[i] = f't{i} >> 1'
            elif o == 'sign':
                L.append(f'{b} = s[{self.guess_slot[n.a[0]]}]')
            elif o == 'top':
                i = slot(1)                                                 # only the lowest bit
                L.append(f'{b} = s[{i}] & s[{self.guess_slot[n.a[0]]}]')
                nxt[i] = '0'
            elif o == 'last':
                i = slot(2)                                                 # the lowest bit of the shifted word, once read
                L.append(f'x{i} = {x[0]} if s[{i}] == 2 else s[{i}]')
                L.append(f'{b} = last & x{i}')
                nxt[i] = f'x{i}'
            else:
                L.append(f'{b} = {wn[n.a[0], o]} >> {n.a[1]} & 1')
            for (e, op), w in wn.items():
                if e is n:
                    L.append(f'if {w} & 1 != {b}: return None')
                    nxt[self.win_slot[e, op]] = f'{w} >> 1'
        self.sign_slot = {}
        for (e, op) in self.window:
            if op == 'sar' and e not in self.sign_slot:
                i = self.sign_slot[e] = slot(0)
                nxt[i] = name[e]
        for e, i in self.guess_slot.items():
            nxt[i] = f's[{i}]'
            if e not in self.sign_slot:
                j = self.sign_slot[e] = slot(0)
                nxt[j] = name[e]
        if self.last_slot is not None:
            nxt[self.last_slot] = 'last'
        self.test_slot = {}
        for t in tests:
            x, y = name[t.a[0]], name[t.a[1]]
            i = self.test_slot[id(t)] = slot(1 if t.op == 'eq' else 0)
            u = f'(s[{i}] & 1 if {x} == {y} else {y})'
            nxt[i] = f's[{i}] & ({x} == {y})' if t.op == 'eq' else u if t.op == 'ult' else f'{u} | ({u} ^ {x} ^ {y}) << 1'      # below, unsigned; and signed
        args = [f'v{i}' for i in range(len(names))] + list(guess.values())
        src = f'def step(s, b):\n    {", ".join(args)}, = b\n    ' + '\n    '.join(L) + f'\n    return ({", ".join(nxt[i] for i in range(len(init)))},)'
        d = {}
        exec(src, d)
        self.step, self.bits, self.pre, self.goal = d['step'], list(itertools.product((0, 1), repeat=len(args))), pre, goal
        self.start = []
        if sum(self.window.values()) + len(self.guess_slot) + len(args) > 18:
            raise NotCovered('right shifts that need more than about 16 guessed bits; a shift by all but one bit is written WIDTH - 1')
        free = [(i, 1 << self.window[k]) for k, i in self.win_slot.items()] + [(i, 2) for i in self.guess_slot.values()]
        for g in itertools.product(*(range(n) for _, n in free)):
            s = list(init)
            for (i, _), v in zip(free, g):
                s[i] = v
            self.start.append(tuple(s))

    def value(self, t, s):
        if t.op == 'and':
            return all(self.value(x, s) for x in t.a)
        if t.op == 'or':
            return any(self.value(x, s) for x in t.a)
        if t.op == 'not':
            return not self.value(t.a[0], s)
        v = s[self.test_slot[id(t)]]
        return bool(v >> 1 if t.op == 'slt' else v & 1)

    def broken(self, s):
        """does a word that ends in this state break the claim?"""
        for (e, op), k in self.window.items():
            w = s[self.win_slot[e, op]]
            if w != (0 if op == 'shr' or not s[self.sign_slot[e]] else (1 << k) - 1):
                return False                                                # the guess about the bits past the top was wrong
        if any(s[i] != s[self.sign_slot[e]] for e, i in self.guess_slot.items()) or self.last_slot is not None and not s[self.last_slot]:
            return False
        return (self.pre is None or self.value(self.pre, s)) and not self.value(self.goal, s)


def decide(lhs, rhs, pre=None, names=None, limit=300_000, look=64):
    """{'from': w}: true at every width from w up (w = 1: at every width), with the number of states; 'fails': the widths up to `look` where it is false, with the
    values that show it at the smallest one; 'from' is None when it still fails at width `look`. Raises NotCovered."""
    texts = ' '.join([lhs, rhs, pre or ''])
    names = names or sorted(set(re.findall(r'\b[A-Za-z_]\w*\b', texts)) - set(WORDS))
    if len(names) > 8:
        raise NotCovered('more than 8 variables')
    goal = word(parse(lhs, names)) == word(parse(rhs, names))
    p = parse(pre, names) if pre else None
    if p is not None and not isinstance(p, Test):
        raise NotCovered('a precondition that is not a condition')
    if goal.a[0] is goal.a[1]:
        return {'from': 1, 'states': 1, 'fails': [], 'example': None}
    m = Machine(p, goal, names)
    ids, states, come = {}, [], []
    for s in m.start:
        ids[s] = len(states)
        states.append(s)
        come.append(None)
    after, bad, first = [], [], None
    for i, s in enumerate(states):                                          # grows while it runs
        nxt = {}
        for b in m.bits:
            t = m.step(s, b)
            if t is None:
                continue
            j = ids.get(t)
            if j is None:
                j = ids[t] = len(states)
                if j >= limit:
                    raise NotCovered(f'more than {limit:,} states')
                states.append(t)
                come.append((i, b))
            nxt[j] = b
        after.append(nxt)
    bad = {i for i, s in enumerate(states) if m.broken(s)}
    fails, example, layer = [], None, set(range(len(m.start)))
    trail = []
    if bad:
        for w in range(1, look + 1):
            layer = {j for i in layer for j in after[i]}
            trail.append(layer)
            hit = layer & bad
            if hit:
                fails.append(w)
                if example is None:
                    example = _values(m, after, trail, min(hit), len(m.start))
    start = fails[-1] + 1 if fails else 1
    if start > look:
        return {'from': None, 'states': len(states), 'fails': fails, 'example': example}
    if fails:                                                               # nothing reachable from width `start` on may be bad
        todo = set(trail[start - 1])
        seen = set(todo)
        while todo:
            todo = {j for i in todo for j in after[i]} - seen
            seen |= todo
        if seen & bad:
            return {'from': None, 'states': len(states), 'fails': fails, 'example': example}
    return {'from': start, 'states': len(states), 'fails': fails, 'example': example}


def _values(m, after, trail, end, starts):
    bits = []
    for w in range(len(trail) - 1, -1, -1):
        before = trail[w - 1] if w else range(starts)
        i = next(i for i in before if end in after[i])
        bits.append(after[i][end])
        end = i
    bits.reverse()
    return len(trail), {n: sum(b[k] << i for i, b in enumerate(bits)) for k, n in enumerate(m.names)}


def say(r, least=1):
    """one phrase; least: the smallest width the rule claims"""
    if r['from'] == 1:
        return f'every width ({r["states"]:,} states)'
    if r['from'] is not None and r['from'] <= max(least, 1):
        return f'every width from {r["from"]} up ({r["states"]:,} states)'
    f = r['fails']
    return f'FALSE at width{"s" if len(f) > 1 else ""} ' + ', '.join(map(str, f[:6])) + (', ...' if len(f) > 6 else '') + (f'; true from {r["from"]} up' if r['from'] else '')
