"""santa explore: compiler output and SANTA's shorter version of it, side by side in Compiler Explorer.
AI-assisted (Claude), human review required.

    python3 -m santa explore serve CE_DIR [--cc CC] [--cxx CXX] [--port 10240]     set up a checkout of Compiler Explorer, start it, open the page
    python3 -m santa explore config CE_DIR [--cc CC] [--cxx CXX]                   only write its configuration
    python3 -m santa explore rewrite FILE.s [-o OUT.s]                             no browser: assembly in, shorter assembly out
    python3 -m santa explore check FILE.s [--solver CMD]                           prove the replacements in that file again, from its comments
    python3 -m santa explore cc [--cc CC] -- ARGS...                               a compiler: CC ARGS, with its assembly rewritten on the way

CE_DIR is a clone of https://github.com/compiler-explorer/compiler-explorer (it needs Node.js). Nothing in it is patched: it gets two
compilers, CC as it is and CC with SANTA behind it, in etc/config/c.local.properties and c++.local.properties.

`santa window` finds shorter code and leaves the edit to the reader; this makes the edit. A find is used only when

    z3 proved it equal for all inputs (santa/a64win.py), and the longest way from an input to the result is no longer, by M2 latencies;
    every input is still in a register where the new code goes, and a result in between fits a register the old code wrote and nobody
    reads any more (callers compiled with -fipa-ra may rely on the other registers);
    it is shorter as written, a mov included.

After each round the whole text is analysed again, so no find rests on code that another one changed. Functions with inline assembly or
exception tables are left as they are. AArch64 general registers only: NEON code and other processors pass through unchanged.

Above each replacement a comment gives the old and the new instructions, what is known about their inputs, and the claim itself in SMT-LIB:
are there inputs for which the two differ? The solver's answer, unsat, is the proof. `check` asks again: z3, or any solver that reads
SMT-LIB files (--solver cvc5). The comment holds the question, not the solver's steps, and it rests on SANTA's model of the instructions, which
`santa window --arm --check-model` compares with the chip. --proof short leaves out the SMT-LIB, --proof none the comments.

The proof is of each replaced group. The splicing is ordinary code, tested by running (tests/test_explore.py), not proved.
Fewer instructions is a lead until it is timed.
"""
import argparse
import hashlib
import itertools
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time

from . import a64win as A
from . import neonwin as N
from .a64win import FLAGS

HERE = os.path.dirname(os.path.abspath(__file__))
DEBUG = re.compile(r'^\s*\.section\s+(\.debug|__DWARF|\.note|\.eh_frame|\.llvm_addrsig)')
SECTION = re.compile(r'^\s*\.(section|text|data|bss|const|cstring|literal\d+|previous|popsection)\b')
LABEL = re.compile(r'^\s*("[^"]+"|[\w.$]+):')
INLINE = re.compile(r'^\s*(#APP|#NO_APP|//\s*APP\b|//\s*NO_APP|(;|//)\s*InlineAsm (Start|End)|\.inst\b)')
THROWS = re.compile(r'^\s*\.cfi_lsda\b')
SOURCE = re.compile(r'\.(c|cc|cpp|cxx|c\+\+|C|m|mm|i|ii)$')
BARE = re.compile(r'(,\s*|\b(?:lsl|lsr|asr|ror|msl|[us]xt[bhwx])\s+)(-?(?:0x[0-9a-fA-F]+|\d+)\b(?![\w.$]))')
JUMPS = re.compile(r'^(b|b\.\w+|bl|blr|br|ret|cbn?z|tbn?z|blra[ab]z?|bra[ab]z?|reta[ab]|brk|bti|bfi|bfc|bfm|bfxil|bic|bics|bif|bit|bsl|bfcvtn?2?|bfdot|bfmmla|bcax)$')
QUICK = .3                                      # seconds for the short look
READS_ITS_RESULT = ('bfi', 'bfxil', 'bfc', 'movk')


# ---------------------------------------------------------------- what may be touched

def functions(lines):
    """[(name, first line, last line)], 1-based: a label that is not local starts one"""
    starts, text = [], True
    for no, l in enumerate(lines, 1):
        if SECTION.match(l):
            text = '.text' in l or '__text' in l or bool(re.match(r'^\s*\.(previous|popsection)', l))
        m = LABEL.match(l)
        if m and text and not re.match(r'^"?(\.?L|l_|ltmp|\d)', m.group(1)):
            starts.append((m.group(1).strip('"'), no))
    return [(name, a, b - 1) for (name, a), b in zip(starts, [x for _, x in starts[1:]] + [len(lines) + 1])]


def refused(lines):
    """{line: why} for functions whose text does not say all that happens in them"""
    out = {}
    for _, a, b in functions(lines):
        part = lines[a - 1:b]
        odd = next((i.mn for i in N.parse('\n'.join(readable(part))) if i.mn[0] == 'b' and not JUMPS.match(i.mn)), None)
        why = 'inline assembly' if any(INLINE.match(l) for l in part) else 'exception tables' if any(THROWS.match(l) for l in part) else f'unknown branch {odd}' if odd else None
        if why:
            out.update(dict.fromkeys(range(a, b + 1), why))
    return out


def readable(lines):
    """the text as `santa window` reads it, line for line. Local labels that only debug information mentions are blanked: -g puts one at nearly
    every instruction, and a label ends a block. GCC writes numbers bare (and w0, w0, 255); they get their #."""
    named, debug = set(), False
    for l in lines:
        if SECTION.match(l):
            debug = bool(DEBUG.match(l))
        if not debug and not re.match(r'^\s*\.(loc|cfi_\w+|loh|file|size)\b', l):
            named.update(re.findall(r'[\w.$]+', LABEL.sub('', l, count=1)))
    lines = [LABEL.sub('', l, count=1) if (m := LABEL.match(l)) and re.match(r'\.?L', m.group(1)) and m.group(1) not in named else l for l in lines]
    return [l if re.match(r'^\s*\.', l) else BARE.sub(r'\1#\2', l) for l in lines]


# ---------------------------------------------------------------- one find, put into the text

def regs(ins):
    """(register numbers read, register written or None)"""
    mn, rest = ins.split(None, 1)
    ops = A.L.split_ops(rest)
    if mn in ('cmp', 'cmn', 'tst', 'ccmp', 'ccmn'):
        return A.regs_in(rest), None
    return A.regs_in(' '.join(ops if mn in READS_ITS_RESULT else ops[1:])), int(re.match(r'[xw](\d+)', ops[0]).group(1))


def carries(ins, where, k, last):
    """with its values in the registers `where`, does every instruction still read the value it means?"""
    now = {where[i]: i for i in range(k) if i in where}
    for s in ins:
        r, w = regs(s)
        if any(now.get(where[x]) != x for x in r):
            return False
        if w is not None:
            now[where[w]] = w
    return now.get(where[last]) == last


def waits(f, inside, reads, ins):
    """does the result come later after the inputs than it did? A.depth does not say: a group may trade a step on the way of a constant,
    which is ready early, for one on the way of x"""
    before = after = 0
    for i, s in enumerate(reads):
        if s.value is not None:
            continue
        old = {id(s): 0}
        for n in inside:
            at = [old[id(v)] for v in n.src.values() if id(v) in old]
            if at:
                old[id(n)] = max(at) + A.depth([n.text])
                if n.other is not None:
                    old[id(n.other)] = old[id(n)]
        new = {i: 0}
        for x in ins:
            (r, w), mn = regs(x), x.split()[0]
            at = [new[v] for v in [*r, *([FLAGS] if mn in A.L.FLAG_USE else [])] if v in new]
            for v in ([] if w is None else [w]) + ([FLAGS] if mn in A.L.FLAG_SET else []):
                new.pop(v, None)
                if at:
                    new[v] = max(at) + A.depth([x])
        before, after = max(before, old.get(id(f.t), 0)), max(after, new.get(A.target(ins[-1]), 0))
    return after > before


def obligation(f, inside, reads, ins, where):
    """what z3 proved about a replacement: (names of the inputs, facts about them, the question in SMT-LIB: unsat when old and new never differ)"""
    import z3
    names = []
    for i, s in enumerate(reads):
        n = f'x{where[i]}' if i in where else f'old_x{s.dst}'
        names.append(n if n not in names else f'{n}_{i}')
    env = {f'v{i}': z3.BitVec(n, 64) for i, n in enumerate(names)}
    old = A.expression(f.t, inside, {id(s): A.L.V(f'v{i}') for i, s in enumerate(reads)})
    new, _ = A.program('; '.join(ins), len(reads))
    q, facts = z3.Solver(), []
    for i, s in enumerate(reads):
        v = env[f'v{i}']
        if s.value is not None:
            q.add(v == s.value)
            facts.append(f'{names[i]} is {s.value:#x}')
        elif s.zeros:
            q.add(v & s.zeros == 0)
            most = A.M64 ^ s.zeros
            facts.append(f'{names[i]} < {most + 1:#x}' if most & most + 1 == 0 else f'{names[i]} has the bits {s.zeros:#x} zero')
    if f.t.care != A.M64:
        facts.append(f'only the bits {f.t.care:#x} of the result are read')
    q.add(z3.Not((A.L.to_z3(old, env) ^ A.L.to_z3(new, env)) & z3.BitVecVal(f.t.care, 64) == 0))
    text = re.sub(r'^;.*$|\(set-info[^)]*\)', '', q.to_smt2(), flags=re.M)
    text = re.sub(r'\(_ bv(\d+) 64\)', lambda m: f'#x{int(m.group(1)):016x}', text)
    short = {}
    text = re.sub(r'\?x\d+|\$x\d+', lambda m: short.setdefault(m.group(0), f't{len(short)}'), text)
    return names, facts, '(set-logic QF_BV) ' + ' '.join(text.split())


def comment(f, inside, reads, ins, where, new, style):
    """the lines above a replacement"""
    if style == 'none':
        return []
    import z3
    was = [x.text for x in inside]
    names, facts, smt = obligation(f, inside, reads, ins, where)
    free = [n for n, s in zip(names, reads) if s.value is None]
    out = [f'santa: {len(was)} -> {len(new)}, equal for every {", ".join(free)} (z3 {z3.get_version_string()}: unsat)', '  was: ' + ' | '.join(was), '  now: ' + ' | '.join(new)]
    if facts:
        out.append('  given: ' + '; '.join(facts))
    if style == 'smt2':
        out += ['  smt2: ' + l for l in textwrap.wrap(smt, 110, break_long_words=False, break_on_hyphens=False)]
    return ['\t// ' + l for l in out]


def claims(text):
    """[(line, first line of the comment, SMT-LIB)] of a rewritten file"""
    out = []
    for no, l in enumerate(text.split('\n'), 1):
        if m := re.match(r'^\s*// (santa: \d+ -> \d+, .*)', l):
            out.append([no, m.group(1), ''])
        elif out and (m := re.match(r'^\s*//   smt2: (.*)', l)):
            out[-1][2] += m.group(1) + ' '
    return out


def check(text, solver=None, log=print):
    """prove the claims in the comments again. True when there are some and each is unsat"""
    good, all_of_them = 0, claims(text)
    for no, title, smt in all_of_them:
        if not smt:
            answer = 'no SMT-LIB in the comment'
        elif solver:
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, 'claim.smt2')
                open(path, 'w').write(smt + '\n')
                r = subprocess.run([*solver, path], capture_output=True, text=True)
                answer = (r.stdout.split() or [r.stderr.strip()[:200] or 'no answer'])[0]
        else:
            import z3
            try:
                s = z3.SolverFor('QF_BV')
                s.set('timeout', 60000)
                s.from_string(smt)
                answer = str(s.check()) if s.assertions() else 'nothing is claimed'
            except z3.Z3Exception as e:
                answer = f'cannot be read: {str(e)[:120]}'
        good += answer == 'unsat'
        log(f'line {no}: {"proved" if answer == "unsat" else "NOT PROVED"} ({answer})  {title.split(",")[0]}')
    log(f'{good} of {len(all_of_them)} proved' + ('' if all_of_them else ': there are no comments of santa explore in this file'))
    return bool(all_of_them) and good == len(all_of_them)


def place(f, inside, reads, ins):
    """(the new instructions in registers of the block, to stand where the last of the group stood, {value: register}), or None when they do not fit there"""
    t, k, last = f.t, len(reads), A.target(ins[-1])
    if last < k:
        return None
    group = {id(x) for x in inside}
    used = {r for s in ins for r in regs(s)[0] if r < k}
    before = f.after[t.pos - 1] if t.pos else {}

    def untouched(s):
        return not any(id(new) != id(old) and id(new) not in group and new is not None and new is not s
                       for new, old in ((f.after[p].get(s.dst), f.after[p - 1].get(s.dst)) for p in range(max(s.pos, 0) + 1, t.pos)))
    where = {last: t.dst}
    for i in used:
        s = reads[i]
        copies = [r for r, v in before.items() if v is s and r != FLAGS]
        if untouched(s):
            where[i] = s.dst
        elif copies:
            where[i] = copies[0]
        else:
            return None
    between = sorted({w for s in ins for w in [regs(s)[1]] if w is not None and w >= k and w != last})
    free = [r for r in dict.fromkeys(x.dst for x in inside if x.dst is not None and x is not t)
            if r != t.dst and (v := f.after[t.pos].get(r)) is not None and (id(v) in group or v.last <= t.pos and not v.last >= 1 << 30)]
    for pick in itertools.product([t.dst, *free], repeat=len(between)):
        w = {**where, **dict(zip(between, pick))}
        if carries(ins, w, k, last):
            names = [str(w.get(i, 31)) for i in range(k)]
            out = A.rename(ins, names, k, t.dst)
            return [re.sub(r'\b([xw])t(\d+)\b', lambda m: m.group(1) + str(w[int(m.group(2)) + k]), s) for s in out], where
    return None


def dead(code, returns):
    """the instructions whose results nobody reads (a constant that only replaced code used, say)"""
    bl, succ = N.blocks(code)
    out, gone = A.live_out(code, bl, succ, returns), []
    for (a, b), live in zip(bl, out):
        live = set(live)
        for i in reversed(code[a:b]):
            r, w, whole = A.effects(i, returns)
            if A.modelled(i) and w and not w & live:
                gone.append(i)
                continue
            if whole:
                live -= w
            live |= r
    return gone


# ---------------------------------------------------------------- answers kept between runs: a page recompiles at every keystroke

class Kept(dict):
    """the memo of a64win.solve, with finished answers in a file. The version of the search is part of the key."""

    def __init__(self, path):
        super().__init__()
        self.db, self.seen, self.tried = None, set(), {}             # tried: {key: seconds a search was given in vain}
        self.version = hashlib.sha256(b''.join(open(os.path.join(HERE, f), 'rb').read() for f in ('a64win.py', 'a64win.c', 'lift.py'))).hexdigest()
        if path:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                self.db = sqlite3.connect(path, timeout=10)
                self.db.execute('create table if not exists answers (key text primary key, answer text)')
                self.db.execute('create table if not exists tried (key text primary key, seconds real)')
            except (OSError, sqlite3.Error):
                self.db = None

    def name(self, key):
        return hashlib.sha256((self.version + repr(key)).encode()).hexdigest()

    def look(self, keys):
        for k in keys:
            if self.db and k not in self:
                try:
                    r = self.db.execute('select answer from answers where key = ?', (self.name(k),)).fetchone()
                    t = r or self.db.execute('select seconds from tried where key = ?', (self.name(k),)).fetchone()
                except sqlite3.Error:
                    return
                if r:
                    self[k] = json.loads(r[0])
                    self.seen.add(k)
                elif t:
                    self.tried[k] = max(t[0], self.tried.get(k, 0))

    def save(self):
        if not self.db:
            return
        rows = [(self.name(k), json.dumps(r)) for k, r in self.items() if k not in self.seen and len(r) == 3 and finished(k, r)]
        try:
            with self.db:
                self.db.executemany('insert or replace into answers values (?, ?)', rows)
                self.db.executemany('insert or replace into tried values (?, ?)', [(self.name(k), t) for k, t in self.tried.items()])
        except sqlite3.Error:
            pass


def finished(key, r):
    """found, or searched to the end"""
    return bool(r) and bool(r[0] or key[5] in r[1] and not r[2])


def _worker(x):
    n, key, seconds, timeout = x
    try:
        return n, A.answer(key, seconds, timeout)
    except Exception as e:                                           # one odd group must not stop the page
        return n, (None, [], 0, f'{type(e).__name__}: {e}')


def solve(keys, memo, jobs, seconds, end):
    """a64win.solve with an end that holds: somebody waits for this page. What is not finished by then is dropped"""
    import multiprocessing as mp
    keys = sorted(dict.fromkeys(keys), key=lambda k: (k[5], len(k[2])))      # the small questions first
    A.engine()                                                       # build it once, before the workers need it
    pool = mp.get_context('fork' if sys.platform.startswith('linux') else 'spawn').Pool(max(1, min(jobs, len(keys))))
    try:
        todo = pool.imap_unordered(_worker, [(n, k, seconds, int(2000 * seconds)) for n, k in enumerate(keys)])
        for _ in keys:
            n, r = todo.next(max(.01, end - time.monotonic()))
            memo[keys[n]] = r
            if not finished(keys[n], r):
                memo.tried[keys[n]] = max(seconds, memo.tried.get(keys[n], 0))
    except mp.TimeoutError:
        pass
    finally:
        pool.terminate()
        pool.join()


# ---------------------------------------------------------------- the rewrite

def size_of(lines, name):
    a, b = next(((a, b) for n, a, b in functions(lines) if n == name), (1, 0))
    return len(N.parse('\n'.join(lines[a - 1:b])))


def rewrite(text, returns=2, size=5, deep=False, seconds=3, budget=20, jobs=1, memo=None, proof='smt2'):
    """(new text, {'finds': [...], 'functions': {name: [before, after]}, 'late': groups there was no time for, 'hard': groups given up after `seconds`, 'refused': {name: why}})"""
    lines, memo, end = text.split('\n'), Kept(None) if memo is None else memo, time.monotonic() + budget
    fns = [n for n, _, _ in functions(lines)]
    old = {n: size_of(lines, n) for n in fns}
    no_go = refused(lines)
    report = {'finds': [], 'refused': {n: no_go[a] for n, a, _ in functions(lines) if a in no_go}, 'functions': {}, 'late': 0, 'hard': 0, 'seconds': seconds}
    if re.search(r'^\s*\.macro\b', text, re.M) or any(INLINE.match(l) for l in lines) and not re.search(r'__TEXT,__text', text) and \
            any(';' in l.split('//')[0] for l in lines if not l.lstrip().startswith(('#', '.'))):
        report['refused'] = dict.fromkeys(fns, 'macros, or several statements on a line')
        return text, report
    steps = [min(QUICK, seconds), seconds]             # everything gets a short look, and its finds are used, before anything gets a long one
    while steps:
        changed, no_go = False, refused(lines)
        asked, _ = A.questions('\n'.join(readable(lines)), None, None, size, deep, returns)
        asked = [f for f in asked if not any(x.no in no_go or LABEL.match(lines[x.no - 1]) for inside, _, _ in f.groups for x in inside)]
        keys = [k for f in asked for _, _, k in f.groups]
        memo.look(keys)
        ask = [k for k in keys if not finished(k, memo.get(k)) and memo.tried.get(k, 0) < steps[0]]
        if ask and time.monotonic() < end:
            solve(ask, memo, jobs, steps[0], end)
        open_ = {k for k in keys if not finished(k, memo.get(k))}
        report['hard'] = sum(memo.tried.get(k, 0) >= seconds for k in open_)
        report['late'] = len(open_) - report['hard']
        best = {}                                                    # one find for each block and round
        for f in asked:
            for inside, reads, key in f.groups:
                r = memo.get(key)
                if not r or not r[0]:
                    continue
                placed, was = place(f, inside, reads, r[0][0]), [x.text for x in inside]
                if placed is None:
                    continue
                new, where = placed
                if len(new) >= len(was) or A.depth(new) > A.depth(was) or waits(f, inside, reads, r[0][0]):
                    continue
                rank = len(was) - len(new), A.depth(was) - A.depth(new), -len(was)
                if id(f.after) not in best or rank > best[id(f.after)][0]:
                    best[id(f.after)] = rank, f, inside, new, was, (reads, r[0][0], where)
        edit = {}
        for _, f, inside, new, was, how in best.values():
            for x in inside:
                edit[x.no] = []
            edit[f.t.no] = comment(f, inside, how[0], how[1], how[2], new, proof) + ['\t' + re.sub(r'\s+', '\t', s, count=1) for s in new]
            report['finds'].append({'before': was, 'after': new, 'cycles': [A.depth(was), A.depth(new)], 'proof': 'z3, every input'})
        if edit:
            lines = [y for no, l in enumerate(lines, 1) for y in edit.get(no, [l])]
            changed = True
            while True:                                              # what only the old code read
                no_go = refused(lines)
                gone = {i.no: i.text for i in dead(N.parse('\n'.join(readable(lines))), returns) if i.no not in no_go and not LABEL.match(lines[i.no - 1])}
                if not gone:
                    break
                lines = [y for no, l in enumerate(lines, 1) for y in ([l] if no not in gone else [] if proof == 'none' else [f'\t// santa: removed, its result is not read: {gone[no]}'])]
        if not changed:
            steps.pop(0)
    memo.save()
    report['functions'] = {n: [old[n], size_of(lines, n)] for n in fns if old[n]}
    return '\n'.join(lines), report


def summary(report):
    out = [f'santa: {n}: {a} -> {b} instructions' for n, (a, b) in report['functions'].items() if a != b]
    out += [f'santa: {n}: left as it is ({why})' for n, why in report['refused'].items()]
    n = len(report['finds'])
    out.append(f'santa: {n} replacement{"" if n == 1 else "s"}, each proved by z3 for every input; not timed' if n else 'santa: nothing shorter found')
    if report['late']:
        out.append(f'santa: no time left for {report["late"]} groups; compile again, or raise --budget')
    if report.get('hard'):
        out.append(f'santa: {report["hard"]} groups are too hard for {report["seconds"]:g} s each (--seconds)')
    return '\n'.join(out)


# ---------------------------------------------------------------- a compiler with SANTA behind it

def compile_with(cc, args, **options):
    """run CC ARGS with the assembly rewritten on the way. The exit status"""
    plain = lambda why=None: (why and print(f'santa: {why}; this is plain compiler output', file=sys.stderr), subprocess.run([*cc, *args]).returncode)[1]
    takes = {'-o', '-I', '-D', '-U', '-include', '-isystem', '-iquote', '-MF', '-MT', '-MQ', '-x', '-target', '-arch', '-isysroot', '-Xclang', '-mllvm', '-L', '-l', '-framework'}
    sources = [i for i, a in enumerate(args) if SOURCE.search(a) and not a.startswith('-') and not (i and args[i - 1] in takes)]
    if not sources or {'-E', '-fsyntax-only', '-M', '-MM', '-emit-llvm', '--version', '-###'} & set(args) or any(a.startswith('-print') for a in args):
        return plain()
    if len(sources) > 1:
        return plain('one source file at a time')
    if any(a.startswith('-flto') for a in args):
        return plain('with -flto there is no assembly yet')
    choose = [a for i, a in enumerate(args) if a.startswith(('--target', '-m')) or a in ('-target', '-arch') or i and args[i - 1] in ('-target', '-arch')]
    machine = subprocess.run([*cc, *choose, '-dumpmachine'], capture_output=True, text=True).stdout.strip()
    if not re.match(r'(aarch64|arm64)', machine):
        return plain(f'only AArch64 is rewritten, not {machine or "this target"}')
    at = next((i for i, a in enumerate(args) if a == '-o'), None)
    out = args[at + 1] if at is not None and at + 1 < len(args) else None
    rest = [a for i, a in enumerate(args) if at is None or i not in (at, at + 1)]
    source = args[sources[0]]
    with tempfile.TemporaryDirectory() as d:
        s = os.path.join(d, 'santa.s')
        r = subprocess.run([*cc, *[a for a in rest if a not in ('-S', '-c')], '-fno-verbose-asm', '-S', '-o', s])      # no comments but ours
        if r.returncode:
            return r.returncode
        text, report = rewrite(open(s).read(), **options)
        print(summary(report), file=sys.stderr)
        if '-S' in args:
            if out == '-':
                sys.stdout.write(text)
            else:
                open(out or re.sub(r'\.[^.]*$', '.s', os.path.basename(source)), 'w').write(text)
            return 0
        open(s, 'w').write(text)
        again = []                                                   # assemble and link what was rewritten, with the libraries asked for
        for i, a in enumerate(rest):
            if a == source:
                again.append(s)
            elif a == '-x' or i and rest[i - 1] == '-x' or re.match(r'^-(g|std=)', a):
                continue
            else:
                again.append(a)
        if '-c' in args and out is None:
            out = re.sub(r'\.[^.]*$', '.o', os.path.basename(source))
        quiet = ['-Qunused-arguments'] if 'clang' in subprocess.run([*cc, '--version'], capture_output=True, text=True).stdout else []
        return subprocess.run([*cc, *quiet, *again, *(['-o', out] if out else [])]).returncode


# ---------------------------------------------------------------- Compiler Explorer

EXAMPLE = '''#include <stdint.h>

// left: the compiler       right: the compiler, then SANTA
// below: the difference    and SANTA's code with its proofs

// swap the 16-bit halves of each 32-bit word: two byte reversals do it
uint64_t swap_halves(uint64_t x) {
    return (x & 0x0000ffff0000ffff) << 16
         | (x >> 16 & 0x0000ffff0000ffff);
}

// one step of MurmurHash3. The low 5 bits of 0xcc9e2d51 are 17, just the
// rotation needed: SANTA rotates by the constant and saves a multiply
uint32_t murmur3_step(uint32_t h, uint32_t k) {
    k *= 0xcc9e2d51;
    k = k << 15 | k >> 17;
    k *= 0x1b873593;
    h ^= k;
    h = h << 13 | h >> 19;
    return h * 5 + 0xe6546b64;
}

// half to single precision (normal numbers): one signed bit field move
// puts sign, exponent and mantissa in place
uint32_t half_to_float(uint32_t h) {
    return (h & 0x8000) << 16
         | ((h & 0x7c00) + 0x1c000) << 13
         | (h & 0x3ff) << 13;
}

// Morton code: 10 bits spread out, two zeros between them (Z-order in 3D)
uint32_t morton3(uint32_t x) {
    x &= 0x3ff;
    x = (x ^ x << 16) & 0xff0000ff;
    x = (x ^ x << 8) & 0x0300f00f;
    x = (x ^ x << 4) & 0x030c30c3;
    return (x ^ x << 2) & 0x09249249;
}

// the bits of a double, changed so that sorting them as integers sorts the
// doubles (radix sort)
uint64_t sort_key(uint64_t d) {
    return d ^ (-(d >> 63) | 0x8000000000000000);
}
'''
BEGIN, END = '# >>> santa explore', '# <<< santa explore'


def config(ce, cc, cxx, options=()):
    """write the two compilers for C and C++ into the local (git-ignored) settings of a Compiler Explorer checkout"""
    folder = os.path.join(ce, 'etc', 'config')
    if not os.path.exists(os.path.join(folder, 'compiler-explorer.defaults.properties')):
        raise SystemExit(f'santa explore: {ce} is no checkout of Compiler Explorer. Get one with\n'
                         '    git clone --depth 1 https://github.com/compiler-explorer/compiler-explorer')
    import z3
    paths = list(dict.fromkeys([os.path.dirname(HERE), os.path.dirname(os.path.dirname(os.path.abspath(z3.__file__)))]))
    scripts = os.path.join(os.path.abspath(ce), 'etc', 'santa')
    os.makedirs(scripts, exist_ok=True)
    for lang, tag, driver in (('c', 'c', cc), ('c++', 'cpp', cxx)):
        exe = shutil.which(driver)
        if not exe:
            raise SystemExit(f'santa explore: no compiler {driver}')
        machine = subprocess.run([exe, '-dumpmachine'], capture_output=True, text=True).stdout.strip()
        if not re.match(r'(aarch64|arm64)', machine):
            raise SystemExit(f'santa explore: {exe} makes code for {machine}, and SANTA rewrites AArch64. Name a compiler for it with --cc and --cxx')
        script = os.path.join(scripts, f'santa-{tag}')
        start = f'import sys; sys.path[:0] = {paths!r}; from santa.__main__ import main; sys.exit(main(sys.argv[1:]))'
        with open(script, 'w') as fh:
            fh.write('#!/bin/sh\n# written by santa explore\nexec ' + ' '.join(map(shlex.quote, [sys.executable, '-I', '-c', start, 'explore', 'cc', '--cc', exe, *options, '--'])) + ' "$@"\n')
        os.chmod(script, 0o755)
        path = os.path.join(folder, f'{lang}.local.properties')
        text = open(path).read() if os.path.exists(path) else ''
        text = re.sub(re.escape(BEGIN) + r'.*?' + re.escape(END) + r'\n?', '', text, flags=re.S)
        mine = re.findall(r'^compilers=(.*)$', text, re.M)
        name = os.path.basename(exe)
        block = [BEGIN, f'compilers=&santa:{mine[-1] if mine else "&gcc:&clang"}', f'defaultCompiler={tag}santabase', f'group.santa.compilers={tag}santabase:{tag}santa',
                 'group.santa.groupName=SANTA', 'group.santa.instructionSet=aarch64', 'group.santa.isSemVer=false',
                 f'compiler.{tag}santabase.exe={exe}', f'compiler.{tag}santabase.name={name}',
                 f'compiler.{tag}santa.exe={script}', f'compiler.{tag}santa.name={name} + SANTA', END]
        with open(path, 'w') as fh:
            fh.write(text + ('\n' if text and not text.endswith('\n') else '') + '\n'.join(block) + '\n')
    return folder


def page(port, tag='c', source=EXAMPLE, flags='-O2'):
    """the address of a page with the source, both compilers, their difference and the proofs"""
    from urllib.parse import quote
    lang = {'c': 'c', 'cpp': 'c++'}[tag]
    show = dict(binary=False, binaryObject=False, commentOnly=True, demangle=True, directives=True, execute=False, intel=False, labels=True, libraryCode=True, trim=False, debugCalls=False)
    part = lambda name, state, **kw: {'type': 'component', 'componentName': name, 'componentState': state, **kw}
    asm = lambda n, c, width=33: part('compiler', {'id': n, 'compiler': c, 'source': 1, 'lang': lang, 'options': flags, 'filters': {**show, 'commentOnly': n < 3}, 'libs': []}, width=width)
    layout = {'version': 4, 'content': [{'type': 'column', 'content': [
        {'type': 'row', 'height': 60, 'content': [part('codeEditor', {'id': 1, 'source': source, 'lang': lang}, width=34), asm(1, f'{tag}santabase'), asm(2, f'{tag}santa')]},
        {'type': 'row', 'height': 40, 'content': [part('diff', {'lhs': 1, 'rhs': 2, 'lhsdifftype': 0, 'rhsdifftype': 0}, width=55), asm(3, f'{tag}santa', 45)]}]}]}      # 3: with comments, the proofs
    return f'http://localhost:{port}/#' + quote(json.dumps(layout, separators=(',', ':')), safe='')


def serve(ce, port, open_page=True, prepare=None):
    node = shutil.which('node')
    if not node or not shutil.which('npm'):
        raise SystemExit('santa explore: Compiler Explorer needs Node.js (brew install node)')
    if not os.path.isdir(os.path.join(ce, 'node_modules')):
        print('santa explore: installing the packages of Compiler Explorer (once; some minutes)', flush=True)
        r = subprocess.run(['npm', 'ci', '--no-audit', '--no-fund'], cwd=ce, env={**os.environ, 'CYPRESS_INSTALL_BINARY': '0', 'PUPPETEER_SKIP_DOWNLOAD': '1'})
        if r.returncode:
            return r.returncode
    ready = prepare() if prepare else None                           # the first page has its answers when it opens
    p = subprocess.Popen(['npm', 'run', 'dev', '--', '--language', 'c', '--language', 'c++', '--port', str(port)], cwd=ce)
    try:
        import urllib.request
        for _ in range(300):
            if p.poll() is not None:
                return p.returncode
            try:
                urllib.request.urlopen(f'http://localhost:{port}/api/compilers/c', timeout=2).read()
                break
            except OSError:
                time.sleep(1)
        if ready:
            ready.wait()
        print(f'\nsanta explore: {page(port)}\n\nCtrl-C stops it.', flush=True)
        if open_page:
            import webbrowser
            webbrowser.open(page(port))
        return p.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        for x in (p, ready):
            if x and x.poll() is None:
                x.terminate()


def prepare_example(cc, options):
    """compile the first page once, with more time than a page gets; the answers stay in the cache"""
    return subprocess.Popen([sys.executable, '-c', f'import sys; sys.path[:0] = {sys.path!r}; from santa import explore; explore.warm({cc!r}, {options!r})'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def warm(cc, options):
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, 'example.c'), 'w').write(EXAMPLE)
        main(['cc', '--cc', cc, *options, '--budget', '90', '--', '-O2', '-S', os.path.join(d, 'example.c'), '-o', os.path.join(d, 'example.s')])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog='santa explore', description=__doc__.split('\n\n')[0], epilog=__doc__.split('\n\n', 1)[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='what', required=True)
    search = argparse.ArgumentParser(add_help=False)
    search.add_argument('--returns', type=int, default=2, choices=range(9), metavar='N', help='results a function may return in x0-x7 (default 2, all that C and C++ use; 8 for other languages)')
    search.add_argument('--max-size', type=int, default=5, help='instructions in a group (default 5)')
    search.add_argument('--deep', action='store_true', help='also look for 3 instructions (slower)')
    search.add_argument('--seconds', type=float, default=3, help='at most this long on one group and length (default 3)')
    search.add_argument('--budget', type=float, default=20, help='stop searching after this many seconds (default 20)')
    search.add_argument('--proof', choices=['smt2', 'short', 'none'], default='smt2', help='the comment above a replacement: with the claim in SMT-LIB (default), without it, or no comment')
    search.add_argument('--cache', default=os.path.join(os.path.expanduser('~'), '.cache', 'santa', 'explore.sqlite'), help='finished answers are kept here; "" for none')
    r = sub.add_parser('rewrite', parents=[search], help='assembly in, shorter assembly out')
    r.add_argument('file')
    r.add_argument('-o', '--out', help='where to write it (default: print it)')
    r.add_argument('--json', help='write what was replaced here')
    k = sub.add_parser('check', help='prove the replacements in a rewritten file again')
    k.add_argument('file')
    k.add_argument('--solver', help='a program that reads an SMT-LIB file and prints sat or unsat, such as cvc5 (default: z3, the Python package)')
    c = sub.add_parser('cc', parents=[search], help='a compiler with SANTA behind it')
    c.add_argument('--cc', default='cc')
    for name, text in (('config', 'write the configuration of Compiler Explorer'), ('serve', 'the same, then start it and open the page')):
        s = sub.add_parser(name, parents=[search], help=text)
        s.add_argument('ce', metavar='CE_DIR')
        s.add_argument('--cc', default='cc')
        s.add_argument('--cxx', default='c++')
        s.add_argument('--port', type=int, default=10240)
        s.add_argument('--no-open', action='store_true', help='print the address, open nothing')
    rest = []
    if '--' in argv:
        argv, rest = argv[:argv.index('--')], argv[argv.index('--') + 1:]
    a = ap.parse_args(argv)
    if a.what == 'check':
        return 0 if check(open(a.file, errors='replace').read(), shlex.split(a.solver) if a.solver else None) else 1
    from . import par
    options = lambda: dict(proof=a.proof, returns=a.returns, size=a.max_size, deep=a.deep, seconds=a.seconds, budget=a.budget, jobs=par.jobs(), memo=Kept(a.cache))
    if a.what == 'rewrite':
        text, report = rewrite(open(a.file, errors='replace').read(), **options())
        if a.out:
            open(a.out, 'w').write(text)
        else:
            sys.stdout.write(text)
        print(summary(report), file=sys.stderr)
        if a.json:
            with open(a.json, 'w') as fh:
                json.dump(report, fh, indent=1)
        return 0
    if a.what == 'cc':
        return compile_with(shlex.split(a.cc), rest, **options())
    pass_on = ['--returns', str(a.returns), '--max-size', str(a.max_size), '--seconds', str(a.seconds), '--budget', str(a.budget), '--proof', a.proof, '--cache', os.path.abspath(a.cache) if a.cache else ''] + ['--deep'] * a.deep
    folder = config(a.ce, a.cc, a.cxx, pass_on)
    print(f'santa explore: two compilers added in {folder}')
    if a.what == 'serve':
        return serve(a.ce, a.port, not a.no_open, lambda: prepare_example(a.cc, pass_on) if a.cache else None)
    print(f'start Compiler Explorer (make dev there), then open\n{page(a.port)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
