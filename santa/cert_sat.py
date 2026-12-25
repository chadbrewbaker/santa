"""LRAT certificates for z3's bit-vector UNSAT answers (proposal P1).

    python3 -m santa cert-sat demo [--out DIR]     certify a few identities end to end and check them in Lean

certify(assertions, name, claim) takes a QF_BV query z3 found unsat, bit-blasts it with z3
(simplify; bit-blast; tseitin-cnf), writes DIMACS, runs CaDiCaL for an LRAT proof, and writes a Lean certificate
whose theorem `cert : cnf.Unsat` the kernel checks: packed data (lean/Santa/LratPack.lean), the bit-mask checker in
segments (lean/Santa/LratBits.lean), and for long proofs a tree of modules, one Lean process each. Evidence label:
**SAT-certified, encoding trusted**: the CNF is z3's encoding of the claim. When the inputs have at most 16 bits in
all, it also writes `<name>_spec.lean`: the claim itself over Lean's BitVec, checked by the kernel on every input
(**mechanized**).

CaDiCaL, in order: SANTA_CADICAL, `cadical` on PATH, the one Lean's toolchain ships for bv_decide (elan, CaDiCaL
2.1.2), web/sat/cadical.wasm (the same 2.1.2 built for wasm32-wasi) under node or the wasmtime package, or a
function the browser page hands over (set_solver). AI-assisted (Claude), human review required.
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

from .paths import in_checkout

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WASM = (in_checkout('web', 'sat', 'cadical.wasm') or os.path.join(ROOT, 'web', 'sat', 'cadical.wasm'))
MAX_CLAUSES = 5_000_000
# Lean's kernel keeps what one `decide +kernel` computes until that declaration is done (about 14 MB a proof step),
# so the proof is checked in segments of SEGMENT steps, one theorem each (lean/Santa/LratBits.lean), and memory
# stays at one segment's. What is left bounded is time, roughly linear in the steps: above this many clauses plus
# steps the claim keeps its z3 label, the proof is checked by check_lrat in Python instead, and with an output
# directory the .cnf and .lrat are written beside it.
MAX_KERNEL = int(os.environ.get('SANTA_MAX_KERNEL', 30_000))     # override on a machine with more memory
MAX_DATA = int(os.environ.get('SANTA_MAX_DATA', 150_000))         # clauses written out as Lean data
# (lowered from 200,000 after `santa shuffle sat`: 94,413 clauses + 31,810 trimmed steps with 752,884 hints took
# 420 s and 6.1 GB to elaborate the data module alone, before any of its 265 batch modules; and a 42,913-clause CNF
# with a short proof had a batch module killed for memory on the 8 GB VM, while 20,909 clauses checked in 30 s:
# every segment theorem walks the numbered CNF.)

JS_SOLVER = None
JS_MODEL = None


def set_solver(fn, model=None):
    """the page's CaDiCaL: fn(dimacs_text) -> LRAT text (empty if satisfiable); model(dimacs_text) -> (exit code,
    stdout), whose `v` lines are the model when the code is 10"""
    global JS_SOLVER, JS_MODEL
    JS_SOLVER, JS_MODEL = fn, model


# ---------------------------------------------------------------- z3 to DIMACS

def to_dimacs(assertions):
    """(DIMACS text, number of variables, clauses as lists of ints) of z3's CNF of the assertions; clauses None
    when z3's simplification already decided the goal satisfiable"""
    import z3
    g = z3.Goal()
    for a in assertions:
        g.add(a)
    sub = z3.Then('simplify', 'bit-blast', 'tseitin-cnf')(g)
    assert len(sub) == 1, 'one subgoal expected'
    sub = sub[0]
    if sub.inconsistent():
        return 'p cnf 1 1\n0\n', 1, [[]]
    if len(sub) == 0:
        return None, 0, None                          # no constraint left: satisfiable
    # The clauses are read from the goal's formulas, not from Goal.dimacs(): z3 4.13 refuses dimacs() on this goal
    # ("not converted into CNF") though every formula is a clause, and newer z3 writes the constants true and false
    # as variables named only in a comment, which left the CNF weaker than the goal (Not(True) came out
    # satisfiable). Each Boolean atom gets a number; true literals drop their clause, false literals drop out.
    ids = {}

    def lit(e):
        neg = z3.is_not(e)
        a = e.arg(0) if neg else e
        if z3.is_true(a) or z3.is_false(a):
            return z3.is_true(a) != neg                # a constant literal: True or False
        if not z3.is_const(a) or not z3.is_bool(a):
            raise ValueError(f'not a CNF literal: {e}')
        k = ids.setdefault(a.get_id(), len(ids) + 1)
        return -k if neg else k

    clauses = []
    for i in range(len(sub)):
        e = sub[i]
        parts = e.children() if z3.is_or(e) else [e]
        c, sat = [], False
        for p in parts:
            v = lit(p)
            if v is True:
                sat = True
                break
            if v is not False:
                c.append(v)
        if not sat:
            clauses.append(c)
    nv = max(1, len(ids))
    text = f'p cnf {nv} {len(clauses)}\n' + ''.join(' '.join(map(str, c + [0])) + '\n' for c in clauses)
    return text, nv, clauses


# ---------------------------------------------------------------- CaDiCaL

def lean_cadical():
    for p in sorted(glob.glob(os.path.expanduser('~/.elan/toolchains/*/bin/cadical')), reverse=True):
        if os.access(p, os.X_OK):
            return p
    return None


def solver():
    """(kind, how) of the CaDiCaL that will run"""
    if JS_SOLVER is not None:
        return 'js', None
    for p in (os.environ.get('SANTA_CADICAL'), shutil.which('cadical'), lean_cadical()):
        if p and os.path.exists(p):
            return 'native', p
    if os.path.exists(WASM):
        if shutil.which('node'):
            return 'node', shutil.which('node')
        try:
            import wasmtime  # noqa: F401
            return 'wasmtime', None
        except ImportError:
            pass
    return None, None


NODE_RUN = r'''
import { WASI } from 'node:wasi'; import fs from 'fs';
const [wasm, dir] = process.argv.slice(2);
const wasi = new WASI({version: 'preview1', args: ['cadical', '-q', '--lrat', '--no-binary', '/w/in.cnf', '/w/out.lrat'],
                       env: {}, preopens: {'/w': dir}, returnOnExit: true});
const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasm), wasi.getImportObject());
process.exitCode = wasi.start(instance);
'''


def solve_model(dimacs, timeout=None):
    """(True, {var: bool}) if CaDiCaL finds the CNF satisfiable, (False, None) if unsatisfiable: a native CaDiCaL,
    or the page's (set_solver's model function)"""
    kind, how = solver()
    if kind == 'js' and JS_MODEL is not None:
        code, stdout = JS_MODEL(dimacs)
    elif kind != 'native':
        raise RuntimeError('a model needs a native CaDiCaL (SANTA_CADICAL, PATH or Lean\'s toolchain)')
    else:
        with tempfile.TemporaryDirectory() as d:
            cnf = os.path.join(d, 'in.cnf')
            with open(cnf, 'w') as fh:
                fh.write(dimacs)
            r = subprocess.run([how, '-q', cnf] + ([f'-t', str(int(timeout))] if timeout else []), capture_output=True,
                               text=True)
        code, stdout = r.returncode, r.stdout
    if code == 20:
        return False, None
    if code != 10:
        raise RuntimeError(f'CaDiCaL exited with {code}{" (time limit)" if code == 0 else ""}')
    model = {}
    for line in stdout.splitlines():
        if line.startswith('v '):
            for x in line.split()[1:]:
                v = int(x)
                if v:
                    model[abs(v)] = v > 0
    return True, model


def run_cadical(dimacs):
    """LRAT text of an unsat proof, or None if CaDiCaL finds the CNF satisfiable"""
    kind, how = solver()
    if kind is None:
        raise RuntimeError('no CaDiCaL: install one, keep Lean (elan) or node, or build web/sat/cadical.wasm')
    if kind == 'js':
        out = str(JS_SOLVER(dimacs))
        return out or None
    with tempfile.TemporaryDirectory() as d:
        cnf, prf = os.path.join(d, 'in.cnf'), os.path.join(d, 'out.lrat')
        with open(cnf, 'w') as fh:
            fh.write(dimacs)
        if kind == 'native':
            r = subprocess.run([how, '-q', '--lrat', '--no-binary', cnf, prf], capture_output=True, text=True)
            code = r.returncode
        elif kind == 'node':
            js = os.path.join(d, 'run.mjs')
            with open(js, 'w') as fh:
                fh.write(NODE_RUN)
            r = subprocess.run([how, js, WASM, d], capture_output=True, text=True)
            code = 20 if 's UNSATISFIABLE' in r.stdout else 10 if 's SATISFIABLE' in r.stdout else r.returncode
        else:
            code = run_wasmtime(d)
        if code == 10:
            return None
        if code != 20:
            raise RuntimeError(f'CaDiCaL ({kind}) failed with {code}: {(r.stdout + r.stderr)[-800:] if kind != "wasmtime" else ""}')
        return open(prf).read()


def run_wasmtime(d):
    import wasmtime
    cfg = wasmtime.Config()
    cfg.wasm_exceptions = True
    engine = wasmtime.Engine(cfg)
    store = wasmtime.Store(engine)
    wc = wasmtime.WasiConfig()
    wc.argv = ['cadical', '-q', '--lrat', '--no-binary', '/w/in.cnf', '/w/out.lrat']
    wc.preopen_dir(d, '/w')
    out = os.path.join(d, 'stdout')
    wc.stdout_file = out
    store.set_wasi(wc)
    linker = wasmtime.Linker(engine)
    linker.define_wasi()
    inst = linker.instantiate(store, wasmtime.Module.from_file(engine, WASM))
    try:
        inst.exports(store)['_start'](store)
        code = 0
    except wasmtime.ExitTrap as e:
        code = e.code
    return code


# ---------------------------------------------------------------- the claim as a Lean BitVec formula

# The proposal's mechanized path for 8- and 16-bit claims: the claim as a Lean BitVec statement. `bv_decide_kernel`
# (lean/Santa/KernelBV.lean) cannot be used for it: the kernel cannot evaluate Lean's bit-blaster (docs/LOG.md,
# "Not yet a kernel-only bv_decide"). Instead the kernel checks every input (`decide +kernel`): 2^16 cases take
# about 30 s, so the limit is 16 input bits in all (one 16-bit variable, two 8-bit ones).
MECHANIZE_WIDTH = 16
MECHANIZE_BITS = 16


class NotLean(Exception):
    pass


def lean_bitvec(assertions, max_width=MECHANIZE_WIDTH):
    """the claim "these assertions are unsatisfiable" as a Lean statement over BitVec, `∀ (x : BitVec w) ..., ¬ (...)`;
    None if the inputs have more than MECHANIZE_BITS bits in all or an operator has no translation here"""
    import z3
    names, out = {}, []

    def var(e):
        n = str(e)
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', n) or n in ('fun', 'let', 'have', 'if', 'then', 'else'):
            n = 'v' + re.sub(r'[^A-Za-z0-9_]', '_', n)
        names.setdefault(n, e.size())
        return n

    def go(e):
        k = e.decl().kind()
        a = [go(c) for c in e.children()] if k not in (z3.Z3_OP_EXTRACT,) else None
        if z3.is_bv_value(e):
            return f'({e.as_long()}#{e.size()})'
        if z3.is_true(e):
            return 'True'
        if z3.is_false(e):
            return 'False'
        if z3.is_const(e) and k == z3.Z3_OP_UNINTERPRETED:
            if not z3.is_bv(e):
                raise NotLean('a non-bit-vector variable')
            if e.size() > max_width:
                raise NotLean(f'{e} is {e.size()} bits')
            return var(e)
        bin_ = {z3.Z3_OP_BADD: '+', z3.Z3_OP_BSUB: '-', z3.Z3_OP_BMUL: '*', z3.Z3_OP_BAND: '&&&', z3.Z3_OP_BOR: '|||',
                z3.Z3_OP_BXOR: '^^^', z3.Z3_OP_BSHL: '<<<', z3.Z3_OP_BLSHR: '>>>', z3.Z3_OP_BUDIV: '/',
                z3.Z3_OP_BUREM: '%', z3.Z3_OP_BUDIV_I: '/', z3.Z3_OP_BUREM_I: '%', z3.Z3_OP_CONCAT: '++',
                z3.Z3_OP_ULEQ: '≤', z3.Z3_OP_ULT: '<', z3.Z3_OP_UGEQ: '≥', z3.Z3_OP_UGT: '>',
                z3.Z3_OP_AND: '∧', z3.Z3_OP_OR: '∨', z3.Z3_OP_IMPLIES: '→'}
        if k in (z3.Z3_OP_AND, z3.Z3_OP_OR) and len(a) < 2:
            return a[0] if a else ('True' if k == z3.Z3_OP_AND else 'False')
        if k in bin_ and len(a) >= 2:
            return '(' + f' {bin_[k]} '.join(a) + ')'
        if k == z3.Z3_OP_EQ:
            return f'({a[0]} = {a[1]})' if z3.is_bv(e.arg(0)) else f'({a[0]} ↔ {a[1]})'
        if k == z3.Z3_OP_DISTINCT and len(a) == 2:
            return f'({a[0]} ≠ {a[1]})'
        if k == z3.Z3_OP_NOT:
            return f'(¬ {a[0]})'
        if k == z3.Z3_OP_BNOT:
            return f'(~~~ {a[0]})'
        if k == z3.Z3_OP_BNEG:
            return f'(- {a[0]})'
        if k == z3.Z3_OP_ITE:
            return f'(if {a[0]} then {a[1]} else {a[2]})'
        if k == z3.Z3_OP_ZERO_EXT:
            return f'(BitVec.setWidth {e.size()} {a[0]})'
        if k == z3.Z3_OP_SIGN_EXT:
            return f'(BitVec.signExtend {e.size()} {a[0]})'
        if k == z3.Z3_OP_EXTRACT:
            hi, lo = e.params()
            return f'(BitVec.extractLsb\' {lo} {hi - lo + 1} {go(e.arg(0))})'
        if k == z3.Z3_OP_BASHR:
            return f'(BitVec.sshiftRight\' {a[0]} {a[1]})'
        if k in (z3.Z3_OP_SLT, z3.Z3_OP_SLEQ, z3.Z3_OP_SGT, z3.Z3_OP_SGEQ):
            f, x, y = {z3.Z3_OP_SLT: ('slt', 0, 1), z3.Z3_OP_SLEQ: ('sle', 0, 1), z3.Z3_OP_SGT: ('slt', 1, 0),
                       z3.Z3_OP_SGEQ: ('sle', 1, 0)}[k]
            return f'(BitVec.{f} {a[x]} {a[y]} = true)'
        raise NotLean(f'operator {e.decl().name()}')

    try:
        body = ' ∧ '.join(go(x) for x in assertions) or 'True'
    except NotLean:
        return None
    if not names or sum(names.values()) > MECHANIZE_BITS:
        return None
    binders = ' '.join(f'({n} : BitVec {w})' for n, w in names.items())
    return f'∀ {binders}, ¬ ({body})'


def spec_text(name, statement, claim):
    return f"""/-! {' '.join(claim.split()).replace('-/', '- /')}
Written by santa cert_sat. Evidence: mechanized: the statement is the claim over Lean's BitVec, and the kernel checks
it on every input (`decide +kernel`, at most 2^16 cases), standard axioms only.
AI-assisted (Claude), human review required. -/
set_option maxRecDepth 1000000

namespace SantaCerts.{name}

theorem cert : {statement} := by decide +kernel

end SantaCerts.{name}
"""


# ---------------------------------------------------------------- LRAT to Lean

def parse_lrat(text, n_input):
    """the steps up to the empty clause, as (kind, id, lits, hints): kind 'rup', 'empty' or 'del' (hints: the ids
    deleted). RAT steps (a negative hint) are refused: the kernel checker handles RUP only."""
    acts = []
    for line in text.splitlines():
        t = line.split()
        if not t or t[0] == 'c':
            continue
        cid = int(t[0])
        if t[1] == 'd':
            ids = [int(x) for x in t[2:-1]]
            if ids:
                acts.append(('del', cid, [], ids))
            continue
        z = t.index('0', 1)
        lits = [int(x) for x in t[1:z]]
        hints = [int(x) for x in t[z + 1:-1]]
        if any(h < 0 for h in hints):
            raise ValueError('a RAT step: the kernel checker handles RUP only')
        if not lits:
            acts.append(('empty', cid, [], hints))
            break
        acts.append(('rup', cid, lits, hints))
    return acts


def check_lrat(clauses, acts):
    """An independent LRAT check in Python, for proofs over the kernel cap: every step's clause follows by unit
    propagation along its hints from the clauses before it, and the last step is the empty clause. Trusted code: this
    function (and Python); evidence "LRAT-checked (Python)", weaker than the kernel's."""
    db = {i + 1: list(c) for i, c in enumerate(clauses)}
    for kind, cid, lits, hints in acts:
        if kind == 'del':
            for h in hints:
                db.pop(h, None)
            continue
        true = {-l for l in lits}                      # assume every literal of the new clause false
        conflict = False
        for h in hints:
            c = db.get(h)
            if c is None:
                return False, f'step {cid}: hint {h} is not a live clause'
            if any(l in true for l in c):
                return False, f'step {cid}: hint {h} is already satisfied'
            rest = [l for l in c if -l not in true]
            if not rest:
                conflict = True
                break
            if len(rest) > 1:
                return False, f'step {cid}: hint {h} is not unit'
            true.add(rest[0])
        if not conflict:
            return False, f'step {cid}: the hints do not reach a conflict'
        if kind == 'empty':
            return True, ''
        db[cid] = list(lits)
    return False, 'no empty clause'


def trim(acts, n_input):
    """only the steps the empty clause depends on (backward from its hints, as lrat-trim and drat-trim do); the
    deletions go too, since the segmented checker takes each segment's clauses from its own list. Removing steps that
    nothing depends on leaves a valid proof: every kept step's hints are input clauses or kept steps."""
    byid = {a[1]: a for a in acts if a[0] in ('rup', 'empty')}
    last = next((a for a in acts if a[0] == 'empty'), None)
    if last is None:
        return acts
    need, stack = set(), list(last[3])
    while stack:
        h = stack.pop()
        if h in need:
            continue
        need.add(h)
        if h > n_input:
            stack += byid[h][3]
    return [a for a in acts if a[0] == 'empty' or (a[0] == 'rup' and a[1] in need)]


HEADER = """import Santa.LratBits
/-! Written by santa cert_sat. Evidence: SAT-certified, encoding trusted: each `cnf` is z3's bit-blasting and Tseitin
encoding of a negated claim, stored packed (lean/Santa/LratPack.lean). CaDiCaL's LRAT proof is checked by the kernel
in segments (lean/Santa/LratBits.lean): each `s<i>` says the steps of one segment are valid from one checkpoint of
clauses to the next, and `cert` chains them from the CNF to the empty clause.
Check with `santa leancert FILE`, which also confirms each `cert` uses only the standard axioms.
AI-assisted (Claude), human review required. -/
open Std.Sat Std.Tactic.BVDecide
set_option maxRecDepth 1000000
set_option maxHeartbeats 50000000
"""

SEGMENT = 40       # proof steps per segment theorem: the kernel keeps a theorem's work until it is done (docs/CERTS.md)


def pack(entries, k):
    """each list of nonzero digits (< 2^k) as one number, low digit first"""
    out = []
    for e in entries:
        n = 0
        for d in reversed(e):
            assert 0 < d < (1 << k)
            n = (n << k) | d
        out.append(n)
    return out


def unpack(n, k, fuel):
    """LratPack.digits"""
    out = []
    while fuel and n:
        out.append(n % (1 << k))
        n >>= k
        fuel -= 1
    return out


def clause_digits(c):
    return [2 * (abs(i) - 1) + (1 if i > 0 else 0) + 1 for i in c]


def step_digits(a):
    """a parsed step (kind, id, lits, hints) as LratPack digits"""
    kind, cid, lits, hints = a
    if kind == 'rup':
        return [1, cid, len(lits) + 1] + [2 * abs(i) + (1 if i > 0 else 0) for i in lits] + hints
    if kind == 'empty':
        return [2, cid] + hints
    return [3] + hints


def segments(clauses, steps, size=SEGMENT):
    """cut the proof into segments of `size` steps: [(U, N, steps)] with U the clauses (CNF or derived earlier) the
    segment's hints use, and N the clauses it derives that later segments use; each a sorted [(id, clause)]"""
    later = {}                                   # id -> position of its last use as a hint
    for t, (kind, cid, lits, hints) in enumerate(steps):
        if kind != 'del':
            for h in hints:
                later[h] = t
    known = {i + 1: c for i, c in enumerate(clauses)}       # the CNF and every N so far
    out = []
    for a in range(0, len(steps), size):
        seg = steps[a:a + size]
        b = a + len(seg)
        made = {cid: lits for kind, cid, lits, _ in seg if kind == 'rup'}
        used = {h for kind, _, _, hints in seg if kind != 'del' for h in hints}
        U = sorted((i, known[i]) for i in used if i not in made)
        N = sorted((i, c) for i, c in made.items() if later.get(i, -1) >= b)
        assert not N or N[0][0] > max(known), 'derived ids must follow the known ones (the appended lists sorted)'
        known.update(N)
        out.append((U, N, seg))
    return out


BATCH = 3          # segments per module when a certificate is split across files (one Lean process each)


def lean_parts(name, clauses, steps, claim, stats, size=SEGMENT):
    """the certificate's pieces (see _lean_parts); packed numbers can pass Python's 4,300-digit printing limit (a
    step with many hints), which Lean reads without trouble, so the limit is lifted while writing"""
    old = sys.get_int_max_str_digits() if hasattr(sys, 'get_int_max_str_digits') else None
    if old is not None:
        sys.set_int_max_str_digits(0)
    try:
        return _lean_parts(name, clauses, steps, claim, stats, size)
    finally:
        if old is not None:
            sys.set_int_max_str_digits(old)


def _lean_parts(name, clauses, steps, claim, stats, size=SEGMENT):
    """the certificate's pieces: (data definitions, [segment theorems, one list per segment], the chaining `cert`),
    all inside namespace SantaCerts.<name>. The chain's invariant: σ satisfies the core (the input clauses the proof
    uses, checked once to be in the CNF) and every N so far (A_i, appended in the theorem statements, never written
    out); each segment takes its U from A_i (`sub`)."""
    segs = segments(clauses, steps, size)
    cd = [clause_digits(c) for c in clauses]
    sd = [step_digits(a) for a in steps]
    k = max(2, max(max(e) for e in cd + sd if e).bit_length())
    fuel = max(len(e) for e in cd + sd) + 1
    cn = pack(cd, k)
    assert [unpack(n, k, fuel) for n in cn] == cd           # the round trip the Lean side relies on
    nums = lambda v: ', '.join(map(str, v))
    pairs = lambda L: ', '.join(f'({j}, {n})' for (j, _), n in zip(L, pack([clause_digits(c) for _, c in L], k)))
    nc = 'noncomputable def'                                 # data for the kernel only: no compiled code
    L = 'Santa.LratBits'
    data = [f'/- {" ".join(claim.split()).replace("-/", "- /")} ({stats}; {len(segs)} segment(s)) -/',
            f'{nc} clauses : List Nat := [{nums(cn)}]\n', f'{nc} cnf : CNF Nat := Santa.LratPack.cnf {k} {fuel} clauses\n']
    n = len(segs)
    for i, (U, N, seg) in enumerate(segs):
        sn = pack([step_digits(a) for a in seg], k)
        assert [unpack(x, k, fuel) for x in sn] == [step_digits(a) for a in seg]
        data.append(f'{nc} U{i} : List (Nat × Nat) := [{pairs(U)}]\n')
        if i < n - 1:
            data.append(f'{nc} N{i} : List (Nat × Nat) := [{pairs(N)}]\n')
        data.append(f'{nc} p{i} : List Nat := [{nums(sn)}]\n')
    # the core: the input clauses the proof uses, checked once to be part of the CNF; the chain then starts from it,
    # so each segment's `sub` walks the core and the derived clauses, not the whole CNF
    used = sorted({h for kind, _, _, hints in steps if kind != 'del' for h in hints if h <= len(clauses)})
    data.append(f'{nc} core : List (Nat × Nat) := [{pairs([(h, clauses[h - 1]) for h in used])}]\n')
    A = 'core'
    thms = []
    for i in range(n):
        t = [f'theorem c0 : {L}.sub core ({L}.number 1 clauses) = true := by decide +kernel\n'] if i == 0 else []
        t.append(f'theorem u{i} : {L}.sub U{i} {A} = true := by decide +kernel\n')
        if i < n - 1:
            t.append(f'theorem t{i} : {L}.seg {k} {fuel} U{i} p{i} N{i} = true := by decide +kernel\n')
            A = f'({A} ++ N{i})'
        else:
            t.append(f'theorem t{i} : {L}.last {k} {fuel} U{i} p{i} = true := by decide +kernel\n')
        thms.append(t)
    chain = ['theorem cert : cnf.Unsat := by', '  intro σ', '  cases he : cnf.eval σ', '  · rfl', '  · exfalso',
             f'    have h0 := {L}.sub_sound c0 ({L}.start he)']
    for i in range(n - 1):
        chain.append(f'    have h{i + 1} := {L}.holds_append h{i} ({L}.seg_sound t{i} ({L}.sub_sound u{i} h{i}))')
    chain.append(f'    exact {L}.last_sound t{n - 1} ({L}.sub_sound u{n - 1} h{n - 1})')
    return data, thms, '\n'.join(chain) + '\n'


def lean_section(name, clauses, steps, claim, stats, size=SEGMENT):
    """one certificate as a section of a single file (few segments)"""
    data, thms, cert = lean_parts(name, clauses, steps, claim, stats, size)
    return '\n'.join(['', f'namespace SantaCerts.{name}\n'] + data + [x for t in thms for x in t] +
                      [cert, f'end SantaCerts.{name}\n'])


def write_modules(outdir, name, clauses, steps, claim, stats, size=SEGMENT, batch=BATCH):
    """a certificate too big for one Lean process (the kernel keeps every theorem's work until the file is done):
    outdir/SantaCerts/<name>/Data.lean, B<j>.lean (BATCH segments each) and outdir/<name>.lean with `cert`. Each
    module is compiled in its own process by `santa leancert outdir/<name>.lean`. Returns the main file's path."""
    data, thms, cert = lean_parts(name, clauses, steps, claim, stats, size)
    d = os.path.join(outdir, 'SantaCerts', name)
    os.makedirs(d, exist_ok=True)
    head = HEADER
    ns = f'namespace SantaCerts.{name}\n'
    with open(os.path.join(d, 'Data.lean'), 'w') as fh:
        fh.write(head + '\n' + ns + '\n'.join(data) + f'\nend SantaCerts.{name}\n')
    mods = []
    for j in range(0, len(thms), batch):
        m = f'B{j // batch}'
        mods.append(m)
        with open(os.path.join(d, m + '.lean'), 'w') as fh:
            fh.write(f'import SantaCerts.{name}.Data\nset_option maxRecDepth 1000000\nset_option maxHeartbeats 50000000\n'
                     + ns + ''.join(x for t in thms[j:j + batch] for x in t) + f'end SantaCerts.{name}\n')
    main = os.path.join(outdir, name + '.lean')
    with open(main, 'w') as fh:
        fh.write(''.join(f'import SantaCerts.{name}.{m}\n' for m in mods) +
                 f'/-! {" ".join(claim.split()).replace("-/", "- /")} ({stats}). Evidence: SAT-certified, encoding '
                 f'trusted; the proof is checked in {len(thms)} segments across the modules in SantaCerts/{name}/. '
                 f'Check with `santa leancert {name}.lean`. AI-assisted (Claude), human review required. -/\n'
                 + 'open Std.Sat Std.Tactic.BVDecide\n' + ns + cert + f'end SantaCerts.{name}\n')
    return main


def lean_text(name, clauses, acts, claim, stats):
    return HEADER + lean_section(name, clauses, acts, claim, stats)


def certify(assertions, name, claim, outdir, max_clauses=MAX_CLAUSES, max_kernel=MAX_KERNEL, write=True):
    """certify that the assertions are unsat; a dict with the Lean file (or why not) and sizes"""
    t0 = time.time()
    dimacs, nv, clauses = to_dimacs(assertions)
    if clauses is None:
        return {'ok': False, 'why': 'satisfiable (z3 simplified the goal away)'}
    return certify_cnf(dimacs, nv, clauses, name, claim, outdir, max_clauses, max_kernel, write, t0,
                       statement=lean_bitvec(assertions))


def certify_cnf(dimacs, nv, clauses, name, claim, outdir, max_clauses=MAX_CLAUSES, max_kernel=MAX_KERNEL, write=True,
                t0=None, statement=None):
    """certify that a CNF (DIMACS text, variable count, clause lists) is unsat: the part of certify() after
    the encoding, for encoders that write their own CNF (santa/shuffle_sat.py)"""
    t0 = t0 or time.time()
    if len(clauses) > max_clauses:
        return {'ok': False, 'why': f'{len(clauses)} clauses, over the cap {max_clauses}: keeps its z3 label'}
    t1 = time.time()
    lrat = run_cadical(dimacs) if clauses != [[]] else f'{len(clauses) + 1} 0 1 0\n'
    t2 = time.time()
    if lrat is None:
        return {'ok': False, 'why': 'CaDiCaL found the CNF satisfiable: the claim is false'}
    acts = trim(parse_lrat(lrat, len(clauses)), len(clauses))
    stats = f'{nv} variables, {len(clauses)} clauses, {len(acts)} proof steps, CaDiCaL ({solver()[0]}), trimmed'
    from . import leancert
    stem = re.sub(r'[^A-Za-z0-9_]', '_', name)
    if not stem[:1].isalpha():
        stem = 'c_' + stem
    info = {'vars': nv, 'clauses': len(clauses), 'steps': len(acts),
            'seconds_encode': round(t1 - t0, 3), 'seconds_solve': round(t2 - t1, 3), 'solver': solver()[0]}
    core = len({h for kind, _, _, hints in acts if kind != 'del' for h in hints if h <= len(clauses)})
    info['core'] = core
    if core + info['steps'] > max_kernel or info['clauses'] > MAX_DATA:
        why = (f'{info["clauses"]} clauses ({core} used) + {info["steps"]} proof steps, over what the kernel checks '
               f'in memory ({max_kernel} used clauses + steps, {MAX_DATA} clauses): keeps its current label')
        okp, msg = check_lrat(clauses, acts)
        why += ('; LRAT-checked in Python (santa/cert_sat.py check_lrat), not by the kernel' if okp
                else f'; the Python LRAT check FAILED: {msg}')
        if outdir:
            os.makedirs(outdir, exist_ok=True)
            for ext, body in (('cnf', dimacs), ('lrat', lrat)):
                with open(os.path.join(outdir, f'{stem}.{ext}'), 'w') as fh:
                    fh.write(body)
            why += f'; {stem}.cnf and {stem}.lrat written'
        info.update(ok=False, why=why, python_checked=okp)
        return info
    if statement and outdir and write:
        info['spec'] = leancert.write(outdir, stem + '_spec', spec_text(stem + '_spec', statement, claim))
    nseg = -(-len(acts) // SEGMENT)
    if nseg > BATCH:
        if not outdir:
            info.update(ok=False, why=f'{nseg} proof segments: a certificate this size is written as Lean modules, '
                                      f'which needs an output directory; keeps its z3 label')
            return info
        info.update(ok=True, name=stem, claim=claim, section=None, segments=nseg,
                    path=write_modules(outdir, stem, clauses, acts, claim, stats))
        return info
    section = lean_section(stem, clauses, acts, claim, stats)
    info.update(ok=True, name=stem, claim=claim, segments=nseg, section=section,
                path=leancert.write(outdir, stem, HEADER + section) if (outdir and write) else None)
    return info


def certify_and_check(assertions, name, claim, outdir, check=True):
    """one line for a command's --cert: the evidence label the claim ends up with"""
    try:
        r = certify(assertions, name, claim, outdir)
    except (RuntimeError, ValueError) as e:
        return f'no certificate ({e}); evidence stays proved (SMT)'
    if not r['ok']:
        return f'no certificate ({r["why"]}); evidence stays proved (SMT)'
    if check:
        from . import leancert
        if r.get('spec'):
            t = time.time()
            ok, out = leancert.check(r['spec'])
            if ok:
                return (f'evidence: mechanized (the claim over Lean BitVec, every input checked by the kernel in '
                        f'{time.time() - t:.1f} s: {r["spec"]})')
        t = time.time()
        ok, out = leancert.check(r['path'])
        if not ok:
            if out.startswith('NOT CHECKED'):
                return f'certificate {r["path"]} not checked ({out}); evidence stays proved (SMT)'
            return f'certificate {r["path"]} REJECTED by Lean; evidence stays proved (SMT)'
        return (f'evidence: SAT-certified, encoding trusted ({r["clauses"]} clauses, {r["steps"]} LRAT steps, '
                f'kernel-checked in {time.time() - t:.1f} s: {r["path"]})')
    return f'certificate written, not checked: {r["path"]}'


PROOFS = None     # a list while a command runs with --cert: note() puts each unsat query's (claim, assertions) in


def note(assertions, claim):
    """called where a command gets z3's unsat; collects the query when --cert is on"""
    if PROOFS is not None:
        PROOFS.append((claim, list(assertions)))


def finish(outdir, stem, out=print):
    """certify what note() collected into outdir/<stem>.lean and print a summary; ends the collection"""
    global PROOFS
    proofs, PROOFS = PROOFS or [], None
    res, text = certify_many(proofs, re.sub(r'[^A-Za-z0-9_]', '_', stem) + '_', outdir)
    made = [x for x in res if x['ok']]
    out(f'certificates: {len(made)} of {len(res)} distinct unsat queries ({sum(x["clauses"] for x in made)} clauses, '
        f'{sum(x["steps"] for x in made)} LRAT steps; evidence: SAT-certified, encoding trusted, once Lean checks them)')
    for x in res:
        if not x['ok']:
            out(f'  kept the z3 label: {x["claim"]}: {x["why"]}')
    paths = []
    if text:
        os.makedirs(outdir, exist_ok=True)
        path = os.path.join(outdir, re.sub(r'[^A-Za-z0-9_.-]', '_', stem) + '.lean')
        with open(path, 'w') as fh:
            fh.write(text)
        paths.append(path)
    paths += [x['path'] for x in made if not x.get('section')]
    for path in paths:
        out(f'wrote {path}; check it with: python3 -m santa leancert {path}')
    return paths[0] if len(paths) == 1 else (paths or None)


def certify_many(queries, prefix, outdir=None, limit=100):
    """certify each (claim, assertions) pair, the same query once; ([result dicts], one Lean file of every certificate
    that was made, or None)"""
    seen, out = set(), []
    for claim, assertions in queries:
        key = tuple(a.sexpr() for a in assertions)
        if key in seen:
            continue
        seen.add(key)
        if len(out) >= limit:
            out.append({'ok': False, 'claim': claim, 'why': f'over the limit of {limit} certificates'})
            continue
        try:
            r = certify(assertions, f'{prefix}{len(out)}', claim, outdir, write=False)
        except (RuntimeError, ValueError) as e:
            r = {'ok': False, 'why': str(e)}
        r.setdefault('claim', claim)
        out.append(r)
    made = [r for r in out if r['ok'] and r.get('section')]
    return out, (HEADER + ''.join(r['section'] for r in made)) if made else None


# ---------------------------------------------------------------- demo

def demo_claims():
    import z3
    out = []
    for w in (8, 16):
        x, y = z3.BitVecs('x y', w)
        out.append((f'mul3_{w}', f'x * 3 = x + x + x for every {w}-bit x', [x * 3 != x + x + x]))
        out.append((f'andor_{w}', f'(x & y) + (x | y) = x + y for every {w}-bit x, y', [(x & y) + (x | y) != x + y]))
    x = z3.BitVec('x', 8)
    out.append(('div10_8', 'x / 10 = (x * 205) >> 11 for every 8-bit x (in 16 bits)',
                [z3.UDiv(z3.ZeroExt(8, x), 10) != z3.LShR(z3.ZeroExt(8, x) * 205, 11)]))
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='santa cert-sat')
    ap.add_argument('what', choices=['demo'])
    ap.add_argument('--out', default='certs')
    ap.add_argument('--check', action='store_true', help='build each certificate with Lean')
    a = ap.parse_args(argv)
    from . import leancert
    print(f'CaDiCaL: {solver()}')
    bad = 0
    for name, claim, q in demo_claims():
        r = certify(q, name, claim, a.out)
        if not r['ok']:
            print(f'{name}: {r["why"]}')
            bad += 1
            continue
        line = (f'{name}: {r["clauses"]} clauses, {r["steps"]} steps, solve {r["seconds_solve"]} s -> {r["path"]}')
        if a.check:
            t = time.time()
            ok, out = leancert.check(r['path'])
            line += f'; LRAT certificate {"checked" if ok else "FAILED"} in {time.time() - t:.1f} s'
            bad += not ok
            if r.get('spec'):
                t = time.time()
                ok, out = leancert.check(r['spec'])
                line += f'; mechanized spec {"checked" if ok else "FAILED"} in {time.time() - t:.1f} s'
                bad += not ok
        print(line)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
