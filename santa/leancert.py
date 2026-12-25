"""Lean certificates for SANTA's closed-form answers (proposal P4): `santa pack --lean DIR` and
`santa magic --lean DIR` write a .lean file whose theorem states the claim with the concrete numbers and proves it
by instantiating a lemma of lean/Santa/Cert.lean, the side conditions closed by `decide` (kernel arithmetic).

    check(path)   builds one certificate against the lean/ project (lake env lean); returns (ok, output)

A certificate is evidence `mechanized` only once it builds; the statement is still read by a person.
AI-assisted (Claude), human review required.
"""
import os
import re
import shutil
import subprocess

from .paths import NO_CLONE, in_checkout

HERE = os.path.dirname(os.path.abspath(__file__))
LEAN = in_checkout('lean')    # None when installed without a clone: check() then says so


def ident(s):
    return re.sub(r'[^A-Za-z0-9_]', '_', s)


def write(dirname, name, text):
    os.makedirs(dirname, exist_ok=True)
    path = os.path.join(dirname, name + '.lean')
    with open(path, 'w') as fh:
        fh.write(text)
    return path


# ---------------------------------------------------------------- santa pack

def pack_fields(M, fields, weights, s, t):
    """(k, c, e, q, D) per field: M 2^k = q 2^(s+t) + c 2^s + e, with e the residue santa pack's criterion uses
    ((M 2^k - c 2^s) mod 2^(s+t)); None if some q would be negative"""
    out = []
    for (k, D), c in zip(fields, weights):
        e = ((M << k) - (c << s)) % (1 << (s + t))
        rest = (M << k) - (c << s) - e
        if rest < 0:
            return None
        out.append((k, c, e, rest >> (s + t), D))
    return out


def pack_lean(M, fields, weights, s, t, command=''):
    """the certificate's text, or None when the criterion does not hold (nothing to certify)"""
    fs = pack_fields(M, fields, weights, s, t)
    if fs is None or sum(e * D for _, _, e, _, D in fs) >= 1 << s or sum(c * D for _, c, _, _, D in fs) >= 1 << t:
        return None
    n = len(fs)
    name = ident(f'pack_{"_".join(f"{k}_{D}" for k, D in fields)}_w{"_".join(map(str, weights))}_M{M}_s{s}')
    ds = [f'd{i}' for i in range(n)]

    def nest(terms):
        return terms[0] if len(terms) == 1 else f'{terms[0]} + ({nest(terms[1:])})' if len(terms) > 2 else f'{terms[0]} + {terms[1]}'

    word = nest([f'{d} * 2 ^ {k}' for d, (k, *_r) in zip(ds, fs)])
    want = nest([f'{c} * {d}' for d, (_, c, *_r) in zip(ds, fs)])
    flist = ', '.join(f'⟨{k}, {c}, {e}, {q}, {D}⟩' for k, c, e, q, D in fs)
    pairs = ', '.join(f'((⟨{k}, {c}, {e}, {q}, {D}⟩ : Field), {d})' for d, (k, c, e, q, D) in zip(ds, fs))
    bounds = ' → '.join(f'{d} ≤ {D}' for d, (*_r, D) in zip(ds, fs))
    return name, f'''import Santa.Cert
/-! `{command or 'santa pack'}`: the multiplier M = {M}, shift s = {s}, result width t = {t}.
Written by santa pack --lean; the lemma is Santa.Cert.pack_cert. AI-assisted (Claude), human review required. -/
open Santa.Cert

namespace SantaCerts.{name}

/-- each field: offset k, weight c, residue e, quotient q, largest value D -/
def F : List Field := [{flist}]

theorem cert : ∀ {" ".join(ds)} : Nat, {bounds} →
    {M} * ({word}) % 2 ^ ({s} + {t}) / 2 ^ {s} = {want} := by
  intro {" ".join(ds)} {" ".join(f"h{i}" for i in range(n))}
  have h := pack_cert {M} {s} {t} F (by decide) (by decide) (by decide) [{pairs}] rfl
    (by simp [{", ".join(f"h{i}" for i in range(n))}])
  simpa [word, wanted] using h

end SantaCerts.{name}
'''


# ---------------------------------------------------------------- santa magic

def magic_lean(a, b, N, m, s, command='', exhaustive_max=1 << 16):
    """the certificate's text: the uniform lemma when N e < 2^s, else every x checked when N is small;
    None when neither applies"""
    e = m * b - a * (1 << s)
    name = ident(f'magic_{a}_{b}_N{N}_m{m}_s{s}')
    head = f'''import Santa.Cert
/-! `{command or 'santa magic'}`: floor({m} x / 2^{s}) = floor({a} x / {b}) for every x ≤ {N}.
Written by santa magic --lean. AI-assisted (Claude), human review required. -/
open Santa.Cert

namespace SantaCerts.{name}

'''
    if e >= 0 and N * e < 1 << s:
        body = f'''/-- {m} * {b} = {a} * 2^{s} + {e}, and {N} * {e} < 2^{s} (Santa.Cert.magic_cert) -/
theorem cert : ∀ x, x ≤ {N} → {m} * x / 2 ^ {s} = {a} * x / {b} :=
  magic_cert {N} {a} {b} {m} {s} {e} (by decide) (by decide) (by decide)
'''
    elif N <= exhaustive_max:
        body = f'''/-- every x ≤ {N} checked by the kernel (Santa.Cert.magic_all) -/
theorem cert : ∀ x, x ≤ {N} → {m} * x / 2 ^ {s} = {a} * x / {b} :=
  magic_all {N} {a} {b} {m} {s} (by decide +kernel)
'''
    else:
        return None
    return name, head + body + f'\nend SantaCerts.{name}\n'


# ---------------------------------------------------------------- checking

def lake():
    for p in (shutil.which('lake'), os.path.expanduser('~/.elan/bin/lake')):
        if p and os.path.exists(p):
            return p
    return None


STANDARD_AXIOMS = {'propext', 'Classical.choice', 'Quot.sound'}


def threads():
    """Lean processes at once for a check. A segmented SAT certificate (santa/cert_sat.py) can take several GB of
    kernel memory per module, so large checks run one process at a time, single-threaded, by default: they may use
    as much memory as they need, but never several large processes at once on a shared machine.
    SANTA_LEAN_THREADS=N allows N."""
    if os.environ.get('SANTA_LEAN_THREADS'):
        return max(1, int(os.environ['SANTA_LEAN_THREADS']))
    return 1


def _lean_env(lk):
    """(lean command, LEAN_PATH) of the lean/ project, as `lake env` sets them"""
    r = subprocess.run([lk, 'env', 'printenv', 'LEAN_PATH'], cwd=LEAN, capture_output=True, text=True)
    w = subprocess.run([lk, 'env', 'which', 'lean'], cwd=LEAN, capture_output=True, text=True)
    return (w.stdout.strip() or 'lean'), r.stdout.strip()


def _build_modules(path, lk, timeout):
    """compile the SantaCerts.* modules a certificate imports (santa/cert_sat.py write_modules), each in its own
    Lean process (one process keeps every theorem's kernel work until it ends); (build dir, error or None)"""
    import tempfile
    root = os.path.dirname(os.path.abspath(path))
    lean, lean_path = _lean_env(lk)
    build = tempfile.mkdtemp(prefix='santa_certs_')
    env = {**os.environ, 'LEAN_PATH': f'{lean_path}:{build}' if lean_path else build}
    done = set()

    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock()

    def compile_(mod):
        with lock:
            if mod in done:
                return None
        src = os.path.join(root, *mod.split('.')) + '.lean'
        deps = re.findall(r'^import (SantaCerts\.\S+)', open(src).read(), re.M) if os.path.exists(src) else []
        for dep in deps:                     # dependencies (the data module) are compiled before the call
            with lock:
                if dep not in done:
                    return f'{mod}: {dep} not compiled first'
        return _one(mod)

    def _one(mod):
        src = os.path.join(root, *mod.split('.')) + '.lean'
        if not os.path.exists(src):
            return f'{mod}: {src} not found'
        text = open(src).read()
        if re.search(r'\bsorry\b|native_decide|ofReduceBool', text):
            return f'{mod} uses sorry or native_decide'
        out = os.path.join(build, *mod.split('.')) + '.olean'
        os.makedirs(os.path.dirname(out), exist_ok=True)
        r = subprocess.run([lean, '-j1', '-R', root, '-o', out, src], cwd=LEAN, env=env, capture_output=True,
                           text=True, timeout=timeout)
        msg = (r.stdout + r.stderr).strip()
        if r.returncode < 0:
            return (f'NOT CHECKED: {mod}: Lean was killed (signal {-r.returncode}: out of memory or time); '
                    f'this is not a rejection')
        if r.returncode or 'error' in msg:
            return f'{mod}: exit {r.returncode}\n{msg[-2000:]}'
        with lock:
            done.add(mod)
        return None

    # the batch modules depend only on the data module: compile that first, then the batches in parallel, one Lean
    # process each (threads(): one per 4 GB of memory, at most one per core)
    mods = re.findall(r'^import (SantaCerts\.\S+)', open(path).read(), re.M)
    firsts = []
    for m in mods:
        src = os.path.join(root, *m.split('.')) + '.lean'
        if os.path.exists(src):
            for dep in re.findall(r'^import (SantaCerts\.\S+)', open(src).read(), re.M):
                if dep not in firsts:
                    firsts.append(dep)
    for dep in firsts:
        err = _one(dep)
        if err:
            return build, err, env, lean
    with ThreadPoolExecutor(max_workers=threads()) as ex:
        errs = [e for e in ex.map(compile_, mods) if e]
    if errs:
        # a real error before a resource failure: a rejection outranks "not checked"
        real = [e for e in errs if not e.startswith('NOT CHECKED')]
        return build, (real or errs)[0], env, lean
    return build, None, env, lean


def check(path, timeout=3600):
    """build one certificate against lean/ (lake env lean); (ok, output). Refuses sorry and native_decide, and any
    certificate whose `cert` theorem depends on axioms beyond propext, Classical.choice and Quot.sound."""
    text = open(path).read()
    if re.search(r'\bsorry\b|native_decide|ofReduceBool', text):
        return False, 'the certificate uses sorry or native_decide'
    if not LEAN:
        return False, 'NOT CHECKED: ' + NO_CLONE
    lk = lake()
    if not lk:
        return False, 'NOT CHECKED: lake not found (install elan)'
    if not os.path.isdir(os.path.join(LEAN, '.lake', 'build', 'lib', 'lean', 'Santa')):
        import sys
        print('santa leancert: building the lean/ project once (lake build)', file=sys.stderr)
        b = subprocess.run([lk, 'build'], cwd=LEAN, capture_output=True, text=True)
        if b.returncode:
            return False, 'NOT CHECKED: lake build failed in lean/\n' + (b.stdout + b.stderr)[-2000:]
    ns = re.findall(r'^namespace (SantaCerts\.\S+)', text, re.M)
    import shutil as _sh
    import tempfile
    build = None
    cmd = [lk, 'env', 'lean', f'-j{threads()}']
    env = None
    if re.search(r'^import SantaCerts\.', text, re.M):
        build, err, env, lean = _build_modules(path, lk, timeout)
        if err:
            _sh.rmtree(build, ignore_errors=True)
            return False, err
        cmd = [lean, f'-j{threads()}']
    with tempfile.NamedTemporaryFile('w', suffix='.lean', delete=False) as fh:
        fh.write(text + ''.join(f'\n#print axioms {n}.cert\n' for n in ns))
    try:
        r = subprocess.run(cmd + [fh.name], cwd=LEAN, capture_output=True, text=True, timeout=timeout, env=env)
    finally:
        os.unlink(fh.name)
        if build:
            _sh.rmtree(build, ignore_errors=True)
    out = (r.stdout + r.stderr).strip()
    if r.returncode < 0:
        return False, (f'NOT CHECKED: Lean was killed (signal {-r.returncode}: out of memory or time); '
                       f'this is not a rejection')
    if r.returncode or 'error' in out:
        return False, out
    used = set(re.findall(r'[\w.]+', ' '.join(re.findall(r'depends on axioms: \[([^\]]*)\]', out))))
    extra = used - STANDARD_AXIOMS
    if not ns or len(re.findall(r'depends on axioms|does not depend on any axioms', out)) < len(ns) or extra:
        return False, f'axioms beyond the standard ones: {sorted(extra)}\n{out}' if extra else out
    return True, out


def main(argv=None):
    """santa leancert FILE...: build each certificate; exit 1 if any fails"""
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ('-h', '--help'):
        print('usage: santa leancert FILE.lean ...: check each certificate in Lean\'s kernel against the lean/ '
              'project of a clone (or $SANTA_ROOT); exit 1 if any is rejected or not checked')
        return 0 if argv else 2
    bad = 0
    for path in argv:
        ok, out = check(path)
        bad += not ok
        label = 'checked' if ok else 'NOT CHECKED' if out.startswith('NOT CHECKED') else 'FAILED'
        print(f'{label}: {path}' + ('' if ok else '\n' + out[:2000]))
    return 1 if bad else 0
