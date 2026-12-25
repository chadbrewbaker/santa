"""The search in parts, on several processes (santa/par.py): the same answers as the search whole, and as brute force.
AI-assisted (Claude), human review required."""
import os
import random
import subprocess
import sys

import pytest

z3 = pytest.importorskip('z3')
from santa import cert_sat, core, par, synth  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = 4
OPS = ['add', 'sub', 'and', 'xor', 'shli', 'shri', 'mul']


@pytest.fixture(params=['1', '3'])
def split_all(request, monkeypatch):
    """every length goes to the parts at once, on one process and on three"""
    monkeypatch.setenv('SANTA_JOBS', request.param)
    monkeypatch.setattr(par, 'WARM', 0.0)
    return int(request.param)


def step(op, a, b, c):
    m = (1 << W) - 1
    return {'add': a + b, 'sub': a - b, 'and': a & b, 'xor': a ^ b, 'shli': a << c, 'shri': a >> c, 'mul': a * b}[op] & m


def reachable(L):
    """every function of one W-bit input that L instructions over OPS compute (as value tables), written without santa"""
    xs = tuple(range(1 << W))
    level = {(xs,)}
    out = set()
    for _ in range(L):
        new = set()
        for vals in level:
            srcs = list(vals) + [(c,) * len(xs) for c in range(1 << W)]
            for op in OPS:
                if op in ('shli', 'shri'):
                    rs = [tuple(step(op, a, 0, c) for a in v) for v in vals for c in range(W)]
                else:
                    rs = [tuple(step(op, a, b, 0) for a, b in zip(u, v)) for u in srcs for v in srcs]
                new |= {vals + (r,) for r in rs}
        level = new
        out = {v[-1] for v in level}
    return out


# no program of two instructions computes this
TWO = reachable(2)
HARD = next(t for t in (tuple(random.Random(100 * i + k).randrange(16) for k in range(16)) for i in range(99)) if t not in TWO)


def spec_of(table):
    return {'inputs': 1, 'py': lambda x: table[x], 'domain': lambda: ((x,) for x in range(1 << W)), 'width': W}


def test_agrees_with_brute_force(split_all):
    one, two = reachable(1), TWO
    rng = random.Random(7)
    tables = rng.sample(sorted(one), 3) + rng.sample(sorted(two - one), 5)
    tables += [t for t in (tuple(rng.randrange(1 << W) for _ in range(1 << W)) for _ in range(4))]
    for t in tables:
        prog, proofs = synth.cegis(spec_of(t), OPS, W, 1, 2, log=lambda *_: None)
        want = 1 if t in one else 2 if t in two else None
        assert (len(prog) if prog else None) == want
        assert [k for k, _ in proofs] == ([1, 2] if want is None else list(range(1, want)))
        if prog:
            assert all(synth.run_prog(prog, (x,), W) == t[x] for x in range(1 << W))


def test_the_parts_cover_the_question():
    """each split of a part gives parts that together hold all its programs, and none twice"""
    ops, L, w = ['add', 'shri', 'not'], 2, 4
    spec = {'inputs': 1, 'py': lambda x: x, 'domain': lambda: ((x,) for x in range(16)), 'width': w}
    rng = random.Random(3)
    q = synth.Synth(spec, L, ops, w)
    space = []
    while len(space) < 60:                         # random programs that the search's own rules allow
        o, a, b, c = ([rng.randrange(lo, hi) for _ in range(L)] for lo, hi in ((0, 3), (-1, 2), (-1, 2), (0, 16)))
        fix = [v[k] == x[k] for v, x in ((q.opv, o), (q.av, a), (q.bv, b), (q.cv, c)) for k in range(L)]
        if q.s.check(*fix) == z3.sat:
            space.append((o, a, b, c))

    def inside(p, fixed):
        o, a, b, c = p
        return all(o[k] == f for k, f in enumerate(f for f in fixed if isinstance(f, int))) and \
            all((a[k] if field == 'av' else b[k] if field == 'bv' else c[k] >> low & 3) == v
                for field, k, low, v in (f for f in fixed if not isinstance(f, int)))
    deepest = 0
    for start in space[:25]:
        fixed = ()
        while parts := par.split(spec, fixed, L, ops, w):
            for p in space:
                assert sum(inside(p, f) for f in parts) == inside(p, fixed)
            fixed = next(f for f in parts if inside(start, f))
            deepest = max(deepest, par.depth(fixed, L))
    assert deepest >= 5                            # two opcodes, the wiring, a shift amount in two pieces


def test_parts_of_every_depth(split_all, monkeypatch):
    """with no time for a part until it cannot be split, the answer is still brute force's"""
    monkeypatch.setattr(par, 'PART', 1e-9)
    monkeypatch.setattr(par, 'GROW', 40.0)         # opcodes and wirings are always split; then a part gets its time
    for t in (HARD, min(TWO - reachable(1))):
        prog, proofs = synth.cegis(spec_of(t), ['add', 'xor', 'shri', 'mul'], W, 1, 2, log=lambda *_: None)
        whole = synth.Synth(spec_of(t), 2, ['add', 'xor', 'shri', 'mul'], W)
        for x in range(16):
            whole.add_example((x,))
        assert (prog is None) == (whole.solve() is None)
        assert prog is None or all(synth.run_prog(prog, (x,), W) == t[x] for x in range(16))


def test_unique_lists_the_same_programs(split_all, monkeypatch):
    spec = {'inputs': 1, 'py': lambda x: x * 4 & 15, 'domain': lambda: ((x,) for x in range(16)), 'width': 4}
    got, complete = core.unique('t', spec, OPS, 4, 1)
    assert complete
    monkeypatch.setattr(par, 'WARM', 60.0)
    whole, complete = core.unique('t', spec, OPS, 4, 1)
    assert complete and sorted(map(str, got)) == sorted(map(str, whole)) and len(set(map(str, got))) == len(got) > 1
    some, complete = core.unique('t', spec, OPS, 4, 1, limit=1)
    assert len(some) == 1 and not complete


def test_timeout_is_an_answer_of_unknown(split_all):
    spec = {'inputs': 2, 'py': lambda x, y: (x * y + (x ^ y) * 7 >> 3) & 0xffff, 'width': 16,
            'domain': lambda: ((x, y) for x in range(0, 65536, 997) for y in range(0, 65536, 991))}
    lines = []
    prog, proofs = synth.cegis(spec, ['add', 'sub', 'mul', 'xor', 'and', 'shri'], 16, 4, 4, log=lines.append, timeout_ms=300)
    assert prog is None and proofs == [] and 'gave up' in lines[-1]


def test_a_dead_worker_loses_nothing(monkeypatch):
    monkeypatch.setenv('SANTA_JOBS', '3')
    monkeypatch.setattr(par, 'WARM', 0.0)
    monkeypatch.setattr(par, 'WHOLE_FROM', 99)
    real, n = par.Worker.ask, [0]

    def ask(self, *msg):
        n[0] += 1
        if n[0] in (2, 4):
            self.p.kill()
        return real(self, *msg)
    monkeypatch.setattr(par.Worker, 'ask', ask)
    t = HARD
    prog, proofs = synth.cegis(spec_of(t), OPS, W, 1, 1, log=lambda *_: None)
    assert prog is None and [k for k, _ in proofs] == [1] and n[0] == len(OPS) + 2


def test_all_workers_dead_is_an_error_not_a_refutation(monkeypatch):
    monkeypatch.setenv('SANTA_JOBS', '2')
    monkeypatch.setattr(par, 'WARM', 0.0)
    # together, one after the other, and in any order: two that died at once each took the other to be alive, and the
    # search called that a refutation (2026-12-21, the evening it was written)
    import threading
    import time
    both, n = threading.Barrier(2), [0]

    def together(self, *msg):
        both.wait(5)
        raise EOFError

    def staggered(self, *msg):
        n[0] += 1
        time.sleep(0.02 * (n[0] % 3))
        raise EOFError
    for ask in (together, staggered) * 10:
        monkeypatch.setattr(par.Worker, 'ask', ask)
        with pytest.raises(RuntimeError, match='worker died'):
            synth.cegis(spec_of((3,) * 16), OPS, W, 1, 1, log=lambda *_: None)
    # the second guard: a scheduler that comes back early, for whatever reason, is not believed either
    monkeypatch.setattr(par, '_run', lambda *a: None)
    with pytest.raises(RuntimeError, match='never answered'):
        synth.cegis(spec_of((3,) * 16), OPS, W, 1, 1, log=lambda *_: None)


def test_a_failure_in_a_worker_is_raised(monkeypatch):
    monkeypatch.setenv('SANTA_JOBS', '2')
    spec = spec_of(tuple(range(16)))
    with pytest.raises(RuntimeError, match='search worker failed'):
        par.length(spec, [(x,) for x in range(16)], 1, OPS, W, [(99,)])


def test_certificate_after_a_split_search(split_all, monkeypatch):
    if cert_sat.solver()[0] is None:
        pytest.skip('no CaDiCaL')
    monkeypatch.setattr(cert_sat, 'PROOFS', [])
    t = HARD
    prog, proofs = synth.cegis(spec_of(t), OPS, W, 1, 2, log=lambda *_: None)
    assert prog is None and len(proofs) == 2 and len(cert_sat.PROOFS) == 2         # one a length, not one a part


def test_a_script_without_a_main_guard(tmp_path):
    """workers do not import the script again, and none outlives it"""
    f = tmp_path / 'plain.py'
    f.write_text('import sys\nsys.path.insert(0, %r)\nfrom santa import par, synth\npar.WARM = 0.0\nprint("once")\n'
                 'f = lambda x: x * 5 + 3 & 255\n'
                 'spec = {"inputs": 1, "py": f, "domain": lambda: ((x,) for x in range(256))}\n'
                 'print(len(synth.cegis(spec, ["add", "mul", "shli"], 8, log=lambda *_: None)[0]))\n'
                 'print(*[w.p.pid for w in par._IDLE])\n' % ROOT)
    r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, env=dict(os.environ, SANTA_JOBS='2'), timeout=120)
    lines = r.stdout.splitlines()
    assert lines[:2] == ['once', '2'], r.stdout + r.stderr
    for pid in lines[2].split():
        with pytest.raises(OSError):
            os.kill(int(pid), 0)


def test_jobs(monkeypatch):
    monkeypatch.setenv('SANTA_JOBS', '5')
    assert par.jobs() == 5
    monkeypatch.setenv('SANTA_JOBS', 'many')
    with pytest.raises(SystemExit):
        par.jobs()
    monkeypatch.delenv('SANTA_JOBS')
    monkeypatch.setattr(par, '_memory_gb', lambda: 1.2)
    assert 1 <= par.jobs() <= 2
    monkeypatch.setattr(sys, 'platform', 'emscripten')
    assert par.jobs() == 1
