"""Tests for the perf-book requests (names, worst, ceiling, in-flight, dual, accept seq/power, bench tails,
sampling, visibility gate, branch row, branchless, optreport). AI-assisted (Claude), human review required."""
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, 'data')
sys.path.insert(0, ROOT)


def santa(*args):
    r = subprocess.run([sys.executable, '-m', 'santa', *args], cwd=ROOT, capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout + r.stderr


def test_accept_seq_and_power():
    from santa import accept
    r = accept.sprt([100] * 9, [95, 94.8, 95.3, 95.1, 94.9, 95.2, 95, 95, 95])
    assert r['verdict'] == 'ACCEPT' and r['stopped_at'] == 7
    r = accept.sprt([100] * 9, [105.0] * 9)
    assert r['verdict'] == 'REJECT' and r['stopped_at'] == 7
    p1 = accept.power(0.01, 0.01)
    p5 = accept.power(0.05, 0.01)
    assert p5['pairs_fixed'] == 6 and p1['pairs_fixed'] > p5['pairs_fixed']
    assert p1['sprt_mean_pairs'] < p1['pairs_fixed']
    rc, out = santa('accept', 'power', '--gain', '0.01', '--noise', '0.01')
    assert rc == 0 and 'pairs' in out


def test_bench_tail():
    from santa import bench
    t = bench.tail(list(range(1, 1001)))
    assert t[50] == 500 and t[99] == 990 and t['max'] == 1000 and t['resolved'][99.9]
    t = bench.tail(list(range(1, 10)))
    assert not t['resolved'][99]
    assert 'santa_env' in bench.job([('a', 'true {out}')], '{exe}', 'x', rounds=1)
    assert bench.env_stamp().startswith('ENV load=')


def test_ceiling_tally():
    from santa import floorgen as fg, floorx
    pytest.importorskip('z3')
    text = open(os.path.join(DATA, 'tally_word_a64.dis')).read()
    floorx.CALL_NAMES.update(floorx.call_names(text))
    ins = fg.parse_objdump(text)['word']
    res = floorx.ceiling(ins, fg.load_profile('inorder'), {0x40: 1970}, {'memset': 4000})
    assert res['per_trip'][0x40] == 19
    loop = [i for i, (s, d, k) in enumerate(res['edges']) if k == 'taken' and d == s]
    assert res['counts'][loop[0]] == 1969
    src = floorx.ceiling_lean(res, 'T', 'test', fg.load_profile('inorder'))
    assert 'omega' in src and '≤ ' + str(res['U']) in src
    lean = fg.find_lean()
    if lean:
        p = os.path.join(HERE, '_ceiling_test.lean')
        open(p, 'w').write(src)
        try:
            ok, msg = fg.check_lean(p)
            assert ok, msg
        finally:
            os.remove(p)


def test_dual_lean():
    from santa import floorgen as fg, floorx
    d = floorx.dual({'load': 2, 'alu': 9, 'issue': 12}, fg.load_profile('m2'), 100)
    assert d['binding'] in ('issue', 'alu') and d['floor'] == 150
    lines = floorx.dual_lean(d, 'p')
    assert 'by decide' in lines[2]

