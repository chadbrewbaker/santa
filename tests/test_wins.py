"""The techniques that improved days 1-7, as SANTA commands: each test reproduces the win's evidence."""
import os
import random
import shutil
import subprocess
import tempfile

import pytest

from santa import bench, numth as N


# Day 5: the exact one-multiply test for every divisor (applied; -0.8% on a set with /5462 and /5042)
def test_divisor_counts_and_what_the_old_test_missed():
    k15 = N.one_multiply_divisors(9999, 15, 32768)
    k16 = N.one_multiply_divisors(9999, 16, 32768)
    assert len(k15) == 35 and len(k16) == 53
    assert 5462 in k15 and 5042 in k16 and 5462 in k16


def test_ceil_works_agrees_with_brute_force():
    rnd = random.Random(3)
    for A in [3, 7, 10, 641, 5042, 5462, 9999] + [rnd.randrange(2, 10000) for _ in range(40)]:
        for K in (15, 16):
            ok, c = N.ceil_works(A, 9999, K, 32768)
            brute = c < 32768 and all((c * v) >> K == v // A for v in range(10000))
            assert ok == brute, (A, K)


def test_c_test_compiles_and_agrees():
    cc = shutil.which('cc') or shutil.which('gcc')
    if not cc:
        pytest.skip('no C compiler')
    d = tempfile.mkdtemp()
    src = os.path.join(d, 't.c')
    open(src, 'w').write('#include <stdint.h>\n#include <stdio.h>\nint main(void){int n=0;for(uint64_t A=2;A<=9999;A++){'
                         + N.c_test(9999, 16, 32768) + ' n += one_mulhi;} printf("%d\\n", n); return 0;}\n')
    exe = os.path.join(d, 't')
    subprocess.run([cc, '-O2', '-o', exe, src], check=True)
    assert subprocess.run([exe], capture_output=True, text=True).stdout.strip() == '53'


# Day 6: the sanitizer pass that found four bugs
def test_sanitize_finds_shift_and_overflow():
    if not (shutil.which('gcc') or shutil.which('cc')):
        pytest.skip('no C compiler')
    from santa import sanitize as S
    d = tempfile.mkdtemp()
    src = os.path.join(d, 'b.c')
    open(src, 'w').write('#include <stdint.h>\n#include <stdio.h>\nstatic unsigned char B[16];\n'
                         'int main(int c, char **v){ uint64_t t = (uint64_t)1 << (c + 63); B[15 + c] = 1;'
                         ' printf("%llu\\n", (unsigned long long)t); return 0; }\n')
    try:
        exe = S.build(src)
    except RuntimeError as e:
        pytest.skip(f'sanitizers unavailable: {e}')
    rc, out, err = S.run(exe)
    kinds = {(k, m.split(':')[0]) for k, _, m in S.findings(err)}
    assert any(k == 'ubsan' and 'shift exponent' in m for k, m in kinds)
    assert any(k == 'asan' for k, _ in kinds)


# Day 1 and Day 6: interleaved measurement and the accept decision
def test_bench_job_and_judge():
    text = bench.job([('base', 'cc -O3 -o {out} k.c'), ('u8', 'cc -O3 -mllvm -unroll-count=8 -o {out} k.c')],
                     '{exe} input.txt', 'part 2', rounds=9, check='answers')
    assert '$T/u8' in text and 'R9 u8' in text and 'unroll-count=8' in text
    log = []
    for r in range(1, 10):
        log.append(f'R{r} base | part 2 v3 (SIMD, walks)    10000  37000  216000  {37300 + r % 3}')
        log.append(f'R{r} u8 | part 2 v3 (SIMD, walks)    10000  36000  215000  {36100 + r % 2}')
    rows = bench.judge(bench.parse('\n'.join(log)), 'base')
    assert rows and rows[0][1] == 'u8' and rows[0][2]['verdict'] == 'ACCEPT'
