# AI-assisted (Claude), human review required.
import os
import shutil
import subprocess

import pytest

from santa import bench as B

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")

# A pure function on a global input, called in a loop: the shape that Day 8's v2 benchmark had.
PROG = r'''
#include <stdint.h>
#include <stdio.h>
#include <time.h>
%(guard)s
static uint64_t DATA[4096];
static const uint64_t *IN = DATA;
static void work(uint64_t *out) { uint64_t x = 1; for (int i = 0; i < 4096; i++) x = x * 6364136223846793005ULL + IN[i]; *out = x; }
typedef void (*fn)(uint64_t *);
static double best(fn f)                     /* Day 8's shape: a static timer, the function passed as a pointer */
{
    uint64_t o[2];
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int i = 0; i < 2000; i++) { %(pre)s f(o); %(post)s }
    clock_gettime(CLOCK_MONOTONIC, &b);
    return ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec)) / 2000;
}
int main(void)
{
    for (int i = 0; i < 4096; i++) DATA[i] = (uint64_t)i * 2654435761u;
    printf("%%.1f\n", best(work));
    return 0;
}
'''


def _ns(tmp_path, guarded):
    src, exe = tmp_path / ('g.c' if guarded else 'u.c'), tmp_path / ('g' if guarded else 'u')
    src.write_text(PROG % {'guard': f'#include "{B.GUARD}"' if guarded else '',
                           'pre': 'SANTA_OPAQUE(IN);' if guarded else '',
                           'post': 'SANTA_USE(o);' if guarded else '__asm__ volatile("" ::: "memory");'})
    subprocess.run([CC, '-O3', '-o', str(exe), str(src)], check=True)
    return float(subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split()[0])


@pytest.mark.skipif(not CC, reason='no C compiler')
def test_guarded_loop_does_the_work(tmp_path):
    # 4,096 dependent multiply-adds: at least about 4,096 cycles per call, so well over 400 ns on any machine
    assert _ns(tmp_path, True) > 400


@pytest.mark.skipif(not CC, reason='no C compiler')
def test_unguarded_loop_may_be_hoisted(tmp_path):
    g, u = _ns(tmp_path, True), _ns(tmp_path, False)
    if u > g / 10:
        pytest.skip(f'this compiler did not hoist the unguarded loop ({u:.0f} ns against {g:.0f})')
    assert u < g / 10          # the trap is real here: the unguarded loop computed once


def test_judge_flags_a_collapse():
    log = '\n'.join(f'R{r} {v} | part 2  {c} {i}' for r in range(1, 4)
                    for v, c, i in (('v1', 805, 1532), ('v2', 52, 152), ('v3', 454, 1342)))
    s = B.suspects(B.parse(log, -1), 'v1', 0.1)
    assert [x[1] for x in s] == ['v2']
    assert B.suspects(B.parse(log, -1), 'v1', 0.1, minimum=1400)[-1][1] == 'v3'


def test_guard_header_ships():
    assert os.path.exists(B.GUARD) and 'SANTA_OPAQUE' in open(B.GUARD).read()
