# AI-assisted (Claude), human review required.
"""santa explore: finds of a64win put into the text. Every case is what once went wrong, or what must be left alone."""
import os
import platform
import re
import shutil
import subprocess

import pytest

pytest.importorskip('z3')
from santa import explore as E


def code(text):
    return [' '.join(i.text.split()) for i in E.N.parse(text)]


def test_gcc_spelling():
    """numbers without #, and bhi for b.hi: the compare in front of the branch is needed, and so is x8 behind it"""
    s = 'f:\n cmp w1, 15\n neg w8, w0\n bhi .L1\n cmp w0, 0\n csel w0, w8, w0, lt\n ret\n.L1:\n sub w0, w0, w8\n ret\n'
    out = code(E.rewrite(s)[0])
    assert out[:3] == code(s)[:3] and 'sub w0, w0, w8' in out


def test_debug_labels_do_not_hide_a_find():
    s = 'f:\n lsl x8, x1, #3\n.LVL1:\n add x0, x0, x8\n ret\n .section .debug_info\n .xword .LVL1\n'
    out, report = E.rewrite(s)
    assert 'add x0, x0, x1, lsl #3' in code(out) and '.LVL1:' in out and report['functions'] == {'f': [3, 2]}


def test_an_input_that_is_gone_is_no_find():
    s = 'f:\n lsl x9, x1, #3\n mov x1, x5\n str x1, [x2]\n add x0, x0, x9\n ret\n'
    assert E.rewrite(s)[0] == s


def test_no_input_waits_longer():
    """one instruction fewer, but x would go through two eor instead of one: timed, that was slower"""
    s = 'f:\n mov x8, #144680345676153346\n orr x8, x8, #0x808080808080808\n eor x0, x0, x8\n ret\n'
    assert E.rewrite(s, returns=1)[0] == s


def test_finished_answers_are_kept(tmp_path):
    s, path = 'f:\n lsl x8, x1, #3\n add x0, x0, x8\n ret\n', str(tmp_path / 'c.sqlite')
    first = E.rewrite(s, memo=E.Kept(path))[0]
    again = E.Kept(path)
    assert E.rewrite(s, memo=again, budget=0)[0] == first != s and again.seen      # no time to search: it came from the file


def test_the_proof_is_in_a_comment():
    s = 'f:\n ldrb w8, [x0]\n lsl x9, x1, #8\n and x8, x8, #0xff\n orr x0, x9, x8\n ret\n'
    out = E.rewrite(s, returns=1)[0]
    log = []
    assert '//   given: x8 < 0x100' in out and E.check(out, log=log.append) and 'proved (unsat)' in log[0]
    claim = E.claims(out)[0][2]
    assert claim.count('(assert') == 2 and claim.rstrip().endswith('(check-sat)')
    assert code(out) == code(E.rewrite(s, returns=1, proof='none')[0]) and '//' not in E.rewrite(s, returns=1, proof='none')[0]


@pytest.mark.parametrize('body', ['neg w8, w0; cmp w0, #0; csel w0, w8, w0, lt', 'cmp x0, x1; cset w0, eq; and w0, w0, #255; strb w0, [x2]; mov w0, #0'])
def test_a_claim_with_compares_can_be_read_back(body):
    out, report = E.rewrite('f:\n ' + body.replace('; ', '\n ') + '\n ret\n', returns=1)
    log = []
    assert report['finds'] and E.check(out, log=log.append), log


def test_a_false_claim_is_refused():
    s = 'f:\n lsl x8, x1, #3\n add x0, x0, x8\n ret\n'
    out = E.rewrite(s)[0]
    assert E.check(out, log=lambda *_: None)
    wrong = out.replace('#x0000000000000003', '#x0000000000000004', 1)
    assert wrong != out and not E.check(wrong, log=lambda *_: None)
    assert not E.check(re.sub(r'.*smt2: .*\n', '', out), log=lambda *_: None) and not E.check(s, log=lambda *_: None)      # nothing to prove is no proof


@pytest.mark.parametrize('mark, why', [('#APP', 'inline assembly'), ('.cfi_lsda 0x1b,.LLSDA0', 'exception tables')])
def test_left_alone(mark, why):
    s = f'f:\n {mark}\n lsl x8, x1, #3\n add x0, x0, x8\n ret\n'
    out, report = E.rewrite(s)
    assert out == s and report['refused'] == {'f': why}


C = """
#include <stdint.h>
uint32_t f0(uint64_t a, uint64_t b) { uint32_t p = a; return (p & 0xff00ff00) | (p & 0xff) << 16 | (p >> 16 & 0xff); }
uint64_t f1(uint64_t a, uint64_t b) { return (a >> 1) ^ -(a & 1); }
uint64_t f2(uint64_t a, uint64_t b) { return (a - 0x0101010101010101) & ~a & 0x8080808080808080; }
uint32_t f3(uint64_t a, uint64_t b) { return (int)a % 7 + (uint8_t)b % 3; }
uint64_t f4(uint64_t a, uint64_t b) { uint32_t c = b; uint64_t r = (uint16_t)a >> 7; if (c < 16) r ^= c - a; else a = -(uint64_t)(c & 0xff) << 8; return a + (r << 2); }
uint64_t f5(uint64_t a, uint64_t b) { uint64_t r = 0; for (int i = 0; i < 9; i++) { r = r * 5 + ((a >> i & 1) ? b : ~b); a ^= r >> 3; } return r; }
"""
MAIN = """
#include <stdint.h>
#include <stdio.h>
%s
int main(void) { uint64_t s = 88172645463325252u, e[] = {0, 1, 15, 16, 255, 0x7fffffff, 0x80000000, 0xffffffff, 1ull << 63, ~0ull};
  for (int t = 0; t < 100000; t++) { uint64_t v[2]; for (int i = 0; i < 2; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; v[i] = s %% 3 ? s >> (s & 31) : e[s %% 10]; }
    %s }
  puts("equal"); return 0; }
"""


@pytest.mark.skipif(platform.machine() not in ('arm64', 'aarch64') or not shutil.which('cc'), reason='runs AArch64 code')
@pytest.mark.parametrize('level', ['-O0', '-O2'])
def test_the_rewritten_functions_run_as_before(tmp_path, level):
    n = len(re.findall(r'^uint', C, re.M))
    cc = lambda *a: subprocess.run(['cc', *a], cwd=tmp_path, check=True)
    (tmp_path / 'old.c').write_text(C)
    cc(level, '-g', '-S', 'old.c', '-o', 'old.s')
    out, report = E.rewrite((tmp_path / 'old.s').read_text(), jobs=max(1, (os.cpu_count() or 2) // 2))
    assert report['finds'] and sum(b for _, b in report['functions'].values()) < sum(a for a, _ in report['functions'].values())
    (tmp_path / 'new.s').write_text(re.sub(r'(?<![\w.$])(_?)f(\d)(?![\w$])', r'\1g\2', out))
    names = [(f'uint{32 if i in (0, 3) else 64}_t', i) for i in range(n)]
    (tmp_path / 'main.c').write_text(MAIN % (' '.join(f'{t} f{i}(uint64_t, uint64_t), g{i}(uint64_t, uint64_t);' for t, i in names),
                                             ' '.join(f'if (f{i}(v[0], v[1]) != g{i}(v[0], v[1])) return puts("f{i} differs"), 1;' for _, i in names)))
    cc('-O1', 'main.c', 'old.s', 'new.s', '-o', 'm')
    assert subprocess.run(['./m'], cwd=tmp_path, capture_output=True, text=True).stdout == 'equal\n'
