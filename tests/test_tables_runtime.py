# AI-assisted (Claude), human review required.
import shutil

import pytest

from santa import tables as T

pytestmark = pytest.mark.skipif(not (shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')),
                                reason='no C compiler')

SRC = r'''
#include <stdint.h>
static uint8_t STEP[1024];
static uint8_t ORIGIN[17][512];
static void init(int bug)
{
    unsigned n = 1;
    for (unsigned q = 0; q < 1024; q++) { while (n * (n + 1) / 2 <= q) n++; STEP[q] = (uint8_t)n; }
    for (int L0 = 2; L0 <= 16; L0++) {              /* the extension, built literally, as seed positions */
        uint8_t s[600]; int len = L0, step = 1;
        for (int i = 0; i < L0; i++) s[i] = (uint8_t)i;
        while (len < 512) { for (int i = 0; i < step; i++) s[len + i] = s[step - 1 + step - 1 - i]; len += step; step++; }
        for (int p = 0; p < 512; p++) ORIGIN[L0][p] = s[p];
    }
    if (bug) STEP[10]++;
}
'''


def test_runtime_tables_match_their_specs(tmp_path):
    src = tmp_path / 't.c'
    src.write_text(SRC)
    bad, n = T.runtime(str(src), 'init(0)', 'STEP[0]', 'tri-step', 1, 1024)
    assert not bad and n == 1024
    bad, n = T.runtime(str(src), 'init(0)', 'ORIGIN[2][0]', 'copy-origin', 15, 512, row0=2)
    assert not bad and n == 15 * 512


def test_runtime_table_error_is_found(tmp_path):
    src = tmp_path / 't.c'
    src.write_text(SRC)
    bad, _ = T.runtime(str(src), 'init(1)', 'STEP[0]', 'tri-step', 1, 1024)
    assert bad == ['[0][10] = 6, spec 5']     # tri(4) = 10: q = 10 is step 5's first
