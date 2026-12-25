# AI-assisted (Claude), human review required.
import os
import shutil

import pytest

from santa import sanitize as S

CC = shutil.which('gcc') or shutil.which('cc')

# A replacement that writes past a 16-byte stack buffer when the input asks for it (dogfooding Day 5's
# plain C found one like this: fortify aborted it with no location).
SRC = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv)
{
    char r[16];
    int n = atoi(argv[1]);
    size_t k = 0;
    for (int i = 0; i < n; i++) { strcpy(r + k, "abc"); k += 3; }
    printf("%zu\n", k + (size_t)r[0]);
    return 0;
}
'''


@pytest.mark.skipif(not CC, reason='no C compiler')
def test_overflow_is_reported_with_its_line(tmp_path):
    src = tmp_path / 'o.c'
    src.write_text(SRC)
    exe = S.build(str(src), cc=CC)
    rc, out, err = S.run(exe, ['3'])
    assert S.findings(err) == []
    rc, out, err = S.run(exe, ['9'])
    fs = S.findings(err)
    assert any(k == 'asan' and msg == 'stack-buffer-overflow' and 'o.c:' in loc for k, loc, msg in fs)


def test_fortify_abort_is_a_finding():
    assert S.findings('*** buffer overflow detected ***: terminated\n') == \
        [('abort', '?', 'buffer overflow detected (fortify / stack protector: no location; rebuild without them)')]


READER = r'''
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv)
{
    FILE *f = fopen(argv[1], "rb"); if (!f) return 1;
    char line[64], last[8] = "";
    long n = 0;
    while (fgets(line, sizeof line, f)) { size_t k = strcspn(line, "\r\n"); line[k] = 0; if (k) { n++; strcpy(last, line); } }
    printf("%ld %s\n", n, last);
    return 0;
}
'''

