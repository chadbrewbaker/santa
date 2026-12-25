# AI-assisted (Claude), human review required.
import shutil

import pytest

from santa import sanitize as S

GRID = b'#..#\n.#.#\n12 34\n'


def test_mutations_keep_alphabet_and_are_deterministic():
    a = list(S.mutations(GRID, 50, seed=3))
    b = list(S.mutations(GRID, 50, seed=3))
    assert a == b and len(a) == 50
    allowed = set(GRID) | set(b'0123456789')
    for name, m in a:
        assert set(m) <= allowed, name
    assert len({m for _, m in a}) > 10


CC = shutil.which('gcc')

# a table lookup that trusts the input's numbers to be below 8
SRC = r'''
#include <stdio.h>
static int t[8] = {1, 2, 3, 4, 5, 6, 7, 8};
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "r"); int x, s = 0;
    while (fscanf(f, "%d", &x) == 1) s += t[x];
    printf("%d\\n", s); return 0; }
'''


@pytest.mark.skipif(not CC, reason='no C compiler')
def test_an_out_of_range_number_is_found(tmp_path):
    src = tmp_path / 'p.c'; src.write_text(SRC)
    inp = tmp_path / 'in.txt'; inp.write_bytes(b'1 2 3\n4 5\n6 0\n')
    rows = S.each(str(src), [str(inp)], mutate=60, timeout=20)
    bad = [n for n, fs, notes in rows if fs]
    assert rows[0][1] == [] and bad
