import itertools
from santa import transpose as T


def test_both_day4_programs_transpose_in_24():
    for prog in (T.day4_vpermt2q(), T.day4_shufi()):
        regs, c = T.run(prog)
        assert c == 24 == T.lower_bound(8)
        assert T.is_transpose(regs, [f'R{j}' for j in range(8)])


def test_bound_values():
    assert [T.lower_bound(n) for n in (2, 4, 8, 16)] == [2, 8, 24, 64]


def test_kraft_on_the_programs():
    # path lengths of each output element: every element reaches R_j in exactly log2 8 = 3 steps
    for prog in (T.day4_vpermt2q(), T.day4_shufi()):
        depth = {f'r{i}': 0 for i in range(8)}
        for dst, op, args in prog:
            srcs = [a for a in args if isinstance(a, str)]
            depth[dst] = 1 + max(depth[s] for s in srcs)
        assert all(depth[f'R{j}'] == 3 for j in range(8))


def test_gather_bound_examples():
    rows = {name: b for name, b, _ in T.examples()}
    assert rows['8 x 8 transpose, 2-source'] == 24
    assert rows['8 x 8 transpose, bit-copy ops at bit level (512-bit slots)'] == 24
    assert rows['8 x 8 transpose, 3-source selects'] == 16
    assert rows['RGB deinterleave, 3 x 64 bytes (AVX-512), 2-source'] == 5


def test_tree_cost():
    assert [T.tree_cost(m) for m in range(1, 9)] == [1, 2, 5, 8, 12, 16, 20, 24]
    assert T.tree_cost(9, 3) == 18


def test_pressure_prefers_shufi():
    outs = [f'R{j}' for j in range(8)]
    n1, p1 = T.pressure(T.day4_vpermt2q(), outs, 4, ('permt2q',))
    n2, p2 = T.pressure(T.day4_shufi(), outs, 0, ())
    assert (n2, p2) < (n1, p1) and n2 == 24
