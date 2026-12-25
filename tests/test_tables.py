from santa import tables as T


def _day5_file(tmp_path, mutate=None):
    rows = [T.spec_pack_halves(m) for m in range(256)]
    if mutate:
        mutate(rows)
    lines = ['        .p2align 4', 'd5a_ct:   /* packed halfword lanes */']
    lines += ['        .byte ' + ', '.join(str(x) for x in r) for r in rows]
    lines += ['d5a_cw: .short 257, 258, 260, 264, 272, 288, 320, 384', 'OBJ(d5a_cw, 16)',
              'd5a_table:', '        .long .La - .Lb', '        ret']
    p = tmp_path / 'd5.S'
    p.write_text('\n'.join(lines) + '\n')
    return str(p)


def test_day5_tables_and_idiom(tmp_path):
    bad, _ = T.check_day5(_day5_file(tmp_path))
    assert bad == []


def test_day5_corrupt_row_is_found(tmp_path):
    def swap(rows):
        rows[3][0], rows[3][2] = rows[3][2], rows[3][0]
    bad, _ = T.check_day5(_day5_file(tmp_path, swap))
    assert 'd5a_ct[3]' in bad


def test_specs():
    assert T.spec_pack_clear(0b00000101, 8) == [9, 11, 12, 13, 14, 15, 0xFF, 0xFF]
    assert T.spec_positions(0b11111, 0) == [0, 1, 2, 2]
    assert T.spec_pack_halves(0b10) == [2, 3] + [255] * 14


def test_reader_handles_comments_and_continuations(tmp_path):
    p = tmp_path / 'x.S'
    p.write_text('t: /* c */\n  .byte 1, 2 // x\n  .byte 3\nu: .short 0x10, 7\n  mov x0, x1\n  .byte 9\n')
    t = T.read_tables(str(p))
    assert t['t'] == (1, [1, 2, 3]) and t['u'] == (2, [16, 7])


def test_infer_names_the_day5_style_tables(tmp_path):
    rows = [T.spec_pack_halves(m) for m in range(256)]
    p = tmp_path / 'i.S'
    p.write_text('ct:\n' + '\n'.join('  .byte ' + ', '.join(map(str, r)) for r in rows) +
                 '\ncw: .short 257, 258, 260, 264, 272, 288, 320, 384\n')
    got = {n: h for n, _, _, h in T.infer(str(p))}
    assert 'vpcompressw' in got['ct'] and 'addv' in got['cw']
