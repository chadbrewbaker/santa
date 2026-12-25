# AI-assisted (Claude), human review required.
"""The scoreboard of the superoptimizer: this code goes in, and this many instructions must come out.

Each row is a target. The test fails if SANTA needs one instruction more; and where SANTA says that nothing shorter exists, the test looks for that too.
"Nothing shorter" is always about a stated set of instructions: `santa COMMAND --help` lists it. Fewer instructions are usually but not always faster."""
import re

import pytest

# ---------------------------------------------------------------- a C function of one byte -> AArch64: `santa bytefn`

BYTE_FUNCTIONS = [  # what it does            C, x from 0 to 255                     target   (clang 22 -O3)
    ('Gray code',                 'x ^ x >> 1',                               1),       # 1
    ('clear the lowest 1',        'x & (x - 1)',                              2),       # 2
    ('times 15',                  'x * 15',                                   2),       # 2
    ('rotate left',               '(x << 1 | x >> 7) & 255',                  2),       # 3
    ('swap the halves',           '(x >> 4 | x << 4) & 255',                  2),       # 3
    ('subtract 1, stop at 0',     'x ? x - 1 : 0',                            2),       # 3
    ('zigzag decode',             '(int)(x >> 1) ^ -(int)(x & 1)',            2),       # 3
    ('UTF-8 continuation byte',   '(x & 0xC0) == 0x80',                       2),       # 3
    ('swap neighbouring bits',    '(x & 0x55) << 1 | (x >> 1 & 0x55)',        3),       # 5
    ('absolute value, signed',    'x > 127 ? 256 - x : x',                    3),       # 5
    ('sign: -1, 0 or 1',          'x == 0 ? 0 : x > 127 ? -1 : 1',            3),       # 6
    ('remainder by 3',            'x % 3',                                    3),       # 6
]


# ---------------------------------------------------------------- AArch64 in -> shorter AArch64 out: `santa window --lines`

BLOCKS = [  # what it is               the block, x0 (and x1, x2) in, x0 out                                      options                       in, target
    ('two masks',         'and x1, x0, #0xff;  and x0, x1, #0x0f',                                        '',                           2, 1),
    ('or plus and',       'orr x2, x0, x1;  and x3, x0, x1;  add x0, x2, x3',                             '',                           3, 1),     # x + y
    ('or minus and',      'orr x2, x0, x1;  and x3, x0, x1;  sub x0, x2, x3',                             '--ops xor',                  3, 1),     # x ^ y
    ('sum + difference',  'add x2, x0, x1;  sub x3, x0, x1;  add x0, x2, x3',                             '',                           3, 1),     # 2 x
    ('minus lowest 1',    'neg x1, x0;  and x1, x1, x0;  sub x0, x0, x1',                                 '',                           3, 2),     # x & (x - 1)
    ('a multiplexer',     'and x3, x0, x2;  mvn x4, x2;  and x4, x1, x4;  orr x0, x3, x4',                '--ops andn,xor',             4, 3),
    ('times 15',          'lsl x1, x0, #3;  lsl x2, x0, #2;  add x1, x1, x2;  lsl x2, x0, #1;  add x1, x1, x2;  add x0, x1, x0',
                                                                                                          '--ops sub',                  6, 2),     # 16 x - x
    ('small x only',      'add x1, x0, #0x80;  and x0, x1, #0xff',                                        '--ops or --pre "ULT(x0, 0x80)"', 2, 1),
]


@pytest.mark.parametrize('what, block, options, before, target', BLOCKS, ids=[r[0] for r in BLOCKS])
def test_a_block_of_assembly(santa, what, block, options, before, target):
    lines = [line.strip() for line in block.split(';')]
    santa.file('block.S', '\n'.join(lines) + '\n')
    out = santa(f'window block.S --lines 1:{before} --window {before} --live x0 {options}')
    assert f'lines 1-{before} ({before} instr -> {target} on AArch64), x0' in out        # proved for all 64-bit values
    assert '[proved, z3]' in out


# ---------------------------------------------------------------- a whole file of ARM code -> what is too long in it: `santa window FILE.s`

ARM = [  # what it is                the instructions, x0 (and x1, x2) in, x0 out                                                    options   target, with
    ('shift and add',        'lsl x8, x1, #3;  add x0, x0, x8',                                                                      '',       1, 'add x0, x0, x1, lsl #3'),
    ('insert a byte',        'lsl w8, w1, #8;  and w9, w0, #0xff;  orr w0, w9, w8',                                                  '',       1, 'bfi'),
    ('swap two bytes',       'and w8, w0, #0xff;  lsl w8, w8, #8;  ubfx w9, w0, #8, #8;  orr w0, w9, w8',                            '',       2, 'rev16'),
    ('rotate',               'lsl x8, x0, #13;  lsr x9, x0, #51;  orr x0, x8, x9',                                                   '',       1, 'ror x0, x0, #51'),
    ('absolute value',       'neg w8, w0;  cmp w0, #0;  csel w0, w8, w0, lt',                                                        '',       2, 'cneg'),
    ('multiply, subtract',   'mul x8, x0, x1;  sub x0, x2, x8',                                                                      '',       1, 'msub x0, x0, x1, x2'),
    ('64-bit product',       'mov w8, w0;  mov w9, w1;  mul x0, x8, x9',                                                             '',       1, 'umull x0, w0, w1'),
    ('bits not in the mask', 'and x8, x0, #0x8080808080808080;  eor x0, x8, #0x8080808080808080',                                    '',       0, ''),            # already best
    ('subtract a pattern',   'mov x8, #-2314885530818453537;  movk x8, #57312;  add x0, x0, x8',                                     '',       2, 'sub'),         # x - 0x2020202020202020
    ('5 < x < 9',            'cmp w0, #5;  cset w8, hi;  cmp w0, #9;  cset w9, lo;  and w0, w8, w9',                                 '--deep', 3, 'cmp'),
]


@pytest.mark.parametrize('what, code, options, target, instruction', ARM, ids=[r[0] for r in ARM])
def test_arm_code(santa, what, code, options, target, instruction):
    lines = [line.strip() for line in code.split(';')]
    santa.file('f.s', 'f:\n' + ''.join(f'  {line}\n' for line in lines) + '  ret\n')      # x8 and x9 are scratch; more functions may follow
    out = santa(f'window f.s --returns 1 {options}')                                   # --returns 1: this one hands back x0 only
    if not target:
        assert '0 with a shorter form' in out
        return
    assert f'{len(lines)} -> {target} instruction(s)' in out and '[proved, z3]' in out      # for every input
    assert re.search(rf'^ +\+ {re.escape(instruction)}', out, re.M)


def test_arm_code_says_what_a_find_depends_on(santa):
    santa.file('f.s', '''
        f:
          ldrb w8, [x0]
          lsl  x9, x1, #8
          and  x8, x8, #0xff
          orr  x0, x9, x8
          ret
        ''')
    out = santa('window f.s --returns 1')
    assert 'holds because x8 < 0x100' in out                    # the load says so; `and` had nothing to do


def test_arm_code_warns_when_an_input_is_gone(santa):
    santa.file('f.s', '''
        f:
          lsl x9, x1, #3
          mov x1, x5
          str x1, [x2]
          add x0, x0, x9
          ret
        ''')
    out = santa('window f.s --returns 1')
    assert '+ add x0, x0, x1, lsl #3' in out and 'x1 overwritten by then' in out     # it has to go in front of the mov


def test_arm_code_keeps_flags_that_a_branch_still_reads(santa):
    body = 'neg w8, w0\n cmp w0, #0\n csel w0, w8, w0, lt\n'
    santa.file('free.s', f'f:\n {body} ret\n')
    assert '3 -> 2 instruction(s)' in santa('window free.s --returns 1')
    santa.file('kept.s', f'f:\n cmp x1, x2\n sub w8, w0, #6\n and w0, w8, #1\n b.hi 1f\n ret\n1:\n mov w0, #7\n ret\n')
    assert ' cmp ' not in santa('window kept.s --returns 1')     # nothing that overwrites them is proposed


# ---------------------------------------------------------------- NEON in -> shorter NEON out: `santa window --neon`

NEON = [  # what it is             the instructions                                                                                       target, with
    ('exclusive or',      'orr v16.16b, v0.16b, v1.16b;  and v17.16b, v0.16b, v1.16b;  sub v0.16b, v16.16b, v17.16b',                      1, 'eor'),
    ('select',            'and v16.16b, v0.16b, v2.16b;  bic v17.16b, v1.16b, v2.16b;  orr v0.16b, v16.16b, v17.16b',                      1, 'bsl'),
    ('difference',        'umax v16.16b, v0.16b, v1.16b;  umin v17.16b, v0.16b, v1.16b;  sub v0.16b, v16.16b, v17.16b',                    1, 'uabd'),
    ('subtract, stop at 0', 'cmhi v16.16b, v0.16b, v1.16b;  sub v17.16b, v0.16b, v1.16b;  and v0.16b, v16.16b, v17.16b',                  1, 'uqsub'),
    ('add, stop at 255',  'add v16.16b, v0.16b, v1.16b;  cmhi v17.16b, v0.16b, v16.16b;  orr v0.16b, v16.16b, v17.16b',                    1, 'uqadd'),
    ('average',           'and v16.16b, v0.16b, v1.16b;  eor v17.16b, v0.16b, v1.16b;  ushr v17.16b, v17.16b, #1;  add v0.16b, v16.16b, v17.16b',
                                                                                                                                          1, 'uhadd'),
    ('any common bit',    'and v16.16b, v0.16b, v1.16b;  cmeq v16.16b, v16.16b, #0;  mvn v0.16b, v16.16b',                                 1, 'cmtst'),
    ('not greater',       'cmhi v16.4s, v0.4s, v1.4s;  mvn v0.16b, v16.16b',                                                               1, 'cmhs'),
    ('multiply and add',  'mul v16.4s, v1.4s, v2.4s;  add v0.4s, v0.4s, v16.4s',                                                           1, 'mla'),
]


@pytest.mark.parametrize('what, code, target, instruction', NEON, ids=[r[0] for r in NEON])
def test_neon_code(santa, what, code, target, instruction):
    lines = [line.strip() for line in code.split(';')]         # v0 to v2 come in, v0 goes out; v16 and v17 are scratch
    santa.file('f.s', 'f:\n' + ''.join(f'  {line}\n' for line in lines) + '  ret\n')
    out = santa('window --neon f.s')
    assert f'{len(lines)} -> {target} instruction(s)' in out and '[proved, z3]' in out
    assert re.search(rf'^ +\+ {instruction}\.', out, re.M)


def test_a_register_that_is_still_needed_stays(santa):
    santa.file('f.s', '''
        f:
          orr v3.16b, v0.16b, v1.16b
          and v16.16b, v0.16b, v1.16b
          sub v0.16b, v3.16b, v16.16b
          ret
        ''')
    assert '0 with a shorter form' in santa('window --neon f.s')               # a function may return values in v0 to v3
    assert '3 -> 1 instruction(s)' in santa('window --neon f.s --returns 1')     # this one returns v0 only


# ---------------------------------------------------------------- a meaning in -> the shortest program out: `santa search`

SPECS = '''
    def one(f): return dict(inputs=1, width=8, names=['x'], py=f, domain=lambda: range(256))
    def two(f): return dict(inputs=2, width=8, names=['x', 'y'], py=f, domain=lambda: ((x, y) for x in range(256) for y in range(256)))
    def three(f): return dict(inputs=3, width=8, names=['a', 'b', 'c'], py=f,
                              domain=lambda: ((a, b, c) for a in range(0, 256, 5) for b in range(0, 256, 5) for c in range(256)))
    LOWEST_1 = one(lambda x: next((1 << i for i in range(8) if x >> i & 1), 0))
    LOWEST_0 = one(lambda x: next((1 << i for i in range(8) if not x >> i & 1), 0))
    UP_TO_8S = one(lambda x: -(-x // 8) * 8 & 255)
    IS_NOT_0 = one(lambda x: int(x != 0))
    AVERAGE = two(lambda x, y: (x + y) // 2)
    AVERAGE_UP = two(lambda x, y: (x + y + 1) // 2)
    TWO_HALVES = two(lambda x, y: x % 16 + y // 16 * 16)
    SELECT = three(lambda a, b, c: a & c | b & ~c & 255)
    MAJORITY = three(lambda a, b, c: a & b | a & c | b & c)
    '''
MEANINGS = [  # spec      with             target
    ('LOWEST_1',   'scalar',        2),
    ('LOWEST_0',   'scalar',        2),
    ('UP_TO_8S',   'scalar',        2),
    ('IS_NOT_0',   'scalar',        3),
    ('AVERAGE',    'scalar',        4),        # without overflow
    ('AVERAGE_UP', 'scalar',        4),
    ('SELECT',     'scalar',        3),
    ('SELECT',     'neon',          1),        # bsl
    ('MAJORITY',   'neon',          2),
    ('TWO_HALVES', 'scalar',        3),
    ('TWO_HALVES', 'and,ternlog',   1),        # AVX-512: any bitwise function of two registers and a constant
]


@pytest.mark.parametrize('spec, ops, target', MEANINGS, ids=[f'{s}-{o}' for s, o, _ in MEANINGS])
def test_a_meaning(santa, spec, ops, target):
    santa.file('specs.py', SPECS)
    out = santa(f'search specs.py:{spec} --ops {ops} --max-len {target}')
    assert f'shortest: {target} instruction(s)' in out and 'tested exhaustively' in out
    for shorter in range(1, target):
        assert f'length {shorter}: no program' in out


# ---------------------------------------------------------------- an arrangement of bytes in -> shuffles out: `santa shuffle search`

SHUFFLES = [  # what it does             byte i of the result                               target
    ('swap neighbours',         lambda i: f'A{i ^ 1}',                                1),        # rev16
    ('swap ends of each word',  lambda i: f'A{i ^ 3}',                                1),        # rev32
    ('interleave two halves',   lambda i: f'{"AB"[i & 1]}{i >> 1}',                   1),        # zip1
    ('the byte before each',    lambda i: 'A15' if i == 0 else f'B{i - 1}',           1),        # ext, across two registers
    ('backwards',               lambda i: f'A{15 - i}',                               2),        # rev64, ext
]


@pytest.mark.parametrize('what, byte, target', SHUFFLES, ids=[r[0] for r in SHUFFLES])
def test_an_arrangement(santa, what, byte, target):
    wanted = ' '.join(byte(i) for i in range(16))
    out = santa(f'shuffle search --isa neon --inputs A,B --target "{wanted}" --no-tables')
    assert f'shortest: {target} instruction(s)' in out and 'every shorter length exhausted' in out


def test_a_four_by_four_transpose_in_one_register(santa):
    wanted = ' '.join(f'A{4 * (i % 4) + i // 4}' for i in range(16))
    out = santa(f'shuffle search --isa neon --inputs A --target "{wanted}" --no-tables --bidirectional --max-len 4')
    assert re.search(r'\b4 instruction', out)
