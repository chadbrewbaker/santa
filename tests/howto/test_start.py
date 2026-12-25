# AI-assisted (Claude), human review required.
"""How to use the "Start here" commands. `santa help start` lists them."""

LOW0 = '''
    LOW0 = dict(
        doc='the lowest 0 bit of a byte',
        inputs=1, names=['x'], width=8,
        py=lambda x: next((1 << i for i in range(8) if not x >> i & 1), 0),      # as slow and plain as you like
        domain=lambda: range(256),                                               # every input it must be right on
    )
    '''


def test_find_the_shortest_program(santa):
    santa.file('mine.py', LOW0)
    out = santa('search mine.py:LOW0 --ops scalar --max-len 4')
    assert 'length 1: no program' in out
    assert 'shortest: 2 instruction(s)' in out                 # (x + 1) & ~x, with x + 1 written as x - 0xff
    assert 'tested exhaustively' in out                        # and how it knows


def test_choose_which_instructions_may_be_used(santa):
    santa.file('mine.py', LOW0)
    assert 'shortest: 3 instruction(s)' in santa('search mine.py:LOW0 --ops add,sub,and,or,xor,not --max-len 4')     # without andn


def test_list_every_shortest_program(santa):
    santa.file('mine.py', LOW0)
    out = santa('unique mine.py:LOW0 --ops scalar --max-len 2')
    assert 'of length 2' in out and 'andn' in out


def test_show_that_nothing_shorter_exists(santa):
    santa.file('mine.py', LOW0)
    assert 'nogo: no program of 1 instruction(s) or fewer' in santa('nogo mine.py:LOW0 --ops scalar --len 1')
    assert 'NOT a nogo' in santa('nogo mine.py:LOW0 --ops scalar --len 2', status=1)


def test_only_some_output_bits_matter(santa):
    santa.file('mine.py', '''
        # is x odd? only bit 0 of the answer is looked at
        ODD = dict(inputs=1, width=8, py=lambda x: x % 2, care=1, domain=lambda: range(256))
        BOTH = dict(inputs=2, width=8, names=['x', 'y'], py=lambda x, y: (x % 2) & (y % 2), care=1,
                    domain=lambda: ((x, y) for x in range(256) for y in range(256)))
        ''')
    assert 'shortest: 1 instruction(s)' in santa('search mine.py:BOTH --ops scalar --max-len 2')      # x & y: no mask needed


def test_a_floor_on_the_cycles_of_a_loop(santa):
    santa.file('dot.s', '''
        loop:
          ldr s1, [x0], #4
          ldr s2, [x1], #4
          fmadd s0, s1, s2, s0
          subs x2, x2, #1
          b.ne loop
        ''')
    out = santa('cost --asm dot.s --arch a64 --trips 64 --profile m2')
    assert 'fmadd' in out and 'lat 4' in out                   # each round waits for the last sum: 4 cycles
    assert 'floors (cycles)' in out


def test_the_problems_that_come_with_santa(santa):
    out = santa('specs')
    assert 'd03-pair1' in out and 'op sets: scalar = add,sub,' in out


def test_rerun_one_recorded_result(santa):
    assert 'PASS' in santa('toys --only 11').upper()

