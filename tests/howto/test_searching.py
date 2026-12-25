# AI-assisted (Claude), human review required.
"""How to search for shorter code. `santa help searching` lists the commands."""


def test_synthesis_by_guess_and_check(santa):
    santa.file('mine.py', '''
        AVG = dict(inputs=2, width=8, names=['x', 'y'], py=lambda x, y: (x + y) // 2,
                   domain=lambda: ((x, y) for x in range(256) for y in range(256)))
        ''')
    assert 'shortest: 4 instruction(s)' in santa('search mine.py:AVG --ops scalar --max-len 5')
    assert 'd03-pair1' in santa('synth specs')                 # `santa synth run` is the engine under `santa search`


def test_the_shortest_shuffle(santa):
    backwards = ' '.join(f'A{i}' for i in range(15, -1, -1))
    out = santa(f'shuffle search --isa neon --inputs A --target "{backwards}" --no-tables')
    assert 'shortest: 2 instruction(s)' in out and 'ext' in out and 'rev64' in out


def test_an_arrangement_no_shuffles_can_reach(santa):
    out = santa('shuffle monoid --isa neon --target "A1 A0 A2..15"', status=1)       # swap the first two bytes only
    assert 'NOT reachable by one-register shuffles, at any length' in out


def test_search_every_neon_byte_instruction(santa):
    out = santa('lanes order --show 1')                        # which one instruction puts six letters in order?
    assert 'pmul #25, x' in out and 'ascending from some colour: 2' in out


def test_what_does_a_newer_chip_buy(santa):
    santa.file('mine.py', 'LOW1 = dict(inputs=1, width=8, py=lambda x: x & -x, domain=lambda: range(256))\n')
    out = santa('ladder mine.py:LOW1 --arch x86 --max-len 2')  # one line for each generation of instructions
    assert 'x86-64' in out and '2 instr' in out


def test_shorter_code_for_a_few_lines_of_assembly(santa):
    santa.file('f.S', '''
        // x0 = (x0 & 0xff) & 0x0f: one of the two masks is not needed
            and  x1, x0, #0xff
            and  x0, x1, #0x0f
        ''')
    out = santa('window f.S --lines 2:3 --live x0')
    assert '1 shorter replacement(s) proved' in out


def test_put_the_shorter_code_into_a_file(santa):
    santa.file('f.s', """
        color:
          and   w1, w0, 0xff00ff00
          bfi   w1, w0, 16, 8
          bfxil w1, w0, 16, 8
          mov   w0, w1
          ret
        """)
    santa('explore rewrite f.s -o g.s --returns 1 --cache ""')      # one result, in w0. And `santa explore serve CE_DIR` shows both in Compiler Explorer
    assert [line.split()[0] for line in santa.read('g.s').splitlines() if line.strip() and '//' not in line][-3:] in (['rev', 'ror', 'ret'], ['rev32', 'ror', 'ret'])
    assert ': proved (unsat)' in santa('explore check g.s')    # the comment above the new code holds the claim, for any SMT solver


def test_a_shorter_carried_path(santa):
    out = santa('recur d11-acc --max-len 2')                   # v = 100 v + t, one number after another
    assert 'carried latency 4' in out and 'no shorter carried path than 4' in out


def test_find_constants_that_make_masks_unnecessary(santa):
    assert 'mask a kept, mask b dropped: unsat' in santa('resolve')


def test_prove_a_rewrite_at_every_word_size(santa):
    assert 'every width' in santa("rules prove --lhs 'x + y' --rhs '(x | y) + (x & y)'")
    assert 'at width 1: x = 1, y = 1' in santa("rules prove --lhs 'x + y' --rhs 'x | y'", status=1)
    assert 'proved at widths 8, 16, 32, 64' in santa('rules check')


def test_which_instructions_do_the_searches_know(santa):
    assert 'add      binary  commutes' in santa('ops list')
    assert 'add      sound' in santa('ops check --samples 20')
    assert 'neon8: 67 instructions' in santa('grammar list')   # on an ARM machine, `santa grammar check neon8` runs the real ones
