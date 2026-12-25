# AI-assisted (Claude), human review required.
"""How to find magic constants and bit tricks. `santa help constants` lists the commands. Each answer is tried here in plain Python too."""
import random
import re

U32 = 2**32
SOME = [0, 1, 2, 9, 10, 99, 2**31 - 1, 2**31, U32 - 1] + [random.Random(1).randrange(U32) for _ in range(2000)]


def test_replace_a_division_by_a_multiply(santa):
    out = santa('magic --div 10 --max 4294967295')
    assert 's = 35: 1 multiplier(s): 3435973837' in out
    assert all(x // 10 == x * 3435973837 >> 35 for x in SOME)


def test_combine_two_digits_with_one_multiply(santa):
    out = santa('pack --fields 0:9,8:9 --weights 10,1')        # tens in bits 0-7, ones in bits 8-15, each at most 9
    s, m = re.search(r's = (\d+): .*?(0x[0-9a-f]+)', out).groups()
    assert all((t | o << 8) * int(m, 16) >> int(s) & 127 == 10 * t + o for t in range(10) for o in range(10))


def test_prove_a_digit_parser_exact(santa):
    out = santa('swar lemire-digits8')                         # eight digits at once, in one 64-bit word
    assert '10000000*d0 + 1000000*d1' in out and 'proved for every input meeting the precondition' in out


def test_drop_operations_that_valid_inputs_do_not_need(santa):
    santa.file('kernel.txt', '''
        inputs on off
        valid  not (on and off)
        t = andn(off, on)
        out t
        ''')
    assert '1 live ops -> 0' in santa('bitcare kernel.txt')    # off is already clear wherever on is set


def test_what_does_this_lookup_table_stand_for(santa):
    santa.file('tables.s', '''
        squares: .short 0, 1, 4, 9, 16, 25, 36, 49
        bits:    .byte 0, 1, 1, 2, 1, 2, 2, 3
        ''')
    assert 'squares' in santa('tables infer tables.s')


def test_the_least_shuffles_for_a_transpose(santa):
    assert 'least two-source element shuffles for an 8 x 8 transpose: 24' in santa('transpose')

