# AI-assisted (Claude), human review required.
"""How to check that code is right. `santa help checking` lists the commands."""

MEAN = '''
    #include <stdint.h>
    uint32_t mean(uint32_t x, uint32_t y) { return (uint32_t)(((uint64_t)x + y) / 2); }
    '''


DIGITS = '''
    .macro TWO_DIGITS
        and  x1, x0, #0x0f0f
        mov  x2, #2561
        mul  x1, x1, x2
        lsr  x1, x1, #8
        and  x0, x1, #0xff
    .endm
    '''


def test_prove_a_block_of_assembly_against_its_meaning(santa):
    santa.file('parse.S', DIGITS)
    santa.file('meaning.py', '''
        TENS_AND_ONES = dict(outs=('x0',), model=lambda r: [((r['x0'] & 15) * 10 + (r['x0'] >> 8 & 15)) & 255])
        SWAPPED = dict(outs=('x0',), model=lambda r: [((r['x0'] >> 8 & 15) * 10 + (r['x0'] & 15)) & 255])
        ''')
    assert 'verified by Z3' in santa('validate parse.S --macro TWO_DIGITS --spec meaning.py:TENS_AND_ONES')
    santa('validate parse.S --macro TWO_DIGITS --spec meaning.py:SWAPPED', status=1)


def test_follow_the_bits_that_are_known(santa):
    out = santa('tnum range --lanes 32 --lo 0x30 --hi 0x39')   # a check for digits, right on all 2^32 values of a lane
    assert 'flags exactly the words with an invalid lane' in out

    from santa.tnum import Tnum                                # the same engine from Python
    x = Tnum.unknown(8)
    three = ((x & Tnum.const(15, 8)) + Tnum.const(48, 8)) >> 4
    assert (three.v, three.m) == (3, 0)                        # value 3, and no unknown bit left


def test_run_with_the_sanitizers(santa):
    santa.file('bug.c', r'''
        #include <stdio.h>
        #include <string.h>
        int main(int argc, char **argv) { char name[4]; strcpy(name, argv[1]); printf("%s\n", name); return 0; }
        ''')
    assert 'stack-buffer-overflow' in santa('sanitize bug.c abcdefgh', status=1)
    santa('sanitize bug.c abc')


def test_a_square_root_that_is_exact(santa):
    assert 'exact for every q < 2^52' in santa('fpexact isqrt')
    assert 'exact for every N <= 4503599627370495' in santa('fpcert isqrt')      # by cases, in under a millisecond

