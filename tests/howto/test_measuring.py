# AI-assisted (Claude), human review required.
"""How to measure, and how to decide. `santa help measuring` lists the commands. Times differ from run to run, so these tests look at what is said, not at the numbers."""
import re
import shutil
import sys

import pytest

LARGEST = '''
    #include <stdint.h>
    #include <stdio.h>
    __attribute__((noinline)) uint32_t largest(const uint32_t *p, int n) {
        uint32_t m = 0;
        for (int i = 0; i < n; i++)
            if (p[i] > m) m = p[i];
        return m;
    }
    int main(void) {
        static uint32_t a[256];
        for (int i = 0; i < 256; i++) a[i] = (i * 2654435761u) >> 20;
        printf("%u\\n", largest(a, 256));
        return 0;
    }
    '''
HARMONIC = '''
    #include <stdio.h>
    int main(void) { double s = 0; for (int i = 1; i < 60000000; i++) s += 1.0 / i; printf("%f\\n", s); return 0; }
    '''
DOT = '''
    loop:
      ldr s1, [x0], #4
      ldr s2, [x1], #4
      fmadd s0, s1, s2, s0
      subs x2, x2, #1
      b.ne loop
    '''
HISTOGRAM = '''
    #include <stdint.h>
    #include <stddef.h>
    void histogram(const uint8_t *p, size_t n, uint32_t *h) {
        for (size_t i = 0; i < n; i++) h[p[i]]++;
    }
    '''


# --- is it faster?

def test_faster_slower_or_undecided(santa):
    before = '10.1,10.2,10.0,10.3,10.1,10.2,10.1,10.0,10.2,10.1'          # taken in turns with the ones below
    after = '9.1,9.2,9.0,9.3,9.1,9.2,9.1,9.0,9.2,9.1'
    assert 'verdict=ACCEPT' in santa(f'accept --before {before} --after {after}')
    santa.file('before.txt', before.replace(',', '\n'))        # or from files
    santa.file('after.txt', after.replace(',', '\n'))
    assert 'verdict=ACCEPT' in santa('accept --before before.txt --after after.txt')
    assert 'needs 6 pairs' in santa('accept power --gain 0.05 --noise 0.02')


def test_an_interleaved_timing_job(santa):
    out = santa("bench job --variant old='cc -O1 sum.c -o {out}' --variant new='cc -O2 sum.c -o {out}' --run '{exe}' --grep ns --rounds 9")
    assert 'old' in out and 'new' in out                       # a script for the machine that times; `santa bench judge` reads its log
    assert 'cpu=' in santa('bench env')


# --- where does the time go?

# --- what do the instructions do for the answer? (one call of one function, run instruction by instruction)

# --- how fast could it be?

# --- many cores
