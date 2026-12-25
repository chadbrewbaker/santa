"""santa grammar: the instruction models searches use, and their check against the real instructions.

    python3 -m santa grammar list
    python3 -m santa grammar check neon8                # on an AArch64 machine: compile, run, compare
    python3 -m santa grammar check neon8 --emit out.c   # anywhere: write the C to run on the hardware
    python3 -m santa grammar check neon8 --hw out.txt   # compare the output of that C with the model

AGENTS.md: "Every instruction model is checked against the real instruction on all operand pairs (8-bit)
before a search uses it." A search that uses a grammar should name the check's date and machine.
AI-assisted (Claude), human review required.
"""
import argparse
import platform
import sys

from . import neon8

GRAMMARS = {'neon8': neon8}


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa grammar')
    ap.add_argument('cmd', choices=['list', 'check'])
    ap.add_argument('name', nargs='?', default='neon8')
    ap.add_argument('--emit')
    ap.add_argument('--hw')
    a = ap.parse_args(argv)
    if a.cmd == 'list':
        for k, m in GRAMMARS.items():
            sz = m.size()
            print(f'{k}: {sz["instructions"]} instructions, {sz["forms"]} forms: {m.__doc__.splitlines()[0]}')
        return 0
    g = GRAMMARS[a.name]
    if a.emit:
        open(a.emit, 'w').write(g.c_program())
        print(f'wrote {a.emit}: compile with cc -O1 and run on the hardware; then --hw with its output')
        return 0
    if a.hw:
        hw = dict(l.split('\t') for l in open(a.hw).read().split('\n') if l.strip())
        good, bad, note = g.compare(hw)
        where = f'the output in {a.hw}'
    else:
        good, bad, note = g.check()
        where = f'{platform.system()} {platform.machine()}'
    if good is None:
        print(note); return 2
    print(f'{a.name} against {where}: {len(good)} of {len(good) + len(bad)} forms agree with the model')
    for b in bad:
        print(f'  MISMATCH: {b}')
    return 1 if bad else 0
