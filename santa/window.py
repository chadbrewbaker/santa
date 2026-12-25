"""santa window: improve a long AArch64 block one short window at a time (feature 7).

    python3 -m santa window FILE.s                 the whole file, in real AArch64 instructions (santa/a64win.py; --arm with --lines)
    python3 -m santa window FILE.S --lines A:B [--window 3] [--pre COND] [--ops OPS] [--timeout MS]

The block (lines A..B, straight-line data flow that santa lift reads) is cut into windows of up to --window
consecutive instructions. For a window with one register live after it (written in the window and read later
in the block, or the block's last value of that register), the spec is that register's value as a function of
the window's inputs, on the bits the rest of the block can observe (demanded bits, computed with z3: bit i is
demanded when flipping it can change a value the block leaves in a register). The CEGIS engine searches for a
program with fewer instructions over the ops the window uses (plus --ops), on sampled inputs that satisfy
--pre; a candidate is accepted only when z3 proves it equal to the window on the demanded bits for every input
satisfying --pre (all 64-bit values). --pre is a condition on the block's input registers, written once for
both uses (ULT, ULE, UGT, UGE, LShR, And, Or are available), e.g. "ULT(x0, 0x80)".

A block may hold every instruction santa lift reads; a window whose flags are read later is left alone.

What a result means: a local optimum ("no window of W instructions with one live-out has a shorter
replacement in this grammar"), never "optimal". Multi-output windows, flags, memory and x86 are not handled.
With --neon: vector registers, and groups of instructions that need not be consecutive (santa/neonwin.py).
AI-assisted (Claude), human review required.
"""
import argparse
import random
import sys

from . import lift, synth

A64_TO_OPS = {'add': ['add'], 'sub': ['sub'], 'and': ['and'], 'orr': ['or'], 'eor': ['xor'], 'bic': ['andn'],
              'mvn': ['not'], 'neg': ['neg'], 'lsl': ['shli', 'shl'], 'lsr': ['shri', 'shr'], 'asr': ['sari', 'sar'],
              'mul': ['mul'], 'madd': ['mul', 'add'], 'msub': ['mul', 'sub'], 'ubfx': ['shri', 'and'],
              'ubfiz': ['and', 'shli'], 'clz': ['lzcnt'], 'orn': ['or', 'not'], 'eon': ['xor', 'not'], 'ror': ['shri', 'shli', 'or'], 'extr': ['shri', 'shli', 'or'],
              'bfi': ['and', 'shli', 'or'], 'bfxil': ['and', 'shri', 'or'], 'bfc': ['and'], 'mneg': ['mul', 'neg'], 'uxtb': ['and'], 'uxth': ['and'], 'uxtw': ['and'],
              'sxtb': ['shli', 'sari'], 'sxth': ['shli', 'sari'], 'sxtw': ['shli', 'sari'], 'sbfx': ['shli', 'sari'], 'adds': ['add'], 'subs': ['sub'], 'ands': ['and'],
              'umull': ['mul', 'and'], 'umaddl': ['mul', 'and', 'add'], 'mov': [], 'movz': [], 'movk': ['or', 'and']}


def written_regs(m):
    """Registers the lifted block writes (lift keeps read-only registers in regs as themselves)."""
    return [r for r, e in m.regs.items() if e != ('var', r)]


def reads_writes(m_lines):
    """[(line, written register, read registers)] for each instruction (via lift on the line alone)."""
    out = []
    for no, s in m_lines:
        m = _lift([(no, s)])
        written = written_regs(m)
        out.append((no, s, written, list(m.inputs)))
    return out


def _mn(s):
    return s.split()[0].lower()


def reads_flags_first(lines):
    """True when the lines read flags that they did not set, False when they set them first, None when they do neither"""
    for _, s in lines:
        if _mn(s) in lift.FLAG_USE:
            return True
        if _mn(s) in lift.FLAG_SET:
            return False
    return None


def _lift(lines):
    """the lines with their flags; flags set before them are four more inputs"""
    m = lift.Machine(flags=True)
    if reads_flags_first(lines):
        m.flags = ('nzcv', *(lift.V(f'flag_{k}') for k in 'nzcv'))
        m.inputs += [f'flag_{k}' for k in 'nzcv']
    for no, s in lines:
        m.step(no, s)
    return m


def _cond(text, env, ints):
    import re
    import z3
    env = dict(env)
    for n in set(re.findall(r'\bx\d+\b', text)) - set(env):      # registers the window does not read
        env[n] = random.getrandbits(64) if ints else z3.BitVec(n, 64)
    if ints:
        g = {'ULT': lambda a, b: a < b, 'ULE': lambda a, b: a <= b, 'UGT': lambda a, b: a > b,
             'UGE': lambda a, b: a >= b, 'LShR': lambda a, k: a >> k, 'And': lambda *x: all(x), 'Or': lambda *x: any(x)}
    else:
        g = {'ULT': z3.ULT, 'ULE': z3.ULE, 'UGT': z3.UGT, 'UGE': z3.UGE, 'LShR': z3.LShR, 'And': z3.And, 'Or': z3.Or}
    return eval(text, g, dict(env))


def demanded(rest_lines, reg, live):
    """Bits of `reg` that the rest of the block can observe in its final registers."""
    import z3
    if not rest_lines:
        return (1 << 64) - 1 if reg in live else 0
    m = _lift(rest_lines)
    if reg not in m.inputs:
        return 0 if (reg in written_regs(m) or reg not in live) else (1 << 64) - 1
    env = {v: z3.BitVec(v, 64) for v in m.inputs}
    flipped = dict(env)
    care = 0
    finals = [r for r in written_regs(m) if r in live]
    for i in range(64):
        flipped[reg] = env[reg] ^ (1 << i)
        s = z3.Solver()
        s.set('timeout', 5000)
        s.add(z3.Or([lift.to_z3(m.regs[r], env) != lift.to_z3(m.regs[r], flipped) for r in finals] +
                    ([env[reg] != flipped[reg]] if (reg not in written_regs(m) and reg in live) else [])))
        if s.check() != z3.unsat:
            care |= 1 << i
    return care


def logical_imm(c, W=64):
    """True if c is an AArch64 bitmask immediate (a rotated run of ones, replicated by a power-of-two size)."""
    M = (1 << W) - 1
    c &= M
    if c in (0, M):
        return False
    for size in (2, 4, 8, 16, 32, 64):
        e = c & ((1 << size) - 1)
        if any(((c >> (size * i)) & ((1 << size) - 1)) != e for i in range(W // size)):
            continue
        for r in range(size):
            x = ((e >> r) | (e << (size - r))) & ((1 << size) - 1)
            if x and (x & (x + 1)) == 0 and x != (1 << size) - 1:
                return True
    return False


def a64_cost(prog):
    """AArch64 instructions for a synth program: one per op, plus a mov for every constant that cannot be an
    immediate operand there (a constant first operand of sub/andn/shifts, add/sub beyond 12 bits (optionally
    shifted by 12), a logical constant that is not a bitmask immediate, any multiplier)."""
    n = 0
    M = (1 << 64) - 1
    for op, a, b, c in prog:
        n += 1
        if a != -1 and b != -1:
            continue
        if op in synth.SHIFT_IMM or op in ('not', 'neg', 'lzcnt', 'popcnt') or op in ('shl', 'shr', 'sar') and a != -1:
            continue                               # a constant shift amount is part of the instruction, whichever way z3 wrote it
        cc = c & M
        if a == -1 and op in ('sub', 'andn', 'shl', 'shr', 'sar'):
            n += 1
        elif op in ('add', 'sub'):
            neg = (-cc) & M
            if not any(v < 4096 or (v & 0xfff == 0 and v >> 12 < 4096) for v in (cc, neg)):
                n += 1
        elif op in ('and', 'or', 'xor', 'andn'):
            if not logical_imm(cc):
                n += 1
        else:
            n += 1
    return n


def run(path, lo, hi, W=3, pre=None, extra_ops=(), timeout=20000, live=None, log=print):
    import z3
    from . import canary
    if set(extra_ops) & set(synth.TERNARY):
        raise SystemExit(f'santa window rewrites general registers: {", ".join(synth.TERNARY)} are vector instructions')
    lines = [(n, s) for n, s in lift.range_lines(path, lo, hi) if s and not s.endswith(':') and not s.startswith('.')]
    info = reads_writes(lines)
    live_flags = live is None or 'flags' in live
    if live is None:
        live = {r for _, _, w, _ in info for r in w}   # default: every register the block writes is live after it
    rnd = random.Random(1)
    found = []
    tried = 0
    for i in range(len(lines)):
        for j in range(i + 2, min(len(lines), i + W) + 1):
            win, rest = lines[i:j], lines[j:]
            sets = any(_mn(s) in lift.FLAG_SET for _, s in win)
            if reads_flags_first(win) or sets and (after if (after := reads_flags_first(rest)) is not None else live_flags):
                continue                       # the flags would be a second result, or an input the search cannot use
            mw = _lift(win)
            later_reads = set()
            if rest:
                later_reads = set(_lift(rest).inputs)
            outs = [r for r in written_regs(mw) if r in later_reads or (r in live and not any(r in w for _, _, w, _ in info[j:]))]
            if len(outs) != 1:
                continue
            reg = outs[0]
            # every intermediate written in the window must be dead after it, except reg
            care = demanded(rest, reg, live)
            if care == 0:
                continue
            ops = sorted({o for _, s, _, _ in info[i:j] for o in A64_TO_OPS.get(s.split()[0].lower(), [])} | set(extra_ops))
            if not ops:
                continue
            ins = list(mw.inputs)
            expr = mw.regs[reg]
            # sampled domain satisfying --pre
            pts = []
            edge = [0, 1, 0x7f, 0x80, 0xff, 0xffffffff, (1 << 63), (1 << 64) - 1]
            for _ in range(20000):
                if len(pts) >= 400:
                    break
                env = {v: (rnd.choice(edge) if rnd.random() < 0.2 else rnd.getrandbits(rnd.choice((8, 16, 32, 64))))
                       for v in ins}
                if pre is None or _cond(pre, env, True):
                    pts.append(tuple(env[v] for v in ins))
            if not pts:
                continue
            spec = {'inputs': len(ins), 'width': 64, 'care': care, 'names': ins,
                    'py': (lambda e: lambda *x: lift.evaluate(e, dict(zip(ins, x))))(expr),
                    'domain': (lambda p: lambda: iter(p))(pts)}
            tried += 1
            n = j - i
            try:
                prog, proofs = synth.cegis(spec, ops, 64, 1, n - 1, log=lambda *_: None, timeout_ms=timeout)
            except Exception as e:
                log(f'  lines {win[0][0]}-{win[-1][0]}: skipped ({e})')
                continue
            if prog is None:
                continue
            env = {v: z3.BitVec(v, 64) for v in ins}
            vals = [env[v] for v in ins]
            for op, a, b, c in prog:
                x = z3.BitVecVal(c & ((1 << 64) - 1), 64) if a == -1 else vals[a]
                y = z3.BitVecVal(c & ((1 << 64) - 1), 64) if b == -1 else vals[b]
                vals.append(synth.z_op(op, x, y, z3.BitVecVal(c & ((1 << 64) - 1), 64), 64))
            s = canary.Solver()
            s.set('timeout', 60000)
            if pre:
                s.add(_cond(pre, env, False))
            s.add((vals[-1] & care) != (lift.to_z3(expr, env) & care))
            verdict = s.check()
            text = synth.show(prog, len(ins), ins, 64)
            cost = a64_cost(prog)
            if verdict == z3.unsat and cost >= n:
                log(f'  lines {win[0][0]}-{win[-1][0]}: {"; ".join(text)} is shorter in the synth grammar but '
                    f'{cost} AArch64 instruction(s) with its constants materialized: no gain')
                continue
            if verdict == z3.unsat:
                found.append({'lines': (win[0][0], win[-1][0]), 'reg': reg, 'before': [s for _, s in win],
                              'after': text, 'care': care})
                log(f'  lines {win[0][0]}-{win[-1][0]} ({n} instr -> {cost} on AArch64), {reg} on bits {care:#x}: '
                    + '; '.join(text) + '   [proved, z3]')
            else:
                log(f'  lines {win[0][0]}-{win[-1][0]}: candidate {"; ".join(text)} held on the samples but z3 '
                    f'{"refuted it" if verdict == z3.sat else "gave up"}')
    return found, tried


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--arm' in argv or '--neon' not in argv and argv and not any(x.startswith(('--lines', '-h', '--help')) for x in argv):
        from . import a64win
        return a64win.main([x for x in argv if x != '--arm'])
    if '--neon' in argv:
        from . import neonwin
        return neonwin.main([x for x in argv if x != '--neon'])
    ap = argparse.ArgumentParser(prog='santa window')
    ap.add_argument('file')
    ap.add_argument('--lines', required=True, help='A:B')
    ap.add_argument('--window', type=int, default=3)
    ap.add_argument('--pre')
    ap.add_argument('--ops', default='')
    ap.add_argument('--timeout', type=int, default=20000)
    ap.add_argument('--live', help='registers live after the block (default: every register it writes)')
    a = ap.parse_args(argv)
    lo, hi = map(int, a.lines.split(':'))
    found, tried = run(a.file, lo, hi, a.window, a.pre, [o for o in a.ops.split(',') if o], a.timeout,
                       set(a.live.split(',')) if a.live else None)
    print(f'{a.file} lines {lo}-{hi}: {tried} single-output windows of up to {a.window} searched, '
          f'{len(found)} shorter replacement(s) proved' + ('' if found else ' (a local optimum at this window size)'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
