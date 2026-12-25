"""Times every instruction form in a list on this machine, on a fast core and on an efficiency core. Used by `santa timings measure`.

AI-assisted (Claude), human review required. MIT.

A form is assembly with letters for registers: D a result, M a register both read and written, A N B C inputs, E F G more results, P a pointer to
zeroed memory. From each form come:
  rate       208 copies with different result registers and the same inputs, so nothing waits for anything: cycles per instruction (0.25 = four at once)
  from X     every copy reads, as X, the result of the copy before: cycles from X to the result
             if the result lands in another kind of register, one more instruction brings it back ("via"); the number is then the two together
Cycles are times divided by the time of a dependent `add` measured just before and after each run, so the clock's speed drops out.
"""
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
XD = [0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15]
VD = list(range(16))
SRC = {'x': dict(A=19, N=20, B=21, C=22), 'v': dict(A=16, N=17, B=18, C=19)}
REG = re.compile(r'\b([wxvqdshb])([DMEFGANBC])\b')
COPIES = 208


def T(s):
    return [x.strip() for x in s.strip().split('\n') if x.strip() and not x.strip().startswith('//')]


def spread(fmt, names):
    return [fmt.replace('OP', n) for n in names.split()]


FORMS = (
    spread('OP xD,xA,xB', 'add sub and orr eor bic orn eon lsl lsr asr ror mul mneg smulh umulh udiv sdiv adds subs ands bics adc sbc')
    + spread('OP wD,wA,wB', 'add sub and orr eor lsl lsr mul udiv sdiv')
    + spread('OP xD,xA,xB,lsl #3', 'add sub and orr eor bic') + ['add xD,xA,xB,lsl #1', 'add xD,xA,xB,lsl #12', 'add xD,xA,xB,lsr #3', 'add xD,xA,wB,uxtw', 'add xD,xA,wB,sxtw #2', 'eor xD,xA,xB,ror #7', 'add wD,wA,wB,lsl #3']
    + spread('OP xD,xA,#8', 'add sub and orr eor lsl lsr asr ror adds subs ands')
    + spread('OP xD,xA', 'mov mvn neg clz cls rbit rev rev16 rev32')
    + spread('OP wD,wA', 'uxtb uxth sxtb sxth clz rbit rev') + ['sxtw xD,wA', 'ubfx xD,xA,#5,#9', 'sbfx xD,xA,#5,#9', 'ubfiz xD,xA,#5,#9', 'bfi xM,xA,#5,#9', 'bfxil xM,xA,#5,#9', 'extr xD,xA,xB,#9']
    + ['mov xD,#7', 'movk xM,#7,lsl #16', 'adr xD,.', 'nop']
    + spread('OP xD,xA,xB,ne', 'csel csinc csinv csneg') + ['cset xD,ne']
    + spread('OP xD,xA,xB,xC', 'madd msub') + spread('OP xD,wA,wB,xC', 'smaddl umaddl') + spread('OP xD,wA,wB', 'smull umull')
    + ['crc32x wD,wA,xB', 'crc32cx wD,wA,xB', 'crc32b wD,wA,wB', 'cmp xA,xB', 'cmp xA,#3', 'cmn xA,xB', 'tst xA,xB', 'cmp xA,xB,lsl #3', 'fcmp dA,dB', 'fcmp sA,sB', 'xpaci xM']
    # vectors, integer
    + spread('OP vD.16b,vA.16b,vB.16b', 'and orr eor bic orn add sub mul uqadd uqsub sqadd uhadd urhadd uabd sabd umin umax smin smax cmeq cmhi cmhs cmgt cmtst ushl sshl urshl tbl_ zip1 zip2 uzp1 uzp2 trn1 trn2 addp uminp umaxp pmul'.replace('tbl_ ', ''))
    + spread('OP vD.8h,vA.8h,vB.8h', 'add mul sqdmulh sqrdmulh uabd umin addp cmeq zip1')
    + spread('OP vD.4s,vA.4s,vB.4s', 'add sub mul sqdmulh uabd umin smax cmeq cmhi addp ushl zip1 uzp1 trn1')
    + spread('OP vD.2d,vA.2d,vB.2d', 'add sub addp cmeq cmhi ushl zip1 trn1 rax1')
    + spread('OP vD.16b,vA.16b,vB.16b,vC.16b', 'eor3 bcax') + ['xar vD.2d,vA.2d,vB.2d,#5']
    + spread('OP vM.16b,vA.16b,vB.16b', 'bsl bit bif mla mls uaba')
    + spread('OP vM.4s,vA.4s,vB.4s', 'mla mls saba sqrdmlah') + spread('OP vM.4s,vA.16b,vB.16b', 'sdot udot usdot smmla ummla usmmla')
    + ['sdot vM.4s,vA.16b,vB.4b[1]', 'mla vM.4s,vA.4s,vB.s[1]', 'mul vD.4s,vA.4s,vB.s[1]']
    + spread('OP vD.8h,vA.8b,vB.8b', 'umull smull uaddl usubl uabdl pmull') + spread('OP vD.8h,vA.16b,vB.16b', 'umull2 smull2 uaddl2 pmull2')
    + spread('OP vD.4s,vA.4h,vB.4h', 'umull smull') + spread('OP vD.2d,vA.2s,vB.2s', 'umull smull') + ['pmull vD.1q,vA.1d,vB.1d', 'pmull2 vD.1q,vA.2d,vB.2d', 'uaddw vD.8h,vA.8h,vB.8b']
    + spread('OP vM.8h,vA.8b,vB.8b', 'umlal smlal umlsl uabal') + spread('OP vM.4s,vA.4h,vB.4h', 'umlal smlal') + spread('OP vM.4s,vA.8h,vB.8h', 'umlal2 smlal2') + ['umlal vM.2d,vA.2s,vB.2s', 'umlal2 vM.2d,vA.4s,vB.4s']
    + spread('OP vD.16b,vA.16b', 'cnt mvn neg abs rbit rev64 rev16 clz cls') + spread('OP vD.4s,vA.4s', 'neg abs rev64 clz') + ['cmeq vD.16b,vA.16b,#0', 'cmlt vD.16b,vA.16b,#0']
    + spread('OP vD.8h,vA.16b', 'uaddlp saddlp') + ['uaddlp vD.4s,vA.8h', 'uaddlp vD.2d,vA.4s'] + ['uadalp vM.8h,vA.16b', 'uadalp vM.4s,vA.8h', 'uadalp vM.2d,vA.4s', 'sadalp vM.4s,vA.8h']
    + spread('OP bD,vA.16b', 'addv uminv umaxv sminv smaxv') + ['uaddlv hD,vA.16b', 'addv hD,vA.8h', 'addv sD,vA.4s', 'umaxv sD,vA.4s', 'addp dD,vA.2d', 'uaddlv dD,vA.4s']
    + spread('OP vD.16b,vA.16b,#3', 'shl ushr sshr urshr') + spread('OP vD.4s,vA.4s,#3', 'shl ushr sshr') + spread('OP vD.2d,vA.2d,#3', 'shl ushr') + spread('OP vM.16b,vA.16b,#3', 'sli sri usra ssra')
    + ['shrn vD.8b,vA.8h,#4', 'shrn2 vM.16b,vA.8h,#4', 'rshrn vD.8b,vA.8h,#4', 'uqshrn vD.8b,vA.8h,#4', 'xtn vD.8b,vA.8h', 'xtn2 vM.16b,vA.8h', 'xtn vD.2s,vA.2d', 'uqxtn vD.8b,vA.8h', 'sqxtun vD.8b,vA.8h', 'addhn vD.8b,vA.8h,vB.8h',
       'ushll vD.8h,vA.8b,#0', 'sshll vD.8h,vA.8b,#3', 'ushll2 vD.8h,vA.16b,#0', 'ext vD.16b,vA.16b,vB.16b,#5', 'dup vD.16b,vA.b[3]', 'dup vD.4s,vA.s[1]', 'dup vD.2d,vA.d[1]', 'mov vM.b[3],vA.b[1]', 'mov vM.s[1],vA.s[2]', 'mov vM.d[1],vA.d[0]',
       'movi vD.16b,#7', 'movi vD.2d,#0', 'mvni vD.4s,#7', 'bic vM.4s,#7', 'mov vD.16b,vA.16b',
       'tbl vD.16b,{vA.16b},vB.16b', 'tbl vD.16b,{vA.16b,vN.16b},vB.16b', 'tbl vD.16b,{v24.16b,v25.16b,v26.16b},vB.16b', 'tbl vD.16b,{v24.16b,v25.16b,v26.16b,v27.16b},vB.16b', 'tbx vM.16b,{vA.16b},vB.16b', 'tbx vM.16b,{vA.16b,vN.16b},vB.16b']
    + ['aese vM.16b,vA.16b', 'aesd vM.16b,vA.16b', 'aesmc vD.16b,vA.16b', 'aesimc vD.16b,vA.16b', 'sha256h qM,qA,vB.4s', 'sha256h2 qM,qA,vB.4s', 'sha256su0 vM.4s,vA.4s', 'sha256su1 vM.4s,vA.4s,vB.4s', 'sha512h qM,qA,vB.2d', 'sha512h2 qM,qA,vB.2d', 'sha512su0 vM.2d,vA.2d', 'sha512su1 vM.2d,vA.2d,vB.2d', 'sha1c qM,sA,vB.4s', 'sha1h sD,sA']
    # floating point
    + spread('OP dD,dA,dB', 'fadd fsub fmul fnmul fdiv fmax fminnm fabd') + spread('OP sD,sA,sB', 'fadd fmul fdiv fmax') + ['fadd hD,hA,hB', 'fmul hD,hA,hB']
    + spread('OP dD,dA,dB,dC', 'fmadd fmsub fnmadd') + ['fmadd sD,sA,sB,sC', 'fsqrt dD,dA', 'fsqrt sD,sA', 'fabs dD,dA', 'fneg dD,dA', 'fmov dD,dA', 'fmov dD,#1.0', 'fcvt sD,dA', 'fcvt dD,sA', 'fcvt hD,sA', 'frintn dD,dA', 'frintz dD,dA', 'fcsel dD,dA,dB,ne']
    + spread('OP vD.4s,vA.4s,vB.4s', 'fadd fsub fmul fdiv fmax fminnm fabd faddp fcmgt fcmeq frecps frsqrts') + spread('OP vD.2d,vA.2d,vB.2d', 'fadd fsub fmul fdiv fmax faddp fcmgt') + spread('OP vD.8h,vA.8h,vB.8h', 'fadd fmul')
    + spread('OP vM.4s,vA.4s,vB.4s', 'fmla fmls') + ['fmla vM.2d,vA.2d,vB.2d', 'fmla vM.8h,vA.8h,vB.8h', 'fmla vM.4s,vA.4s,vB.s[1]', 'fmul vD.4s,vA.4s,vB.s[1]', 'fcmla vM.4s,vA.4s,vB.4s,#90', 'fmlal vM.4s,vA.4h,vB.4h', 'bfdot vM.4s,vA.8h,vB.8h', 'bfmmla vM.4s,vA.8h,vB.8h']
    + spread('OP vD.4s,vA.4s', 'fsqrt fabs fneg frintn frecpe frsqrte fcvtzs fcvtzu scvtf ucvtf fcvtns') + ['fsqrt vD.2d,vA.2d', 'fcvtzs vD.2d,vA.2d', 'scvtf vD.2d,vA.2d', 'fcvtl vD.2d,vA.2s', 'fcvtn vD.2s,vA.2d', 'fcvtl vD.4s,vA.4h', 'fcvtn vD.4h,vA.4s', 'faddp dD,vA.2d', 'fmaxv sD,vA.4s', 'fmaxnmv sD,vA.4s']
    # between the two register files
    + ['fmov dD,xA', 'fmov xD,dA', 'fmov sD,wA', 'fmov wD,sA', 'umov wD,vA.b[3]', 'umov xD,vA.d[1]', 'smov xD,vA.b[3]', 'mov vM.d[1],xA', 'mov vM.b[3],wA', 'dup vD.16b,wA', 'dup vD.2d,xA', 'scvtf dD,xA', 'scvtf sD,wA', 'ucvtf dD,xA', 'fcvtzs xD,dA', 'fcvtzs wD,sA', 'fcvtns xD,dA', 'fjcvtzs wD,dA']
    # memory: everything hits the first-level cache
    + ['ldr xD,[P]', 'ldr wD,[P]', 'ldrb wD,[P]', 'ldrh wD,[P]', 'ldrsb xD,[P]', 'ldrsw xD,[P]', 'ldr xD,[P,xA]', 'ldr xD,[P,xA,lsl #3]', 'ldr xD,[P,wA,uxtw #3]', 'ldp xD,xE,[P]', 'ldp wD,wE,[P]', 'ldar xD,[P]', 'ldapr xD,[P]',
       'ldr bD,[P]', 'ldr sD,[P]', 'ldr dD,[P]', 'ldr qD,[P]', 'ldr qD,[P,xA]', 'ldp dD,dE,[P]', 'ldp qD,qE,[P]', 'ld1 {vD.16b},[P]', 'ld1 {vD.16b,vE.16b},[P]', 'ld1 {vD.16b,vE.16b,vF.16b,vG.16b},[P]', 'ld1r {vD.16b},[P]', 'ld1 {vM.b}[3],[P]', 'ld1 {vM.s}[1],[P]',
       'ld2 {vD.16b,vE.16b},[P]', 'ld3 {vD.16b,vE.16b,vF.16b},[P]', 'ld4 {vD.16b,vE.16b,vF.16b,vG.16b},[P]', 'ld2 {vD.4s,vE.4s},[P]', 'ld4 {vD.4s,vE.4s,vF.4s,vG.4s},[P]', 'prfm pldl1keep,[P]',
       'str xA,[P]', 'str wA,[P]', 'strb wA,[P]', 'str xA,[P,xI]', 'stp xA,xB,[P]', 'stlr xA,[P]', 'str dA,[P]', 'str qA,[P]', 'stp qA,qB,[P]', 'st1 {vA.16b},[P]', 'st1 {vA.b}[3],[P]', 'st1 {vA.16b,vN.16b},[P]', 'st2 {vA.16b,vN.16b},[P]', 'st2 {vA.4s,vN.4s},[P]', 'st3 {v24.16b,v25.16b,v26.16b},[P]', 'st4 {v24.16b,v25.16b,v26.16b,v27.16b},[P]', 'st4 {v24.4s,v25.4s,v26.4s,v27.4s},[P]'])

# whole bodies, repeated: (name, what the number is, body, copies of the unit in the body)
SPECIAL = [
    # x25 and x26 go round 1,024 cells in random order: a load whose address repeats, or moves by a fixed step, is guessed by the M2 and seems to take 1 cycle
    ('ldr x,[x]', 'from the address', 'ldr x25,[x25]'),
    ('ldr x,[x,#8]', 'from the address', 'ldr x26,[x26,#8]'),
    ('ldr x,[x,x]', 'from the index', 'ldr x29,[x27,x29]'),
    ('ldr x,[x,x,lsl #3]', 'from the index', 'ldr x29,[x30,x29,lsl #3]'),
    ('ldr x,[x,w,uxtw #3]', 'from the index', 'ldr x29,[x30,w29,uxtw #3]'),
    ('ldr q,[x,x] + fmov x,d', 'from the index, both together', 'ldr q1,[x27,x29]\nfmov x29,d1', 2),
    ('ldr x,[x] at one address', 'the same address again and again (the fast cores guess it)', 'ldr x24,[x24]'),
    ('ldr x,[x],#16', 'the pointer after a load that moves it', 'ldr x1,[x10],#16\nldr x1,[x10],#-16'),
    ('ldr q,[x],#16', 'the pointer after a load that moves it', 'ldr q1,[x10],#16\nldr q1,[x10],#-16'),
    ('str q,[x],#16', 'the pointer after a store that moves it', 'str q16,[x10],#16\nstr q16,[x10],#-16'),
    ('ldr d,[x] + fmov x,d', 'from the address, both together', 'ldr d1,[x25]\nfmov x25,d1', 2),
    ('ldr q,[x] + fmov x,d', 'from the address, both together', 'ldr q1,[x25]\nfmov x25,d1', 2),
    ('ld1 {v.16b},[x] + fmov x,d', 'from the address, both together', 'ld1 {v1.16b},[x25]\nfmov x25,d1', 2),
    ('ld1r {v.2d},[x] + fmov x,d', 'from the address, both together', 'ld1r {v1.2d},[x25]\nfmov x25,d1', 2),
    ('ldp q,q,[x] + fmov x,d', 'from the address, both together', 'ldp q1,q2,[x25]\nfmov x25,d1', 2),
    ('ld2 {v.2d,v.2d},[x] + fmov x,d', 'from the address, both together', 'ld2 {v1.2d,v2.2d},[x25]\nfmov x25,d1', 2),
    ('str x + ldr x', 'a store read back, the value to the value, always one address', 'str x1,[x10]\nldr x1,[x10]', 2),
    ('str q + ldr q', 'a store read back, the value to the value, always one address', 'str q1,[x10]\nldr q1,[x10]', 2),
    ('strb + ldr x', 'a byte stored, eight read back, always one address', 'strb w1,[x10,#3]\nldr x1,[x10]', 2),
    ('ldr x + add + str x', 'a counter in memory, always one address: all together', 'ldr x1,[x10]\nadd x1,x1,#1\nstr x1,[x10]', 3),
    ('ldadd', 'one after another at one address, nobody else using it', 'ldadd x19,x1,[x10]'),
    ('ldaddal', 'one after another at one address, nobody else using it', 'ldaddal x19,x1,[x10]'),
    ('swp', 'one after another at one address, nobody else using it', 'swp x19,x1,[x10]'),
    ('cas', 'one after another at one address, nobody else using it', 'cas x9,x9,[x10]'),
    ('casal', 'one after another at one address, nobody else using it', 'casal x9,x9,[x10]'),
    ('ldaxr + stlxr', 'one after another at one address, nobody else using it', 'ldaxr x1,[x10]\nstlxr w2,x1,[x10]', 2),
    ('dmb ish', 'one after another', 'dmb ish'),
    ('dmb ishld', 'one after another', 'dmb ishld'),
    ('isb', 'one after another', 'isb'),
    ('dc zva', 'one after another, one block', 'dc zva,x10'),
    ('b, taken', 'one after another', 'b 1f\n1:'),
    ('cbz, not taken', 'one after another', 'cbz x19,1f\n1:'),
    ('cmp + b.eq, not taken', 'both together, nothing to wait for', 'cmp x19,x9\nb.eq 1f\n1:', 2),
    ('bl + ret', 'both together', 'bl _santa_leaf', 1),
    ('adcs x,x,x', 'the carry, from one to the next', 'adcs x1,x19,x20'),
    ('sbcs x,x,x', 'the carry, from one to the next', 'sbcs x1,x19,x20'),
    ('ccmp x,x,#0,ne', 'the flags, from one to the next', 'ccmp x19,x20,#0,ne'),
    ('fccmp d,d,#0,ne', 'the flags, from one to the next', 'fccmp d16,d17,#0,ne'),
    ('aese + aesmc', 'one AES round: both together', 'aese v1.16b,v16.16b\naesmc v1.16b,v1.16b', 2),
    ('aesd + aesimc', 'one AES round: both together', 'aesd v1.16b,v16.16b\naesimc v1.16b,v1.16b', 2),
    ('eor v,v,v with itself', 'is a zero known at once?', 'eor v1.16b,v1.16b,v1.16b'),
    ('eor x,x,x with itself', 'is a zero known at once?', 'eor x1,x1,x1'),
    ('mov x,x to and fro', 'is a move free?', 'mov x1,x2\nmov x2,x1'),
    ('mov v,v to and fro', 'is a move free?', 'mov v1.16b,v2.16b\nmov v2.16b,v1.16b'),
]
BACK = {('x', 'v'): ('fmov x{s},d{d}', 'fmov x,d'), ('v', 'x'): ('fmov d{s},x{d}', 'fmov d,x')}       # (the input's file, the result's file)
FLAGS_OUT = re.compile(r'^(cmp|cmn|tst|fcmp)\b')
FLAGS_IN = re.compile(r'^(csel|csinc|csinv|csneg|cset|adc|sbc|fcsel)\b')


def name_of(form):
    return re.sub(r'\bx[I]\b', 'x', REG.sub(lambda m: m.group(1), form)).replace('[P', '[x').replace('v24', 'v').replace('v25', 'v').replace('v26', 'v').replace('v27', 'v')


def kind(c):
    return 'x' if c in 'wx' else 'v'


def fill(form, reg):
    s = REG.sub(lambda m: m.group(1) + str(reg[kind(m.group(1)), m.group(2)]), form)
    return s.replace('[P', '[x10').replace('xI', 'x9')


def tests():
    """[(form, what, via, body text, units in the body)]"""
    out = []
    for f in FORMS:
        letters = {}
        for c, l in REG.findall(f):
            letters.setdefault(l, kind(c))
        src = {(k, l): n for k, t in SRC.items() for l, n in t.items()}
        results = [l for l in 'DMEFG' if l in letters]
        # nothing waits for anything
        body, step = [], max(1, len(results))
        step = 4 if step == 3 else step
        for i in range(COPIES):
            reg = dict(src)
            for j, l in enumerate(results):
                pool = VD if letters[l] == 'v' else XD
                reg[letters[l], l] = pool[(i * step % (len(pool) // step * step)) + j]
            body.append(fill(f, reg))
        n = name_of(f)
        out.append((n, 'rate', '', '\n'.join(body), COPIES))
        first = results[0] if results else None
        if FLAGS_OUT.match(f):
            for l in [x for x in 'AB' if x in letters]:
                k = letters[l]
                back = f'csel x5,x{SRC["x"]["C"]},x23,ne' if k == 'x' else 'fcsel d5,d19,d20,ne'
                out.append((n, 'from ' + l, 'csel' if k == 'x' else 'fcsel', '\n'.join([fill(f, {**src, (k, l): 5}), back] * (COPIES // 2)), COPIES // 2))
            continue
        if first is None or '[P,' in f:                                 # an index is timed on random cells, below
            continue
        rk = letters[first]
        base = {**src, (rk, first): 5, **{(letters[l], l): 6 + j for j, l in enumerate(results[1:])}}
        if first == 'M':
            out.append((n, 'from M', '', '\n'.join([fill(f, base)] * COPIES), COPIES))
        for l in [x for x in 'ANBC' if x in letters]:
            k = letters[l]
            if k == rk and 'N' in letters and l in 'AN':          # a table in two registers that must follow each other
                pair = {(k, 'A'): 5, (k, 'N'): 6} if l == 'A' else {(k, 'A'): 4, (k, 'N'): 5}
                out.append((n, 'from ' + l, '', '\n'.join([fill(f, {**base, **pair})] * COPIES), COPIES))
            elif k == rk:
                out.append((n, 'from ' + l, '', '\n'.join([fill(f, {**base, (k, l): 5})] * COPIES), COPIES))
            else:
                b, via = BACK[k, rk]
                out.append((n, 'from ' + l, via, '\n'.join([fill(f, {**base, (k, l): 7}), b.format(s=7, d=5)] * (COPIES // 2)), COPIES // 2))
        if FLAGS_IN.match(f):
            back, via = ('cmp x5,#0', 'cmp') if rk == 'x' else ('fcmp d5,#0.0', 'fcmp')
            out.append((n, 'from flags', via, '\n'.join([fill(f, base), back] * (COPIES // 2)), COPIES // 2))
    for s in SPECIAL:
        reps = 60
        nn = len([x for x in s[2].split('\n') if not x.endswith(':')])
        unit = 1 if len(s) > 3 else nn
        out.append((s[0], s[1], '', '\n'.join([s[2]] * reps), reps * unit))
    return out


def assembly(ts):
    L = ['// Written by santa timings. AI-assisted (Claude), human review required.', '.text']
    L += ['.p2align 6', '.globl _santa_leaf', '_santa_leaf: ret']
    names = []
    allt = [('add', 'clock', '', '\n'.join(['add x1,x1,x19'] * COPIES), COPIES)] + ts
    for i, (f, w, v, body, u) in enumerate(allt):
        L += ['.p2align 6', f'.globl _santa_t{i}', f'_santa_t{i}:',
              'stp x29,x30,[sp,#-160]!\nstp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\nstp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]',
              # x0 the count, x1 the memory: zeros at +4096, a pointer to itself at 0, the ring of cells from +8192
              'mov x28,x0\nmov x24,x1\nadd x25,x1,#8192\nmov x26,x25\nadd x27,x1,#8,lsl #12\nadd x30,x1,#12,lsl #12\nmov x29,#0\nadd x10,x1,#4096\nmov x9,#0',
              '\n'.join(f'mov x{r},#{(r * 37) % 251 + 1}' for r in (0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 19, 20, 21, 22, 23)),
              # an address index must stay zero, whatever it is multiplied by
              *(['mov x19,#0\nmov x5,#0'] if '[x10,' in body and 'x9' not in body else []),
              '\n'.join(f'fmov v{r}.4s,#1.{"0" if r % 2 else "5"}' for r in range(32)), 'cmp x9,#1', '.p2align 5', '2:', body, 'subs x28,x28,#1' if w == 'clock' else 'sub x28,x28,#1', 'cbnz x28,2b',
              'ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\nldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\nldp x29,x30,[sp],#160\nret']
        names.append(i)
    L += ['.p2align 3', '.section __DATA,__const' if platform.system() == 'Darwin' else '.section .data.rel.ro,"aw"', '.p2align 3', '.globl _santa_table', '_santa_table:'] + [f'.quad _santa_t{i}' for i in names]
    L += ['.globl _santa_units', '_santa_units:'] + [f'.quad {t[4]}' for t in allt] + ['.globl _santa_count', '_santa_count:', f'.quad {len(allt)}']
    text = '\n'.join(L) + '\n'
    return text if platform.system() == 'Darwin' else text.replace('_santa_', 'santa_')


def llvm(ts, cpu='apple-m2', mca=None):
    """the model's cycles for the same bodies, or None where it has no answer"""
    mca = mca or shutil.which('llvm-mca') or next((p for p in ('/opt/homebrew/opt/llvm/bin/llvm-mca',) if os.path.exists(p)), None)
    if not mca:
        return None, ''
    out = []
    with tempfile.TemporaryDirectory() as d:
        for f, w, v, body, u in ts:
            b = re.sub(r'(?m)^(b|b\.eq|cbz|bl) .*$|^1:$', '', body)
            if b.strip() != body.strip():
                out.append(None)
                continue
            p = os.path.join(d, 'k.s')
            open(p, 'w').write(body + '\n')
            r = subprocess.run([mca, '-mtriple=arm64-apple-macos', f'-mcpu={cpu}', '-mattr=+v8.6a,+sha3,+aes,+sha2,+crc,+bf16,+i8mm,+fullfp16,+fp16fml,+jsconv,+complxnum,+rcpc,+pauth', '-iterations=20', p], capture_output=True, text=True)
            m = re.search(r'Total Cycles:\s+(\d+)', r.stdout)
            out.append(round(int(m.group(1)) / 20 / u, 2) if m else None)
    v = subprocess.run([mca, '--version'], capture_output=True, text=True).stdout
    return out, (re.search(r'version ([\d.]+)', v) or [0, '?'])[1]


def measure(out=None, with_llvm=True, runs=1, log=print):
    if runs > 1:
        res = middle([measure(None, with_llvm and i == 0, 1, log) for i in range(runs)])
        if out:
            json.dump(res, open(out, 'w'), indent=0)
        return res
    if platform.machine().lower() not in ('arm64', 'aarch64'):
        raise SystemExit('santa timings measure: only on an AArch64 machine; everything else here reads the timings that ship with SANTA')
    ts = tests()
    cc = os.environ.get('CC') or shutil.which('clang') or shutil.which('cc')
    with tempfile.TemporaryDirectory() as d:
        s, e = os.path.join(d, 't.s'), os.path.join(d, 'probe')
        open(s, 'w').write(assembly(ts))
        arch = '-mcpu=apple-m2' if platform.system() == 'Darwin' else '-march=armv8.6-a+sha3+aes+sha2+fp16+fp16fml+bf16+i8mm'
        subprocess.run([cc, '-O2', arch, '-o', e, os.path.join(HERE, 'timings_probe.c'), s, '-lpthread'], check=True)
        r = subprocess.run([e], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f'santa timings measure: the probe stopped with {r.returncode}\n{r.stderr[-2000:]}')
    rows, facts = [], []
    model, ver = llvm(ts) if with_llvm else (None, '')
    for l in r.stdout.split('\n'):
        p = l.split('\t')
        if p[0] == 'T':
            i = int(p[2]) - 1
            if i >= 0:
                f, w, v, _, _ = ts[i]
                rows.append(dict(core=p[1], form=f, what=w, via=v, cycles=float(p[3]), low=float(p[4]), high=float(p[5]), llvm=model[i] if model and p[1] == 'P' else None))
        elif p[0] == 'F':
            facts.append(dict(core=p[1], fact=p[2], value=float(p[3]), unit=p[4]))
    for f in [f for f in facts if f['fact'] == 'cycles on fast cores']:           # which cores did it really run on?
        facts.remove(f)
        log(f'{f["core"]}: {f["value"]:.1%} of the cycles were on fast cores')
        if not (f['value'] > 0.9 if f['core'] == 'P' else 0 <= f['value'] < 0.02):
            log(f'the {f["core"]} timings are dropped: they ran on the wrong cores')
            rows, facts = [r for r in rows if r['core'] != f['core']], [x for x in facts if x['core'] != f['core']]
    res = dict(about='AI-assisted (Claude), human review required. Measured by santa timings measure.', machine=machine_name(), date=time.strftime('%Y-%m-%d'), system=f'{platform.system()} {platform.mac_ver()[0] or platform.release()}', llvm_mca=ver, rows=rows, facts=facts)
    if out:
        json.dump(res, open(out, 'w'), indent=0)
    log(f'{len(rows)} timings, {len(facts)} facts')
    return res


def middle(runs):
    """several measure() results as one: the middle of the runs, with the best and the worst run's as low and high"""
    from statistics import median
    out = dict(runs[0], runs=len(runs))
    for part, names in (('rows', ('core', 'form', 'what')), ('facts', ('core', 'fact'))):
        by = {}
        for r in runs:
            for x in r[part]:
                by.setdefault(tuple(x[n] for n in names), []).append(x)
        v = 'cycles' if part == 'rows' else 'value'
        out[part] = [dict(xs[0], **{v: round(median(x[v] for x in xs), 3)}, **(dict(low=min(x[v] for x in xs), high=max(x[v] for x in xs)) if part == 'rows' else {})) for xs in by.values()]
    return out


def machine_name():
    if platform.system() == 'Darwin':
        return subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip()
    return platform.node()


if __name__ == '__main__':
    measure(sys.argv[1] if len(sys.argv) > 1 else None, runs=int(sys.argv[2]) if len(sys.argv) > 2 else 1)
