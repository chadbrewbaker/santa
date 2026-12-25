# AI-assisted (Claude), human review required. Moved from costkit (costkit/floorgen.py, 2026-12-09);
# santa cost runs it.
"""floorgen: cycle floors of a compiled loop, with a kernel-checked Lean certificate.

    python3 -m santa floorgen loops   DIS --func NAME                 # list the loops of a function
    python3 -m santa floorgen floor   DIS --func NAME --trips N [--loop K] --profile m2|xeon
                                        [--lean OUT.lean --namespace NS] [--check] [--measured-cycles C]
    python3 -m santa floorgen floor   --asm BODY.s --arch a64|x86 --trips N --profile ...
    python3 -m santa floorgen demo                                     # the Advent of Lean Day 3 kernels

DIS is `objdump -d` (GNU or LLVM, AT&T syntax on x86; on macOS `objdump -d -t`) of an object file. A loop is a backward branch:
the body runs from its target to the branch. The innermost loop (the shortest body) is the default.
`--trips` is the number of times the body runs (from a counter, a proof, or a trace: Day 3 proves it
in `sweep_work_input`). Several loops add up: repeat --func/--loop/--trips as `--part F:K:N`.

The floors (the method of Advent of Lean Day 3's Roofline.lean, made automatic):

  resource   every instruction class uses one slot of each machine resource it needs (machines/floor_profiles.json:
             load pipes, SIMD pipes, port 5, issue width, ...). A resource with capacity k per cycle that
             must serve T slots needs at least ceil(T / k) cycles (the bottleneck law, proved once in the
             emitted Lean file and applied per resource by omega).
  recurrence a value carried round the loop (an accumulator, a pointer) through instructions of total
             latency L per iteration forces n iterations to take at least n L cycles. Computed as the
             maximum cycle mean of the carried-register graph (Karp), from measured latencies.

The answer is the largest floor, and which resource or chain gives it. With --measured-cycles the
report shows how far the run is above the floor. With --lean the floors are written as a core-Lean
file (no Mathlib), checked with `lean` when --check finds one.

  taken      the front end follows a bounded number of taken branches per cycle: one on the M2 (a 3-instruction
             loop measured 1.03 cycles per iteration), two on the Xeon for a tight loop's back edge (0.51; jumps
             to new addresses at most 0.86 per cycle). Every iteration takes its back edge (but each entry's
             last: --entries), plus every unconditional jump and call in the body. On the M2 a loop of a few
             instructions takes a cycle per iteration even when issue width would allow eight instructions.
             (experiments/frontend)

On x86 a floor counts only the slots every core must use: a compare with a memory operand loads and does not
store, zeroing idioms (xor %eax,%eax) and register-to-register moves are done at rename, and a fused
compare-and-branch is one operation on a branch port (on AArch64 too).

What a floor here does not cover: the rest of the front end (decode by bytes past the micro-op cache, too many
branches in one fetch block), cache misses beyond L1, branch mispredictions, and anything outside the loop. It is a lower bound for the loop body as scheduled by any core that obeys the
profile's capacities; it is only as good as those capacities (see the profile's sources).
"""
import json, os, re, shutil, subprocess, sys
from fractions import Fraction
from math import gcd
from math import ceil

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILES = os.path.join(HERE, 'machines', 'floor_profiles.json')


def load_profile(name):
    d = json.load(open(PROFILES))['profiles']
    if name not in d:
        raise SystemExit(f'unknown profile {name}; have {", ".join(d)}')
    p = dict(d[name]); p['key'] = name
    return p


# ---------------------------------------------------------------- parsing objdump

INS_RE = re.compile(r'^\s*([0-9a-f]+):\s+(?:(?:[0-9a-f]{2,8}\s)+\s*)?([a-z][\w.]*)\s*(.*?)\s*$')
FUNC_RE = re.compile(r'^([0-9a-f]+)\s+<([^>]+)>:\s*$')


LINE_RE = re.compile(r'^\s*([0-9a-f]+):[ \t]+(.*)$')   # GNU: 'addr:\t...'; LLVM (macOS): 'addr:      \t...'
RAW_RE = re.compile(r'^(?:(?:[0-9a-f]{2} )+\s*|[0-9a-f]{8}\s+)$')


def symbol_names(text):
    """{address: function name} from the SYMBOL TABLE that `objdump -d -t` prints (GNU or LLVM), global first"""
    names, on = {}, False
    for ln in text.splitlines():
        if ln.startswith('SYMBOL TABLE'):
            on = True
            continue
        if on and not ln.strip():
            break
        t = ln.split()
        if on and len(t) >= 3 and re.fullmatch(r'[0-9a-f]+', t[0]) and ' F ' in ln:
            a = int(t[0], 16)
            if ' g ' in ln or a not in names:
                names[a] = t[-1]
    return names


def parse_objdump(text):
    """{function: [(addr, mnemonic, operands)]} from GNU or LLVM objdump -d, with or without raw bytes.
    macOS's objdump labels the first function of an object file `ltmp0` (a section label at the same address);
    with `objdump -d -t` the symbol table gives its name back."""
    funcs, cur = {}, None
    syms = symbol_names(text)
    for ln in text.splitlines():
        m = FUNC_RE.match(ln)
        if m:
            cur = m.group(2)
            if re.fullmatch(r'ltmp\d+', cur) and syms.get(int(m.group(1), 16), cur) != cur:
                cur = syms[int(m.group(1), 16)]
            funcs[cur] = []; continue
        if cur is None:
            continue
        m = LINE_RE.match(ln)
        if not m:
            continue
        fields = m.group(2).split('\t')
        if len(fields) > 1 and RAW_RE.match(fields[0]):
            fields = fields[1:]
        rest = ' '.join(f.strip() for f in fields).strip()
        if not rest or RAW_RE.match(rest + ' '):
            continue                                    # a continuation line of raw bytes
        p = rest.split(None, 1)
        mn, ops = p[0], (p[1] if len(p) > 1 else '')
        ops = re.sub(r'\s*<[^>]*>', '', ops)
        ops = re.sub(r'\s*(//|;).*$', '', ops)
        if not ops.startswith('$'):
            ops = re.sub(r'\s+#(?!-?\d|0x).*$', '', ops)  # objdump comments, not immediates
        funcs[cur].append((int(m.group(1), 16), mn, ops.strip()))
    return funcs


def parse_asm(text):
    out, a = [], 0
    for ln in text.splitlines():
        ln = re.sub(r'(//|;|#(?!\d|0x)).*$', '', ln).strip()
        ln = re.sub(r'^[\w.$]+:\s*', '', ln)            # a label before the instruction on the same line
        if not ln or ln.endswith(':') or ln.startswith('.'):
            continue
        p = ln.split(None, 1)
        out.append((a, p[0], p[1] if len(p) > 1 else '')); a += 4
    return out


BRANCH_A64 = re.compile(r'^(b|b\..+|cbn?z|tbn?z)$')
BRANCH_X86 = re.compile(r'^j[a-z]+$')


def find_loops(ins, arch):
    """Backward branches: (start index, end index inclusive), innermost first."""
    addr = {a: i for i, (a, _, _) in enumerate(ins)}
    br = BRANCH_A64 if arch == 'a64' else BRANCH_X86
    loops = []
    for i, (a, mn, ops) in enumerate(ins):
        if br.match(mn):
            m = re.search(r'(?:^|[\s,])(?:0x)?([0-9a-f]+)\s*$', ops)
            if m:
                t = int(m.group(1), 16)
                if t <= a and t in addr:
                    loops.append((addr[t], i))
    loops.sort(key=lambda l: l[1] - l[0])
    return loops


# ---------------------------------------------------------------- classification

def _vreg_a64(op):
    # GNU syntax 'v0.16b', Apple syntax (macOS llvm-objdump: 'uadalp.8h v1, v2') bare 'v1', scalar views q/d/b/h/s
    return bool(re.match(r'^(v\d+(\.|$)|q\d+$|d\d+$|b\d+$|h\d+$|s\d+$)', op))


def classify_a64(mn, ops):
    """(resources, latency class, slots per resource)."""
    o = [x.strip() for x in split_ops(ops)]
    vec = any(_vreg_a64(x) for x in o)
    if mn in ('ldr', 'ldur', 'ldrb', 'ldrh', 'ldrsw', 'ldrsb', 'ldrsh', 'ldar', 'ldxr', 'ldaxr'):
        return {'load': 1}, ('vload' if vec else 'load')
    if mn in ('ldp', 'ldnp', 'ldpsw'):                                     # a pair is one access, unless it is 32 bytes (measured: santa timings ldp stp)
        return {'load': 2 if re.match(r'q\d', o[0]) else 1}, ('vload' if vec else 'load')
    if mn.startswith('ld1') or mn.startswith('ld2') or mn.startswith('ld3') or mn.startswith('ld4'):
        n = len(re.findall(r'v\d+', o[0])) if o else 1
        return {'load': max(1, n), 'simd': 0}, 'vload'
    if mn in ('str', 'stur', 'strb', 'strh', 'stp', 'stnp', 'stlr', 'stxr') or mn.startswith('st1'):
        n = len(re.findall(r'v\d+', o[0])) if mn.startswith('st1') and o else 1
        return {'store': 2 if mn in ('stp', 'stnp') and re.match(r'q\d', o[0]) else max(1, n)}, 'store'
    if BRANCH_A64.match(mn) or mn in ('br', 'blr', 'ret', 'bl'):
        return {'branch': 1}, 'branch'
    if vec:
        base = mn.split('.')[0]
        if base in ('mov', 'movi') and (len(o) == 2 and re.fullmatch(r'v\d+\.16b', o[0]) and re.fullmatch(r'v\d+\.16b', o[1]) or re.fullmatch(r'#?(0x)?0+', o[-1])):
            return {}, 'simd'                                             # renamed away, up to 8 a cycle (measured)
        # FMLA/FMLS are not in the three-source pool: neonchains measured 4.0 FMLA per cycle on the M2 with 16
        # chains (roof-to-proof machines/m2-ultra/neonchains_linux_vm.txt), above simd3's cap of 3, so counting
        # them there gave a floor that was not a bound (2026-12-15)
        if base in ('bsl', 'bit', 'bif', 'eor3', 'bcax', 'mla', 'mls', 'sdot', 'udot'):
            res = {'simd': 1, 'simd3': 1}
        else:
            res = {'simd': 1}
        if base in ('uadalp', 'sadalp', 'addv', 'uaddlv', 'saddlv', 'umaxv', 'uminv', 'uaddlp', 'saddlp'):
            lat = 'addv' if base.endswith('v') else ('simd_acc' if 'adalp' in base else 'simd')
        elif base in ('mul', 'umull', 'umull2', 'smull', 'pmull', 'pmull2', 'mla', 'mls', 'sqdmulh', 'umlal', 'smlal'):
            lat = 'simd_mul'
        elif base.startswith('f'):
            lat = 'fma' if base in ('fmla', 'fmls', 'fmadd') else 'fp'
        else:
            lat = 'simd3' if 'simd3' in res else 'simd'
        return res, lat
    if mn in ('mul', 'smulh', 'umulh', 'umull', 'smull', 'mneg', 'umnegl', 'smnegl'):
        return {'mul': 1}, 'mul'
    if mn in ('madd', 'msub', 'smaddl', 'umaddl', 'smsubl', 'umsubl'):
        return {'mul': 1, 'mul3': 1}, 'madd'
    if mn in ('udiv', 'sdiv'):
        return {'div': 1}, 'div'
    if mn == 'nop' or mn in ('mov', 'movz', 'movn') and len(o) == 2 and re.match(r'^([xw]\d|[xw]zr|#|\d|0x)', o[1]):
        return {}, 'alu'                                                  # renamed away, up to 8 a cycle (measured)
    shifted = len(o) >= 4 and re.match(r'^(lsl|lsr|asr|ror|[us]xt[bhwx]\s*#?[1-9])', o[3] or '')
    if shifted or mn in ('csel', 'csinc', 'csinv', 'csneg', 'adc', 'sbc', 'adcs', 'sbcs', 'ccmp', 'ccmn'):
        return {'alu': 1, 'alu2': 1}, 'alu2' if shifted else 'alu'
    return {'alu': 1}, 'alu'


def split_ops(ops):
    out, depth, cur = [], 0, ''
    for ch in ops:
        if ch in '[({':
            depth += 1
        elif ch in '])}':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur); cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return [x.strip() for x in out]


X86_P5 = re.compile(r'^v?p(opcnt[bwdq]|sadbw|alignr|permb|permw|permt2b|clmulqdq|compress[bwdq]|expand[bwdq])|^vpclmul|^vpermb')
X86_SHUF = re.compile(r'^v?p(shufb|shufd|shufhw|shuflw|unpck|s[lr][la][wdq]|s[lr]lv[dq]|srav|sllvq|srlvq|srlq|sllq|srld|slld|srldq|slldq)|^vgf2p8|^v?pmovmskb|^vpbroadcast|^vperm[dq]')
X86_P1 = re.compile(r'^(imul|mul|popcnt|lzcnt|tzcnt|pext|pdep|bsf|bsr|crc32)')
X86_VEC_LOAD = re.compile(r'^v?(movdq[au]\d*|movup[sd]|movap[sd]|movd|movq|vbroadcast)')


def classify_x86(mn, ops):
    o = split_ops(ops)
    mem_src = any('(' in x for x in o[:-1]) if o else False
    mem_dst = bool(o) and '(' in o[-1]
    regs = ' '.join(o)
    z = '%zmm' in regs
    vec = bool(re.search(r'%[xyz]mm', regs))
    res, lat = {}, 'alu'
    m = re.sub(r'[lqwb]$', '', mn) if not vec and mn not in ('shl', 'sal', 'shr', 'sar') else mn
    if mn.startswith('j') or mn in ('call', 'ret'):
        return {'branch': 1, 'issue': 1}, 'branch'
    if X86_VEC_LOAD.match(mn) and mem_src and not mem_dst:
        res = {'load': 2 if False else 1}
        if z:
            res['load512'] = 1
        return res, 'vload'
    if mem_dst and (X86_VEC_LOAD.match(mn) or mn.startswith('mov')):
        return {'store': 1}, 'store'
    if mn.startswith('mov') and not vec and mem_src:
        return {'load': 1}, 'load'
    if mn.startswith('mov') and not vec and not mem_src and not mem_dst:
        # a register-to-register move may be eliminated at rename: for a floor it takes only its issue slot
        return ({'alu': 1} if o and o[0].startswith('$') else {}), 'alu'
    if len(o) >= 2 and len(set(o)) == 1 and re.match(r'^v?(p?xor|xorp[sd]|sub|psub[bwdq])', mn):
        return {}, 'alu'             # a zeroing idiom (xor %eax,%eax): done at rename, no execution port
    if vec:
        if X86_P5.match(mn):
            res = {'p5': 1, 'vec': 1, 'alu': 1}; lat = 'p5'
        elif X86_SHUF.match(mn):
            res = {'shuf': 1, 'vec': 1, 'alu': 1}; lat = 'gf' if mn.startswith('vgf2p8') else 'shuf'
        elif re.match(r'^vpmullq', mn):
            res = {'vec': 1, 'alu': 1}; lat = 'mullq'
        elif re.match(r'^v?(add|sub|mul|div|min|max|cmp)[sp][sd]', mn):
            res = {'vec': 1, 'alu': 1}; lat = 'fp'
        elif re.match(r'^vfn?m(add|sub)', mn):
            res = {'vec': 1, 'alu': 1}; lat = 'fma'
        else:
            res = {'vec': 1, 'alu': 1}; lat = 'vec'
        if z:
            res['vec512'] = 1
    elif X86_P1.match(m):
        res = {'p1': 1, 'alu': 1}; lat = 'p1' if not m.startswith('imul') else 'mul'
    elif m == 'lea' and o and o[0].count(',') >= 2:
        res = {'alu': 1}; lat = 'lea3'
    elif m in ('nop', 'endbr64'):
        res = {}
    else:
        res = {'alu': 1}
    if mem_src:
        res['load'] = res.get('load', 0) + 1
        if z:
            res['load512'] = 1
    if mem_dst and m in ('cmp', 'test', 'bt'):
        res['load'] = res.get('load', 0) + 1     # compares read their memory operand and write only flags
    elif mem_dst:
        res['store'] = res.get('store', 0) + 1
        res['load'] = res.get('load', 0) + 1
    return res, lat


# ---------------------------------------------------------------- registers (for recurrences)

def regs_a64(op):
    out = []
    for r in re.findall(r'\b([vqdbhs]\d+|[xw]\d+|sp)\b', op):
        if r == 'sp':
            out.append('sp')
        elif r[0] in 'xw':
            out.append('x' + r[1:])
        else:
            out.append('v' + r[1:])
    return out


X86_GPR64 = {'eax': 'rax', 'ebx': 'rbx', 'ecx': 'rcx', 'edx': 'rdx', 'esi': 'rsi', 'edi': 'rdi', 'ebp': 'rbp', 'esp': 'rsp'}


def regs_x86(op):
    out = []
    for r in re.findall(r'%([a-z0-9]+)', op):
        m = re.match(r'^[xyz]mm(\d+)$', r)
        if m:
            out.append('v' + m.group(1)); continue
        m = re.match(r'^r(\d+)[dwb]?$', r)
        if m:
            out.append('r' + m.group(1)); continue
        out.append(X86_GPR64.get(r, r))
    return out


A64_RMW = re.compile(r'^(bsl|bit|bif|uadalp|sadalp|fmla|fmls|mla|mls|sdot|udot|usdot|sudot|umlal|smlal|umlsl|smlsl|fmlal|fcmla|sqrdml[as]h|[us]mmla|usmmla|bfdot|bfmmla|[us]abal?|[us]r?sra|sli|sri|tbx|'
                     r'(sq|uq|r|sqr|uqr|sqx?t?)?(xtn|shrn|xtun|shrun|addhn|subhn)2|aes[ed]|sha(1[cmp]|1su|256|512)|bfi|bfxil|bfm|movk|ins|mov\.?[a-z]*\[)')
X86_RMW_VEX = re.compile(r'^(vpternlog|vfn?m(add|sub)\d{3}|vpdpb|vpdpw|vpshld|vpshrd|vpermt2|vpermi2)')


def defs_uses(arch, mn, ops):
    o = split_ops(ops)
    if arch == 'a64':
        if not o:
            return [], []
        if mn in ('cmp', 'cmn', 'tst', 'ccmp', 'ccmn', 'fcmp'):
            return ['nzcv'], [r for x in o for r in regs_a64(x)] + (['nzcv'] if mn.startswith('cc') else [])
        if mn.startswith('b.') or mn in ('cset', 'csetm'):
            return (regs_a64(o[0]) if mn.startswith('cset') else []), ['nzcv']
        if mn.startswith('st') or BRANCH_A64.match(mn) or mn in ('ret', 'br'):
            return [], [r for x in o for r in regs_a64(x)]
        if mn in ('ldp', 'ldnp'):
            d = regs_a64(o[0]) + regs_a64(o[1]); u = [r for x in o[2:] for r in regs_a64(x)]
            wb = '!' in ops or len(o) > 3
            return d + (u[:1] if wb else []), u
        if mn.startswith('ld'):
            d = regs_a64(o[0]); u = [r for x in o[1:] for r in regs_a64(x)]
            wb = '!' in ops or (len(o) > 2 and not o[2].startswith('['))
            return d + (u[:1] if wb else []), u
        d = regs_a64(o[0])
        u = [r for x in o[1:] for r in regs_a64(x)]
        if A64_RMW.match(mn) or (mn in ('movk',)):
            u = d + u
        if mn in ('csel', 'csinc', 'csinv', 'csneg', 'cneg', 'cinc', 'cinv', 'adc', 'sbc', 'adcs', 'sbcs'):
            u = u + ['nzcv']
        if mn in ('subs', 'adds', 'ands', 'bics', 'negs', 'adcs', 'sbcs'):
            d = d + ['nzcv']
        return d, u
    # x86 AT&T: destination last
    if not o:
        return [], []
    if mn.startswith('cmp') or mn.startswith('test') or mn.startswith('j') or mn in ('ret', 'call', 'push'):
        return [], [r for x in o for r in regs_x86(x)]
    last = o[-1]
    if '(' in last:                                             # store or RMW to memory
        return [], [r for x in o for r in regs_x86(x)]
    d = regs_x86(last)
    u = [r for x in o[:-1] for r in regs_x86(x)]
    vex3 = mn.startswith('v') and len(o) >= 3
    pure2 = re.match(r'^(mov|lea|vmov|popcnt|lzcnt|tzcnt|vpopcnt|vpbroadcast|kmov|knot|kshift|vpcompress|vpexpand|'
                     r'vpmov|vplzcnt|vpconflict|vpabs|blsr|blsi|blsmsk|bsf|bsr|cvt|vcvt|vextract|vpermq|vpshufd|vpshufh|vpshufl)', mn)
    merge = '{%k' in ops and '{z}' not in ops            # merge-masking reads the old destination
    if (not vex3 and not pure2 and len(o) >= 2) or X86_RMW_VEX.match(mn) or merge:
        u = d + u
    if mn.startswith('xor') and len(o) == 2 and o[0] == o[1]:       # zeroing idiom: no dependence
        u = []
    return d, u


# ---------------------------------------------------------------- the floors

def taken_branches(ins, arch):
    """branches taken in every iteration: the back edge (taken on every iteration but each entry's last), every
    unconditional jump in the body, and a call and its return for each call"""
    n = 1
    for _, mn, _ in ins[:-1]:
        if arch == 'a64':
            n += {'b': 1, 'br': 1, 'bl': 2, 'blr': 2}.get(mn, 0)
        else:
            n += 1 if mn in ('jmp', 'jmpq') else 2 if mn in ('call', 'callq') else 0
    return n


def slots_total(tot, k, trips, entries=1):
    """slots of resource k over `trips` iterations; the back edge is not taken when the loop exits, once per entry"""
    if trips is None:
        raise SystemExit('santa cost: --trips N: how many times does the loop go round?')
    return tot[k] * trips - (entries if k == 'taken' else 0)


def body_profile(ins, arch, prof):
    """Per-iteration resource slots, issue count, and the instruction rows."""
    rows, tot = [], {}
    cls = classify_a64 if arch == 'a64' else classify_x86
    n = len(ins)
    fused = 0
    for i, (a, mn, ops) in enumerate(ins):
        res, lat = cls(mn, ops)
        res = {k: v for k, v in res.items() if k != 'issue' and v}
        # compare + conditional branch fuse into one issue slot on both cores
        if i + 1 < n and ((arch == 'a64' and mn in ('cmp', 'cmn', 'tst', 'subs', 'adds') and ins[i + 1][1].startswith('b.')) or
                          (arch == 'x86' and (mn.startswith('cmp') or mn.startswith('test') or mn in ('add', 'sub', 'inc', 'dec', 'and'))
                           and BRANCH_X86.match(ins[i + 1][1]))):
            fused += 1
            res.pop('alu', None)      # the fused pair is one operation on a branch unit (counted with the branch)
        for k, v in res.items():
            tot[k] = tot.get(k, 0) + v
        rows.append(dict(addr=a, mn=mn, ops=ops, res=res, lat=prof['latency'].get(lat, 1), latclass=lat))
    tot['issue'] = n - fused
    tot['taken'] = taken_branches(ins, arch)
    unknown = [k for k in tot if k not in prof['resources']]
    for k in unknown:
        del tot[k]
    return rows, tot, fused


def recurrence(rows, arch, cert=False):
    """Maximum cycle mean (cycles per iteration) of the loop-carried dependence graph, and the cycle.

    Nodes are registers live into the iteration. An edge r -> s of weight w means the value of s at the
    end of an iteration depends on r at its start through instructions of total latency w (longest path).
    """
    first_def = {}
    for i, r in enumerate(rows):
        d, u = defs_uses(arch, r['mn'], r['ops'])
        r['defs'], r['uses'] = d, u
    # longest-path arrival time of each register's latest value, from each carried start register
    carried = sorted({u for r in rows for u in r['uses']} & {d for r in rows for d in r['defs']})
    edges = {}
    for start in carried:
        t = {start: 0}                      # time at which the current value of a reg is available, relative to start
        for r in rows:
            src = [t[u] for u in r['uses'] if u in t]
            if src:
                avail = max(src) + r['lat']
                wb = arch == 'a64' and r['mn'].startswith('ld') and r['uses'] and r['uses'][0] in r['defs']
                for d in r['defs']:
                    # a load's base-register writeback is an address add (1 cycle), not the load
                    t[d] = (max(src) + 1) if (wb and d == r['uses'][0]) else avail
            else:
                for d in r['defs']:
                    t.pop(d, None)
        for s in carried:
            if s in t and not (s == start and t[s] == 0 and not any(start in r['defs'] for r in rows)):
                if any(s in r['defs'] for r in rows):
                    edges[(start, s)] = t[s]
    nodes = carried
    if not nodes:
        return (Fraction(0), [], None) if cert else (Fraction(0), [])
    c = max_cycle_mean(nodes, edges)
    if c is None:
        return (Fraction(0), [], None) if cert else (Fraction(0), [])
    return (c['lam'], c['cycle'], c) if cert else (c['lam'], c['cycle'])


def max_cycle_mean(nodes, edges):
    """The largest W / k over cycles of the carried graph (edges {(a, b): w}, each edge one iteration), by cycle
    improvement: at ratio p/q run Bellman-Ford with integer weights q w - p; a positive cycle raises the ratio to its
    own mean; when none is left, the distances are potentials pi with q w - p <= pi[b] - pi[a] on every edge, which
    bound every cycle by p/q (Santa.Cert.cycle_bound), and the cycle attains it. Of the cycles that attain it, one
    with fewest edges. Polynomial (the old code enumerated simple cycles). None if the graph has no cycle.
    AI-assisted (Claude), human review required."""
    idx = {v: i for i, v in enumerate(nodes)}
    E = [(idx[a], idx[b], w) for (a, b), w in edges.items()]
    n = len(nodes)
    p, q = -1, 1                            # below any mean: every cycle is positive at the start
    while True:
        dist, pred, last = [0] * n, [None] * n, None
        for _ in range(n):
            last = None
            for a, b, w in E:
                if dist[a] + q * w - p > dist[b]:
                    dist[b], pred[b], last = dist[a] + q * w - p, a, b
            if last is None:
                break
        if last is None:
            break
        v = last
        for _ in range(n):                  # n steps back along pred lands on the positive cycle
            v = pred[v]
        cyc, u = [v], pred[v]
        while u != v:
            cyc.append(u)
            u = pred[u]
        cyc.reverse()
        W = sum(edges[(nodes[cyc[i]], nodes[cyc[(i + 1) % len(cyc)]])] for i in range(len(cyc)))
        k = len(cyc)
        assert Fraction(W, k) > Fraction(p, q)
        g = gcd(W, k)
        p, q = W // g, k // g
    if p < 0:
        return None
    tight = {}
    for a, b, w in E:
        if dist[a] + q * w - p == dist[b]:
            tight.setdefault(a, []).append(b)
    best = None
    for st in range(n):                     # the shortest cycle of tight edges through each node, by BFS
        prev, frontier, found = {st: None}, [st], None
        while frontier and found is None:
            nxt = []
            for a in frontier:
                for b in tight.get(a, []):
                    if b == st:
                        found = a
                        break
                    if b not in prev:
                        prev[b] = a
                        nxt.append(b)
                if found is not None:
                    break
            frontier = nxt
        if found is not None:
            path = [found]
            while path[-1] != st:
                path.append(prev[path[-1]])
            path.reverse()
            if best is None or len(path) < len(best):
                best = path
    cycle = [nodes[i] for i in best]
    return {'lam': Fraction(p, q), 'p': p, 'q': q, 'cycle': cycle, 'nodes': list(nodes), 'edges': dict(edges),
            'pi': dict(zip(nodes, dist)),
            'latency': sum(edges[(cycle[i], cycle[(i + 1) % len(cycle)])] for i in range(len(cycle)))}


def floors(rows, tot, prof, trips, chain_trips=None, reinit=None, entries=1):
    """Resource floors, and the recurrence. The recurrence is a floor on the loop only for a chain that
    really runs through `chain_trips` iterations: a register set afresh before each entry of the loop
    (an accumulator per tree) starts a new chain, and an out-of-order core overlaps independent chains.
    Without --chain-trips the recurrence is reported, not used as a floor."""
    out = []
    for k, slots in sorted(tot.items()):
        cap = prof['resources'][k]['cap']
        T = slots_total(tot, k, trips, entries)
        f = dict(kind='resource', name=k, per_iter=slots, total=T, cap=cap, floor=-(-T // cap),
                 measured_rate=prof['resources'][k].get('measured'))
        if k == 'taken':
            f['entries'] = entries
            f['hyp'] = f'{slots} * {trips} - {entries}'
        out.append(f)
    lam, cyc, mcm = recurrence(rows, prof['arch'], cert=True)
    rec = None
    if lam > 0:
        # a cycle of k registers with total latency W spans k iterations: n iterations need floor(n / k) * W
        k = len(cyc); W = int(lam * k)
        n = chain_trips if chain_trips is not None else trips
        rec = dict(kind='recurrence', name='->'.join(cyc), per_iter=float(lam), latency=W, span=k, chain_trips=n,
                   total=(n // k) * W, cap=None, floor=(n // k) * W, binding=chain_trips is not None,
                   reinit=[x for x in (reinit or []) if x[0] in cyc], cert=mcm)
        if chain_trips is not None:
            out.append(rec)
    out.sort(key=lambda f: -f['floor'])
    return out, rec


def reinits(func_ins, body, arch):
    """Instructions outside the loop body that write a register without reading it: (reg, addr, text)."""
    inside = {a for a, _, _ in body}
    out = []
    for a, mn, ops in func_ins:
        if a in inside:
            continue
        d, u = defs_uses(arch, mn, ops)
        for r in d:
            if r not in u:
                out.append((r, a, f'{mn} {ops}'))
    return out


def estimate(rows, tot, prof, trips):
    """Not a bound: the slots divided by the MEASURED rates (what portprobe saw), the larger of that and the recurrence."""
    e = 0
    for k, slots in tot.items():
        m = prof['resources'][k].get('measured')
        if m:
            e = max(e, slots * trips / m)
    return e


# ---------------------------------------------------------------- Lean

def lean_ident(s):
    return re.sub(r'[^A-Za-z0-9_]', '_', s)


def emit_lean(parts, prof, ns, title):
    """parts: list of dicts(name, trips, tot, floors). Core Lean, no imports."""
    R = prof['resources']
    used = sorted({k for p in parts for k in p['tot']})
    L = []
    L.append('/-')
    L.append(f'{title}')
    L.append('Generated by `python3 -m santa floorgen`. AI-assisted (Claude), human review required.')
    L.append('')
    L.append(f'Machine: {prof["name"]}. Per cycle, at most:')
    for k in used:
        L.append(f'* {k} {R[k]["cap"]}: {R[k]["source"]}')
    L.append('')
    for p in parts:
        L.append(f'Loop `{p["name"]}`: {p["trips"]} iterations; per iteration ' +
                 ', '.join(f'{v} {k}' for k, v in sorted(p['tot'].items())) + '.')
        for f in p['floors']:
            if f['kind'] == 'resource':
                L.append(f'  * {f["name"]}: {f["total"]} slots / {f["cap"]} per cycle: at least {f["floor"]} cycles')
            else:
                L.append(f'  * recurrence {f["name"]}: latency {f["latency"]} per {f["span"]} iteration(s): at least {f["floor"]} cycles')
    L.append('-/')
    L.append('')
    L.append(f'namespace {ns}')
    L.append('')
    L.append('/-- The bottleneck law: steps doing at most `k` units each do at most `k * steps` units. -/')
    L.append('theorem bottleneck : ∀ (xs : List Nat) (k : Nat), (∀ x ∈ xs, x ≤ k) → xs.sum ≤ k * xs.length')
    L.append('  | [], _, _ => by simp')
    L.append('  | x :: xs, k, h => by')
    L.append('    have := bottleneck xs k (fun y hy => h y (by simp [hy]))')
    L.append('    have := h x (by simp)')
    L.append('    simp only [List.sum_cons, List.length_cons]')
    L.append('    rw [Nat.mul_succ]')
    L.append('    omega')
    L.append('')
    L.append('/-- What one cycle of the core can do: slots used of each resource. -/')
    L.append('structure Cycle where')
    for k in used:
        L.append(f'  {k} : Nat')
    L.append('')
    L.append('def Cycle.ok (c : Cycle) : Prop := ' + ' ∧ '.join(f'c.{k} ≤ {R[k]["cap"]}' for k in used))
    L.append('')
    for k in used:
        cap = R[k]['cap']
        L.append(f'theorem bound_{k} (s : List Cycle) (h : ∀ c ∈ s, c.ok) : (s.map (·.{k})).sum ≤ {cap} * s.length := by')
        L.append(f'  have := bottleneck (s.map (·.{k})) {cap} (fun x hx => by')
        L.append(f'    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hx')
        L.append(f'    have := h c hc')
        L.append(f'    unfold Cycle.ok at this')
        L.append(f'    omega)')
        L.append(f'  simpa using this')
        L.append('')
    L.append('/-- A chain of dependent steps, each starting at least `L` cycles after the one before. -/')
    L.append('theorem chain (t : Nat → Nat) (L : Nat) (h : ∀ i, t i + L ≤ t (i + 1)) : ∀ n, t 0 + n * L ≤ t n')
    L.append('  | 0 => by simp')
    L.append('  | n + 1 => by')
    L.append('    have := chain t L h n')
    L.append('    have := h n')
    L.append('    rw [Nat.succ_mul]')
    L.append('    omega')
    L.append('')
    for p in parts:
        pn = lean_ident(p['name'])
        names = []
        for f in p['floors']:
            if f['kind'] == 'resource':
                k = f['name']; tn = f'{pn}_{k}'
                L.append(f'/-- `{p["name"]}`: {f["per_iter"]} {k} slots in each of {p["trips"]} iterations. -/')
                L.append(f'theorem {tn} (s : List Cycle) (hok : ∀ c ∈ s, c.ok)')
                L.append(f'    (h : {f.get("hyp", str(f["per_iter"]) + " * " + str(p["trips"]))} ≤ (s.map (·.{k})).sum) : {f["floor"]} ≤ s.length := by')
                L.append(f'  have := bound_{k} s hok')
                L.append(f'  omega')
                L.append('')
                names.append(tn)
            else:
                if f.get('cert'):
                    L.extend(recurrence_cert_lean(f['cert'], pn, p['name']))
                tn = f'{pn}_recurrence'
                W, k = f['latency'], f['span']
                L.append(f'/-- `{p["name"]}`: the carried chain {f["name"]} has latency {W} per {k} iteration(s); a chain of')
                L.append(f'{p["trips"] // k} links needs {f["floor"]} cycles from its first value to its last. -/')
                L.append(f'theorem {tn} (t : Nat → Nat) (h : ∀ i, t i + {W} ≤ t (i + 1)) :')
                L.append(f'    t 0 + {f["floor"]} ≤ t {p["trips"] // k} := by')
                L.append(f'  have := chain t {W} h {p["trips"] // k}')
                L.append(f'  omega')
                L.append('')
                names.append(tn)
        top = p['floors'][0]
        if top['kind'] == 'resource':
            L.append(f'/-- The floor of `{p["name"]}`: {top["floor"]} cycles, set by {top["name"]}. -/')
            L.append(f'theorem {pn}_floor (s : List Cycle) (hok : ∀ c ∈ s, c.ok)')
            L.append(f'    (h : {top.get("hyp", str(top["per_iter"]) + " * " + str(p["trips"]))} ≤ (s.map (·.{top["name"]})).sum) : {top["floor"]} ≤ s.length :=')
            L.append(f'  {pn}_{top["name"]} s hok h')
        else:
            L.append(f'/-- The floor of `{p["name"]}`: {top["floor"]} cycles, set by the carried chain {top["name"]}. -/')
            L.append(f'theorem {pn}_floor (t : Nat → Nat) (h : ∀ i, t i + {top["latency"]} ≤ t (i + 1)) :')
            L.append(f'    t 0 + {top["floor"]} ≤ t {p["trips"] // top["span"]} := {pn}_recurrence t h')
        L.append('')
        if p.get('dual'):
            from . import floorx
            L.extend(floorx.dual_lean(p['dual'], pn))
    if len(parts) > 1:
        # several loops run one after another on the same resource: the slots add
        for k in used:
            tot = sum(slots_total(p['tot'], k, p['trips'], p.get('entries', 1)) for p in parts if k in p['tot'])
            fl = -(-tot // R[k]['cap'])
            L.append(f'theorem all_{k} (s : List Cycle) (hok : ∀ c ∈ s, c.ok) (h : {tot} ≤ (s.map (·.{k})).sum) : {fl} ≤ s.length := by')
            L.append(f'  have := bound_{k} s hok')
            L.append(f'  omega')
            L.append('')
    L.append(f'end {ns}')
    if any(f.get('cert') for p in parts for f in p['floors'] if f['kind'] == 'recurrence'):
        i = next(j for j, x in enumerate(L) if x.startswith('namespace '))
        L[i + 1:i + 1] = ['', '/-! Recurrence floors: the lemmas of lean/Santa/Cert.lean (P5.3), copied. -/'] + cert_lemmas() + ['']
    return '\n'.join(L) + '\n'


def cert_lemmas():
    """The recurrence-floor lemmas of lean/Santa/Cert.lean, copied into a generated file (floorgen's Lean files
    stand alone, core Lean, no imports): one source for the proof."""
    from .paths import NO_CLONE, in_checkout
    src = in_checkout('lean', 'Santa', 'Cert.lean')
    if not src:
        raise SystemExit('floorgen --lean: ' + NO_CLONE)
    text = open(src).read()
    a = text.index('structure Edge where')
    b = text.index('/-! ## Instances')
    return text[a:b].rstrip().split('\n')


def recurrence_cert_lean(c, pn, name):
    """Lean lines: the carried graph, potentials, and the two theorems (no cycle slower, this one attains it)"""
    ix = {v: i for i, v in enumerate(c['nodes'])}
    edges = [(ix[a], ix[b], w) for (a, b), w in sorted(c['edges'].items(), key=lambda x: (ix[x[0][0]], ix[x[0][1]]))]
    cyc = c['cycle']
    cl = [(ix[cyc[i]], ix[cyc[(i + 1) % len(cyc)]], c['edges'][(cyc[i], cyc[(i + 1) % len(cyc)])]) for i in range(len(cyc))]
    lit = lambda es: '[' + ', '.join(f'⟨{a}, {b}, {w}⟩' for a, b, w in es) + ']'
    p, q = c['p'], c['q']
    regs = ', '.join(f'{i} = {v}' for v, i in ix.items())
    return [
        f'/-- `{name}`: the loop-carried dependence graph (registers {regs}); an edge a → b of latency w: the value',
        f'of b after an iteration needs a from its start through w cycles. -/',
        f'def {pn}_deps : List Edge := {lit(edges)}',
        f'/-- potentials: q w - p ≤ π b - π a on every edge, with p / q = {p}/{q} -/',
        f'def {pn}_pot : Nat → Int := fun i => {[c["pi"][v] for v in c["nodes"]]}.getD i 0',
        '',
        f'/-- No carried cycle of `{name}` takes more than {p}/{q} cycles per iteration. -/',
        f'theorem {pn}_no_slower : ∀ es u, (∀ e ∈ es, e ∈ {pn}_deps) → walk u es u → {q} * latency es ≤ {p} * es.length :=',
        f'  fun es u hin hw => cycle_bound {p} {q} {pn}_pot {pn}_deps (by decide) es u hin hw',
        '',
        f'/-- ... and the chain {"->".join(cyc)} attains it: latency {c["latency"]} over {len(cyc)} iteration(s). -/',
        f'theorem {pn}_binding : walk {cl[0][0]} {lit(cl)} {cl[0][0]} ∧ (∀ e ∈ ({lit(cl)} : List Edge), e ∈ {pn}_deps) ∧',
        f'    latency {lit(cl)} = {c["latency"]} ∧ ({lit(cl)} : List Edge).length = {len(cyc)} := by decide',
        '']


def find_lean():
    for c in (os.environ.get('LEAN'), shutil.which('lean'), os.path.expanduser('~/.elan/bin/lean'),
              '/home/claude/leandist/lean-4.30.0-linux/bin/lean'):
        if c and os.path.exists(c):
            return c
    return None


def check_lean(path):
    lean = find_lean()
    if not lean:
        return None, 'no lean found (set LEAN=...)'
    r = subprocess.run([lean, path], capture_output=True, text=True, timeout=600)
    return r.returncode == 0, (r.stdout + r.stderr).strip()[-2000:]


# ---------------------------------------------------------------- CLI

def select(funcs, func, k, arch, contains=None):
    if func not in funcs and '_' + func in funcs:
        func = '_' + func                                  # Mach-O symbol names carry a leading underscore
    if func not in funcs:
        hidden = [f for f in funcs if re.fullmatch(r'ltmp\d+', f)]
        if hidden:                                          # the function asked for may be the one behind ltmp0
            raise SystemExit(f'function {func} not found, and {hidden[0]} hides a function name (macOS objdump): '
                             f'disassemble with `objdump -d -t` so the symbol table names it')
        cands = [f for f in funcs if func in f]
        if len(cands) != 1:
            raise SystemExit(f'function {func} not found' + (f'; candidates {cands[:8]}' if cands else ''))
        func = cands[0]
    ins = funcs[func]
    loops = [l for l in find_loops(ins, arch) if l[1] > l[0]]          # a branch to itself is a trap, not a loop
    if contains:
        loops = [l for l in loops if any(m.split('.')[0] == contains for _, m, _ in ins[l[0]:l[1] + 1])]
    if not loops:
        raise SystemExit(f'no backward branch in {func}' + (f' around a {contains}' if contains else ''))
    s, e = loops[k]
    return func, ins[s:e + 1], loops


def guess_arch(text):
    return 'x86' if re.search(r'%[re]?[a-z0-9]+|\bx86-64\b|elf64-x86', text) else 'a64'


def analyse(ins, prof, trips, name, chain_trips=None, func_ins=None, entries=1):
    rows, tot, fused = body_profile(ins, prof['arch'], prof)
    ri = reinits(func_ins, ins, prof['arch']) if func_ins else None
    fl, rec = floors(rows, tot, prof, trips, chain_trips, ri, entries)
    est = estimate(rows, tot, prof, trips)
    if rec and rec['binding']:
        est = max(est, rec['floor'])
    return dict(name=name, trips=trips, tot=tot, fused=fused, rows=rows, floors=fl, recurrence=rec, estimate=est,
                entries=entries)


def report(p, prof, measured=None):
    print(f'loop {p["name"]}: {len(p["rows"])} instructions ({p["fused"]} compare-branch fused), {p["trips"]} iterations, {prof["name"]}')
    for r in p['rows']:
        res = ' '.join(f'{k}' + (f'x{v}' if v > 1 else '') for k, v in r['res'].items())
        print(f'    {r["mn"]:10s} {r["ops"][:38]:38s} {res:28s} lat {r["lat"]}')
    print('  floors (cycles):')
    for f in p['floors']:
        if f['kind'] == 'resource':
            print(f'    {f["name"]:9s} {f["per_iter"]:>3} / iteration, {f["total"]:>10} slots at {f["cap"]}/cycle  >= {f["floor"]:>10}'
                  + (f'   (measured rate {f["measured_rate"]})' if f['measured_rate'] else '')
                  + (f'   ({f["entries"]} entr{"y" if f["entries"] == 1 else "ies"} of the loop: --entries)' if f['name'] == 'taken' else ''))
        else:
            print(f'    chain {f["name"]}: latency {f["latency"]} per {f["span"]} iteration(s)          >= {f["floor"]:>10}')
    rec = p.get('recurrence')
    if rec and not rec['binding']:
        print(f'    chain {rec["name"]}: latency {rec["latency"]} per {rec["span"]} iteration(s): NOT a floor of the loop by itself;')
        if rec['reinit']:
            r = rec['reinit'][0]
            print(f'      {r[0]} is set afresh at {r[1]:x} ({r[2]}): each entry starts a new chain, and independent chains overlap.')
        print(f'      If one chain ran through all {p["trips"]} iterations it would need {p["trips"] // rec["span"] * rec["latency"]} cycles'
              f' (give --chain-trips N for the longest real chain).')
    top = p['floors'][0]
    print(f'  floor {top["floor"]} cycles, set by {top["name"] if top["kind"] == "resource" else "the carried chain " + top["name"]}')
    print(f'  estimate at the measured rates (not a bound): {p["estimate"]:.0f} cycles')
    if measured:
        print(f'  measured {measured} cycles: {measured / top["floor"]:.2f} x the floor')


def report_combined(parts, prof, measured=None):
    """Loops that run one after another share the machine: per resource the slots add, so the floor of the
    whole is max over resources of ceil(total slots / capacity), which is at least each loop's own floor and
    can be more than any one of them (it is not their sum: that would not be a bound)."""
    R = prof['resources']
    keys = sorted({k for p in parts for k in p['tot']})
    rows = []
    for k in keys:
        tot = sum(slots_total(p['tot'], k, p['trips'], p.get('entries', 1)) for p in parts if k in p['tot'])
        rows.append((-(-tot // R[k]['cap']), k, tot))
    rows.sort(reverse=True)
    print(f'all {len(parts)} loops together ({", ".join(p["name"] + " x" + str(p["trips"]) for p in parts)}):')
    for fl, k, tot in rows:
        print(f'    {k:9s} {tot:>10} slots at {R[k]["cap"]}/cycle  >= {fl:>10}')
    chains = sum(p['floors'][0]['floor'] for p in parts if p['floors'][0]['kind'] != 'resource')
    top = max(rows[0][0], chains)
    print(f'  floor {top} cycles, set by {rows[0][1] if rows[0][0] >= chains else "the carried chains"}'
          f' (the loops alone: {", ".join(str(p["floors"][0]["floor"]) for p in parts)})')
    if measured:
        print(f'  measured {measured} cycles: {measured / top:.2f} x the floor')
    return top


def demo(argv):
    """Advent of Lean Day 3, v3 sweep: the NEON inner loop as Apple clang/gcc emit it, trips proved in Lean."""
    a64 = '''
    ldr  q0, [x8, x0]
    add  x4, x4, #0xc0
    ldr  q6, [x5, x0]
    ldr  q1, [x6, x0]
    ldr  q5, [x9, x0]
    add  x0, x0, #0x60
    ldur q4, [x4, #-192]
    ldur q7, [x4, #-96]
    and  v0.16b, v0.16b, v6.16b
    and  v1.16b, v1.16b, v5.16b
    and  v0.16b, v0.16b, v4.16b
    and  v1.16b, v1.16b, v7.16b
    cnt  v0.16b, v0.16b
    cnt  v1.16b, v1.16b
    add  v0.16b, v0.16b, v1.16b
    uadalp v2.8h, v0.16b
    cmp  x0, x7
    b.ne 0
'''
    prof = load_profile('m2')
    p = analyse(parse_asm(a64), prof, 34758, 'day03_v3_neon')
    report(p, prof, measured=None)
    return p


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='santa floorgen')
    ap.add_argument('cmd', choices=['loops', 'floor', 'demo', 'profiles', 'ceiling', 'inflight', 'branchless'])
    ap.add_argument('dis', nargs='?')
    ap.add_argument('--func')
    ap.add_argument('--loop', type=int, default=0, help='K-th loop, innermost (shortest) first')
    ap.add_argument('--contains', help='only loops containing this mnemonic (e.g. uadalp, vpopcntq)')
    ap.add_argument('--trips', type=int)
    ap.add_argument('--part', action='append', default=[], help='FUNC:LOOP:TRIPS, repeatable')
    ap.add_argument('--asm')
    ap.add_argument('--arch')
    ap.add_argument('--profile', default='m2')
    ap.add_argument('--lean')
    ap.add_argument('--namespace', default='Floor')
    ap.add_argument('--title', default='Cycle floors of a compiled loop.')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--measured-cycles', type=float)
    ap.add_argument('--chain-trips', type=int, help='length of the longest unbroken carried chain (makes the recurrence a floor)')
    ap.add_argument('--entries', type=int, default=1, help='times the loop is entered (its back edge is not taken on each '
                    'entry\'s last iteration; the taken-branch floor subtracts them)')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--bound', action='append', default=[], help='ceiling: HEADER=N, a loop header (hex address) runs at most N times per entry')
    ap.add_argument('--call-cost', action='append', default=[], help='ceiling: NAME=CYCLES, the worst cost of a call')
    ap.add_argument('--mispredict', type=float, default=0.5, help='branch row: share of data-dependent branches mispredicted (default 0.5)')
    a = ap.parse_args(argv)
    if a.cmd in ('ceiling', 'branchless'):
        return main_x(a)
    if a.cmd == 'demo':
        demo(argv); return 0
    if a.cmd == 'profiles':
        for k, p in json.load(open(PROFILES))['profiles'].items():
            print(f'{k}: {p["name"]}')
            for r, v in p['resources'].items():
                print(f'    {r:8s} cap {v["cap"]:>2}  measured {v.get("measured")}')
        return 0
    prof = load_profile(a.profile)
    parts = []
    if a.asm:
        ins = parse_asm(open(a.asm).read())
        if a.arch and a.arch != prof['arch']:
            raise SystemExit('profile and --arch disagree')
        parts.append(analyse(ins, prof, a.trips, os.path.splitext(os.path.basename(a.asm))[0], a.chain_trips, entries=a.entries))
    else:
        text = open(a.dis).read()
        funcs = parse_objdump(text)
        if a.cmd == 'loops':
            arch = a.arch or guess_arch(text)
            fn, _, loops = select(funcs, a.func, 0, arch, a.contains)
            ins = funcs[fn]
            for i, (s, e) in enumerate(loops):
                print(f'loop {i}: {ins[s][0]:x}..{ins[e][0]:x}, {e - s + 1} instructions')
            return 0
        specs = [(a.func, a.loop, a.trips)] if a.func else []
        for ps in a.part:
            f, k, t = ps.rsplit(':', 2); specs.append((f, int(k), int(t)))
        for f, k, t in specs:
            fn, ins, _ = select(funcs, f, k, prof['arch'], a.contains)
            parts.append(analyse(ins, prof, t, f'{fn}_loop{k}' if k else fn, a.chain_trips, funcs[fn], a.entries))
    from . import floorx
    if a.cmd == 'inflight':
        for p in parts:
            print(f'loop {p["name"]}: in-flight check ({prof["name"]})')
            print('\n'.join(floorx.inflight_report(p['rows'], p['tot'], prof)[0]) or '    no carried accumulator chains')
        return 0
    for p in parts:
        p['dual'] = floorx.dual(p['tot'], prof, p['trips'], p.get('entries', 1))
        p['branch_row'] = floorx.branch_row(p['rows'], prof, p['trips'], a.mispredict)
        if a.json:
            print(json.dumps({k: v for k, v in p.items() if k != 'rows'}, default=str))
        else:
            report(p, prof, None if len(parts) > 1 else a.measured_cycles)
            d = p['dual']
            print(f'  dual certificate: y = ({", ".join(f"{k} {w}/{d[chr(68)]}" for k, w in zip(d["keys"], d["w"]) if w)}, others 0); '
                  f'y . cap = {sum(w * c for w, c in zip(d["w"], d["cap"]))}/{d["D"]} <= 1, y . T = {sum(w * t for w, t in zip(d["w"], d["T"]))}/{d["D"]} -> floor {d["floor"]}')
            lines, _ = floorx.inflight_report(p['rows'], p['tot'], prof)
            if lines:
                print('  in flight (p pipes x latency L chains for full rate):')
                print('\n'.join(lines))
            ml = floorx.memchain_report(p['rows'], p['tot'], prof, p['trips'])
            if ml:
                print('  chains through memory (not a floor: they bind only on repeated addresses):')
                print('\n'.join(ml))
            ul = floorx.unfuse_report(p['rows'], prof, p['trips'])
            if ul:
                print('  unfuse the multiply-add on the chain:')
                print('\n'.join(ul))
            b = p['branch_row']
            if b['count']:
                print(f'  branch row (NOT a floor): {b["count"]} data-dependent branch(es) x {p["trips"]} trips x {b["rate"]} mispredicted'
                      f' x {b["penalty"]} cycles = {b["cycles"]:.0f} cycles ({b["source"]})')
                for r in b['branches']:
                    print(f'    {r["addr"]:x}: {r["mn"]} {r["ops"]}   (santa floorgen branchless proposes a select form)')
    if len(parts) > 1 and not a.json:
        report_combined(parts, prof, a.measured_cycles)
    if a.lean:
        src = emit_lean(parts, prof, a.namespace, a.title)
        open(a.lean, 'w').write(src)
        print(f'wrote {a.lean}')
        if a.check:
            ok, msg = check_lean(a.lean)
            print('lean: ' + ('ok' if ok else ('not run: ' + msg if ok is None else 'FAILED\n' + msg)))
            if ok is False:
                return 1
    return 0


def main_x(a):
    from . import floorx
    text = open(a.dis).read() if a.dis else None
    if a.cmd == 'branchless':
        funcs = parse_objdump(text)
        fn = a.func if a.func in funcs else next((f for f in funcs if a.func and a.func in f), None)
        if not fn:
            raise SystemExit(f'function {a.func} not found')
        cands = floorx.branchless(funcs[fn])
        if not cands:
            print(f'{fn}: no hammock or diamond of data-flow instructions to make branchless')
        for c in cands:
            print(f'{fn} at {c["at"]:x}: {c["kind"]} on {c["cond"]}, registers {", ".join(c["written"])}: {c["verdict"]}')
            print('  original:'); print('\n'.join('    ' + l for l in c['original']))
            print('  branchless:'); print('\n'.join('    ' + l for l in c['candidate']))
        return 0 if all(c['verdict'] != 'FAILED' for c in cands) else 1
    prof = load_profile(a.profile)
    if prof.get('model') != 'inorder':
        print(f'profile {a.profile} is not an in-order profile: Theorem 5.3 needs a worst cost per instruction, which an '
              f'out-of-order core does not have (see the book, Chapter 5). Use --profile inorder, or measure the worst input '
              f'(santa worst).')
        return 2
    if a.asm:
        ins = parse_asm(open(a.asm).read()); name = os.path.splitext(os.path.basename(a.asm))[0]
    else:
        funcs = parse_objdump(text)
        name = a.func if a.func in funcs else next((f for f in funcs if a.func in f), None)
        if not name:
            raise SystemExit(f'function {a.func} not found')
        ins = funcs[name]
    bounds = {}
    for b in a.bound:
        h, n = b.split('='); bounds[int(h, 16)] = int(n)
    cc = {}
    for c in a.call_cost:
        k, v = c.split('='); cc[k] = int(v)
    floorx.CALL_NAMES.update(floorx.call_names(text))
    res = floorx.ceiling(ins, prof, bounds, cc, a.trips)
    print(f'ceiling of {name} on {prof["name"]}')
    print(f'  costs: {prof.get("cost_source", "")}')
    for i, (s_, d, kind) in enumerate(res['edges']):
        a0 = ins[res['blocks'][s_][0]][0]
        dd = 'exit' if d == 'exit' else f'{ins[res["blocks"][d][0]][0]:x}'
        print(f'    edge {a0:x} -> {dd:5s} {kind:5s} cost {res["ecost"][i]:>4}  worst count {res["counts"][i]}')
    for l in res['loops']:
        print(f'  loop at {l["addr"]:x}: at most {l["bound"]} trips per entry, worst trip {res["per_trip"][l["addr"]]} cycles')
    print(f'  ceiling: at most {res["U"]} cycles (Theorem 5.3 over the worst path, by IPET)')
    if a.lean:
        open(a.lean, 'w').write(floorx.ceiling_lean(res, a.namespace, a.title, prof))
        print(f'wrote {a.lean}')
        if a.check:
            ok, msg = check_lean(a.lean)
            print('lean: ' + ('ok' if ok else ('not run: ' + msg if ok is None else 'FAILED\n' + msg)))
            if ok is False:
                return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
