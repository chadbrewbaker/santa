"""santa wasm profile / cpuprof / engine / gap: profiling WebAssembly.  AI-assisted (Claude), human review required.

    santa wasm profile MODULE [ARGS...] [--values] [--memory] [--json OUT] [--dir D] [--top N]
        counters in the module (wasm2wat, rewrite, wat2wasm), one run in wasmtime, the counters read back:
        * blocks: a counter at every basic block; each function's instructions executed (count x length,
          deterministic: no timing noise), loops (entries, iterations, mean trips)
        * branches: br_if / if taken and not taken, select's condition: the near-50/50 hot branches are the
          branchless-rewrite candidates
        * --values: the range of each i32/i64 parameter at function entry, of br_table indices and of each
          loop's trip count (min / max per entry): proposed preconditions for santa wasm prove, domains for synth
        * --memory: every load and store through a helper: per site its count, address span, how often the
          stride repeats, and misses in a direct-mapped 32 KB / 64 B (L1-like) and 256 KB (L2-like) cache model
          (a second memory holds the tables: wasmtime runs it with multi-memory)
    santa wasm cpuprof MODULE [ARGS...] [--top N]
        V8's sampling profiler (node --cpu-prof): self time per function, by its C name
    santa wasm engine MODULE [--func NAME] [--top N]
        what wasmtime (Cranelift) compiles: machine instructions per function against wasm instructions, the
        disassembly of one function (--func)
    santa wasm gap MODULE NATIVE [ARGS...] [--top N]
        where the wasm build loses: per function, its share of wasm instructions executed (profile) and of
        V8 samples, against its share of native instructions (valgrind callgrind on the NATIVE binary built
        from the same source): a function whose wasm share is well above its native share is where to look
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

from . import wasm as W

STRUCT = ('block', 'loop', 'if', 'else', 'end')
ENDS_BLOCK = ('block', 'loop', 'if', 'else', 'end', 'br', 'br_if', 'br_table', 'return', 'unreachable')
LOAD = re.compile(r'^(i32|i64|f32|f64|v128)\.load(8|16|32|64)?(_[su]|_splat|_zero|8x8_[su]|16x4_[su]|32x2_[su])?$')
STORE = re.compile(r'^(i32|i64|f32|f64|v128)\.store(8|16|32|64)?$')
WIDTH_OF = {'i32': 4, 'i64': 8, 'f32': 4, 'f64': 8, 'v128': 16}


def blocks_of(body):
    """basic blocks of a function body: [(first index, length)], a new block after each structural or branch
    instruction (so every branch target starts one)"""
    out, start = [], 0
    for i, (_, s_) in enumerate(body):
        if s_.split()[0] in ENDS_BLOCK:
            out.append((start, i + 1 - start))
            start = i + 1
    if start < len(body):
        out.append((start, len(body) - start))
    return out


class Plan:
    """what to count, and where each counter's code goes"""

    def __init__(self, text, values=False, memory=False):
        self.funcs, self.lines = W.parse_wat(text)
        self.text = text
        self.n_glob = len(re.findall(r'^\s*\(global ', text, re.M)) + \
            len(re.findall(r'^\s*\(import [^\n]*\(global', text, re.M))
        self.n_imp = len(re.findall(r'^\s*\(import "[^"]*" "[^"]*" \(func', text, re.M))
        self.globals = []                         # (name, type, init)
        self.before, self.after = {}, {}          # line -> [code lines]
        self.extra_locals = {}                    # function start line -> [types]
        self.counters = []                        # dicts describing what each global means
        self.sites = []                           # memory sites
        self.values, self.memory = values, memory

    def glob(self, ty='i64', init=0):
        self.globals.append((ty, init))
        return self.n_glob + len(self.globals) - 1

    def inc(self, g):
        return [f'global.get {g}', 'i64.const 1', 'i64.add', f'global.set {g}']

    def build(self):
        for fi, f in enumerate(self.funcs):
            if not f.body:
                continue
            self.function(fi, f)
        return self.render()

    def local(self, f, ty, role=''):
        """a new local of type ty for this function, one per (role, type): the address and the stored value of
        an i32 store must not share one"""
        lst = self.extra_locals.setdefault(f.start, [])
        if (role, ty) not in lst:
            lst.append((role, ty))
        return len(f.types) + lst.index((role, ty))

    def function(self, fi, f):
        body = f.body
        bl = blocks_of(body)
        bindex = {}
        for k, (st, ln) in enumerate(bl):
            g = self.glob()
            n = body[st][0]
            self.before.setdefault(n, []).extend(self.inc(g))
            c = {'kind': 'block', 'g': g, 'func': f.name, 'first': st, 'len': ln,
                 'wasm_line': n + 1}
            self.counters.append(c)
            bindex[st] = len(self.counters) - 1
        f._blocks = [bindex[st] for st, _ in bl]
        if self.values:                             # parameter ranges at entry
            first = body[0][0]
            for p, ty in enumerate(f.params):
                if ty not in ('i32', 'i64'):
                    continue
                code = []
                for what, cmp in (('min_u', 'lt_u'), ('max_u', 'gt_u'), ('min_s', 'lt_s'), ('max_s', 'gt_s')):
                    init = {'min_u': -1, 'max_u': 0, 'min_s': (1 << (32 if ty == 'i32' else 64) - 1) - 1,
                            'max_s': -(1 << (32 if ty == 'i32' else 64) - 1)}[what]
                    g = self.glob(ty, init)
                    code += [f'local.get {p}', f'global.get {g}', f'local.get {p}', f'global.get {g}',
                             f'{ty}.{cmp}', 'select', f'global.set {g}']
                    self.counters.append({'kind': 'param', 'g': g, 'func': f.name, 'param': p, 'what': what,
                                          'type': ty})
                self.before.setdefault(first, [])[0:0] = code
        for i, (n, s_) in enumerate(body):
            op = s_.split()[0]
            if op == 'select' and len(s_.split()) == 1:
                t = self.local(f, 'i32', 'sel')
                g = self.glob()
                self.before.setdefault(n, []).append(f'local.tee {t}')
                self.after.setdefault(n, [])[0:0] = [f'global.get {g}', f'local.get {t}', 'i32.const 0', 'i32.ne',
                                                     'i64.extend_i32_u', 'i64.add', f'global.set {g}']
                self.counters.append({'kind': 'select', 'g': g, 'func': f.name, 'at': i, 'wasm_line': n + 1})
            if self.values and op in ('local.set', 'local.tee') and s_.split()[1].isdigit():
                k = int(s_.split()[1])
                ty = f.types[k] if k < len(f.types) else None
                if ty in ('i32', 'i64'):                      # the range of values this local gets here
                    code, rec = [], {'kind': 'local', 'func': f.name, 'at': i, 'local': k, 'type': ty,
                                     'wasm_line': n + 1}
                    for what, cmp in (('min', 'lt_u'), ('max', 'gt_u')):
                        g = self.glob(ty, -1 if what == 'min' else 0)
                        code += [f'local.get {k}', f'global.get {g}', f'local.get {k}', f'global.get {g}',
                                 f'{ty}.{cmp}', 'select', f'global.set {g}']
                        rec[what] = g
                    self.after.setdefault(n, []).extend(code)
                    self.counters.append(rec)
            if self.values and op == 'br_table':
                t = self.local(f, 'i32', 'tab')
                code = [f'local.tee {t}']
                rec = {'kind': 'brtable', 'func': f.name, 'wasm_line': n + 1}
                for what, cmp in (('min', 'lt_u'), ('max', 'gt_u')):
                    g = self.glob('i32', -1 if what == 'min' else 0)
                    code += [f'local.get {t}', f'global.get {g}', f'local.get {t}', f'global.get {g}',
                             f'i32.{cmp}', 'select', f'global.set {g}']
                    rec[what] = g
                self.before.setdefault(n, []).extend(code)
                self.counters.append(rec)
            if op == 'loop' and self.values:
                cur, mn, mx = self.glob(), self.glob('i64', -1), self.glob()
                # before the loop: fold the previous run's trip count into min / max, then reset
                # before the loop, branch-free: mn = (cur && cur < mn) ? cur : mn; mx = max(mx, cur); cur = 0
                code = [f'global.get {cur}', f'global.get {mn}',
                        f'global.get {cur}', f'global.get {mn}', 'i64.lt_u', f'global.get {cur}', 'i64.const 0',
                        'i64.ne', 'i32.and', 'select', f'global.set {mn}',
                        f'global.get {cur}', f'global.get {mx}', f'global.get {cur}', f'global.get {mx}', 'i64.gt_u',
                        'select', f'global.set {mx}', 'i64.const 0', f'global.set {cur}']
                self.before.setdefault(n, [])[0:0] = code
                if i + 1 < len(body):
                    self.before.setdefault(body[i + 1][0], [])[0:0] = self.inc(cur)
                self.counters.append({'kind': 'trips', 'func': f.name, 'cur': cur, 'min': mn, 'max': mx,
                                      'wasm_line': n + 1})
            if self.memory:
                m = LOAD.match(op)
                st = STORE.match(op)
                if m or st:
                    off = int(dict(x.split('=') for x in s_.split()[1:] if '=' in x).get('offset', '0'), 0)
                    width = int(m.group(2) or 0) // 8 if m and m.group(2) and m.group(2).isdigit() else \
                        (int(st.group(2)) // 8 if st and st.group(2) else WIDTH_OF[(m or st).group(1)])
                    site = len(self.sites)
                    self.sites.append({'func': f.name, 'op': s_, 'wasm_line': n + 1, 'width': width,
                                       'store': bool(st)})
                    a = self.local(f, 'i32', 'addr')
                    if m:
                        self.before.setdefault(n, []).extend(
                            [f'local.tee {a}', f'i32.const {off}', 'i32.add', f'i32.const {site}',
                             'call $__santa_mem', f'local.get {a}'])
                    else:
                        v = self.local(f, st.group(1), 'val')
                        self.before.setdefault(n, []).extend(
                            [f'local.set {v}', f'local.tee {a}', f'i32.const {off}', 'i32.add',
                             f'i32.const {site}', 'call $__santa_mem', f'local.get {a}', f'local.get {v}'])

    def render(self):
        out = []
        for i, line in enumerate(self.lines):
            ind = re.match(r'^\s*', line).group(0)
            if i in self.before:
                out += [ind + x for x in self.before[i]]
            if i in self.after:
                # the function's last instruction carries its closing paren(s): the code goes before them
                core = re.sub(r'"(?:[^"\\]|\\.)*"', '', line.split(';;')[0])
                extra = core.count(')') - core.count('(')
                if extra > 0:
                    stripped = line.rstrip()
                    out.append(stripped[:len(stripped) - extra])
                    out += [ind + x for x in self.after[i]]
                    out[-1] += ')' * extra
                else:
                    out.append(line)
                    out += [ind + x for x in self.after[i]]
            else:
                out.append(line)
            for f in self.funcs:
                if f.start == i and f.start in self.extra_locals:
                    out.append('    (local ' + ' '.join(t for _, t in self.extra_locals[f.start]) + ')')
        # an (export ...) on a function header line: parse_wat put the locals after it, which is fine; but the
        # header may continue on the next line with its (local ...): locals must come after all (local ...)
        text = self._fix_locals('\n'.join(out))
        body = text.rstrip()
        assert body.endswith(')')
        decl = ''
        for k, (ty, init) in enumerate(self.globals):
            decl += f'\n  (global (;{self.n_glob + k};) (mut {ty}) ({ty}.const {init}))'
            decl += f'\n  (export "__santa_g{k}" (global {self.n_glob + k}))'
        if self.memory:
            decl += MEM_HELPER.replace('NSITES', str(max(1, len(self.sites))))
        return body[:-1] + decl + ')\n'

    def _fix_locals(self, text):
        """the (local ...) line render() put right after a function header goes after any (local ...) lines
        the function already has (locals are numbered in order: the added ones come last)"""
        lines = text.split('\n')
        i = 0
        while i < len(lines):
            m = W.HEAD.match(lines[i])
            if m and self._added(m.group(1)):
                k = i + 1
                while k < len(lines) and lines[k].strip().startswith('(local'):
                    k += 1
                if k > i + 2:                                    # the added line first, then the function's
                    lines[i + 1:k] = lines[i + 2:k] + [lines[i + 1]]
                i = k
            else:
                i += 1
        return '\n'.join(lines)

    def _added(self, name):
        return any(f.name == name and f.start in self.extra_locals for f in self.funcs)


# the memory helper: site records (64 bytes each) and two direct-mapped tag tables in a second memory
MEM_HELPER = '''
  (memory $__santa_m 40)
  (export "__santa_mem" (memory $__santa_m))
  (func $__santa_mem (param $a i32) (param $site i32)
    (local $r i32) (local $line i32) (local $d i32) (local $t i32)
    local.get $site
    i32.const 64
    i32.mul
    local.set $r
    local.get $r
    local.get $r
    i64.load $__santa_m
    i64.const 1
    i64.add
    i64.store $__santa_m
    local.get $r
    i64.load $__santa_m
    i64.const 1
    i64.eq
    if
      local.get $r
      local.get $a
      i32.store $__santa_m offset=8
      local.get $r
      local.get $a
      i32.store $__santa_m offset=12
    end
    local.get $r
    local.get $a
    local.get $r
    i32.load $__santa_m offset=8
    local.get $a
    local.get $r
    i32.load $__santa_m offset=8
    i32.lt_u
    select
    i32.store $__santa_m offset=8
    local.get $r
    local.get $a
    local.get $r
    i32.load $__santa_m offset=12
    local.get $a
    local.get $r
    i32.load $__santa_m offset=12
    i32.gt_u
    select
    i32.store $__santa_m offset=12
    local.get $a
    local.get $r
    i32.load $__santa_m offset=16
    i32.sub
    local.set $d
    local.get $d
    local.get $r
    i32.load $__santa_m offset=20
    i32.eq
    if
      local.get $r
      local.get $r
      i64.load $__santa_m offset=24
      i64.const 1
      i64.add
      i64.store $__santa_m offset=24
    end
    local.get $r
    local.get $d
    i32.store $__santa_m offset=20
    local.get $r
    local.get $a
    i32.store $__santa_m offset=16
    local.get $a
    i32.const 6
    i32.shr_u
    i32.const 1
    i32.add
    local.set $line
    local.get $line
    i32.const 511
    i32.and
    i32.const 2
    i32.shl
    i32.const 2097152
    i32.add
    local.set $t
    local.get $t
    i32.load $__santa_m
    local.get $line
    i32.ne
    if
      local.get $t
      local.get $line
      i32.store $__santa_m
      local.get $r
      local.get $r
      i64.load $__santa_m offset=32
      i64.const 1
      i64.add
      i64.store $__santa_m offset=32
      local.get $line
      i32.const 4095
      i32.and
      i32.const 2
      i32.shl
      i32.const 2101248
      i32.add
      local.set $t
      local.get $t
      i32.load $__santa_m
      local.get $line
      i32.ne
      if
        local.get $t
        local.get $line
        i32.store $__santa_m
        local.get $r
        local.get $r
        i64.load $__santa_m offset=40
        i64.const 1
        i64.add
        i64.store $__santa_m offset=40
      end
    end)'''


def run(module, args, values=False, memory=False, wdir='.', lines=False):
    """instrument, run once in wasmtime, read the counters back: a result dict (see report)"""
    import wasmtime
    text = W.wat_of(module)
    plan = Plan(text, values, memory)
    inst_text = plan.build()
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, 'p.wat'), os.path.join(d, 'p.wasm')
        open(src, 'w').write(inst_text)
        r = subprocess.run([W.tool('wat2wasm'), *W.wat2wasm_enable(), src, '-o', out], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit('wat2wasm: ' + r.stderr.strip()[:600])
        cfg = wasmtime.Config()
        cfg.wasm_multi_memory = True
        eng = wasmtime.Engine(cfg)
        store = wasmtime.Store(eng)
        linker = wasmtime.Linker(eng)
        linker.define_wasi()
        wc = wasmtime.WasiConfig()
        wc.argv = [os.path.basename(module)] + list(args)
        wc.preopen_dir(wdir, '.')
        wc.stdout_file = os.path.join(d, 'stdout.txt')
        store.set_wasi(wc)
        inst = linker.instantiate(store, wasmtime.Module.from_file(eng, out))
        code = 0
        try:
            inst.exports(store)['_start'](store)
        except wasmtime.ExitTrap as e:
            code = e.code
        ex = inst.exports(store)
        g = lambda k: ex[f'__santa_g{k - plan.n_glob}'].value(store)
        stdout = open(os.path.join(d, 'stdout.txt')).read()
        mem = None
        if memory:
            m = ex['__santa_mem']
            raw = bytes(m.read(store, 0, 64 * max(1, len(plan.sites))))
            mem = raw
    return analyze(plan, g, mem, stdout, code, module if lines else None)


# ---------------------------------------------------------------- source lines (DWARF)

def line_table(module):
    """[(code offset, path, line)] sorted, from the module's DWARF line programs (llvm-dwarfdump); [] if none"""
    dd = shutil.which('llvm-dwarfdump') or shutil.which('llvm-dwarfdump-18') or shutil.which('llvm-dwarfdump-17')
    if not dd:
        return []
    txt = subprocess.run([dd, '--debug-line', module], capture_output=True, text=True).stdout
    rows = []
    for unit in txt.split('debug_line[')[1:]:
        dirs = {int(k): v for k, v in re.findall(r'include_directories\[\s*(\d+)\] = "([^"]*)"', unit)}
        files = {}
        for k, name, di in re.findall(r'file_names\[\s*(\d+)\]:\s*name: "([^"]*)"\s*dir_index: (\d+)', unit):
            d = dirs.get(int(di), '')
            if not os.path.isabs(d) and 0 in dirs:
                d = os.path.join(dirs[0], d)
            files[int(k)] = os.path.normpath(os.path.join(d, name))
        for m in re.finditer(r'^0x([0-9a-f]{16})\s+(\d+)\s+\d+\s+(\d+)\s+\d+\s+\d+\s+\d+\s*(.*)$', unit, re.M):
            addr, line, fi, flags = int(m.group(1), 16), int(m.group(2)), int(m.group(3)), m.group(4)
            rows.append((addr, files.get(fi, '?'), line if 'end_sequence' not in flags else None))
    rows.sort(key=lambda r: r[0])
    return rows


def instr_offsets(module):
    """{function name or index: [code offset of each instruction]} from wasm-objdump -d (the final end too)"""
    txt = subprocess.run([W.tool('wasm-objdump'), '-d', module], capture_output=True, text=True).stdout
    h = subprocess.run([W.tool('wasm-objdump'), '-h', module], capture_output=True, text=True).stdout
    cs = int(re.search(r'Code start=(0x[0-9a-f]+)', h).group(1), 16)
    out, cur = {}, None
    for line in txt.split('\n'):
        m = re.match(r'^([0-9a-f]+) func\[(\d+)\](?: <([^>]+)>)?:', line)
        if m:
            cur = int(m.group(2))
            out[cur] = []
            continue
        m = re.match(r'^ ([0-9a-f]+):[^|]*\|\s*(\S.*)$', line)
        if m and cur is not None and not m.group(2).startswith('local['):     # local declarations are not code
            out[cur].append((int(m.group(1), 16) - cs, m.group(2).split()[0]))
    return out


def attribute_lines(plan, cnt, module):
    """{path: {line: wasm instructions executed}}: each instruction's executions (its block's count) on the
    source line DWARF gives its offset; inlined code lands on the inlined function's own lines"""
    import bisect
    rows = line_table(module)
    if not rows:
        return {}
    offs = instr_offsets(module)
    keys = [r[0] for r in rows]
    out = {}
    for fi, f in enumerate(plan.funcs):
        if not f.body:
            continue
        ins = offs.get(plan.n_imp + fi)
        if not ins or len(ins) < len(f.body) or ins[0][1] != f.body[0][1].split()[0]:
            continue
        per = [0] * len(f.body)
        for k in f._blocks:
            c = plan.counters[k]
            for j in range(c['first'], c['first'] + c['len']):
                per[j] = cnt[id(c)]
        for j, n in enumerate(per):
            if not n:
                continue
            i = bisect.bisect_right(keys, ins[j][0]) - 1
            if i < 0 or rows[i][2] is None:
                continue
            path, line = rows[i][1], rows[i][2]
            out.setdefault(path, {})
            out[path][line] = out[path].get(line, 0) + n
    return out


def u(v, bits):
    return v & ((1 << bits) - 1)


def analyze(plan, g, mem, stdout, code, lines_module=None):
    blocks = [c for c in plan.counters if c['kind'] == 'block']
    cnt = {id(c): g(c['g']) for c in blocks}
    funcs = {}
    for f in plan.funcs:
        if not f.body:
            continue
        bl = [plan.counters[k] for k in f._blocks]
        instrs = sum(cnt[id(c)] * c['len'] for c in bl)
        funcs[f.name] = {'instructions': instrs, 'calls': cnt[id(bl[0])], 'size': len(f.body)}
    total = sum(v['instructions'] for v in funcs.values()) or 1
    # branches and loops from the block counts
    branches, loops = [], []
    for f in plan.funcs:
        if not f.body:
            continue
        bl = [plan.counters[k] for k in f._blocks]
        by_first = {c['first']: c for c in bl}
        for c in bl:
            last = c['first'] + c['len'] - 1
            op = f.body[last][1].split()[0]
            here = cnt[id(c)]
            nxt = by_first.get(last + 1)
            if op in ('br_if', 'if') and here and nxt is not None:
                fall = cnt[id(nxt)]
                taken = here - fall if op == 'br_if' else fall       # if: "taken" = the then-arm
                branches.append({'func': f.name, 'op': op, 'wasm_line': f.body[last][0] + 1, 'count': here,
                                 'taken': taken, 'p': taken / here})
            if op == 'loop' and nxt is not None:
                ent, it = here, cnt[id(nxt)]
                loops.append({'func': f.name, 'wasm_line': f.body[last][0] + 1, 'entries': ent, 'iterations': it,
                              'mean_trips': it / ent if ent else 0, 'body': loop_size(f.body, last)})
    for c in plan.counters:
        if c['kind'] == 'select':
            f = next(x for x in plan.funcs if x.name == c['func'])
            blk = next(plan.counters[k] for k in f._blocks
                       if plan.counters[k]['first'] <= c['at'] < plan.counters[k]['first'] + plan.counters[k]['len'])
            here = cnt[id(blk)]
            if here:
                t = g(c['g'])
                branches.append({'func': c['func'], 'op': 'select', 'wasm_line': c['wasm_line'], 'count': here,
                                 'taken': t, 'p': t / here})
    values = []
    if plan.values:
        params = {}
        for c in plan.counters:
            if c['kind'] == 'param':
                bits = 32 if c['type'] == 'i32' else 64
                v = g(c['g'])
                params.setdefault((c['func'], c['param'], c['type']), {})[c['what']] = \
                    u(v, bits) if c['what'].endswith('_u') else (v - (1 << bits) if u(v, bits) >> (bits - 1) else u(v, bits))
        for (fn, p, ty), r in params.items():
            if funcs.get(fn, {}).get('calls'):
                values.append({'kind': 'param', 'func': fn, 'param': p, 'type': ty, **r})
        for c in plan.counters:
            if c['kind'] == 'local':
                f = next(x for x in plan.funcs if x.name == c['func'])
                blk = next(plan.counters[k] for k in f._blocks
                           if plan.counters[k]['first'] <= c['at'] < plan.counters[k]['first'] + plan.counters[k]['len'])
                n_ = cnt[id(blk)]
                bits = 32 if c['type'] == 'i32' else 64
                lo, hi = u(g(c['min']), bits), u(g(c['max']), bits)
                if n_ and lo <= hi:
                    values.append({'kind': 'local', 'func': c['func'], 'local': c['local'], 'type': c['type'],
                                   'wasm_line': c['wasm_line'], 'count': n_, 'min': lo, 'max': hi})
            if c['kind'] == 'brtable':
                lo, hi = u(g(c['min']), 32), u(g(c['max']), 32)
                if lo <= hi:
                    values.append({'kind': 'br_table', 'func': c['func'], 'wasm_line': c['wasm_line'], 'min': lo,
                                   'max': hi})
            if c['kind'] == 'trips':
                cur, lo, hi = g(c['cur']), u(g(c['min']), 64), g(c['max'])
                if cur:
                    lo, hi = min(lo, cur), max(hi, cur)
                if hi:
                    for lp in loops:
                        if lp['func'] == c['func'] and lp['wasm_line'] == c['wasm_line']:
                            lp['min_trips'], lp['max_trips'] = lo, hi
    sites = []
    if mem is not None:
        import struct
        for k, s_ in enumerate(plan.sites):
            rec = mem[64 * k: 64 * k + 64]
            n, lo, hi, _, _, strided, l1, l2 = struct.unpack('<QIIIiQQQ', rec[:48])
            if n:
                sites.append({**s_, 'count': n, 'span': hi - lo + s_['width'], 'min': lo, 'max': hi,
                              'strided': strided / n, 'l1_miss': l1, 'l2_miss': l2})
    res = {'stdout': stdout, 'exit': code, 'total': total, 'functions': funcs, 'branches': branches,
           'loops': loops, 'values': values, 'sites': sites}
    if lines_module:
        res['lines'] = {p_: {str(k): v for k, v in d.items()} for p_, d in attribute_lines(plan, cnt, lines_module).items()}
    return res


def loop_size(body, k):
    d, n = 0, 0
    for _, t in body[k:]:
        op = t.split()[0]
        d += op in ('block', 'loop', 'if')
        d -= op == 'end'
        n += 1
        if d == 0:
            break
    return n


def report(res, top=12, file=sys.stdout):
    p = lambda *a: print(*a, file=file)
    tot = res['total']
    first = res['stdout'].strip().splitlines()
    p(f'  output: {" | ".join(first[:2])}' + (f' (exit {res["exit"]})' if res['exit'] else ''))
    p(f'  {tot} wasm instructions executed (deterministic; counted per basic block)')
    p('  functions by instructions executed:')
    for name, v in sorted(res['functions'].items(), key=lambda kv: -kv[1]['instructions'])[:top]:
        if v['instructions']:
            p(f'    {100 * v["instructions"] / tot:5.1f}%  {v["instructions"]:12d}  {v["calls"]:9d} calls  {name}')
    hot = [b for b in res['branches'] if b['count'] * 50 >= max((x['count'] for x in res['branches']), default=1)]
    hot.sort(key=lambda b: -b['count'] * min(b['p'], 1 - b['p']))
    if hot:
        p('  branches, hot ones by count x min(p, 1-p) (near 50/50 = unpredictable: branchless candidates):')
        for b in hot[:top]:
            p(f'    {b["count"]:11d}  taken {100 * b["p"]:5.1f}%  {b["op"]:6s}  {b["func"]} WAT line {b["wasm_line"]}')
    if res['loops']:
        p('  loops by iterations x body:')
        for lp in sorted(res['loops'], key=lambda x: -x['iterations'] * x['body'])[:top]:
            if lp['iterations']:
                tr = f', trips {lp["min_trips"]}..{lp["max_trips"]}' if 'max_trips' in lp else ''
                p(f'    {lp["iterations"]:11d} it / {lp["entries"]} entries (mean {lp["mean_trips"]:.1f}{tr})  '
                  f'body {lp["body"]}  {lp["func"]} WAT line {lp["wasm_line"]}')
    if res['values']:
        p('  values (proposed preconditions: what this run saw, for a spec to assume and the prover to check):')
        vals = [v for v in res['values'] if v['kind'] != 'local'] + \
            sorted((v for v in res['values'] if v['kind'] == 'local'), key=lambda v: -v['count'])[:2 * top]
        for v in vals[:4 * top]:
            if v['kind'] == 'local':
                p(f'    {v["count"]:11d}x local {v["local"]} ({v["type"]}) in {v["func"]} WAT line {v["wasm_line"]}: '
                  f'{v["min"]}..{v["max"]}')
                continue
            if v['kind'] == 'param':
                p(f'    {v["func"]} param {v["param"]} ({v["type"]}): unsigned {v["min_u"]}..{v["max_u"]}, '
                  f'signed {v["min_s"]}..{v["max_s"]}')
            else:
                p(f'    {v["func"]} br_table at WAT line {v["wasm_line"]}: index {v["min"]}..{v["max"]}')
    if res.get('lines'):
        allines = [(n, path, int(ln)) for path, d in res['lines'].items() for ln, n in d.items()]
        lt = sum(n for n, _, _ in allines) or 1
        p(f'  source lines by wasm instructions executed (DWARF of {res.get("lines_module", "the module")}):')
        for n, path, ln in sorted(allines, reverse=True)[:top]:
            src = ''
            try:
                src = open(path).read().split('\n')[ln - 1].strip()[:70]
            except (OSError, IndexError):
                pass
            p(f'    {100 * n / lt:5.1f}%  {os.path.relpath(path)}:{ln}  ' +
              (src if ln else '(no line: code the compiler made, such as a spill or a jump table)'))
    if res['sites']:
        p('  memory sites by L1-model misses (direct-mapped 32 KB / 256 KB, 64 B lines: a rough model):')
        for s_ in sorted(res['sites'], key=lambda x: -x['l1_miss'])[:top]:
            p(f'    {s_["count"]:11d} {"st" if s_["store"] else "ld"} {s_["width"]:2d} B  L1 miss {s_["l1_miss"]:9d}  '
              f'L2 miss {s_["l2_miss"]:8d}  span {s_["span"]:8d} B  stride repeats {100 * s_["strided"]:5.1f}%  '
              f'{s_["func"]} ({s_["op"]})')


def cmd_profile(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='santa wasm profile')
    ap.add_argument('module')
    ap.add_argument('args', nargs='*')
    ap.add_argument('--values', action='store_true')
    ap.add_argument('--memory', action='store_true')
    ap.add_argument('--json')
    ap.add_argument('--dir', default='.')
    ap.add_argument('--top', type=int, default=12)
    ap.add_argument('--lines', metavar='G.wasm',
                    help='a build of the same code with DWARF (bench/wasm.sh writes dayNN.g.wasm): a second run of it '
                         'puts the instructions executed on source lines, inlined code on its own lines')
    a, extra = ap.parse_known_args(argv)
    a.args += extra                                   # the program's own options (--bench N)
    try:
        import wasmtime  # noqa: F401
    except ImportError:
        print('MISSING TOOL: wasmtime (uv run --with wasmtime santa wasm ...)')
        return 3
    res = run(a.module, a.args, a.values, a.memory, a.dir)
    if a.lines:
        lr = run(a.lines, a.args, wdir=a.dir, lines=True)
        res['lines'], res['lines_module'], res['lines_total'] = lr.get('lines', {}), a.lines, lr['total']
    print(f'{a.module} {" ".join(a.args)}')
    report(res, a.top)
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump({k: v for k, v in res.items() if k != 'stdout'}, fh, indent=1)
    return 0


# ---------------------------------------------------------------- V8 samples

def cpuprof(module, args, wdir='.', runner=None):
    """self samples per function name from node --cpu-prof"""
    runner = runner or os.path.join(os.path.dirname(os.path.abspath(module)), 'run.mjs')
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(['node', '--no-warnings', '--single-threaded-gc', '--cpu-prof', '--cpu-prof-dir', d,
                            '--cpu-prof-interval', '50', runner, os.path.abspath(module)] + list(args),
                           cwd=wdir, capture_output=True, text=True)
        profs = [os.path.join(d, x) for x in os.listdir(d) if x.endswith('.cpuprofile')]
        if not profs:
            raise SystemExit('node --cpu-prof wrote nothing: ' + r.stderr[-300:])
        pr = json.load(open(profs[0]))
    by_id = {n['id']: n for n in pr['nodes']}
    self_ = {}
    for s_ in pr.get('samples', []):
        n = by_id.get(s_)
        name = n['callFrame']['functionName'] or '(anonymous)' if n else '?'
        self_[name] = self_.get(name, 0) + 1
    return self_


def norm(name):
    """'$p2_probe', 'p2_probe', '$func17' -> a key both profiles share"""
    return name.lstrip('$').split('::')[-1]


def cmd_cpuprof(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='santa wasm cpuprof')
    ap.add_argument('module')
    ap.add_argument('args', nargs='*')
    ap.add_argument('--runner', help='the node WASI runner (default: run.mjs next to the module, else bench/wasm/run.mjs)')
    ap.add_argument('--dir', default='.')
    ap.add_argument('--top', type=int, default=15)
    a, extra = ap.parse_known_args(argv)
    a.args += extra
    runner = a.runner or ('bench/wasm/run.mjs' if os.path.exists(os.path.join(a.dir, 'bench/wasm/run.mjs')) else None)
    s_ = cpuprof(a.module, a.args, a.dir, runner and os.path.abspath(os.path.join(a.dir, runner)))
    tot = sum(s_.values()) or 1
    print(f'{a.module}: {tot} V8 samples (50 µs), self time per function')
    for name, n in sorted(s_.items(), key=lambda kv: -kv[1])[:a.top]:
        print(f'  {100 * n / tot:5.1f}%  {n:7d}  {name}')
    return 0


# ---------------------------------------------------------------- Cranelift's machine code

def engine_code(module):
    """{function name: [machine instruction lines]} of wasmtime's compiled module (x86-64 or aarch64 objdump)"""
    import wasmtime
    eng = wasmtime.Engine()
    blob = wasmtime.Module.from_file(eng, module).serialize()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'm.cwasm')
        open(p, 'wb').write(blob)
        od = shutil.which('objdump') or shutil.which('llvm-objdump') or shutil.which('llvm-objdump-18')
        if not od:
            raise SystemExit('MISSING TOOL: objdump')
        txt = subprocess.run([od, '-d', '--no-show-raw-insn', p], capture_output=True, text=True).stdout
    out, cur = {}, None
    for line in txt.split('\n'):
        m = re.match(r'^[0-9a-f]+ <wasm\[\d+\]::function\[(\d+)\](?:::(.+))?>:', line)
        if m:
            cur = m.group(2) or f'func{m.group(1)}'
            out[cur] = []
        elif cur and re.match(r'^\s+[0-9a-f]+:\t', line):
            out[cur].append(line.split('\t', 1)[1].strip())
    return out


def cmd_engine(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='santa wasm engine')
    ap.add_argument('module')
    ap.add_argument('--func')
    ap.add_argument('--top', type=int, default=15)
    a = ap.parse_args(argv)
    code = engine_code(a.module)
    funcs, _ = W.parse_wat(W.wat_of(a.module))
    wsize = {norm(f.name): len(f.body) for f in funcs}
    print(f'{a.module}: Cranelift (wasmtime) machine code per function')
    print(f'  {"machine":>8s} {"wasm":>6s} {"ratio":>6s}  function')
    for name, ins in sorted(code.items(), key=lambda kv: -len(kv[1]))[:a.top]:
        w = wsize.get(norm(name))
        print(f'  {len(ins):8d} {w if w else "":>6} {len(ins) / w if w else 0:6.2f}  {name}')
    if a.func:
        hit = [k for k in code if norm(k) == norm(a.func)]
        for k in hit:
            print(f'\n{k}:')
            print('\n'.join('  ' + x for x in code[k]))
    return 0


# ---------------------------------------------------------------- the gap: wasm against native, per function

def callgrind(cmd, cwd='.', cache=False, branch=False, status=None):
    """{function: {'Ir': n, 'D1mr': n, 'DLmr': n, 'Bcm': n, ...}} from valgrind --tool=callgrind"""
    vg = shutil.which('valgrind')
    if not vg:
        raise SystemExit('MISSING TOOL: valgrind')
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'cg.out')
        opts = [f'--callgrind-out-file={out}'] + (['--cache-sim=yes'] if cache else []) + \
            (['--branch-sim=yes'] if branch else [])
        r = subprocess.run([vg, '--tool=callgrind'] + opts + cmd, cwd=cwd, capture_output=True, text=True)
        if status is not None:
            status['status'] = r.returncode
        if 'unhandled instruction' in r.stderr or 'SIGILL' in r.stderr:
            raise SystemExit('valgrind cannot run this binary (an instruction it does not know: AVX-512?): build it '
                             'for an older target (bench/wasm.sh --valgrind writes dayNN.native.vg)')
        if not os.path.exists(out):
            raise SystemExit('callgrind failed: ' + r.stderr[-400:])
        ann = subprocess.run(['callgrind_annotate', '--threshold=100', out], capture_output=True, text=True).stdout
    return parse_annotate(ann)


def parse_annotate(ann):
    """callgrind_annotate's per-function table: {function: {event: count}} ('.' is a zero there)"""
    events, res, table = None, {}, False
    for line in ann.split('\n'):
        if line.startswith('Events shown:'):
            events = line.split(':', 1)[1].split()
        if 'file:function' in line:
            table = True
            continue
        if not table or not events or not line.strip() or line.startswith('---'):
            continue
        toks = re.sub(r'\(\s*[\d.]+%\)', '', line).split()
        nums = []
        while toks and re.fullmatch(r'[\d,]+|\.', toks[0]) and len(nums) < len(events):
            nums.append(0 if toks[0] == '.' else int(toks[0].replace(',', '')))
            toks.pop(0)
        if len(nums) == len(events) and toks and ':' in toks[0]:
            fn = toks[0].split(':', 1)[1]
            res[fn] = dict(zip(events, nums))
    return res


def cmd_gap(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='santa wasm gap')
    ap.add_argument('module')
    ap.add_argument('native', help='the native binary of the same source (bench/wasm/main.c driver)')
    ap.add_argument('args', nargs='*', help='the program\'s arguments; with --bench N the parts dominate startup')
    ap.add_argument('--dir', default='.')
    ap.add_argument('--top', type=int, default=15)
    ap.add_argument('--no-v8', action='store_true')
    a, extra = ap.parse_known_args(argv)
    a.args += extra
    wres = run(a.module, a.args, wdir=a.dir)
    cg = callgrind([os.path.abspath(a.native)] + a.args, cwd=a.dir)
    v8 = {} if a.no_v8 else cpuprof(a.module, a.args, a.dir,
                                    os.path.abspath(os.path.join(a.dir, 'bench/wasm/run.mjs')))
    wt = wres['total']
    nt = sum(v.get('Ir', 0) for v in cg.values()) or 1
    # V8 samples of the module's own functions only (not compiling, instantiating, the runner)
    mine = {norm(k) for k in wres['functions']}
    v8 = {k: n for k, n in v8.items() if norm(k) in mine}
    vt = sum(v8.values()) or 1
    rows = {}
    for name, v in wres['functions'].items():
        rows.setdefault(norm(name), {})['wasm'] = v['instructions']
    for name, v in cg.items():
        rows.setdefault(norm(name), {})['native'] = v.get('Ir', 0)
    for name, n in v8.items():
        rows.setdefault(norm(name), {})['v8'] = n
    print(f'{a.module} vs {a.native}: share of the run per function (wasm instructions executed, V8 samples, '
          'native instructions (callgrind Ir))')
    print(f'  {"wasm":>7s} {"V8":>7s} {"native":>7s}  {"wasm/native share":>17s}  function')
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1].get('wasm', 0) / wt - kv[1].get('native', 0) / nt)[:a.top]:
        ws, ns, vs = r.get('wasm', 0) / wt, r.get('native', 0) / nt, r.get('v8', 0) / vt
        if ws < 0.005 and ns < 0.005 and vs < 0.005:
            continue
        rel = f'{ws / ns:7.2f}x' if ns > 0.001 else ('  only wasm' if ws else '')
        print(f'  {100 * ws:6.1f}% {100 * vs:6.1f}% {100 * ns:6.1f}%  {rel:>17s}  {name}')
    print(f'  totals: {wt} wasm instructions, {nt} native instructions, {sum(v8.values())} V8 samples. Inlining '
          'differs between the builds: a function missing on one side was inlined into its caller there')
    return 0
