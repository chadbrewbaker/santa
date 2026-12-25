"""santa wasm superan / eqsat: solver-based super-analysis and flow-sensitive equality saturation on WebAssembly.
AI-assisted (Claude), human review required.

    santa wasm superan MODULE [--profile PROFILE.json] [--guards] [--write OUT --check CMD] [--seconds S]
        After Ebrahimzadeh and Shaikhha, "Super-Analysis for Aggressive yet Scalable Compiler Optimization"
        (ODeSSy, 2026), on wasm functions instead of LLVM IR. Each br_if is a branch edge; the context of the
        point is the conjunction of every dominating branch's condition (an if-arm entered, a br_if fallen
        through) and the symbolic values of the slice (a forward abstract interpretation: locals assigned in a
        loop are fresh at its header, at a merge the locals assigned inside are fresh, loads and calls give
        fresh values). Context and condition unsat: the branch is never taken, and the br_if becomes a drop.
        With --guards, a branch inside a loop that is not dead for every input gets guard synthesis
        (Algorithm 2: candidates over the loop's invariant locals, 0 <= v and a ladder v <= 2^k, verification
        with an unsat core, minimization, loosening, a vacuity check), and the loop is cloned behind the guard:
        a fast copy without the branch, the original when the guard fails. --profile (santa wasm profile
        --json) restricts the work to branches the run never took.
    santa wasm eqsat MODULE [--write OUT --check CMD]
        After Arbore, Cheung and Willsey, "Equality Saturation as an Abstract Interpretation" (2026): at the start
        of each straight-line window, the facts of the point (the same abstract interpretation) go into that
        point's own version of an e-graph (equalities as unions, comparisons as interval bounds), the window's
        outputs are saturated with the rewrites of santa/egraph.py, the e-graph is pruned losslessly (Sun, Ye
        and Li) and the cheapest term extracted; a shorter one is proved equal under the facts by z3.
"""
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time

from . import wasm as W

INT = ('i32', 'i64')
FBIN = ('add', 'sub', 'mul', 'div', 'min', 'max', 'copysign')
FCMP = ('eq', 'ne', 'lt', 'gt', 'le', 'ge')
FUN = ('abs', 'neg', 'ceil', 'floor', 'trunc', 'nearest', 'sqrt')


class GiveUp(Exception):
    pass


class ModuleInfo:
    """function signatures (imports first), global types, from the WAT text"""

    def __init__(self, text):
        self.types = {}
        for m in re.finditer(r'\(type \(;(\d+);\) \(func([^\n]*)\)\)', text):
            sig = m.group(2)
            ps = ' '.join(re.findall(r'\(param ([^)]*)\)', sig)).split()
            rs = ' '.join(re.findall(r'\(result ([^)]*)\)', sig)).split()
            self.types[int(m.group(1))] = (ps, rs)
        self.funcs = []
        for m in re.finditer(r'^\s*\(import "[^"]*" "[^"]*" \(func (?:\$\S+ )?\(type (\d+)\)', text, re.M):
            self.funcs.append(self.types.get(int(m.group(1)), ([], [])))
        for m in re.finditer(r'^  \(func (?:\$\S+|\(;\d+;\)) \(type (\d+)\)', text, re.M):
            self.funcs.append(self.types.get(int(m.group(1)), ([], [])))
        self.names = {}
        k = 0
        for m in re.finditer(r'^\s*\(import "[^"]*" "[^"]*" \(func (\$\S+)?|^  \(func (\$\S+|\(;\d+;\))', text, re.M):
            nm = m.group(1) or m.group(2)
            if nm:
                self.names[nm] = k
            k += 1
        self.gtypes = re.findall(r'\(global (?:\$\S+ |\(;\d+;\) )?\((?:mut )?(\w+)\)', text)


class Interp:
    """a forward abstract interpretation of one function over santa.wasm terms; records, at br_ifs and at
    the requested instruction indices, the facts (term, truth) that hold and the values of the locals"""

    def __init__(self, func, mod, want=()):
        self.f, self.mod, self.want = func, mod, set(want)
        self.n = 0
        self.branches = []        # dicts: i, cond, facts, loop (index of the innermost loop) / None
        self.states = {}          # i -> (facts, locals)
        self.loops = {}           # loop index -> {'end', 'assigned', 'entry': locals}

    def fresh(self, T):
        self.n += 1
        return ('leaf', T if T in INT else T, f'fresh {self.n}', f'v{self.n}')

    def run(self):
        f = self.f
        body = [(n, s_.split()) for n, s_ in f.body]
        types = f.types
        locs = {k: ('leaf', t, f'local.get {k}', f'l{k}') if t in INT else self.fresh(t) for k, t in enumerate(types)}
        for k in range(len(f.params), len(types)):            # declared locals start at zero
            locs[k] = ('const', types[k], 0) if types[k] in INT else self.fresh(types[k])
        # matching ends and the locals each construct assigns
        match, stack = {}, []
        for i, (_, ps) in enumerate(body):
            op = ps[0]
            if op in ('block', 'loop', 'if'):
                stack.append(i)
                match[i] = {'else': None, 'end': None, 'assigned': set()}
            elif op == 'else' and stack:
                match[stack[-1]]['else'] = i
            elif op == 'end' and stack:
                match[stack.pop()]['end'] = i
            if op in ('local.set', 'local.tee'):
                for s in stack:
                    match[s]['assigned'].add(int(ps[1]))
        st, facts, cons = [], [[]], []
        dead = False
        loop_stack = []
        for i, (n, ps) in enumerate(body):
            op = ps[0]
            if i in self.want and not dead:
                self.states[i] = ([x for lvl in facts for x in lvl], dict(locs))
            if dead and op not in ('end', 'else'):
                continue
            if op in ('block', 'loop', 'if'):
                if '(type' in ' '.join(ps) or '(param' in ' '.join(ps):
                    raise GiveUp('block with parameters')
                arity = [t for t in re.findall(r'\(result ([^)]*)\)', ' '.join(ps))]
                arity = ' '.join(arity).split()
                c = None
                if op == 'if':
                    c = st.pop()
                info = {'kind': op, 'i': i, 'arity': arity, 'height': len(st), 'entry': dict(locs),
                        'facts': len(facts), 'cond': c, 'match': match[i], 'dead': dead}
                cons.append(info)
                if op == 'loop':
                    for k in match[i]['assigned']:
                        locs[k] = self.fresh(types[k])
                    self.loops[i] = {'end': match[i]['end'], 'assigned': set(match[i]['assigned']),
                                     'entry': dict(locs), 'line': n}
                    loop_stack.append(i)
                facts.append([(c, True)] if c is not None else [])
                continue
            if op == 'else':
                info = cons[-1]
                facts[-1] = [(info['cond'], False)]
                for k in info['match']['assigned']:
                    locs[k] = info['entry'][k]
                del st[info['height']:]
                dead = info['dead']
                continue
            if op == 'end':
                if not cons:
                    continue
                info = cons.pop()
                facts.pop()
                del st[info['height']:]
                for k in info['match']['assigned']:
                    locs[k] = self.fresh(types[k])
                st.extend(self.fresh(t) for t in info['arity'])
                if info['kind'] == 'loop':
                    loop_stack.pop()
                dead = info['dead']
                continue
            if op == 'br_if':
                c = st.pop()
                self.branches.append({'i': i, 'line': n, 'cond': c, 'facts': [x for lvl in facts for x in lvl],
                                      'loop': loop_stack[-1] if loop_stack else None, 'locals': dict(locs)})
                facts[-1].append((c, False))
                continue
            if op in ('br', 'return', 'unreachable', 'br_table'):
                if op == 'br_table':
                    st.pop()
                dead = True
                continue
            self.step(op, ps, st, locs, types)
        return self

    def simd(self, op, pop, st):
        """SIMD128 ops: fresh values of the right type, the right number of operands (the analysis does not
        reason inside vectors; their scalar results are fresh too)"""
        m = re.match(r'^(v128|i8x16|i16x8|i32x4|i64x2|f32x4|f64x2)\.(\w+)$', op)
        if not m:
            return False
        sh, name = m.groups()
        lane_t = {'i8x16': 'i32', 'i16x8': 'i32', 'i32x4': 'i32', 'i64x2': 'i64', 'f32x4': 'f32', 'f64x2': 'f64'}.get(sh)
        if sh == 'v128' and name == 'const':
            st.append(self.fresh('v128'))
        elif name.startswith('load') and name.endswith('_lane'):
            pop(2)
            st.append(self.fresh('v128'))
        elif name.startswith('store') and name.endswith('_lane'):
            pop(2)
        elif name.startswith('load'):
            pop()
            st.append(self.fresh('v128'))
        elif name.startswith('store'):
            pop(2)
        elif name in ('any_true', 'all_true', 'bitmask'):
            pop()
            st.append(self.fresh('i32'))
        elif name.startswith('extract_lane'):
            pop()
            st.append(self.fresh(lane_t))
        elif name in ('replace_lane', 'shuffle', 'swizzle', 'shl', 'shr_s', 'shr_u', 'and', 'or', 'xor', 'andnot',
                      'add', 'sub', 'mul', 'div', 'min', 'max', 'min_s', 'min_u', 'max_s', 'max_u', 'avgr_u',
                      'add_sat_s', 'add_sat_u', 'sub_sat_s', 'sub_sat_u', 'eq', 'ne', 'lt', 'gt', 'le', 'ge',
                      'lt_s', 'lt_u', 'gt_s', 'gt_u', 'le_s', 'le_u', 'ge_s', 'ge_u', 'q15mulr_sat_s', 'dot_i16x8_s',
                      'pmin', 'pmax', 'narrow_i16x8_s', 'narrow_i16x8_u', 'narrow_i32x4_s', 'narrow_i32x4_u',
                      'swizzle', 'relaxed_swizzle') or name.startswith('extmul'):
            pop(2)
            st.append(self.fresh('v128'))
        elif name == 'bitselect':
            pop(3)
            st.append(self.fresh('v128'))
        else:                                       # splat, not, abs, neg, popcnt, extend, convert, trunc, ...
            pop()
            st.append(self.fresh('v128'))
        return True

    def step(self, op, ps, st, locs, types):
        def pop(k=1):
            if len(st) < k:
                raise GiveUp(f'stack underflow at {op}')
            r = st[len(st) - k:]
            del st[len(st) - k:]
            return r
        if op == 'nop':
            return
        if op == 'drop':
            pop()
            return
        if op == 'select':
            a, b, c = pop(3)
            st.append(('select', W.ty(a), a, b, c) if W.ty(a) in INT and W.ty(c) == 'i32' else self.fresh(W.ty(a)))
            return
        if op in ('local.get', 'local.set', 'local.tee'):
            k = int(ps[1])
            if op == 'local.get':
                st.append(locs[k])
            elif op == 'local.set':
                locs[k] = pop()[0]
            else:
                locs[k] = st[-1]
            return
        if op == 'global.get':
            k = int(ps[1]) if ps[1].isdigit() else 0
            st.append(self.fresh(self.mod.gtypes[k] if k < len(self.mod.gtypes) else 'i32'))
            return
        if op == 'global.set':
            pop()
            return
        if op in ('call', 'call_indirect'):
            if op == 'call':
                ref = ps[1]
                idx = int(ref) if ref.isdigit() else self.mod.names.get(ref)
                if idx is None or idx >= len(self.mod.funcs):
                    raise GiveUp(f'unknown callee {ref}')
                pt, rt = self.mod.funcs[idx]
            else:
                m = re.search(r'\(type (\d+)\)', ' '.join(ps))
                pt, rt = self.mod.types.get(int(m.group(1)), ([], [])) if m else ([], [])
                pop()
            pop(len(pt))
            st.extend(self.fresh(t) for t in rt)
            return
        if op in ('memory.size',):
            st.append(self.fresh('i32'))
            return
        if op == 'memory.grow':
            pop()
            st.append(self.fresh('i32'))
            return
        if op in ('memory.fill', 'memory.copy'):
            pop(3)
            return
        if op in W.CONV:
            a, = pop()
            st.append(('conv', W.CONV[op][1], op, a))
            return
        if self.simd(op, pop, st):
            return
        m = re.match(r'^(i32|i64|f32|f64|v128)\.(\w+)$', op)
        if not m:
            raise GiveUp(f'unknown op {op}')
        T, name = m.groups()
        if name == 'const':
            if T in INT:
                st.append(('const', T, W._imm_int(ps[1]) & ((1 << W.WIDTH[T]) - 1)))
            else:
                st.append(self.fresh(T))
            return
        if name.startswith('load'):
            pop()
            st.append(self.fresh(T))
            return
        if name.startswith('store'):
            pop(2)
            return
        if T in INT:
            if name in W.BIN:
                a, b = pop(2)
                st.append(('bin', T if W.BIN[name][1] == 'same' else 'i32', name, a, b))
                return
            if name in W.UN:
                a, = pop()
                st.append(('un', T if W.UN[name][1] == 'same' else 'i32', name, a))
                return
            if name in ('div_u', 'div_s', 'rem_u', 'rem_s'):
                pop(2)
                st.append(self.fresh(T))
                return
            if name.startswith(('trunc', 'reinterpret', 'extend')):
                pop()
                st.append(self.fresh(T))
                return
        else:
            if name in FBIN:
                pop(2)
                st.append(self.fresh(T))
                return
            if name in FCMP:
                pop(2)
                st.append(self.fresh('i32'))
                return
            if name in FUN or name.startswith(('convert', 'promote', 'demote', 'reinterpret')):
                pop()
                st.append(self.fresh(T))
                return
        raise GiveUp(f'unknown op {op}')


# ---------------------------------------------------------------- z3

def zvars(terms):
    import z3
    env = {}
    for t in terms:
        for k, lf in W.leaves(t).items():
            if k not in env:
                env[k] = z3.BitVec(k, W.WIDTH.get(lf[1], 32))
    return env


def zfacts(facts, env):
    import z3
    out = []
    for t, truth in facts:
        if W.ty(t) not in INT:
            continue
        v = W.evalz(t, env)
        out.append(v != 0 if truth else v == 0)
    return out


def check(conds, timeout=5000, track=None):
    import z3
    s = z3.Solver()
    s.set('timeout', timeout)
    s.add(*conds)
    if track:
        for name, c in track:
            s.assert_and_track(c, name)
    r = s.check()
    return r, (s.unsat_core() if r == z3.unsat and track else None)


# ---------------------------------------------------------------- dead branches and guard synthesis

def analyze(module, profile=None, guards=False, seconds=120, per_query=5000, funcs_re=''):
    import z3
    text = W.wat_of(module)
    funcs, lines = W.parse_wat(text)
    mod = ModuleInfo(text)
    never = None
    if profile:
        import json
        pr = json.load(open(profile))
        never = {(b['func'], b['wasm_line']) for b in pr.get('branches', []) if b['op'] == 'br_if' and b['taken'] == 0}
    t0 = time.time()
    res = {'functions': 0, 'skipped': {}, 'branches': 0, 'queried': 0, 'dead': [], 'guards': [], 'vacuous': 0,
           'unknown': 0}
    for f in funcs:
        if not f.body or not re.search(funcs_re, f.name):
            continue
        try:
            it = Interp(f, mod).run()
        except GiveUp as e:
            res['skipped'][str(e).split(' at ')[0][:40]] = res['skipped'].get(str(e).split(' at ')[0][:40], 0) + 1
            continue
        res['functions'] += 1
        per_loop = {}
        for b in it.branches:
            res['branches'] += 1
            if never is not None and (f.name, b['line'] + 1) not in never:
                continue
            if time.time() - t0 > seconds:
                break
            if W.ty(b['cond']) not in INT:
                continue
            res['queried'] += 1
            env = zvars([b['cond']] + [t for t, _ in b['facts']])
            ctx = zfacts(b['facts'], env)
            c = W.evalz(b['cond'], env) != 0
            r, _ = check(ctx + [c], per_query)
            if r == z3.unsat:
                if check(ctx, per_query)[0] == z3.unsat:
                    res['vacuous'] += 1                  # the point itself is unreachable: leave it
                    continue
                res['dead'].append({'func': f.name, 'line': b['line'], 'cond': b['cond']})
                continue
            if r == z3.unknown:
                res['unknown'] += 1
            if guards and b['loop'] is not None and r == z3.sat:
                per_loop.setdefault(b['loop'], []).append((b, env, ctx, c))
        for li, items in per_loop.items():
            g = synthesize(f, it, li, items, per_query)
            if g:
                res['guards'].append(g)
    return res, funcs, lines


LADDER = [8, 10, 12, 14, 16, 20, 24, 28, 30]


def synthesize(f, it, li, items, per_query):
    """Algorithm 2 for the branches of one loop: candidates over invariant i32 locals, verified per branch,
    minimized and loosened, checked for vacuity; one guard for the loop (the conjunction of the branches')"""
    import z3
    loop = it.loops[li]
    inv = [k for k, t in enumerate(f.types) if t == 'i32' and k not in loop['assigned']]
    if not inv:
        return None
    guard, covered = {}, []
    for b, env, ctx, c in items:
        cands = []
        for k in inv:
            tk = loop['entry'][k]
            env.update(zvars([tk]))
            v = W.evalz(tk, env)
            cands.append((f'ge0_{k}', ('ge0', k, None), v >= 0))
            for j in LADDER:
                cands.append((f'le_{k}_{j}', ('le', k, j), v <= (1 << j)))
        track = [(z3.Bool(nm), cond) for nm, _, cond in cands]
        r, core = check(ctx + [c], per_query, track)
        if r != z3.unsat:
            continue
        names = {str(x) for x in core}
        H = {nm: (desc, cond) for nm, desc, cond in cands if nm in names}
        # minimization: upper bounds first, tightest first
        for nm in sorted(H, key=lambda x: (0 if x.startswith('le') else 1, int(x.split('_')[-1]) if x.startswith('le') else 0)):
            rest = [cond for k2, (_, cond) in H.items() if k2 != nm]
            if check(ctx + [c] + rest, per_query)[0] == z3.unsat:
                del H[nm]
        # loosening: raise each bound while the branch stays dead
        for nm in list(H):
            desc, cond = H[nm]
            if desc[0] != 'le':
                continue
            k, j = desc[1], desc[2]
            v = W.evalz(loop['entry'][k], env)
            for j2 in [x for x in LADDER if x > j]:
                rest = [cd for k2, (_, cd) in H.items() if k2 != nm]
                if check(ctx + [c] + rest + [v <= (1 << j2)], per_query)[0] == z3.unsat:
                    H[nm] = (('le', k, j2), v <= (1 << j2))
                else:
                    break
        conds = [cd for _, cd in H.values()]
        if check(ctx + conds, per_query)[0] == z3.unsat:
            continue                                       # vacuous: the fast copy would never run
        for desc, _ in H.values():
            key = (desc[0], desc[1])
            guard[key] = desc if key not in guard or desc[0] != 'le' or desc[2] < guard[key][2] else guard[key]
        covered.append(b)
    if not covered:
        return None
    return {'func': f.name, 'loop_line': loop['line'], 'end_line': f.body[loop['end']][0],
            'guard': sorted(guard.values(), key=str), 'branches': [b['line'] for b in covered],
            'invariant': inv}


def guard_wat(guard):
    """the guard as WAT instructions leaving 1 when it holds"""
    out = []
    for i, (kind, k, j) in enumerate(guard):
        if kind == 'ge0':
            out += [f'local.get {k}', 'i32.const 0', 'i32.ge_s']
        else:
            out += [f'local.get {k}', f'i32.const {1 << j}', 'i32.le_s']
        if i:
            out.append('i32.and')
    return out


def shift_branches(lines, extra=1):
    """the lines of a loop copied one construct deeper: branches to labels outside the copy +extra"""
    out, depth = [], 0
    for ln in lines:
        s_ = ln.strip()
        op = s_.split()[0] if s_ else ''
        if op in ('br', 'br_if'):
            lab = int(s_.split()[1])
            if lab >= depth:
                ln = ln.replace(f'{op} {lab}', f'{op} {lab + extra}', 1)
        elif op == 'br_table':
            labs = [x for x in s_.split()[1:] if x.isdigit()]
            new = [str(int(x) + extra) if int(x) >= depth else x for x in labs]
            ln = re.sub(r'br_table( \d+)+', 'br_table ' + ' '.join(new), ln, 1)
        if op in ('block', 'loop', 'if'):
            depth += 1
        elif op == 'end':
            depth -= 1
        out.append(ln)
    return out


def merge_nested(guards):
    """one guard per loop nest: an inner loop's guard moves to the guarded loop around it when its locals are
    invariant there too (hoisted, as ODeSSy hoists to the outermost loop it is invariant in), else it is
    dropped; the outer fast copy then also drops the inner loop's branches"""
    out = []
    for g in sorted(guards, key=lambda g: (g['func'], g['loop_line'], -g['end_line'])):
        outer = next((o for o in out if o['func'] == g['func'] and o['loop_line'] < g['loop_line'] <= o['end_line']),
                     None)
        if outer is None:
            out.append(dict(g, guard=list(g['guard']), branches=list(g['branches'])))
        elif all(k in outer['invariant'] for _, k, _ in g['guard']):
            for d in g['guard']:
                same = [x for x in outer['guard'] if x[:2] == d[:2]]
                if not same:
                    outer['guard'].append(d)
                elif d[0] == 'le' and d[2] < same[0][2]:
                    outer['guard'][outer['guard'].index(same[0])] = d
            outer['branches'] += g['branches']
    return out


def rewrite(lines, dead, guards):
    out = list(lines)
    drop = {d['line'] for d in dead}
    guards = merge_nested(guards)
    for g in sorted(guards, key=lambda g: -g['loop_line']):
        a, b = g['loop_line'], g['end_line']
        body = out[a:b + 1]
        ind = re.match(r'^\s*', body[0]).group(0)
        bt = re.search(r'\(result [^)]*\)', body[0])
        fast = []
        for k, ln in enumerate(shift_branches(body)):
            if a + k in g['branches'] or a + k in drop:
                ln = re.sub(r'br_if \d+.*$', 'drop  ;; santa superan: never taken under the guard', ln)
            fast.append(ln)
        slow = shift_branches([ln for ln in body])
        new = [ind + x for x in guard_wat(g['guard'])] + \
            [ind + 'if' + (' ' + bt.group(0) if bt else '') + '  ;; santa superan: guard ' + str(g['guard'])] + \
            ['  ' + x for x in fast] + [ind + 'else'] + ['  ' + x for x in slow] + [ind + 'end']
        out[a:b + 1] = ['\n'.join(new)] + [None] * (b - a)
        drop -= set(range(a, b + 1))                       # dead ones inside were handled in the copies
    for n in drop:
        if out[n] is not None:
            out[n] = re.sub(r'br_if \d+.*$', 'drop  ;; santa superan: proved never taken', out[n])
    return '\n'.join(x for x in out if x is not None)


def assemble(text, out):
    with tempfile.NamedTemporaryFile('w', suffix='.wat', delete=False) as fh:
        fh.write(text)
    r = subprocess.run([W.tool('wat2wasm'), *W.wat2wasm_enable(), '--debug-names', fh.name, '-o', out],
                       capture_output=True, text=True)
    os.unlink(fh.name)
    return r


def cmd_superan(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='santa wasm superan')
    ap.add_argument('module')
    ap.add_argument('--profile')
    ap.add_argument('--guards', action='store_true')
    ap.add_argument('--func', default='')
    ap.add_argument('--seconds', type=float, default=150)
    ap.add_argument('--write')
    ap.add_argument('--check')
    ap.add_argument('--top', type=int, default=10)
    a = ap.parse_args(argv)
    res, funcs, lines = analyze(a.module, a.profile, a.guards, a.seconds, funcs_re=a.func)
    print(f'{a.module}: {res["functions"]} functions interpreted ({sum(res["skipped"].values())} skipped: '
          f'{", ".join(f"{k} {v}" for k, v in sorted(res["skipped"].items(), key=lambda kv: -kv[1])[:3])}), '
          f'{res["branches"]} br_if, {res["queried"]} queried' + (' (the profile\'s never-taken ones)' if a.profile else ''))
    print(f'  proved never taken: {len(res["dead"])}; vacuous (point unreachable): {res["vacuous"]}; '
          f'solver unknown: {res["unknown"]}')
    for d in res['dead'][:a.top]:
        print(f'    {d["func"]} WAT line {d["line"] + 1}: br_if on {W.expr_key(d["cond"])[:110]}')
    if a.guards:
        res['guards'] = merge_nested(res['guards'])
        print(f'  guards synthesized: {len(res["guards"])} (one per loop nest)')
        for g in res['guards'][:a.top]:
            desc = ' and '.join(f'local {k} >= 0' if kind == 'ge0' else f'local {k} <= 2^{j}' for kind, k, j in g['guard'])
            print(f'    {g["func"]} loop at WAT line {g["loop_line"] + 1}: if {desc}: {len(g["branches"])} '
                  f'branch(es) dropped in a fast copy')
    if a.write and (res['dead'] or res['guards']):
        r = assemble(rewrite(lines, res['dead'], res['guards']), a.write)
        if r.returncode:
            print('wat2wasm: ' + r.stderr.strip()[:500])
            return 1
        print(f'wrote {a.write} ({os.path.getsize(a.write)} bytes)')
        if a.check:
            c = subprocess.run(a.check.replace('{wasm}', shlex.quote(a.write)), shell=True)
            print('check: ' + ('passed' if c.returncode == 0 else f'FAILED (exit {c.returncode})'))
            return c.returncode
    return 0


# ---------------------------------------------------------------- equality saturation as abstract interpretation

def contextual(module, seconds=150, per_window=1.0, funcs_re=''):
    """windows whose outputs have a cheaper equal term given the facts of their point"""
    import z3
    from .egraph import EGraph
    text = W.wat_of(module)
    funcs, lines = W.parse_wat(text)
    mod = ModuleInfo(text)
    t0 = time.time()
    stats = {'windows': 0, 'with_facts': 0, 'hits': [], 'pruned': [0, 0, 0], 'skipped': 0}
    for f in funcs:
        if not f.body or not re.search(funcs_re, f.name) or time.time() - t0 > seconds:
            continue
        live = W.liveness(f)
        ws = W.windows(f, live)
        if not ws:
            continue
        try:
            it = Interp(f, mod, want=[w.idx[0] for w in ws]).run()
        except GiveUp:
            stats['skipped'] += 1
            continue
        for w in ws:
            if time.time() - t0 > seconds:
                break
            stats['windows'] += 1
            st = it.states.get(w.idx[0])
            if not st or not st[0]:
                continue                                    # no facts here: the window superoptimizer's job
            facts, locs = st
            stats['with_facts'] += 1
            g = EGraph()
            for t, truth in facts:
                if W.ty(t) in INT:
                    g.assume(t, truth)
            news, changed = [], False
            for o in w.outs:
                e = o[-1]
                root = g.add(e)
                for k, lf in W.leaves(e).items():           # a window leaf is the local's value at this point
                    if len(lf) == 4 and lf[2].startswith('local.get '):
                        kk = int(lf[2].split()[1])
                        if kk in locs and W.ty(locs[kk]) == lf[1]:
                            g.union(g.add(lf), g.add(locs[kk]))
                g.rebuild()
                g.reanalyze()
                g.saturate()
                st_ = g.prune(root)
                stats['pruned'][0] += st_['before']
                stats['pruned'][1] += st_['local_dead']
                stats['pruned'][2] += st_['root_context_dead']
                best = g.extract(root)
                if best is None or any(lf[2].startswith('fresh') for lf in W.leaves(best).values()) or \
                        W.size(best) >= W.size(e):
                    news.append(e)
                    continue
                # proved under the facts, with the window's leaves equal to the locals' values
                env = zvars([e, best] + [t for t, _ in facts] + list(locs.values()))
                eqs = [W.evalz(lf, env) == W.evalz(locs[int(lf[2].split()[1])], env)
                       for lf in list(W.leaves(e).values()) + list(W.leaves(best).values())
                       if len(lf) == 4 and lf[2].startswith('local.get ') and int(lf[2].split()[1]) in locs
                       and W.ty(locs[int(lf[2].split()[1])]) == lf[1]]
                r, _ = check(zfacts(facts, env) + eqs + [W.evalz(e, env) != W.evalz(best, env)], 10000)
                if r == z3.unsat:
                    news.append(best)
                    changed = True
                else:
                    news.append(e)
            if not changed:
                continue
            new_lines = []
            for o, b in zip(w.outs, news):
                if o[0] == 'stack':
                    new_lines += W.emit(b)
            order = [(o[1], b) for o, b in zip(w.outs, news) if o[0] == 'local']
            # locals in an order where no expression reads one already set
            done, ok = [], True
            pend = order[:]
            while pend:
                for i, (k, b) in enumerate(pend):
                    if not any(f'l{k}' in W.leaves(bb) for kk, bb in pend if kk != k):
                        done.append((k, b))
                        pend.pop(i)
                        break
                else:
                    ok = False
                    break
            if not ok:
                continue
            for k, b in done:
                if not (b[0] == 'leaf' and b[3] == f'l{k}'):
                    new_lines += W.emit(b) + [f'local.set {k}']
            old = [f.body[i][1] for i in w.idx]
            ol, nl = [x for x in old if '.load' in x], [x for x in new_lines if '.load' in x]
            if len(new_lines) < len(old) and set(ol) <= set(nl) and len(nl) <= len(ol):
                w.best = new_lines
                stats['hits'].append(w)
    return stats, funcs, lines


def cmd_eqsat(argv):
    import argparse
    ap = argparse.ArgumentParser(prog='santa wasm eqsat')
    ap.add_argument('module')
    ap.add_argument('--func', default='')
    ap.add_argument('--seconds', type=float, default=150)
    ap.add_argument('--write')
    ap.add_argument('--check')
    ap.add_argument('--top', type=int, default=8)
    a = ap.parse_args(argv)
    st, funcs, lines = contextual(a.module, a.seconds, funcs_re=a.func)
    hits = st['hits']
    print(f'{a.module}: {st["windows"]} windows, {st["with_facts"]} with facts from their context '
          f'({st["skipped"]} functions not interpreted); e-graphs pruned losslessly: {st["pruned"][1]} local-dead '
          f'and {st["pruned"][2]} root-context-dead of {st["pruned"][0]} e-nodes')
    print(f'  {len(hits)} window(s) shorter given their context, {sum(len(w.idx) - len(w.best) for w in hits)} '
          f'instructions fewer; each proved equal under the facts by z3')
    for w in hits[:a.top]:
        print(f'    {w.func.name} WAT line {w.func.body[w.idx[0]][0] + 1}: '
              f'{"; ".join(w.func.body[i][1] for i in w.idx)}  ->  {"; ".join(w.best)}')
    if a.write and hits:
        r = assemble(W.rewrite_wat(lines, hits), a.write)
        if r.returncode:
            print('wat2wasm: ' + r.stderr.strip()[:500])
            return 1
        print(f'wrote {a.write}')
        if a.check:
            c = subprocess.run(a.check.replace('{wasm}', shlex.quote(a.write)), shell=True)
            print('check: ' + ('passed' if c.returncode == 0 else f'FAILED (exit {c.returncode})'))
            return c.returncode
    return 0
