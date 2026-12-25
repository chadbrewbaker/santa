"""santa sched: modulo scheduling a loop body with CP-SAT, to say when reordering cannot help. AI-assisted
(Claude), human review required.

    python3 -m santa sched FILE.s [--label L | --loop K] [--profile m2|xeon] [--measured CYCLES_PER_ITER]
    python3 -m santa sched --objdump DIS.txt --func NAME [--loop K] ...

The loop body (assembly source, an objdump listing, or the `.counts` file of bench/profile.sh) is read with
floorgen's instruction classes (and, for the M2, the measured latency of each form: santa timings): each instruction takes slots of the machine's resources (issue width, ALUs,
SIMD pipes, load and store ports; machines/floor_profiles.json) and has a latency. Register dependences
inside an iteration and across iterations (a register read before the body writes it) are the edges.

Two lower bounds on the cycles per iteration of any schedule of this exact code:
  ResMII   the busiest resource: slots per iteration over the slots per cycle
  RecMII   the longest dependence cycle through iterations: latency over iteration distance
CP-SAT then searches for a modulo schedule (every instruction at a fixed offset, repeating every II cycles,
no resource over its capacity in any cycle modulo II, every dependence's latency met) at II = the bound,
then the bound + 1, ... The smallest II found is what a perfect scheduler could reach with these
instructions. When the measured cycles per iteration are within 10% of it, the loop is at the bound:
`santa all` stops sending it to schedule or reorder passes (shuffle/window/synth that only reorder), and
only passes that remove or cheapen instructions (layout, algorithm, narrower types) stay in play.

Limits: memory dependences are not modelled (stores and loads to the same address are assumed apart), the
issue width is the only front-end limit, and an out-of-order core reorders across more than one iteration,
so the found II is a target, not a promise. ortools is needed for the search (`uv run --with ortools santa sched ...`);
without it the two bounds are still printed.
"""
import argparse
import math
import os
import re
import sys
from fractions import Fraction

from . import floorgen

try:
    from ortools.sat.python import cp_model
except ImportError:          # the bounds need no solver
    cp_model = None


LABEL = re.compile(r'^\s*([.\w$]+):')
BR_A64 = re.compile(r'^\s*(?:b(?:\.\w+)?|cbn?z\s+\w+,|tbn?z\s+\w+,\s*#?\w+,)\s*([.\w$]+)\s*$')
BR_X86 = re.compile(r'^\s*j[a-z]+\s+([.\w$]+)\s*$')


def strip(line):
    line = re.sub(r'\s*(//|;|@).*$', '', line)
    line = re.sub(r'\s+#(?![-\d]|0x).*$', '', line)
    return line.rstrip()


def source_loops(text):
    """[(label, [instruction lines])] for each label with a backward branch to it, innermost (shortest) first"""
    lines = [strip(l) for l in text.split('\n')]
    if any(re.match(r'^\s*[\d,.]+\s*\|', l) or re.match(r'^\s*-\s*\|', l) for l in lines[:50]):
        lines = [strip(re.sub(r'^\s*([\d,.]+|-)\s*\|\s?', '', l)) for l in text.split('\n')]   # a .counts file
    seen, out = {}, []
    for i, l in enumerate(lines):
        m = LABEL.match(l)
        if m:
            seen[m.group(1)] = i
            l = l[m.end():]
        b = BR_A64.match(l) or BR_X86.match(l)
        if b:
            t = b.group(1)
            t = t[:-1] if re.fullmatch(r'\d+b', t) else t
            if t in seen:
                body = []
                for x in lines[seen[t]:i + 1]:
                    x = LABEL.sub('', x).strip()
                    if x and not x.startswith('.'):
                        body.append(x)
                out.append((t, body))
    out.sort(key=lambda lb: len(lb[1]))
    return out


MACRO = re.compile(r'^[A-Z_][A-Z0-9_]*$')


def rows_from_lines(body):
    """(instructions, skipped macro lines)"""
    ins, skipped = [], []
    for l in body:
        p = l.split(None, 1)
        if MACRO.match(p[0]):
            skipped.append(l)
            continue
        k = len(ins)
        ins.append((4 * k, p[0], p[1] if len(p) > 1 else ''))
    return ins, skipped


def graph(rows, arch):
    """edges (i, j, latency, distance); rows[j]['late'] = {register: cycles after j starts that it is needed}"""
    du = [floorgen.defs_uses(arch, r['mn'], r['ops']) for r in rows]
    last = {}
    for i, (d, _) in enumerate(du):
        for x in d:
            last[x] = i
    def lat(i, x):
        r = rows[i]
        # a load's base-register writeback is an address add, ready a cycle later, not when the load returns
        if arch == 'a64' and r['mn'].startswith('ld') and du[i][1] and du[i][1][0] == x and x in du[i][0]:
            o = floorgen.split_ops(r['ops'])
            k = 2 if r['mn'] in ('ldp', 'ldnp') else 1
            wb = '!' in r['ops'] or (len(o) > k + 1 and not o[k + 1].startswith('['))
            dst = [y for op in o[:k] for y in floorgen.regs_a64(op)]
            if wb and x not in dst:
                return 1
        if arch == 'x86' and x not in du[i][0][:1]:
            return 1
        return r['lat']
    def late(j, x):
        return rows[j].get('late', {}).get(x, 0)
    edges = []
    cur = {}
    for j, (d, u) in enumerate(du):
        for x in set(u):
            if x in cur:
                i = cur[x]
                edges.append((i, j, lat(i, x) - late(j, x), 0))
            elif x in last:
                i = last[x]
                edges.append((i, j, lat(i, x) - late(j, x), 1))
        for x in d:
            cur[x] = j
    return edges


def res_mii(rows, prof, fused=0):
    tot = {}
    for r in rows:
        for k, v in r['res'].items():
            tot[k] = tot.get(k, 0) + v
    tot['issue'] = len(rows) - fused
    best, which = Fraction(0), None
    for k, v in tot.items():
        if k not in prof['resources']:
            continue
        f = Fraction(v, prof['resources'][k]['cap'])
        if f > best:
            best, which = f, k
    return best, which, tot


def rec_mii(rows, edges):
    """the maximum over dependence cycles of latency / distance (Bellman-Ford feasibility on II)"""
    n = len(rows)
    if not any(d for _, _, _, d in edges):
        return Fraction(0)

    def feasible(ii):          # no positive cycle with weights lat - ii * dist
        dist = [0.0] * n
        for _ in range(n + 1):
            changed = False
            for i, j, lat, d in edges:
                w = lat - ii * d
                if dist[i] + w > dist[j] + 1e-9:
                    dist[j] = dist[i] + w
                    changed = True
            if not changed:
                return True
        return False
    lo, hi = 0.0, float(sum(l for _, _, l, _ in edges) + 1)
    if not feasible(hi):
        return Fraction(int(hi))
    for _ in range(40):
        mid = (lo + hi) / 2
        if feasible(mid):
            hi = mid
        else:
            lo = mid
    return Fraction(hi).limit_denominator(64)


def schedule(rows, edges, prof, ii, fused=0, seconds=10.0):
    """a modulo schedule at II (offsets per instruction) or None"""
    if cp_model is None:
        return None
    n = len(rows)
    m = cp_model.CpModel()
    H = ii * (n + 2) + max([r['lat'] for r in rows] + [1]) * n
    t = [m.NewIntVar(0, H, f't{i}') for i in range(n)]
    slot = [m.NewIntVar(0, ii - 1, f's{i}') for i in range(n)]
    for i in range(n):
        m.AddModuloEquality(slot[i], t[i], ii)
    at = [[m.NewBoolVar(f'a{i}_{s}') for s in range(ii)] for i in range(n)]
    for i in range(n):
        m.AddExactlyOne(at[i])
        for s in range(ii):
            m.Add(slot[i] == s).OnlyEnforceIf(at[i][s])
    use = {}
    for i, r in enumerate(rows):
        for k, v in r['res'].items():
            if k in prof['resources']:
                use.setdefault(k, []).append((i, v))
    use['issue'] = [(i, 1) for i in range(n)]
    for k, lst in use.items():
        cap = prof['resources'][k]['cap'] + (fused if k == 'issue' else 0) * 0
        for s in range(ii):
            m.Add(sum(v * at[i][s] for i, v in lst) <= cap)
    for i, j, lat, d in edges:
        m.Add(t[j] - t[i] >= lat - ii * d)
    span = m.NewIntVar(0, H, 'span')
    m.AddMaxEquality(span, t)
    m.Minimize(span)
    sol = cp_model.CpSolver()
    sol.parameters.max_time_in_seconds = seconds
    sol.parameters.num_workers = 2
    st = sol.Solve(m)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return [sol.Value(x) for x in t]
    return None


def measured_latencies(rows):
    """the measured latency of each M2 instruction form, where there is one, instead of its class's; and which registers it needs only later"""
    from . import timings
    if not os.path.exists(timings.DB):
        return
    for r in rows:
        l = timings.latency(r['mn'], r['ops'])
        if l is None:
            continue
        r['lat'] = round(l)
        used = {x for x in floorgen.defs_uses('a64', r['mn'], r['ops'])[1] if re.fullmatch(r'[xv][0-9]+', x)}
        r['late'] = {x: timings.late(r['mn'], r['ops'], int(x[1:])) for x in used}


def analyse(ins, profile='m2', measured=None, max_extra=4, seconds=10.0, search=True):
    prof = floorgen.load_profile(profile)
    arch = prof['arch']
    rows, tot, fused = floorgen.body_profile(ins, arch, prof)
    if profile == 'm2':
        measured_latencies(rows)
    edges = graph(rows, arch)
    rmii, which, _ = res_mii(rows, prof, fused)
    cmii = rec_mii(rows, edges)
    lb = max(1, math.ceil(max(rmii, cmii)))
    found, offs = None, None
    if cp_model is not None and search:
        for ii in range(lb, lb + max_extra + 1):
            offs = schedule(rows, edges, prof, ii, fused, seconds)
            if offs is not None:
                found = ii
                break
    out = dict(instructions=len(rows), res_mii=float(rmii), res_bound=which, rec_mii=float(cmii), lower_bound=lb,
               ii=found, offsets=offs, measured=measured, profile=prof['name'], verdict=None)
    target = found or lb
    if measured is not None:
        if measured < 0.90 * lb:
            out['verdict'] = 'below-bound'
        elif measured <= 1.10 * target:
            out['verdict'] = 'at-bound'
        else:
            out['verdict'] = 'gap'
    return out


def report(r):
    print(f"{r['instructions']} instructions on {r['profile']}")
    print(f"  ResMII {r['res_mii']:.2f} ({r['res_bound']})   RecMII {r['rec_mii']:.2f}   lower bound {r['lower_bound']} cycles per iteration")
    if r['ii'] is not None:
        print(f"  CP-SAT modulo schedule at II = {r['ii']}" + (' (the bound)' if r['ii'] == r['lower_bound'] else ''))
    elif cp_model is None:
        print('  (no ortools: bounds only)')
    else:
        print('  no schedule found within the bound + 4 (time limit)')
    if r['measured'] is not None:
        tgt = r['ii'] or r['lower_bound']
        if r['verdict'] == 'below-bound':
            print(f"  measured {r['measured']:.2f} cycles per iteration, under the bound {r['lower_bound']}: the model is "
                  f"wrong here (a latency in the profile, or a dependence the core breaks); trust the measurement")
        elif r['verdict'] == 'at-bound':
            print(f"  measured {r['measured']:.2f} cycles per iteration: at the bound ({tgt}). STOP reordering; "
                  f"only fewer or cheaper instructions help")
        else:
            print(f"  measured {r['measured']:.2f} cycles per iteration vs {tgt}: a gap of {r['measured'] - tgt:.2f} "
                  f"cycles a better schedule (or memory, or the front end) accounts for")


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa sched', description=__doc__.split('\n\n')[0])
    ap.add_argument('file', nargs='?', help='assembly source or a bench/profile.sh .counts file')
    ap.add_argument('--objdump', help='an objdump -d listing instead (with --func)')
    ap.add_argument('--func')
    ap.add_argument('--label', help='the loop whose label this is (default: the shortest loop)')
    ap.add_argument('--loop', type=int, default=0, help='the K-th loop, innermost first')
    ap.add_argument('--profile', default=None, help='m2 or xeon (default: from the instruction set)')
    ap.add_argument('--measured', type=float, help='measured cycles per iteration')
    ap.add_argument('--seconds', type=float, default=10.0, help='CP-SAT time limit per II')
    ap.add_argument('--list', action='store_true', help='list the loops found')
    a = ap.parse_args(argv)
    if a.objdump:
        text = open(a.objdump).read()
        arch = floorgen.guess_arch(text)
        funcs = floorgen.parse_objdump(text)
        _, ins, loops = floorgen.select(funcs, a.func or next(iter(funcs)), a.loop, arch)
    else:
        text = open(a.file).read()
        loops = source_loops(text)
        if a.list:
            for k, (lbl, body) in enumerate(loops):
                print(f'{k}: {lbl} ({len(body)} instructions)')
            return 0
        if not loops:
            print('no loop (label + backward branch) found')
            return 1
        if a.label:
            pick = [lb for lb in loops if lb[0] == a.label]
            if not pick:
                print(f'no loop at label {a.label}; have ' + ', '.join(l for l, _ in loops))
                return 1
            lbl, body = pick[0]
        else:
            lbl, body = loops[min(a.loop, len(loops) - 1)]
        ins, skipped = rows_from_lines(body)
        if skipped:
            print(f'note: {len(skipped)} macro line(s) left out ({", ".join(skipped[:3])}): assemble first and '
                  f'pass the objdump listing for an exact body')
        arch = floorgen.guess_arch('\n'.join(body))
    prof = a.profile or ('xeon' if arch == 'x86' else 'm2')
    r = analyse(ins, prof, a.measured, seconds=a.seconds)
    report(r)
    return 0


if __name__ == '__main__':
    sys.exit(main())
