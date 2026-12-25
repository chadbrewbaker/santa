"""santa cost --model: what the machine executes, not what the assembly lists (feature 10).

    python3 -m santa cost --model ports,fusion,elim,microfusion,size,consts --compiled FILE.s [--func F] [--loop K]
                          [--trips N] [--profile m2|xeon] [--all-loops]

`--compiled FILE.s` is a compiler's whole assembly file (a frozen kernel): it is assembled here and the loops of
each function found with floorgen. The per-iteration port floor is computed first as floorgen does (`ports`;
floorgen already fuses a compare with the conditional branch after it, `fusion`), then each model switch
adjusts it and the report itemizes what changed:

  elim         register-to-register moves and zeroing idioms take an issue slot but no execution port
               (a64: mov xA, xB; mov/orr vA.16b, vB.16b(, vB.16b); mov xN, #0 / movi vN.*, #0;
                x86: mov r, r; xor/sub r, r same register; vpxor/vxorps/pxor x, x, x same register);
  microfusion  x86: a load folded into an operation counts once for issue (front end), twice in the back end
               (floorgen counts it once in issue already; reported so the back-end view is explicit);
  size         bytes per iteration, from the assembler (x86 EVEX forms are longer than VEX);
  consts       table operands: loads from a literal or RIP-relative address, and the distinct tables touched.

These are model refinements: the label stays "measured" only for the profile entries a probe produced, and
an adjustment's effect is a prediction to confirm with santa accept. AI-assisted (Claude), human review required.
"""
import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile

from . import floorgen as F

MOV_RR_A64 = re.compile(r'^\s*[xw]\d+\s*,\s*[xw]\d+\s*$')
VMOV_A64 = re.compile(r'^\s*v(\d+)\.16b\s*,\s*v(\d+)\.16b\s*$')
VORR_SAME = re.compile(r'^\s*v\d+\.(16b|8b)\s*,\s*v(\d+)\.\1\s*,\s*v(\d+)\.\1\s*$')
ZERO_A64 = re.compile(r'^\s*[xw]\d+\s*,\s*#0\s*$')
MOVI0 = re.compile(r'^\s*[vd]\d+(\.\w+)?\s*,\s*#0(x0)?\s*$')


def eliminated(arch, mn, ops):
    """Why this instruction needs no execution port, or None."""
    if arch == 'a64':
        if mn == 'mov' and MOV_RR_A64.match(ops):
            return 'move'
        if mn == 'mov' and VMOV_A64.match(ops):
            return 'vector move'
        if mn == 'orr':
            m = VORR_SAME.match(ops)
            if m and m.group(2) == m.group(3):
                return 'vector move'
        if mn in ('mov', 'movz') and ZERO_A64.match(ops):
            return 'zero'
        if mn == 'movi' and MOVI0.match(ops):
            return 'zero'
        return None
    o = [x.strip() for x in F.split_ops(ops)]
    if mn.startswith('mov') and len(o) == 2 and all(re.fullmatch(r'%[re]?[a-z0-9]+', x) for x in o) \
            and not any('mm' in x for x in o):
        return 'move'
    if re.fullmatch(r'(xor|sub)[lq]?', mn) and len(o) == 2 and o[0] == o[1] and o[0].startswith('%'):
        return 'zero'
    if re.fullmatch(r'v?(pxor|xorps|xorpd)', mn) and len(o) >= 2 and len(set(o)) == 1:
        return 'zero'
    if re.fullmatch(r'vmovdq[au](32|64)?|vmovap[sd]|movdqa|movaps', mn) and len(o) == 2 and all(x.startswith('%') for x in o):
        return 'vector move'
    return None


def is_const_load(arch, mn, ops):
    if arch == 'a64':
        return mn in ('ldr', 'ldp', 'ld1') and (':lo12:' in ops or re.search(r'\[x\d+, #?:?lo12', ops) is not None
                                                 or re.search(r',\s*[0-9a-f]+ <', ops) is not None)
    return '(%rip)' in ops and not mn.startswith('lea')


def assemble(path, out_dir):
    obj = os.path.join(out_dir, 'k.o')
    cc = shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    r = subprocess.run([cc, '-c', '-o', obj, path], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-1500:])
    od = shutil.which('objdump') or shutil.which('llvm-objdump')
    dis = subprocess.run([od, '-d', '--no-show-raw-insn', obj], capture_output=True, text=True).stdout
    raw = subprocess.run([od, '-d', obj], capture_output=True, text=True).stdout
    return dis, raw


def sizes(raw):
    """{address: bytes} from objdump -d with raw bytes."""
    out = {}
    for ln in raw.splitlines():
        m = re.match(r'^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2} )+|[0-9a-f]{8} )', ln)
        if m:
            b = m.group(2).split()
            out[int(m.group(1), 16)] = 4 if len(b) == 1 and len(b[0]) == 8 else len(b)
    return out


def model(ins, prof, models, trips, raw_sizes=None):
    arch = prof['arch']
    rows, tot, fused = F.body_profile(ins, arch, prof)
    base = {k: v for k, v in tot.items()}
    caps = {k: v['cap'] for k, v in prof['resources'].items()}

    def flo(t):
        return max(v / caps[k] for k, v in t.items() if k in caps and v) if t else 0

    adj, items = dict(tot), []
    if 'elim' in models:
        n = {}
        for r in rows:
            why = eliminated(arch, r['mn'], r['ops'])
            if why:
                n[why] = n.get(why, 0) + 1
                for k, v in r['res'].items():
                    if k != 'issue':
                        adj[k] = adj.get(k, 0) - v
        if n:
            items.append(('elim', ', '.join(f'{v} {k}' + ('s' if v > 1 else '') for k, v in n.items())
                          + ' need no execution port'))
    if 'microfusion' in models and arch == 'x86':
        k = sum(1 for r in rows if 'load' in r['res'] and len(r['res']) > 1)
        if k:
            items.append(('microfusion', f'{k} load-op instruction(s): one issue slot each (front end), two '
                          'back-end operations'))
    out = {'instructions': len(ins), 'fused': fused, 'floor_ports': flo(base), 'floor_model': flo(adj),
           'binding_ports': max(base, key=lambda k: base[k] / caps.get(k, 1e9)) if base else None,
           'binding_model': max(adj, key=lambda k: adj[k] / caps.get(k, 1e9)) if adj else None, 'items': items}
    if 'size' in models and raw_sizes is not None:
        out['bytes'] = sum(raw_sizes.get(a, 0) for a, _, _ in ins)
        items.append(('size', f'{out["bytes"]} bytes per iteration'))
    if 'consts' in models:
        loads = [(mn, ops) for _, mn, ops in ins if is_const_load(arch, mn, ops)]
        tables = {re.sub(r'\s+', '', ops.split(',')[-1]) for _, ops in loads}
        out['const_loads'] = len(loads)
        if loads:
            items.append(('consts', f'{len(loads)} table load(s) per iteration, {len(tables)} distinct operand(s)'))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa cost --model')
    ap.add_argument('--model', default='ports,fusion,elim,microfusion,size,consts')
    ap.add_argument('--compiled', required=True, help='a compiler .s file (assembled here)')
    ap.add_argument('--func')
    ap.add_argument('--loop', type=int, default=0)
    ap.add_argument('--trips', type=int, default=1000)
    ap.add_argument('--profile', default=None)
    ap.add_argument('--all-loops', action='store_true', help='every innermost loop of every function')
    a = ap.parse_args(argv)
    models = set(a.model.split(','))
    d = tempfile.mkdtemp(prefix='santa_cost_')
    dis, raw = assemble(a.compiled, d)
    funcs = F.parse_objdump(dis)
    arch = 'x86' if platform.machine() in ('x86_64', 'AMD64') else 'a64'
    prof = F.load_profile(a.profile or ('xeon' if arch == 'x86' else 'm2'))
    sz = sizes(raw)
    todo = []
    for fn, ins in funcs.items():
        if a.func and fn != a.func:
            continue
        loops = F.find_loops(ins, arch)
        for k, (s, e) in enumerate(loops):
            if a.all_loops or k == a.loop:
                if a.all_loops and any(s <= s2 and e2 <= e and (s2, e2) != (s, e) for s2, e2 in loops):
                    continue                          # innermost only
                todo.append((fn, k, ins[s:e + 1]))
    for fn, k, body in todo:
        r = model(body, prof, models, a.trips, sz)
        ch = f'{r["floor_ports"]:.3g} -> {r["floor_model"]:.3g}' if r['floor_model'] != r['floor_ports'] else f'{r["floor_ports"]:.3g}'
        print(f'{fn} loop {k}: {r["instructions"]} instr, {r["fused"]} fused; floor per iteration {ch} cycles '
              f'(binding {r["binding_ports"]}' + (f' -> {r["binding_model"]}' if r['binding_model'] != r['binding_ports'] else '') + ')')
        for kind, text in r['items']:
            print(f'    {kind:11s} {text}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
