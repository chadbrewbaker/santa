"""santa slothy_m2: a SLOTHY target for the Apple M2's performance cores, layered on SLOTHY's experimental Apple M1
Firestorm model (slothy/targets/aarch64/apple_m1_firestorm_experimental.py, MIT, used from the user's clone, not
copied).

AI-assisted (Claude), human review required. SLOTHY's Firestorm model marks many entries "guessed" and has no entry
for some instruction forms SANTA's kernels use (a post-incremented `ldr d` or `ldr q`, umlal2). This module
imports that model and adds or overrides entries; each added entry says where its number comes from:
  'assumed'   the closest Firestorm class's number (no measurement yet)
  'measured'  machines/m2_slothy.json (or $SANTA_M2_SLOTHY), from examples/slothy/probe.c's latency and
              throughput microbenchmarks on the M2, cycles calibrated against a dependent `add` chain (1 cycle);
              a measured cycles-per-instruction with every unit busy becomes SLOTHY's per-unit occupancy by
              multiplying with the number of units the model gives the class.
Load as a SLOTHY target: Slothy(aarch64_neon, santa.slothy_m2) once SLOTHY is importable (santa/slothy_bridge.py
puts the clone on sys.path).
"""
import json
import os

from slothy.helper import lookup_multidict
import slothy.targets.aarch64.apple_m1_firestorm_experimental as base
from slothy.targets.aarch64 import aarch64_neon as A
from slothy.targets.aarch64.apple_m1_firestorm_experimental import (  # noqa: F401  (the target interface)
    ExecutionUnit, issue_rate, add_further_constraints, has_min_max_objective, get_min_max_objective, find_class)

# Instruction forms SANTA's kernels use that SLOTHY's AArch64 description lacks, as subclasses of its own classes (so
# its model entries for the parent class apply); the parser's class list is rebuilt to include them.
class vuxtl2(A.VShiftImmediateBasic):
    pattern = "uxtl2 <Vd>.<dt0>, <Va>.<dt1>"
    inputs = ["Va"]
    outputs = ["Vd"]


A.Instruction.all_subclass_leaves = A.all_subclass_leaves(A.Instruction)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEASURED = os.environ.get('SANTA_M2_SLOTHY', os.path.join(ROOT, 'machines', 'm2_slothy.json'))

# class name -> (units, inverse throughput, latency of the first output, provenance); latency of a writeback base
# register (the second output of a post-incremented load) is 1, as for an add.
ADDED = {
    'd_ldr_with_postinc': (ExecutionUnit.LOAD(), 1, 4, 'assumed: Firestorm d_ldr_stack_with_inc'),
    'q_ldr_with_postinc': (ExecutionUnit.LOAD(), 1, 4, 'assumed: Firestorm Ldr_Q'),
    'vumlal2': (ExecutionUnit.V(), 1, 3, 'assumed: Firestorm vumlal'),
}

PROV = {}


def _cls(name):
    return getattr(A, name, None)


def _build():
    eu, it, lat = dict(base.execution_units), dict(base.inverse_throughput), dict(base.default_latencies)
    if os.path.exists(MEASURED):
        meas = json.load(open(MEASURED))
    else:                                                                 # an installed copy: the same record, from the shipped timings
        from santa import timings
        meas = timings.record('slothy')
    def override(d, c, val):
        """give class c its own entry: c is taken out of any key that matches it (a tuple member is dropped; a
        parent class becomes a callable that excludes c), so SLOTHY's lookups stay unambiguous"""
        for k in list(d):
            members = k if isinstance(k, tuple) else (k,)
            if not any(isinstance(x, type) and issubclass(c, x) for x in members):
                continue
            v = d.pop(k)
            new = []
            for x in members:
                if x is c:
                    continue
                if isinstance(x, type) and issubclass(c, x):
                    new.append(lambda inst, x=x: isinstance(inst, x) and not isinstance(inst, c))
                else:
                    new.append(x)
            if new:
                d[tuple(new) if len(new) > 1 else new[0]] = v
        d[c] = val
    def covered(c):                          # the base model already matches c through a parent class
        for k in base.inverse_throughput:
            for kk in (k if isinstance(k, tuple) else (k,)):
                if isinstance(kk, type) and issubclass(c, kk):
                    return True
        return False
    for name, (units, inv, l, prov) in ADDED.items():
        c = _cls(name)
        if c is None or (covered(c) and name not in meas):
            continue
        m = meas.get(name)
        if m:
            n_units = len(units) if isinstance(units, list) else 1
            inv = max(1, round(m['inverse_throughput'] * n_units)) if 'inverse_throughput' in m else inv
            l, prov = m.get('latency', l), f"measured: {m.get('source', 'M2')}"
        override(eu, c, units); override(it, c, inv); override(lat, c, l)
        PROV[name] = prov
    for name, m in meas.items():            # measured overrides of classes the base model already has
        c = _cls(name) or globals().get(name)
        if c is None or name in ADDED or name.startswith('_'):
            continue
        if 'inverse_throughput' in m:
            # the probe measures cycles per instruction with every unit busy; SLOTHY wants cycles one unit is
            # occupied, so multiply by the number of units the model lets the class use
            n_units = 1
            for k, u in eu.items():
                if any(isinstance(x, type) and issubclass(c, x) for x in (k if isinstance(k, tuple) else (k,))):
                    n_units = len(u) if isinstance(u, list) and u and not isinstance(u[0], list) else 1
                    break
            override(it, c, max(1, round(m['inverse_throughput'] * n_units)))
        if 'latency' in m:
            override(lat, c, m['latency'])
        PROV[name] = f"measured: {m.get('source', 'M2')}"
    return eu, it, lat


execution_units, inverse_throughput, default_latencies = _build()


def get_latency(src, out_idx, dst):
    c = find_class(src)
    if out_idx > 0 and c.__name__.endswith('_with_postinc'):
        return 1                                    # the writeback base register
    if c in default_latencies or any(isinstance(k, tuple) and c in k for k in default_latencies):
        latency = lookup_multidict(default_latencies, src, c)
    else:
        return base.get_latency(src, out_idx, dst)
    return latency


def get_units(src):
    units = lookup_multidict(execution_units, src, find_class(src))
    return units if isinstance(units, list) else [units]


def get_inverse_throughput(src):
    return lookup_multidict(inverse_throughput, src, find_class(src))
