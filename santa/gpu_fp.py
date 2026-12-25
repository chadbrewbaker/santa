"""santa gpu fp: the floating-point contract of a GPU shader, as a list of operations whose results may legitimately
differ from IEEE arithmetic on the CPU.

AI-assisted (Claude), human review required.

GPU shading languages give implementations freedoms that CPUs (with -ffp-contract=off and no fast math) do not:
  flush      WGSL lets implementations flush f32 subnormal inputs and results to zero; Metal's default fast math
             does too (santa/gpu.py compiles Metal with fast math off, which keeps subnormals on Apple GPUs, but
             WebGPU gives no such switch).
  contract   an a * b + c may be fused into one FMA (one rounding instead of two); neither WGSL nor MSL forbids it.
  divide     division and reciprocals: WGSL allows 2.5 ulp for f32 x / y; Metal's precise division is correctly
             rounded only with fast math off.
  builtin    sqrt, exp, log, pow, sin, cos, ...: accuracy bounds in ulp, not correct rounding.
  f16        half precision anywhere.
An integer-only shader has an empty contract, and bit-equality with the CPU is a fair claim. A shader with any
listed operation must not claim bit-equality: gallery entries with such shaders state a tolerance ("gpu_fp" in
the entry) and the measured differences, and `santa gallery check` refuses them otherwise.
Usage: python -m santa.gpu_fp FILE.wgsl|FILE.metal ...
"""

import re
import sys

FLOAT_TYPES = re.compile(r'\b(f32|f16|half|float[234]?|double|vec[234]<f(32|16)>)\b')
FLOAT_LIT = re.compile(r'(?<![\w.])(\d+\.\d*|\.\d+|\d+e[+-]?\d+)(f|h)?(?![\w])')
BUILTINS = ('sqrt', 'inverseSqrt', 'rsqrt', 'exp', 'exp2', 'log', 'log2', 'pow', 'sin', 'cos', 'tan', 'atan', 'atan2',
            'asin', 'acos', 'sinh', 'cosh', 'tanh', 'length', 'normalize', 'distance')


def contract(src, lang=None):
    """[(kind, line number, text)] for the operations that may differ from CPU IEEE arithmetic."""
    out = []
    code = re.sub(r'//.*', '', src)
    uses_float = bool(FLOAT_TYPES.search(code) or FLOAT_LIT.search(code))
    for n, line in enumerate(code.split('\n'), 1):
        s = line.strip()
        if not s:
            continue
        if re.search(r'\b(f16|half)\b', s):
            out.append(('f16', n, s))
        if not uses_float:
            continue
        floaty = FLOAT_TYPES.search(s) or FLOAT_LIT.search(s) or re.search(r'bitcast<f32>|as_type<float>', s)
        if floaty and re.search(r'[\w)\]]\s*\*\s*[\w(]', s) and re.search(r'[\w)\]]\s*[+-]\s*[\w(]', s):
            out.append(('contract', n, s))
        if floaty and re.search(r'[\w)\]]\s*/\s*[\w(]', s) or re.search(r'/=', s) and floaty:
            out.append(('divide', n, s))
        for b in BUILTINS:
            if re.search(r'\b' + b + r'\s*\(', s):
                out.append(('builtin', n, s)); break
        if floaty and re.search(r'[-+*/]=?', s):
            out.append(('flush', n, s))
    return out


def summary(items):
    kinds = {}
    for k, n, _ in items:
        kinds.setdefault(k, []).append(n)
    return {k: sorted(set(v)) for k, v in kinds.items()}


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    bad = 0
    for f in argv:
        items = contract(open(f).read())
        s = summary(items)
        if not s:
            print(f'{f}: integer only: bit-equality with the CPU is a fair claim')
            continue
        bad += 1
        print(f'{f}: may differ from CPU IEEE arithmetic: ' + '; '.join(f'{k} (lines {", ".join(map(str, v[:8]))}{"..." if len(v) > 8 else ""})' for k, v in s.items()))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
