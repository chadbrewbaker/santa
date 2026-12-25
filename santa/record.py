"""Result records: one JSON object per answer, so a result can be audited and re-run.

A record holds what was asked (command, spec name, doc, and a hash of the spec's code and parameters), the
grammar searched (ops, width, its size per length), the answer with its evidence label, and the versions of
everything that produced it (santa, Python, z3, the machine). The spec hash is SHA-256 over the source of the
spec's functions and its scalar fields, so an edit to the spec changes it.

    python3 -m santa record show FILE.json       print a record
    python3 -m santa record check FILE.json      re-hash the spec: does the record still describe it?
AI-assisted (Claude), human review required.
"""
import hashlib
import inspect
import json
import platform
import sys
import time

from . import __version__ as VERSION

SCHEMA = 'santa.result/1'


def spec_hash(spec):
    h = hashlib.sha256()
    for k in sorted(spec):
        v = spec[k]
        if callable(v):
            try:
                src = inspect.getsource(v)
            except (OSError, TypeError):
                src = repr(v)
            h.update(f'{k}=fn:{src}\n'.encode())
        elif isinstance(v, (int, str, float, bool, list, tuple)) or v is None:
            h.update(f'{k}={v!r}\n'.encode())
    return h.hexdigest()


def versions():
    out = {'santa': VERSION, 'python': platform.python_version(), 'machine': f'{platform.system()} {platform.machine()}'}
    try:
        import z3
        out['z3'] = z3.get_version_string()
    except ImportError:
        out['z3'] = None
    return out


def make(command, name, spec, grammar, answer, argv=()):
    ans = {k: v for k, v in answer.items() if k != 'log'}
    return {'schema': SCHEMA, 'command': command, 'argv': list(argv),
            'spec': {'name': name, 'doc': spec.get('doc', ''), 'hash': spec_hash(spec)},
            'grammar': grammar, 'answer': ans,
            'evidence': ans.get('evidence') or ('searched' if ans.get('nogo') else None),
            'versions': versions(), 'date': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}


def write(path, rec):
    with open(path, 'w') as f:
        json.dump(rec, f, indent=1, sort_keys=False)
        f.write('\n')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2 or argv[0] not in ('show', 'check'):
        print(__doc__.strip()); return 0 if argv[:1] in (['-h'], ['--help']) else 2
    rec = json.load(open(argv[1]))
    if argv[0] == 'show':
        print(json.dumps(rec, indent=1)); return 0
    from .core import load_spec
    name, spec = load_spec(rec['spec']['name'])
    now = spec_hash(spec)
    if now == rec['spec']['hash']:
        print(f'{argv[1]}: the spec {name} is unchanged since the record ({now[:12]})'); return 0
    print(f'{argv[1]}: the spec {name} has CHANGED since the record ({rec["spec"]["hash"][:12]} -> {now[:12]})')
    return 1
