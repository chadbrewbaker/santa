"""Where the parts of a clone are when santa is installed from a wheel.

An installed copy (`uv tool install .`) has the Python package and its data; the Lean project (lean/) and the WebAssembly build of
CaDiCaL (web/sat/cadical.wasm) live in the clone. checkout() finds a clone: $SANTA_ROOT, else the directory
above the package (an editable install or `python3 -m santa` from a clone), else the current directory or one
of its parents.
AI-assisted (Claude), human review required.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _is_clone(d):
    return bool(d) and os.path.isfile(os.path.join(d, 'lean', 'lakefile.toml'))


def checkout():
    """The root of a santa clone, or None."""
    env = os.environ.get('SANTA_ROOT')
    if env:
        return os.path.abspath(env) if _is_clone(env) else None
    up = os.path.dirname(HERE)
    if _is_clone(up):
        return up
    d = os.getcwd()
    while True:
        if _is_clone(d):
            return d
        p = os.path.dirname(d)
        if p == d:
            return None
        d = p


def in_checkout(*parts):
    """A path inside the clone, or None without one."""
    root = checkout()
    return os.path.join(root, *parts) if root else None


NO_CLONE = ('this needs the Lean project of a santa clone (lean/), which an installed copy does not have: run from a clone, '
            'or set SANTA_ROOT to one')
