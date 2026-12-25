"""SANTA's Lean rules (AGENTS.md: no sorry, no native_decide, standard axioms only), enforced.

The source scan runs everywhere. With a Lean toolchain (elan), `lake build` builds every module that
`Santa.lean` imports, every file under lean/Santa/ must be imported (so none escapes the build), and
lean/AxiomCheck.lean checks the axioms of every declaration.
AI-assisted (Claude), human review required.
"""
import os
import re
import shutil
import subprocess

import pytest

LEAN = os.path.join(os.path.dirname(__file__), '..', 'lean')
FORBIDDEN = ('sorry', 'native_decide', 'ofReduceBool', 'decide!')


def strip(text):
    """Lean source without comments (nested /- -/ and --) and string literals."""
    out, i, n, depth = [], 0, len(text), 0
    while i < n:
        if text.startswith('/-', i):
            depth += 1; i += 2; continue
        if depth and text.startswith('-/', i):
            depth -= 1; i += 2; continue
        if depth:
            i += 1; continue
        if text.startswith('--', i):
            j = text.find('\n', i); i = n if j < 0 else j; continue
        if text[i] == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == '\\' else 1
            out.append('""'); i = j + 1; continue
        out.append(text[i]); i += 1
    return ''.join(out)


def violations(text):
    code = strip(text)
    found = [w for w in FORBIDDEN if re.search(r'(?<![\w.])' + re.escape(w) + r'(?![\w])', code)]
    if re.search(r'\bby\s+admit\b|^\s*admit\s*$', code, re.M):     # the tactic (a field may be named admit)
        found.append('admit')
    if re.search(r'^\s*(private\s+|protected\s+)?axiom\s', code, re.M):
        found.append('axiom declaration')
    return found


def sources():
    for root, _, files in os.walk(os.path.join(LEAN, 'Santa')):
        for f in files:
            if f.endswith('.lean'):
                yield os.path.join(root, f)


def test_scanner_sees_through_comments():
    assert violations('/- sorry, native_decide -/\n-- admit\ntheorem t : True := trivial\n') == []
    assert violations('theorem t : 1 = 1 := by native_decide') == ['native_decide']
    assert violations('theorem t : False := sorry') == ['sorry']
    assert violations('axiom cheat : False') == ['axiom declaration']
    assert violations('def s := "sorry"') == []
    assert violations('structure P where\n  admit : Nat') == []
    assert violations('theorem t : False := by admit') == ['admit']


def test_no_forbidden_proof_terms():
    bad = {os.path.relpath(p, LEAN): v for p in sources() if (v := violations(open(p).read()))}
    assert not bad, bad


def test_every_module_is_imported():
    imports = set(re.findall(r'^import (Santa\.\w+)', open(os.path.join(LEAN, 'Santa.lean')).read(), re.M))
    mods = {'Santa.' + os.path.basename(p)[:-5] for p in sources()}
    assert mods <= imports, sorted(mods - imports)


def lake():
    p = shutil.which('lake') or os.path.expanduser('~/.elan/bin/lake')
    return p if os.path.exists(p) else None


@pytest.mark.skipif(not lake(), reason='no Lean toolchain')
def test_lean_builds_with_standard_axioms_only():
    r = subprocess.run([lake(), 'build'], cwd=LEAN, capture_output=True, text=True, timeout=3600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    r = subprocess.run([lake(), 'env', 'lean', 'AxiomCheck.lean'], cwd=LEAN, capture_output=True, text=True,
                       timeout=3600)
    assert r.returncode == 0 and 'use only propext' in r.stdout, r.stdout[-3000:] + r.stderr[-2000:]
