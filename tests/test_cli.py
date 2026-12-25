# AI-assisted (Claude), human review required.
"""The front door: help, mistyped commands, missing files, report settings, the queue's status."""
import json
import os
import re
import subprocess
import sys

import pytest

from santa import cli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def santa(*a, cwd=ROOT):
    r = subprocess.run([sys.executable, '-m', 'santa', *a], cwd=cwd, env=dict(os.environ, PYTHONPATH=ROOT), capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout + r.stderr


def test_help_lists_every_command_once():
    doc = open(os.path.join(ROOT, 'santa', '__main__.py')).read().split('\n')[0]
    listed = [c.strip() for c in doc.split('commands: ')[1].split(';')[0].split(',')]
    assert sorted(cli.COMMANDS) == sorted(listed) and len(set(listed)) == len(listed)
    rc, out = santa('--help')
    assert rc == 0 and all(f'\n  {c}' in out for c in listed) and max(map(len, out.split('\n'))) <= 100


def test_one_version_everywhere():
    import pathlib
    import santa as pkg
    from santa import record
    root = pathlib.Path(__file__).resolve().parent.parent
    assert re.search(r'^version = "(.*)"', (root / 'pyproject.toml').read_text(), re.M).group(1) == pkg.__version__ == record.VERSION
    rc, out = santa('--version')
    assert rc == 0 and out.strip() == f'SANTA {pkg.__version__}'
