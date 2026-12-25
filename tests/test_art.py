# AI-assisted (Claude), human review required.
"""The drawings of santa's help: plain, narrow, only on a terminal, one for every class, and true."""
import os
import re
import subprocess
import sys

import pytest

from santa import art, cli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = {k: v for k, v in vars(art).items() if k.isupper() and isinstance(v, str)}


def santa(*a, on=None):
    env = {k: v for k, v in os.environ.items() if k != 'SANTA_ART'}
    env.update({'PYTHONPATH': ROOT}, **({'SANTA_ART': on} if on is not None else {}))
    r = subprocess.run([sys.executable, '-m', 'santa', *a], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout, r.stderr


@pytest.mark.parametrize('name', ALL)
def test_plain_and_narrow(name):
    a = ALL[name]
    assert a.isascii() and '\t' not in a and art.width(a) < 80
    assert all(l == l.rstrip() for l in a.split('\n'))


def test_every_class_and_command_has_one():
    assert [t for t, _ in art.CLASSES.values()] == [t for t, _ in cli.GROUPS]
    assert not set(art.CLASSES) & set(cli.COMMANDS)                # `santa help WORD` is never ambiguous
    assert set(art.ENGINES) <= set(cli.COMMANDS)
    assert all(art.of_command(c) for c in cli.COMMANDS) and art.of_command('nope') is None


def test_only_on_a_terminal():
    line = art.CEGIS.strip('\n').split('\n')[0]
    assert line not in santa('search', '--help')[1]
    assert line in santa('search', '--help', on='1')[1]
    assert line not in santa('search', '--help', on='0')[1]
    assert santa('--help')[1].startswith('usage: santa')

