# AI-assisted (Claude), human review required.
"""Without z3 or numpy a command says how to run it with them; it does not print a traceback."""
import os
import subprocess
import sys

import pytest

from santa import __main__ as M, cli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIDE = "import sys\nfor m in ('z3', 'numpy'): sys.modules[m] = None\nfrom santa.__main__ import main\n" \
       "for c in sys.argv[1:]:\n    try: r = main([c, '--help'])\n    except SystemExit as e: r = e.code\n    print('=', c, r, flush=True)\n"


def test_a_fault_of_ours_is_not_hidden(monkeypatch):
    def broken(argv):
        raise ModuleNotFoundError("No module named 'santa.nowhere'", name='santa.nowhere')
    monkeypatch.setattr(M, 'run', broken)
    with pytest.raises(ModuleNotFoundError):
        M.main(['list'])
