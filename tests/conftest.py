# AI-assisted (Claude), human review required.
"""A test that stops because an optional tool is not installed is skipped, not failed.

santa's commands end with SystemExit('MISSING TOOL: name ...') when a tool such as wabt is absent. Only that message
is turned into a skip, with the tool's name as the reason; every other SystemExit still fails the test."""
import os

import pytest

if os.environ.get('PYTEST_XDIST_WORKER'):           # the tests already use the cores: searches take one each (santa/par.py)
    os.environ.setdefault('SANTA_JOBS', '1')


@pytest.hookimpl(hookwrapper=True)
def pytest_pyfunc_call(pyfuncitem):
    outcome = yield
    exc = outcome.excinfo[1] if outcome.excinfo else None
    if isinstance(exc, SystemExit) and str(exc).startswith('MISSING TOOL'):
        outcome.force_exception(pytest.skip.Exception(str(exc).splitlines()[0]))
