# AI-assisted (Claude), human review required.
"""What the how-to tests share: `santa('magic --div 10 --max 99')` runs that command in an empty folder and gives back what it printed.

    santa('COMMAND ...')            the test fails unless the command ends with status 0
    santa('COMMAND ...', status=1)  a "no" is an answer too: many commands end with 1 when the claim is false
    santa.file('mine.py', '...')    put a file in the folder first
    santa.arm('prog', '...C...')    compile a static AArch64 Linux program there, for the tools that run one instruction by instruction
                                    (each loop stays as written, not unrolled or vectorized, so that its iterations can be counted)

{repo} in a command stands for the top folder of this repository. A test whose command needs a tool that is not installed is skipped."""
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import textwrap

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NOT_INSTALLED = re.compile(r'MISSING TOOL: .*|santa \S+ needs [\w-]+: uv run --with .*|SLOTHY not found.*|no \w+ backend.*')


class Santa:
    def __init__(self, folder):
        self.folder = folder

    def __call__(self, command, status=0, timeout=170):
        argv = [a.replace('{repo}', REPO) for a in shlex.split(command)]
        env = dict(os.environ, PYTHONPATH=REPO, SANTA_ART='0')
        r = subprocess.run([sys.executable, '-m', 'santa', *argv], cwd=self.folder, env=env, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        missing = NOT_INSTALLED.search(r.stdout) if r.returncode else None
        if missing:
            pytest.skip(missing.group(0)[:100])
        assert r.returncode == status, f'santa {command}\nended with status {r.returncode}, not {status}:\n{r.stdout[-3000:]}'
        return r.stdout

    def file(self, name, text):
        (self.folder / name).write_text(textwrap.dedent(text).lstrip('\n'))
        return name

    def read(self, name):
        return (self.folder / name).read_text()

    def cc(self, name, source, flags='-O2'):
        """compile C for this machine"""
        cc = shutil.which('cc') or pytest.skip('no C compiler')
        self.file(name + '.c', source)
        subprocess.run([cc, *flags.split(), name + '.c', '-o', name, '-lm'], cwd=self.folder, check=True)
        return './' + name

    def arm(self, name, source):
        from santa import rediscover
        try:
            cc = rediscover.arm_cc()
        except (SystemExit, Exception) as e:
            pytest.skip(f'no compiler for static AArch64 Linux programs: {e}')
        self.file(name + '.c', source)
        subprocess.run([*(cc if isinstance(cc, list) else shlex.split(cc)), '-O2', '-fno-tree-vectorize', '-fno-unroll-loops', '-g', '-static', name + '.c', '-o', name], cwd=self.folder, check=True)
        return './' + name

    def run_on_arm(self, name, source):
        """compile C with AArch64 assembly in it and run it: on this CPU if it is one, else on an emulator. What it printed"""
        if platform.machine() in ('arm64', 'aarch64'):
            return subprocess.run([self.cc(name, source)], cwd=self.folder, check=True, capture_output=True, text=True).stdout
        return self(f'emu {self.arm(name, source)}')


@pytest.fixture
def santa(tmp_path):
    return Santa(tmp_path)


@pytest.fixture
def lean():
    """for the commands that measure or check Lean"""
    from santa import cli
    exe = cli.find_lean()
    if not (shutil.which(exe) or os.path.exists(exe)):
        pytest.skip('Lean is not installed (https://lean-lang.org/install)')
    return exe
