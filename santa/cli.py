"""What the command line shares: the grouped help, close matches for a mistyped command, one-line errors for missing
files and tools, the Lean flags, and the settings line every proof report starts with.
AI-assisted (Claude), human review required."""
import argparse
import difflib
import os
import platform
import shutil
import subprocess

GROUPS = [
    ('Start here', [
        ('search', 'the shortest program that meets a spec'),
        ('unique', 'every program of the least length'),
        ('nogo', 'show that no program of N instructions exists in a grammar'),
        ('cost', 'cycle floors from measured port tables'),
        ('toys', 'rerun the bag of toys (the release gate)'),
        ('specs', 'the registered specs and op sets')]),
    ('Searching for programs', [
        ('synth', 'counterexample-guided synthesis with z3'),
        ('shuffle', 'shortest SIMD shuffle sequences'),
        ('lanes', 'exhaustive NEON 8-bit lane searches'),
        ('ladder', 'one spec at every instruction-set rung'),
        ('window', 'shorter code for short stretches of assembly, NEON too'),
        ('explore', 'compiler output and its shorter version side by side, in Compiler Explorer'),
        ('recur', 'shorter loop-carried paths'),
        ('resolve', 're-solve constants after removing masks'),
        ('rules', 'rewrites kept as proved rules'),
        ('ops', 'the op table every search uses'),
        ('grammar', 'instruction models checked against the hardware')]),
    ('Constants and bit tricks', [
        ('magic', 'multipliers that replace a division'),
        ('pack', 'combine fields with one multiply'),
        ('swar', 'prove a SWAR program exact by bounds'),
        ('bitcare', 'simplify a bitwise kernel on a care set'),
        ('tables', 'check lookup tables against their specs'),
        ('transpose', 'shuffle bounds for transposes')]),
    ('Checking correctness', [
        ('validate', 'prove an assembly block computes its spec'),
        ('tnum', 'known-bits abstract interpretation'),
        ('sanitize', 'ASan and UBSan runs, each finding once'),
        ('fpexact', 'floating-point closed forms, proved exact'),
        ('fpcert', 'floating-point rounding rules by binade')]),
    ('Measuring and deciding', [
        ('bench', 'interleaved before/after timing jobs'),
        ('accept', 'faster, slower or undecided, with the confidence')]),
    ('Projects and records', [
        ('record', 'read or check a result record')])]
COMMANDS = [c for _, cs in GROUPS for c, _ in cs]


def overview():
    from . import art
    out = ['usage: santa COMMAND ...      (or python3 -m santa COMMAND ...)', '       santa COMMAND --help   its options', '       santa help TOPIC       one class of commands; the topics are',
           '         ' + ', '.join(art.CLASSES), '       santa --version        which SANTA this is', '']
    for title, cs in GROUPS:
        out += [title] + [f'  {c:<13}{d}' for c, d in cs] + ['']
    return '\n'.join(out).rstrip()


def topic(title):
    """one class of commands"""
    from . import art
    word = next(w for w, (t, _) in art.CLASSES.items() if t == title)
    here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests', 'howto', f'test_{word}.py')
    more = [f'Each one at work, on small inputs: {os.path.relpath(here) if os.path.exists(here) else "tests/howto/test_" + word + ".py in the repository"}']
    return '\n'.join([title] + [f'  {c:<13}{d}' for c, d in dict(GROUPS)[title]] + ['', 'santa COMMAND --help lists the options of one.'] + more)


def no_topic(word):
    from . import art
    near = difflib.get_close_matches(word, [*art.CLASSES, *COMMANDS], n=3, cutoff=0.6)
    return f'santa help: no topic or command called {word}' + (f' (did you mean {" or ".join(near)}?)' if near else '') + '\nTopics: ' + ', '.join(art.CLASSES)


def unknown(cmd):
    near = difflib.get_close_matches(cmd, COMMANDS, n=3, cutoff=0.6)
    return f'santa: unknown command: {cmd}' + (f' (did you mean {" or ".join(near)}?)' if near else '') + '\nsanta --help lists the commands.'


def need_files(cmd, files):
    """stop with one line if a file is missing or is a folder"""
    for f in files:
        if os.path.isdir(f):
            raise SystemExit(f'{cmd}: {f} is a folder, not a file')
        if not os.path.exists(f):
            raise SystemExit(f'{cmd}: no such file: {f}')


def find_lean():
    home = os.path.expanduser('~/.elan/bin/lean')
    return shutil.which('lean') or (home if os.path.exists(home) else 'lean')


def lean_flags(ap, dest='lean', old=True):
    """--lean-exe and --lean-path, the same on every proof tool. old: --lean still names the executable (scripts use it;
    under `santa simplify` that word selects the mode, so there it cannot)."""
    ap.add_argument(*(('--lean-exe', '--lean') if old else ('--lean-exe',)), dest=dest, default=find_lean(), metavar='LEAN',
                    help='the Lean executable (default: lean on PATH, else ~/.elan/bin/lean)' + ('; --lean is the older spelling' if old else ''))
    ap.add_argument('--lean-path', default=os.environ.get('LEAN_PATH', ''), help='LEAN_PATH for imports: the .lake/build/lib/lean folders, '
                    'colon-separated')


def need_lean(exe):
    if not shutil.which(exe):
        raise SystemExit(f'MISSING TOOL: lean ({exe} not found; pass --lean-exe)')


_VERSION = {}


def lean_version(exe):
    if exe not in _VERSION:
        try:
            v = subprocess.run([exe, '--version'], capture_output=True, text=True, timeout=60).stdout
            _VERSION[exe] = v.split('version ', 1)[1].split(',')[0].strip() if 'version ' in v else 'unknown'
        except (OSError, subprocess.SubprocessError):
            _VERSION[exe] = 'unknown'
    return _VERSION[exe]


def settings(lean, **more):
    """what a report needs for its numbers to be compared with another's"""
    from . import __version__
    return {'santa': __version__, 'lean': lean_version(lean), 'machine': f'{platform.system()} {platform.machine()}', **more}


def settings_line(s):
    if not s:
        return 'Settings: not recorded (a report from before 2026-12-21).'
    return 'Settings: ' + '; '.join(f'{k.replace("_", " ")} {v}' for k, v in s.items()) + '.'
