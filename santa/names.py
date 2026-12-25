"""santa names: timeless names for the presets.  AI-assisted (Claude), human review required.

The twelve problems of Advent of Lean (Advent of Code 2026) have names that do not date: Tally, Rainbow, Forest,
Barcode, Microwave, Airfield, Map, Password, Circuit, Robots, Register, Workshop (days 1 to 12). Every preset
whose name starts with a day (`day5-oct`, `day05-sum`, `d02-rot`, `day1-ids`) also answers to the problem's
name with the same suffix (`microwave-oct`, `microwave-sum`, `rainbow-rot`, `tally-ids`), on every command;
the old names keep working. `santa names [COMMAND]` lists them.

    santa names                 every preset with a day in its name, by command, with its alias
    santa names swar            one command's
"""
import re
import sys

PROBLEMS = {1: 'tally', 2: 'rainbow', 3: 'forest', 4: 'barcode', 5: 'microwave', 6: 'airfield', 7: 'map',
            8: 'password', 9: 'circuit', 10: 'robots', 11: 'register', 12: 'workshop'}
DAY_OF = {v: k for k, v in PROBLEMS.items()}
DAYNAME = re.compile(r'^(?:day|d)0?(\d{1,2})[-_](.+)$', re.I)
ALIAS = re.compile(r'^(' + '|'.join(PROBLEMS.values()) + r')-(.+)$')


def alias_of(name):
    """the problem-name alias of a day-named preset, or None"""
    m = DAYNAME.match(name)
    if m and int(m.group(1)) in PROBLEMS:
        return f'{PROBLEMS[int(m.group(1))]}-{m.group(2)}'
    return None


def presets():
    """{command: [preset names]} of the commands that take a preset by name"""
    import importlib
    out = {}

    def grab(cmd, mod, *attrs):
        try:
            m = importlib.import_module('santa.' + mod)
        except Exception:
            return
        names = set()
        for a in attrs:
            names |= set(getattr(m, a, {}) or {})
        out.setdefault(cmd, set()).update(names)
    grab('swar', 'swar', 'FORMS', 'EXAMPLES', 'TAGS', 'LANES')
    grab('synth', 'synth', 'SPECS')
    grab('wasm', 'synth', 'SPECS')
    grab('tv', 'tv', 'PRESETS')
    grab('tv', 'tv_x86', 'PRESETS')
    grab('shuffle', 'shuffle', 'PRESETS')
    grab('lift', 'lift', 'PRESETS')
    grab('fpexact', 'fpexact', 'PRESETS')
    grab('tables', 'tables', 'CHECKS', 'RUNTIME_SPECS')
    grab('numth', 'numth', 'EXAMPLES')
    return {k: sorted(v) for k, v in out.items()}


def resolve_argv(cmd, argv):
    """argv with each problem-name alias replaced by the preset it names (for this command, else any)"""
    if not any(ALIAS.match(a) for a in argv):
        return argv
    table = presets()
    mine = table.get(cmd, [])
    every = sorted({n for v in table.values() for n in v})
    rev = {}
    for n in mine + every:
        al = alias_of(n)
        if al and al not in rev:
            rev[al] = n
    return [rev.get(a, a) if ALIAS.match(a) else a for a in argv]


def main(argv):
    table = presets()
    want = argv[0] if argv else None
    print(__doc__.split('\n\n')[1].strip() if not want else f'presets of santa {want} with a problem-name alias:')
    for cmd, names in sorted(table.items()):
        if want and cmd != want:
            continue
        rows = [(alias_of(n), n) for n in names if alias_of(n)]
        if not rows:
            continue
        print(f'\nsanta {cmd}:')
        for al, n in rows:
            print(f'  {al:32s} = {n}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
