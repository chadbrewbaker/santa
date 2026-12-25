"""python3 -m santa <command> ...   (commands: search, unique, nogo, cost, toys, specs, synth, shuffle, lanes, ladder, window, explore, recur, resolve, rules, ops, grammar, magic, pack, swar, bitcare, tables, transpose, validate, tnum, sanitize, fpexact, fpcert, bench, accept, record; santa --help says what each does)"""
import sys


# a package a command may need, and the name uv knows it by
PACKAGES = {'z3': 'z3-solver', 'numpy': 'numpy', 'unicorn': 'unicorn', 'capstone': 'capstone', 'ortools': 'ortools', 'egglog': 'egglog', 'wasmtime': 'wasmtime', 'highspy': 'highspy'}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        return run(argv)
    except ModuleNotFoundError as e:                                        # say what to install; anything else missing is a fault of ours, shown in full
        if e.name not in PACKAGES:
            raise
        print(f'santa {argv[0]} needs {e.name}: uv run --with {PACKAGES[e.name]} santa {argv[0]} ...', file=sys.stderr)
        return 2
    except FileNotFoundError as e:                                          # a file the user named, or the companion repository of a preset
        if e.filename not in argv and 'advent_of_lean' not in str(e.filename):
            raise
        print(f'santa {argv[0]}: no such file: {e.filename}' + ('' if e.filename in argv else ' (this preset needs advent_of_lean beside santa)'), file=sys.stderr)
        return 2
    except Exception as e:
        if type(e).__name__ != 'Unsupported':                               # an instruction or an operation that a tool does not read
            raise
        print(f'santa {argv[0]}: cannot read this: {e}', file=sys.stderr)
        return 2


def cli_line(cmd):
    from . import cli
    return f'usage: santa {cmd}\n\n' + next(d for _, cs in cli.GROUPS for c, d in cs if c == cmd)


def run(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help') or argv == ['help']:
        from . import art, cli
        art.show(art.BANNER)
        print(cli.overview())
        return 0
    if argv[0] == 'help':
        from . import art, cli
        if argv[1] not in art.CLASSES:
            return run([argv[1], '--help']) if argv[1] in cli.COMMANDS else (print(cli.no_topic(argv[1]), file=sys.stderr) or 2)
        art.show(art.CLASSES[argv[1]][1])
        print(cli.topic(art.CLASSES[argv[1]][0]))
        return 0
    if argv[0] in ('-V', '--version'):
        from . import __version__
        print(f'SANTA {__version__}')
        return 0
    cmd, rest = argv[0], argv[1:]
    if rest[:1] in (['-h'], ['--help']):
        from . import art
        art.show(art.of_command(cmd))
        if cmd in ('resolve', 'transpose', 'specs', 'names'):              # these take no options: say what they do instead of doing it
            print(cli_line(cmd))
            return 0
    from . import names
    rest = names.resolve_argv(cmd, rest)          # problem-name aliases (microwave-oct = day5-oct)
    if cmd in ('search', 'unique', 'nogo', 'specs', 'synth', 'validate', 'resolve', 'ladder', 'rules', 'window', 'recur'):
        try:
            import z3  # noqa: F401
        except ImportError:
            print(f'santa {cmd} needs z3: uv run --with z3-solver santa {cmd} ...')
            return 2
    if cmd in ('search', 'unique', 'nogo'):
        from . import core
        return core.main_search(rest, cmd)
    if cmd == 'cost':
        from . import core
        return core.main_cost(rest)
    if cmd == 'specs':
        from . import core
        return core.main_specs(rest)
    if cmd in ('record', 'toys', 'validate', 'grammar'):
        import importlib
        return importlib.import_module('santa.' + {'grammar': 'grammars'}.get(cmd, cmd)).main(rest)
    if cmd in ('synth', 'lanes', 'ladder', 'ops', 'rules', 'window', 'recur'):
        import importlib
        return importlib.import_module('santa.' + cmd).main(rest)
    if cmd == 'shuffle':
        if rest and rest[0] == 'sat':
            from . import shuffle_sat
            return shuffle_sat.main(rest[1:])
        from . import shuffle
        return shuffle.main(rest)
    if cmd == 'transpose':
        from . import transpose
        return transpose.main(rest)
    if cmd == 'tables':
        from . import tables
        if rest and rest[0] == 'infer':
            return tables.main_infer(rest[1:])
        if rest and rest[0] == 'runtime':
            return tables.main_runtime(rest[1:])
        if rest and rest[0] == 'derive':
            return tables.main_derive(rest[1:])
        return tables.main(rest)
    if cmd in ('tnum', 'swar') and rest and rest[0] == 'loop':
        from . import loopinv
        return loopinv.main(rest[1:], f'santa {cmd} loop')
    if cmd in ('fpcert', 'tnum', 'bitcare'):
        import importlib
        return importlib.import_module('santa.' + cmd).main(rest)
    if cmd == 'fpexact':
        from . import fpexact
        return fpexact.main(rest)
    if cmd == 'sanitize':
        from . import sanitize
        return sanitize.main(rest)
    if cmd == 'bench':
        from . import bench
        return bench.main(rest)
    if cmd == 'accept':
        from . import accept
        return accept.main(rest)
    if cmd == 'resolve':
        from . import resolve
        return resolve.main(rest)
    if cmd == 'swar':
        from . import swar
        return swar.main(rest)
    if cmd == 'magic' and '--divisors' in rest:
        from . import numth
        return numth.main_divisors([x for x in rest if x != '--divisors'])
    if cmd in ('magic', 'pack'):
        from . import numth
        return getattr(numth, 'main_' + cmd)(rest)
    if cmd in ('explore',):
        import importlib
        return importlib.import_module('santa.' + cmd).main(rest)
    from . import cli
    print(cli.unknown(cmd), file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main())
