"""santa toys: rerun the bag of toys (docs/TOYS.md) and compare with the expected results. The release gate.

    python3 -m santa toys                 every toy that runs in under a minute
    python3 -m santa toys --full          and the long ones (toy 1, about 5 minutes)
    python3 -m santa toys --only 6 8      some toys
    python3 -m santa toys --out DIR       also write one JSON result record per toy into DIR
    python3 -m santa toys --in-process    run each toy inside this Python, not as a subprocess (always so where
                                          there are no subprocesses: Pyodide in a browser)

Each toy is a santa command and the lines its output must contain (santa/toys/expected.json). A toy that
needs z3 fails, not skips, when z3 is missing, unless --allow-missing: a clean clone has to prove every claim.
Exit status 0 only if every toy that ran passed. AI-assisted (Claude), human review required.
"""
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    return json.load(open(os.path.join(HERE, 'expected.json')))['toys']


def have(mod):
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


NO_SUBPROCESS = sys.platform == 'emscripten'


def run_inprocess(argv):
    """santa <argv> in this Python: (exit status, what it printed)"""
    from .. import __main__ as M
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            code = M.main(list(argv))
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return (code or 0), buf.getvalue()


def run_toy(t, timeout=3600, inprocess=None):
    t0 = time.time()
    if inprocess or (inprocess is None and NO_SUBPROCESS):
        code, out = run_inprocess(t['argv'])
    else:
        r = subprocess.run([sys.executable, '-m', 'santa', *t['argv']], capture_output=True, text=True,
                           timeout=timeout, cwd=os.path.dirname(os.path.dirname(HERE)))
        code, out = r.returncode, r.stdout + r.stderr
    missing = [e for e in t['expect'] if e not in out]
    return {'id': t['id'], 'toy': t['toy'], 'argv': t['argv'], 'ok': not missing and code in (0, 1),
            'missing': missing, 'exit': code, 'seconds': round(time.time() - t0, 1), 'output': out}


def main(argv=None):
    ap = argparse.ArgumentParser(prog='santa toys')
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--only', nargs='+')
    ap.add_argument('--out')
    ap.add_argument('--allow-missing', action='store_true', help='skip toys whose dependencies (z3) are missing')
    ap.add_argument('--in-process', action='store_true', help='run the toys in this Python, not as subprocesses')
    a = ap.parse_args(argv)
    from ..record import versions
    toys = load()
    if a.only:
        toys = [t for t in toys if t['id'] in a.only or t['id'].rstrip('ab') in a.only]
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    passed = failed = skipped = 0
    for t in toys:
        if t.get('full') and not a.full and not a.only:
            print(f'  toy {t["id"]:4s} {t["toy"]}: skipped (long: --full; {t.get("note", "")})'); skipped += 1
            continue
        miss = [m for m in t.get('needs', []) if not have(m)]
        if miss:
            if a.allow_missing:
                print(f'  toy {t["id"]:4s} {t["toy"]}: skipped (needs {", ".join(miss)})'); skipped += 1
            else:
                print(f'  toy {t["id"]:4s} {t["toy"]}: FAIL (needs {", ".join(miss)}, not installed)'); failed += 1
            continue
        res = run_toy(t, inprocess=a.in_process or None)
        if res['ok']:
            passed += 1
            print(f'  toy {t["id"]:4s} {t["toy"]}: pass ({res["seconds"]} s)')
        else:
            failed += 1
            print(f'  toy {t["id"]:4s} {t["toy"]}: FAIL ({res["seconds"]} s; exit {res["exit"]})')
            for m in res['missing']:
                print(f'      missing: {m}')
        if a.out:
            res['versions'] = versions()
            res['date'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            json.dump(res, open(os.path.join(a.out, f'toy{t["id"]}.json'), 'w'), indent=1)
    print(f'{passed} passed, {failed} failed, {skipped} skipped')
    return 0 if failed == 0 else 1
