"""The synthesis search in parts, on every core. AI-assisted (Claude), human review required.

A question such as "is there a program of 3 instructions?" is split by the opcodes of the first instructions: every
program has some first opcode, so the parts cover the whole space, and if each part has none the length has none. A
part whose opcode is known is a much smaller formula (one operation, not a choice of all of them), so splitting pays
even on one core: Day 8's 16-bit jump at length 3 took z3 over five minutes whole, and seconds in parts.

Parts are made only where they are needed. A length first gets WARM seconds whole, as it always did, so easy
questions cost nothing extra and give the same program as before. After that each part gets a few seconds; one that
does not finish is split again: by its next opcode, then by its operands, then by its constants two bits at a time. Inputs
that broke a candidate in one part are handed to every part started later. With three or more workers one of them stays
on the whole question, in case that is the quicker way after all.

A refutation does not depend on the number of cores. When programs of the least length exist, which one is found
first can: use --jobs 1 for the same one each time.

SANTA_JOBS=N or --jobs N sets the number of worker processes. The default is one per core the process may use, fewer
if memory is short (0.5 GB each); 1 where there are no processes (the browser page). Workers are plain
subprocesses, not multiprocessing, so a script that calls santa needs no `if __name__ == '__main__'`; they run at a lower
priority and exit when the parent does.
"""
import atexit
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import threading
import time

WARM = 2.0                                     # seconds a length is tried whole before it is split
PART = 1.0                                     # seconds for a part with one opcode fixed
GROW = 1.2                                     # ... and this times more for each further split. For Day 8's jump at length 3
                                               # 1 / 1.2 / 1.5 need 107 / 131 / 116 s of CPU, and 8 / 12 / 18 s however many cores
WHOLE_FROM = 3                                 # with this many workers, one stays on the whole question
GB_EACH = 0.5                                  # memory allowed for each worker (about 130 MB seen)
HARD = ('mul', 'mla', 'mls', 'mulhu', 'pmulb', 'dot4', 'gf2aff', 'ternlog', 'shl', 'shr', 'sar', 'shlm', 'shrm', 'sarm', 'rotl', 'rotr')
READS_C = {'dot4', 'ternlog', 'gf2aff', 'shli', 'shri', 'sari', 'sli', 'sri', 'usra'}          # ops that read their constant whatever their operands are
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _memory_gb():
    try:
        for l in open('/proc/meminfo'):
            if l.startswith('MemAvailable'):
                return int(l.split()[1]) / 2 ** 20
    except OSError:
        pass
    try:
        return os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 2 ** 30
    except (ValueError, OSError, AttributeError):
        return None


def jobs():
    """worker processes to use: SANTA_JOBS, else one per core available to this process, as memory allows"""
    if sys.platform in ('emscripten', 'wasi'):
        return 1
    v = os.environ.get('SANTA_JOBS')
    if v:
        try:
            return max(1, int(v))
        except ValueError:
            raise SystemExit(f'SANTA_JOBS={v!r}: expected a number')
    n = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    m = _memory_gb()
    return max(1, min(n, int(m / GB_EACH)) if m else n)


def add_flag(ap):
    ap.add_argument('--jobs', '-j', type=int, metavar='N', help='worker processes for the search (default: one per core, as '
                    'memory allows; also SANTA_JOBS). 1 gives the same program every time when several exist')


def use_flag(a):
    if getattr(a, 'jobs', None):
        os.environ['SANTA_JOBS'] = str(max(1, a.jobs))


# ---------------------------------------------------------------- one part, in whichever process

def _hard_last(ops):
    """opcode numbers with the slow ones at the end: the stack takes them first, so one slow part is not left for last"""
    return sorted(range(len(ops)), key=lambda i: (ops[i] in HARD, -i))


def split(spec, fixed, L, ops, W, must=None, lat=None, needless=0):
    """the parts of a part, by its next undecided choice: an opcode; then the operands of all instructions together
    (every wiring that Synth's own rules allow, listed by z3 from those rules); then the constants that are read, two
    bits at a time, shift amounts first. [] when nothing is left to split by."""
    if len(fixed) < L:
        return [fixed + (o,) for o in _hard_last(ops)]
    from . import synth
    if len(fixed) == L:
        q, out = synth.Synth(spec, L, ops, W, None, None, True, must, fixed, lat, needless), []
        while (w := q.wiring()) is not None:
            out.append(fixed + w)
        return out
    known = {f[:3]: f[3] for f in fixed[L:]}
    shift = [k for k in range(L) if ops[fixed[k]] in ('shli', 'shri', 'sari', 'sli', 'sri', 'usra')]
    rest = [k for k in range(L) if k not in shift and (ops[fixed[k]] in READS_C or -1 in (known['av', k, None], known['bv', k, None]) or
                                                   ops[fixed[k]] in synth.TERNARY and known['dv', k, None] == -1)]
    for k in shift + rest:
        for low in range(0, W.bit_length() - 1 if k in shift else W, 2):
            if ('cv', k, low) not in known:
                return [fixed + (('cv', k, low, v),) for v in range(2 ** min(2, W - low))]
    return []


def depth(fixed, L):
    """how many times a part was split"""
    return len(fixed) if len(fixed) <= L else L + 1 + sum(f[0] == 'cv' for f in fixed[L:])


def solve_part(spec, L, ops, W, fixed, examples, limit, must=None, lat=None, needless=0):
    """CEGIS inside one part: ('none' | 'found' | 'late', program or None, new failing inputs, for 'late' its parts).
    limit in seconds, or None"""
    from . import synth
    q = synth.Synth(spec, L, ops, W, None, None, True, must, fixed, lat, needless)
    for x in examples:
        q.add_example(x)
    end, new = None if limit is None else time.time() + limit, []
    while True:
        prog = q.solve_within(None if end is None else end - time.time())
        if prog is None:
            return 'none', None, new, None
        if prog == 'unknown':
            return 'late', None, new, split(spec, fixed, L, ops, W, must, lat, needless) if fixed else None
        cex = synth.verify(spec, prog, W)
        if cex is None:
            return 'found', prog, new, None
        new.append(tuple(cex))
        q.add_example(tuple(cex))


def list_part(spec, L, ops, W, fixed, examples, limit, most):
    """every program of one part: (programs, complete). limit: seconds per solver call, or None"""
    from . import synth
    q = synth.Synth(spec, L, ops, W, None, None, True, None, fixed)
    q.one_form_each()
    for x in examples:
        q.add_example(x)
    out = []
    while len(out) < most:
        prog = q.solve_within(limit)
        if prog is None:
            return out, True
        if prog == 'unknown':
            return out, False
        cex = synth.verify(spec, prog, W)
        if cex is not None:
            q.add_example(tuple(cex))
            continue
        out.append(prog)
        q.block_last()
    return out, False


# ---------------------------------------------------------------- the worker process

def _table_spec(head, path):
    """the spec as the worker sees it: the lane function is a table over the domain (a spec's own function may be a
    lambda in a user's file, which cannot be sent)"""
    rows = pickle.load(open(path, 'rb'))
    f = dict(rows)
    return dict(head, py=lambda *x: f[x], domain=lambda: (x for x, _ in rows))


def worker():
    out = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)                                  # nothing else may write into the replies
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl-C is the parent's to handle: it ends the workers
    try:
        os.nice(5)
    except OSError:
        pass
    import queue
    inbox = queue.Queue()

    def read():                                    # the parent closing the pipe, or dying, ends a solver call too
        try:
            while True:
                inbox.put(pickle.load(sys.stdin.buffer))
        except (EOFError, pickle.UnpicklingError, OSError):
            os._exit(0)
    threading.Thread(target=read, daemon=True).start()
    spec = path = None
    while True:
        kind, head, p, args = inbox.get()
        if p != path:
            spec, path = _table_spec(head, p), p
        try:
            r = ('ok', (solve_part if kind == 'solve' else list_part)(spec, *args))
        except BaseException as e:                 # the parent raises it: a part must never be lost
            r = ('error', f'{type(e).__name__}: {e}')
        pickle.dump(r, out)
        out.flush()


class Worker:
    def __init__(self):
        code = f'import sys; sys.path.insert(0, {ROOT!r}); from santa import par; par.worker()'
        self.p = subprocess.Popen([sys.executable, '-c', code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def ask(self, *msg):
        pickle.dump(msg, self.p.stdin)
        self.p.stdin.flush()
        return pickle.load(self.p.stdout)

    def stop(self):
        self.p.kill()
        for f in (self.p.stdin, self.p.stdout):
            try:
                f.close()
            except OSError:
                pass
        self.p.wait()


_IDLE, _LOCK = [], threading.Lock()                # workers kept between questions: starting one costs a z3 import


def _take():
    while True:
        with _LOCK:
            if not _IDLE:
                return None
            w = _IDLE.pop()
        if w.p.poll() is None:
            return w
        w.stop()


def _stop_idle():
    with _LOCK:
        ws, _IDLE[:] = list(_IDLE), []
    for w in ws:
        w.stop()


atexit.register(_stop_idle)


class Shared:
    """the domain and its answers, written once per search for the workers to read"""

    def __init__(self, spec, dom):
        self.head = {k: v for k, v in spec.items() if k in ('inputs', 'width', 'care', 'outputs')}
        fd, self.path = tempfile.mkstemp(prefix='santa_spec_', suffix='.pickle')
        with os.fdopen(fd, 'wb') as fh:
            pickle.dump([(tuple(x), spec['py'](*x)) for x in dom], fh)

    def close(self):
        try:
            os.unlink(self.path)
        except OSError:
            pass


def _run(tasks, step, n, shared, local):
    """Work through tasks (the last one first) on n workers. step(task, reply) returns (more tasks, stop?). local(kind,
    args) answers in this process when n is 1. Returns when nothing is left or step says stop; workers still busy are then
    killed. A worker that dies (out of memory, say) hands its task to the others; when all have died that is an error."""
    if n <= 1:
        while tasks:
            t = tasks.pop()
            more, stop = step(t, local(t[0], t[1]()))
            tasks[:0] = more                   # after the parts already waiting: wide before deep
            if stop:
                return
        return
    cv = threading.Condition()                     # guards everything below, and tasks
    st = {'busy': 0, 'over': False, 'error': None, 'serving': n, 'answered': False}
    working = set()                                # workers with a question in them

    def serve():
        w = None
        try:
            while True:
                with cv:
                    while not tasks and st['busy'] and not st['over']:
                        cv.wait()
                    if st['over'] or not tasks:
                        break
                    t = tasks.pop()
                    st['busy'] += 1
                    args = t[1]()
                w = w or _take() or Worker()
                with cv:
                    if st['over']:
                        break
                    working.add(w)
                try:
                    reply = w.ask(t[0], shared.head, shared.path, args)
                except (EOFError, OSError, ValueError, pickle.UnpicklingError):
                    reply = None
                with cv:
                    working.discard(w)
                    st['busy'] -= 1
                    if reply is None:
                        w.stop()
                        w = None
                        if not st['over']:
                            tasks.append(t)
                        break
                    if st['over']:
                        break
                    if reply[0] == 'error':
                        raise RuntimeError(f'a search worker failed: {reply[1]}')
                    more, stop = step(t, reply[1])
                    tasks[:0] = more                   # after the parts already waiting: wide before deep
                    st['over'] |= stop
                    st['answered'] |= stop
                    cv.notify_all()
        except BaseException as e:
            with cv:
                st['error'], st['over'] = st['error'] or e, True
        finally:
            with cv:
                st['serving'] -= 1
                cv.notify_all()
            if w is not None:
                with _LOCK:
                    _IDLE.append(w)
    ts = [threading.Thread(target=serve, daemon=True) for _ in range(n)]
    for t in ts:
        t.start()
    try:
        with cv:
            while not st['over'] and st['serving']:
                cv.wait(0.5)
    finally:
        with cv:                                   # a program was found, an error, or Ctrl-C: the rest is not needed
            st['over'] = True
            for w in working:
                w.p.kill()
            cv.notify_all()
        for t in ts:
            t.join()
    if st['error']:
        raise st['error']
    if not st['answered'] and (tasks or st['busy']):    # judged after the threads are gone, so no two can miss each other
        raise RuntimeError('every search worker died (out of memory?); try a smaller --jobs')


def length(spec, dom, L, ops, W, examples, must=None, timeout_ms=None, lat=None, needless=0):
    """Is there a program of exactly L instructions? ('none' | 'found' | 'late', program, parts solved, workers). examples
    is extended with every input that broke a candidate. timeout_ms is what the caller allows one solver call; the parts
    together get three times that, then the answer is 'late'. needless: synth.needless_level, when every shorter length is refuted."""
    n = jobs()
    shared = Shared(spec, dom) if n > 1 else None
    end = None if timeout_ms is None else time.time() + 3 * timeout_ms / 1000
    res, tries = {'status': 'none', 'prog': None, 'parts': 0, 'whole': False}, {}

    def limit(fixed):
        t = PART * GROW ** (depth(fixed, L) - 1) * 4 ** tries.get(fixed, 0) if fixed else None
        if end is not None:
            t = min(t or 1e9, max(0.05, end - time.time()))
        return t

    def task(fixed):
        return ('solve', lambda: (L, ops, W, fixed, list(examples), limit(fixed), must, lat, needless), fixed)
    tasks = [task(f) for f in split(spec, (), L, ops, W)]
    left = {t[2] for t in tasks}
    if n >= WHOLE_FROM:
        tasks.append(task(()))

    def step(t, r):
        status, prog, new, more = r
        known = set(examples)
        examples.extend(x for x in new if x not in known)
        fixed = t[2]
        if status == 'found':
            res.update(status='found', prog=prog)
            return [], True
        if status == 'none':
            if not fixed:                          # the whole question came first
                res.update(parts=1, whole=True)
                return [], True
            res['parts'] += 1
            left.discard(fixed)
            return [], not left
        if end is not None and time.time() >= end:
            res['status'] = 'late'
            return [], True
        if not fixed:
            return [], False
        if not more:                               # nothing left to split by: again, for longer
            tries[fixed] = tries.get(fixed, 0) + 1
            more = [fixed]
        left.discard(fixed)
        left.update(more)
        return [task(f) for f in more], False
    try:
        _run(tasks, step, n, shared, lambda kind, args: solve_part(spec, *args))
    finally:
        if shared:
            shared.close()
    if res['status'] == 'none' and left and not res['whole']:
        raise RuntimeError(f'{len(left)} parts of the search were never answered')       # never call that a refutation
    return res['status'], res['prog'], res['parts'], n


def every(spec, dom, L, ops, W, examples, most, timeout_ms=None):
    """every program of length L, a part per first opcode: (programs in opcode order, complete)"""
    n = jobs()
    shared = Shared(spec, dom) if n > 1 else None
    each = None if timeout_ms is None else timeout_ms / 1000
    got = {}

    def step(t, r):
        got[t[2]] = r
        return [], sum(len(p) for p, _ in got.values()) >= most
    try:
        _run([('list', lambda o=o: (L, ops, W, (o,), list(examples), each, most), o) for o in _hard_last(ops)], step, n, shared,
             lambda kind, args: list_part(spec, *args))
    finally:
        if shared:
            shared.close()
    progs = [p for o in sorted(got) for p in got[o][0]]
    return progs[:most], len(got) == len(ops) and all(c for _, c in got.values()) and len(progs) < most
