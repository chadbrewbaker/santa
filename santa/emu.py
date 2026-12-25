"""santa emu: run a static Linux program for x86-64 or AArch64 on unicorn, with a small Linux user mode.

    python3 -m santa emu PROGRAM [ARG...] [--stdin FILE] [--file NAME=PATH] [--max-insns N] [--strace]
    python3 -m santa emu --compare A B [ARG...]    run both on the same arguments and input: the same output and
                                                   exit status, or where they part (an integration test of a
                                                   rewrite, for either architecture, on any host)

A busybox-level kernel: the ELF loader, the stack with argv, envp and the auxiliary vector, and the system calls
small static programs make (read, write, files from --file and stdin in memory, brk, mmap, clocks, uname, TLS,
signals as no-ops, getrandom). No processes (fork and execve fail), no threads, no network. Time and randomness
are deterministic, so a program and its rewrite see the same world and their outputs can be compared.

AVX: the emulator inside does not know it, and would run some of it wrong, so santa emu stops at the first AVX instruction, here and in the web page.

Natively this runs on the `unicorn` package (uv run --with unicorn, or santa's `emu` extra; unicorn is GPL-2.0-or-later
and santa does not ship it); in a browser built with `web/build.sh --gpl` the page hands it unicorn.wasm
(web/unicorn: unicorn with QEMU's interpreter, built for wasm32-wasi) through set_backend(). Both are unicorn
2.1.4 with the same register numbers. AI-assisted (Claude), human review required.
"""
import argparse
import struct
import sys
import time

ARCH_ARM64, ARCH_X86 = 2, 4
MODE_ARM, MODE_64 = 0, 8
PROT_READ, PROT_WRITE, PROT_EXEC, PROT_ALL = 1, 2, 4, 7
EM_X86_64, EM_AARCH64 = 62, 183

# unicorn 2.1.4's register numbers, generated from the headers unicorn.wasm is built from (tests/test_emu.py checks
# them against the unicorn package)
X86 = {'rax': 35, 'rbx': 37, 'rcx': 38, 'rdx': 40, 'rsi': 43, 'rdi': 39, 'rbp': 36, 'rsp': 44, 'r8': 106, 'r9': 107,
       'r10': 108, 'r11': 109, 'r12': 110, 'r13': 111, 'r14': 112, 'r15': 113, 'rip': 41, 'eflags': 25,
       'fs_base': 250, 'gs_base': 251}
ARM64 = {**{f'x{i}': 199 + i for i in range(29)}, 'x29': 1, 'x30': 2, 'sp': 4, 'pc': 260, 'tpidr_el0': 262,
         'nzcv': 3, 'fpcr': 291, 'cpacr_el1': 261}

PAGE = 4096
STACK_TOP, STACK_SIZE = 0x7ffffffff000, 8 << 20
MMAP_TOP = 0x7f0000000000
ENOENT, EBADF, EAGAIN, ENOMEM, EACCES, EFAULT, EINVAL, ENOTTY, ESPIPE, ENOSYS = 2, 9, 11, 12, 13, 14, 22, 25, 29, 38
ESRCH, ECHILD, EPERM = 3, 10, 1


BMI = {'andn', 'bextr', 'blsi', 'blsmsk', 'blsr', 'bzhi', 'mulx', 'pdep', 'pext', 'rorx', 'sarx', 'shlx', 'shrx'}


def avx_in(code, pc, cs):
    """the first AVX instruction of a piece of x86-64 code, as (address, text), or None. The QEMU 5 inside unicorn stops at most of them, but runs the
    128-bit three-operand forms as the older two-operand ones: vpaddd xmm0, xmm2, xmm1 becomes xmm0 += xmm1, a wrong answer without an error"""
    for i in cs.disasm(code, pc):
        b = bytes(i.bytes)
        while b and b[0] in (0x66, 0xF2, 0xF3, 0x2E, 0x36, 0x3E, 0x26, 0x64, 0x65, 0x67):
            b = b[1:]
        if b[:1] in (b'\xc4', b'\xc5', b'\x62') and i.mnemonic not in BMI:
            return i.address, f'{i.mnemonic} {i.op_str}'.strip()
    return None


def up(x):
    return (x + PAGE - 1) & ~(PAGE - 1)


def down(x):
    return x & ~(PAGE - 1)


# ---------------------------------------------------------------- backends: one small API over unicorn

class NativeBackend:
    """the `unicorn` package, with the method names of web/unicorn/unicorn.js"""

    def __init__(self, arch, mode):
        import unicorn
        self.U = unicorn
        self.arch = arch
        self.uc = unicorn.Uc(arch, mode)

    def regRead(self, r):
        return self.uc.reg_read(r)

    def regWrite(self, r, v):
        self.uc.reg_write(r, v & (1 << 64) - 1)

    def memMap(self, a, n, p=PROT_ALL):
        self.uc.mem_map(a, n, p)

    def memUnmap(self, a, n):
        self.uc.mem_unmap(a, n)

    def memProtect(self, a, n, p):
        self.uc.mem_protect(a, n, p)

    def memRead(self, a, n):
        return bytes(self.uc.mem_read(a, n))

    def memWrite(self, a, b):
        self.uc.mem_write(a, bytes(b))

    def emuStart(self, begin, until, count=0):
        try:
            self.uc.emu_start(begin, until, 0, count)
            return 0
        except self.U.UcError as e:
            return e.errno

    def emuStop(self):
        self.uc.emu_stop()

    def onSyscall(self, fn):
        U = self.U
        if self.arch == ARCH_X86:
            from unicorn.x86_const import UC_X86_INS_SYSCALL
            self.uc.hook_add(U.UC_HOOK_INSN, lambda uc, ud: fn(), None, 1, 0, UC_X86_INS_SYSCALL)
        self.uc.hook_add(U.UC_HOOK_INTR, lambda uc, intno, ud: fn(intno))

    def onNewCode(self, fn):
        """fn(address, size) once for each block of code, before it runs for the first time"""
        self.uc.hook_add(self.U.UC_HOOK_EDGE_GENERATED, lambda uc, cur, prev, ud: fn(cur.pc, cur.size))

    def close(self):
        pass


class JsBackend:
    """unicorn.wasm through web/unicorn/unicorn.js, from Pyodide"""

    def __init__(self, lib, arch, mode):
        self.uc = lib.open(arch, mode)
        self.arch = arch
        self.keep = []

    def regRead(self, r):
        return int(self.uc.regRead(r))

    def regWrite(self, r, v):
        self.uc.regWrite(r, v & (1 << 64) - 1)

    def memMap(self, a, n, p=PROT_ALL):
        self.uc.memMap(a, n, p)

    def memUnmap(self, a, n):
        self.uc.memUnmap(a, n)

    def memProtect(self, a, n, p):
        self.uc.memProtect(a, n, p)

    def memRead(self, a, n):
        return self.uc.memRead(a, n).to_bytes()

    def memWrite(self, a, b):
        from pyodide.ffi import to_js
        self.uc.memWrite(a, to_js(bytes(b)))

    def emuStart(self, begin, until, count=0):
        return int(self.uc.emuStart(begin, until, count))

    def emuStop(self):
        self.uc.emuStop()

    def onSyscall(self, fn):
        from pyodide.ffi import create_proxy
        p = create_proxy(lambda *a: fn(*a))
        self.keep.append(p)
        self.uc.onSyscall(p)

    def close(self):
        self.uc.close()
        for p in self.keep:
            p.destroy()


JS_UNICORN = None


def set_backend(js_lib):
    """the page's loaded unicorn.wasm (web/unicorn/unicorn.js loadUnicorn())"""
    global JS_UNICORN
    JS_UNICORN = js_lib


def backend(arch, mode):
    if JS_UNICORN is not None:
        return JsBackend(JS_UNICORN, arch, mode)
    try:
        return NativeBackend(arch, mode)
    except ImportError:
        raise SystemExit('santa emu needs unicorn (uv run --with unicorn santa emu ...), or unicorn.wasm in the browser')


# ---------------------------------------------------------------- ELF

class Elf:
    def __init__(self, data):
        if data[:4] != b'\x7fELF':
            raise ValueError('not an ELF file')
        if data[4] != 2 or data[5] != 1:
            raise ValueError('santa emu runs 64-bit little-endian programs')
        self.data = data
        (self.type, self.machine, _, self.entry, self.phoff, _, _, _, self.phentsize,
         self.phnum) = struct.unpack_from('<HHIQQQIHHH', data, 16)
        if self.machine not in (EM_X86_64, EM_AARCH64):
            raise ValueError(f'machine {self.machine}: santa emu runs x86-64 (62) and AArch64 (183)')
        self.phdrs = [struct.unpack_from('<IIQQQQQQ', data, self.phoff + i * self.phentsize) for i in range(self.phnum)]
        if any(p[0] == 3 for p in self.phdrs):
            raise ValueError('dynamically linked (it has an interpreter); santa emu runs static programs')
        self.base = 0x400000 if self.type == 3 and min(p[3] for p in self.phdrs if p[0] == 1) == 0 else 0

    def loads(self):
        """(vaddr, memsz, file bytes, prot) of each PT_LOAD, relocated by base"""
        for t, flags, off, vaddr, _, filesz, memsz, _ in self.phdrs:
            if t == 1:
                prot = (PROT_READ if flags & 4 else 0) | (PROT_WRITE if flags & 2 else 0) | (PROT_EXEC if flags & 1 else 0)
                yield self.base + vaddr, memsz, self.data[off:off + filesz], prot

    def phdr_addr(self):
        for t, _, off, vaddr, _, filesz, _, _ in self.phdrs:
            if t == 6:                                           # PT_PHDR
                return self.base + vaddr
        for t, _, off, vaddr, _, filesz, _, _ in self.phdrs:
            if t == 1 and off <= self.phoff < off + filesz:
                return self.base + vaddr + self.phoff - off
        return 0


# ---------------------------------------------------------------- system calls

# name -> number, per architecture (x86-64's own table; AArch64 uses the generic one)
SYS_X86 = dict(read=0, write=1, open=2, close=3, stat=4, fstat=5, lstat=6, poll=7, lseek=8, mmap=9, mprotect=10,
               munmap=11, brk=12, rt_sigaction=13, rt_sigprocmask=14, ioctl=16, pread64=17, pwrite64=18, readv=19,
               writev=20, access=21, pipe=22, sched_yield=24, mremap=25, madvise=28, dup=32, dup2=33, nanosleep=35,
               getpid=39, clone=56, fork=57, vfork=58, execve=59, exit=60, wait4=61, kill=62, uname=63, fcntl=72,
               ftruncate=77, getdents64=217, getcwd=79, chdir=80, rename=82, mkdir=83, rmdir=84, unlink=87,
               readlink=89, umask=95, gettimeofday=96, getrlimit=97, sysinfo=99, getuid=102, getgid=104,
               geteuid=107, getegid=108, setpgid=109, getppid=110, getpgrp=111, setsid=112, getpgid=121,
               sigaltstack=131, prctl=157, arch_prctl=158, gettid=186, time=201, futex=202,
               sched_getaffinity=204, set_tid_address=218, clock_gettime=228, clock_getres=229,
               clock_nanosleep=230, exit_group=231, tgkill=234, openat=257, mkdirat=258, newfstatat=262,
               unlinkat=263, renameat=264, readlinkat=267, faccessat=269, pselect6=270, ppoll=271,
               set_robust_list=273, dup3=292, pipe2=293, prlimit64=302, getrandom=318, statx=332, rseq=334,
               faccessat2=439)
SYS_ARM64 = dict(getcwd=17, dup=23, dup3=24, fcntl=25, ioctl=29, mkdirat=34, unlinkat=35, renameat=38, ftruncate=46,
                 faccessat=48, chdir=49, openat=56, close=57, pipe2=59, getdents64=61, lseek=62, read=63, write=64,
                 readv=65, writev=66, pread64=67, pwrite64=68, pselect6=72, ppoll=73, readlinkat=78, newfstatat=79,
                 fstat=80, exit=93, exit_group=94, set_tid_address=96, futex=98, set_robust_list=99, nanosleep=101,
                 clock_gettime=113, clock_getres=114, clock_nanosleep=115, sched_getaffinity=123, sched_yield=124,
                 kill=129, tgkill=131, sigaltstack=132, rt_sigaction=134, rt_sigprocmask=135, setpgid=154,
                 getpgid=155, setsid=157, uname=160, getrlimit=163, umask=166, prctl=167, gettimeofday=169,
                 getpid=172, getppid=173, getuid=174, geteuid=175, getgid=176, getegid=177, gettid=178, sysinfo=179,
                 brk=214, munmap=215, mremap=216, clone=220, execve=221, mmap=222, mprotect=226, madvise=233,
                 wait4=260, prlimit64=261, getrandom=278, statx=291, rseq=293, faccessat2=439)

AT_FDCWD = -100
O_ACCMODE, O_CREAT, O_TRUNC, O_APPEND, O_DIRECTORY = 3, 0o100, 0o1000, 0o2000, 0o200000
S_IFCHR, S_IFREG, S_IFDIR = 0o020000, 0o100000, 0o040000


class Exited(Exception):
    pass


class File:
    def __init__(self, name, data=b'', writable=False):
        self.name, self.data, self.writable = name, bytearray(data), writable


class Fd:
    def __init__(self, kind, file=None, flags=0):
        self.kind, self.file, self.pos, self.flags = kind, file, 0, flags


class Linux:
    """one static program on one unicorn, with its files, output and exit status"""

    def __init__(self, elf_bytes, argv, env=None, stdin=b'', files=None, uc=None, strace=False, seed=1):
        self.elf = Elf(elf_bytes)
        self.x86 = self.elf.machine == EM_X86_64
        self.R = X86 if self.x86 else ARM64
        self.sysno = {v: k for k, v in (SYS_X86 if self.x86 else SYS_ARM64).items()}
        self.uc = uc or backend(ARCH_X86 if self.x86 else ARCH_ARM64, MODE_64 if self.x86 else MODE_ARM)
        self.argv = [str(a) for a in argv]
        self.env = dict(env if env is not None else {'PATH': '/bin', 'HOME': '/', 'LANG': 'C'})
        self.files = {('/' + k.lstrip('/')): File(k, v) for k, v in (files or {}).items()}
        self.stdin = bytes(stdin)
        self.stdout, self.stderr = bytearray(), bytearray()
        self.fds = {0: Fd('stdin'), 1: Fd('stdout'), 2: Fd('stderr')}
        self.strace = strace
        self.trace = []
        self.counts = {}
        self.unknown = {}
        self.exit_code = None
        self.fault = None
        self.clock = 1_700_000_000_000_000_000                  # ns, advancing 1 us per clock read
        self.rng = seed * 2654435761 % (1 << 64) or 1
        self.maps = []                                           # (start, end) mapped ranges, page aligned
        self.mmap_top = MMAP_TOP
        self.load()
        self.uc.onSyscall(self.on_syscall)
        self.avx = None
        if self.x86 and hasattr(self.uc, 'onNewCode'):           # not in the page: there the check needs a disassembler too
            self.guard_avx()

    def guard_avx(self):
        try:
            import capstone
        except ImportError:
            print('santa emu: without capstone (uv run --with capstone santa emu ...) AVX code is not noticed, and 128-bit AVX gives wrong answers', file=sys.stderr)
            return
        cs = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)

        def look(pc, size):
            hit = avx_in(self.uc.memRead(pc, size), pc, cs)
            if hit and not self.avx:
                self.avx = hit
                self.uc.emuStop()
        self.uc.onNewCode(look)

    # memory
    def mapped(self, a, b):
        return [(s, e) for s, e in self.maps if s < b and a < e]

    def map(self, a, n, prot=PROT_ALL):
        """map [a, a + n) page by page where it is not mapped yet"""
        a, b = down(a), up(a + n)
        cur = a
        for s, e in sorted(self.mapped(a, b)):
            if cur < s:
                self.uc.memMap(cur, s - cur, prot)
                self.maps.append((cur, s))
            cur = max(cur, e)
        if cur < b:
            self.uc.memMap(cur, b - cur, prot)
            self.maps.append((cur, b))

    def unmap(self, a, n):
        a, b = down(a), up(a + n)
        keep = []
        for s, e in self.maps:
            if s < b and a < e:
                lo, hi = max(s, a), min(e, b)
                self.uc.memUnmap(lo, hi - lo)
                if s < lo:
                    keep.append((s, lo))
                if hi < e:
                    keep.append((hi, e))
            else:
                keep.append((s, e))
        self.maps = keep

    def rd(self, a, n):
        return self.uc.memRead(a, n) if n else b''

    def wr(self, a, b):
        if b:
            self.uc.memWrite(a, b)

    def cstr(self, a, limit=4096):
        out = b''
        while len(out) < limit:
            chunk = self.rd(a + len(out), min(256, PAGE - (a + len(out)) % PAGE))
            i = chunk.find(b'\0')
            if i >= 0:
                return (out + chunk[:i]).decode('utf-8', 'surrogateescape')
            out += chunk
        return out.decode('utf-8', 'surrogateescape')

    def u64(self, a):
        return struct.unpack('<Q', self.rd(a, 8))[0]

    # loading
    def load(self):
        top = 0
        for vaddr, memsz, data, prot in self.elf.loads():
            self.map(vaddr, memsz)
            self.wr(vaddr, data)
            top = max(top, vaddr + memsz)
        self.brk_start = self.brk = up(top)
        self.map(STACK_TOP - STACK_SIZE, STACK_SIZE)
        sp = STACK_TOP
        blobs = []

        def push(b):
            nonlocal sp
            sp -= len(b)
            self.wr(sp, b)
            return sp

        execfn = push(self.argv[0].encode() + b'\0')
        platform = push(b'x86_64\0' if self.x86 else b'aarch64\0')
        random16 = push(bytes((self.next_random() & 255) for _ in range(16)))
        envp = [push(f'{k}={v}'.encode() + b'\0') for k, v in self.env.items()]
        argv = [push(a.encode() + b'\0') for a in self.argv]
        hwcap = 0x178bfbff if self.x86 else 0x3                  # x86: cpuid edx bits; AArch64: fp, asimd
        aux = [(3, self.elf.phdr_addr()), (4, self.elf.phentsize), (5, self.elf.phnum), (6, PAGE), (7, 0), (8, 0),
               (9, self.elf.base + self.elf.entry), (11, 0), (12, 0), (13, 0), (14, 0), (15, platform), (16, hwcap),
               (17, 100), (23, 0), (25, random16), (26, 0), (31, execfn), (0, 0)]
        words = [len(argv)] + argv + [0] + envp + [0] + [w for kv in aux for w in kv]
        sp = (sp - 8 * len(words)) & ~15
        self.wr(sp, struct.pack(f'<{len(words)}Q', *words))
        self.sp, self.entry = sp, self.elf.base + self.elf.entry
        if self.x86:
            self.uc.regWrite(self.R['rsp'], sp)
        else:
            self.uc.regWrite(self.R['sp'], sp)
            self.uc.regWrite(self.R['cpacr_el1'], 3 << 20)           # FP and SIMD at EL0

    def next_random(self):
        self.rng ^= self.rng << 13 & (1 << 64) - 1
        self.rng ^= self.rng >> 7
        self.rng ^= self.rng << 17 & (1 << 64) - 1
        return self.rng

    # running
    def run(self, max_insns=0):
        t0 = time.time()
        code = self.uc.emuStart(self.entry, 0, max_insns)
        self.seconds = time.time() - t0
        if self.exit_code is None and self.x86 and not self.avx and code == 10:       # unicorn.wasm refuses AVX by itself (web/unicorn/unicorn-wasi.patch)
            pc = self.uc.regRead(self.R['rip'])
            if self.mapped(pc, pc + 4) and self.uc.memRead(pc, 1) in (b'\xc4', b'\xc5', b'\x62'):
                self.avx = pc, 'an AVX instruction'
        if self.exit_code is None and self.avx:
            self.fault = (f'stopped before {self.avx[1]} at {self.avx[0]:#x}: this emulator does not know AVX, and would get some of it wrong. Build without AVX (-mno-avx), run it on a '
                          'machine that has it, or build the C for WebAssembly instead, whose SIMD is 128 bits wide (clang --target=wasm32 -msimd128)')
        elif self.exit_code is None:
            pc = self.uc.regRead(self.R['rip' if self.x86 else 'pc'])
            names = {6: 'read from unmapped memory', 7: 'write to unmapped memory', 8: 'fetch from unmapped memory',
                     10: 'illegal instruction', 12: 'write to protected memory', 13: 'read from protected memory',
                     14: 'fetch from protected memory', 21: 'unhandled exception'}
            self.fault = (f'{names.get(code, f"unicorn error {code}")} at pc {pc:#x}' if code
                          else f'stopped after {max_insns} instructions at pc {pc:#x}' if max_insns
                          else f'stopped at pc {pc:#x}')
        return self

    def arg(self, i):
        regs = ('rdi', 'rsi', 'rdx', 'r10', 'r8', 'r9') if self.x86 else ('x0', 'x1', 'x2', 'x3', 'x4', 'x5')
        return self.uc.regRead(self.R[regs[i]])

    def on_syscall(self, intno=None):
        # x86-64 `syscall` comes with no interrupt number; AArch64 `svc` is interrupt 2; anything else (a divide
        # error, a breakpoint, int 0x80) ends the run
        if intno is not None and (self.x86 or intno != 2):
            self.fault = f'interrupt {intno}'
            self.uc.emuStop()
            return
        nr = self.uc.regRead(self.R['rax' if self.x86 else 'x8'])
        name = self.sysno.get(nr)
        args = [self.arg(i) for i in range(6)]
        self.counts[name or nr] = self.counts.get(name or nr, 0) + 1
        fn = getattr(self, 'sys_' + name, None) if name else None
        if fn is None:
            self.unknown[name or nr] = self.unknown.get(name or nr, 0) + 1
            ret = -ENOSYS
        else:
            try:
                ret = fn(*args)
            except Exited:
                self.uc.emuStop()
                return
        if self.strace:
            self.trace.append(f'{name or nr}({", ".join(hex(a) for a in args[:3])}) = {ret}')
        self.uc.regWrite(self.R['rax' if self.x86 else 'x0'], ret & (1 << 64) - 1)

    # processes and identity
    def sys_exit_group(self, code, *a):
        self.exit_code = code & 255
        raise Exited

    sys_exit = sys_exit_group

    def sys_getpid(self, *a):
        return 1000

    sys_gettid = sys_getpid

    def sys_getppid(self, *a):
        return 1

    def sys_getuid(self, *a):
        return 0

    sys_geteuid = sys_getgid = sys_getegid = sys_getuid

    def sys_getpgid(self, *a):
        return 1000

    sys_getpgrp = sys_setsid = sys_getpgid

    def sys_setpgid(self, *a):
        return 0

    def sys_set_tid_address(self, *a):
        return 1000

    def sys_set_robust_list(self, *a):
        return 0

    def sys_rseq(self, *a):
        return -ENOSYS

    def sys_clone(self, *a):
        return -ENOSYS

    sys_fork = sys_vfork = sys_execve = sys_clone

    def sys_wait4(self, *a):
        return -ECHILD

    def sys_kill(self, pid, sig, *a):
        if pid in (1000, 0) and sig:
            self.exit_code = 128 + (sig & 127)
            self.fault = f'killed itself with signal {sig}'
            raise Exited
        return 0

    def sys_tgkill(self, tgid, tid, sig, *a):
        return self.sys_kill(tid, sig)

    def sys_uname(self, p, *a):
        f = [b'Linux', b'santa', b'6.1.0', b'#1 SMP santa emu', b'x86_64' if self.x86 else b'aarch64', b'']
        self.wr(p, b''.join(x.ljust(65, b'\0') for x in f))
        return 0

    def sys_prctl(self, *a):
        return 0

    def sys_arch_prctl(self, code, addr, *a):
        if code == 0x1002:                                       # ARCH_SET_FS
            self.uc.regWrite(self.R['fs_base'], addr)
            return 0
        if code == 0x1003:                                       # ARCH_GET_FS
            self.wr(addr, struct.pack('<Q', self.uc.regRead(self.R['fs_base'])))
            return 0
        if code == 0x1001:                                       # ARCH_SET_GS
            self.uc.regWrite(self.R['gs_base'], addr)
            return 0
        return -EINVAL

    def sys_prlimit64(self, pid, res, new, old, *a):
        if old:
            cur = {3: STACK_SIZE, 7: 1024}.get(res, (1 << 64) - 1)
            self.wr(old, struct.pack('<QQ', cur, (1 << 64) - 1 if res != 7 else 4096))
        return 0

    def sys_getrlimit(self, res, old, *a):
        return self.sys_prlimit64(0, res, 0, old)

    def sys_sysinfo(self, p, *a):
        # uptime, loads[3], totalram, freeram, sharedram, bufferram, totalswap, freeswap, procs, totalhigh,
        # freehigh, mem_unit
        self.wr(p, struct.pack('<q3Q6QH6xQQI', 100, 0, 0, 0, 1 << 30, 1 << 29, 0, 0, 0, 0, 1, 0, 0, 1).ljust(112, b'\0'))
        return 0

    # signals: none are ever delivered
    def sys_rt_sigaction(self, sig, act, old, *a):
        if old:
            self.wr(old, b'\0' * 32)
        return 0

    def sys_rt_sigprocmask(self, how, set_, old, size, *a):
        if old:
            self.wr(old, b'\0' * max(8, min(size, 128)))
        return 0

    def sys_sigaltstack(self, *a):
        return 0

    # time and randomness: deterministic
    def now_ns(self):
        self.clock += 1000
        return self.clock

    def sys_clock_gettime(self, clk, p, *a):
        t = self.now_ns()
        self.wr(p, struct.pack('<qq', t // 10**9, t % 10**9))
        return 0

    def sys_clock_getres(self, clk, p, *a):
        if p:
            self.wr(p, struct.pack('<qq', 0, 1))
        return 0

    def sys_gettimeofday(self, p, tz, *a):
        t = self.now_ns()
        if p:
            self.wr(p, struct.pack('<qq', t // 10**9, t // 1000 % 10**6))
        return 0

    def sys_time(self, p, *a):
        s = self.now_ns() // 10**9
        if p:
            self.wr(p, struct.pack('<q', s))
        return s

    def sys_nanosleep(self, req, rem, *a):
        s, ns = struct.unpack('<qq', self.rd(req, 16))
        self.clock += s * 10**9 + ns
        return 0

    def sys_clock_nanosleep(self, clk, flags, req, rem, *a):
        return self.sys_nanosleep(req, rem)

    def sys_getrandom(self, p, n, flags, *a):
        self.wr(p, bytes(self.next_random() & 255 for _ in range(n)))
        return n

    def sys_sched_getaffinity(self, pid, size, p, *a):
        self.wr(p, b'\x01' + b'\0' * (min(size, 128) - 1))
        return min(size, 128)

    def sys_sched_yield(self, *a):
        return 0

    def sys_futex(self, addr, op, *a):
        return -EAGAIN if op & 127 == 0 else 0

    # memory
    def sys_brk(self, addr, *a):
        if addr > self.brk:
            self.map(self.brk, addr - self.brk)
        if addr >= self.brk_start:
            self.brk = addr
        return self.brk

    def sys_mmap(self, addr, length, prot, flags, fd, off):
        n = up(length)
        if not n:
            return -EINVAL
        fixed = flags & 0x10
        if fixed or (flags & 0x100000 and addr):                 # MAP_FIXED, MAP_FIXED_NOREPLACE
            a = down(addr)
            if fixed:
                self.unmap(a, n)
        else:
            a = self.mmap_top = down(self.mmap_top - n)
        self.map(a, n)
        self.wr(a, b'\0' * n)
        if not flags & 0x20:                                     # not MAP_ANONYMOUS: copy the file in
            f = self.fds.get(fd if fd < 1 << 63 else -1)
            if not f or not f.file:
                return -EBADF
            self.wr(a, bytes(f.file.data[off:off + length]))
        return a

    def sys_munmap(self, addr, length, *a):
        self.unmap(addr, length)
        return 0

    def sys_mremap(self, old, old_len, new_len, flags, new_addr, *a):
        if up(new_len) <= up(old_len):
            self.unmap(old + up(new_len), up(old_len) - up(new_len))
            return old
        if not flags & 1:                                        # not MREMAP_MAYMOVE
            return -ENOMEM
        data = self.rd(old, old_len)
        a = self.sys_mmap(0, new_len, 3, 0x22, -1, 0)
        self.wr(a, data)
        self.unmap(old, old_len)
        return a

    def sys_mprotect(self, *a):
        return 0

    def sys_madvise(self, *a):
        return 0

    # files
    def path(self, dirfd, p):
        s = self.cstr(p)
        return s if s.startswith('/') else '/' + s.lstrip('./')

    def new_fd(self, fd):
        n = 3
        while n in self.fds:
            n += 1
        self.fds[n] = fd
        return n

    def sys_openat(self, dirfd, p, flags, mode, *a):
        name = self.path(dirfd, p)
        f = self.files.get(name)
        if f is None:
            if name in ('/', '/tmp', '/dev', '/proc', '/etc') and flags & O_DIRECTORY:
                return self.new_fd(Fd('dir'))
            if not flags & O_CREAT:
                return -ENOENT
            f = self.files[name] = File(name, b'', True)
        if flags & O_TRUNC and flags & O_ACCMODE:
            del f.data[:]
        fd = Fd('file', f, flags)
        if flags & O_APPEND:
            fd.pos = len(f.data)
        return self.new_fd(fd)

    def sys_open(self, p, flags, mode, *a):
        return self.sys_openat(AT_FDCWD, p, flags, mode)

    def sys_close(self, fd, *a):
        return 0 if self.fds.pop(fd, None) else -EBADF

    def sys_dup(self, fd, *a):
        if fd not in self.fds:
            return -EBADF
        return self.new_fd(self.fds[fd])

    def sys_dup3(self, fd, new, *a):
        if fd not in self.fds:
            return -EBADF
        self.fds[new] = self.fds[fd]
        return new

    sys_dup2 = sys_dup3

    def sys_fcntl(self, fd, cmd, arg, *a):
        if fd not in self.fds:
            return -EBADF
        if cmd in (0, 1030):                                     # F_DUPFD, F_DUPFD_CLOEXEC
            n = max(arg, 3)
            while n in self.fds:
                n += 1
            self.fds[n] = self.fds[fd]
            return n
        if cmd == 3:                                             # F_GETFL
            return {'stdin': 0, 'stdout': 1, 'stderr': 1}.get(self.fds[fd].kind, self.fds[fd].flags & O_ACCMODE)
        return 0

    def read_into(self, fd, n):
        f = self.fds.get(fd)
        if f is None:
            return None
        if f.kind == 'stdin':
            data = self.stdin[f.pos:f.pos + n]
        elif f.kind == 'file':
            data = bytes(f.file.data[f.pos:f.pos + n])
        else:
            return None
        f.pos += len(data)
        return data

    def sys_read(self, fd, p, n, *a):
        data = self.read_into(fd, n)
        if data is None:
            return -EBADF
        self.wr(p, data)
        return len(data)

    def sys_pread64(self, fd, p, n, off, *a):
        f = self.fds.get(fd)
        if not f or f.kind != 'file':
            return -ESPIPE if f else -EBADF
        data = bytes(f.file.data[off:off + n])
        self.wr(p, data)
        return len(data)

    def sys_readv(self, fd, iov, cnt, *a):
        total = 0
        for i in range(cnt):
            base, ln = struct.unpack('<QQ', self.rd(iov + 16 * i, 16))
            data = self.read_into(fd, ln)
            if data is None:
                return -EBADF
            self.wr(base, data)
            total += len(data)
            if len(data) < ln:
                break
        return total

    def write_from(self, fd, data):
        f = self.fds.get(fd)
        if f is None:
            return -EBADF
        if f.kind == 'stdout':
            self.stdout += data
        elif f.kind == 'stderr':
            self.stderr += data
        elif f.kind == 'file':
            if f.flags & O_APPEND:
                f.pos = len(f.file.data)
            end = f.pos + len(data)
            if end > len(f.file.data):
                f.file.data.extend(b'\0' * (end - len(f.file.data)))
            f.file.data[f.pos:end] = data
            f.pos = end
        else:
            return -EBADF
        return len(data)

    def sys_write(self, fd, p, n, *a):
        return self.write_from(fd, self.rd(p, n))

    def sys_pwrite64(self, fd, p, n, off, *a):
        f = self.fds.get(fd)
        if not f or f.kind != 'file':
            return -ESPIPE if f else -EBADF
        pos, f.pos = f.pos, off
        r = self.write_from(fd, self.rd(p, n))
        f.pos = pos
        return r

    def sys_writev(self, fd, iov, cnt, *a):
        data = b''.join(self.rd(*struct.unpack('<QQ', self.rd(iov + 16 * i, 16))) for i in range(cnt))
        return self.write_from(fd, data)

    def sys_lseek(self, fd, off, whence, *a):
        f = self.fds.get(fd)
        if f is None:
            return -EBADF
        if f.kind != 'file':
            return -ESPIPE
        off = off - (1 << 64) if off >> 63 else off
        base = {0: 0, 1: f.pos, 2: len(f.file.data)}.get(whence)
        if base is None or base + off < 0:
            return -EINVAL
        f.pos = base + off
        return f.pos

    def sys_ftruncate(self, fd, n, *a):
        f = self.fds.get(fd)
        if not f or f.kind != 'file':
            return -EINVAL
        del f.file.data[n:]
        f.file.data.extend(b'\0' * (n - len(f.file.data)))
        return 0

    def sys_ioctl(self, *a):
        return -ENOTTY

    def stat_bytes(self, mode, size):
        if self.x86:
            return struct.pack('<QQQIIIIQqqq', 1, 1, 1, mode, 0, 0, 0, 0, size, 4096, (size + 511) // 512).ljust(144, b'\0')
        return struct.pack('<QQIIIIQQqiiq', 1, 1, mode, 1, 0, 0, 0, 0, size, 4096, 0, (size + 511) // 512).ljust(128, b'\0')

    def stat_of_fd(self, fd):
        f = self.fds.get(fd)
        if f is None:
            return None
        if f.kind == 'file':
            return self.stat_bytes(S_IFREG | 0o644, len(f.file.data))
        if f.kind == 'dir':
            return self.stat_bytes(S_IFDIR | 0o755, 4096)
        return self.stat_bytes(S_IFCHR | 0o620, 0)

    def sys_fstat(self, fd, p, *a):
        st = self.stat_of_fd(fd)
        if st is None:
            return -EBADF
        self.wr(p, st)
        return 0

    def sys_newfstatat(self, dirfd, p, st, flags, *a):
        if flags & 0x1000 and not self.cstr(p):                  # AT_EMPTY_PATH: the fd itself
            return self.sys_fstat(dirfd, st)
        name = self.path(dirfd, p)
        f = self.files.get(name)
        if f is not None:
            self.wr(st, self.stat_bytes(S_IFREG | 0o644, len(f.data)))
            return 0
        if name in ('/', '/tmp', '/dev', '/proc', '/etc'):
            self.wr(st, self.stat_bytes(S_IFDIR | 0o755, 4096))
            return 0
        return -ENOENT

    def sys_stat(self, p, st, *a):
        return self.sys_newfstatat(AT_FDCWD, p, st, 0)

    sys_lstat = sys_stat

    def sys_statx(self, *a):
        return -ENOSYS

    def sys_faccessat(self, dirfd, p, *a):
        return 0 if self.path(dirfd, p) in self.files else -ENOENT

    sys_faccessat2 = sys_faccessat

    def sys_access(self, p, *a):
        return self.sys_faccessat(AT_FDCWD, p)

    def sys_readlinkat(self, *a):
        return -ENOENT

    def sys_readlink(self, *a):
        return -ENOENT

    def sys_unlinkat(self, dirfd, p, *a):
        return 0 if self.files.pop(self.path(dirfd, p), None) else -ENOENT

    def sys_unlink(self, p, *a):
        return self.sys_unlinkat(AT_FDCWD, p)

    def sys_getcwd(self, p, n, *a):
        self.wr(p, b'/\0')
        return 2

    def sys_chdir(self, *a):
        return 0

    def sys_umask(self, *a):
        return 0o22

    def sys_getdents64(self, *a):
        return 0

    def sys_ppoll(self, fds, n, *a):
        for i in range(n):
            fd, events, _ = struct.unpack('<ihh', self.rd(fds + 8 * i, 8))
            self.wr(fds + 8 * i + 6, struct.pack('<h', events & 5))
        return n

    def sys_poll(self, fds, n, *a):
        return self.sys_ppoll(fds, n)

    def sys_pipe2(self, *a):
        return -ENOSYS

    sys_pipe = sys_pipe2


def run(program, argv=None, stdin=b'', files=None, env=None, max_insns=0, strace=False, uc=None):
    """run a static program (its bytes) and return the Linux object: exit_code, stdout, stderr, files, counts,
    unknown, fault, seconds"""
    lx = Linux(program, argv or ['prog'], env, stdin, files, uc, strace)
    return lx.run(max_insns)


def compare(a, b, argv=None, stdin=b'', files=None, max_insns=0):
    """run two programs on the same arguments, input and files: (same, report lines, the two Linux objects)"""
    ra = run(a, argv, stdin, files, max_insns=max_insns)
    rb = run(b, argv, stdin, files, max_insns=max_insns)
    lines = []
    for what, x, y in (('exit status', ra.exit_code, rb.exit_code), ('stdout', bytes(ra.stdout), bytes(rb.stdout)),
                       ('stderr', bytes(ra.stderr), bytes(rb.stderr)), ('fault', ra.fault, rb.fault)):
        if x != y:
            if isinstance(x, bytes):
                i = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))
                lines.append(f'{what} differs at byte {i} of {len(x)} and {len(y)}: {x[i:i + 40]!r} / {y[i:i + 40]!r}')
            else:
                lines.append(f'{what}: {x} / {y}')
    stopped = [f'{n}: {r.fault}' for n, r in (('first', ra), ('second', rb)) if r.fault and not (max_insns and ra.fault and rb.fault)]
    differ = bool(lines)
    lines = stopped + [x for x in lines if not (stopped and x.startswith('fault'))]
    same = not differ and not stopped
    lines.insert(0, ('same' if same else 'NOT COMPARED, a program did not finish' if stopped else 'DIFFERENT') + f': exit {ra.exit_code} / {rb.exit_code}, {len(ra.stdout)} / '
                 f'{len(rb.stdout)} bytes of output, {ra.seconds:.2f} / {rb.seconds:.2f} s emulated')
    return same, lines, ra, rb


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['--compare']:
        ap = argparse.ArgumentParser(prog='santa emu --compare')
        ap.add_argument('a')
        ap.add_argument('b')
        ap.add_argument('args', nargs=argparse.REMAINDER)
        ap.add_argument('--stdin')
        ap.add_argument('--max-insns', type=int, default=0)
        c = ap.parse_args(argv[1:])
        same, lines, _, _ = compare(open(c.a, 'rb').read(), open(c.b, 'rb').read(), [c.a] + c.args,
                                    open(c.stdin, 'rb').read() if c.stdin else b'', None, c.max_insns)
        print('\n'.join(lines))
        return 0 if same else 1
    ap = argparse.ArgumentParser(prog='santa emu', description=__doc__.split('\n\n')[0])
    ap.add_argument('program')
    ap.add_argument('args', nargs=argparse.REMAINDER)
    ap.add_argument('--stdin', help='a file to read standard input from')
    ap.add_argument('--file', action='append', default=[], help='NAME=PATH: a file the program can open as NAME')
    ap.add_argument('--max-insns', type=int, default=0, help='stop after this many instructions (0: no limit)')
    ap.add_argument('--strace', action='store_true', help='print every system call to stderr')
    a = ap.parse_args(argv)
    files = {}
    for spec in a.file:
        name, _, path = spec.partition('=')
        files[name] = open(path, 'rb').read()
    lx = run(open(a.program, 'rb').read(), [a.program] + a.args, open(a.stdin, 'rb').read() if a.stdin else b'',
             files, None, a.max_insns, a.strace)
    sys.stdout.buffer.write(bytes(lx.stdout))
    sys.stdout.flush()
    sys.stderr.buffer.write(bytes(lx.stderr))
    for t in lx.trace:
        print(t, file=sys.stderr)
    if lx.fault:
        print(f'santa emu: {lx.fault}', file=sys.stderr)
    if lx.unknown:
        print('santa emu: system calls not emulated: ' + ', '.join(f'{k} x{v}' for k, v in lx.unknown.items()),
              file=sys.stderr)
    return lx.exit_code if lx.exit_code is not None else 139


if __name__ == '__main__':
    sys.exit(main())
