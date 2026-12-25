"""GPU targets for SANTA gallery entries: WebGPU (WGSL, through wgpu-py) and Metal (MSL, through PyObjC).

AI-assisted (Claude), human review required.

A GPU gallery entry keeps its C input (the contract, run on the CPU as the reference) and adds GPU outputs,
output.wgsl and/or output.metal. This module runs such a kernel over an index range and returns the words it
wrote, so the entry's gpu_check.py can compare them with the C reference and time both. GPU results are never
trusted on their own: every claim in a GPU entry is a comparison with the C reference on the CPU.

Kernel convention (both languages):
  binding / buffer 0: P, read-only u32 words. P[0] = 0 (reserved), P[1] = count (threads), P[2] = row stride for
                      the WebGPU 2-D dispatch (thread index = id.x + id.y * P[2]), P[3..] = the kernel's own
                      parameters; kernels that cover ranges larger than one dispatch take the chunk's base in P[3].
  binding / buffer 1: out, u32 words, read-write (out_words per thread, laid out as the kernel chooses), zeroed
                     before the first run (kernels may accumulate into it with atomics).
  binding / buffer 2: inp, u32 words, read-only (at least 4 words, also when unused).
WGSL: @group(0) @binding(0) var<storage, read> P: array<u32>; @binding(1) ... out; @binding(2) ... inp;
      entry point with @workgroup_size(256) and @builtin(global_invocation_id) id: vec3<u32>.
MSL:  kernel void NAME(device const uint *P [[buffer(0)]], device uint *out [[buffer(1)]],
      device const uint *inp [[buffer(2)]], uint i [[thread_position_in_grid]]); Metal dispatches exactly
      count threads, compiled with fast math off.

Backends: webgpu() and metal() return a backend or None (with the reason in .why), so callers can skip cleanly.
Neither is needed by the rest of SANTA. On a machine without a GPU, Mesa's lavapipe (software Vulkan) gives
WebGPU a CPU adapter: correct results for testing, meaningless timings; hardware() tells them apart.
"""

import os
import subprocess
import tempfile
import time

WG = 256                     # threads per workgroup / threadgroup


class Unavailable:
    def __init__(self, why):
        self.why = why

    def __bool__(self):
        return False


def _np():
    import numpy as np
    return np


class WebGPU:
    name = 'webgpu'

    def __init__(self):
        import wgpu
        self.wgpu = wgpu
        self.adapter = wgpu.gpu.request_adapter_sync(power_preference='high-performance')
        if self.adapter is None:
            raise RuntimeError('no WebGPU adapter')
        lim = self.adapter.limits
        want = {k: lim[k] for k in ('max-storage-buffer-binding-size', 'max-buffer-size') if k in lim}
        self.timestamps = 'timestamp-query' in self.adapter.features
        self.int64 = 'shader-int64' in self.adapter.features      # u64 in WGSL (a wgpu extension, not core WGSL)
        feats = [f for f in ('timestamp-query', 'shader-int64', 'subgroup') if f in self.adapter.features]
        self.device = self.adapter.request_device_sync(required_limits=want, required_features=feats)
        self.max_binding = want.get('max-storage-buffer-binding-size', 128 << 20)
        self.info = self.adapter.info
        self._cache = {}
        self.timing = None
        S = wgpu.ShaderStage.COMPUTE
        B = wgpu.BufferBindingType
        self.bgl = self.device.create_bind_group_layout(entries=[      # explicit: 'auto' drops bindings a kernel never uses
            {'binding': 0, 'visibility': S, 'buffer': {'type': B.read_only_storage}},
            {'binding': 1, 'visibility': S, 'buffer': {'type': B.storage}},
            {'binding': 2, 'visibility': S, 'buffer': {'type': B.read_only_storage}}])
        self.layout = self.device.create_pipeline_layout(bind_group_layouts=[self.bgl])

    def describe(self):
        i = self.info
        return f"WebGPU {i.get('device', '?')} ({i.get('backend_type', '?')}, {i.get('adapter_type', '?')})"

    def hardware(self):
        return self.info.get('adapter_type') not in ('CPU', 'cpu')

    def _pipeline(self, src, entry):
        key = (src, entry)
        if key not in self._cache:
            sm = self.device.create_shader_module(code=src)
            self._cache[key] = self.device.create_compute_pipeline(layout=self.layout, compute={'module': sm, 'entry_point': entry})
        return self._cache[key]

    def run(self, src, entry, n, out_words, params=(), inp=None, reps=1, wg=WG):
        """Run n threads; returns (u32 array of n * out_words words, seconds per run of the n threads).
        wg must match the kernel's @workgroup_size."""
        np, wgpu, d = _np(), self.wgpu, self.device
        groups = (n + wg - 1) // wg
        gx = min(groups, 32768)
        gy = (groups + gx - 1) // gx
        P = np.array([0, n, gx * wg] + list(params), dtype=np.uint32)
        U = wgpu.BufferUsage
        pbuf = d.create_buffer_with_data(data=P.tobytes(), usage=U.STORAGE)
        obuf = d.create_buffer(size=max(16, 4 * n * out_words), usage=U.STORAGE | U.COPY_SRC)
        ibytes = (np.asarray(inp, dtype=np.uint32).tobytes() if inp is not None else b'') or bytes(16)
        ibuf = d.create_buffer_with_data(data=ibytes + bytes((-len(ibytes)) % 16), usage=U.STORAGE)
        pipe = self._pipeline(src, entry)
        bg = d.create_bind_group(layout=self.bgl, entries=[
            {'binding': 0, 'resource': {'buffer': pbuf}}, {'binding': 1, 'resource': {'buffer': obuf}},
            {'binding': 2, 'resource': {'buffer': ibuf}}])

        def go(k):
            e = d.create_command_encoder()
            for _ in range(k):
                c = e.begin_compute_pass(); c.set_pipeline(pipe); c.set_bind_group(0, bg); c.dispatch_workgroups(gx, gy); c.end()
            d.queue.submit([e.finish()])

        go(1)
        out = np.frombuffer(d.queue.read_buffer(obuf), dtype=np.uint32)[:n * out_words].copy()
        secs = None
        if reps > 1 and self.timestamps:              # GPU timestamps around one pass of reps dispatches
            qs = d.create_query_set(type='timestamp', count=2)
            rb = d.create_buffer(size=16, usage=U.QUERY_RESOLVE | U.COPY_SRC)
            e = d.create_command_encoder()
            c = e.begin_compute_pass(timestamp_writes={'query_set': qs, 'beginning_of_pass_write_index': 0, 'end_of_pass_write_index': 1})
            c.set_pipeline(pipe); c.set_bind_group(0, bg)
            for _ in range(reps):
                c.dispatch_workgroups(gx, gy)
            c.end()
            e.resolve_query_set(qs, 0, 2, rb, 0)
            d.queue.submit([e.finish()])
            t = np.frombuffer(d.queue.read_buffer(rb), dtype=np.uint64)
            secs = float(t[1] - t[0]) * 1e-9 / reps if t[1] > t[0] else None
            self.timing = 'GPU timestamps'
        if reps > 1 and secs is None:
            # fallback (wgpu's Metal backend returns zero timestamps on Apple GPUs): wall clock around batches of
            # reps and 3 * reps dispatches, best of 3 each; the difference cancels submission and readback costs
            small = d.create_buffer(size=16, usage=U.COPY_DST | U.COPY_SRC)

            def batch(k):
                t0 = time.perf_counter()
                go(k)
                e = d.create_command_encoder(); e.copy_buffer_to_buffer(obuf, 0, small, 0, 16); d.queue.submit([e.finish()])
                d.queue.read_buffer(small)             # waits for the dispatches
                return time.perf_counter() - t0
            t1 = min(batch(reps) for _ in range(3))
            t3 = min(batch(3 * reps) for _ in range(3))
            secs = (t3 - t1) / (2 * reps) if t3 > t1 else t3 / (3 * reps)
            self.timing = 'wall clock, difference of two batch sizes'
        return out, secs


class Metal:
    name = 'metal'

    def __init__(self):
        import Metal as M
        self.M = M
        self.dev = M.MTLCreateSystemDefaultDevice()
        if self.dev is None:
            raise RuntimeError('no Metal device')
        self.queue = self.dev.newCommandQueue()
        self._cache = {}
        self.timing = 'GPU timestamps'

    def describe(self):
        return f'Metal {self.dev.name()}'

    def hardware(self):
        return True

    def _pipeline(self, src, entry):
        key = (src, entry)
        if key not in self._cache:
            M = self.M
            opts = M.MTLCompileOptions.new()
            if hasattr(opts, 'setMathMode_'):
                opts.setMathMode_(0)                   # MTLMathModeSafe: no fast-math rewrites
            else:
                opts.setFastMathEnabled_(False)
            lib, err = self.dev.newLibraryWithSource_options_error_(src, opts, None)
            if lib is None:
                raise RuntimeError(f'Metal compile error: {err}')
            fn = lib.newFunctionWithName_(entry)
            if fn is None:
                raise RuntimeError(f'no kernel named {entry}')
            pso, err = self.dev.newComputePipelineStateWithFunction_error_(fn, None)
            if pso is None:
                raise RuntimeError(f'Metal pipeline error: {err}')
            self._cache[key] = pso
        return self._cache[key]

    def _buf(self, data_or_len):
        M = self.M
        if isinstance(data_or_len, int):              # zeroed, as WebGPU's buffers are (kernels that accumulate need it)
            n = max(16, data_or_len)
            buf = self.dev.newBufferWithLength_options_(n, M.MTLResourceStorageModeShared)
            buf.contents().as_buffer(n)[:] = bytes(n)
            return buf
        b = bytes(data_or_len) or bytes(16)
        return self.dev.newBufferWithBytes_length_options_(b, len(b), M.MTLResourceStorageModeShared)

    def run(self, src, entry, n, out_words, params=(), inp=None, reps=1, wg=WG):
        np, M = _np(), self.M
        pso = self._pipeline(src, entry)
        P = np.array([0, n, n] + list(params), dtype=np.uint32)
        pbuf, obuf = self._buf(P.tobytes()), self._buf(4 * n * out_words)
        ibuf = self._buf(np.asarray(inp, dtype=np.uint32).tobytes() if inp is not None else bytes(16))
        tg = min(wg, pso.maxTotalThreadsPerThreadgroup())

        def go(k):
            cb = self.queue.commandBuffer()
            for _ in range(k):
                enc = cb.computeCommandEncoder()
                enc.setComputePipelineState_(pso)
                enc.setBuffer_offset_atIndex_(pbuf, 0, 0); enc.setBuffer_offset_atIndex_(obuf, 0, 1); enc.setBuffer_offset_atIndex_(ibuf, 0, 2)
                enc.dispatchThreads_threadsPerThreadgroup_(M.MTLSizeMake(n, 1, 1), M.MTLSizeMake(tg, 1, 1))
                enc.endEncoding()
            cb.commit(); cb.waitUntilCompleted()
            return cb

        go(1)
        raw = obuf.contents().as_buffer(4 * n * out_words)
        out = np.frombuffer(raw, dtype=np.uint32).copy()
        secs = None
        if reps > 1:
            cb = go(reps)
            g = cb.GPUEndTime() - cb.GPUStartTime()     # GPU time of the whole command buffer
            secs = (g if g > 0 else None) and g / reps
        return out, secs


def webgpu():
    try:
        return WebGPU()
    except Exception as e:                              # no wgpu module, no adapter, ...
        return Unavailable(f'WebGPU unavailable: {e}')


def metal():
    try:
        return Metal()
    except Exception as e:
        return Unavailable(f'Metal unavailable: {e}')


def chunks(n, chunk=1 << 24):
    """(base, count) pieces of range(n); kernels that cover large ranges take base as their first parameter, P[3]."""
    base = 0
    while base < n:
        k = min(chunk, n - base)
        yield base, k
        base += k


def build_c(sources, so_path=None, flags=('-O2',)):
    """Compile C sources into a shared library for ctypes (the CPU reference and the CPU timing)."""
    import ctypes
    so_path = so_path or os.path.join(tempfile.mkdtemp(prefix='santa_gpu_'), 'ref.so')
    cmd = [os.environ.get('CC', 'cc'), *flags, '-shared', '-fPIC', '-o', so_path, *sources]
    subprocess.run(cmd, check=True)
    return ctypes.CDLL(so_path)


def backends(names=('webgpu', 'metal')):
    """The available backends among names, and the reasons for the others."""
    got, why = [], []
    for nm in names:
        b = webgpu() if nm == 'webgpu' else metal() if nm == 'metal' else Unavailable(f'unknown backend {nm}')
        (got if b else why).append(b if b else b.why)
    return got, why


# ---------------------------------------------------------------- persistent sessions (multi-dispatch algorithms)

class Session:
    """A kernel source with one persistent read-write buffer `mem` (binding 1) that stays on the GPU between
    dispatches, for algorithms that need many dispatches over the same data (a BFS level by level). P (binding 0)
    is [0, n, row stride, *params] per dispatch size n; binding 2 is an unused 16-byte buffer. run(seq, repeat)
    encodes seq = [(entry, n), ...] `repeat` times into one command buffer (Metal: one serial compute encoder, so
    each dispatch sees the previous one's writes; WebGPU: one compute pass, where each dispatch is its own usage
    scope) and returns its time: GPU time on Metal, wall clock on WebGPU. read(off, count) and write(off, words)
    move words of mem."""

    def __init__(self, backend, src, mem, params=(), wg=WG, entry_wg=None):
        np = _np()
        self.b, self.src, self.wg, self.params = backend, src, wg, list(params)
        self.entry_wg = dict(entry_wg or {})            # Metal: a threadgroup size per entry point (WebGPU: the WGSL's own)
        self.words = np.ascontiguousarray(mem, dtype=np.uint32)
        self._P = {}
        if backend.name == 'metal':
            self.mbuf = backend._buf(self.words.tobytes())
            self.ibuf = backend._buf(16)
        else:
            d, U = backend.device, backend.wgpu.BufferUsage
            data = self.words.tobytes()
            self.mbuf = d.create_buffer_with_data(data=data + bytes((-len(data)) % 16), usage=U.STORAGE | U.COPY_SRC | U.COPY_DST)
            self.ibuf = d.create_buffer_with_data(data=bytes(16), usage=U.STORAGE | U.COPY_SRC)

    def _p(self, n):
        np = _np()
        if n not in self._P:
            groups = (n + self.wg - 1) // self.wg
            gx = min(groups, 32768)
            gy = (groups + gx - 1) // gx
            P = np.array([0, n, gx * self.wg] + self.params, dtype=np.uint32)
            if self.b.name == 'metal':
                self._P[n] = (self.b._buf(P.tobytes()), None)
            else:
                d, U = self.b.device, self.b.wgpu.BufferUsage
                pb = d.create_buffer_with_data(data=P.tobytes(), usage=U.STORAGE)
                self._P[n] = (pb, (gx, gy))
        return self._P[n]

    def run(self, seq, repeat=1):
        b = self.b
        if b.name == 'metal':
            M = b.M
            cb = b.queue.commandBuffer()
            enc = cb.computeCommandEncoder()
            for _ in range(repeat):
                for entry, n in seq:
                    pso = b._pipeline(self.src, entry)
                    enc.setComputePipelineState_(pso)
                    enc.setBuffer_offset_atIndex_(self._p(n)[0], 0, 0)
                    enc.setBuffer_offset_atIndex_(self.mbuf, 0, 1); enc.setBuffer_offset_atIndex_(self.ibuf, 0, 2)
                    tg = min(self.entry_wg.get(entry, self.wg), pso.maxTotalThreadsPerThreadgroup())
                    enc.dispatchThreads_threadsPerThreadgroup_(M.MTLSizeMake(n, 1, 1), M.MTLSizeMake(tg, 1, 1))
            enc.endEncoding()
            cb.commit(); cb.waitUntilCompleted()
            return cb.GPUEndTime() - cb.GPUStartTime()
        d = b.device
        t0 = time.perf_counter()
        e = d.create_command_encoder()
        c = e.begin_compute_pass()
        for _ in range(repeat):
            for entry, n in seq:
                pb, (gx, gy) = self._p(n)
                bg = self._bg(pb)
                c.set_pipeline(b._pipeline(self.src, entry)); c.set_bind_group(0, bg); c.dispatch_workgroups(gx, gy)
        c.end()
        d.queue.submit([e.finish()])
        d.queue.read_buffer(self.ibuf)                    # waits for the submitted work
        return time.perf_counter() - t0

    def _bg(self, pb):
        key = id(pb)
        self._bgs = getattr(self, '_bgs', {})
        if key not in self._bgs:
            self._bgs[key] = self.b.device.create_bind_group(layout=self.b.bgl, entries=[
                {'binding': 0, 'resource': {'buffer': pb}}, {'binding': 1, 'resource': {'buffer': self.mbuf}},
                {'binding': 2, 'resource': {'buffer': self.ibuf}}])
        return self._bgs[key]

    def read(self, off, count):
        np = _np()
        if self.b.name == 'metal':
            raw = self.mbuf.contents().as_buffer(4 * (off + count))
            return np.frombuffer(raw, dtype=np.uint32)[off:off + count].copy()
        lo = (4 * off) // 4 * 4
        data = self.b.device.queue.read_buffer(self.mbuf, buffer_offset=lo, size=((4 * count + 3) // 4) * 4)
        return np.frombuffer(data, dtype=np.uint32)[:count].copy()

    def write(self, off, words):
        np = _np()
        w = np.ascontiguousarray(words, dtype=np.uint32)
        if self.b.name == 'metal':
            self.mbuf.contents().as_buffer(4 * (off + len(w)))[4 * off:4 * (off + len(w))] = w.tobytes()
        else:
            self.b.device.queue.write_buffer(self.mbuf, 4 * off, w.tobytes())
