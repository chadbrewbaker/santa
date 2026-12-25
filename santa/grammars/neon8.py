"""NEON on 8-bit lanes: models of the lane-wise instructions, and their check against the real instructions.

Every instruction here works lane by lane (no `ext`, `tbl`, pairwise or widening forms), so one lane is the
whole story. Forms:

  B  binary        Vd = op(Vn, Vm)                      e.g. add, pmul, cmhs, ushl
  U  unary         Vd = op(Vn)                          e.g. cnt, rbit, clz, neg
  I  immediate     Vd = op(Vn, #k), one form per k      e.g. ushr #3, shl #2
  A  accumulate    Vd = op(Vd, Vn, Vm)                  mla, mls, uaba, saba, bsl
  AI accumulate #  Vd = op(Vd, Vn, #k)                  usra, ssra, ursra, srsra, sli, sri

Semantics follow the Arm ARM pseudocode (shifts by a register take the signed low byte; rounding adds
1 << (n-1) before an n-bit right shift, in unbounded integers; saturating forms clamp). `check` builds a C
program with arm_neon.h that runs every form on every (Vn, Vm) byte pair (accumulate forms: every pair
with 8 values of Vd) and compares a digest of the results with this model. AI-assisted (Claude), human
review required.
"""
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile


def s8(x):
    return x - 256 if x & 128 else x


def u8(x):
    return x & 255


def sat_u(x):
    return 0 if x < 0 else 255 if x > 255 else x


def sat_s(x):
    return u8(-128 if x < -128 else 127 if x > 127 else x)


def _shl_reg(a, b, signed, rnd, sat):
    """ushl/sshl/urshl/srshl/uqshl/sqshl/uqrshl/sqrshl: shift a by the signed low byte of b."""
    v = s8(a) if signed else a
    sh = s8(b)
    if sh >= 0:
        r = v << sh
    else:
        n = -sh
        r = (v + ((1 << (n - 1)) if rnd else 0)) >> n
    if sat:
        return sat_s(r) if signed else sat_u(r)
    return u8(r)


def _cls(a):
    v = s8(a)
    x = a ^ (255 if v < 0 else 0)
    n = 0
    for i in range(6, -1, -1):
        if x >> i & 1:
            break
        n += 1
    return n


def _clz(a):
    return 8 - a.bit_length()


def _rbit(a):
    return int(f'{a:08b}'[::-1], 2)


def _pmul(a, b):
    r = 0
    for i in range(8):
        if b >> i & 1:
            r ^= a << i
    return r & 255


BINARY = {
    'add': lambda a, b: u8(a + b), 'sub': lambda a, b: u8(a - b), 'mul': lambda a, b: u8(a * b), 'pmul': _pmul,
    'and': lambda a, b: a & b, 'orr': lambda a, b: a | b, 'eor': lambda a, b: a ^ b,
    'bic': lambda a, b: a & ~b & 255, 'orn': lambda a, b: (a | ~b) & 255,
    'uqadd': lambda a, b: sat_u(a + b), 'sqadd': lambda a, b: sat_s(s8(a) + s8(b)),
    'uqsub': lambda a, b: sat_u(a - b), 'sqsub': lambda a, b: sat_s(s8(a) - s8(b)),
    'uhadd': lambda a, b: (a + b) >> 1, 'shadd': lambda a, b: u8((s8(a) + s8(b)) >> 1),
    'urhadd': lambda a, b: (a + b + 1) >> 1, 'srhadd': lambda a, b: u8((s8(a) + s8(b) + 1) >> 1),
    'uhsub': lambda a, b: u8((a - b) >> 1), 'shsub': lambda a, b: u8((s8(a) - s8(b)) >> 1),
    'uabd': lambda a, b: abs(a - b), 'sabd': lambda a, b: u8(abs(s8(a) - s8(b))),
    'umax': max, 'umin': min, 'smax': lambda a, b: a if s8(a) >= s8(b) else b,
    'smin': lambda a, b: a if s8(a) <= s8(b) else b,
    'cmeq': lambda a, b: 255 if a == b else 0, 'cmhs': lambda a, b: 255 if a >= b else 0,
    'cmhi': lambda a, b: 255 if a > b else 0, 'cmge': lambda a, b: 255 if s8(a) >= s8(b) else 0,
    'cmgt': lambda a, b: 255 if s8(a) > s8(b) else 0, 'cmtst': lambda a, b: 255 if a & b else 0,
    'ushl': lambda a, b: _shl_reg(a, b, False, False, False), 'sshl': lambda a, b: _shl_reg(a, b, True, False, False),
    'urshl': lambda a, b: _shl_reg(a, b, False, True, False), 'srshl': lambda a, b: _shl_reg(a, b, True, True, False),
    'uqshl': lambda a, b: _shl_reg(a, b, False, False, True), 'sqshl': lambda a, b: _shl_reg(a, b, True, False, True),
    'uqrshl': lambda a, b: _shl_reg(a, b, False, True, True), 'sqrshl': lambda a, b: _shl_reg(a, b, True, True, True),
}

UNARY = {
    'abs': lambda a: u8(abs(s8(a))), 'neg': lambda a: u8(-a), 'mvn': lambda a: ~a & 255, 'cnt': lambda a: bin(a).count('1'),
    'rbit': _rbit, 'cls': _cls, 'clz': _clz, 'sqabs': lambda a: sat_s(abs(s8(a))), 'sqneg': lambda a: sat_s(-s8(a)),
}

# immediate forms: name -> (range of k, f(a, k))
IMM = {
    'shl': (range(0, 8), lambda a, k: u8(a << k)),
    'ushr': (range(1, 9), lambda a, k: a >> k),
    'sshr': (range(1, 9), lambda a, k: u8(s8(a) >> k)),
    'urshr': (range(1, 9), lambda a, k: (a + (1 << (k - 1))) >> k),
    'srshr': (range(1, 9), lambda a, k: u8((s8(a) + (1 << (k - 1))) >> k)),
    'uqshl': (range(0, 8), lambda a, k: sat_u(a << k)),
    'sqshl': (range(0, 8), lambda a, k: sat_s(s8(a) << k)),
    'sqshlu': (range(0, 8), lambda a, k: sat_u(s8(a) << k)),
}

ACC = {
    'mla': lambda d, a, b: u8(d + a * b), 'mls': lambda d, a, b: u8(d - a * b),
    'uaba': lambda d, a, b: u8(d + abs(a - b)), 'saba': lambda d, a, b: u8(d + abs(s8(a) - s8(b))),
    'bsl': lambda d, a, b: (d & a) | (~d & b & 255),
}

ACC_IMM = {
    'usra': (range(1, 9), lambda d, a, k: u8(d + (a >> k))),
    'ssra': (range(1, 9), lambda d, a, k: u8(d + (s8(a) >> k))),
    'ursra': (range(1, 9), lambda d, a, k: u8(d + ((a + (1 << (k - 1))) >> k))),
    'srsra': (range(1, 9), lambda d, a, k: u8(d + ((s8(a) + (1 << (k - 1))) >> k))),
    'sli': (range(0, 8), lambda d, a, k: u8(a << k) | (d & ((1 << k) - 1))),
    'sri': (range(1, 9), lambda d, a, k: (a >> k) | (d & ~(255 >> k) & 255)),
}

D_VALUES = (0, 1, 0x55, 0x7f, 0x80, 0xaa, 0xfe, 0xff)


def forms():
    """(form name, kind, f) for every form: kind B (a, b), U (a), I (a) with k fixed, A (d, a, b), AI (d, a)."""
    out = [(n, 'B', f) for n, f in BINARY.items()] + [(n, 'U', f) for n, f in UNARY.items()]
    for n, (ks, f) in IMM.items():
        out += [(f'{n} #{k}', 'I', (lambda f, k: lambda a: f(a, k))(f, k)) for k in ks]
    out += [(n, 'A', f) for n, f in ACC.items()]
    for n, (ks, f) in ACC_IMM.items():
        out += [(f'{n} #{k}', 'AI', (lambda f, k: lambda d, a: f(d, a, k))(f, k)) for k in ks]
    return out


def size():
    fs = forms()
    return {'instructions': len(BINARY) + len(UNARY) + len(IMM) + len(ACC) + len(ACC_IMM), 'forms': len(fs)}


def table(f, kind):
    """The form's full table: bytes over the inputs it reads (B, AI: 65,536; U, I: 256; A: 8 x 65,536)."""
    if kind == 'B':
        return bytes(f(a, b) for a in range(256) for b in range(256))
    if kind in ('U', 'I'):
        return bytes(f(a) for a in range(256))
    if kind == 'AI':
        return bytes(f(d, a) for d in range(256) for a in range(256))
    return bytes(f(d, a, b) for d in D_VALUES for a in range(256) for b in range(256))


def digest(f, kind):
    return hashlib.sha256(table(f, kind)).hexdigest()[:16]


# ---------------------------------------------------------------- the check against hardware

INTRIN = {
    'add': 'vaddq_u8(a, b)', 'sub': 'vsubq_u8(a, b)', 'mul': 'vmulq_u8(a, b)',
    'pmul': 'vreinterpretq_u8_p8(vmulq_p8(vreinterpretq_p8_u8(a), vreinterpretq_p8_u8(b)))',
    'and': 'vandq_u8(a, b)', 'orr': 'vorrq_u8(a, b)', 'eor': 'veorq_u8(a, b)', 'bic': 'vbicq_u8(a, b)',
    'orn': 'vornq_u8(a, b)', 'uqadd': 'vqaddq_u8(a, b)', 'sqadd': 'S(vqaddq_s8(s(a), s(b)))',
    'uqsub': 'vqsubq_u8(a, b)', 'sqsub': 'S(vqsubq_s8(s(a), s(b)))', 'uhadd': 'vhaddq_u8(a, b)',
    'shadd': 'S(vhaddq_s8(s(a), s(b)))', 'urhadd': 'vrhaddq_u8(a, b)', 'srhadd': 'S(vrhaddq_s8(s(a), s(b)))',
    'uhsub': 'vhsubq_u8(a, b)', 'shsub': 'S(vhsubq_s8(s(a), s(b)))', 'uabd': 'vabdq_u8(a, b)',
    'sabd': 'S(vabdq_s8(s(a), s(b)))', 'umax': 'vmaxq_u8(a, b)', 'umin': 'vminq_u8(a, b)',
    'smax': 'S(vmaxq_s8(s(a), s(b)))', 'smin': 'S(vminq_s8(s(a), s(b)))', 'cmeq': 'vceqq_u8(a, b)',
    'cmhs': 'vcgeq_u8(a, b)', 'cmhi': 'vcgtq_u8(a, b)', 'cmge': 'vcgeq_s8(s(a), s(b))', 'cmgt': 'vcgtq_s8(s(a), s(b))',
    'cmtst': 'vtstq_u8(a, b)', 'ushl': 'vshlq_u8(a, s(b))', 'sshl': 'S(vshlq_s8(s(a), s(b)))',
    'urshl': 'vrshlq_u8(a, s(b))', 'srshl': 'S(vrshlq_s8(s(a), s(b)))', 'uqshl': 'vqshlq_u8(a, s(b))',
    'sqshl': 'S(vqshlq_s8(s(a), s(b)))', 'uqrshl': 'vqrshlq_u8(a, s(b))', 'sqrshl': 'S(vqrshlq_s8(s(a), s(b)))',
    'abs': 'S(vabsq_s8(s(a)))', 'neg': 'S(vnegq_s8(s(a)))', 'mvn': 'vmvnq_u8(a)', 'cnt': 'vcntq_u8(a)',
    'rbit': 'vrbitq_u8(a)', 'cls': 'S(vclsq_s8(s(a)))', 'clz': 'vclzq_u8(a)', 'sqabs': 'S(vqabsq_s8(s(a)))',
    'sqneg': 'S(vqnegq_s8(s(a)))',
    'shl': 'vshlq_n_u8(a, K)', 'ushr': 'vshrq_n_u8(a, K)', 'sshr': 'S(vshrq_n_s8(s(a), K))',
    'urshr': 'vrshrq_n_u8(a, K)', 'srshr': 'S(vrshrq_n_s8(s(a), K))', 'uqshl#': 'vqshlq_n_u8(a, K)',
    'sqshl#': 'S(vqshlq_n_s8(s(a), K))', 'sqshlu': 'vqshluq_n_s8(s(a), K)',
    'mla': 'vmlaq_u8(d, a, b)', 'mls': 'vmlsq_u8(d, a, b)', 'uaba': 'vabaq_u8(d, a, b)',
    'saba': 'S(vabaq_s8(s(d), s(a), s(b)))', 'bsl': 'vbslq_u8(d, a, b)',
    'usra': 'vsraq_n_u8(d, a, K)', 'ssra': 'S(vsraq_n_s8(s(d), s(a), K))', 'ursra': 'vrsraq_n_u8(d, a, K)',
    'srsra': 'S(vrsraq_n_s8(s(d), s(a), K))', 'sli': 'vsliq_n_u8(d, a, K)', 'sri': 'vsriq_n_u8(d, a, K)',
}


def c_program():
    """C that prints one line per form: its name and the SHA-256-16 of its table (the same order as table)."""
    fs = forms()
    body = []
    for i, (name, kind, _) in enumerate(fs):
        base, _, k = name.partition(' #')
        key = base + '#' if kind == 'I' and base in ('uqshl', 'sqshl') else base
        expr = INTRIN[key].replace('K', k or '0')
        if kind == 'B':
            loop = (f'for (int x = 0; x < 256; x++) for (int y = 0; y < 256; y += 16) {{ uint8x16_t a = vdupq_n_u8(x), '
                    f'b = vaddq_u8(vdupq_n_u8(y), IOTA), d = vdupq_n_u8(0); (void)d; uint8x16_t r = {expr}; vst1q_u8(buf + n, r); n += 16; }}')
        elif kind in ('U', 'I'):
            loop = (f'for (int x = 0; x < 256; x += 16) {{ uint8x16_t a = vaddq_u8(vdupq_n_u8(x), IOTA), b = a, d = a; (void)b; (void)d; '
                    f'uint8x16_t r = {expr}; vst1q_u8(buf + n, r); n += 16; }}')
        elif kind == 'AI':
            loop = (f'for (int z = 0; z < 256; z++) for (int x = 0; x < 256; x += 16) {{ uint8x16_t d = vdupq_n_u8(z), '
                    f'a = vaddq_u8(vdupq_n_u8(x), IOTA), b = a; (void)b; uint8x16_t r = {expr}; vst1q_u8(buf + n, r); n += 16; }}')
        else:
            loop = (f'for (int zi = 0; zi < 8; zi++) for (int x = 0; x < 256; x++) for (int y = 0; y < 256; y += 16) {{ '
                    f'uint8x16_t d = vdupq_n_u8(DV[zi]), a = vdupq_n_u8(x), b = vaddq_u8(vdupq_n_u8(y), IOTA); '
                    f'uint8x16_t r = {expr}; vst1q_u8(buf + n, r); n += 16; }}')
        body.append(f'  {{ size_t n = 0; {loop} out("{name}", buf, n); }}')
    dv = ', '.join(str(v) for v in D_VALUES)
    return f'''/* generated by santa grammar check: NEON 8-bit lane forms against santa/grammars/neon8.py */
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint8_t buf[8 * 65536];
static const uint8_t DV[8] = {{ {dv} }};
static int8x16_t s(uint8x16_t x) {{ return vreinterpretq_s8_u8(x); }}
static uint8x16_t S(int8x16_t x) {{ return vreinterpretq_u8_s8(x); }}
{SHA256_C}
static void out(const char *name, const uint8_t *p, size_t n) {{
  uint8_t h[32]; sha256(p, n, h); printf("%s\\t", name);
  for (int i = 0; i < 8; i++) printf("%02x", h[i]); printf("\\n");
}}
int main(void) {{
  const uint8_t io[16] = {{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}};
  uint8x16_t IOTA = vld1q_u8(io);
{chr(10).join(body)}
  return 0;
}}
'''


SHA256_C = r'''
static const uint32_t K256[64] = {0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,
0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,
0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,
0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,
0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,
0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,
0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha_block(uint32_t *H, const uint8_t *p) {
  uint32_t w[64];
  for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4*i] << 24 | (uint32_t)p[4*i+1] << 16 | (uint32_t)p[4*i+2] << 8 | p[4*i+3];
  for (int i = 16; i < 64; i++) { uint32_t s0 = ROR(w[i-15], 7) ^ ROR(w[i-15], 18) ^ (w[i-15] >> 3);
    uint32_t s1 = ROR(w[i-2], 17) ^ ROR(w[i-2], 19) ^ (w[i-2] >> 10); w[i] = w[i-16] + s0 + w[i-7] + s1; }
  uint32_t a=H[0],b=H[1],c=H[2],d=H[3],e=H[4],f=H[5],g=H[6],h=H[7];
  for (int i = 0; i < 64; i++) { uint32_t t1 = h + (ROR(e,6)^ROR(e,11)^ROR(e,25)) + ((e&f)^(~e&g)) + K256[i] + w[i];
    uint32_t t2 = (ROR(a,2)^ROR(a,13)^ROR(a,22)) + ((a&b)^(a&c)^(b&c)); h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2; }
  H[0]+=a; H[1]+=b; H[2]+=c; H[3]+=d; H[4]+=e; H[5]+=f; H[6]+=g; H[7]+=h;
}
static void sha256(const uint8_t *p, size_t n, uint8_t *out) {
  uint32_t H[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  size_t i = 0; for (; i + 64 <= n; i += 64) sha_block(H, p + i);
  uint8_t t[128]; size_t r = n - i; memcpy(t, p + i, r); t[r] = 0x80; size_t L = (r < 56) ? 64 : 128;
  memset(t + r + 1, 0, L - r - 1); uint64_t bits = (uint64_t)n * 8; for (int k = 0; k < 8; k++) t[L-1-k] = (uint8_t)(bits >> (8*k));
  sha_block(H, t); if (L == 128) sha_block(H, t + 64);
  for (int k = 0; k < 8; k++) { out[4*k] = H[k] >> 24; out[4*k+1] = H[k] >> 16; out[4*k+2] = H[k] >> 8; out[4*k+3] = H[k]; }
}
'''


def check(cc=None, keep=None):
    """Compile and run the C on this machine (AArch64 only); returns (matches, mismatches, notes)."""
    if platform.machine().lower() not in ('aarch64', 'arm64'):
        return None, None, f'not an AArch64 machine ({platform.machine()}): write the C with --emit and run it there'
    cc = cc or shutil.which('cc') or shutil.which('clang') or shutil.which('gcc')
    d = tempfile.mkdtemp(prefix='santa_neon8_')
    src, exe = os.path.join(d, 'neon8.c'), os.path.join(d, 'neon8')
    open(src, 'w').write(c_program())
    r = subprocess.run([cc, '-O1', '-o', exe, src], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    hw = dict(l.split('\t') for l in subprocess.run([exe], capture_output=True, text=True, check=True).stdout.split('\n') if l)
    return compare(hw)


def compare(hw):
    good, bad = [], []
    for name, kind, f in forms():
        (good if hw.get(name) == digest(f, kind) else bad).append(name)
    return good, bad, ''
