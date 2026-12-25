# santa shuffle

Shortest sequences of SIMD shuffle instructions, with proofs that nothing shorter exists in the stated
instruction set, and the group theory of what fixed shuffles can reach at all. Pure Python, standard
library only.

    python3 -m santa shuffle presets
    python3 -m santa shuffle search --isa avx512 --preset prev-byte --no-tables --max-len 2 --all
    python3 -m santa shuffle search --isa neon --inputs A,B --target "A0..14:2 B0..14:2"
    python3 -m santa shuffle group  --isa neon --preset reverse

## The model

A register is a row of byte tokens ("byte j of input A", or zero). A shuffle only moves tokens, so each
instruction, with its immediate fixed, is an index map: output byte i comes from byte k of the first or
second source, or is zero. The maps are written from the Arm ARM (NEON) and the Intel SDM (AVX-512), in the
operand order of the printed assembly, and `tests/test_shuffle.py` checks them against the definitions.

| ISA | Fixed shuffles | Table instructions (any arrangement, given an index constant) |
|:--|:--|:--|
| NEON, 16 bytes | `ext #1..15`; `zip1/2`, `uzp1/2`, `trn1/2` at .16b .8h .4s .2d; `rev16/32/64` | `tbl` (1 or 2 registers) |
| AVX-512, 64 bytes | `valignq 1..7`, `valignd 1..15`, `vpalignr 1..15`, `vpshldq`/`vpshrdq 8..56`, `vpunpck{l,h}{bw,wd,dq,qdq}`, `vpslldq`/`vpsrldq 1..15`, and (unless `--small`) all 256 immediates of `vpshufd`, `vpermq`, `vshufi64x2` | `vpermb`, `vpermi2b`, `vpshufb` (within 128-bit lanes) |

Ports for the cost line (AVX-512): `valignq`, `vpalignr`, `vpermb`, `vpshufb` on port 5 and `vpshldq` on
port 0 were measured on our Xeon; `vpermi2b` is 2 uops on port 5, measured; the rest come from Intel's
tables and are marked so. NEON: every shuffle takes one slot of the M2's pool of four SIMD pipes.

## What `search` proves

It searches length by length over straight-line programs that may reuse any earlier result. Reporting
length L means every program of every length below L was tried: the minimality claim (Chapter 15,
Theorem 15.1), for this instruction set only. Two restrictions are printed with every answer:

* a table instruction is tried only as the last instruction;
* results that hold no byte the target needs are dropped. That loses nothing (such a result can only
  supply don't-care bytes, which any existing register supplies as well), and a test compares the search
  with and without the pruning on random targets.

Every program printed is replayed from the inputs, independently of the search, and compared with the target.
Among the shortest programs it lists the ones without table instructions first, then by the port floor of
Chapter 4 (Theorem 4.3).

## What `group` proves

The fixed one-register shuffles (and two-register ones given the same register twice) are permutations of
the byte positions. Schreier-Sims gives the order of the group they generate and decides whether a target
permutation is in it, at any length. When the group has at most two million elements, a breadth-first search
of its Cayley graph gives exact distances and the diameter; its element count is checked against the
Schreier-Sims order. The claims cover sequences of one-register shuffles only: two-register shuffles of
different values, blends and table lookups can reach more.

## Superoptimizing against the port floor

    python3 -m santa shuffle search --isa avx512 --preset prev-byte --max-len 2 --objective floor

With `--objective floor`, the search keeps going past the shortest length and returns the program with the least
port floor (Chapter 4, Theorem 4.3) among all programs up to `--max-len`. Every shuffle takes at least one slot
of the vector ports (2 on the Xeon's 512-bit path, a pool of 4 on the M2), so any program of n instructions has
floor at least n/2 (n/4). When that bound for n = max-len + 1 already reaches the best floor found, the answer
is optimal over every length, and the tool says so.

AVX-512 previous byte, with table instructions: the shortest program is one `vpermi2b` (2 uops on port 5: a floor
of 2 cycles per use), but the cheapest is `valignq 7` + `vpshldq 8` (one uop on port 5, one on port 0: 1 cycle),
optimal over every length (3 or more shuffles need at least 1.5).

## Results so far (2026-12-07)

| Question | Answer | Evidence |
|:--|:--|:--|
| NEON previous byte across blocks | `ext #15`, 1 instruction | searched |
| NEON byte reverse | 2: `ext #8` then `rev64` (2 programs); none in 1 | searched |
| NEON interleave / even bytes / qword rotate / pair swap | 1 each (`zip1`, `uzp1`, `ext #8`, `rev16`) | searched |
| AVX-512 previous byte (Appendix D, D.6), fixed shuffles | 2: `valignq 7` + `vpshldq 8`, also `valignq 7` + `vpshrdq 56` and `valignq 6` + `vpalignr 15`; none in 1 | searched over 846 fixed shuffles in 0.2 s |
| ... ranked by ports | the `vpshldq` and `vpshrdq` pairs split ports 0 and 5 (floor 1 cycle); the `vpalignr` pair puts both on port 5 (floor 2) | Theorem 4.3 |
| ... with table instructions | shortest: 1 `vpermi2b` (2 uops on port 5, floor 2); cheapest: `valignq 7` + `vpshldq 8` (floor 1), optimal over every length | searched, `--objective floor` |
| AVX-512 byte reverse, fixed shuffles | none in 2 or fewer; 1 with `vpermb` | searched |
| NEON fixed one-register shuffles | a group of order 2,048 (of 16! = 2.1 × 10^13 arrangements), diameter 8; reverse is at distance 2 | Schreier-Sims, checked by a full Cayley-graph search |
| AVX-512 fixed one-register shuffles | order about 9.6 × 10^52 (97 generators); byte reverse is not in it, so no sequence of one-register fixed shuffles reverses a register | Schreier-Sims |

## SAT past the search's limit (2026-12-17)

`santa shuffle sat` (santa/shuffle_sat.py) decides one length at a time with CaDiCaL, for fixed shuffles. It agrees
with `search --no-tables` on every case above.

| Question | Answer | Evidence |
|:--|:--|:--|
| NEON byte i <- A[3i mod 16] (`stride3`) | none of 4 or fewer fixed shuffles | SAT; LRAT kernel-checked for lengths 1-2, Python-checked for 3-4 |
| NEON 4x4 byte transpose of one register | exactly 4 | SAT: none of 3 or fewer (Python-checked LRAT), and a program of 4 replayed |
| AVX-512 (`--small`) reverse, evens, interleave, pairs-swap | none of 3 or fewer | SAT; LRAT Python-checked |

## Not yet

* Blends with a mask (`vpblendmb`, NEON `bsl` with a constant), which Day 6's x7 kernel uses.
* Table instructions in the middle of a program, and register-pair constraints for `tbl`.
* Several outputs at once (a transpose).
* Searches past length 3 on NEON or 2 on AVX-512 need symmetry reduction or meet-in-the-middle (or `shuffle sat`,
  above, for fixed shuffles).
