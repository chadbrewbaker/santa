# The bag of toys

The examples SANTA must reproduce. A toy must

1. be a **search result**: found or settled by a superoptimizer, solver or exhaustive search, not by hand algebra;
2. have a **lane-level spec** that can be checked on its whole domain (or by z3);
3. carry a **minimality, uniqueness or impossibility** claim for a stated grammar.

"Rerun here" means reproduced by this repository: since 2026-12-09 every toy is a line in
`santa/toys/expected.json`, and `python3 -m santa toys` reruns them all and compares (`--full` adds toy 1). Numbering follows *Roof to Proof*, Appendix D, where
there is a page.

## In the bag (14)

| # | Toy | Claim | Found by | Checked now | Rerun here |
|:--|:--|:--|:--|:--|:--|
| 1 | Day 6 window mask (new; Appendix D needs a page) | digits-above-last-non-digit mask in **4 ops** (andn, lzcnt, variable shift, per-byte negate); none in 3; 7 in the old grammar with none in ≤ 5 | `window_search.py`, then costkit `synth` | Day 6 README; `Day06/Lanes.lean` proves the kernel's form | **yes**, 2026-12-06: `synth day06-clear --ops avx512`, 1–3 refuted, 4 found (293 s) |
| 2 | D.8 Day 4 conflict test | raw bytes: no 1-op test; 147 one-op encodings, doubling among them | `encode_search.py` (1,558 encodings) | `code_conflict`, `lane_equiv.py` | partly: `synth d04-conflict`, 1 refuted, 2 found (xor, × 0xfe) |
| 3 | D.7 Day 3 three-way AND | no single NEON logic op (45 of 256 functions); one `vpternlogq` 0x80 | exhaustive search in Lean `decide` | `neon_no_one_op_and3`, `ternlog_and3` | partly: `synth d03-pair1` (scalar ops), 1–2 refuted, 3 found |
| 4 | D.10 Day 5 division by 10 | 6554 is the only 16-bit multiplier for 0..9999; per divisor, the full interval; the exact one-multiply test decides every divisor ≤ 9999 (35 at K = 15, 53 at K = 16) | `simd_search.py`, `check_gems.py` | `Day05/Lanes.lean` (`vpmulhuw` by 6554), `press_equiv.py` (every divisor) | **yes**, 2026-12-07: `santa magic --div 10 --max 9999 --width 16`, in closed form (Farey neighbours 1/10 and 1000/9999), certified by the inputs 10 and 9999; the exact test, applied in Day 5 and checked against every v for every A |
| 5 | D.9 Day 5 [oct] | 11 → 10 → **9** x86 ops (NEON 12 → 9): with every mask gone, `v + 2(v>>3) + 20(v>>6) + 200(v>>9)` (the constants re-solved); within the masked form, only d3's mask can go (costkit found that one) | costkit `egraph` + `stoke`, then `santa swar --prune` (re-solve) | `santa swar day5-oct-short` (linear forms), all 4,096 values, Day 5's asm tests on x86 and AArch64 | **yes**, 2026-12-07: `santa swar day5-oct --prune`; minimality of 9 open |
| 6 | D.5 Day 2 carry-less sort key | only `pmul` 25 orders the six letters ascending around the cycle, only `pmul` 24 descending, nothing ascending from orange; no ordinary multiply | Day 2 lane search (413,254 programs), rebuilt 2026-12-09 as `santa lanes order` (1,027,657 one-instruction maps over `neon8`: 67 instructions, 165 forms, every constant) | `hmap_le_iff`, `check_gems.py`; `neon8` checked against the M2 VM, 165/165 forms | **yes**, 2026-12-09: `santa lanes order` (9 s) |
| 7 | D.4 Day 2 GF(2) letter map | one `vgf2p8affineqb`; 65,536 matrices | `gfni.py` (linear solve) | `gf_rot`, `check_gems.py` (count) | **yes**, 2026-12-06: `synth d02-rot --ops gf2aff`, 1 op found and verified; the book's matrix passes too |
| 8 | Day 2 lap-counting block (part of D.13) | fewest NEON instructions per block is 4 (`pmul #24/#25`, `ext`, a compare, `add`/`sub`); none of 2 or 3 | Day 2 search B (28.4 million blocks), rebuilt 2026-12-09 as `santa lanes block` over `neon8`: 2 and 3 instructions exact over the whole grammar (2,642,738 blocks, every map one-to-one on the letters, every accumulate whose delta is independent of the counter); 4 over maps x binary combines x {add, sub} (10,637,640 blocks, 16 correct) | the linear lap condition (a != 0, telescoping G) | **yes**, 2026-12-09: `santa lanes block` (21 s) |
| 9 | D.1 Day 1 parse index | the raw dot product indexes the table: no subtract, no mask, any bytes stay in 28 KB | `vsynth.py` (z3 picks K and C) | `Pack16.raw_dot_bound`, `lane_equiv_x86.py` | **yes**, 2026-12-06: `synth d01-id` with `dot4,add,sub,and`: 1 refuted, 2 found (13 s) |
| 10 | D.6 Day 2 previous byte across a 512-bit block | `valignq 7` + `vpshldq 8`; no single fixed shuffle does it (846 tried); two other 2-instruction programs exist; with x7's count, 2.5 cycles needs the carried rotation + `vpblendmb`, least at any length | `santa shuffle` search | `x6prev_eq` (Day 2) | **yes**, 2026-12-07: `santa shuffle search --isa avx512 --preset prev-byte --no-tables` (0.2 s); `santa shuffle multi --given R=... --context p0=2,p5=1` (4 s) |
| 11 | D.14 pair-combining multipliers | 0xA01 is the only multiplier mod 2^15 at shift 8 (10a + b); 0x640001 the only one mod 2^30 at shift 16 (100p + q) | `santa pack` (exact criterion, every candidate enumerated) | `check_gems.py` (0xA01, brute force over 2^15); Day 1 `swar_ids`; `santa swar day1-ids` | **yes**, 2026-12-07: `santa pack --fields 0:9,8:9 --weights 10,1`, `--fields 0:99,16:99 --weights 100,1` |
| 12 | D.9 octal in one multiply | impossible: no multiply, shift and mask reads two octal digits as decimal, at any shift or width | `santa pack` (every-shift test, Theorem 15.6 corollary) | the every-shift test against enumeration over shifts 0..20 (`tests/test_numth.py`) | **yes**, 2026-12-07: `santa pack --fields 0:7,3:7 --weights 1,10` |
| 13 | D.15 Day 1 format check | two terms suffice, `(X + A) \| (X − B)`; neither can go; the third (`\| X`) never adds a flag | `santa swar --prune` over the check's terms, with the lowest-bad-lane lemma | `Day01.Swar.swar_valid_short` (bv_decide), `check_gems.py`, `swar_check.c` (10^6 pairs + 108 M words) | **yes**, 2026-12-07: `santa swar day1-valid --prune`; v24 −4.6% on the M2 |
| 14 | D.6 / floor objective | Day 2 previous byte: the shortest program (`vpermi2b`, one instruction) is not the cheapest by Theorem 4.3's floor | `santa shuffle --objective floor` | the token replay of each program | **yes**, 2026-12-07: `santa shuffle search --isa avx512 --preset prev-byte --max-len 2 --objective floor`: `vpermi2b` floor 2, `valignq` + `vpshldq` floor 1, optimal at every length |

## Gems that stay in Appendix D only (8)

Good tricks, but hand-made or textbook: no search produced them and no minimality claim comes with them.

| Gem | Why not a toy |
|:--|:--|
| D.2 `VPDPBUSD` accumulator as base | a consequence of D.1, not a separate search |
| D.3 wrapped-counter checksum | a proof, not a program search |
| D.11 unsigned range compare | Hacker's Delight 4-1 |
| D.12 `addv` with weights 256 + 2ⁱ | hand-made; could become a toy if SANTA is asked for the shortest NEON compress |
| D.13 symmetric / product / `vpternlog` impossibilities | proved mathematically (`Limits.*`, `ternlog_cannot_count`), not by search; documented, not reproduced |
| D.16 8×8 transpose needs 24 shuffles | proved on paper (a Kraft-style bound), not by search; `santa transpose` checks programs against it |
| NEON compress tables = `vpcompressb`/`vpcompressw` (Days 4, 5) | an equivalence over every mask (`santa tables`), not a search; a toy once SANTA searches for the shortest NEON compress |
| Day 6 `extr` wire step | a hand idea, measured (4%); its floors (ports, recurrence) and proof (`wire_equiv.py`) make it the worked example for `santa cost` and translation validation |

## Candidates for the bag

New results that need an Appendix D page, or a search, before they count as toys.

| Candidate | Found by | Note |
|:--|:--|:--|
| Day 6 window mask (toy 1) still needs its Appendix D page | `window_search.py`, `synth` | in the bag; page owed |
| Day 9 update5: `toOn` needs no `& ~on2` on valid tiles (30 -> 29 live ops) | `santa bitcare`, exhaustive over 162 valid assignments | greedy (no single op can go), not shortest; a toy if `synth` shows the minimum |
| Day 7 digits8: two multiplies, exact on every input of 1–8 digits; no mask can be dropped | `santa swar --prune` | minimal within its own masks only; a toy if a search shows no one-multiply or fewer-op form |

Merged: "6554 and 52429 at their least shifts" into toy 4 (D.10 already says both); "Day 5 division, the exact
test" into toy 4; "Day 2 x7 blend" into toy 10.
