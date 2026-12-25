# SANTA 2026

![Santa's workshop cut open like a doll's house on a snowy night. The roof is a roofline chart, with a slope marked memory bound and a flat part marked compute bound, where Santa sits in his sleigh behind three reindeer named search, unique and no-go. The attic is the search space, full of crates marked with instructions. Below, elves search for the shortest program, sort answers onto a nice list and a naughty list, time versions against a floor, and sweep up bits nobody uses. The whole house stands on the proved floor.](docs/images/santa-cover.svg)

SMT-Assisted Near-optimal Transformation of Assembly

SANTA finds short SIMD instruction sequences that meet a specification, and says how sure it is. MIT license.

## Quick start

You need [uv](https://docs.astral.sh/uv/) (`brew install uv` on a Mac), on macOS or Linux. It fetches everything else, Python included.

```sh
git clone https://github.com/chadbrewbaker/santa && cd santa
uv run santa search d03-pair1 --ops scalar --max-len 3
```

That asks for the shortest way to compute `a & a>>1 & b & b>>1`, which finds 2 by 2 squares in two rows of a bitmap. Written as it stands, it takes
five instructions. The answer, in a second or two:

```text
d03-pair1: Day 3: squares of side 1 on rows a, b: a & a>>1 & b & b>>1
grammar: ops add,sub,and,or,xor,andn,not,shli,shri,mul; width 8; constants are 8-bit solver holes
  length 1: no program (unsat on 4 examples, 0.0 s)
    (refutations here hold at width 8 only: shli, shri can do more in a wider lane, so wider widths stay open)
  length 2: no program (unsat on 7 examples, 0.2 s)
  length 3: found, verified on every input of the domain (10 examples, 1.2 s)
shortest: 3 instruction(s) (evidence: tested exhaustively over the domain; shorter lengths: searched)
  t0 = and(a, b)
  t1 = shri(t0, 1)
  t2 = and(t0, t1)
```

Three instructions, checked on every input, and on bytes nothing shorter exists with these operations. More ways to install: [Install](#install).
Your own problem: [The commands](#the-commands).

## See it in Compiler Explorer

Your compiler's code and SANTA's shorter version of it, side by side, for the C you type. This needs an ARM64 machine, such as a Mac with an
M chip, and [Node.js](https://nodejs.org) 22.22.2 or newer (`brew install node`). In the `santa` folder:

```sh
git clone --depth 1 https://github.com/compiler-explorer/compiler-explorer
uv run santa explore serve ./compiler-explorer
```

The first start installs the packages of Compiler Explorer, which takes some minutes; then the page opens in your browser. Ctrl-C stops it.

![Compiler Explorer in a browser. At the top, C source, what clang -O2 makes of it, and what SANTA makes of that: swapping the halves of a word goes from five instructions to rev32 and rev16. At the bottom left the difference between the two, at the bottom right SANTA's code with the proof of each replacement in the comments above it.](docs/images/compiler-explorer.png)

Every replacement is proved by z3 for all inputs, and the comment above it holds the claim in SMT-LIB, so that any solver can check it again. Fewer
instructions are usually but not always faster: time them. Without a browser: `santa explore rewrite FILE.s -o OUT.s`, then `santa explore check OUT.s`.

## What it does

Give SANTA what one vector lane must compute; it enumerates programs over a grammar of real NEON and AVX-512
instructions, lets an SMT solver fill in the constants, checks every candidate, and ranks the
survivors against a measured model of the machine. It answers three kinds of question:

* **What is the shortest program?** `santa search`
* **Is it the only one?** `santa unique`: "only the multiplier 25 works", "only 6554".
* **Can it be done in fewer instructions?** `santa nogo`: "no program of 3 instructions exists in this
  grammar", stated as a result, not a shrug.

A candidate the solver breaks with a counterexample goes on the naughty list. One it proves goes on the
nice list, and the nice list is the set of certificates that ship with the code.

**The manual is the tests.** [`tests/howto`](tests/howto) runs every command on a small input and says what comes out, one file for each class below; copy the line you need.
They are checked on every test run, so they cannot go out of date.

`santa --help` says in a line what each command does. They come in six classes; `santa help searching` shows one of them.
In a terminal, help comes with a drawing (`SANTA_ART=0` turns them off).

### Start here

![Santa's shop front at night. An elf posts a letter saying what a program must do. Another elf looks out through the peephole of the door. In the lit shop window are finished toys and three crates: a running sum followed by a difference is nothing at all.](docs/images/class-start.svg)

`search` · `unique` · `nogo` · `cost` · `toys` · `specs`

Each one at work: [`tests/howto/test_start.py`](tests/howto/test_start.py)

### Searching for programs

![Three gates in a hedge, for programs of one, two and three instructions. The first two are boarded up after every program behind them was tried. The third stands open with a three-instruction program inside. An elf with a lantern leads; a reindeer has found the input that breaks a wrong guess.](docs/images/class-search.svg)

The counts are real: on bytes, with add, sub, and, or, xor, not, two shifts and any constant, no program of one or two instructions gives the lowest 0 bit. (With and-not in the grammar, two are enough.)

`synth` · `shuffle` · `lanes` · `ladder` · `window` · `explore` · `recur` · `resolve` · `rules` · `ops` · `grammar`

Each one at work: [`tests/howto/test_searching.py`](tests/howto/test_searching.py)

How short does it get? [`tests/howto/test_targets.py`](tests/howto/test_targets.py) is a scoreboard: code in, and the number of instructions SANTA must reach.
`x % 3` for a byte takes clang 22 six and SANTA three.

### Constants and bit tricks

![A toy train of eight wagons, each a byte with a lamp for its top bit. The train rolls into a machine that multiplies by one constant, and the eight lamps come out together as a single byte.](docs/images/class-constants.svg)

The train is the classic movemask: one multiply gathers the top bits of eight bytes.

`magic` · `pack` · `swar` · `bitcare` · `tables` · `transpose`

Each one at work: [`tests/howto/test_constants.py`](tests/howto/test_constants.py)

### Checking correctness

![Three inspection benches. A counter rolls over from 255 to 0 under a surprised elf. A balance holds two different programs exactly level, the same for all two to the sixty-four pairs. An elf with a magnifying glass finds the gap between 0.1 plus 0.2 and 0.3.](docs/images/class-checking.svg)

`x + y` and `(x ^ y) + 2*(x & y)` agree on every input, wrap-around included.

Each one at work: [`tests/howto/test_checking.py`](tests/howto/test_checking.py)

`validate` · `tnum` · `sanitize` · `fpexact` · `fpcert`

### Measuring and deciding

![Two sleds race down parallel tracks, marked before and after. The after sled crosses the finish line first. An elf times them with a large stopwatch. A judge holds up the card that says faster; the cards slower and undecided lean beside her. The scoreboard says after won ten of ten pairs, which luck alone would do once in 512.](docs/images/class-measuring.svg)

Ten wins in ten pairs happens by luck once in 512, counting both directions.

`bench` · `accept`

Each one at work: [`tests/howto/test_measuring.py`](tests/howto/test_measuring.py)

### Projects and records

![An elf files a card in a cabinet with drawers for spec, grammar, answer and evidence. Other elves wait in line with crates at the window of the job queue. An emu with a paper horn tied to its head carries a Linux program: it runs on unicorn.](docs/images/class-projects.svg)

Each one at work: [`tests/howto/test_projects.py`](tests/howto/test_projects.py)

`record`

## Under the floor

| Method | What it does here | Try |
|:--|:--|:--|
| Semigroups | which shuffles a set of instructions can ever compose to | `santa shuffle monoid` |
| Magic numbers | multipliers that replace a division, proved for every input | `santa magic` |

### How the solvers think

Four of the engines, each on one problem small enough to follow by hand. Everything drawn comes from a run.

| Engine | Where in SANTA | A "no" from it means |
|:--|:--|:--|
| [Guess and check](#guess-and-check) (z3) | `synth`, `search`, `window`, `recur`, `ladder` | no program of that length exists in the grammar |
| [SAT, with a certificate](#sat-with-a-certificate) (CaDiCaL) | `shuffle sat`, every `--cert` | the formula has no solution, and Lean checks why |
| [Meet in the middle](#meet-in-the-middle) | `shuffle search --bidirectional` | nothing: use the one-way search for that |
| [Known bits](#known-bits) | `tnum` | the bit has that value for every input |

#### Guess and check

![An elf writes guesses for the average of two bytes on a blackboard. The first is broken by 0 and 0, the second by 1 and 1, and then no three-instruction program is left. A four-instruction guess is broken by 0 and 6. The next one is right for all 65,536 pairs. A second elf stacks the inputs that must be passed: four to start with, and one for each wrong guess.](docs/images/solver-cegis.svg)

The solver never sees all 65,536 pairs at once. It is asked for a program that is right on a few inputs; the program is then tried on
every input, and the first one it gets wrong joins the list. When no program passes the list, none of that length exists. This is
counterexample-guided synthesis (CEGIS). The first guess is right on all four starting pairs and wrong on 0 and 0. All arithmetic is on bytes and wraps.

<details><summary>Run it yourself</summary>

    # average.py
    AVG = dict(inputs=2, width=8, names=['x', 'y'], py=lambda x, y: (x + y) // 2,
               domain=lambda: ((x, y) for x in range(256) for y in range(256)))

    santa search average.py:AVG --ops add,sub,and,or,xor,andn,not,shli,shri --max-len 5 --seed 3

The wrong guesses can differ with the seed, the z3 version and even from run to run, since a hard length is split over the cores. The shortest length, 4, stays the same.

</details>

#### SAT, with a certificate

![Three elves A, B and C must sleep in two bunks, one elf to a bunk. First try: C takes bunk 2, so A and B are squeezed into bunk 1. Learned: C is never in bunk 2. So C is in bunk 1, and A and B are squeezed into bunk 2. No try is left: impossible. The seven steps are written on a scroll and a bearded elf checks each one.](docs/images/solver-sat.svg)

A SAT solver tries a choice, follows what it forces, and when that ends in a contradiction it writes down a rule that forbids the same mistake.
Those rules, in order, are the proof. On the three elves CaDiCaL writes seven lines, the ones on the scroll: variable 1 is "A in bunk 1",
2 is "A in bunk 2", 3 and 4 are B's, 5 and 6 are C's, and a minus sign means "not".

Checking such a list is far simpler than finding it. In SANTA the elf with the beard is Lean's kernel; the encoding of the question as clauses is z3's, and is trusted.
(The seven lines above were checked with a short separate script, not in Lean.)

<details><summary>Run it yourself</summary>

    p cnf 6 9
    1 2 0
    3 4 0
    5 6 0
    -1 -3 0
    -1 -5 0
    -3 -5 0
    -2 -4 0
    -2 -6 0
    -4 -6 0

    cadical --no-binary --lrat bunks.cnf bunks.lrat

</details>

#### Meet in the middle

![A snowy mountain with a railway tunnel dug from both sides. On the left the numbers 0 to 15 in a four by four grid; on the right the same grid with rows and columns swapped. Two elves dig two steps forward from the left, two elves dig two steps back from the right, and they shake hands in the middle.](docs/images/solver-meet.svg)

The task is to transpose a 4 by 4 block of bytes inside one NEON register, using fixed shuffles only. Each step has 41 to choose from, so the number of reachable
states explodes with depth: 41, then 4,546, then 961,427. Two steps from the front and two steps back from the goal cover the same four steps with about 7,300 in all.
In one run on a two-core cloud machine that took 0.3 s, against 15.4 s for the one-way search.

<details><summary>Run it yourself</summary>

    santa shuffle search --isa neon --inputs A --no-tables --max-len 4 --bidirectional \
        --target "A0 A4 A8 A12 A1 A5 A9 A13 A2 A6 A10 A14 A3 A7 A11 A15"

Without `--bidirectional` the same command shows that no shorter program exists, which this method does not claim.

</details>

#### Known bits

![A conveyor belt carries a byte through three machines. It starts as eight question marks. After and 15 the top four bits are 0. After plus 48 the top half is 0011. After a shift right by 4 every bit is known: the answer is always 3. An elf at the end is amazed, since nobody ever looked at x.](docs/images/solver-knownbits.svg)

Each bit is 0, 1 or unknown, and every operation has a rule for what stays certain. The rules never claim too much, but they can give up too early: add 1 to `0011????`
and the result is `0???????`, because a carry might run all the way up.

<details><summary>Run it yourself</summary>

    from santa.tnum import Tnum
    x = Tnum.unknown(8)
    print(((x & Tnum.const(15, 8)) + Tnum.const(48, 8)) >> 4)

</details>

## Every feature

The five headline commands are `santa search`, `unique`, `nogo`, `cost` and `toys`; see [The commands](#the-commands).

<details><summary>The rest, one entry each (long)</summary>

* `santa shuffle`: shortest SIMD shuffle sequences, or the cheapest by port floor, with proofs; the group theory
  of what fixed shuffles can reach ([`docs/SHUFFLE.md`](docs/SHUFFLE.md));
* `santa magic`, `santa pack`: constants by number theory: magic multipliers by continued
  fractions, and one-multiply field packing by an exact criterion and LLL;
* `santa swar`: proves a SWAR program exact by bounds (no carry crosses a lane, no field overflows);
* `santa shuffle multi`: several outputs, carried registers and blends, scored with the loop's other port load;
* `santa tables`: checks an assembly file's lookup tables (compress patterns, positions, counts) row by row and
  as an idiom against the instruction they replace;
* `santa transpose`: lower bounds for transposes and other gathers (Kraft, and capacity for deinterleaves),
  program checks, and register pressure (`bounds`, `pressure`);
* `santa shuffle block`: whole-block floors over every combination of alternatives, each with its certificate;
* `santa tables infer` / `derive`: name what a lookup table stands in for; find tables computable from others;
* `santa pack --any-shift`: decide whether one multiply can combine the fields at any shift;
* `santa resolve`: re-solve constants after removing masks, and one-instruction loop steps (needs z3);
* `santa accept`: accept, reject or "undecided" for a measured change, with the confidence stated;
  `santa accept seq` stops as soon as the evidence is in (Wald's sequential test on the pairs' signs: a clear
  5% win stops at 7 pairs), and `santa accept power --gain G --noise S` says how many pairs a gain needs;
* `santa bench`: write an interleaved before/after job for the Mac queue, and judge its log; `judge --tail`
  prints p50 / p90 / p99 / p99.9 / max per variant, and every job is stamped with load average, virtualization
  and core type (`santa bench env`);
* `santa sanitize`: build a C kernel with ASan and UBSan (fortify off, so overflows get a line), run it,
  report each finding once; `--each INPUT... --variants` runs every input and edits of the first (no final
  newline, CRLF, half, empty, one line, blank lines) against plain -O0 and -O2 builds; `--mutate N` adds N
  edits that keep the input's alphabet and line shape (a digit for a digit, swapped or doubled lines, long
  numbers), where only crashes, sanitizer findings and hangs count;
* `santa bitcare`: simplify a straight-line bitwise kernel where its outputs only matter on a care set, checked
  on every valid assignment of one lane's input bits;
* `santa magic --divisors`: which divisors need only one multiply-high, and the exact test as C;
* `santa fpexact`: prove a floating-point closed form equals an integer step function on a whole range, by
  checking both ends of every interval (sound because IEEE rounding is monotone), and find where it first fails;
* `santa tables runtime`: check a table a C program builds at start-up against a spec, every entry;
* `santa bench guard`: the two macros that keep a timing loop from being hoisted, and `judge
  --instructions-column` flags a variant whose instructions per call collapse;
* `santa validate`: prove an AArch64 block (lines or a macro of a .S file) equals a spec for every input (Z3);
* `santa grammar check neon8`: the NEON 8-bit lane models against the real instructions, all operand pairs;
* `santa lanes order` / `block`: exhaustive NEON 8-bit lane searches (toys 6 and 8);
* `santa fpcert`: floating-point rounding rules checked binade by binade instead of step by step;
* `santa tnum`: tristate-number (known-bits) abstract interpretation, sound transfer functions per op;
* `santa record show` / `check`: read a JSON result record; check that its spec is unchanged;
* `santa search --engine enum`: the bottom-up enumerator (one op table, `santa/ops.py`; pool constants, the
  last constant solved exactly), with `--prune known-bits,range,demanded` and `--dedupe behaviour,commute`;
  `--objective floor --machine m2|xeon`: the cheapest program by port floor rather than the shortest;
* `santa nogo ... --what-would-help`: after a nogo, which single added instruction (or one more length) makes
  a program exist;
* `santa ladder SPEC --arch x86|a64`: the shortest program at each instruction-set rung (x86-64 ... gfni;
  a64, neon, dotprod), monotone by construction and checked;
* `santa shuffle search ... --bidirectional`: meet-in-the-middle shuffle search;
* `santa rules check | harvest | apply`: rewrites as proved rules with preconditions, replayed over lifted
  AArch64 kernels;
* `santa rules prove --lhs 'x + y' --rhs '(x | y) + (x & y)'`: is an identity of `+ - & | ^ ~`, shifts and multiplications by a constant true
  at **every** word size? A finite machine that reads the words bit by bit decides it (`santa/everywidth.py`): no solver, usually milliseconds, and
  the smallest width that breaks it when it is false. `--pre 'ULT(x, y)'` adds a condition; `rules check` does the same for the stored rules.
* `santa window FILE.s`: a whole file of AArch64 code (compiler output, or `objdump -d` text): every value that fewer real instructions can compute, shifted operands,
  bit field inserts and conditional selects included, the most frequent finds first, each proved by z3 for every input. `--check-model` runs all 1,344 modelled
  instruction forms on your chip and compares results and flags; `--jobs`, `--budget S` and `--deep` for large files and longer programs;
* `santa window FILE.S --lines A:B`: shorter replacements for short windows of a block, proved with z3 on the
  demanded bits, costed in real AArch64 encodings;
* All the z3 searches (`search`, `nogo`, `unique`, `synth`, `ladder`, `recur`) use every core:
  a length that is not decided in 2 s is split by opcode, then operands, then constants (`santa/par.py`). `--jobs N` or
  `SANTA_JOBS=N` sets the number of worker processes. A refutation does not depend on it; when several shortest programs
  exist, `--jobs 1` gives the same one every time. `--timeout MS` lets the parts of one length run three times that long;
* NEON's three-operand logic is in the grammar: `eor3`, `bcax` and `bsl` (`--ops neon`, `santa ladder --arch a64`,
  `nogo --what-would-help`). `eor3` and `bcax` need FEAT_SHA3, which every Apple M chip has;
* `santa window --neon FILE.s` (or `objdump -d` output): the same for NEON lane arithmetic, on groups of instructions that need not be
  consecutive, with liveness over the whole function; each hit is proved by z3 for every input, and
  `--check-model` runs the instruction model against the machine it is on;
* `santa search SPEC --objective latency [--carried 0]`: after the shortest program, ever shorter dependency chains, until none
  of `--max-len` instructions is faster. A spec with `outputs: 2` and a tuple result finds work two results share;
* `santa recur SPEC`: shorter loop-carried paths (associative splits; then the solver on the carried chain alone);
* `santa shuffle monoid --isa neon --target "A1 A0 A2..15"`: is an arrangement out of reach of one-register shuffles at every length, also when they drop or repeat bytes?
* `santa cost --compiled FILE.s --model ports,fusion,elim,microfusion,size,consts`: floors with move and zero
  elimination, micro-fusion, bytes and table loads itemized;
* `santa ops list | check`: the op table, and the soundness check of its known-bits transfer functions.

</details>

## Install

Python 3.10 or later; tested with z3 4.13 (macOS) and 5.4 (Linux).

`uv run santa ...` works in the clone, as in the [quick start](#quick-start). For a plain `santa` command everywhere, which the rest of this page uses: `uv tool install -e .`
Then, if you like:

    uv run --extra test pytest tests    # the tests (faster: uv run --extra test --with pytest-xdist pytest tests -n 4)
    uv run santa toys                   # the release gate: 14 toys, each checked against its recorded result

Where the locked z3 has no prebuilt wheel (Ubuntu 22.04 on ARM, for example), run with an older one, outside the lock:
`uv run --no-project --with z3-solver==4.15.4.0 --with numpy python -m santa toys`.

### On a Mac, with Homebrew

The basics. Apple's command line tools bring the C compiler; `uv` brings a Python new enough and keeps SANTA's packages apart from Homebrew's:

    xcode-select --install
    brew install uv
    uv sync --extra test && source .venv/bin/activate
    santa toys

Then only what you use:

| `brew install` | For |
|:--|:--|
| `elan-init` | checking the Lean certificates and proofs (it brings `lean`, `lake` and, with the toolchain, a CaDiCaL) |
| `cadical` | LRAT certificates without Lean |

### What the optional parts need

Most commands need only the standard library:

| For | Needs | Without it |
|:--|:--|:--|
| proving (`search`, `unique`, `nogo`, `resolve`, `validate`, `ladder`, `rules`, `window`, `recur`, every `--prove`) | **z3** (`z3-solver`, installed with santa) | testing instead of proving, or the command says it needs z3 |
| `search --engine enum` | **numpy** (installed with santa) | `search` has its other engine |
| Lean certificates (`lake build` in `lean/`, `--lean`, `--cert`) | **elan** (it installs the Lean toolchain `lean/lean-toolchain` names) and a clone: an installed copy has no `lean/`, so run from the clone or set `SANTA_ROOT` to it | certificates are written but not checked (NOT CHECKED); claims keep their solver labels |
| LRAT certificates (`--cert`, `santa shuffle sat`) | **CaDiCaL**: the one Lean's toolchain ships, `cadical` on PATH, or `SANTA_CADICAL` | no certificate |

## Proofs and certificates

Every claim that can be proved is, and every proof that can be checked by Lean's kernel is:

* `--cert DIR` on `validate`, `nogo`, `unique`, `search` and `resolve`: z3's unsat answer
  becomes an LRAT proof from CaDiCaL, checked in Lean's kernel (`lean/Santa/LratBits.lean`, standard axioms
  only). Large proofs are checked in segments, one Lean process per module, one at a time (`SANTA_LEAN_THREADS=N` runs N at once). Claims of at most 16 input
  bits also get the claim itself as a Lean `BitVec` statement, proved on every input.
* `santa pack --lean` and `santa magic --lean`: Lean certificates for packing and magic-multiplier constants.
* `--prove`: `santa fpexact` proves monotonicity (so exactness everywhere),
  `santa swar` decides what bounds leave open, all with z3 at full width; `santa fpcert rules`
  checks the rounding rules at single and double precision; `santa tnum prove` proves the known-bits transfer
  functions sound at 64 bits.
* Loops: `santa tnum loop FILE` / `santa swar loop FILE` find a known-bits and interval invariant and certify it.
* `santa rules check --confluence`: whether the rule set's result depends on the order rules are applied in.
* `santa shuffle sat`: shortest shuffle programs by SAT, past breadth-first search's limit, each "none of length L"
  with an LRAT proof.

## The commands

    santa search  d03-pair1 --ops scalar --max-len 3         # the shortest program, shorter lengths refuted
    santa unique  d04-conflict --ops scalar                  # every program of the least length
    santa nogo    d09-th2 --ops and,or,xor,andn,not --len 6  # no program of 6 or fewer exists in the grammar
    santa cost    --asm body.s --arch a64 --trips 64 --profile m2   # cycle floors from measured port tables
    santa toys                                               # rerun the bag of toys: the release gate
    santa specs                                              # the registered specs and op sets

**Your own problem.** Write down what each lane must compute, as Python, and which inputs it must be right on. Put this in `mine.py`:

```python
LOW0 = dict(
    doc='the lowest 0 bit of a byte',
    inputs=1, names=['x'], width=8,
    py=lambda x: next((1 << i for i in range(8) if not x >> i & 1), 0),
    domain=lambda: range(256),      # with two inputs: lambda: ((x, y) for x in range(256) for y in range(256))
)
```

```text
$ santa search mine.py:LOW0 --ops scalar --max-len 4
LOW0: the lowest 0 bit of a byte
grammar: ops add,sub,and,or,xor,andn,not,shli,shri,mul; width 8; constants are 8-bit solver holes
  length 1: no program (unsat on 5 examples, 0.1 s)
    (refutations here hold at width 8 only: shli, shri can do more in a wider lane, so wider widths stay open)
  length 2: found, verified on every input of the domain (6 examples, 0.1 s)
shortest: 2 instruction(s) (evidence: tested exhaustively over the domain; shorter lengths: searched)
  t0 = sub(x, 0xff)
  t1 = andn(t0, x)
```

On a byte, subtracting `0xff` is adding 1, and `andn(a, b)` is `a & ~b`: so the answer is `(x + 1) & ~x`.

`py` can be as slow and plain as you like: only its answers count. An optional `care` says which output bits matter. `santa specs` lists the specs that come with SANTA. Every answer
prints its grammar (ops, width, programs per length before the constants, which are solver holes) and
its evidence; `--record OUT.json` writes it as a result record (spec hash, grammar, answer, evidence,
tool versions; `santa record check` tells whether the spec has changed since).

## Evidence

Every answer says how it was established, with the labels of the book *Roof to Proof*:

| Label | Meaning |
|:--|:--|
| mechanized | a Lean certificate the kernel checks, standard axioms only (the claim itself as a Lean statement) |
| SAT-certified, encoding trusted | an LRAT proof checked by Lean's kernel; the CNF encoding of the claim is trusted |
| proved (SMT) / verified by Z3 | an SMT proof for all inputs (wider lanes) |
| proved (LP dual) | a floor certified by a dual vector |
| tested exhaustively | every input in the stated range (practical for lanes of 16 bits or fewer) |
| searched | an exhaustive search over a stated grammar, with its size |
| LRAT-checked (Python) | an LRAT proof checked by santa's own small checker, not the kernel (proofs too large for it) |
| sampled | random inputs; not a proof |
| measured | cycles on a named machine, best of three |

A search result is only as strong as its grammar, so the grammar is always printed with it.

## The bag of toys

The examples that SANTA must reproduce from a clean clone: the SIMD gems found while solving
Advent of Code 2026, Days 1–6. A one-instruction letter map with a GF(2) affine matrix, the only
carry-less multiplier that sorts six colors, division by 10 with the only 16-bit multiplier that works,
NEON lane compression with one reduction, and the instructions that provably cannot do a job. The list,
with each toy's status, is [`docs/TOYS.md`](docs/TOYS.md).

## Machines

Costs come from measured port tables, not instruction counts: an Apple M2 Ultra (natively and in its
Linux VM) and a cloud Intel Xeon with AVX-512, in `santa/machines/floor_profiles.json` (used by `santa
cost`). The probes that measured them live in the book's repository (`roof-to-proof/machines/`).

## License

MIT, see [`LICENSE`](LICENSE). One optional extra in `pyproject.toml` installs the `unicorn` package, which is GPL-2.0-or-later;
SANTA does not need it and does not include it.

The book *Roof to Proof* that explains the methods is a separate work with its own copyright.
