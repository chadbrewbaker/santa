/-
SANTA definitions, part 5b: data movement as copy circuits.

A two-source copy instruction writes a register whose every lane is a copy of one lane of one of its two
sources (or zero). Unpacks, `vshufi64x2`, `vpermt2q`, `valignq`, blends, NEON `zip`/`trn`/`ext`, and at bit
granularity `vpshldq`, `vpalignr`: all are copy instructions. Lower bounds for copy circuits are measure bounds
(part 2) on where each needed element can be.
-/
import Santa.Program

namespace Santa

/-- A two-source copy instruction on registers of n lanes: lane i copies lane (snd) of source (fst = false:
the first source, true: the second), or is zero. -/
abbrev Copy2 (n : Nat) := Fin n → Option (Bool × Fin n)

def Copy2.apply {n : Nat} (c : Copy2 n) (z : α) (a b : Fin n → α) : Fin n → α :=
  fun i => match c i with
    | some (false, j) => a j
    | some (true, j) => b j
    | none => z

/-- A copy program on n-lane registers: instruction (c, i, j) applies `c` to registers i and j and appends
the result. Registers 0 .. n-1 are the inputs. -/
abbrev CopyProg (n : Nat) := List (Copy2 n × Nat × Nat)

def CopyProg.run {n : Nat} [Inhabited α] (z : α) : CopyProg n → List (Fin n → α) → List (Fin n → α)
  | [], regs => regs
  | (c, i, j) :: p, regs =>
    CopyProg.run z p (regs ++ [c.apply z (regs.getD i fun _ => z) (regs.getD j fun _ => z)])

/-- The rows of an n × n matrix of tokens (row, column), one row per register. -/
def rowsOf (n : Nat) : List (Fin n → Option (Fin n × Fin n)) :=
  (List.finRange n).map fun i => fun j => some (i, j)

/-- `p` transposes: for every column j some register holds column j, in row order. -/
def Transposes {n : Nat} (p : CopyProg n) : Prop :=
  ∀ j : Fin n, ∃ r ∈ CopyProg.run none p (rowsOf n), ∀ i : Fin n, r i = some (i, j)

/-- The transpose lower bound (`santa transpose`): a copy program that transposes a 2^m × 2^m matrix has at
least 2^m · m instructions. Proved on paper (Kraft on each output element's path, at most 2^m path steps
per instruction; docs/TASKGRAPH.md N2, Appendix D.16). Stated here; its Lean proof is open. -/
def TransposeLowerBound (m : Nat) : Prop :=
  ∀ p : CopyProg (2 ^ m), Transposes p → 2 ^ m * m ≤ p.length

/-- The capacity argument for 3-way deinterleave with two-source copies (`santa transpose bounds`): with only
two intermediates, every assignment of the three planes fails when a plane's two-class "pair" needs more than
half a register. n1, n2: planes finished from an input and intermediate 1 or 2 (each uses `p` slots there);
nb: planes finished from both intermediates (each uses `V` slots across them); a plane can't come from two
inputs. -/
theorem deinterleave_capacity (V p n1 n2 nb : Nat) (hV : 0 < V) (hp : V < 2 * p) (hn : n1 + n2 + nb = 3)
    (h1 : p * n1 ≤ V) (h2 : p * n2 ≤ V) (htot : p * (n1 + n2) + V * nb ≤ 2 * V) : False := by
  have hn1 : n1 = 0 ∨ n1 = 1 ∨ n1 = 2 ∨ n1 = 3 := by omega
  have hn2 : n2 = 0 ∨ n2 = 1 ∨ n2 = 2 ∨ n2 = 3 := by omega
  have hnb : nb = 0 ∨ nb = 1 ∨ nb = 2 ∨ nb = 3 := by omega
  rcases hn1 with rfl | rfl | rfl | rfl <;> rcases hn2 with rfl | rfl | rfl | rfl <;>
    rcases hnb with rfl | rfl | rfl | rfl <;> omega

end Santa
