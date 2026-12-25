/-
SANTA definitions, part 8: when a refutation at one width holds at every wider width.
AI-assisted (Claude), human review required. Core Lean only; kernel-checked, standard axioms.

`costkit synth` searches for straight-line programs over bit-vectors of one width, and a refutation ("no
program of length k") is only about that width. It carries over to every wider width when every operation in
the grammar commutes with truncation: then a wide program, run and cut to the narrow width, is the same
program run at the narrow width, so a wide solution would be a narrow one. Right shifts don't commute (they
bring high bits down), which is why Advent of Lean Day 8's width-16 refutations of its jump stay width-16.

* `Op`, `Prog.run`: the grammar of `synth`'s scalar op set, as straight-line programs whose arguments are
  earlier registers or constants, at any width.
* `Op.Safe`: every op but `shri`. `run_setWidth`: for a program of safe ops and k ≤ w, running at width w
  and truncating to k equals running at width k on the truncated inputs.
* `refutation_transfers`: a spec refuted at width k (values taken mod 2^k) is refuted at every width w ≥ k.
* `shri_breaks_it`: a concrete program with one right shift where the two differ.
-/
namespace Santa.Truncation

/-- The scalar grammar of `costkit synth` (`--ops scalar`): `shli k` / `shri k` shift by a constant. -/
inductive Op where
  | add | sub | mul | and | or | xor | andn | not
  | shli (k : Nat) | shri (k : Nat)
  deriving DecidableEq, Repr

/-- Every op whose low k bits depend only on its operands' low k bits. -/
def Op.Safe : Op → Prop
  | .shri _ => False
  | _ => True

/-- An argument: an earlier register, or a constant (given at the widest width; narrower runs truncate it). -/
inductive Arg where
  | reg (i : Nat)
  | const (c : Nat)
  deriving DecidableEq, Repr

structure Instr where
  op : Op
  a : Arg
  b : Arg
  deriving DecidableEq, Repr

abbrev Prog := List Instr

def Op.eval {w : Nat} : Op → BitVec w → BitVec w → BitVec w
  | .add, x, y => x + y
  | .sub, x, y => x - y
  | .mul, x, y => x * y
  | .and, x, y => x &&& y
  | .or, x, y => x ||| y
  | .xor, x, y => x ^^^ y
  | .andn, x, y => x &&& ~~~y
  | .not, x, _ => ~~~x
  | .shli k, x, _ => x <<< k
  | .shri k, x, _ => x >>> k

def Arg.get {w : Nat} (regs : List (BitVec w)) : Arg → BitVec w
  | .reg i => regs.getD i 0#w
  | .const c => BitVec.ofNat w c

/-- Run at width w: each instruction appends one register; the result is the last register. -/
def Prog.run {w : Nat} : Prog → List (BitVec w) → List (BitVec w)
  | [], regs => regs
  | ins :: p, regs => Prog.run p (regs ++ [ins.op.eval (ins.a.get regs) (ins.b.get regs)])

def Prog.Safe (p : Prog) : Prop := ∀ ins ∈ p, ins.op.Safe

theorem setWidth_sub {w k : Nat} (x y : BitVec w) (h : k ≤ w) :
    (x - y).setWidth k = x.setWidth k - y.setWidth k := by
  rw [BitVec.sub_eq_add_neg, BitVec.sub_eq_add_neg, BitVec.neg_eq_not_add, BitVec.neg_eq_not_add,
    BitVec.setWidth_add _ _ h, BitVec.setWidth_add _ _ h, BitVec.setWidth_not h]
  congr 2
  exact BitVec.setWidth_ofNat_of_le h 1

/-- One safe op commutes with truncation. -/
theorem Op.eval_setWidth {w k : Nat} (op : Op) (hs : op.Safe) (x y : BitVec w) (h : k ≤ w) :
    (op.eval x y).setWidth k = op.eval (x.setWidth k) (y.setWidth k) := by
  cases op with
  | add => exact BitVec.setWidth_add _ _ h
  | sub => exact setWidth_sub _ _ h
  | mul => exact BitVec.setWidth_mul _ _ h
  | and => exact BitVec.setWidth_and
  | or => exact BitVec.setWidth_or
  | xor => exact BitVec.setWidth_xor
  | andn => simp only [Op.eval, BitVec.setWidth_and, BitVec.setWidth_not h]
  | not => exact BitVec.setWidth_not h
  | shli n => exact BitVec.setWidth_shiftLeft_of_le h
  | shri n => exact absurd hs (by simp [Op.Safe])

theorem Arg.get_setWidth {w k : Nat} (a : Arg) (regs : List (BitVec w)) (h : k ≤ w) :
    (a.get regs).setWidth k = a.get (regs.map (·.setWidth k)) := by
  cases a with
  | reg i =>
    simp only [Arg.get, List.getD_eq_getElem?_getD, List.getElem?_map]
    cases regs[i]? <;> simp
  | const c => exact BitVec.setWidth_ofNat_of_le h c

/-- The main lemma: a program of safe ops, run at width w and truncated to k ≤ w, is the same program run
at width k on the truncated inputs (constants truncated too). -/
theorem Prog.run_setWidth {w k : Nat} (h : k ≤ w) :
    ∀ (p : Prog), p.Safe → ∀ regs : List (BitVec w),
      (p.run regs).map (·.setWidth k) = p.run (regs.map (·.setWidth k))
  | [], _, regs => rfl
  | ins :: p, hs, regs => by
    simp only [Prog.run]
    rw [Prog.run_setWidth h p (fun i hi => hs i (List.mem_cons_of_mem _ hi))]
    congr 1
    simp only [List.map_append, List.map_cons, List.map_nil]
    rw [Op.eval_setWidth _ (hs ins (List.mem_cons_self ..)) _ _ h, Arg.get_setWidth _ _ h,
      Arg.get_setWidth _ _ h]

theorem getLastD_map {w k : Nat} : ∀ l : List (BitVec w),
    (l.getLastD 0#w).setWidth k = (l.map (·.setWidth k)).getLastD 0#k
  | [] => by simp
  | [a] => by simp
  | a :: b :: l => by
    have := getLastD_map (k := k) (b :: l)
    simp only [List.getLastD_cons, List.map_cons] at this ⊢
    exact this

/-- The program's result: its last register (0 if it has none). -/
def Prog.result {w : Nat} (p : Prog) (inputs : List (BitVec w)) : BitVec w := (p.run inputs).getLastD 0#w

theorem Prog.result_setWidth {w k : Nat} (h : k ≤ w) (p : Prog) (hs : p.Safe) (inputs : List (BitVec w)) :
    (p.result inputs).setWidth k = p.result (inputs.map (·.setWidth k)) := by
  unfold Prog.result
  rw [← Prog.run_setWidth h p hs inputs]
  generalize p.run inputs = l
  exact getLastD_map l

/-- A spec as synth states it: input numbers (each below 2^k on the domain) to an output number. `Meets`:
the program's result equals the spec on every point of the domain, at width w. -/
def Meets (w : Nat) (p : Prog) (dom : List (List Nat)) (f : List Nat → Nat) : Prop :=
  ∀ xs ∈ dom, p.result (xs.map (BitVec.ofNat w)) = BitVec.ofNat w (f xs)

/-- The transfer: if no program of safe ops of length n meets the spec at width k, none does at any wider
width w. (At width k inputs, constants and the spec's outputs are taken mod 2^k, which is what `synth`
checks; no assumption on their size is needed.) -/
theorem refutation_transfers {k w n : Nat} (h : k ≤ w) (dom : List (List Nat)) (f : List Nat → Nat)
    (hno : ∀ p : Prog, p.Safe → p.length = n → ¬ Meets k p dom f) :
    ∀ p : Prog, p.Safe → p.length = n → ¬ Meets w p dom f := by
  intro p hs hl hm
  apply hno p hs hl
  intro xs hxs
  have := congrArg (·.setWidth k) (hm xs hxs)
  simp only at this
  rw [Prog.result_setWidth h p hs, BitVec.setWidth_ofNat_of_le h] at this
  rw [← this, List.map_map]
  congr 1
  apply List.map_congr_left
  intro x _
  simp [Function.comp, BitVec.setWidth_ofNat_of_le h]

/-- Right shifts break it. The program `x * x`, then `>>> 8`, on x = 16: at 16 bits it gives 1, cut to 8 bits
1; at 8 bits, 16 * 16 wraps to 0 and the result is 0. -/
def squareHigh : Prog := [⟨.mul, .reg 0, .reg 0⟩, ⟨.shri 8, .reg 1, .reg 1⟩]

theorem shri_breaks_it :
    (squareHigh.result [BitVec.ofNat 16 16]).setWidth 8 ≠ squareHigh.result [BitVec.ofNat 8 16] := by
  decide

end Santa.Truncation
