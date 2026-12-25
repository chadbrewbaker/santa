/-
SANTA definitions, part 1: programs are circuits, grammars are named, specs allow don't-cares.

A superoptimization claim ("shortest", "only", "impossible") is a claim about a *grammar*: which
instructions are allowed and what each costs. Before these definitions each SANTA tool had its own implicit
grammar; here there is one. Programs are straight-line circuits (fan-in from any earlier register, fan-out
free), not words in one register's semigroup: that is what lets several outputs share work, as in a
transpose or Door 2's carried rotation.
-/
namespace Santa

/-- One instruction: reads earlier registers by index, writes one new register. -/
structure Instr (α : Type) where
  srcs : List Nat
  op   : List α → α

/-- Run one instruction on a register file (missing registers read as `default`). -/
def Instr.run [Inhabited α] (ins : Instr α) (regs : List α) : α :=
  ins.op (ins.srcs.map fun i => regs.getD i default)

/-- A straight-line program: a circuit. Registers `0 .. inputs - 1` are the inputs; each instruction
appends one register. -/
abbrev Program (α : Type) := List (Instr α)

def Program.run [Inhabited α] : Program α → List α → List α
  | [], regs => regs
  | ins :: p, regs => Program.run p (regs ++ [ins.run regs])

theorem Program.run_length [Inhabited α] (p : Program α) (regs : List α) :
    (p.run regs).length = regs.length + p.length := by
  induction p generalizing regs with
  | nil => simp [Program.run]
  | cons ins p ih => simp [Program.run, ih]; omega

/-- Earlier registers are never overwritten (the circuit view: values, not locations). -/
theorem Program.run_prefix [Inhabited α] (p : Program α) (regs : List α) :
    ∃ rest, p.run regs = regs ++ rest := by
  induction p generalizing regs with
  | nil => exact ⟨[], by simp [Program.run]⟩
  | cons ins p ih =>
    obtain ⟨rest, h⟩ := ih (regs ++ [ins.run regs])
    exact ⟨[ins.run regs] ++ rest, by simp [Program.run, h]⟩

/-- A grammar: which instructions are allowed, and the cost of each. -/
structure Grammar (α : Type) where
  allowed : Instr α → Prop
  cost    : Instr α → Nat

def Grammar.Admits (G : Grammar α) (p : Program α) : Prop := ∀ ins ∈ p, G.allowed ins

def Grammar.costOf (G : Grammar α) (p : Program α) : Nat := (p.map G.cost).foldr (· + ·) 0

/-- A spec relates inputs to outputs. A relation, not a function: don't-care outputs are allowed. -/
abbrev Spec (α : Type) := List α → List α → Prop

/-- `p` with outputs read from registers `outs` meets `spec` on every input in `dom`. -/
def Computes [Inhabited α] (p : Program α) (outs : List Nat) (dom : List α → Prop) (spec : Spec α) : Prop :=
  ∀ xs, dom xs → spec xs (outs.map fun i => (p.run xs).getD i default)

/-- The claims SANTA makes, each relative to a grammar and an input domain. -/
def Achievable [Inhabited α] (G : Grammar α) (dom : List α → Prop) (spec : Spec α) (n : Nat) : Prop :=
  ∃ p outs, G.Admits p ∧ G.costOf p ≤ n ∧ Computes p outs dom spec

def LowerBound [Inhabited α] (G : Grammar α) (dom : List α → Prop) (spec : Spec α) (n : Nat) : Prop :=
  ∀ p outs, G.Admits p → Computes p outs dom spec → n ≤ G.costOf p

/-- "Optimal": achievable at `n` and nothing cheaper exists. -/
def Optimal [Inhabited α] (G : Grammar α) (dom : List α → Prop) (spec : Spec α) (n : Nat) : Prop :=
  Achievable G dom spec n ∧ LowerBound G dom spec n

/-- "Impossible": no program of the grammar meets the spec at all. -/
def Impossible [Inhabited α] (G : Grammar α) (dom : List α → Prop) (spec : Spec α) : Prop :=
  ∀ p outs, G.Admits p → ¬ Computes p outs dom spec

theorem Grammar.costOf_mono {G G' : Grammar α} (hcost : ∀ i, G'.cost i ≤ G.cost i) (p : Program α) :
    G'.costOf p ≤ G.costOf p := by
  unfold Grammar.costOf
  induction p with
  | nil => simp
  | cons x p ih =>
    simp only [List.map_cons, List.foldr_cons]
    have := hcost x
    omega

/-- Claims are monotone in the grammar: a bigger, cheaper grammar can only make things cheaper. -/
theorem Achievable.mono [Inhabited α] {G G' : Grammar α} (hsub : ∀ i, G.allowed i → G'.allowed i)
    (hcost : ∀ i, G'.cost i ≤ G.cost i) {dom spec n} (h : Achievable G dom spec n) :
    Achievable G' dom spec n := by
  obtain ⟨p, outs, hadm, hc, hcomp⟩ := h
  exact ⟨p, outs, fun i hi => hsub i (hadm i hi), Nat.le_trans (Grammar.costOf_mono hcost p) hc, hcomp⟩

/-- And lower bounds are antitone: a bound for the bigger grammar holds for the smaller one. -/
theorem LowerBound.anti [Inhabited α] {G G' : Grammar α} (hsub : ∀ i, G.allowed i → G'.allowed i)
    (hcost : ∀ i, G'.cost i ≤ G.cost i) {dom spec n} (h : LowerBound G' dom spec n) :
    LowerBound G dom spec n := fun p outs hadm hcomp =>
  Nat.le_trans (h p outs (fun i hi => hsub i (hadm i hi)) hcomp) (Grammar.costOf_mono hcost p)

end Santa
