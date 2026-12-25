/-
SANTA definitions, part 2: one notion of lower bound.

Every lower bound SANTA proves has the same shape: a measure on register files (or on machine state) that
any one allowed instruction can raise by at most `c`. Then a program must have at least
(measure needed - measure at the start) / c instructions. The transpose bound (Kraft: one instruction moves
at most n elements one step), Theorem 4.3's port floor (one instruction loads one port slot), the recurrence
floor (one step of latency), the deinterleave capacity argument, cache misses and system calls (parts 5, 6)
are all instances. Stating it once makes the bounds of a block's parts add up.
-/
import Santa.Program

namespace Santa

/-- A measure that one allowed instruction raises by at most `c`. -/
structure Measure (G : Grammar α) [Inhabited α] where
  μ    : List α → Nat
  c    : Nat
  step : ∀ ins regs, G.allowed ins → μ (regs ++ [ins.run regs]) ≤ μ regs + c

/-- The measure bound: after `p`, the measure has grown by at most `c` per instruction. -/
theorem Measure.bound [Inhabited α] {G : Grammar α} (M : Measure G) :
    ∀ (p : Program α) (regs : List α), G.Admits p → M.μ (p.run regs) ≤ M.μ regs + M.c * p.length := by
  intro p
  induction p with
  | nil => intro regs _; simp [Program.run]
  | cons ins p ih =>
    intro regs hadm
    have h1 := M.step ins regs (hadm ins (List.mem_cons_self))
    have h2 := ih (regs ++ [ins.run regs]) (fun i hi => hadm i (List.mem_cons_of_mem _ hi))
    simp only [Program.run, List.length_cons]
    rw [Nat.mul_succ]
    omega

/-- The usual reading: a program that reaches measure `need` from `have_` has at least
(need - have_) / c instructions, i.e. `c * length ≥ need - have_`. -/
theorem Measure.length_ge [Inhabited α] {G : Grammar α} (M : Measure G) (p : Program α) (regs : List α)
    (hadm : G.Admits p) (need : Nat) (hneed : need ≤ M.μ (p.run regs)) :
    need - M.μ regs ≤ M.c * p.length := by
  have := M.bound p regs hadm
  omega

/-- Bounds of independent parts add: if a block must contain programs for each part, and each part's
measure forces `kᵢ` instructions, the block has at least their sum (instructions are not shared). -/
theorem sum_of_parts (xs : List (Nat × Nat)) (h : ∀ x ∈ xs, x.1 ≤ x.2) :
    (xs.map Prod.fst).foldr (· + ·) 0 ≤ (xs.map Prod.snd).foldr (· + ·) 0 := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.foldr_cons]
    have := h x List.mem_cons_self
    have := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    omega

end Santa
