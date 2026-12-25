/-
SANTA definitions, part 3: machines as resources (Chapter 4).

An instruction may issue on some set of ports; a schedule picks one allowed port per instruction; a port
issues one instruction per cycle. Theorem 4.3 for two ports (the Xeon's vector ports 0 and 5): any schedule
of a block needs at least max(#port-0-only, #port-5-only, ⌈total / 2⌉) cycles. The three terms are the
certificate `santa shuffle block` prints: whichever binds is the reason the floor cannot be lower.
-/
namespace Santa

inductive Port where
  | p0 | p5
  deriving DecidableEq, Repr

/-- Where an instruction may issue. -/
inductive Allowed where
  | only0 | only5 | either
  deriving DecidableEq, Repr

/-- A schedule respects the instructions' allowed ports. -/
inductive Respects : List Allowed → List Port → Prop where
  | nil : Respects [] []
  | only0 : Respects as ps → Respects (.only0 :: as) (.p0 :: ps)
  | only5 : Respects as ps → Respects (.only5 :: as) (.p5 :: ps)
  | either0 : Respects as ps → Respects (.either :: as) (.p0 :: ps)
  | either5 : Respects as ps → Respects (.either :: as) (.p5 :: ps)

def count (ps : List Port) (q : Port) : Nat := (ps.filter (· == q)).length
def need (as : List Allowed) (a : Allowed) : Nat := (as.filter (· == a)).length

/-- With one issue per port per cycle, a schedule takes the larger of its two port counts in cycles. -/
def cycles (ps : List Port) : Nat := max (count ps .p0) (count ps .p5)

theorem Respects.counts {as : List Allowed} {ps : List Port} (h : Respects as ps) :
    need as .only0 ≤ count ps .p0 ∧ need as .only5 ≤ count ps .p5 ∧
    count ps .p0 + count ps .p5 = as.length := by
  induction h with
  | nil => simp [need, count]
  | only0 _ ih => simp_all [need, count]; omega
  | only5 _ ih => simp_all [need, count]; omega
  | either0 _ ih => simp_all [need, count]; omega
  | either5 _ ih => simp_all [need, count]; omega

/-- Theorem 4.3 (two ports): every schedule needs at least each of the three floors. -/
theorem two_port_floor {as : List Allowed} {ps : List Port} (h : Respects as ps) :
    need as .only0 ≤ cycles ps ∧ need as .only5 ≤ cycles ps ∧ as.length ≤ 2 * cycles ps := by
  obtain ⟨h0, h5, ht⟩ := h.counts
  unfold cycles
  refine ⟨?_, ?_, ?_⟩ <;> omega

/-- And the floor is met: a greedy schedule reaches max(n0, n5, ⌈total/2⌉). Stated for the record;
`santa shuffle block` computes it. -/
def floor2 (as : List Allowed) : Nat := max (max (need as .only0) (need as .only5)) ((as.length + 1) / 2)

theorem floor2_le {as : List Allowed} {ps : List Port} (h : Respects as ps) : floor2 as ≤ cycles ps := by
  obtain ⟨a, b, c⟩ := two_port_floor h
  unfold floor2
  omega

/-- Day 2's block (x6): GFNI (port 0), valignq (5), vpshldq (0), vpcmpub (5), masked vpaddb (either):
the floor is 3 slots per port, i.e. 2.5 cycles per 64 letters measured in half cycles: 5 ≤ 2 · cycles. -/
example : floor2 [.only0, .only5, .only0, .only5, .either] = 3 := by decide

/-- Recurrence floor (Theorem 6.2, the chain form): if each iteration's value needs the previous one plus
`ℓ` cycles, then `k` iterations take at least `k · ℓ` cycles. -/
theorem chain_floor (t : Nat → Nat) (ℓ : Nat) (h : ∀ i, t (i + 1) ≥ t i + ℓ) : ∀ k, t k ≥ t 0 + k * ℓ := by
  intro k
  induction k with
  | zero => simp
  | succ k ih => have := h k; rw [Nat.succ_mul]; omega

end Santa
