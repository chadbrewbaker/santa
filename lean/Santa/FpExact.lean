/-
SANTA definitions, part 9: why checking interval ends proves a closed form (`santa fpexact`).
AI-assisted (Claude), human review required. Core Lean only; kernel-checked, standard axioms.

`santa fpexact` claims a formula f (Day 8's `floor((sqrt(8q + 1) + 1) / 2)` in IEEE double) equals an integer
step function g on a whole range after evaluating f at two points per interval of g. That is sound when f is
non-decreasing: a non-decreasing function equal to n at both ends of an interval is n in between. IEEE
arithmetic is outside this file; what it needs from it is that hypothesis (each IEEE operation rounds
monotonically), which `santa fpexact` checks by the operations a formula uses.

* `const_between`: non-decreasing and equal to n at a and b gives n on [a, b].
* `checkEnds`: the check `santa fpexact` runs (both ends of every interval [lo n, lo (n + 1))).
* `checkEnds_sound`: if it passes and f is non-decreasing, f q = n for every q in [lo n, lo (n + 1)), for every
  checked n; `exact_below`: every q in [lo n0, lo N) lies in one such interval, so f equals the step function
  there.
-/
namespace Santa.FpExact

def Mono (f : Nat → Nat) : Prop := ∀ a b, a ≤ b → f a ≤ f b

def StrictMono (lo : Nat → Nat) : Prop := ∀ n, lo n < lo (n + 1)

theorem const_between {f : Nat → Nat} (hf : Mono f) {a b n : Nat} (ha : f a = n) (hb : f b = n) :
    ∀ q, a ≤ q → q ≤ b → f q = n := by
  intro q h1 h2
  have := hf a q h1
  have := hf q b h2
  omega

/-- Both ends of the intervals n0, ..., n0 + count - 1. -/
def checkEnds (f lo : Nat → Nat) (n0 : Nat) : Nat → Bool
  | 0 => true
  | count + 1 => f (lo n0) == n0 && f (lo (n0 + 1) - 1) == n0 && checkEnds f lo (n0 + 1) count

theorem checkEnds_sound {f lo : Nat → Nat} (hf : Mono f) (hlo : StrictMono lo) :
    ∀ count n0, checkEnds f lo n0 count = true →
      ∀ n, n0 ≤ n → n < n0 + count → ∀ q, lo n ≤ q → q < lo (n + 1) → f q = n
  | 0, _, _, n, h1, h2 => by omega
  | count + 1, n0, h, n, h1, h2 => by
    simp only [checkEnds, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨ha, hb⟩, hr⟩ := h
    by_cases hn : n = n0
    · subst hn
      intro q hq1 hq2
      exact const_between hf ha hb q hq1 (by omega)
    · exact checkEnds_sound hf hlo count (n0 + 1) hr n (by omega) (by omega)

theorem lo_mono {lo : Nat → Nat} (hlo : StrictMono lo) : ∀ a b, a ≤ b → lo a ≤ lo b := by
  intro a b hab
  induction b with
  | zero => simp at hab; subst hab; exact Nat.le_refl _
  | succ b ih =>
    rcases Nat.lt_or_ge a (b + 1) with h | h
    · exact Nat.le_trans (ih (by omega)) (Nat.le_of_lt (hlo b))
    · have : a = b + 1 := by omega
      subst this; exact Nat.le_refl _

/-- Every q from lo n0 up to lo N is in exactly one interval [lo n, lo (n + 1)) with n0 ≤ n < N. -/
theorem interval_of {lo : Nat → Nat} (hlo : StrictMono lo) (n0 : Nat) :
    ∀ N q, lo n0 ≤ q → q < lo N → ∃ n, n0 ≤ n ∧ n < N ∧ lo n ≤ q ∧ q < lo (n + 1)
  | 0, q, h1, h2 => by
    exfalso
    have := lo_mono hlo 0 n0 (Nat.zero_le _)
    omega
  | N + 1, q, h1, h2 => by
    by_cases hq : q < lo N
    · obtain ⟨n, a, b, c, d⟩ := interval_of hlo n0 N q h1 hq
      exact ⟨n, a, by omega, c, d⟩
    · have hN : n0 ≤ N := by
        rcases Nat.lt_or_ge N n0 with h | h
        · exfalso
          -- lo is increasing, so N < n0 gives lo (N + 1) ≤ lo n0 ≤ q
          have := lo_mono hlo (N + 1) n0 (by omega)
          omega
        · exact h
      exact ⟨N, hN, by omega, by omega, h2⟩

/-- The claim `santa fpexact` prints: with the check passed on intervals n0 .. N - 1 and f non-decreasing, f
equals the step function (n on [lo n, lo (n + 1))) on every q in [lo n0, lo N). -/
theorem exact_below {f lo : Nat → Nat} (hf : Mono f) (hlo : StrictMono lo) {n0 N : Nat}
    (hc : checkEnds f lo n0 (N - n0) = true) :
    ∀ q, lo n0 ≤ q → q < lo N → ∃ n, lo n ≤ q ∧ q < lo (n + 1) ∧ f q = n := by
  intro q h1 h2
  obtain ⟨n, a, b, c, d⟩ := interval_of hlo n0 N q h1 h2
  exact ⟨n, c, d, checkEnds_sound hf hlo (N - n0) n0 hc n a (by omega) q c d⟩

/-! The check itself, run by the kernel on Day 8's step for 200 intervals, with the square root replaced by an
integer search (the IEEE formula can't run in the kernel; `santa fpexact` runs that one in C). -/

/-- The smallest n with n (n + 1) / 2 > q, by search. -/
def stepSearch (q : Nat) : Nat := go q 0 (q + 2)
where go (q n : Nat) : Nat → Nat
  | 0 => n
  | fuel + 1 => if n * (n + 1) / 2 > q then n else go q (n + 1) fuel

def tri (n : Nat) : Nat := n * (n - 1) / 2       -- lo n: the first q whose step is n (tri(n - 1))

example : checkEnds stepSearch tri 1 200 = true := by decide +kernel

end Santa.FpExact
