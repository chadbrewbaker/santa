/-
SANTA definitions, part 5a: SWAR code is linear where no carry crosses a lane.

Fields d_i (0 ≤ d_i ≤ D_i) packed at bit offsets: x = Σ d_i 2^(k_i). A SWAR program built from adds, constant
multiplies, shifts and masks is exactly linear in the d_i on the box of allowed inputs *provided* no carry or
borrow crosses a field boundary there. That proviso is the definition: the carry-free region. Inside it the
program is a linear map and every question is linear algebra (Theorem 15.6, the any-shift test, the pruner's
re-solved constants); outside it nothing is promised. Keeping the value spec (inside) apart from the safety
spec (every input) is what the `& 1023` lesson asked for.
-/
namespace Santa

/-- Extracting a field is exact when the bits below it cannot carry into it. -/
theorem extract_exact (s t A B : Nat) (hB : B < 2 ^ s) : ((2 ^ s * A + B) / 2 ^ s) % 2 ^ t = A % 2 ^ t := by
  have hpos : 0 < 2 ^ s := Nat.two_pow_pos s
  rw [Nat.mul_add_div hpos, Nat.div_eq_of_lt hB, Nat.add_zero]

/-- Theorem 15.6, the sufficient direction: if a product is congruent mod 2^(s+t) to 2^s V + E with
E < 2^s and V < 2^t, then bits s .. s+t-1 of the product are exactly V. -/
theorem packed_field (N V E s t : Nat) (hE : E < 2 ^ s) (hV : V < 2 ^ t)
    (h : N % 2 ^ (s + t) = (2 ^ s * V + E) % 2 ^ (s + t)) : (N % 2 ^ (s + t)) / 2 ^ s = V := by
  have hpos : 0 < 2 ^ s := Nat.two_pow_pos s
  have hlt : 2 ^ s * V + E < 2 ^ (s + t) := by
    rw [Nat.pow_add]
    have : 2 ^ s * V + E < 2 ^ s * (V + 1) := by rw [Nat.mul_succ]; omega
    exact Nat.lt_of_lt_of_le this (Nat.mul_le_mul_left _ hV)
  rw [h, Nat.mod_eq_of_lt hlt, Nat.mul_add_div hpos, Nat.div_eq_of_lt hE, Nat.add_zero]

/-- A field layout: offsets and bounds. -/
structure Layout where
  off : List Nat
  max : List Nat

/-- Inputs inside the box. -/
def Layout.InBox (L : Layout) (ds : List Nat) : Prop :=
  ds.length = L.max.length ∧ ∀ i, ds.getD i 0 ≤ L.max.getD i 0

def Layout.pack (L : Layout) (ds : List Nat) : Nat :=
  ((L.off.zip ds).map fun (k, d) => d * 2 ^ k).foldr (· + ·) 0

/-- A program on packed words is *linear on the box* with weights w if it equals Σ w_i d_i there. -/
def LinearOn (L : Layout) (f : Nat → Nat) (w : List Nat) : Prop :=
  ∀ ds, L.InBox ds → f (L.pack ds) = ((w.zip ds).map fun (a, d) => a * d).foldr (· + ·) 0

/-- Day 7's two-digit step, instance: for every pair of digits a b in bytes 0 and 1,
(a + 256 b) · 10 + ((a + 256 b) >>> 8) has 10 a + b in byte 0, with no carry into byte 1. -/
theorem pair_step (a b : Nat) (ha : a ≤ 9) (hb : b ≤ 9) :
    ((a + 256 * b) * 10 + (a + 256 * b) / 256) % 256 = 10 * a + b := by
  have : (a + 256 * b) / 256 = b := by omega
  rw [this]; omega

end Santa
