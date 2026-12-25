/-
SANTA definitions, part 10: the sign test behind `santa accept`, in exact arithmetic.
AI-assisted (Claude), human review required. Core Lean only; kernel-checked, standard axioms.

`santa accept` pairs runs (before, after), counts the pairs where after is faster ("wins"), and computes the
exact two-sided sign-test p-value: p = min(1, 2 sum_{i >= k} C(n, i) / 2^n) with k = max(wins, n - wins).
ACCEPT needs p < alpha (and a bootstrap interval below 1). Here p is a fraction, num / 2^n, and alpha = a / b.

* `pNum`, `Below`: the p-value and the comparison p < a / b, in whole numbers (as `sign_p` in accept.py).
* `leastPairs_five_percent`: at alpha = 0.05 an all-one-way result needs 6 pairs (`least_pairs()` = 6, what
  `santa accept` prints as pairs_needed).
* `nine_of_nine`: 9 of 9 pairs faster, the result behind Day 8's v7 and v8: p = 2 / 512 = 0.0039.
* `size_ok`: the test's guarantee, checked by the kernel for every n up to 20 and alpha = 0.05 and 0.01:
  when before and after don't differ (each pair faster with probability 1/2, the 2^n outcomes equally likely),
  the outcomes with p < alpha have total probability at most alpha.
-/
namespace Santa.SignTest

/-- Row n of Pascal's triangle. -/
def row : Nat → List Nat
  | 0 => [1]
  | n + 1 => List.zipWith (· + ·) (0 :: row n) (row n ++ [0])

def choose (n i : Nat) : Nat := (row n).getD i 0

/-- sum_{i = k}^{n} C(n, i): the outcomes with at least k wins. -/
def tail (n k : Nat) : Nat := ((row n).drop k).foldl (· + ·) 0

/-- The p-value's numerator over 2^n: min(2^n, 2 tail(n, max(w, n - w))). -/
def pNum (w n : Nat) : Nat := min (2 ^ n) (2 * tail n (max w (n - w)))

/-- p < a / b. -/
def Below (w n a b : Nat) : Bool := pNum w n * b < a * 2 ^ n

theorem row_sum_eight : (row 8).foldl (· + ·) 0 = 256 := by decide

/-- 9 of 9 faster: p = 2 / 2^9. -/
theorem nine_of_nine : pNum 9 9 = 2 ∧ Below 9 9 5 100 = true := by decide

/-- 7 of 9 faster (2 slower): p = 2 (1 + 9 + 36) / 512 = 92 / 512, not below 0.05. -/
theorem seven_of_nine : pNum 7 9 = 92 ∧ Below 7 9 5 100 = false := by decide

/-- The fewest pairs at which n of n reaches p < a / b. -/
def leastPairs (a b : Nat) : Nat → Nat → Nat
  | 0, n => n
  | fuel + 1, n => if Below n n a b then n else leastPairs a b fuel (n + 1)

theorem leastPairs_five_percent : leastPairs 5 100 64 1 = 6 := by decide
theorem leastPairs_one_percent : leastPairs 1 100 64 1 = 8 := by decide

/-- The probability (times 2^n) of the outcomes with p < a / b, when every outcome is equally likely. -/
def rejectMass (n a b : Nat) : Nat :=
  ((List.range (n + 1)).filter (fun w => Below w n a b)).foldl (fun s w => s + choose n w) 0

/-- The size of the test: at most alpha. -/
def sizeOk (n a b : Nat) : Bool := rejectMass n a b * b ≤ a * 2 ^ n

theorem size_ok : (List.range 21).all (fun n => sizeOk n 5 100 && sizeOk n 1 100) = true := by decide +kernel

/-- Fewer pairs can never reach the level, whatever the result: below `leastPairs`, no outcome has p < alpha. -/
theorem too_few_pairs : (List.range 6).all (fun n => (List.range (n + 1)).all (fun w => !Below w n 5 100)) = true := by
  decide

end Santa.SignTest
