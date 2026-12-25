/-
SANTA definitions, part 4: shuffles form a monoid of partial maps, not a group.

A one-register shuffle on n lanes says, for each output lane, which input lane it copies, or zero. Zeroing and
duplicating lanes make it non-invertible, so the right structure is a transformation monoid (partial maps
under composition), not a permutation group. Two facts follow at once:
* composition is associative with the identity, so the shortest program is a distance in a Cayley digraph of
  a monoid (Schreier–Sims covers only its group of units, the permutations);
* a lane that no shuffle in a program reads is lost for good: no later shuffle can bring it back. That gives
  impossibility proofs in one line ("this output needs lane j, and the first instruction drops it").
Two-source shuffles (and every multi-output program) are circuits (part 1), with copy semantics (part 5).
-/
namespace Santa

/-- A one-source lane shuffle: output lane i copies input lane (s i), or is zero (none). -/
abbrev Shuffle (n : Nat) := Fin n → Option (Fin n)

def Shuffle.apply {n : Nat} (s : Shuffle n) (z : α) (r : Fin n → α) : Fin n → α :=
  fun i => match s i with
    | some j => r j
    | none => z

/-- `t.comp s`: first `s`, then `t`. -/
def Shuffle.comp {n : Nat} (t s : Shuffle n) : Shuffle n := fun i => (t i).bind s

def Shuffle.id (n : Nat) : Shuffle n := some

theorem Shuffle.apply_comp {n : Nat} (t s : Shuffle n) (z : α) (r : Fin n → α) :
    (t.comp s).apply z r = t.apply z (s.apply z r) := by
  funext i
  unfold Shuffle.apply Shuffle.comp
  cases h : t i <;> simp

theorem Shuffle.comp_assoc {n : Nat} (u t s : Shuffle n) : (u.comp t).comp s = u.comp (t.comp s) := by
  funext i
  unfold Shuffle.comp
  cases u i <;> simp

theorem Shuffle.id_comp {n : Nat} (s : Shuffle n) : (Shuffle.id n).comp s = s := by
  funext i; simp [Shuffle.comp, Shuffle.id]

theorem Shuffle.comp_id {n : Nat} (s : Shuffle n) : s.comp (Shuffle.id n) = s := by
  funext i; unfold Shuffle.comp Shuffle.id; cases s i <;> simp

/-- Lane j of the input is read by s. -/
def Shuffle.Reads {n : Nat} (s : Shuffle n) (j : Fin n) : Prop := ∃ i, s i = some j

/-- What a composite reads, its first shuffle read. -/
theorem Shuffle.reads_comp {n : Nat} {t s : Shuffle n} {j : Fin n} (h : (t.comp s).Reads j) : s.Reads j := by
  obtain ⟨i, hi⟩ := h
  unfold Shuffle.comp at hi
  cases ht : t i with
  | none => simp [ht] at hi
  | some k => exact ⟨k, by simpa [ht] using hi⟩

/-- A whole program of shuffles, applied in list order (head first). -/
def Shuffle.prog {n : Nat} : List (Shuffle n) → Shuffle n
  | [] => Shuffle.id n
  | s :: rest => (Shuffle.prog rest).comp s

/-- Lost lanes stay lost: if the first shuffle of a program does not read lane j, the program's output
contains nothing of lane j. -/
theorem Shuffle.lost_stays_lost {n : Nat} (s : Shuffle n) (rest : List (Shuffle n)) (j : Fin n)
    (hlost : ¬ s.Reads j) : ¬ (Shuffle.prog (s :: rest)).Reads j :=
  fun h => hlost (Shuffle.reads_comp h)

end Santa
