/-
SANTA: an LRAT checker the kernel can run. AI-assisted (Claude), human review required.

Lean 4.30's own checker (`Std.Tactic.BVDecide.LRAT.check`) is verified, but the kernel cannot evaluate it:
`decide +kernel` gets stuck on `LRAT.check` even for the two-clause formula x ∧ ¬x
(`experiments/lrat/KernelDiag.lean`), so `bv_decide` runs it as compiled code and adds an axiom. This file
is a small checker written only with structural recursion on lists and `Nat`/`Bool` comparisons, which the
kernel reduces, with its soundness proof. It handles RUP steps (`addRup`, `addEmpty`) and deletions; a RAT
step makes it answer `false` (sound, incomplete).

* `Trie`: the clause database, a radix trie keyed by clause id (`find_set`: setting a key changes only it).
* `rupLoop db P hints`: unit propagation along the hint clauses, starting from the literals P assumed
  true; `true` when a hint clause has every literal false (a conflict).
* `rupLoop_sound`: if an assignment satisfies every clause of db and every literal of P, `rupLoop` is not
  `true`. Hence (`rup_sound`) a clause c whose negation propagates to a conflict holds in every model of db.
* `check_sound`: if `check cnf proof = true`, the CNF is unsatisfiable (`Std.Sat.CNF.Unsat`).

Core Lean only; kernel-checked, standard axioms. Anneal (google/anneal) keeps a kernel-checked LRAT checker
for the same reason.
-/
import Std.Tactic.BVDecide

namespace Santa.Lrat

open Std.Sat Std.Tactic.BVDecide

abbrev Lit := Nat × Bool
abbrev Clause := List Lit

def neg (l : Lit) : Lit := (l.1, !l.2)

/-- DIMACS literal ±(v + 1) as the CNF literal (v, sign), the numbering `CNF.dimacs` writes. -/
def ofInt (i : Int) : Lit := (i.natAbs - 1, decide (0 < i))

def litEq (a b : Lit) : Bool := a.1 == b.1 && a.2 == b.2

def memB (l : Lit) : List Lit → Bool
  | [] => false
  | x :: xs => litEq x l || memB l xs

def memNat (i : Nat) : List Nat → Bool
  | [] => false
  | x :: xs => x == i || memNat i xs

/-- A binary trie keyed by clause id (positive keys, as in CompCert's radix tries): key 1 is the root,
2k is k in the left subtree, 2k + 1 is k in the right. Lookups cost the key's bit length, which matters
because the kernel evaluates them; a list made the Day 1 check take 98 s. -/
inductive Trie where
  | leaf : Trie
  | node : Option Clause → Trie → Trie → Trie

def Trie.find : Trie → Nat → Option Clause
  | .leaf, _ => none
  | .node v l r, k => if k ≤ 1 then v else if k % 2 = 0 then l.find (k / 2) else r.find (k / 2)

def Trie.parts : Trie → Option Clause × Trie × Trie
  | .leaf => (none, .leaf, .leaf)
  | .node v l r => (v, l, r)

/-- Set key k (fuel bounds the key's bit length; ids below 2^64 need 64). -/
def Trie.set : Nat → Trie → Nat → Option Clause → Trie
  | 0, t, _, _ => t
  | fuel + 1, t, k, v =>
    if k ≤ 1 then .node v t.parts.2.1 t.parts.2.2
    else if k % 2 = 0 then .node t.parts.1 (Trie.set fuel t.parts.2.1 (k / 2) v) t.parts.2.2
    else .node t.parts.1 t.parts.2.1 (Trie.set fuel t.parts.2.2 (k / 2) v)

def Trie.delAll : Trie → List Nat → Trie
  | t, [] => t
  | t, i :: is => Trie.delAll (t.set 64 i none) is

def Trie.build : Trie → List (Nat × Clause) → Trie
  | t, [] => t
  | t, (i, c) :: rest => Trie.build (t.set 64 i (some c)) rest

/-- The literals of d not falsified by P. -/
def unfalsified (P : List Lit) : Clause → Clause
  | [] => []
  | l :: c => if memB (neg l) P then unfalsified P c else l :: unfalsified P c

def rupLoop (db : Trie) : List Lit → List Nat → Bool
  | _, [] => false
  | P, h :: hs =>
    match db.find h with
    | none => false
    | some d =>
      match unfalsified P d with
      | [] => true
      | [l] => rupLoop db (l :: P) hs
      | _ :: _ :: _ => false

def run (db : Trie) : List LRAT.IntAction → Bool
  | [] => false
  | .addEmpty _ hints :: _ => rupLoop db [] hints.toList
  | .addRup id c hints :: rest =>
    if rupLoop db ((c.toList.map ofInt).map neg) hints.toList then run (db.set 64 id (some (c.toList.map ofInt))) rest
    else false
  | .addRat .. :: _ => false
  | .del ids :: rest => run (db.delAll ids.toList) rest

def number : Nat → List Clause → List (Nat × Clause)
  | _, [] => []
  | i, c :: cs => (i, c) :: number (i + 1) cs

def check (cnf : CNF Nat) (proof : Array LRAT.IntAction) : Bool :=
  run (Trie.leaf.build (number 1 cnf.clauses.toList)) proof.toList

/-! ### Soundness -/

def clauseTrue (σ : Nat → Bool) : Clause → Bool
  | [] => false
  | l :: c => (σ l.1 == l.2) || clauseTrue σ c

theorem clauseTrue_eq (σ : Nat → Bool) (c : Clause) : clauseTrue σ c = CNF.Clause.eval σ c := by
  induction c with
  | nil => rfl
  | cons l c ih => simp [clauseTrue, ih]

def Models (σ : Nat → Bool) (db : Trie) : Prop := ∀ k c, db.find k = some c → clauseTrue σ c = true

theorem find_parts (t : Trie) (j : Nat) : t.find j =
    if j ≤ 1 then t.parts.1 else if j % 2 = 0 then t.parts.2.1.find (j / 2) else t.parts.2.2.find (j / 2) := by
  cases t with
  | leaf => simp [Trie.find, Trie.parts]
  | node v l r => simp [Trie.find, Trie.parts]

theorem find_set : ∀ (fuel : Nat) (t : Trie) (k : Nat) (v : Option Clause) (j : Nat) (d : Clause),
    (Trie.set fuel t k v).find j = some d → v = some d ∨ t.find j = some d
  | 0, _, _, _, _, _, h => Or.inr h
  | fuel + 1, t, k, v, j, d, h => by
    rw [find_parts t j]
    by_cases hk : k ≤ 1
    · simp only [Trie.set, hk, if_true, Trie.find] at h
      by_cases hj : j ≤ 1
      · simp only [hj, if_true] at h ⊢; exact Or.inl h
      · simp only [hj, if_false] at h ⊢; exact Or.inr h
    · by_cases hkp : k % 2 = 0
      · simp only [Trie.set, hk, hkp, if_false, if_true, Trie.find] at h
        by_cases hj : j ≤ 1
        · simp only [hj, if_true] at h ⊢; exact Or.inr h
        · by_cases hjp : j % 2 = 0
          · simp only [hj, hjp, if_false, if_true] at h ⊢
            exact find_set fuel _ _ _ _ _ h
          · simp only [hj, hjp, if_false] at h ⊢; exact Or.inr h
      · simp only [Trie.set, hk, hkp, if_false, Trie.find] at h
        by_cases hj : j ≤ 1
        · simp only [hj, if_true] at h ⊢; exact Or.inr h
        · by_cases hjp : j % 2 = 0
          · simp only [hj, hjp, if_false, if_true] at h ⊢; exact Or.inr h
          · simp only [hj, hjp, if_false] at h ⊢
            exact find_set fuel _ _ _ _ _ h

theorem models_set {σ : Nat → Bool} {t : Trie} (ht : Models σ t) (k : Nat) {c : Clause}
    (hc : clauseTrue σ c = true) : Models σ (t.set 64 k (some c)) := by
  intro j d h
  rcases find_set 64 t k (some c) j d h with h | h
  · injection h with h; subst h; exact hc
  · exact ht j d h

theorem models_delAll {σ : Nat → Bool} : ∀ {t : Trie} (ids : List Nat), Models σ t → Models σ (t.delAll ids)
  | _, [], ht => ht
  | t, i :: is, ht => by
    simp only [Trie.delAll]
    refine models_delAll is ?_
    intro j d h
    rcases find_set 64 t i none j d h with h | h
    · simp at h
    · exact ht j d h

theorem litEq_true {a b : Lit} (h : litEq a b = true) : a = b := by
  obtain ⟨a1, a2⟩ := a
  obtain ⟨b1, b2⟩ := b
  simp only [litEq, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨h1, h2⟩ := h
  subst h1; subst h2; rfl

theorem memB_mem {l : Lit} : ∀ {xs : List Lit}, memB l xs = true → l ∈ xs
  | [], h => by simp [memB] at h
  | x :: xs, h => by
    simp only [memB, Bool.or_eq_true] at h
    rcases h with h | h
    · rw [litEq_true h]; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (memB_mem h)

theorem mem_unfalsified (P : List Lit) {l : Lit} :
    ∀ {d : Clause}, l ∈ d → memB (neg l) P = true ∨ l ∈ unfalsified P d
  | [], h => by simp at h
  | x :: d, h => by
    simp only [unfalsified]
    rcases List.mem_cons.1 h with rfl | h
    · split
      · left; assumption
      · right; exact List.mem_cons_self
    · rcases mem_unfalsified P h with h' | h'
      · left; exact h'
      · right
        split
        · exact h'
        · exact List.mem_cons_of_mem _ h'

theorem exists_true_lit {σ : Nat → Bool} : ∀ {d : Clause}, clauseTrue σ d = true → ∃ l ∈ d, (σ l.1 == l.2) = true
  | [], h => by simp [clauseTrue] at h
  | x :: d, h => by
    simp only [clauseTrue, Bool.or_eq_true] at h
    rcases h with h | h
    · exact ⟨x, List.mem_cons_self, h⟩
    · obtain ⟨l, hl, hlt⟩ := exists_true_lit h
      exact ⟨l, List.mem_cons_of_mem _ hl, hlt⟩

theorem false_of_neg_true {σ : Nat → Bool} {l : Lit} (h : (σ (neg l).1 == (neg l).2) = true) :
    (σ l.1 == l.2) = false := by
  obtain ⟨v, b⟩ := l
  simp only [neg] at h ⊢
  cases hv : σ v <;> cases b <;> simp_all

theorem neg_true_of_false {σ : Nat → Bool} {l : Lit} (h : (σ l.1 == l.2) = false) :
    (σ (neg l).1 == (neg l).2) = true := by
  obtain ⟨v, b⟩ := l
  simp only [neg] at h ⊢
  cases hv : σ v <;> cases b <;> simp_all

theorem rupLoop_sound {σ : Nat → Bool} {db : Trie} (hdb : Models σ db) :
    ∀ (hs : List Nat) (P : List Lit), (∀ l ∈ P, (σ l.1 == l.2) = true) → rupLoop db P hs = true → False
  | [], P, _, h => by simp [rupLoop] at h
  | h0 :: hs, P, hP, h => by
    unfold rupLoop at h
    cases hd : db.find h0 with
    | none => rw [hd] at h; simp at h
    | some d =>
      rw [hd] at h
      dsimp only at h
      obtain ⟨l', hl'd, hl't⟩ := exists_true_lit (hdb _ _ hd)
      have hin : l' ∈ unfalsified P d := by
        rcases mem_unfalsified P hl'd with hneg | hin
        · have h1 := false_of_neg_true (hP _ (memB_mem hneg))
          rw [h1] at hl't
          exact absurd hl't (by simp)
        · exact hin
      cases hu : unfalsified P d with
      | nil => rw [hu] at hin; simp at hin
      | cons l rest =>
        cases rest with
        | nil =>
          rw [hu] at h hin
          have hl : l' = l := by simpa using hin
          subst hl
          refine rupLoop_sound hdb hs (l' :: P) ?_ h
          intro x hx
          rcases List.mem_cons.1 hx with rfl | hx
          · exact hl't
          · exact hP x hx
        | cons l2 rest2 => rw [hu] at h; simp at h

theorem all_false_of_clause_false {σ : Nat → Bool} :
    ∀ {c : Clause}, clauseTrue σ c = false → ∀ l ∈ c, (σ l.1 == l.2) = false
  | [], _, l, hl => by simp at hl
  | x :: c, h, l, hl => by
    simp only [clauseTrue, Bool.or_eq_false_iff] at h
    rcases List.mem_cons.1 hl with rfl | hl
    · exact h.1
    · exact all_false_of_clause_false h.2 l hl

theorem rup_sound {σ : Nat → Bool} {db : Trie} (hdb : Models σ db) {c : Clause}
    {hints : List Nat} (h : rupLoop db (c.map neg) hints = true) : clauseTrue σ c = true := by
  cases hc : clauseTrue σ c
  · exfalso
    refine rupLoop_sound hdb hints (c.map neg) ?_ h
    intro l hl
    obtain ⟨l0, hl0, rfl⟩ := List.mem_map.1 hl
    exact neg_true_of_false (all_false_of_clause_false hc l0 hl0)
  · rfl

theorem run_sound {σ : Nat → Bool} : ∀ {db : Trie} {acts : List LRAT.IntAction},
    Models σ db → run db acts = true → False
  | _, [], _, h => by simp [run] at h
  | db, .addEmpty _ hints :: _, hdb, h => by
    simp only [run] at h
    exact rupLoop_sound hdb _ [] (by simp) h
  | db, .addRup id c hints :: rest, hdb, h => by
    simp only [run] at h
    split at h
    · rename_i hr
      have hc := rup_sound hdb hr
      exact run_sound (σ := σ) (models_set hdb id hc) h
    · simp at h
  | _, .addRat .. :: _, _, h => by simp [run] at h
  | db, .del ids :: rest, hdb, h => by
    simp only [run] at h
    exact run_sound (σ := σ) (models_delAll _ hdb) h

theorem models_build {σ : Nat → Bool} : ∀ {t : Trie} (ps : List (Nat × Clause)),
    Models σ t → (∀ p ∈ ps, clauseTrue σ p.2 = true) → Models σ (t.build ps)
  | _, [], ht, _ => ht
  | t, (i, c) :: rest, ht, h => by
    simp only [Trie.build]
    exact models_build rest (models_set ht i (h _ List.mem_cons_self))
      (fun p hp => h p (List.mem_cons_of_mem _ hp))

theorem number_true {σ : Nat → Bool} : ∀ (cs : List Clause) (i : Nat),
    (∀ c ∈ cs, clauseTrue σ c = true) → ∀ p ∈ number i cs, clauseTrue σ p.2 = true
  | [], _, _ => by intro p hp; simp [number] at hp
  | c :: cs, i, h => by
    intro p hp
    simp only [number] at hp
    rcases List.mem_cons.1 hp with rfl | hp
    · exact h c List.mem_cons_self
    · exact number_true cs (i + 1) (fun c' hc' => h c' (List.mem_cons_of_mem _ hc')) p hp

theorem check_sound (cnf : CNF Nat) (proof : Array LRAT.IntAction) (h : check cnf proof = true) :
    cnf.Unsat := by
  intro σ
  cases he : cnf.eval σ
  · rfl
  · exfalso
    refine run_sound (σ := σ) (models_build (σ := σ) _ (by intro k c hk; simp [Trie.find] at hk)
      (number_true (σ := σ) cnf.clauses.toList 1 ?_)) h
    intro c hc
    rw [clauseTrue_eq]
    have hall : cnf.clauses.toList.all (fun c => CNF.Clause.eval σ c) = true := by
      first
        | (rw [Array.all_toList]; exact he)
        | (simpa [CNF.eval] using he)
    exact List.all_eq_true.1 hall c hc

/-- The check the kernel runs for `bv_decide_kernel`: this checker on the CNF of the bit-blasted expression. -/
def verifyActions (bv : BVLogicalExpr) (p : Array LRAT.IntAction) : Bool :=
  check (AIG.toCNF bv.bitblast.relabelNat) p

theorem unsat_of_verifyActions (bv : BVLogicalExpr) (p : Array LRAT.IntAction)
    (h : verifyActions bv p = true) : bv.Unsat := by
  apply BVLogicalExpr.unsat_of_bitblast
  rw [← AIG.Entrypoint.relabelNat_unsat_iff]
  rw [← AIG.toCNF_equisat]
  exact check_sound _ p h

end Santa.Lrat
