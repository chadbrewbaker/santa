/-
SANTA: an LRAT checker on bit masks, checked in segments, for larger proofs.
AI-assisted (Claude), human review required.

`Santa.Lrat` runs a whole proof inside one `decide +kernel`, and the kernel keeps what it computes until that
declaration is done: about 14 MB a proof step (1,457 clauses + 879 steps: 3.8 GB; 3,095 + 2,358, a `santa nogo`
refutation, did not fit in 8 GB). Here

* a clause is two numbers, the masks of its positive and of its negative variables, and the assignment under
  propagation is two more (variables set true, variables set false), so one propagation step is a few `&&&`,
  `|||`, `^^^` and `log2` on numerals;
* a proof is checked in segments, each its own theorem: from a checkpoint (the clauses, by id, that later steps
  still use) the segment's steps are valid and reach the next checkpoint. The kernel's memory is released between
  declarations (two 100-step theorems peak where one does), and Lean checks the segments in parallel.

Checkpoints and the CNF are lists of (id, packed clause), packed as in `Santa.LratPack` and compared as numbers.

Each segment's trie holds only the clauses its own hints use (U, taken from the checkpoint S by `sub`); the rest of
S passes the segment as a list, and the next checkpoint is checked against S ++ N (N: the clauses the segment derived
that later steps use) by `sub` again, a merge of sorted numbers with no decoding. A 3,000-clause trie costs the
kernel 7 s and 0.9 GB to build and query, so big checkpoints stay out of it.

Soundness: `sub_sound`, `seg_sound`, `holds_append` and `last_sound` carry "σ satisfies every clause of the
checkpoint" along the chain, from `start` (σ satisfies the CNF) to `False`; so a chain of `true` checks proves
`cnf.Unsat`.
-/
import Santa.LratPack

namespace Santa.LratBits

open Std.Sat Std.Tactic.BVDecide
open Santa.Lrat (Lit Clause ofInt clauseTrue clauseTrue_eq)

/-! ## The checker -/

/-- a clause as masks: bit v of `p` for the literal (v, true), of `n` for (v, false) -/
structure Masks where
  p : Nat
  n : Nat
deriving DecidableEq

def masks : Clause → Masks
  | [] => ⟨0, 0⟩
  | (v, b) :: c => if b then ⟨(masks c).p ||| 2 ^ v, (masks c).n⟩ else ⟨(masks c).p, (masks c).n ||| 2 ^ v⟩

/-- the radix trie of `Santa.Lrat.Trie` (key 1 the root, 2k left, 2k + 1 right), holding masks -/
inductive Trie where
  | leaf : Trie
  | node : Option Masks → Trie → Trie → Trie

def Trie.find : Trie → Nat → Option Masks
  | .leaf, _ => none
  | .node v l r, k => if k ≤ 1 then v else if k % 2 = 0 then l.find (k / 2) else r.find (k / 2)

def Trie.parts : Trie → Option Masks × Trie × Trie
  | .leaf => (none, .leaf, .leaf)
  | .node v l r => (v, l, r)

/-- set key k; fuel bounds its bit length (64 covers ids below 2^64) -/
def Trie.set : Nat → Trie → Nat → Option Masks → Trie
  | 0, t, _, _ => t
  | fuel + 1, t, k, v =>
    if k ≤ 1 then .node v t.parts.2.1 t.parts.2.2
    else if k % 2 = 0 then .node t.parts.1 (Trie.set fuel t.parts.2.1 (k / 2) v) t.parts.2.2
    else .node t.parts.1 t.parts.2.1 (Trie.set fuel t.parts.2.2 (k / 2) v)

def Trie.delAll : Trie → List Nat → Trie
  | t, [] => t
  | t, i :: is => Trie.delAll (t.set 64 i none) is

/-- the literals of a hint clause not falsified by (T true, F false): p without F, n without T -/
def drop (a f : Nat) : Nat := a ^^^ (a &&& f)

/-- unit propagation along the hints from the assignment (T true, F false); `true` at a conflict -/
def rupLoop (db : Trie) : Nat → Nat → List Nat → Bool
  | _, _, [] => false
  | T, F, h :: hs =>
    match db.find h with
    | none => false
    | some d =>
      if drop d.p F = 0 then
        if drop d.n T = 0 then true
        else if drop d.n T = 2 ^ Nat.log2 (drop d.n T) then rupLoop db T (F ||| drop d.n T) hs else false
      else if drop d.n T = 0 then
        if drop d.p F = 2 ^ Nat.log2 (drop d.p F) then rupLoop db (T ||| drop d.p F) F hs else false
      else false

/-- run the steps, returning the clause database at the end; `none` if a step fails or is not RUP -/
def runTo (db : Trie) : List LRAT.IntAction → Option Trie
  | [] => some db
  | .addRup id c hints :: rest =>
    -- assume every literal of c false: its negative variables true, its positive ones false
    if rupLoop db (masks (c.toList.map ofInt)).n (masks (c.toList.map ofInt)).p hints.toList then
      runTo (db.set 64 id (some (masks (c.toList.map ofInt)))) rest
    else none
  | .del ids :: rest => runTo (db.delAll ids.toList) rest
  | _ :: _ => none

/-- the last segment: `true` when a step derives the empty clause -/
def run (db : Trie) : List LRAT.IntAction → Bool
  | [] => false
  | .addEmpty _ hints :: _ => rupLoop db 0 0 hints.toList
  | .addRup id c hints :: rest =>
    if rupLoop db (masks (c.toList.map ofInt)).n (masks (c.toList.map ofInt)).p hints.toList then
      run (db.set 64 id (some (masks (c.toList.map ofInt)))) rest
    else false
  | .addRat .. :: _ => false
  | .del ids :: rest => run (db.delAll ids.toList) rest

/-- a checkpoint's clauses into a trie -/
def build (k fuel : Nat) : Trie → List (Nat × Nat) → Trie
  | t, [] => t
  | t, (i, c) :: rest => build k fuel (t.set 64 i (some (masks (LratPack.clause k fuel c)))) rest

/-- every clause of the checkpoint is in the database, with the same literals -/
def covers (k fuel : Nat) (db : Trie) : List (Nat × Nat) → Bool
  | [] => true
  | (i, c) :: rest => decide (db.find i = some (masks (LratPack.clause k fuel c))) && covers k fuel db rest

def seg (k fuel : Nat) (L : List (Nat × Nat)) (acts : List Nat) (L' : List (Nat × Nat)) : Bool :=
  match runTo (build k fuel .leaf L) (LratPack.proof k fuel acts).toList with
  | none => false
  | some db => covers k fuel db L'

def last (k fuel : Nat) (L : List (Nat × Nat)) (acts : List Nat) : Bool :=
  run (build k fuel .leaf L) (LratPack.proof k fuel acts).toList

/-- every entry of `small` is an entry of `big` (both sorted by id, as Python writes them) -/
def sub : List (Nat × Nat) → List (Nat × Nat) → Bool
  | [], _ => true
  | _ :: _, [] => false
  | (i, c) :: s, (j, d) :: b =>
    if i = j then decide (c = d) && sub s b
    else if j < i then sub ((i, c) :: s) b
    else false

/-- the CNF's packed clauses numbered from 1, as checkpoint entries -/
def number : Nat → List Nat → List (Nat × Nat)
  | _, [] => []
  | i, c :: cs => (i, c) :: number (i + 1) cs

/-! ## Soundness -/

def maskTrue (σ : Nat → Bool) (m : Masks) : Prop :=
  ∃ v, (m.p.testBit v = true ∧ σ v = true) ∨ (m.n.testBit v = true ∧ σ v = false)

theorem masks_p (c : Clause) (v : Nat) : (masks c).p.testBit v = true ↔ (v, true) ∈ c := by
  induction c with
  | nil => simp [masks, Nat.zero_testBit]
  | cons l c ih =>
    obtain ⟨u, b⟩ := l
    cases b
    · simp only [masks, Bool.false_eq_true, if_false, ih, List.mem_cons, Prod.mk.injEq]; simp
    · simp only [masks, if_true, Nat.testBit_or, Nat.testBit_two_pow, Bool.or_eq_true, decide_eq_true_eq, ih,
        List.mem_cons, Prod.mk.injEq, and_true]
      constructor
      · rintro (h | h)
        · exact Or.inr h
        · exact Or.inl h.symm
      · rintro (h | h)
        · exact Or.inr h.symm
        · exact Or.inl h

theorem masks_n (c : Clause) (v : Nat) : (masks c).n.testBit v = true ↔ (v, false) ∈ c := by
  induction c with
  | nil => simp [masks, Nat.zero_testBit]
  | cons l c ih =>
    obtain ⟨u, b⟩ := l
    cases b
    · simp only [masks, Bool.false_eq_true, if_false, Nat.testBit_or, Nat.testBit_two_pow, Bool.or_eq_true,
        decide_eq_true_eq, ih, List.mem_cons, Prod.mk.injEq, and_true]
      constructor
      · rintro (h | h)
        · exact Or.inr h
        · exact Or.inl h.symm
      · rintro (h | h)
        · exact Or.inr h.symm
        · exact Or.inl h
    · simp only [masks, if_true, ih, List.mem_cons, Prod.mk.injEq]; simp

theorem clauseTrue_iff (σ : Nat → Bool) (c : Clause) : clauseTrue σ c = true ↔ ∃ l ∈ c, σ l.1 = l.2 := by
  induction c with
  | nil => simp [clauseTrue]
  | cons l c ih => simp [clauseTrue, ih]

theorem maskTrue_masks {σ : Nat → Bool} {c : Clause} (h : clauseTrue σ c = true) : maskTrue σ (masks c) := by
  obtain ⟨⟨v, b⟩, hl, hv⟩ := (clauseTrue_iff σ c).1 h
  refine ⟨v, ?_⟩
  cases b
  · exact Or.inr ⟨(masks_n c v).2 hl, hv⟩
  · exact Or.inl ⟨(masks_p c v).2 hl, hv⟩

theorem clauseTrue_of_maskTrue {σ : Nat → Bool} {c : Clause} (h : maskTrue σ (masks c)) :
    clauseTrue σ c = true := by
  obtain ⟨v, h | h⟩ := h
  · exact (clauseTrue_iff σ c).2 ⟨(v, true), (masks_p c v).1 h.1, h.2⟩
  · exact (clauseTrue_iff σ c).2 ⟨(v, false), (masks_n c v).1 h.1, h.2⟩

def Models (σ : Nat → Bool) (db : Trie) : Prop := ∀ k m, db.find k = some m → maskTrue σ m

theorem find_parts (t : Trie) (j : Nat) : t.find j =
    if j ≤ 1 then t.parts.1 else if j % 2 = 0 then t.parts.2.1.find (j / 2) else t.parts.2.2.find (j / 2) := by
  cases t with
  | leaf => simp [Trie.find, Trie.parts]
  | node v l r => simp [Trie.find, Trie.parts]

theorem find_set : ∀ (fuel : Nat) (t : Trie) (k : Nat) (v : Option Masks) (j : Nat) (d : Masks),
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

theorem models_set {σ : Nat → Bool} {t : Trie} (ht : Models σ t) (k : Nat) {m : Masks}
    (hm : maskTrue σ m) : Models σ (t.set 64 k (some m)) := by
  intro j d h
  rcases find_set 64 t k (some m) j d h with h | h
  · injection h with h; subst h; exact hm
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

/-- (T, F) agrees with σ: the variables in T are true, those in F false -/
def Agree (σ : Nat → Bool) (T F : Nat) : Prop :=
  (∀ v, T.testBit v = true → σ v = true) ∧ (∀ v, F.testBit v = true → σ v = false)

theorem testBit_drop (a f v : Nat) : (drop a f).testBit v = (a.testBit v && !f.testBit v) := by
  simp only [drop, Nat.testBit_xor, Nat.testBit_and]
  cases a.testBit v <;> cases f.testBit v <;> rfl

theorem bit_of_pow {x v : Nat} (h : x = 2 ^ Nat.log2 x) (hv : x.testBit v = true) : v = Nat.log2 x := by
  rw [h, Nat.testBit_two_pow] at hv
  exact (of_decide_eq_true hv).symm

theorem rupLoop_sound {σ : Nat → Bool} {db : Trie} (hdb : Models σ db) :
    ∀ (hs : List Nat) (T F : Nat), Agree σ T F → rupLoop db T F hs = true → False
  | [], _, _, _, h => by simp [rupLoop] at h
  | h0 :: hs, T, F, hA, h => by
    unfold rupLoop at h
    cases hd : db.find h0 with
    | none => rw [hd] at h; simp at h
    | some d =>
      rw [hd] at h
      dsimp only at h
      obtain ⟨v, hv⟩ := hdb _ _ hd
      -- the literal σ makes true is not falsified by (T, F)
      have key : ((drop d.p F).testBit v = true ∧ σ v = true) ∨ ((drop d.n T).testBit v = true ∧ σ v = false) := by
        rcases hv with ⟨hb, hs'⟩ | ⟨hb, hs'⟩
        · left
          refine ⟨?_, hs'⟩
          rw [testBit_drop, hb]
          cases hF : F.testBit v
          · rfl
          · have := hA.2 v hF; rw [hs'] at this; exact absurd this (by simp)
        · right
          refine ⟨?_, hs'⟩
          rw [testBit_drop, hb]
          cases hT : T.testBit v
          · rfl
          · have := hA.1 v hT; rw [hs'] at this; exact absurd this (by simp)
      by_cases hp : drop d.p F = 0
      · by_cases hn : drop d.n T = 0
        · rcases key with ⟨k, _⟩ | ⟨k, _⟩
          · rw [hp, Nat.zero_testBit] at k; exact absurd k (by simp)
          · rw [hn, Nat.zero_testBit] at k; exact absurd k (by simp)
        · rw [if_pos hp, if_neg hn] at h
          by_cases hpow : drop d.n T = 2 ^ Nat.log2 (drop d.n T)
          · rw [if_pos hpow] at h
            refine rupLoop_sound hdb hs T (F ||| drop d.n T) ⟨hA.1, ?_⟩ h
            intro u hu
            rw [Nat.testBit_or, Bool.or_eq_true] at hu
            rcases hu with hu | hu
            · exact hA.2 u hu
            · rcases key with ⟨k, _⟩ | ⟨k, hσ⟩
              · rw [hp, Nat.zero_testBit] at k; exact absurd k (by simp)
              · rw [bit_of_pow hpow hu, ← bit_of_pow hpow k]; exact hσ
          · rw [if_neg hpow] at h; exact absurd h (by simp)
      · by_cases hn : drop d.n T = 0
        · rw [if_neg hp, if_pos hn] at h
          by_cases hpow : drop d.p F = 2 ^ Nat.log2 (drop d.p F)
          · rw [if_pos hpow] at h
            refine rupLoop_sound hdb hs (T ||| drop d.p F) F ⟨?_, hA.2⟩ h
            intro u hu
            rw [Nat.testBit_or, Bool.or_eq_true] at hu
            rcases hu with hu | hu
            · exact hA.1 u hu
            · rcases key with ⟨k, hσ⟩ | ⟨k, _⟩
              · rw [bit_of_pow hpow hu, ← bit_of_pow hpow k]; exact hσ
              · rw [hn, Nat.zero_testBit] at k; exact absurd k (by simp)
          · rw [if_neg hpow] at h; exact absurd h (by simp)
        · rw [if_neg hp, if_neg hn] at h; exact absurd h (by simp)

/-- a clause none of whose literals σ makes true has all of them falsified by (its n mask, its p mask) -/
theorem agree_of_false {σ : Nat → Bool} {c : Clause} (hc : clauseTrue σ c = false) :
    Agree σ (masks c).n (masks c).p := by
  constructor
  · intro v hv
    have hm := (masks_n c v).1 hv
    cases hs : σ v
    · exfalso
      have : clauseTrue σ c = true := (clauseTrue_iff σ c).2 ⟨(v, false), hm, hs⟩
      rw [hc] at this; exact absurd this (by simp)
    · rfl
  · intro v hv
    have hm := (masks_p c v).1 hv
    cases hs : σ v
    · rfl
    · exfalso
      have : clauseTrue σ c = true := (clauseTrue_iff σ c).2 ⟨(v, true), hm, hs⟩
      rw [hc] at this; exact absurd this (by simp)

theorem rup_sound {σ : Nat → Bool} {db : Trie} (hdb : Models σ db) {c : Clause} {hints : List Nat}
    (h : rupLoop db (masks c).n (masks c).p hints = true) : maskTrue σ (masks c) := by
  cases hc : clauseTrue σ c
  · exact (rupLoop_sound hdb hints _ _ (agree_of_false hc) h).elim
  · exact maskTrue_masks hc

theorem runTo_sound {σ : Nat → Bool} : ∀ {db db' : Trie} {acts : List LRAT.IntAction},
    Models σ db → runTo db acts = some db' → Models σ db'
  | _, _, [], hdb, h => by simp only [runTo, Option.some.injEq] at h; subst h; exact hdb
  | db, _, .addRup id c hints :: rest, hdb, h => by
    simp only [runTo] at h
    split at h
    · rename_i hr
      exact runTo_sound (models_set hdb id (rup_sound hdb hr)) h
    · simp at h
  | _, _, .del ids :: rest, hdb, h => by
    simp only [runTo] at h
    exact runTo_sound (models_delAll _ hdb) h
  | _, _, .addEmpty .. :: _, _, h => by simp [runTo] at h
  | _, _, .addRat .. :: _, _, h => by simp [runTo] at h

theorem run_sound {σ : Nat → Bool} : ∀ {db : Trie} {acts : List LRAT.IntAction},
    Models σ db → run db acts = true → False
  | _, [], _, h => by simp [run] at h
  | db, .addEmpty _ hints :: _, hdb, h => by
    simp only [run] at h
    exact rupLoop_sound hdb _ 0 0 ⟨by simp [Nat.zero_testBit], by simp [Nat.zero_testBit]⟩ h
  | db, .addRup id c hints :: rest, hdb, h => by
    simp only [run] at h
    split at h
    · rename_i hr
      exact run_sound (models_set hdb id (rup_sound hdb hr)) h
    · simp at h
  | _, .addRat .. :: _, _, h => by simp [run] at h
  | db, .del ids :: rest, hdb, h => by
    simp only [run] at h
    exact run_sound (models_delAll _ hdb) h

/-- σ satisfies every clause of a checkpoint -/
def Holds (σ : Nat → Bool) (k fuel : Nat) (L : List (Nat × Nat)) : Prop :=
  ∀ e ∈ L, clauseTrue σ (LratPack.clause k fuel e.2) = true

theorem models_build {σ : Nat → Bool} {k fuel : Nat} : ∀ {t : Trie} (L : List (Nat × Nat)),
    Models σ t → Holds σ k fuel L → Models σ (build k fuel t L)
  | _, [], ht, _ => ht
  | t, (i, c) :: rest, ht, h => by
    simp only [build]
    exact models_build rest (models_set ht i (maskTrue_masks (h _ List.mem_cons_self)))
      (fun e he => h e (List.mem_cons_of_mem _ he))

theorem models_leaf (σ : Nat → Bool) : Models σ .leaf := by
  intro k m h; simp [Trie.find] at h

theorem covers_sound {σ : Nat → Bool} {k fuel : Nat} {db : Trie} (hdb : Models σ db) :
    ∀ (L : List (Nat × Nat)), covers k fuel db L = true → Holds σ k fuel L
  | [], _ => by intro e he; simp at he
  | (i, c) :: rest, h => by
    simp only [covers, Bool.and_eq_true, decide_eq_true_eq] at h
    intro e he
    rcases List.mem_cons.1 he with rfl | he
    · exact clauseTrue_of_maskTrue (hdb _ _ h.1)
    · exact covers_sound hdb rest h.2 e he

theorem seg_sound {σ : Nat → Bool} {k fuel : Nat} {L L' : List (Nat × Nat)} {acts : List Nat}
    (h : seg k fuel L acts L' = true) (hL : Holds σ k fuel L) : Holds σ k fuel L' := by
  unfold seg at h
  split at h
  · simp at h
  · rename_i db hr
    exact covers_sound (runTo_sound (models_build L (models_leaf σ) hL) hr) L' h

theorem last_sound {σ : Nat → Bool} {k fuel : Nat} {L : List (Nat × Nat)} {acts : List Nat}
    (h : last k fuel L acts = true) (hL : Holds σ k fuel L) : False :=
  run_sound (models_build L (models_leaf σ) hL) h

theorem mem_of_sub : ∀ {s b : List (Nat × Nat)}, sub s b = true → ∀ e ∈ s, e ∈ b
  | [], _, _, e, he => by simp at he
  | _ :: _, [], h, _, _ => by simp [sub] at h
  | (i, c) :: s, (j, d) :: b, h, e, he => by
    unfold sub at h
    by_cases hij : i = j
    · simp only [hij, if_true, Bool.and_eq_true, decide_eq_true_eq] at h
      rcases List.mem_cons.1 he with rfl | he
      · rw [hij, h.1]; exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (mem_of_sub h.2 e he)
    · simp only [hij, if_false] at h
      by_cases hji : j < i
      · simp only [hji, if_true] at h
        exact List.mem_cons_of_mem _ (mem_of_sub h e he)
      · simp [hji] at h

theorem sub_sound {σ : Nat → Bool} {k fuel : Nat} {s b : List (Nat × Nat)} (h : sub s b = true)
    (hb : Holds σ k fuel b) : Holds σ k fuel s :=
  fun e he => hb e (mem_of_sub h e he)

theorem holds_append {σ : Nat → Bool} {k fuel : Nat} {S N : List (Nat × Nat)} (hS : Holds σ k fuel S)
    (hN : Holds σ k fuel N) : Holds σ k fuel (S ++ N) := by
  intro e he
  rcases List.mem_append.1 he with he | he
  · exact hS e he
  · exact hN e he

theorem mem_number : ∀ (cs : List Nat) (i : Nat) (e : Nat × Nat), e ∈ number i cs → e.2 ∈ cs
  | [], _, _, he => by simp [number] at he
  | c :: cs, i, e, he => by
    simp only [number] at he
    rcases List.mem_cons.1 he with rfl | he
    · exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (mem_number cs (i + 1) e he)

/-- σ satisfying the CNF satisfies its numbered clauses -/
theorem start {σ : Nat → Bool} {k fuel : Nat} {cs : List Nat} (he : (LratPack.cnf k fuel cs).eval σ = true) :
    Holds σ k fuel (number 1 cs) := by
  intro e hmem
  have hc := mem_number cs 1 e hmem
  rw [clauseTrue_eq]
  have hall : ((cs.map (LratPack.clause k fuel)).toArray.toList).all (fun c => CNF.Clause.eval σ c) = true := by
    first
      | (rw [Array.all_toList]; exact he)
      | (simpa [CNF.eval, LratPack.cnf] using he)
  exact List.all_eq_true.1 hall _ (by simpa using List.mem_map_of_mem hc)

/-! A check: x and ¬x as one segment ending in the empty clause (base 4: clause digits 2 and 1; the step
`addEmpty 3 [1, 2]` is 158). -/
example : (LratPack.cnf 2 8 [2, 1]).Unsat := by
  intro σ
  cases he : (LratPack.cnf 2 8 [2, 1]).eval σ
  · rfl
  · exact (last_sound (show last 2 8 (number 1 [2, 1]) [158] = true by decide +kernel) (start he)).elim

end Santa.LratBits
