/-
SANTA definitions, part 5b: SWAR lanes. A word of L lanes of k bits each, for every k and L.

santa swar (santa/swar.py) proves its lane programs with two lemmas it states in prose and checks lane by lane:
`lane_exact` (if no term carries or borrows out of a lane, for any lane value, the word computation is the lane
computation in every lane at once) and `lane_validator` (the lowest bad lane). This file proves the first for
every lane width k and lane count L, over santa's term language (`(x & m) + c`, `x - c`, `x`, a constant, OR-ed,
optionally negated), so an instance is this theorem plus one finite check over the 2^k lane values (`decide`).

A word is its lanes, little-endian: `pack k [x0, x1, ...] = x0 + 2^k x1 + ...`. With every lane below 2^k, AND,
OR and XOR of words are lane-wise; addition is lane-wise when no lane sum reaches 2^k, subtraction when no lane
borrows. Built on the core library's `Nat.testBit_two_pow_mul_add`. AI-assisted (Claude), human review required.
-/
namespace Santa.Lanes

/-- The word whose lanes (k bits each, lowest first) are the list. -/
def pack (k : Nat) : List Nat → Nat
  | [] => 0
  | x :: xs => 2 ^ k * pack k xs + x

/-- Every lane fits in k bits. -/
def Fits (k : Nat) (xs : List Nat) : Prop := ∀ x ∈ xs, x < 2 ^ k

theorem fits_cons {k x : Nat} {xs : List Nat} : Fits k (x :: xs) ↔ x < 2 ^ k ∧ Fits k xs := by
  simp [Fits]

theorem pack_lt {k : Nat} : ∀ {xs : List Nat}, Fits k xs → pack k xs < 2 ^ (k * xs.length)
  | [], _ => by simp [pack]
  | x :: xs, h => by
    have ⟨hx, hs⟩ := fits_cons.mp h
    have ih := pack_lt hs
    simp only [pack, List.length_cons, Nat.mul_succ, Nat.pow_add]
    have : 2 ^ k * pack k xs + x < 2 ^ k * (pack k xs + 1) := by rw [Nat.mul_succ]; omega
    calc 2 ^ k * pack k xs + x < 2 ^ k * (pack k xs + 1) := this
      _ ≤ 2 ^ k * 2 ^ (k * xs.length) := Nat.mul_le_mul_left _ ih
      _ = 2 ^ (k * xs.length) * 2 ^ k := Nat.mul_comm _ _

/-- Bit j of a word: bit (j mod k) of lane (j / k), read through the lanes. -/
theorem testBit_pack {k : Nat} (hk : 0 < k) : ∀ {xs : List Nat}, Fits k xs → ∀ i f, f < k →
    (pack k xs).testBit (k * i + f) = (xs.getD i 0).testBit f
  | [], _, i, f, _ => by simp [pack]
  | x :: xs, h, i, f, hf => by
    have ⟨hx, hs⟩ := fits_cons.mp h
    simp only [pack]
    rw [Nat.testBit_two_pow_mul_add _ hx]
    cases i with
    | zero => simp [hf]
    | succ i =>
      have : ¬ (k * (i + 1) + f < k) := by rw [Nat.mul_succ]; omega
      simp only [this, if_false, List.getD_cons_succ]
      have e : k * (i + 1) + f - k = k * i + f := by rw [Nat.mul_succ]; omega
      rw [e]
      exact testBit_pack hk hs i f hf

/-! ## Bitwise operations are lane-wise -/

/-- Two words' bits, lane by lane: equal words if equal lanes (the extensionality step for every lemma below). -/
theorem pack_bitwise {k : Nat} (op : Nat → Nat → Nat) (bop : Bool → Bool → Bool)
    (hop : ∀ a b j, (op a b).testBit j = bop (a.testBit j) (b.testBit j)) (hff : bop false false = false) :
    ∀ {xs ys : List Nat}, xs.length = ys.length → Fits k xs → Fits k ys →
      pack k (List.zipWith op xs ys) = op (pack k xs) (pack k ys)
  | [], [], _, _, _ => by
    apply Nat.eq_of_testBit_eq; intro j; simp [pack, hop, Nat.zero_testBit, hff]
  | x :: xs, y :: ys, hl, hx, hy => by
    have ⟨hx0, hxs⟩ := fits_cons.mp hx
    have ⟨hy0, hys⟩ := fits_cons.mp hy
    have ih := pack_bitwise op bop hop hff (Nat.succ.inj hl) hxs hys
    have hxy : op x y < 2 ^ k := by
      apply Nat.lt_pow_two_of_testBit
      intro j hj
      rw [hop, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx0 (Nat.pow_le_pow_right (by decide) hj)),
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hy0 (Nat.pow_le_pow_right (by decide) hj)), hff]
    apply Nat.eq_of_testBit_eq; intro j
    simp only [List.zipWith_cons_cons, pack]
    rw [Nat.testBit_two_pow_mul_add _ hxy, hop (2 ^ k * pack k xs + x), Nat.testBit_two_pow_mul_add _ hx0,
      Nat.testBit_two_pow_mul_add _ hy0]
    by_cases hj : j < k
    · simp [hj, hop]
    · simp only [hj, if_false]; rw [ih, hop]

theorem pack_and {k : Nat} {xs ys : List Nat} (hl : xs.length = ys.length) (hx : Fits k xs) (hy : Fits k ys) :
    pack k (List.zipWith (· &&& ·) xs ys) = pack k xs &&& pack k ys :=
  pack_bitwise _ (· && ·) (fun a b j => Nat.testBit_and a b j) rfl hl hx hy

theorem pack_or {k : Nat} {xs ys : List Nat} (hl : xs.length = ys.length) (hx : Fits k xs) (hy : Fits k ys) :
    pack k (List.zipWith (· ||| ·) xs ys) = pack k xs ||| pack k ys :=
  pack_bitwise _ (· || ·) (fun a b j => Nat.testBit_or a b j) rfl hl hx hy

theorem pack_xor {k : Nat} {xs ys : List Nat} (hl : xs.length = ys.length) (hx : Fits k xs) (hy : Fits k ys) :
    pack k (List.zipWith (· ^^^ ·) xs ys) = pack k xs ^^^ pack k ys :=
  pack_bitwise _ (· ^^ ·) (fun a b j => Nat.testBit_xor a b j) rfl hl hx hy

/-! ## Addition and subtraction are lane-wise without carries and borrows -/

theorem pack_add {k : Nat} : ∀ {xs ys : List Nat}, xs.length = ys.length →
    pack k (List.zipWith (· + ·) xs ys) = pack k xs + pack k ys
  | [], [], _ => by simp [pack]
  | x :: xs, y :: ys, hl => by
    simp only [List.zipWith_cons_cons, pack]
    rw [pack_add (Nat.succ.inj hl), Nat.mul_add]; omega

theorem zipWith_sub_add : ∀ {xs ys : List Nat}, xs.length = ys.length → (∀ p ∈ List.zip xs ys, p.2 ≤ p.1) →
    List.zipWith (· + ·) (List.zipWith (· - ·) xs ys) ys = xs
  | [], [], _, _ => rfl
  | x :: xs, y :: ys, hl, hle => by
    have hy : y ≤ x := hle (x, y) (by simp)
    simp only [List.zipWith_cons_cons, Nat.sub_add_cancel hy]
    rw [zipWith_sub_add (Nat.succ.inj hl) (fun p hp => hle p (by simp [hp]))]

theorem pack_sub {k : Nat} {xs ys : List Nat} (hl : xs.length = ys.length) (hle : ∀ p ∈ List.zip xs ys, p.2 ≤ p.1) :
    pack k (List.zipWith (· - ·) xs ys) = pack k xs - pack k ys := by
  have hsum : pack k xs = pack k (List.zipWith (· - ·) xs ys) + pack k ys := by
    conv => lhs; rw [← zipWith_sub_add hl hle]
    exact pack_add (by simp [hl])
  omega


/-! ## Lists of lanes: the small facts the theorems need -/

theorem fits_replicate {k c : Nat} (hc : c < 2 ^ k) (L : Nat) : Fits k (List.replicate L c) := by
  intro x hx; rw [List.eq_of_mem_replicate hx]; exact hc

theorem fits_map {k : Nat} {g : Nat → Nat} {xs : List Nat} (h : ∀ x ∈ xs, g x < 2 ^ k) : Fits k (xs.map g) := by
  intro y hy; obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy; exact h x hx

theorem zipWith_replicate (f : Nat → Nat → Nat) (c : Nat) : ∀ xs : List Nat,
    List.zipWith f xs (List.replicate xs.length c) = xs.map (f · c)
  | [] => rfl
  | x :: xs => by simp [List.replicate_succ, zipWith_replicate f c xs]

theorem zipWith_replicate' (f : Nat → Nat → Nat) (c : Nat) {xs : List Nat} {n : Nat} (h : xs.length = n) :
    List.zipWith f xs (List.replicate n c) = xs.map (f · c) := by
  subst h; exact zipWith_replicate f c xs

theorem zipWith_map_map (f : Nat → Nat → Nat) (g h : Nat → Nat) : ∀ xs : List Nat,
    List.zipWith f (xs.map g) (xs.map h) = xs.map (fun x => f (g x) (h x))
  | [] => rfl
  | x :: xs => by simp [zipWith_map_map f g h xs]

theorem zip_replicate_le {c : Nat} : ∀ {xs : List Nat}, (∀ x ∈ xs, c ≤ x) →
    ∀ p ∈ List.zip xs (List.replicate xs.length c), p.2 ≤ p.1
  | [], _, p, hp => by simp at hp
  | x :: xs, h, p, hp => by
    simp only [List.length_cons, List.replicate_succ, List.zip_cons_cons, List.mem_cons] at hp
    rcases hp with rfl | hp
    · exact h x (by simp)
    · exact zip_replicate_le (fun y hy => h y (by simp [hy])) p hp

theorem pack_zeros {k : Nat} : ∀ L, pack k (List.replicate L 0) = 0
  | 0 => rfl
  | L + 1 => by simp [List.replicate_succ, pack, pack_zeros L]

theorem getD_map_lt (g : Nat → Nat) : ∀ (xs : List Nat) (i : Nat), i < xs.length →
    (xs.map g).getD i 0 = g (xs.getD i 0)
  | [], _, h => absurd h (Nat.not_lt_zero _)
  | x :: xs, 0, _ => rfl
  | x :: xs, i + 1, h => by simp only [List.map_cons, List.getD_cons_succ]; exact getD_map_lt g xs i (by simpa using h)

theorem getD_mem : ∀ (xs : List Nat) (i : Nat), i < xs.length → xs.getD i 0 ∈ xs
  | [], _, h => absurd h (Nat.not_lt_zero _)
  | x :: xs, 0, _ => by simp
  | x :: xs, i + 1, h => by
    simp only [List.getD_cons_succ]; exact List.mem_cons_of_mem _ (getD_mem xs i (by simpa using h))

theorem or_lt {k a b : Nat} (ha : a < 2 ^ k) (hb : b < 2 ^ k) : a ||| b < 2 ^ k := by
  apply Nat.lt_pow_two_of_testBit; intro j hj
  rw [Nat.testBit_or, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le ha (Nat.pow_le_pow_right (by decide) hj)),
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hb (Nat.pow_le_pow_right (by decide) hj))]; rfl

theorem xor_lt {k a b : Nat} (ha : a < 2 ^ k) (hb : b < 2 ^ k) : a ^^^ b < 2 ^ k := by
  apply Nat.lt_pow_two_of_testBit; intro j hj
  rw [Nat.testBit_xor, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le ha (Nat.pow_le_pow_right (by decide) hj)),
    Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hb (Nat.pow_le_pow_right (by decide) hj))]; rfl

/-! ## santa's lane terms -/

/-- One term of a lane program: `(x & m) + c`, `x - c`, `x`, or the constant `c` (santa/swar.py `_term`). -/
inductive Term where
  | addm (m c : Nat)
  | sub (c : Nat)
  | id
  | const (c : Nat)

/-- The term on one lane value. -/
def Term.lane : Term → Nat → Nat
  | .addm m c, x => (x &&& m) + c
  | .sub c, x => x - c
  | .id, x => x
  | .const c, _ => c

/-- The term stays in its lane on this value: no carry out of an add, no borrow in a subtraction. -/
def Term.ok (k : Nat) : Term → Nat → Bool
  | .addm m c, x => decide (m < 2 ^ k) && decide ((x &&& m) + c < 2 ^ k)
  | .sub c, x => decide (c ≤ x) && decide (x < 2 ^ k)
  | .id, x => decide (x < 2 ^ k)
  | .const c, _ => decide (c < 2 ^ k)

/-- A constant word: c in each of L lanes. -/
def rep (k L c : Nat) : Nat := pack k (List.replicate L c)

/-- The term on a whole word of L lanes, as the C code computes it (word-wide add, subtract, AND). -/
def Term.word (k L : Nat) : Term → Nat → Nat
  | .addm m c, X => (X &&& rep k L m) + rep k L c
  | .sub c, X => X - rep k L c
  | .id, X => X
  | .const c, _ => rep k L c

theorem Term.lane_lt {k : Nat} {t : Term} {x : Nat} (h : t.ok k x = true) : t.lane x < 2 ^ k := by
  cases t <;> simp_all [Term.ok, Term.lane] <;> omega

/-- **The lane lemma for one term**: on a word whose every lane stays in its lane, the word term is the lane term in
every lane. -/
theorem Term.word_pack {k : Nat} (t : Term) {xs : List Nat} (hf : Fits k xs) (hok : ∀ x ∈ xs, t.ok k x = true) :
    t.word k xs.length (pack k xs) = pack k (xs.map t.lane) := by
  cases t with
  | addm m c =>
    have hm : m < 2 ^ k ∨ xs = [] := by
      cases xs with
      | nil => exact Or.inr rfl
      | cons x _ => have := hok x (by simp); simp [Term.ok] at this; exact Or.inl this.1
    rcases hm with hm | rfl
    · simp only [Term.word, rep]
      rw [← pack_and (by simp) hf (fits_replicate hm _), zipWith_replicate,
        ← pack_add (by simp), zipWith_replicate' _ _ (by simp), List.map_map]
      rfl
    · simp [Term.word, rep, pack]
  | sub c =>
    simp only [Term.word, rep]
    have hle : ∀ x ∈ xs, c ≤ x := fun x hx => by have := hok x hx; simp [Term.ok] at this; exact this.1
    rw [← pack_sub (by simp) (zip_replicate_le hle), zipWith_replicate]
    rfl
  | id =>
    have e : Term.id.lane = fun x => x := by funext x; rfl
    simp [Term.word, e]
  | const c =>
    simp only [Term.word, rep]
    congr 1
    induction xs with
    | nil => rfl
    | cons x xs ih => simp [List.replicate_succ, Term.lane, ih (fun y hy => hf y (by simp [hy]))
        (fun y hy => hok y (by simp [hy]))]

/-- A lane program: the OR of its terms, then optionally every bit flipped (santa/swar.py `lane_exact`). -/
structure Prog where
  terms : List Term
  negate : Bool

def Prog.laneOr (ts : List Term) (x : Nat) : Nat := ts.foldr (fun t acc => t.lane x ||| acc) 0
def Prog.wordOr (k L : Nat) (ts : List Term) (X : Nat) : Nat := ts.foldr (fun t acc => t.word k L X ||| acc) 0

def Prog.lane (k : Nat) (p : Prog) (x : Nat) : Nat :=
  if p.negate then Prog.laneOr p.terms x ^^^ (2 ^ k - 1) else Prog.laneOr p.terms x
def Prog.word (k L : Nat) (p : Prog) (X : Nat) : Nat :=
  if p.negate then Prog.wordOr k L p.terms X ^^^ rep k L (2 ^ k - 1) else Prog.wordOr k L p.terms X

theorem laneOr_lt {k : Nat} : ∀ {ts : List Term} {x : Nat}, (∀ t ∈ ts, t.ok k x = true) → Prog.laneOr ts x < 2 ^ k
  | [], _, _ => Nat.two_pow_pos k
  | t :: ts, x, h => or_lt (Term.lane_lt (h t (by simp))) (laneOr_lt (fun u hu => h u (by simp [hu])))

theorem wordOr_pack {k : Nat} : ∀ (ts : List Term) {xs : List Nat}, Fits k xs → (∀ t ∈ ts, ∀ x ∈ xs, t.ok k x = true) →
    Prog.wordOr k xs.length ts (pack k xs) = pack k (xs.map (Prog.laneOr ts))
  | [], xs, _, _ => by
    have e : Prog.laneOr [] = fun _ => 0 := by funext x; rfl
    simp only [Prog.wordOr, List.foldr_nil, e]
    rw [show xs.map (fun _ => 0) = List.replicate xs.length 0 from by
      induction xs with
      | nil => rfl
      | cons x xs ih => simp [List.replicate_succ, ih (fun y hy => by simp_all [Fits])], pack_zeros]
  | t :: ts, xs, hf, hok => by
    have ht : ∀ x ∈ xs, t.ok k x = true := hok t (by simp)
    have hts : ∀ u ∈ ts, ∀ x ∈ xs, u.ok k x = true := fun u hu => hok u (by simp [hu])
    have e := wordOr_pack ts hf hts
    simp only [Prog.wordOr, List.foldr_cons] at e ⊢
    rw [e, Term.word_pack t hf ht,
      ← pack_or (by simp) (fits_map fun x hx => Term.lane_lt (ht x hx))
        (fits_map fun x hx => laneOr_lt fun u hu => hts u hu x hx),
      zipWith_map_map]
    rfl

theorem Prog.word_pack {k : Nat} (p : Prog) {xs : List Nat} (hf : Fits k xs)
    (hok : ∀ t ∈ p.terms, ∀ x ∈ xs, t.ok k x = true) :
    p.word k xs.length (pack k xs) = pack k (xs.map (p.lane k)) := by
  unfold Prog.word Prog.lane
  cases hneg : p.negate
  · simp only [Bool.false_eq_true, if_false]; exact wordOr_pack p.terms hf hok
  · simp only [if_true]
    have hm : 2 ^ k - 1 < 2 ^ k := Nat.sub_lt (Nat.two_pow_pos k) (by decide)
    rw [wordOr_pack p.terms hf hok, rep, ← pack_xor (by simp)
      (fits_map fun x hx => laneOr_lt fun u hu => hok u hu x hx) (fits_replicate hm _),
      zipWith_replicate' _ _ (by simp), List.map_map]
    rfl

theorem Prog.lane_lt {k : Nat} {p : Prog} {x : Nat} (h : ∀ t ∈ p.terms, t.ok k x = true) : p.lane k x < 2 ^ k := by
  unfold Prog.lane
  split
  · exact xor_lt (laneOr_lt h) (Nat.sub_lt (Nat.two_pow_pos k) (by decide))
  · exact laneOr_lt h

/-! ## The theorem: a finite check over one lane decides every word -/

/-- `g` on lo, lo + 1, ..., lo + 2^d - 1, as two halves of half the size: no list is built, and the recursion is
d deep, so Lean's kernel checks 2^16 values in bounded memory (`decide +kernel`). -/
def allPow (g : Nat → Bool) : Nat → Nat → Bool
  | lo, 0 => g lo
  | lo, d + 1 => allPow g lo d && allPow g (lo + 2 ^ d) d

theorem allPow_sound (g : Nat → Bool) : ∀ d lo, allPow g lo d = true → ∀ x, lo ≤ x → x < lo + 2 ^ d → g x = true
  | 0, lo, h, x, h1, h2 => by simp only [allPow] at h; simp at h2; rw [show x = lo by omega]; exact h
  | d + 1, lo, h, x, h1, h2 => by
    simp only [allPow, Bool.and_eq_true] at h
    rw [Nat.pow_succ] at h2
    by_cases hx : x < lo + 2 ^ d
    · exact allPow_sound g d lo h.1 x h1 hx
    · exact allPow_sound g d (lo + 2 ^ d) h.2 x (by omega) (by omega)

/-- santa swar's check, as a program: every lane value x < 2^k keeps every term in its lane, and the flag bit f of
the lane result is `P x`. -/
def check (k : Nat) (p : Prog) (f : Nat) (P : Nat → Bool) : Bool :=
  allPow (fun x => p.terms.all (fun t => t.ok k x) && ((p.lane k x).testBit f == P x)) 0 k

/-- What a lane program must satisfy on every lane value: every term stays in its lane, and the flag is P. -/
def LaneFacts (k : Nat) (p : Prog) (f : Nat) (P : Nat → Bool) : Prop :=
  ∀ x, x < 2 ^ k → (∀ t ∈ p.terms, t.ok k x = true) ∧ (p.lane k x).testBit f = P x

/-- The finite check proves the lane facts (for small k: `decide +kernel` evaluates it). -/
theorem check_facts {k f : Nat} {p : Prog} {P : Nat → Bool} (hc : check k p f P = true) : LaneFacts k p f P := by
  intro x hx'
  have := allPow_sound _ k 0 hc x (Nat.zero_le _) (by simpa using hx')
  simp only [Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at this
  exact this

/-- **lane_exact**, for every lane width and lane count: if every lane value satisfies the lane facts, then on every
word of L lanes the flag bit of lane i of the word computation is `P` of lane i. -/
theorem lane_exact_of {k f : Nat} (hk : 0 < k) (hf : f < k) {p : Prog} {P : Nat → Bool} (hall : LaneFacts k p f P)
    {xs : List Nat} (hx : Fits k xs) (i : Nat) (hi : i < xs.length) :
    (p.word k xs.length (pack k xs)).testBit (k * i + f) = P (xs.getD i 0) := by
  have hok : ∀ t ∈ p.terms, ∀ x ∈ xs, t.ok k x = true := fun t ht x hxs => (hall x (hx x hxs)).1 t ht
  rw [p.word_pack hx hok, testBit_pack hk (fits_map fun x hxs => Prog.lane_lt (hall x (hx x hxs)).1) i f hf,
    getD_map_lt _ xs i hi]
  exact (hall _ (hx _ (getD_mem xs i hi))).2

theorem lane_exact {k f : Nat} (hk : 0 < k) (hf : f < k) {p : Prog} {P : Nat → Bool} (hc : check k p f P = true)
    {xs : List Nat} (hx : Fits k xs) (i : Nat) (hi : i < xs.length) :
    (p.word k xs.length (pack k xs)).testBit (k * i + f) = P (xs.getD i 0) :=
  lane_exact_of hk hf (check_facts hc) hx i hi

/-! ## Any word is the packing of its lanes -/

/-- The L lanes of k bits of X, lowest first. -/
def unpack (k : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | L + 1, X => X % 2 ^ k :: unpack k L (X / 2 ^ k)

theorem unpack_length (k : Nat) : ∀ L X, (unpack k L X).length = L
  | 0, _ => rfl
  | L + 1, X => by simp [unpack, unpack_length k L]

theorem unpack_fits (k : Nat) : ∀ L X, Fits k (unpack k L X)
  | 0, _ => by simp [unpack, Fits]
  | L + 1, X => fits_cons.mpr ⟨Nat.mod_lt _ (Nat.two_pow_pos k), unpack_fits k L _⟩

theorem pack_unpack (k : Nat) : ∀ L X, X < 2 ^ (k * L) → pack k (unpack k L X) = X
  | 0, X, h => by simp [unpack, pack] at *; omega
  | L + 1, X, h => by
    have hq : X / 2 ^ k < 2 ^ (k * L) := by
      rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos k), ← Nat.pow_add,
        show k * L + k = k * (L + 1) by rw [Nat.mul_succ]]; exact h
    simp only [unpack, pack, pack_unpack k L _ hq]
    exact Nat.div_add_mod X (2 ^ k)

theorem unpack_getD (k : Nat) : ∀ L X i, i < L → (unpack k L X).getD i 0 = X / 2 ^ (k * i) % 2 ^ k
  | 0, _, _, h => absurd h (Nat.not_lt_zero _)
  | L + 1, X, 0, _ => by simp [unpack]
  | L + 1, X, i + 1, h => by
    simp only [unpack, List.getD_cons_succ]
    rw [unpack_getD k L _ i (by omega), Nat.div_div_eq_div_mul, ← Nat.pow_add, Nat.mul_succ, Nat.add_comm (k * i)]

/-- lane_exact on a machine word: any X below 2^(kL), lane i read as X / 2^(ki) mod 2^k. -/
theorem lane_exact_word {k f L : Nat} (hk : 0 < k) (hf : f < k) {p : Prog} {P : Nat → Bool}
    (hall : LaneFacts k p f P) {X : Nat} (hX : X < 2 ^ (k * L)) (i : Nat) (hi : i < L) :
    (p.word k L X).testBit (k * i + f) = P (X / 2 ^ (k * i) % 2 ^ k) := by
  have h := lane_exact_of hk hf hall (unpack_fits k L X) i (by rw [unpack_length]; exact hi)
  rw [unpack_length, pack_unpack k L X hX, unpack_getD k L X i hi] at h
  exact h



end Santa.Lanes
