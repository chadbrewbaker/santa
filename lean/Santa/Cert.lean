/-!
# Certificates for SANTA's closed-form answers (proposal P4)

General lemmas, proved once, that a `--lean` certificate from `santa pack` or `santa magic` instantiates with
concrete numbers; the side conditions are closed by `decide` (kernel arithmetic on literals).

* `pack_cert`: one multiply extracts a weighted sum of packed fields. Each field `f` (offset `k`, weight `c`,
  bound `D`) comes with its residue `e` and quotient `q`: `M * 2^k = q * 2^(s+t) + c * 2^s + e`. If
  `Σ e_i D_i < 2^s` and `Σ c_i D_i < 2^t`, then for every `d_i ≤ D_i`, bits `s .. s+t-1` of `M * Σ d_i 2^k_i`
  are `Σ c_i d_i`. (The cost zoo's `santa-cert-pack`, `pack_correct`, over `Finset` sums and `Nat.ModEq` with
  Mathlib; here over lists in core Lean, with the quotient explicit.)
* `cycle_bound`: integer potentials on the loop-carried dependence graph bound the latency of every closed walk,
  so the cycle `santa floorgen` reports is the binding recurrence (proposal P5.3).
* `magic_frac`: `m * b = a * 2^s + e` and `x * e < 2^s` give `⌊m x / 2^s⌋ = ⌊a x / b⌋` (the cost zoo's
  `ct-magic-div`, `magic_div`, which is the case `a = 1`). `magic_cert` applies it to every `x ≤ N` from
  `N * e < 2^s`.

AI-assisted (Claude), human review required.
-/

namespace Santa.Cert

/-! ## `santa pack` -/

/-- A packed field: offset `k`, weight `c`, residue `e`, quotient `q`, largest value `D`. -/
structure Field where
  k : Nat
  c : Nat
  e : Nat
  q : Nat
  D : Nat
deriving DecidableEq, Repr

/-- `M * 2^k = q * 2^(s+t) + c * 2^s + e`: the field's residue, as an equation the kernel checks. -/
def Field.ok (M s t : Nat) (f : Field) : Bool := M * 2 ^ f.k == f.q * 2 ^ (s + t) + f.c * 2 ^ s + f.e

/-- The packed word `Σ d_i 2^k_i`, the wanted value `Σ c_i d_i`, and the two error sums, over (field, value). -/
def word : List (Field × Nat) → Nat
  | [] => 0
  | (f, d) :: ps => d * 2 ^ f.k + word ps

def wanted : List (Field × Nat) → Nat
  | [] => 0
  | (f, d) :: ps => f.c * d + wanted ps

def errs : List (Field × Nat) → Nat
  | [] => 0
  | (f, d) :: ps => f.e * d + errs ps

def quots : List (Field × Nat) → Nat
  | [] => 0
  | (f, d) :: ps => f.q * d + quots ps

/-- `Σ e_i D_i` and `Σ c_i D_i`: the conditions at the largest values. -/
def errBound : List Field → Nat
  | [] => 0
  | f :: fs => f.e * f.D + errBound fs

def wantBound : List Field → Nat
  | [] => 0
  | f :: fs => f.c * f.D + wantBound fs

theorem expand (M s t : Nat) :
    ∀ ps : List (Field × Nat), (∀ p ∈ ps, p.1.ok M s t = true) →
      M * word ps = quots ps * 2 ^ (s + t) + wanted ps * 2 ^ s + errs ps
  | [], _ => by simp [word, quots, wanted, errs]
  | (f, d) :: ps, h => by
    have hf : M * 2 ^ f.k = f.q * 2 ^ (s + t) + f.c * 2 ^ s + f.e := by
      have := h (f, d) (List.mem_cons_self ..)
      simpa [Field.ok] using this
    have ih := expand M s t ps (fun p hp => h p (List.mem_cons_of_mem _ hp))
    simp only [word, quots, wanted, errs]
    have step : M * (d * 2 ^ f.k + word ps) = d * (M * 2 ^ f.k) + M * word ps := by
      rw [Nat.mul_add, Nat.mul_left_comm]
    rw [step, hf, ih]
    simp only [Nat.mul_add, Nat.mul_assoc, Nat.mul_comm]
    omega

theorem errs_le : ∀ ps : List (Field × Nat), (∀ p ∈ ps, p.2 ≤ p.1.D) → errs ps ≤ errBound (ps.map (·.1))
  | [], _ => by simp [errs, errBound]
  | (f, d) :: ps, h => by
    have hd : d ≤ f.D := h (f, d) (List.mem_cons_self ..)
    have ih := errs_le ps (fun p hp => h p (List.mem_cons_of_mem _ hp))
    simp only [errs, errBound, List.map]
    exact Nat.add_le_add (Nat.mul_le_mul_left _ hd) ih

theorem wanted_le : ∀ ps : List (Field × Nat), (∀ p ∈ ps, p.2 ≤ p.1.D) → wanted ps ≤ wantBound (ps.map (·.1))
  | [], _ => by simp [wanted, wantBound]
  | (f, d) :: ps, h => by
    have hd : d ≤ f.D := h (f, d) (List.mem_cons_self ..)
    have ih := wanted_le ps (fun p hp => h p (List.mem_cons_of_mem _ hp))
    simp only [wanted, wantBound, List.map]
    exact Nat.add_le_add (Nat.mul_le_mul_left _ hd) ih

/-- **`santa pack` is sound**: the certified multiplier extracts `Σ c_i d_i` for every `d_i ≤ D_i`. -/
theorem pack_cert (M s t : Nat) (fs : List Field)
    (hok : fs.all (Field.ok M s t) = true) (hE : errBound fs < 2 ^ s) (hC : wantBound fs < 2 ^ t)
    (ps : List (Field × Nat)) (hfs : ps.map (·.1) = fs) (hd : ∀ p ∈ ps, p.2 ≤ p.1.D) :
    M * word ps % 2 ^ (s + t) / 2 ^ s = wanted ps := by
  have hok' : ∀ p ∈ ps, p.1.ok M s t = true := by
    intro p hp
    have : p.1 ∈ fs := hfs ▸ List.mem_map_of_mem hp
    exact (List.all_eq_true.mp hok) _ this
  have he : errs ps < 2 ^ s := Nat.lt_of_le_of_lt (errs_le ps hd) (hfs ▸ hE)
  have hc : wanted ps < 2 ^ t := Nat.lt_of_le_of_lt (wanted_le ps hd) (hfs ▸ hC)
  rw [expand M s t ps hok']
  have hlt : wanted ps * 2 ^ s + errs ps < 2 ^ (s + t) := by
    have h1 : (wanted ps + 1) * 2 ^ s ≤ 2 ^ t * 2 ^ s := Nat.mul_le_mul_right _ hc
    rw [Nat.pow_add, Nat.mul_comm (2 ^ s)]
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  rw [Nat.add_assoc, Nat.add_comm (quots ps * 2 ^ (s + t)), Nat.add_mul_mod_self_right,
    Nat.mod_eq_of_lt hlt, Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.two_pow_pos s),
    Nat.div_eq_of_lt he, Nat.zero_add]

/-! ## `santa magic` -/

/-- **Magic multipliers for a/b**: `m * b = a * 2^s + e` and `x * e < 2^s` give `m x / 2^s = a x / b`. -/
theorem magic_frac (x a b m s e : Nat) (hb : 0 < b) (hm : m * b = a * 2 ^ s + e) (hx : x * e < 2 ^ s) :
    m * x / 2 ^ s = a * x / b := by
  have hp : 0 < 2 ^ s := Nat.two_pow_pos s
  -- a x = q b + r with r < b; then m x b = a x 2^s + x e = q b 2^s + (r 2^s + x e) and r 2^s + x e < b 2^s
  have hq : a * x / b * b + a * x % b = a * x := Nat.div_add_mod' (a * x) b
  have hr : a * x % b < b := Nat.mod_lt _ hb
  have key : m * x * b = a * x / b * (b * 2 ^ s) + (a * x % b * 2 ^ s + x * e) :=
    calc m * x * b = x * (m * b) := by rw [Nat.mul_comm m x, Nat.mul_assoc]
      _ = a * x * 2 ^ s + x * e := by rw [hm, Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm x a]
      _ = (a * x / b * b + a * x % b) * 2 ^ s + x * e := by rw [hq]
      _ = a * x / b * (b * 2 ^ s) + (a * x % b * 2 ^ s + x * e) := by
        rw [Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
  have hrest : a * x % b * 2 ^ s + x * e < b * 2 ^ s := by
    have : (a * x % b + 1) * 2 ^ s ≤ b * 2 ^ s := Nat.mul_le_mul_right _ hr
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  -- so m x / 2^s = q: divide m x b by b 2^s
  have hdiv : m * x * b / (b * 2 ^ s) = a * x / b := by
    rw [key, Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.mul_pos hb hp), Nat.div_eq_of_lt hrest, Nat.zero_add]
  rw [← hdiv, Nat.mul_comm (m * x) b, Nat.mul_div_mul_left _ _ hb]

/-- **`santa magic` is sound** on `0 ≤ x ≤ N` when `N * e < 2^s` (a uniform form of the exact range). -/
theorem magic_cert (N a b m s e : Nat) (hb : 0 < b) (hm : m * b = a * 2 ^ s + e) (hN : N * e < 2 ^ s) :
    ∀ x, x ≤ N → m * x / 2 ^ s = a * x / b :=
  fun x hx => magic_frac x a b m s e hb hm (Nat.lt_of_le_of_lt (Nat.mul_le_mul_right e hx) hN)

/-- The exhaustive form, for any `m` the exact range admits when `N` is small: checked for every `x ≤ N`. -/
def magicAll (N a b m s : Nat) : Bool := (List.range (N + 1)).all fun x => m * x / 2 ^ s == a * x / b

theorem magic_all (N a b m s : Nat) (h : magicAll N a b m s = true) : ∀ x, x ≤ N → m * x / 2 ^ s = a * x / b := by
  intro x hx
  have := (List.all_eq_true.mp h) x (List.mem_range.mpr (Nat.lt_succ_of_le hx))
  simpa using this


/-! ## Recurrence floors (`santa floorgen floor`, proposal P5.3)

The loop-carried dependence graph: an edge `a → b` of latency `w` means the value of register `b` at the end of an
iteration needs register `a` from its start through `w` cycles of dependent instructions. A cycle of `k` edges and
total latency `W` makes `n` iterations take at least `⌊n/k⌋ W` cycles; the binding cycle has the largest `W / k`.
Potentials certify that no cycle is slower: if `q w - p ≤ π b - π a` on every edge, every closed walk has
`q W ≤ p k` (`cycle_bound`, the cost zoo's `ct-recurrence` / `ct-asap-fixpoint` in core Lean). -/

structure Edge where
  a : Nat
  b : Nat
  w : Nat
deriving DecidableEq, Repr

/-- `es` is a walk from `u` to `v`: each edge starts where the one before ended. -/
def walk : Nat → List Edge → Nat → Prop
  | u, [], v => u = v
  | u, e :: es, v => e.a = u ∧ walk e.b es v

instance walkDec : (u : Nat) → (es : List Edge) → (v : Nat) → Decidable (walk u es v)
  | u, [], v => inferInstanceAs (Decidable (u = v))
  | u, e :: es, v => @instDecidableAnd _ _ (inferInstanceAs (Decidable (e.a = u))) (walkDec e.b es v)

def latency : List Edge → Nat
  | [] => 0
  | e :: es => e.w + latency es

theorem walk_bound (p q : Nat) (π : Nat → Int) (E : List Edge)
    (hE : ∀ e ∈ E, (q : Int) * e.w - p ≤ π e.b - π e.a) :
    ∀ (es : List Edge) (u v : Nat), (∀ e ∈ es, e ∈ E) → walk u es v →
      (q : Int) * latency es - p * es.length ≤ π v - π u
  | [], u, v, _, h => by simp [walk] at h; subst h; simp [latency]
  | e :: es, u, v, hin, h => by
    have he := hE e (hin e (List.mem_cons_self ..))
    have ih := walk_bound p q π E hE es e.b v (fun x hx => hin x (List.mem_cons_of_mem _ hx)) h.2
    have hu : e.a = u := h.1
    subst hu
    simp only [latency, List.length_cons]
    push_cast
    rw [Int.mul_add, Int.mul_add, Int.mul_one]
    omega

/-- **No carried cycle is slower than `p / q` cycles per iteration.** -/
theorem cycle_bound (p q : Nat) (π : Nat → Int) (E : List Edge)
    (hE : ∀ e ∈ E, (q : Int) * e.w - p ≤ π e.b - π e.a) (es : List Edge) (u : Nat)
    (hin : ∀ e ∈ es, e ∈ E) (hw : walk u es u) : q * latency es ≤ p * es.length := by
  have := walk_bound p q π E hE es u u hin hw
  omega

/-! ## Instances, as `santa pack --lean` and `santa magic --lean` write them -/

/-- `x / 10 = (6554 x) >> 16` for every `x ≤ 16383` (`santa magic --div 10 --max 16383 --width 16`). -/
theorem div10_6554 : ∀ x, x ≤ 16383 → 6554 * x / 2 ^ 16 = 1 * x / 10 :=
  magic_cert 16383 1 10 6554 16 4 (by decide) (by decide) (by decide)

end Santa.Cert
