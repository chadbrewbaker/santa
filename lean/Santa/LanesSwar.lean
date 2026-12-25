/-
SANTA: santa swar's lane programs on 64-bit words, mechanized by Santa.Lanes (lane_exact, for every lane width and
lane count). Each theorem is about the C expression itself; the link to the lane program is a chain of rewrites.

A note for anyone extending this file: `simp`, `decide` and `rfl` on bitwise operations of a variable can make Lean
unfold Nat.lor/land/xor on that variable and exhaust memory (6 GB here); the proofs below use `rw` with named
lemmas, and `decide +kernel` (the kernel's GMP arithmetic) only on closed terms.
AI-assisted (Claude), human review required.
-/
import Santa.Lanes

namespace Santa.Lanes

/-! ## Day 4: zero bytes -/

-- Day 4's zero_bytes is `~(((v & LOW7) + LOW7) | v | LOW7)` (~ on 64 bits: XOR with 2^64 - 1); the theorems state
-- it written out, not through a definition (unfolding one cost 6 GB, see the note above).

def zeroBytesProg : Prog := ⟨[.addm 0x7f 0x7f, .id, .const 0x7f], true⟩

theorem rep_8_8_7f : rep 8 8 0x7f = 0x7f7f7f7f7f7f7f7f := by decide +kernel
theorem rep_8_8_ff : rep 8 8 (2 ^ 8 - 1) = 0xffffffffffffffff := by decide +kernel

theorem zeroBytes_word (v : Nat) :
    zeroBytesProg.word 8 8 v = (((v &&& 0x7f7f7f7f7f7f7f7f) + 0x7f7f7f7f7f7f7f7f) ||| v ||| 0x7f7f7f7f7f7f7f7f) ^^^ 0xffffffffffffffff := by
  rw [Prog.word, if_pos (show zeroBytesProg.negate = true from rfl),
    show zeroBytesProg.terms = [.addm 0x7f 0x7f, .id, .const 0x7f] from rfl,
    Prog.wordOr, List.foldr_cons, List.foldr_cons, List.foldr_cons, List.foldr_nil, Term.word, Term.word, Term.word,
    rep_8_8_7f, rep_8_8_ff, Nat.or_zero, ← Nat.or_assoc]

/-- The one-byte check, over all 256 byte values, evaluated by the kernel. -/
theorem zeroBytes_check : check 8 zeroBytesProg 7 (fun x => x == 0) = true := by decide +kernel

/-- **Day 4, mechanized**: for every 64-bit v and every byte i, bit 8i+7 of zero_bytes(v) is set iff byte i of v
is 0 (santa swar day4-zero-bytes). -/
theorem day4_zero_bytes (v : Nat) (hv : v < 2 ^ 64) (i : Nat) (hi : i < 8) :
    ((((v &&& 0x7f7f7f7f7f7f7f7f) + 0x7f7f7f7f7f7f7f7f) ||| v ||| 0x7f7f7f7f7f7f7f7f) ^^^ 0xffffffffffffffff).testBit (8 * i + 7) =
      (v / 2 ^ (8 * i) % 2 ^ 8 == 0) := by
  rw [← zeroBytes_word]
  exact lane_exact_word (k := 8) (f := 7) (L := 8) (by decide) (by decide) (check_facts zeroBytes_check)
    (show v < 2 ^ (8 * 8) from hv) i hi

/-! ## Day 6: empty 16-bit slots -/

theorem nat_xor_eq_zero {x y : Nat} : x ^^^ y = 0 ↔ x = y := by
  constructor
  · intro h; apply Nat.eq_of_testBit_eq; intro j
    have := congrArg (fun n => n.testBit j) h
    simp only [Nat.testBit_xor, Nat.zero_testBit] at this
    cases hx : x.testBit j <;> cases hy : y.testBit j <;> simp_all
  · rintro rfl; exact Nat.xor_self x

/-- Lane i of a word with every bit flipped is lane i flipped. -/
theorem lane_not {k L : Nat} (W i : Nat) (hi : i < L) :
    (W ^^^ (2 ^ (k * L) - 1)) / 2 ^ (k * i) % 2 ^ k = (W / 2 ^ (k * i) % 2 ^ k) ^^^ (2 ^ k - 1) := by
  apply Nat.eq_of_testBit_eq; intro j
  rw [Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow, Nat.testBit_xor, Nat.testBit_two_pow_sub_one,
    Nat.testBit_xor, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow, Nat.testBit_two_pow_sub_one]
  by_cases hj : j < k
  · have : j + k * i < k * L := by
      have := Nat.mul_le_mul_left k (show i + 1 ≤ L by omega); rw [Nat.mul_succ] at this; omega
    rw [decide_eq_true hj, decide_eq_true this, Bool.true_and, Bool.true_and]
  · rw [decide_eq_false hj, Bool.false_and, Bool.false_and]; rfl

-- Day 6's degw: f = W ^ ~0; `((f & 0x7fff..) + 0x7fff..) | f`, bit 15 of each 16-bit field.

def degwProg : Prog := ⟨[.addm 0x7fff 0x7fff, .id], false⟩

theorem rep_16_4_7fff : rep 16 4 0x7fff = 0x7fff7fff7fff7fff := by decide +kernel

theorem degw_word (W : Nat) :
    degwProg.word 16 4 (W ^^^ 0xffffffffffffffff) = (((W ^^^ 0xffffffffffffffff) &&& 0x7fff7fff7fff7fff) + 0x7fff7fff7fff7fff) ||| (W ^^^ 0xffffffffffffffff) := by
  rw [Prog.word, if_neg (show ¬ degwProg.negate = true from Bool.false_ne_true),
    show degwProg.terms = [.addm 0x7fff 0x7fff, .id] from rfl,
    Prog.wordOr, List.foldr_cons, List.foldr_cons, List.foldr_nil, Term.word, Term.word, rep_16_4_7fff,
    Nat.or_zero]

/-- The lane facts for 16-bit fields, proved without listing the 65,536 values (the kernel cannot hold that check
in memory): x & 0x7fff is x mod 2^15, so the add stays in the field, and bit 15 of the OR is set iff x is not 0. -/
theorem degw_facts : LaneFacts 16 degwProg 15 (fun x => x != 0) := by
  intro x hx
  have hm : x &&& 0x7fff = x % 2 ^ 15 := Nat.and_two_pow_sub_one_eq_mod x 15
  have hlt : x % 2 ^ 15 < 2 ^ 15 := Nat.mod_lt _ (by decide)
  refine ⟨?_, ?_⟩
  · intro t ht
    rw [show degwProg.terms = [.addm 0x7fff 0x7fff, .id] from rfl] at ht
    rcases List.mem_cons.mp ht with rfl | ht
    · rw [Term.ok, hm, Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq]; omega
    · rcases List.mem_cons.mp ht with rfl | ht
      · rw [Term.ok, decide_eq_true_eq]; exact hx
      · exact absurd ht (List.not_mem_nil)
  · rw [Prog.lane, if_neg (show ¬ degwProg.negate = true from Bool.false_ne_true),
      show degwProg.terms = [.addm 0x7fff 0x7fff, .id] from rfl, Prog.laneOr, List.foldr_cons, List.foldr_cons,
      List.foldr_nil, Term.lane, Term.lane, Nat.or_zero, Nat.testBit_or, hm,
      Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
    by_cases h0 : x = 0
    · subst h0; decide +kernel
    · have : (x % 2 ^ 15 + 0x7fff) / 2 ^ 15 % 2 = 1 ∨ x / 2 ^ 15 % 2 = 1 := by omega
      show _ = (x != 0)
      rw [show (x != 0) = true from bne_iff_ne.mpr h0]
      rcases this with h | h
      · rw [decide_eq_true h, Bool.true_or]
      · rw [decide_eq_true h, Bool.or_true]

/-- **Day 6, mechanized**: for every 64-bit W and every 16-bit field i, bit 16i+15 of degw(W) is set iff field i of
W is not 0xffff (an empty slot) (santa swar day6-degw). -/
theorem day6_degw (W : Nat) (hW : W < 2 ^ 64) (i : Nat) (hi : i < 4) :
    ((((W ^^^ 0xffffffffffffffff) &&& 0x7fff7fff7fff7fff) + 0x7fff7fff7fff7fff) ||| (W ^^^ 0xffffffffffffffff)).testBit (16 * i + 15) =
      (W / 2 ^ (16 * i) % 2 ^ 16 != 0xffff) := by
  have hf : W ^^^ 0xffffffffffffffff < 2 ^ (16 * 4) := xor_lt hW (by decide)
  have h := lane_exact_word (k := 16) (f := 15) (L := 4) (by decide) (by decide) degw_facts hf i hi
  rw [degw_word] at h
  rw [h, show (0xffffffffffffffff : Nat) = 2 ^ (16 * 4) - 1 from rfl, lane_not W i hi]
  generalize W / 2 ^ (16 * i) % 2 ^ 16 = x
  -- a 16-bit field flipped is 0 iff the field is 0xffff
  have key : (x ^^^ (2 ^ 16 - 1) = 0) ↔ (x = 0xffff) := nat_xor_eq_zero
  cases hx : decide (x = 0xffff) with
  | true =>
    have e : x = 0xffff := of_decide_eq_true hx
    rw [show (x ^^^ (2 ^ 16 - 1) != 0) = false from by rw [bne_eq_false_iff_eq]; exact key.mpr e,
      show (x != 0xffff) = false from by rw [bne_eq_false_iff_eq]; exact e]
  | false =>
    have e : x ≠ 0xffff := of_decide_eq_false hx
    rw [show (x ^^^ (2 ^ 16 - 1) != 0) = true from bne_iff_ne.mpr (fun h0 => e (key.mp h0)),
      show (x != 0xffff) = true from bne_iff_ne.mpr e]

end Santa.Lanes
