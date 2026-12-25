/-
SANTA: a compact form for LRAT certificates. AI-assisted (Claude), human review required.

Written out as Lean terms (`[(0, true), ...]`, `.addRup 7 #[-2] #[3, 4]`), a CNF of ten thousand clauses is a
term the elaborator spends minutes and gigabytes on (a 740 KB certificate of a `santa nogo` refutation ran out of
memory). Here each clause, and each proof step, is one natural number: its entries are the base-2^k digits, low
first, every entry made nonzero so a zero digit ends the list. The kernel's arithmetic on numerals is GMP-backed, so
`decide +kernel` decodes them cheaply; `Santa.Lrat.check` then runs on the decoded CNF and proof as before.

* clause literal: DIMACS ±(v + 1) is the digit 2 v + (1 if positive) + 1.
* proof step: `[1, id, n + 1, lits (n), hints]` is `addRup`, with each DIMACS literal i as 2 |i| + (1 if i > 0);
  `[2, id, hints]` is `addEmpty`; `[3, ids]` is `del`.

The certificate's statement is about `cnf := ⟨clauses.map (clause k F)⟩`, the CNF the data decodes to; the Python
side (santa/cert_sat.py) writes the data from z3's DIMACS and checks the round trip before writing.
-/
import Santa.Lrat

namespace Santa.LratPack

open Std.Sat Std.Tactic.BVDecide

/-- the base-2^k digits of n, low first, at most `fuel` of them, ending at the first zero -/
def digits (k : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, n => if n == 0 then [] else n % 2 ^ k :: digits k fuel (n / 2 ^ k)

/-- a clause literal's digit back to (variable, sign) -/
def lit (c : Nat) : Nat × Bool := ((c - 1) / 2, (c - 1) % 2 == 1)

def clause (k fuel n : Nat) : CNF.Clause Nat := (digits k fuel n).map lit

/-- a proof literal's digit back to the DIMACS integer -/
def int (c : Nat) : Int := if c % 2 == 1 then ((c / 2 : Nat) : Int) else -((c / 2 : Nat) : Int)

def action : List Nat → LRAT.IntAction
  | 1 :: id :: n :: rest => .addRup id ((rest.take (n - 1)).map int).toArray (rest.drop (n - 1)).toArray
  | 2 :: id :: rest => .addEmpty id rest.toArray
  | _ :: rest => .del rest.toArray
  | [] => .del #[]

/-! The data are `List Nat` literals, mapped over as lists: the kernel reduces `List.map` directly, while
`Array.map` goes through monadic loops it reduces slowly (decoding 578 clauses: 24 s and 4.7 GB from an `Array`
literal, 1.1 s and 0.7 GB from a `List` literal). -/

def cnf (k fuel : Nat) (clauses : List Nat) : CNF Nat := ⟨(clauses.map (clause k fuel)).toArray⟩

def proof (k fuel : Nat) (steps : List Nat) : Array LRAT.IntAction :=
  (steps.map (fun n => action (digits k fuel n))).toArray

/-! A check: x and ¬x (the two clauses [(0, true)] and [(0, false)], digits 2 and 1), refuted by `addEmpty 3 [1, 2]`
(digits 2, 3, 1, 2 in base 4: 2 + 3·4 + 1·16 + 2·64 = 158). -/
example : (cnf 2 8 [2, 1]).clauses = #[[(0, true)], [(0, false)]] := by decide +kernel
example : (cnf 2 8 [2, 1]).Unsat := Santa.Lrat.check_sound _ (proof 2 8 [158]) (by decide +kernel)

end Santa.LratPack
