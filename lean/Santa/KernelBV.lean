/-
SANTA, kernel-checked bit-blasting: `bv_decide_kernel`. AI-assisted (Claude), human review required.

`bv_decide` (Lean 4.30) reflects a BitVec goal into a `BVLogicalExpr`, bit-blasts it to CNF, asks CaDiCaL for
an LRAT certificate of unsatisfiability, and closes the goal with `unsat_of_verifyBVExpr_eq_true`. The step
`verifyBVExpr e cert = true` is proved by *native evaluation* (`Lean.ofReduceBool`), which adds an axiom of
the native-evaluation trust class to every theorem that uses it.

This tactic keeps everything else and changes that one step. The certificate is stored as an array of LRAT
actions rather than a string (so nothing has to be parsed), and `verifyActions e actions = true` is proved by
`Eq.refl true`: the kernel itself runs the bit-blaster, the CNF conversion and SANTA's LRAT checker (`Santa.Lrat.check`,
proved sound in `Santa/Lrat.lean`). Lean's own verified checker cannot be used here: the kernel cannot
evaluate it (`experiments/lrat/KernelDiag.lean`). A theorem proved this way
depends on the standard axioms only. The price is time: kernel reduction is far slower than compiled code,
so this is for lemmas whose certificates are small (`santa lrat bench` measures it).

Anneal (google/anneal) keeps a kernel-checked propositional proof checker for the same reason.
-/
import Lean
import Std.Tactic.BVDecide
import Santa.Lrat

open Lean Meta Elab Tactic
open Lean.Elab.Tactic.BVDecide Lean.Elab.Tactic.BVDecide.Frontend
open Std.Sat Std.Tactic.BVDecide

namespace Santa.KernelBV

/-- Add a definition the reflection proof refers to (no compilation needed: only the kernel reads it). -/
def addAux (name : Name) (value type : Expr) : CoreM Unit :=
  addDecl <| .defnDecl {
    name, levelParams := [], type, value, hints := .abbrev, safety := .safe }

/-- Same as `bv_decide`'s LRAT prover up to the certificate; then a proof by `Eq.refl true`. -/
def kernelProver (ctx : TacticContext) : UnsatProver := fun _ rr _ => do
  let entry ← IO.lazyPure (fun _ => rr.bvExpr.bitblast)
  let cnf ← IO.lazyPure (fun _ => AIG.toCNF entry.relabelNat'.1)
  let res ← IO.FS.withTempFile fun h cnfPath => do
    h.putStr (← IO.lazyPure (fun _ => cnf.dimacs))
    h.flush
    External.satQuery ctx.solver cnfPath ctx.lratPath ctx.config.timeout ctx.config.binaryProofs
      ctx.config.solverMode
  if let .sat _ := res then
    throwError "bv_decide_kernel: the SAT solver found a counterexample (run `bv_decide` to see it)"
  let actions ← LratCert.load ctx.lratPath ctx.config.trimProofs
  let nrat := actions.foldl (fun n a => match a with | .addRat .. => n + 1 | _ => n) 0
  let compiled := Santa.Lrat.check cnf actions
  logInfo m!"bv_decide_kernel: {actions.size} LRAT steps ({nrat} RAT); compiled check {compiled}"
  -- the checker alone, by the kernel, on the CNF as a literal (no bit-blasting in the kernel)
  let cnfE := mkApp2 (mkConst ``Std.Sat.CNF.mk [.zero]) (mkConst ``Nat) (toExpr cnf.clauses)
  let checkE := mkApp2 (mkConst ``Santa.Lrat.check) cnfE (toExpr actions)
  let ty := mkApp3 (mkConst ``Eq [.succ .zero]) (mkConst ``Bool) checkE (mkConst ``Bool.true)
  let t0 ← IO.monoMsNow
  let kname := ctx.reflectionDef ++ `kernel_lrat
  try
    let refl := mkApp2 (mkConst ``Eq.refl [.succ .zero]) (mkConst ``Bool) (mkConst ``Bool.true)
    let thm : TheoremVal := { name := kname, levelParams := [], type := ty, value := refl }
    addDecl (.thmDecl thm)
    logInfo m!"bv_decide_kernel: kernel ran Santa.Lrat.check on the {cnf.clauses.size}-clause CNF in {(← IO.monoMsNow) - t0} ms"
  catch e =>
    logInfo m!"bv_decide_kernel: kernel check of the CNF literal failed after {(← IO.monoMsNow) - t0} ms: {e.toMessageData}"
  addAux ctx.exprDef rr.expr (mkConst ``BVLogicalExpr)
  addAux ctx.certDef (toExpr actions) (mkApp (mkConst ``Array [.zero]) (mkConst ``LRAT.IntAction))
  let refl := mkApp2 (mkConst ``Eq.refl [.succ .zero]) (mkConst ``Bool) (mkConst ``Bool.true)
  let proof := mkApp3 (mkConst ``Santa.Lrat.unsat_of_verifyActions) (mkConst ctx.exprDef) (mkConst ctx.certDef) refl
  return .ok ⟨proof, ""⟩

syntax (name := bvDecideKernel) "bv_decide_kernel" : tactic

@[tactic bvDecideKernel] def evalBvDecideKernel : Tactic := fun _ => do
  IO.FS.withTempFile fun _ lratFile => do
    let cfg ← TacticContext.new lratFile {}
    liftMetaFinishingTactic fun g => do
      let some g ← Normalize.bvNormalize g cfg.config | return
      match ← closeWithBVReflection g (kernelProver cfg) with
      | .ok _ => pure ()
      | .error _ => throwError "bv_decide_kernel: counterexample"

end Santa.KernelBV
