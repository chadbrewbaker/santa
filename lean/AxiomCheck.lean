/-
SANTA's rule for its Lean proofs, checked: every declaration in a `Santa.*` module depends on the standard
axioms only (propext, Quot.sound, Classical.choice). Run from lean/: `lake env lean AxiomCheck.lean`; it fails
with the offending names. Not part of the library (`lake build` does not build it).
AI-assisted (Claude), human review required.
-/
import Santa
open Lean Elab Command

#eval show CommandElabM Unit from do
  let env ← getEnv
  let allowed : List Name := [``propext, ``Quot.sound, ``Classical.choice]
  let mut checked := 0
  let mut bad : Array String := #[]
  for (name, _) in env.constants.toList do
    match env.getModuleIdxFor? name with
    | none => pure ()
    | some idx =>
      let mod := env.header.moduleNames[idx.toNat]!
      if (`Santa).isPrefixOf mod && !name.isInternal then
        checked := checked + 1
        let axs ← liftCoreM (collectAxioms name)
        let extra := axs.toList.filter (fun a => !allowed.contains a)
        unless extra.isEmpty do
          bad := bad.push s!"{name}: {extra}"
  if bad.isEmpty then
    logInfo m!"axioms: {checked} declarations in Santa.* use only propext, Quot.sound, Classical.choice"
  else
    throwError m!"axioms: {bad.size} declarations use other axioms:\n{String.intercalate "\n" bad.toList}"
