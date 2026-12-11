import Marble
import Lean.Elab.Print

/-!
The final check audits the general theorems below and every proof referenced by the typed registry.
A rule's registration supplies its axiom audit automatically, after `Marble.registeredRuleProofs` checks that each
registered theorem proves a rule of its own (`Marble/Rewriting/RuleIdentity.lean`).
-/

-- Soundness of rewriting, in general and for MARBLE's rules
#print axioms Marble.rewriting_sound
#print axioms Marble.reduction_sound
#print axioms Marble.rewriting_sound_typed
#print axioms Marble.reduction_sound_paper
#print axioms Marble.rewriting_sound_typed_paper
#print axioms Marble.rewriting_sound_paper
#print axioms Marble.paperRules_sound
#print axioms Marble.paperRules_preserveTypes

-- General identities used when applying the rules
#print axioms Marble.Rules.Kronecker.den_kron_ident
#print axioms Marble.Rules.Kronecker.den_kron_mul
#print axioms Marble.sum_reindex_sound
#print axioms Marble.sum_partition_sound
#print axioms Marble.Term.transpose_transpose
#print axioms Marble.den_transpose
#print axioms Marble.wellTyped_transpose
#print axioms Marble.Rule.Sound.transpose

open Lean Elab Command in
run_cmd do
  let proofs ← liftTermElabM <| Marble.registeredRuleProofs ``Marble.provedRules
  logInfo m!"Registered rule proofs: {proofs.size}"
  for (proof, _) in proofs do
    elabCommand (← `(#print axioms $(mkIdent proof)))
