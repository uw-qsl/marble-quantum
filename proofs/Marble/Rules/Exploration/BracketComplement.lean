import Marble.Rewriting.Rule

/-!
# Bracket complement

  `⟦ [not c] · s ⟧   →   ⟦ (1 − [c]) · s ⟧`

The condition `c` may depend on the environment and both indices. The bracket can occur anywhere in the
entry formula, with `G` representing the rest of the formula around it. No side condition.
-/

namespace Marble.Rules.BracketComplement

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The condition at each entry. -/
  c : Env → Index → Index → Prop
  /-- The rest of the entry formula around the bracket. -/
  G : Context

/-- `[not c] → 1 − [c]` within an entry formula. No side condition. -/
noncomputable def rule : Rule where
  name := "Bracket complement"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v (bracket (¬ θ.c ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v (1 - bracket (θ.c ρ u v))
  side _ _ := True

/-- The bracket of a negation is one minus the bracket of the condition. -/
theorem bracket_not (c : Prop) : bracket (¬ c) = 1 - bracket c := by
  classical
  by_cases h : c <;> simp [bracket_eq_ite, h]

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  simp only [rule, bracket_not]

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  trivial

/-- Bracket complement preserves well-typedness and denotes the same matrix on both sides. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.BracketComplement
