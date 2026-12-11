import Marble.Rewriting.Rule

/-!
# Entry sum

A comprehension whose entry is a sum of two formulas is the sum of the two comprehensions:

  `⟦ p + q ⟧   →   ⟦ p ⟧ + ⟦ q ⟧`

The rule needs no side condition.
-/

namespace Marble.Rules.EntrySum

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehensions. -/
  rows : Shape
  cols : Shape
  /-- The two summands of the entry formula. -/
  p : EntryFormula
  q : EntryFormula

/-- `⟦ p + q ⟧  →  ⟦ p ⟧ + ⟦ q ⟧`. No side condition. -/
noncomputable def rule : Rule where
  name := "Entry sum"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.p ρ u v + θ.q ρ u v
  rhs θ := .add (.comp θ.rows θ.cols θ.p) (.comp θ.rows θ.cols θ.q)
  side _ _ := True

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rule, den_comp_entry, den_add_entry]
    split_ifs <;> simp


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  exact ⟨trivial, trivial, rfl, rfl⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.EntrySum
