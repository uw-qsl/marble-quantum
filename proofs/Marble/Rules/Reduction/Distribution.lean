import Marble.Rewriting.Rule

/-!
# Distribution

A product with a sum is multiplied out, inside an entry formula:

  `⟦ p · (q + r) ⟧   →   ⟦ p · q + p · r ⟧`

The product can be any part of the entry formula: `G` is the rest of the formula around it. The rule needs no side
condition.
-/

namespace Marble.Rules.Distribution

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The factor `p` and the two summands `q`, `r`. -/
  p : EntryFormula
  q : EntryFormula
  r : EntryFormula
  /-- The rest of the entry formula around the product. -/
  G : Context

/-- `⟦ p · (q + r) ⟧  →  ⟦ p · q + p · r ⟧`, anywhere in an entry formula. No side condition. -/
noncomputable def rule : Rule where
  name := "Distribution"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v (θ.p ρ u v * (θ.q ρ u v + θ.r ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v (θ.p ρ u v * θ.q ρ u v + θ.p ρ u v * θ.r ρ u v)
  side _ _ := True

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rule, den_comp_entry, mul_add]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  exact trivial


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.Distribution
