import Marble.Rewriting.Rule

/-!
# Scale split

A factor that is a sum splits the comprehension into a sum of comprehensions:

  `⟦ (p + q) · s ⟧   →   ⟦ p · s ⟧ + ⟦ q · s ⟧`

The rule is sound with no side condition, whatever indices `p` and `q` read.
-/

namespace Marble.Rules.ScaleSplit

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehensions. -/
  rows : Shape
  cols : Shape
  /-- The two summands of the factor, and the rest `s` of the entry formula. -/
  p : EntryFormula
  q : EntryFormula
  s : EntryFormula

/-- `⟦ (p + q) · s ⟧  →  ⟦ p · s ⟧ + ⟦ q · s ⟧`. No side condition. -/
noncomputable def rule : Rule where
  name := "Scale split"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => (θ.p ρ u v + θ.q ρ u v) * θ.s ρ u v
  rhs θ := .add (.comp θ.rows θ.cols fun ρ u v => θ.p ρ u v * θ.s ρ u v)
                (.comp θ.rows θ.cols fun ρ u v => θ.q ρ u v * θ.s ρ u v)
  side _ _ := True

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rule, den_comp_entry, den_add_entry]
    split_ifs <;> ring


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  exact ⟨trivial, trivial, rfl, rfl⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.ScaleSplit
