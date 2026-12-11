import Marble.Rewriting.Rule

/-!
# Sum sinking

A sum over `x` of comprehensions moves inside the entry formula, onto the factor `g` that reads `x`; the factor `h`
that does not read `x` stays outside the sum:

  `Σ_x ⟦ g(x) · h ⟧   →   ⟦ (Σ_x g(x)) · h ⟧`

"`h` does not read `x`" is expressed by `h` not taking `x` as an argument. The rule needs no other condition.
-/

namespace Marble.Rules.SumSinking

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shape `τ` that `x` ranges over. -/
  τ : Shape
  /-- The shapes of the rows and columns of the comprehensions. -/
  rows : Shape
  cols : Shape
  /-- The factor `g(x)`, which may read `x`. -/
  g : Index → EntryFormula
  /-- The factor `h`, which does not read `x`. -/
  h : EntryFormula

/-- `Σ_x ⟦ g(x) · h ⟧  →  ⟦ (Σ_x g(x)) · h ⟧`. No side condition. -/
noncomputable def rule : Rule where
  name := "Sum sinking"
  Inst := Inst
  lhs θ := .sum θ.τ θ.rows θ.cols fun x => .comp θ.rows θ.cols fun ρ u v => θ.g x ρ u v * θ.h ρ u v
  rhs θ := .comp θ.rows θ.cols fun ρ u v => (∑ x ∈ indices (θ.τ.eval ρ), θ.g x ρ u v) * θ.h ρ u v
  side _ _ := True

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rule, den_sum_entry, den_comp_entry]
    by_cases hc : u ∈ indices (Shape.eval θ.rows ρ) ∧ v ∈ indices (Shape.eval θ.cols ρ)
    · simp [hc, Finset.sum_mul]
    · simp [hc]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  exact trivial


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.SumSinking
