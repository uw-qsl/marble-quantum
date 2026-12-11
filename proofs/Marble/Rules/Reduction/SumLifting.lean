import Marble.Rewriting.Rule

/-!
# Sum lifting

A sum over `x` inside an entry formula becomes a sum of comprehensions over `x`:

  `⟦ s · Σ_x g(x) ⟧   →   Σ_x ⟦ s · g(x) ⟧`

The factor `s` does not read `x` (it does not take `x` as an argument). The rule needs no other condition.
-/

namespace Marble.Rules.SumLifting

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shape `τ` that `x` ranges over. -/
  τ : Shape
  /-- The shapes of the rows and columns of the comprehensions. -/
  rows : Shape
  cols : Shape
  /-- The factor `s` outside the sum; it does not read `x`. -/
  s : EntryFormula
  /-- The term `g(x)` of the sum. -/
  g : Index → EntryFormula

/-- `⟦ s · Σ_x g(x) ⟧  →  Σ_x ⟦ s · g(x) ⟧`. No side condition. -/
noncomputable def rule : Rule where
  name := "Sum lifting"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.s ρ u v * ∑ x ∈ indices (θ.τ.eval ρ), θ.g x ρ u v
  rhs θ := .sum θ.τ θ.rows θ.cols fun x => .comp θ.rows θ.cols fun ρ u v => θ.s ρ u v * θ.g x ρ u v
  side _ _ := True

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rule, den_sum_entry, den_comp_entry]
    by_cases hc : u ∈ indices (Shape.eval θ.rows ρ) ∧ v ∈ indices (Shape.eval θ.cols ρ)
    · simp [hc, Finset.mul_sum]
    · simp [hc]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _ x _
  exact ⟨trivial, rfl, rfl⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.SumLifting
