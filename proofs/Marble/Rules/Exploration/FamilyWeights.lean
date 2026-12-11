import Marble.Rewriting.Rule

/-!
# Family weights

Inside a sum over `d`, a factor that reads only `d` moves out of the comprehension as a scalar:

  `Σ_d ⟦ w(d) · s ⟧   →   Σ_d w(d) · ⟦ s ⟧`

"`w` reads only `d`" is expressed by `w` taking `d` and the environment, and no row or column index.
-/

namespace Marble.Rules.FamilyWeights

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shape `κ` that `d` ranges over. -/
  κ : Shape
  /-- The shapes of the rows and columns of the comprehensions. -/
  rows : Shape
  cols : Shape
  /-- The weight `w(d)`, which reads only `d`. -/
  w : Index → Env → ℂ
  /-- The rest of the entry formula, which may read `d`. -/
  s : Index → EntryFormula

/-- `Σ_d ⟦ w(d) · s ⟧  →  Σ_d w(d) · ⟦ s ⟧`. No side condition beyond `w` reading only `d`. -/
noncomputable def rule : Rule where
  name := "Family weights"
  Inst := Inst
  lhs θ := .sum θ.κ θ.rows θ.cols fun d => .comp θ.rows θ.cols fun ρ u v => θ.w d ρ * θ.s d ρ u v
  rhs θ := .sum θ.κ θ.rows θ.cols fun d => .scale (θ.w d) (.comp θ.rows θ.cols (θ.s d))
  side _ _ := True

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rule, den_sum_entry, den_scale_entry, den_comp_entry]
    apply Finset.sum_congr rfl
    intro d _
    split_ifs <;> ring


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _ x _
  exact ⟨trivial, rfl, rfl⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.FamilyWeights
