import Marble.Rewriting.Rule

/-!
# Constant extraction

A factor that reads no index moves out of the comprehension as a scalar:

  `⟦ k · s ⟧   →   k · ⟦ s ⟧`

"`k` reads no index" is expressed by `k` depending only on the environment.
-/

namespace Marble.Rules.ConstantExtraction

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The constant factor `k`: it depends only on the environment, not on any index. -/
  k : Env → ℂ
  /-- The rest of the entry formula. -/
  s : EntryFormula

/-- `⟦ k · s ⟧  →  k · ⟦ s ⟧`. No side condition beyond `k` reading no index. -/
noncomputable def rule : Rule where
  name := "Constant extraction"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.k ρ * θ.s ρ u v
  rhs θ := .scale θ.k (.comp θ.rows θ.cols θ.s)
  side _ _ := True

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rule, den_comp_entry, den_scale_entry]
    split_ifs <;> simp


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  exact trivial


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.ConstantExtraction
