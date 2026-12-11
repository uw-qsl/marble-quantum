import Marble.Rewriting.Rule

/-!
# Common scale

Two scaled matrices with the same scalar share it:

  `s · A + s · B   →   s · (A + B)`

No side condition.
-/

namespace Marble.Rules.CommonScale

/-- The shared scalar and the two forms. -/
structure Inst where
  s : Env → ℂ
  A : Term
  B : Term

/-- `s · A + s · B  →  s · (A + B)`. No side condition. -/
def rule : Rule where
  name := "Common scale"
  Inst := Inst
  lhs θ := .add (.scale θ.s θ.A) (.scale θ.s θ.B)
  rhs θ := .scale θ.s (.add θ.A θ.B)
  side _ _ := True

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.add (.scale θ.s θ.A) (.scale θ.s θ.B)) = den ρ (.scale θ.s (.add θ.A θ.B))
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_add_entry, den_scale_entry, mul_add]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ hwt
  obtain ⟨hA, hB, hrows, hcols⟩ := hwt
  exact ⟨hA, hB, hrows, hcols⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.CommonScale
