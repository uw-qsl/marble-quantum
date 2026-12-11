import Marble.Rewriting.Rule

/-!
# Like terms

Two multiples of the same matrix combine, and if their scalars always cancel, the two terms are dropped from the sum
they belong to:

* `s₁ · B + s₂ · B  →  (s₁ + s₂) · B`, with no side condition;
* `X + (s₁ · B + s₂ · B)  →  X`, where `s₁ + s₂ = 0`.
-/

namespace Marble.Rules.LikeTerms

/-- Two scalars and the shared matrix. -/
structure Inst where
  s₁ : Env → ℂ
  s₂ : Env → ℂ
  B : Term

/-- `s₁ · B + s₂ · B  →  (s₁ + s₂) · B`. No side condition. -/
def ruleCombine : Rule where
  name := "Like terms (combine)"
  Inst := Inst
  lhs θ := .add (.scale θ.s₁ θ.B) (.scale θ.s₂ θ.B)
  rhs θ := .scale (fun ρ => θ.s₁ ρ + θ.s₂ ρ) θ.B
  side _ _ := True

theorem ruleCombine_meaning : ruleCombine.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.add (.scale θ.s₁ θ.B) (.scale θ.s₂ θ.B)) =
    den ρ (.scale (fun ρ' => θ.s₁ ρ' + θ.s₂ ρ') θ.B)
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_add_entry, den_scale_entry, add_mul]

/-- The rest `X` of the sum, two scalars and the shared matrix. -/
structure DropInst where
  X : Term
  s₁ : Env → ℂ
  s₂ : Env → ℂ
  B : Term

/-- `X + (s₁ · B + s₂ · B)  →  X`, where `s₁ + s₂ = 0`. -/
def ruleDrop : Rule where
  name := "Like terms (drop)"
  Inst := DropInst
  lhs θ := .add θ.X (.add (.scale θ.s₁ θ.B) (.scale θ.s₂ θ.B))
  rhs θ := θ.X
  side θ ρ := θ.s₁ ρ + θ.s₂ ρ = 0

theorem ruleDrop_meaning : ruleDrop.PreservesMeaning := by
  intro θ ρ hside _
  have hs : θ.s₁ ρ + θ.s₂ ρ = 0 := hside
  show den ρ (.add θ.X (.add (.scale θ.s₁ θ.B) (.scale θ.s₂ θ.B))) = den ρ θ.X
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_add_entry, den_scale_entry]
    linear_combination (den ρ θ.B).entry u v * hs


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleCombine_preserves : ruleCombine.PreservesTypes := by
  intro θ ρ _ hwt
  obtain ⟨hB, _, _, _⟩ := hwt
  exact hB

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleDrop_preserves : ruleDrop.PreservesTypes := by
  intro θ ρ _ hwt
  obtain ⟨hX, _, _, _⟩ := hwt
  exact hX


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleCombine_sound : ruleCombine.Sound := ⟨ruleCombine_meaning, ruleCombine_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleDrop_sound : ruleDrop.Sound := ⟨ruleDrop_meaning, ruleDrop_preserves⟩

end Marble.Rules.LikeTerms
