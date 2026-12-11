import Marble.Rewriting.Rule
import Marble.Rules.Reduction.MatrixDistribution

/-!
# Merging

Two products that share a factor merge into one product with a sum:

* `L @ R₁ + L @ R₂  →  L @ (R₁ + R₂)`, and on the other side, `R₁ @ L + R₂ @ L  →  (R₁ + R₂) @ L`;
* `L ⊗ R₁ + L ⊗ R₂  →  L ⊗ (R₁ + R₂)`.

No side condition (beyond the left side being well-typed).
-/

namespace Marble.Rules.Merging

/-- The shared factor and the two other factors. -/
structure Inst where
  L : Term
  R₁ : Term
  R₂ : Term

/-- `L @ R₁ + L @ R₂  →  L @ (R₁ + R₂)`. -/
def ruleMulLeft : Rule where
  name := "Merging (@, shared left factor)"
  Inst := Inst
  lhs θ := .add (.mul θ.L θ.R₁) (.mul θ.L θ.R₂)
  rhs θ := .mul θ.L (.add θ.R₁ θ.R₂)
  side _ _ := True

theorem ruleMulLeft_meaning : ruleMulLeft.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.add (.mul θ.L θ.R₁) (.mul θ.L θ.R₂)) = den ρ (.mul θ.L (.add θ.R₁ θ.R₂))
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_add_entry, den_mul_entry, mul_add, Finset.sum_add_distrib]

/-- `R₁ @ L + R₂ @ L  →  (R₁ + R₂) @ L`. -/
def ruleMulRight : Rule where
  name := "Merging (@, shared right factor)"
  Inst := Inst
  lhs θ := .add (.mul θ.R₁ θ.L) (.mul θ.R₂ θ.L)
  rhs θ := .mul (.add θ.R₁ θ.R₂) θ.L
  side _ _ := True

theorem ruleMulRight_meaning : ruleMulRight.PreservesMeaning := by
  intro θ ρ _ hwt
  show den ρ (.add (.mul θ.R₁ θ.L) (.mul θ.R₂ θ.L)) = den ρ (.mul (.add θ.R₁ θ.R₂) θ.L)
  have hwt' : WellTyped ρ (.add (.mul θ.R₁ θ.L) (.mul θ.R₂ θ.L)) := hwt
  simp only [WellTyped] at hwt'
  obtain ⟨⟨_, _, hc1⟩, ⟨_, _, hc2⟩, _, _⟩ := hwt'
  have hc : (den ρ θ.R₁).cols = (den ρ θ.R₂).cols := hc1.trans hc2.symm
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_add_entry, den_mul_entry, den_add_cols, add_mul, Finset.sum_add_distrib]
    rw [← hc]

/-- `L ⊗ R₁ + L ⊗ R₂  →  L ⊗ (R₁ + R₂)`. -/
def ruleKron : Rule where
  name := "Merging (⊗)"
  Inst := Inst
  lhs θ := .add (.kron θ.L θ.R₁) (.kron θ.L θ.R₂)
  rhs θ := .kron θ.L (.add θ.R₁ θ.R₂)
  side _ _ := True

theorem ruleKron_meaning : ruleKron.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.add (.kron θ.L θ.R₁) (.kron θ.L θ.R₂)) = den ρ (.kron θ.L (.add θ.R₁ θ.R₂))
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_add_entry, den_kron_entry, mul_add]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleMulLeft_preserves : ruleMulLeft.PreservesTypes := by
  intro θ ρ _ hwt
  obtain ⟨⟨hL, hR1, hc1⟩, ⟨_, hR2, hc2⟩, _, hcols⟩ := hwt
  exact ⟨hL, ⟨hR1, hR2, hc1.symm.trans hc2, hcols⟩, hc1⟩

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleMulRight_preserves : ruleMulRight.PreservesTypes := by
  intro θ ρ _ hwt
  obtain ⟨⟨hR1, hL, hc1⟩, ⟨hR2, _, hc2⟩, hrows, _⟩ := hwt
  exact ⟨⟨hR1, hR2, hrows, hc1.trans hc2.symm⟩, hL, hc1⟩

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleKron_preserves : ruleKron.PreservesTypes := by
  intro θ ρ _ hwt
  obtain ⟨⟨hL, hR1⟩, ⟨_, hR2⟩, hrows, hcols⟩ := hwt
  have hrows' : (den ρ θ.L).rows ++ (den ρ θ.R₁).rows = (den ρ θ.L).rows ++ (den ρ θ.R₂).rows := hrows
  have hcols' : (den ρ θ.L).cols ++ (den ρ θ.R₁).cols = (den ρ θ.L).cols ++ (den ρ θ.R₂).cols := hcols
  exact ⟨hL, hR1, hR2, List.append_cancel_left hrows', List.append_cancel_left hcols'⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleMulLeft_sound : ruleMulLeft.Sound := ⟨ruleMulLeft_meaning, ruleMulLeft_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleMulRight_sound : ruleMulRight.Sound := ⟨ruleMulRight_meaning, ruleMulRight_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleKron_sound : ruleKron.Sound := ⟨ruleKron_meaning, ruleKron_preserves⟩

/-- `R₁ ⊗ L + R₂ ⊗ L → (R₁ + R₂) ⊗ L`. -/
def ruleKronRight : Rule where
  name := "Merging (⊗, shared right factor)"
  Inst := Inst
  lhs θ := .add (.kron θ.R₁ θ.L) (.kron θ.R₂ θ.L)
  rhs θ := .kron (.add θ.R₁ θ.R₂) θ.L
  side _ _ := True

theorem ruleKronRight_preserves : ruleKronRight.PreservesTypes := by
  intro θ ρ _ hwt
  obtain ⟨⟨hR1, hL⟩, ⟨hR2, _⟩, hr, hc⟩ := hwt
  have hr' : (den ρ θ.R₁).rows ++ (den ρ θ.L).rows =
      (den ρ θ.R₂).rows ++ (den ρ θ.L).rows := hr
  have hc' : (den ρ θ.R₁).cols ++ (den ρ θ.L).cols =
      (den ρ θ.R₂).cols ++ (den ρ θ.L).cols := hc
  exact ⟨⟨hR1, hR2, List.append_cancel_right hr', List.append_cancel_right hc'⟩, hL⟩

theorem ruleKronRight_meaning : ruleKronRight.PreservesMeaning := by
  intro θ ρ _ hwt
  exact (MatrixDistribution.ruleKron_meaning ⟨θ.R₁, θ.R₂, θ.L⟩ ρ trivial
    (ruleKronRight_preserves θ ρ trivial hwt)).symm

theorem ruleKronRight_sound : ruleKronRight.Sound :=
  ⟨ruleKronRight_meaning, ruleKronRight_preserves⟩

end Marble.Rules.Merging
