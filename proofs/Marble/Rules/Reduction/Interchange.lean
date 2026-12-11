import Marble.Rewriting.Rule

/-!
# Interchange

The product of two Kronecker products is the Kronecker product of the products, when the parts line up:

  `(A ⊗ B) @ (C ⊗ D)  →  (A @ C) ⊗ (B @ D)`

Side condition: the columns of `A` have the shape of the rows of `C`, and the columns of `B` the shape of the rows
of `D`.
-/

namespace Marble.Rules.Interchange

/-- Four forms. -/
structure Inst where
  A : Term
  B : Term
  C : Term
  D : Term

/-- `(A ⊗ B) @ (C ⊗ D)  →  (A @ C) ⊗ (B @ D)`, when the sizes of `A` and `C` match and those of `B` and `D` match. -/
def rule : Rule where
  name := "Interchange"
  Inst := Inst
  lhs θ := .mul (.kron θ.A θ.B) (.kron θ.C θ.D)
  rhs θ := .kron (.mul θ.A θ.C) (.mul θ.B θ.D)
  side θ ρ := (den ρ θ.A).cols = (den ρ θ.C).rows ∧ (den ρ θ.B).cols = (den ρ θ.D).rows

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ hside _
  have h1 : (den ρ θ.A).cols = (den ρ θ.C).rows := hside.1
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    show (den ρ (.mul (.kron θ.A θ.B) (.kron θ.C θ.D))).entry u v =
      (den ρ (.kron (.mul θ.A θ.C) (.mul θ.B θ.D))).entry u v
    simp only [den_mul_entry, den_kron_entry, den_kron_cols, den_mul_rows, den_mul_cols]
    rw [sum_indices_append, Finset.sum_mul_sum]
    refine Finset.sum_congr rfl fun a ha => Finset.sum_congr rfl fun b _ => ?_
    have ha' : a.length = (den ρ θ.A).cols.length := length_of_mem_indices ha
    simp only [← h1, List.take_left' ha', List.drop_left' ha']
    ring


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ hside hwt
  obtain ⟨h1, h2⟩ := hside
  have hwt' : WellTyped ρ (.mul (.kron θ.A θ.B) (.kron θ.C θ.D)) := hwt
  simp only [WellTyped] at hwt'
  obtain ⟨⟨hA, hB⟩, ⟨hC, hD⟩, -⟩ := hwt'
  have hAC : WellTyped ρ (.mul θ.A θ.C) :=
    (⟨hA, hC, h1⟩ : WellTyped ρ θ.A ∧ WellTyped ρ θ.C ∧ (den ρ θ.A).cols = (den ρ θ.C).rows)
  have hBD : WellTyped ρ (.mul θ.B θ.D) :=
    (⟨hB, hD, h2⟩ : WellTyped ρ θ.B ∧ WellTyped ρ θ.D ∧ (den ρ θ.B).cols = (den ρ θ.D).rows)
  show WellTyped ρ (.mul θ.A θ.C) ∧ WellTyped ρ (.mul θ.B θ.D)
  exact ⟨hAC, hBD⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.Interchange
