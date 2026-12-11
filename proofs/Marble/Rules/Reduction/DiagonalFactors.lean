import Marble.Rewriting.Rule

/-!
# Diagonal factors

A diagonal matrix whose entry is a product of two factors is the product of two diagonal matrices:

  `⟦ f · g · [i = j] ⟧   →   ⟦ f · [i = j] ⟧ @ ⟦ g · [i = j] ⟧`

Rows and columns have the same shape. No side condition.
-/

namespace Marble.Rules.DiagonalFactors

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shape of both the rows and the columns. -/
  σ : Shape
  /-- The two factors. -/
  f : EntryFormula
  g : EntryFormula

/-- `⟦ f · g · [i = j] ⟧  →  ⟦ f · [i = j] ⟧ @ ⟦ g · [i = j] ⟧`. No side condition. -/
noncomputable def rule : Rule where
  name := "Diagonal factors"
  Inst := Inst
  lhs θ := .comp θ.σ θ.σ fun ρ u v => θ.f ρ u v * θ.g ρ u v * bracket (u = v)
  rhs θ := .mul (.comp θ.σ θ.σ fun ρ u v => θ.f ρ u v * bracket (u = v))
                (.comp θ.σ θ.σ fun ρ u v => θ.g ρ u v * bracket (u = v))
  side _ _ := True

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rule, den_mul_entry, den_comp_entry, den_comp_cols]
    by_cases huv : u = v
    · subst v
      by_cases hu : u ∈ indices (θ.σ.eval ρ)
      · rw [Finset.sum_eq_single_of_mem u hu]
        · rw [bracket_of_true (P := u = u) rfl]
          simp [hu]
        · intro w _ hne
          rw [bracket_of_false (P := u = w) (fun h => hne h.symm)]
          simp
      · simp [hu]
    · refine Eq.trans ?_ (Finset.sum_eq_zero ?_).symm
      · simp [bracket_of_false huv]
      · intro w _
        by_cases h1 : u = w
        · subst w
          simp [bracket_of_false huv]
        · simp [bracket_of_false h1]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  exact ⟨trivial, trivial, rfl⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.DiagonalFactors
