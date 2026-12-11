import Marble.Rewriting.Rule

/-!
# Identity removal

Multiplying by the identity matrix, on either side, changes nothing:

  `I @ A  →  A`   and   `A @ I  →  A`

The identity is `⟦ [i = j] ⟧` on a shape `σ`; the left side being well-typed makes `σ` the shape of the rows (or
columns) of `A`. No other side condition.
-/

namespace Marble.Rules.IdentityRemoval

/-- The shape of the identity and the other factor. -/
structure Inst where
  σ : Shape
  A : Term

/-- `I @ A  →  A`. -/
noncomputable def ruleLeft : Rule where
  name := "Identity removal (left)"
  Inst := Inst
  lhs θ := .mul (.ident θ.σ) θ.A
  rhs θ := θ.A
  side _ _ := True

theorem ruleLeft_meaning : ruleLeft.PreservesMeaning := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.mul (Term.ident θ.σ) θ.A) := hwt
  obtain ⟨_, hA, hdim⟩ := hwt'
  have hcols : θ.σ.eval ρ = (den ρ θ.A).rows := by
    simpa only [Term.ident, den_comp_cols] using hdim
  show den ρ (.mul (Term.ident θ.σ) θ.A) = den ρ θ.A
  refine Mat.ext ?_ ?_ ?_
  · rw [den_mul_rows]
    simpa only [Term.ident, den_comp_rows] using hcols
  · rw [den_mul_cols]
  · funext u v
    rw [den_mul_entry]
    simp only [Term.ident, den_comp_cols, den_comp_entry]
    by_cases hu : u ∈ indices (θ.σ.eval ρ)
    · rw [Finset.sum_eq_single u]
      · rw [if_pos (show u ∈ indices (θ.σ.eval ρ) ∧ u ∈ indices (θ.σ.eval ρ) from ⟨hu, hu⟩),
          bracket_of_true (show u = u from rfl), one_mul]
      · intro w hw hne
        rw [if_pos (show u ∈ indices (θ.σ.eval ρ) ∧ w ∈ indices (θ.σ.eval ρ) from ⟨hu, hw⟩),
          bracket_of_false (show ¬ (u = w) from fun h => hne h.symm), zero_mul]
      · intro h
        exact absurd hu h
    · have hu' : u ∉ indices (den ρ θ.A).rows := by
        rw [← hcols]
        exact hu
      rw [WellTyped.entry_eq_zero_of_not_mem_rows (v := v) hA hu']
      apply Finset.sum_eq_zero
      intro w _
      rw [if_neg (show ¬ (u ∈ indices (θ.σ.eval ρ) ∧ w ∈ indices (θ.σ.eval ρ)) from fun h => hu h.1),
        zero_mul]

/-- `A @ I  →  A`. -/
noncomputable def ruleRight : Rule where
  name := "Identity removal (right)"
  Inst := Inst
  lhs θ := .mul θ.A (.ident θ.σ)
  rhs θ := θ.A
  side _ _ := True

theorem ruleRight_meaning : ruleRight.PreservesMeaning := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.mul θ.A (Term.ident θ.σ)) := hwt
  obtain ⟨hA, _, hdim⟩ := hwt'
  have hcols : (den ρ θ.A).cols = θ.σ.eval ρ := by
    simpa only [Term.ident, den_comp_rows] using hdim
  show den ρ (.mul θ.A (Term.ident θ.σ)) = den ρ θ.A
  refine Mat.ext ?_ ?_ ?_
  · rw [den_mul_rows]
  · rw [den_mul_cols]
    simpa only [Term.ident, den_comp_cols] using hcols.symm
  · funext u v
    rw [den_mul_entry, hcols]
    simp only [Term.ident, den_comp_entry]
    by_cases hv : v ∈ indices (θ.σ.eval ρ)
    · rw [Finset.sum_eq_single v]
      · rw [if_pos (show v ∈ indices (θ.σ.eval ρ) ∧ v ∈ indices (θ.σ.eval ρ) from ⟨hv, hv⟩),
          bracket_of_true (show v = v from rfl), mul_one]
      · intro w hw hne
        rw [if_pos (show w ∈ indices (θ.σ.eval ρ) ∧ v ∈ indices (θ.σ.eval ρ) from ⟨hw, hv⟩),
          bracket_of_false hne, mul_zero]
      · intro h
        exact absurd hv h
    · have hv' : v ∉ indices (den ρ θ.A).cols := by
        rw [hcols]
        exact hv
      rw [WellTyped.entry_eq_zero_of_not_mem_cols (u := u) hA hv']
      apply Finset.sum_eq_zero
      intro w _
      rw [if_neg (show ¬ (w ∈ indices (θ.σ.eval ρ) ∧ v ∈ indices (θ.σ.eval ρ)) from fun h => hv h.2),
        mul_zero]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleLeft_preserves : ruleLeft.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.mul (Term.ident θ.σ) θ.A) := hwt
  obtain ⟨-, hA, -⟩ := hwt'
  exact hA

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleRight_preserves : ruleRight.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.mul θ.A (Term.ident θ.σ)) := hwt
  obtain ⟨hA, -, -⟩ := hwt'
  exact hA


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleLeft_sound : ruleLeft.Sound := ⟨ruleLeft_meaning, ruleLeft_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleRight_sound : ruleRight.Sound := ⟨ruleRight_meaning, ruleRight_preserves⟩

end Marble.Rules.IdentityRemoval
