import Marble.Rewriting.Rule

/-!
# Scale extraction

A factor that reads only the row index becomes a diagonal matrix on the left; a factor that reads only the column
index becomes a diagonal matrix on the right:

  `⟦ u(i) · s ⟧   →   ⟦ u(i) · [i = j] ⟧ @ ⟦ s ⟧`
  `⟦ v(j) · s ⟧   →   ⟦ s ⟧ @ ⟦ v(j) · [i = j] ⟧`

"Reads only the row" is expressed by the factor taking only the row index as an argument. The rule needs no other
condition; in particular it is sound whether or not the matrix is already diagonal.
-/

namespace Marble.Rules.ScaleExtraction

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The scale: a factor that reads only one index (the row for `ruleRow`, the column for `ruleCol`). -/
  w : Env → Index → ℂ
  /-- The rest of the entry formula. -/
  s : EntryFormula

/-- `⟦ u(i) · s ⟧  →  ⟦ u(i) · [i = j] ⟧ @ ⟦ s ⟧`. No side condition. -/
noncomputable def ruleRow : Rule where
  name := "Scale extraction (row)"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.w ρ u * θ.s ρ u v
  rhs θ := .mul (.comp θ.rows θ.rows fun ρ u v => θ.w ρ u * bracket (u = v)) (.comp θ.rows θ.cols θ.s)
  side _ _ := True

theorem ruleRow_meaning : ruleRow.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleRow, den_mul_entry, den_comp_entry, den_comp_cols]
    by_cases hu : u ∈ indices (θ.rows.eval ρ)
    · by_cases hv : v ∈ indices (θ.cols.eval ρ)
      · rw [if_pos (And.intro hu hv)]
        have hb : ∀ x : Index, bracket (u = x) = bracket (x = u) := fun x => congrArg bracket (propext eq_comm)
        have key : ∀ x ∈ indices (θ.rows.eval ρ),
            (if u ∈ indices (θ.rows.eval ρ) ∧ x ∈ indices (θ.rows.eval ρ) then θ.w ρ u * bracket (u = x) else 0) *
              (if x ∈ indices (θ.rows.eval ρ) ∧ v ∈ indices (θ.cols.eval ρ) then θ.s ρ x v else 0)
            = θ.w ρ u * (bracket (x = u) * θ.s ρ x v) := by
          intro x hx
          rw [if_pos (And.intro hu hx), if_pos (And.intro hx hv), hb x]
          ring
        rw [Finset.sum_congr rfl key, ← Finset.mul_sum, sum_bracket_eq_mul, bracket_of_true hu, one_mul]
      · simp [hv]
    · simp [hu]

/-- `⟦ v(j) · s ⟧  →  ⟦ s ⟧ @ ⟦ v(j) · [i = j] ⟧`. No side condition. -/
noncomputable def ruleCol : Rule where
  name := "Scale extraction (column)"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.w ρ v * θ.s ρ u v
  rhs θ := .mul (.comp θ.rows θ.cols θ.s) (.comp θ.cols θ.cols fun ρ u v => θ.w ρ v * bracket (u = v))
  side _ _ := True

theorem ruleCol_meaning : ruleCol.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleCol, den_mul_entry, den_comp_entry, den_comp_cols]
    by_cases hu : u ∈ indices (θ.rows.eval ρ)
    · by_cases hv : v ∈ indices (θ.cols.eval ρ)
      · rw [if_pos (And.intro hu hv)]
        have key : ∀ x ∈ indices (θ.cols.eval ρ),
            (if u ∈ indices (θ.rows.eval ρ) ∧ x ∈ indices (θ.cols.eval ρ) then θ.s ρ u x else 0) *
              (if x ∈ indices (θ.cols.eval ρ) ∧ v ∈ indices (θ.cols.eval ρ) then θ.w ρ v * bracket (x = v) else 0)
            = θ.w ρ v * (bracket (x = v) * θ.s ρ u x) := by
          intro x hx
          rw [if_pos (And.intro hu hx), if_pos (And.intro hx hv)]
          ring
        rw [Finset.sum_congr rfl key, ← Finset.mul_sum, sum_bracket_eq_mul, bracket_of_true hv, one_mul]
      · simp [hv]
    · simp [hu]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleRow_preserves : ruleRow.PreservesTypes := by
  intro θ ρ _ _
  exact ⟨trivial, trivial, rfl⟩

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleCol_preserves : ruleCol.PreservesTypes := by
  intro θ ρ _ _
  exact ⟨trivial, trivial, rfl⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleRow_sound : ruleRow.Sound := ⟨ruleRow_meaning, ruleRow_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleCol_sound : ruleCol.Sound := ⟨ruleCol_meaning, ruleCol_preserves⟩

end Marble.Rules.ScaleExtraction
