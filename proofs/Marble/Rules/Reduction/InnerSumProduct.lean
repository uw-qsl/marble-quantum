import Marble.Rewriting.Rule

/-!
# Inner-sum product

If the entry at row `i` and column `j` is a sum over `k` of a factor `a` that reads the row and `k` (but not the
column) times a factor `b` that reads `k` and the column (but not the row), the comprehension is the product of two
comprehensions, one indexed by `(i, k)` and one by `(k, j)`:

  `⟦ Σ_k a(i, k) · b(k, j) ⟧   →   ⟦ a | i, k ⟧ @ ⟦ b | k, j ⟧`

"Does not read" is expressed by the arguments: `a` takes the row and `k`, `b` takes `k` and the column.
-/

namespace Marble.Rules.InnerSumProduct

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The shape `κ` that `k` ranges over. -/
  κ : Shape
  /-- `a ρ i k`: reads the row `i` and `k`, not the column. -/
  a : Env → Index → Index → ℂ
  /-- `b ρ k j`: reads `k` and the column `j`, not the row. -/
  b : Env → Index → Index → ℂ

/-- `⟦ Σ_k a(i, k) · b(k, j) ⟧  →  ⟦ a | i, k ⟧ @ ⟦ b | k, j ⟧`. No side condition. -/
noncomputable def rule : Rule where
  name := "Inner-sum product"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => ∑ k ∈ indices (θ.κ.eval ρ), θ.a ρ u k * θ.b ρ k v
  rhs θ := .mul (.comp θ.rows θ.κ θ.a) (.comp θ.κ θ.cols θ.b)
  side _ _ := True

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rule, den_mul_entry, den_comp_entry, den_comp_cols]
    by_cases hu : u ∈ indices (θ.rows.eval ρ)
    · by_cases hv : v ∈ indices (θ.cols.eval ρ)
      · rw [if_pos (And.intro hu hv)]
        apply Finset.sum_congr rfl
        intro k hk
        rw [if_pos (And.intro hu hk), if_pos (And.intro hk hv)]
      · simp [hv]
    · simp [hu]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  exact ⟨trivial, trivial, rfl⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

/-- A sum of comprehensions with entries `a(i,k) * b(k,j)` is the matrix product
of the two comprehensions indexed by `(i,k)` and `(k,j)`. -/
noncomputable def ruleFamily : Rule where
  name := "Inner-sum product (matrix family)"
  Inst := Inst
  lhs θ := .sum θ.κ θ.rows θ.cols fun k =>
    .comp θ.rows θ.cols fun ρ u v => θ.a ρ u k * θ.b ρ k v
  rhs θ := .mul (.comp θ.rows θ.κ θ.a) (.comp θ.κ θ.cols θ.b)
  side _ _ := True

theorem ruleFamily_meaning : ruleFamily.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleFamily, den_sum_entry, den_mul_entry, den_comp_entry, den_comp_cols]
    by_cases hu : u ∈ indices (θ.rows.eval ρ)
    · by_cases hv : v ∈ indices (θ.cols.eval ρ)
      · apply Finset.sum_congr rfl
        intro k hk
        simp [hu, hv, hk]
      · simp [hv]
    · simp [hu]

theorem ruleFamily_preserves : ruleFamily.PreservesTypes := by
  intro θ ρ _ _
  exact ⟨trivial, trivial, rfl⟩

theorem ruleFamily_sound : ruleFamily.Sound := ⟨ruleFamily_meaning, ruleFamily_preserves⟩

end Marble.Rules.InnerSumProduct
