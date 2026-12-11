import Marble.Rewriting.Rule

/-!
# Matrix distribution

Products, Kronecker products and sums over a variable distribute over a sum of matrices:

* `(A + B) @ C  →  A @ C + B @ C`, and on the other side, `C @ (A + B)  →  C @ A + C @ B`;
* `(A + B) ⊗ C  →  A ⊗ C + B ⊗ C`;
* `Σ_x (A(x) + B(x))  →  Σ_x A(x) + Σ_x B(x)`.

None of these needs a side condition (beyond the left side being well-typed).
-/

namespace Marble.Rules.MatrixDistribution

/-- Three forms. -/
structure Inst where
  A : Term
  B : Term
  C : Term

/-- `(A + B) @ C  →  A @ C + B @ C`. -/
def ruleMulLeft : Rule where
  name := "Matrix distribution (@, left)"
  Inst := Inst
  lhs θ := .mul (.add θ.A θ.B) θ.C
  rhs θ := .add (.mul θ.A θ.C) (.mul θ.B θ.C)
  side _ _ := True

theorem ruleMulLeft_meaning : ruleMulLeft.PreservesMeaning := by
  intro θ ρ _ hwt
  show den ρ (.mul (.add θ.A θ.B) θ.C) = den ρ (.add (.mul θ.A θ.C) (.mul θ.B θ.C))
  have hwt' : WellTyped ρ (.mul (.add θ.A θ.B) θ.C) := hwt
  simp only [WellTyped] at hwt'
  obtain ⟨⟨_, _, _, hcols⟩, _, _⟩ := hwt'
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_mul_entry, den_add_entry, den_add_cols]
    rw [← hcols]
    simp only [add_mul, Finset.sum_add_distrib]

/-- `C @ (A + B)  →  C @ A + C @ B`. -/
def ruleMulRight : Rule where
  name := "Matrix distribution (@, right)"
  Inst := Inst
  lhs θ := .mul θ.C (.add θ.A θ.B)
  rhs θ := .add (.mul θ.C θ.A) (.mul θ.C θ.B)
  side _ _ := True

theorem ruleMulRight_meaning : ruleMulRight.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.mul θ.C (.add θ.A θ.B)) = den ρ (.add (.mul θ.C θ.A) (.mul θ.C θ.B))
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_mul_entry, den_add_entry, mul_add, Finset.sum_add_distrib]

/-- `(A + B) ⊗ C  →  A ⊗ C + B ⊗ C`. -/
def ruleKron : Rule where
  name := "Matrix distribution (⊗)"
  Inst := Inst
  lhs θ := .kron (.add θ.A θ.B) θ.C
  rhs θ := .add (.kron θ.A θ.C) (.kron θ.B θ.C)
  side _ _ := True

theorem ruleKron_meaning : ruleKron.PreservesMeaning := by
  intro θ ρ _ hwt
  show den ρ (.kron (.add θ.A θ.B) θ.C) = den ρ (.add (.kron θ.A θ.C) (.kron θ.B θ.C))
  have hwt' : WellTyped ρ (.kron (.add θ.A θ.B) θ.C) := hwt
  simp only [WellTyped] at hwt'
  obtain ⟨⟨_, _, hrows, hcols⟩, _⟩ := hwt'
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_kron_entry, den_add_entry, den_add_rows, den_add_cols]
    rw [← hrows, ← hcols]
    ring

/-- A sum over `x` of a sum of two families of forms. -/
structure SumInst where
  /-- The shape `τ` that `x` ranges over. -/
  τ : Shape
  /-- The shapes of the rows and columns of every `A(x)` and `B(x)`. -/
  rows : Shape
  cols : Shape
  A : Index → Term
  B : Index → Term

/-- `Σ_x (A(x) + B(x))  →  Σ_x A(x) + Σ_x B(x)`. -/
def ruleSum : Rule where
  name := "Matrix distribution (Σ)"
  Inst := SumInst
  lhs θ := .sum θ.τ θ.rows θ.cols fun x => .add (θ.A x) (θ.B x)
  rhs θ := .add (.sum θ.τ θ.rows θ.cols θ.A) (.sum θ.τ θ.rows θ.cols θ.B)
  side _ _ := True

theorem ruleSum_meaning : ruleSum.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.sum θ.τ θ.rows θ.cols fun x => .add (θ.A x) (θ.B x)) =
    den ρ (.add (.sum θ.τ θ.rows θ.cols θ.A) (.sum θ.τ θ.rows θ.cols θ.B))
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_sum_entry, den_add_entry, Finset.sum_add_distrib]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleMulLeft_preserves : ruleMulLeft.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.mul (.add θ.A θ.B) θ.C) := hwt
  simp only [WellTyped, den_add_cols] at hwt'
  obtain ⟨⟨hA, hB, hrows, hcols⟩, hC, hmid⟩ := hwt'
  have hAC : WellTyped ρ (.mul θ.A θ.C) :=
    (⟨hA, hC, hmid⟩ : WellTyped ρ θ.A ∧ WellTyped ρ θ.C ∧ (den ρ θ.A).cols = (den ρ θ.C).rows)
  have hBC : WellTyped ρ (.mul θ.B θ.C) :=
    (⟨hB, hC, by rw [← hcols]; exact hmid⟩ :
      WellTyped ρ θ.B ∧ WellTyped ρ θ.C ∧ (den ρ θ.B).cols = (den ρ θ.C).rows)
  show WellTyped ρ (.mul θ.A θ.C) ∧ WellTyped ρ (.mul θ.B θ.C) ∧
    (den ρ (.mul θ.A θ.C)).rows = (den ρ (.mul θ.B θ.C)).rows ∧
    (den ρ (.mul θ.A θ.C)).cols = (den ρ (.mul θ.B θ.C)).cols
  exact ⟨hAC, hBC, hrows, rfl⟩

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleMulRight_preserves : ruleMulRight.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.mul θ.C (.add θ.A θ.B)) := hwt
  simp only [WellTyped, den_add_rows] at hwt'
  obtain ⟨hC, ⟨hA, hB, hrows, hcols⟩, hmid⟩ := hwt'
  have hCA : WellTyped ρ (.mul θ.C θ.A) :=
    (⟨hC, hA, hmid⟩ : WellTyped ρ θ.C ∧ WellTyped ρ θ.A ∧ (den ρ θ.C).cols = (den ρ θ.A).rows)
  have hCB : WellTyped ρ (.mul θ.C θ.B) :=
    (⟨hC, hB, hmid.trans hrows⟩ :
      WellTyped ρ θ.C ∧ WellTyped ρ θ.B ∧ (den ρ θ.C).cols = (den ρ θ.B).rows)
  show WellTyped ρ (.mul θ.C θ.A) ∧ WellTyped ρ (.mul θ.C θ.B) ∧
    (den ρ (.mul θ.C θ.A)).rows = (den ρ (.mul θ.C θ.B)).rows ∧
    (den ρ (.mul θ.C θ.A)).cols = (den ρ (.mul θ.C θ.B)).cols
  exact ⟨hCA, hCB, rfl, hcols⟩

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleKron_preserves : ruleKron.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.kron (.add θ.A θ.B) θ.C) := hwt
  simp only [WellTyped] at hwt'
  obtain ⟨⟨hA, hB, hrows, hcols⟩, hC⟩ := hwt'
  have hAC : WellTyped ρ (.kron θ.A θ.C) :=
    (⟨hA, hC⟩ : WellTyped ρ θ.A ∧ WellTyped ρ θ.C)
  have hBC : WellTyped ρ (.kron θ.B θ.C) :=
    (⟨hB, hC⟩ : WellTyped ρ θ.B ∧ WellTyped ρ θ.C)
  show WellTyped ρ (.kron θ.A θ.C) ∧ WellTyped ρ (.kron θ.B θ.C) ∧
    (den ρ (.kron θ.A θ.C)).rows = (den ρ (.kron θ.B θ.C)).rows ∧
    (den ρ (.kron θ.A θ.C)).cols = (den ρ (.kron θ.B θ.C)).cols
  refine ⟨hAC, hBC, ?_, ?_⟩
  · simp only [den_kron_rows, hrows]
  · simp only [den_kron_cols, hcols]

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleSum_preserves : ruleSum.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : ∀ x ∈ indices (θ.τ.eval ρ), WellTyped ρ (.add (θ.A x) (θ.B x)) ∧
      (den ρ (.add (θ.A x) (θ.B x))).rows = θ.rows.eval ρ ∧
      (den ρ (.add (θ.A x) (θ.B x))).cols = θ.cols.eval ρ := hwt
  have hA : WellTyped ρ (.sum θ.τ θ.rows θ.cols θ.A) := by
    show ∀ x ∈ indices (θ.τ.eval ρ), WellTyped ρ (θ.A x) ∧
      (den ρ (θ.A x)).rows = θ.rows.eval ρ ∧ (den ρ (θ.A x)).cols = θ.cols.eval ρ
    intro x hx
    obtain ⟨hW, hr, hc⟩ := hwt' x hx
    rw [den_add_rows] at hr
    rw [den_add_cols] at hc
    simp only [WellTyped] at hW
    exact ⟨hW.1, hr, hc⟩
  have hB : WellTyped ρ (.sum θ.τ θ.rows θ.cols θ.B) := by
    show ∀ x ∈ indices (θ.τ.eval ρ), WellTyped ρ (θ.B x) ∧
      (den ρ (θ.B x)).rows = θ.rows.eval ρ ∧ (den ρ (θ.B x)).cols = θ.cols.eval ρ
    intro x hx
    obtain ⟨hW, hr, hc⟩ := hwt' x hx
    rw [den_add_rows] at hr
    rw [den_add_cols] at hc
    simp only [WellTyped] at hW
    exact ⟨hW.2.1, hW.2.2.1.symm.trans hr, hW.2.2.2.symm.trans hc⟩
  show WellTyped ρ (.sum θ.τ θ.rows θ.cols θ.A) ∧ WellTyped ρ (.sum θ.τ θ.rows θ.cols θ.B) ∧
    (den ρ (.sum θ.τ θ.rows θ.cols θ.A)).rows = (den ρ (.sum θ.τ θ.rows θ.cols θ.B)).rows ∧
    (den ρ (.sum θ.τ θ.rows θ.cols θ.A)).cols = (den ρ (.sum θ.τ θ.rows θ.cols θ.B)).cols
  exact ⟨hA, hB, rfl, rfl⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleMulLeft_sound : ruleMulLeft.Sound := ⟨ruleMulLeft_meaning, ruleMulLeft_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleMulRight_sound : ruleMulRight.Sound := ⟨ruleMulRight_meaning, ruleMulRight_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleKron_sound : ruleKron.Sound := ⟨ruleKron_meaning, ruleKron_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleSum_sound : ruleSum.Sound := ⟨ruleSum_meaning, ruleSum_preserves⟩

/-- `C ⊗ (A + B) → C ⊗ A + C ⊗ B`. -/
def ruleKronRight : Rule where
  name := "Matrix distribution (⊗, right)"
  Inst := Inst
  lhs θ := .kron θ.C (.add θ.A θ.B)
  rhs θ := .add (.kron θ.C θ.A) (.kron θ.C θ.B)
  side _ _ := True

theorem ruleKronRight_meaning : ruleKronRight.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleKronRight, den_kron_entry, den_add_entry, mul_add]

theorem ruleKronRight_preserves : ruleKronRight.PreservesTypes := by
  intro θ ρ _ hwt
  obtain ⟨hC, hA, hB, hr, hc⟩ := hwt
  exact ⟨⟨hC, hA⟩, ⟨hC, hB⟩, congrArg ((den ρ θ.C).rows ++ ·) hr,
    congrArg ((den ρ θ.C).cols ++ ·) hc⟩

theorem ruleKronRight_sound : ruleKronRight.Sound :=
  ⟨ruleKronRight_meaning, ruleKronRight_preserves⟩

/-- `⊕ x. (A(x) + B(x)) → (⊕ x. A(x)) + (⊕ x. B(x))`. -/
def ruleDSum : Rule where
  name := "Matrix distribution (⊕)"
  Inst := SumInst
  lhs θ := .dsum θ.τ θ.rows θ.cols fun x => .add (θ.A x) (θ.B x)
  rhs θ := .add (.dsum θ.τ θ.rows θ.cols θ.A) (.dsum θ.τ θ.rows θ.cols θ.B)
  side _ _ := True

theorem ruleDSum_meaning : ruleDSum.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleDSum, den_add_entry, den_dsum_entry]
    split_ifs <;> simp only [add_zero]

theorem ruleDSum_preserves : ruleDSum.PreservesTypes := by
  intro θ ρ _ hwt
  have hs := ruleSum_preserves θ ρ trivial hwt
  exact ⟨hs.1, hs.2.1, rfl, rfl⟩

theorem ruleDSum_sound : ruleDSum.Sound := ⟨ruleDSum_meaning, ruleDSum_preserves⟩

end Marble.Rules.MatrixDistribution
