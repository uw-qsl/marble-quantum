import Marble.Rewriting.Rule

/-!
# Scale floating

A scalar factor moves outwards through products, through sums over a variable it does not read, and merges with
another scalar factor:

* `(s · A) @ B  →  s · (A @ B)`, and on the other side, `A @ (s · B)  →  s · (A @ B)`;
* `Σ_x (s · A(x))  →  s · Σ_x A(x)`, where `s` does not read `x` (it is not a function of `x`);
* `s · (t · A)  →  (s t) · A`.

No side conditions.
-/

namespace Marble.Rules.ScaleFloating

/-- A scalar and two forms. -/
structure MulInst where
  s : Env → ℂ
  A : Term
  B : Term

/-- `(s · A) @ B  →  s · (A @ B)`. -/
def ruleMulLeft : Rule where
  name := "Scale floating (@, left)"
  Inst := MulInst
  lhs θ := .mul (.scale θ.s θ.A) θ.B
  rhs θ := .scale θ.s (.mul θ.A θ.B)
  side _ _ := True

theorem ruleMulLeft_meaning : ruleMulLeft.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.mul (.scale θ.s θ.A) θ.B) = den ρ (.scale θ.s (.mul θ.A θ.B))
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_mul_entry, den_scale_entry, den_scale_cols, Finset.mul_sum]
    exact Finset.sum_congr rfl fun w _ => by ring

/-- `A @ (s · B)  →  s · (A @ B)`. -/
def ruleMulRight : Rule where
  name := "Scale floating (@, right)"
  Inst := MulInst
  lhs θ := .mul θ.A (.scale θ.s θ.B)
  rhs θ := .scale θ.s (.mul θ.A θ.B)
  side _ _ := True

theorem ruleMulRight_meaning : ruleMulRight.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.mul θ.A (.scale θ.s θ.B)) = den ρ (.scale θ.s (.mul θ.A θ.B))
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_mul_entry, den_scale_entry, Finset.mul_sum]
    exact Finset.sum_congr rfl fun w _ => by ring

/-- A sum over `x` of a scaled family, with a scalar that does not read `x`. -/
structure SumInst where
  /-- The shape `τ` that `x` ranges over. -/
  τ : Shape
  /-- The shapes of the rows and columns of every `A(x)`. -/
  rows : Shape
  cols : Shape
  /-- The scalar; it does not read `x`. -/
  s : Env → ℂ
  A : Index → Term

/-- `Σ_x (s · A(x))  →  s · Σ_x A(x)`. -/
def ruleSum : Rule where
  name := "Scale floating (Σ)"
  Inst := SumInst
  lhs θ := .sum θ.τ θ.rows θ.cols fun x => .scale θ.s (θ.A x)
  rhs θ := .scale θ.s (.sum θ.τ θ.rows θ.cols θ.A)
  side _ _ := True

theorem ruleSum_meaning : ruleSum.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.sum θ.τ θ.rows θ.cols fun x => .scale θ.s (θ.A x)) =
    den ρ (.scale θ.s (.sum θ.τ θ.rows θ.cols θ.A))
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_sum_entry, den_scale_entry, Finset.mul_sum]

/-- Two scalars and a form. -/
structure MergeInst where
  s : Env → ℂ
  t : Env → ℂ
  A : Term

/-- `s · (t · A)  →  (s t) · A`. -/
def ruleMerge : Rule where
  name := "Scale floating (merge)"
  Inst := MergeInst
  lhs θ := .scale θ.s (.scale θ.t θ.A)
  rhs θ := .scale (fun ρ => θ.s ρ * θ.t ρ) θ.A
  side _ _ := True

theorem ruleMerge_meaning : ruleMerge.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.scale θ.s (.scale θ.t θ.A)) = den ρ (.scale (fun ρ' => θ.s ρ' * θ.t ρ') θ.A)
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_scale_entry, mul_assoc]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleMulLeft_preserves : ruleMulLeft.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.mul (.scale θ.s θ.A) θ.B) := hwt
  simp only [WellTyped, den_scale_cols] at hwt'
  obtain ⟨hA, hB, hmid⟩ := hwt'
  show WellTyped ρ θ.A ∧ WellTyped ρ θ.B ∧ (den ρ θ.A).cols = (den ρ θ.B).rows
  exact ⟨hA, hB, hmid⟩

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleMulRight_preserves : ruleMulRight.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.mul θ.A (.scale θ.s θ.B)) := hwt
  simp only [WellTyped, den_scale_rows] at hwt'
  obtain ⟨hA, hB, hmid⟩ := hwt'
  show WellTyped ρ θ.A ∧ WellTyped ρ θ.B ∧ (den ρ θ.A).cols = (den ρ θ.B).rows
  exact ⟨hA, hB, hmid⟩

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleSum_preserves : ruleSum.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : ∀ x ∈ indices (θ.τ.eval ρ), WellTyped ρ (.scale θ.s (θ.A x)) ∧
      (den ρ (.scale θ.s (θ.A x))).rows = θ.rows.eval ρ ∧
      (den ρ (.scale θ.s (θ.A x))).cols = θ.cols.eval ρ := hwt
  show ∀ x ∈ indices (θ.τ.eval ρ), WellTyped ρ (θ.A x) ∧
    (den ρ (θ.A x)).rows = θ.rows.eval ρ ∧ (den ρ (θ.A x)).cols = θ.cols.eval ρ
  intro x hx
  obtain ⟨hW, hr, hc⟩ := hwt' x hx
  rw [den_scale_rows] at hr
  rw [den_scale_cols] at hc
  simp only [WellTyped] at hW
  exact ⟨hW, hr, hc⟩

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleMerge_preserves : ruleMerge.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.scale θ.s (.scale θ.t θ.A)) := hwt
  simp only [WellTyped] at hwt'
  show WellTyped ρ θ.A
  exact hwt'


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleMulLeft_sound : ruleMulLeft.Sound := ⟨ruleMulLeft_meaning, ruleMulLeft_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleMulRight_sound : ruleMulRight.Sound := ⟨ruleMulRight_meaning, ruleMulRight_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleSum_sound : ruleSum.Sound := ⟨ruleSum_meaning, ruleSum_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleMerge_sound : ruleMerge.Sound := ⟨ruleMerge_meaning, ruleMerge_preserves⟩

/-- `(s · A) ⊗ B → s · (A ⊗ B)`. -/
def ruleKronLeft : Rule where
  name := "Scale floating (⊗, left)"
  Inst := MulInst
  lhs θ := .kron (.scale θ.s θ.A) θ.B
  rhs θ := .scale θ.s (.kron θ.A θ.B)
  side _ _ := True

theorem ruleKronLeft_meaning : ruleKronLeft.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleKronLeft, den_kron_entry, den_scale_entry, den_scale_rows,
      den_scale_cols, mul_assoc]

theorem ruleKronLeft_preserves : ruleKronLeft.PreservesTypes := by
  intro θ ρ _ hwt
  exact hwt

theorem ruleKronLeft_sound : ruleKronLeft.Sound :=
  ⟨ruleKronLeft_meaning, ruleKronLeft_preserves⟩

/-- `A ⊗ (s · B) → s · (A ⊗ B)`. -/
def ruleKronRight : Rule where
  name := "Scale floating (⊗, right)"
  Inst := MulInst
  lhs θ := .kron θ.A (.scale θ.s θ.B)
  rhs θ := .scale θ.s (.kron θ.A θ.B)
  side _ _ := True

theorem ruleKronRight_meaning : ruleKronRight.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleKronRight, den_kron_entry, den_scale_entry]
    ring

theorem ruleKronRight_preserves : ruleKronRight.PreservesTypes := by
  intro θ ρ _ hwt
  exact hwt

theorem ruleKronRight_sound : ruleKronRight.Sound :=
  ⟨ruleKronRight_meaning, ruleKronRight_preserves⟩

/-- `⊕ x. (s · A(x)) → s · (⊕ x. A(x))`, with `s` independent of `x`. -/
def ruleDSum : Rule where
  name := "Scale floating (⊕)"
  Inst := SumInst
  lhs θ := .dsum θ.τ θ.rows θ.cols fun x => .scale θ.s (θ.A x)
  rhs θ := .scale θ.s (.dsum θ.τ θ.rows θ.cols θ.A)
  side _ _ := True

theorem ruleDSum_meaning : ruleDSum.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleDSum, den_scale_entry, den_dsum_entry]
    split_ifs <;> simp only [mul_zero]

theorem ruleDSum_preserves : ruleDSum.PreservesTypes := by
  intro θ ρ _ hwt
  exact hwt

theorem ruleDSum_sound : ruleDSum.Sound := ⟨ruleDSum_meaning, ruleDSum_preserves⟩

end Marble.Rules.ScaleFloating
