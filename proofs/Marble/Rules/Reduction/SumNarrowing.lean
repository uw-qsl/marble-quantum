import Marble.Rewriting.Rule
import Marble.Rules.Regrouping

/-!
# Sum narrowing

An operand that does not read the summation variable `x` moves out of the sum:

* `Σ_x (A(x) @ B)  →  (Σ_x A(x)) @ B`, and on the other side, `Σ_x (A @ B(x))  →  A @ (Σ_x B(x))`;
* `Σ_x (A(x) ⊗ B)  →  (Σ_x A(x)) ⊗ B`;
* `Σ_{x ∈ σ} A  →  |σ| · A` when `A` does not read `x`, where `|σ|` is the number of indices of `σ`.

"Does not read `x`" is expressed by the operand not being a function of `x`. The other side conditions are facts about
types. They say that the shapes written on the new `Σ` (and on the old one) are the shapes of the operands, and that
the operand taken out is well-typed. The shape `mid` written on the new `Σ` appears only on the right side, so it must
be given; the operand's well-typedness and its other shapes follow from the left side being well-typed when `x`
ranges over at least one index, and are stated so that the rule is sound and keeps forms well-typed even when `x`
ranges over no index at all.
-/

namespace Marble.Rules.SumNarrowing

/-- `Σ_x (A(x) @ B)` with `B` not reading `x`. -/
structure MulLeftInst where
  /-- The shape `τ` that `x` ranges over. -/
  τ : Shape
  /-- The shapes of the rows of `A(x)`, of the columns of `A(x)` (= rows of `B`), and of the columns of `B`. -/
  rows : Shape
  mid : Shape
  cols : Shape
  A : Index → Term
  B : Term

/-- `Σ_x (A(x) @ B)  →  (Σ_x A(x)) @ B`. -/
noncomputable def ruleMulLeft : Rule where
  name := "Sum narrowing (@, right operand out)"
  Inst := MulLeftInst
  lhs θ := .sum θ.τ θ.rows θ.cols fun x => .mul (θ.A x) θ.B
  rhs θ := .mul (.sum θ.τ θ.rows θ.mid θ.A) θ.B
  side θ ρ := (den ρ θ.B).rows = θ.mid.eval ρ ∧ (den ρ θ.B).cols = θ.cols.eval ρ ∧
    WellTyped ρ θ.B

theorem ruleMulLeft_meaning : ruleMulLeft.PreservesMeaning := by
  intro θ ρ hside hwt
  obtain ⟨hB1, hB2, -⟩ := hside
  have hwt' : WellTyped ρ (.sum θ.τ θ.rows θ.cols fun x => .mul (θ.A x) θ.B) := hwt
  have hmid : ∀ x ∈ indices (θ.τ.eval ρ), (den ρ (θ.A x)).cols = θ.mid.eval ρ := by
    intro x hx
    obtain ⟨hW, _, _⟩ := hwt' x hx
    obtain ⟨_, _, hc⟩ := hW
    rw [hc, hB1]
  show den ρ (.sum θ.τ θ.rows θ.cols fun x => .mul (θ.A x) θ.B) =
    den ρ (.mul (.sum θ.τ θ.rows θ.mid θ.A) θ.B)
  refine Mat.ext ?_ ?_ ?_
  · simp only [den_sum_rows, den_mul_rows]
  · simp only [den_sum_cols, den_mul_cols, hB2]
  · funext u v
    simp only [den_sum_entry, den_mul_entry, den_sum_cols]
    have h1 : ∀ x ∈ indices (θ.τ.eval ρ),
        ∑ w ∈ indices (den ρ (θ.A x)).cols, (den ρ (θ.A x)).entry u w * (den ρ θ.B).entry w v =
          ∑ w ∈ indices (θ.mid.eval ρ), (den ρ (θ.A x)).entry u w * (den ρ θ.B).entry w v :=
      fun x hx => by rw [hmid x hx]
    rw [Finset.sum_congr rfl h1, Finset.sum_comm]
    simp only [Finset.sum_mul]

/-- `Σ_x (A @ B(x))` with `A` not reading `x`. -/
structure MulRightInst where
  /-- The shape `τ` that `x` ranges over. -/
  τ : Shape
  /-- The shapes of the rows of `A`, of the columns of `A` (= rows of `B(x)`), and of the columns of `B(x)`. -/
  rows : Shape
  mid : Shape
  cols : Shape
  A : Term
  B : Index → Term

/-- `Σ_x (A @ B(x))  →  A @ (Σ_x B(x))`. -/
noncomputable def ruleMulRight : Rule where
  name := "Sum narrowing (@, left operand out)"
  Inst := MulRightInst
  lhs θ := .sum θ.τ θ.rows θ.cols fun x => .mul θ.A (θ.B x)
  rhs θ := .mul θ.A (.sum θ.τ θ.mid θ.cols θ.B)
  side θ ρ := (den ρ θ.A).rows = θ.rows.eval ρ ∧ (den ρ θ.A).cols = θ.mid.eval ρ ∧
    WellTyped ρ θ.A

theorem ruleMulRight_meaning : ruleMulRight.PreservesMeaning := by
  intro θ ρ hside _
  obtain ⟨hA1, _, -⟩ := hside
  show den ρ (.sum θ.τ θ.rows θ.cols fun x => .mul θ.A (θ.B x)) =
    den ρ (.mul θ.A (.sum θ.τ θ.mid θ.cols θ.B))
  refine Mat.ext ?_ ?_ ?_
  · simp only [den_sum_rows, den_mul_rows, hA1]
  · simp only [den_sum_cols, den_mul_cols]
  · funext u v
    simp only [den_sum_entry, den_mul_entry]
    rw [Finset.sum_comm]
    simp only [Finset.mul_sum]

/-- `Σ_x (A(x) ⊗ B)` with `B` not reading `x`. -/
structure KronInst where
  /-- The shape `τ` that `x` ranges over. -/
  τ : Shape
  /-- The shapes of the rows and columns of `A(x)` and of `B`. -/
  rowsA : Shape
  colsA : Shape
  rowsB : Shape
  colsB : Shape
  A : Index → Term
  B : Term

/-- `Σ_x (A(x) ⊗ B)  →  (Σ_x A(x)) ⊗ B`. -/
noncomputable def ruleKron : Rule where
  name := "Sum narrowing (⊗)"
  Inst := KronInst
  lhs θ := .sum θ.τ (θ.rowsA ++ θ.rowsB) (θ.colsA ++ θ.colsB) fun x => .kron (θ.A x) θ.B
  rhs θ := .kron (.sum θ.τ θ.rowsA θ.colsA θ.A) θ.B
  side θ ρ := (den ρ θ.B).rows = θ.rowsB.eval ρ ∧ (den ρ θ.B).cols = θ.colsB.eval ρ ∧
    WellTyped ρ θ.B

theorem ruleKron_meaning : ruleKron.PreservesMeaning := by
  intro θ ρ hside hwt
  obtain ⟨hB1, hB2, -⟩ := hside
  have hwt' : WellTyped ρ (.sum θ.τ (θ.rowsA ++ θ.rowsB) (θ.colsA ++ θ.colsB) fun x => .kron (θ.A x) θ.B) :=
    hwt
  have hlen : ∀ x ∈ indices (θ.τ.eval ρ), (den ρ (θ.A x)).rows.length = θ.rowsA.length ∧
      (den ρ (θ.A x)).cols.length = θ.colsA.length := by
    intro x hx
    obtain ⟨_, hr, hc⟩ := hwt' x hx
    simp only [den_kron_rows, den_kron_cols, Shape.eval_append, hB1, hB2] at hr hc
    have hr' := List.append_cancel_right hr
    have hc' := List.append_cancel_right hc
    exact ⟨by rw [hr', Shape.length_eval], by rw [hc', Shape.length_eval]⟩
  show den ρ (.sum θ.τ (θ.rowsA ++ θ.rowsB) (θ.colsA ++ θ.colsB) fun x => .kron (θ.A x) θ.B) =
    den ρ (.kron (.sum θ.τ θ.rowsA θ.colsA θ.A) θ.B)
  refine Mat.ext ?_ ?_ ?_
  · simp only [den_sum_rows, den_kron_rows, hB1, Shape.eval_append]
  · simp only [den_sum_cols, den_kron_cols, hB2, Shape.eval_append]
  · funext u v
    simp only [den_sum_entry, den_kron_entry, den_sum_rows, den_sum_cols, Shape.length_eval]
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro x hx
    obtain ⟨hL, hK⟩ := hlen x hx
    rw [hL, hK]

/-- `Σ_{x ∈ σ} A` with `A` not reading `x`. -/
structure ConstInst where
  /-- The shape `σ` that `x` ranges over. -/
  σ : Shape
  /-- The shapes of the rows and columns of `A`. -/
  rows : Shape
  cols : Shape
  A : Term

/-- `Σ_{x ∈ σ} A  →  |σ| · A`. -/
noncomputable def ruleConst : Rule where
  name := "Sum narrowing (constant body)"
  Inst := ConstInst
  lhs θ := .sum θ.σ θ.rows θ.cols fun _ => θ.A
  rhs θ := .scale (fun ρ => ((indices (θ.σ.eval ρ)).card : ℂ)) θ.A
  side θ ρ := (den ρ θ.A).rows = θ.rows.eval ρ ∧ (den ρ θ.A).cols = θ.cols.eval ρ ∧
    WellTyped ρ θ.A

theorem ruleConst_meaning : ruleConst.PreservesMeaning := by
  intro θ ρ hside _
  obtain ⟨hA1, hA2, -⟩ := hside
  show den ρ (.sum θ.σ θ.rows θ.cols fun _ => θ.A) =
    den ρ (.scale (fun ρ => ((indices (θ.σ.eval ρ)).card : ℂ)) θ.A)
  refine Mat.ext ?_ ?_ ?_
  · rw [den_sum_rows, den_scale_rows, hA1]
  · rw [den_sum_cols, den_scale_cols, hA2]
  · funext u v
    simp only [den_sum_entry, den_scale_entry, Finset.sum_const, nsmul_eq_mul]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleMulLeft_preserves : ruleMulLeft.PreservesTypes := by
  intro θ ρ hside hwt
  obtain ⟨hB1, -, hBwt⟩ := hside
  have hwt' : ∀ x ∈ indices (θ.τ.eval ρ), WellTyped ρ (.mul (θ.A x) θ.B) ∧
      (den ρ (.mul (θ.A x) θ.B)).rows = θ.rows.eval ρ ∧
      (den ρ (.mul (θ.A x) θ.B)).cols = θ.cols.eval ρ := hwt
  have hA : WellTyped ρ (.sum θ.τ θ.rows θ.mid θ.A) := by
    show ∀ x ∈ indices (θ.τ.eval ρ), WellTyped ρ (θ.A x) ∧
      (den ρ (θ.A x)).rows = θ.rows.eval ρ ∧ (den ρ (θ.A x)).cols = θ.mid.eval ρ
    intro x hx
    obtain ⟨hW, hr, -⟩ := hwt' x hx
    rw [den_mul_rows] at hr
    simp only [WellTyped] at hW
    exact ⟨hW.1, hr, hW.2.2.trans hB1⟩
  show WellTyped ρ (.sum θ.τ θ.rows θ.mid θ.A) ∧ WellTyped ρ θ.B ∧
    (den ρ (.sum θ.τ θ.rows θ.mid θ.A)).cols = (den ρ θ.B).rows
  exact ⟨hA, hBwt, hB1.symm⟩

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleMulRight_preserves : ruleMulRight.PreservesTypes := by
  intro θ ρ hside hwt
  obtain ⟨-, hA2, hAwt⟩ := hside
  have hwt' : ∀ x ∈ indices (θ.τ.eval ρ), WellTyped ρ (.mul θ.A (θ.B x)) ∧
      (den ρ (.mul θ.A (θ.B x))).rows = θ.rows.eval ρ ∧
      (den ρ (.mul θ.A (θ.B x))).cols = θ.cols.eval ρ := hwt
  have hB : WellTyped ρ (.sum θ.τ θ.mid θ.cols θ.B) := by
    show ∀ x ∈ indices (θ.τ.eval ρ), WellTyped ρ (θ.B x) ∧
      (den ρ (θ.B x)).rows = θ.mid.eval ρ ∧ (den ρ (θ.B x)).cols = θ.cols.eval ρ
    intro x hx
    obtain ⟨hW, -, hc⟩ := hwt' x hx
    rw [den_mul_cols] at hc
    simp only [WellTyped] at hW
    exact ⟨hW.2.1, hW.2.2.symm.trans hA2, hc⟩
  show WellTyped ρ θ.A ∧ WellTyped ρ (.sum θ.τ θ.mid θ.cols θ.B) ∧
    (den ρ θ.A).cols = (den ρ (.sum θ.τ θ.mid θ.cols θ.B)).rows
  exact ⟨hAwt, hB, hA2⟩

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleKron_preserves : ruleKron.PreservesTypes := by
  intro θ ρ hside hwt
  obtain ⟨hB1, hB2, hBwt⟩ := hside
  have hwt' : ∀ x ∈ indices (θ.τ.eval ρ), WellTyped ρ (.kron (θ.A x) θ.B) ∧
      (den ρ (.kron (θ.A x) θ.B)).rows = Shape.eval (θ.rowsA ++ θ.rowsB) ρ ∧
      (den ρ (.kron (θ.A x) θ.B)).cols = Shape.eval (θ.colsA ++ θ.colsB) ρ := hwt
  have hA : WellTyped ρ (.sum θ.τ θ.rowsA θ.colsA θ.A) := by
    show ∀ x ∈ indices (θ.τ.eval ρ), WellTyped ρ (θ.A x) ∧
      (den ρ (θ.A x)).rows = θ.rowsA.eval ρ ∧ (den ρ (θ.A x)).cols = θ.colsA.eval ρ
    intro x hx
    obtain ⟨hW, hr, hc⟩ := hwt' x hx
    rw [den_kron_rows, Shape.eval_append, hB1] at hr
    rw [den_kron_cols, Shape.eval_append, hB2] at hc
    simp only [WellTyped] at hW
    exact ⟨hW.1, List.append_cancel_right hr, List.append_cancel_right hc⟩
  show WellTyped ρ (.sum θ.τ θ.rowsA θ.colsA θ.A) ∧ WellTyped ρ θ.B
  exact ⟨hA, hBwt⟩

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleConst_preserves : ruleConst.PreservesTypes := by
  intro θ ρ hside _
  obtain ⟨-, -, hAwt⟩ := hside
  exact hAwt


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
theorem ruleConst_sound : ruleConst.Sound := ⟨ruleConst_meaning, ruleConst_preserves⟩

/-- `Σ_x (A ⊗ B(x))`, with `A` independent of `x`. -/
structure KronLeftInst where
  τ : Shape
  rowsA : Shape
  colsA : Shape
  rowsB : Shape
  colsB : Shape
  A : Term
  B : Index → Term

/-- `Σ_x (A ⊗ B(x)) → A ⊗ (Σ_x B(x))`. -/
noncomputable def ruleKronLeft : Rule where
  name := "Sum narrowing (⊗, left operand out)"
  Inst := KronLeftInst
  lhs θ := .sum θ.τ (θ.rowsA ++ θ.rowsB) (θ.colsA ++ θ.colsB) fun x => .kron θ.A (θ.B x)
  rhs θ := .kron θ.A (.sum θ.τ θ.rowsB θ.colsB θ.B)
  side θ ρ := (den ρ θ.A).rows = θ.rowsA.eval ρ ∧ (den ρ θ.A).cols = θ.colsA.eval ρ ∧
    WellTyped ρ θ.A

theorem ruleKronLeft_meaning : ruleKronLeft.PreservesMeaning := by
  intro θ ρ hs _
  apply Mat.ext
  · simp [ruleKronLeft, hs.1]
  · simp [ruleKronLeft, hs.2.1]
  · funext u v
    simp only [ruleKronLeft, den_sum_entry, den_kron_entry, Finset.mul_sum]

theorem ruleKronLeft_preserves : ruleKronLeft.PreservesTypes := by
  intro θ ρ hs hw
  refine ⟨hs.2.2, ?_⟩
  intro x hx
  obtain ⟨hW, hr, hc⟩ := hw x hx
  simp only [den_kron_rows, den_kron_cols, Shape.eval_append, hs.1, hs.2.1] at hr hc
  exact ⟨hW.2, List.append_cancel_left hr, List.append_cancel_left hc⟩

theorem ruleKronLeft_sound : ruleKronLeft.Sound := ⟨ruleKronLeft_meaning, ruleKronLeft_preserves⟩

/-- `⊕_x (A(x) ⊗ B) → (⊕_x A(x)) ⊗ B`, with `B` independent of `x`. -/
noncomputable def ruleDsumKron : Rule where
  name := "Sum narrowing (direct sum, tensor suffix)"
  Inst := KronInst
  lhs θ := .dsum θ.τ (θ.rowsA ++ θ.rowsB) (θ.colsA ++ θ.colsB) fun x => .kron (θ.A x) θ.B
  rhs θ := .kron (.dsum θ.τ θ.rowsA θ.colsA θ.A) θ.B
  side θ ρ := ruleKron.side θ ρ

theorem ruleDsumKron_meaning : ruleDsumKron.PreservesMeaning := by
  intro θ ρ hs hw
  have hA : ∀ x ∈ indices (θ.τ.eval ρ),
      (den ρ (θ.A x)).rows = θ.rowsA.eval ρ ∧ (den ρ (θ.A x)).cols = θ.colsA.eval ρ := by
    intro x hx
    obtain ⟨_, hr, hc⟩ := hw x hx
    simp only [den_kron_rows, den_kron_cols, Shape.eval_append, hs.1, hs.2.1] at hr hc
    exact ⟨List.append_cancel_right hr, List.append_cancel_right hc⟩
  apply Mat.ext
  · simp [ruleDsumKron, hs.1, List.append_assoc]
  · simp [ruleDsumKron, hs.2.1, List.append_assoc]
  · funext u v
    simp only [ruleDsumKron, den_dsum_entry, den_kron_entry, den_dsum_rows, den_dsum_cols,
      List.length_append, Shape.length_eval, Regrouping.regroup_take_take,
      Regrouping.regroup_drop_take, Regrouping.regroup_drop_drop]
    by_cases h : u.take θ.τ.length = v.take θ.τ.length ∧ u.take θ.τ.length ∈ indices (θ.τ.eval ρ)
    · simp only [ite_eq_left h, (hA _ h.2).1, (hA _ h.2).2, Shape.length_eval]
    · simp [h]

theorem ruleDsumKron_preserves : ruleDsumKron.PreservesTypes := by
  intro θ ρ hs hw
  -- Sum and direct sum impose exactly the same typing conditions on their families.
  exact ruleKron_preserves θ ρ hs hw

theorem ruleDsumKron_sound : ruleDsumKron.Sound := ⟨ruleDsumKron_meaning, ruleDsumKron_preserves⟩

/-- A constant direct sum is the tensor product of the identity on its index shape and its body. -/
noncomputable def ruleDsumConst : Rule where
  name := "Sum narrowing (constant direct sum)"
  Inst := ConstInst
  lhs θ := .dsum θ.σ θ.rows θ.cols fun _ => θ.A
  rhs θ := .kron (.ident θ.σ) θ.A
  side θ ρ := ruleConst.side θ ρ

theorem ruleDsumConst_meaning : ruleDsumConst.PreservesMeaning := by
  intro θ ρ hs _
  apply Mat.ext
  · simp [ruleDsumConst, Term.ident, hs.1]
  · simp [ruleDsumConst, Term.ident, hs.2.1]
  · funext u v
    simp only [ruleDsumConst, den_dsum_entry, den_kron_entry, Term.ident,
      den_comp_rows, den_comp_cols, den_comp_entry, Shape.length_eval]
    by_cases he : u.take θ.σ.length = v.take θ.σ.length
    · simp [he, bracket]
    · simp [he, bracket]

theorem ruleDsumConst_preserves : ruleDsumConst.PreservesTypes := by
  intro θ ρ hs _
  exact ⟨trivial, hs.2.2⟩

theorem ruleDsumConst_sound : ruleDsumConst.Sound := ⟨ruleDsumConst_meaning, ruleDsumConst_preserves⟩

end Marble.Rules.SumNarrowing
