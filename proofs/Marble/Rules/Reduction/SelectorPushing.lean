import Marble.Rewriting.Rule

/-!
# Selector pushing

A direct sum `⊕_t` (one block per value of `t`) moves inside products, and a direct sum of comprehensions becomes a
single comprehension:

* `⊕_t (A(t) @ B(t))  →  (⊕_t A(t)) @ (⊕_t B(t))`;
* `⊕_t (A(t) ⊗ B(t))  →  (⊕_t (A(t) ⊗ I)) @ (⊕_t (I ⊗ B(t)))`, and with the factors in the other order
  `(⊕_t (I ⊗ B(t))) @ (⊕_t (A(t) ⊗ I))`; in the first form the first `I` is the identity on the rows of
  `B(t)` and the second the identity on the columns of `A(t)`;
* `⊕_t ⟦ s(t) ⟧  →  ⟦ Σ_t [i₀ = t] · [t = j₀] · s(t) ⟧`, where `i₀` and `j₀` are the first parts of the row and
  column indices (the positions that hold `t`).

The side conditions only say that the shapes written on the new direct sums are the shapes of the blocks.
-/

namespace Marble.Rules.SelectorPushing

/-! ### Helper lemmas for the soundness proofs -/

/-- The entry of a block-diagonal sum at a row whose first part `a` is an index of `τ`. -/
theorem den_dsum_entry_left_split (ρ : Env) (τ r c : Shape) (M : Index → Term) {a : Index} (b v : Index)
    (ha : a ∈ indices (τ.eval ρ)) :
    (den ρ (.dsum τ r c M)).entry (a ++ b) v =
      if a = v.take τ.length ∧ a ∈ indices (τ.eval ρ) then (den ρ (M a)).entry b (v.drop τ.length)
      else 0 := by
  have hlen : a.length = τ.length := (length_of_mem_indices ha).trans (Shape.length_eval τ ρ)
  rw [den_dsum_entry, List.take_left' hlen, List.drop_left' hlen]

/-- The entry of a block-diagonal sum at a column whose first part `a` is an index of `τ`. -/
theorem den_dsum_entry_right_split (ρ : Env) (τ r c : Shape) (M : Index → Term) (u : Index) {a : Index}
    (b : Index) (ha : a ∈ indices (τ.eval ρ)) :
    (den ρ (.dsum τ r c M)).entry u (a ++ b) =
      if u.take τ.length = a ∧ u.take τ.length ∈ indices (τ.eval ρ) then
        (den ρ (M (u.take τ.length))).entry (u.drop τ.length) b
      else 0 := by
  have hlen : a.length = τ.length := (length_of_mem_indices ha).trans (Shape.length_eval τ ρ)
  rw [den_dsum_entry, List.take_left' hlen, List.drop_left' hlen]

/-- The product of two block-diagonal sums over the same shape `τ`: its entry is a sum over the middle index. -/
theorem den_mul_dsum_entry (ρ : Env) (τ r m c : Shape) (M N : Index → Term) (u v : Index) :
    (den ρ (.mul (.dsum τ r m M) (.dsum τ m c N))).entry u v =
      if u.take τ.length = v.take τ.length ∧ u.take τ.length ∈ indices (τ.eval ρ) then
        ∑ b ∈ indices (m.eval ρ), (den ρ (M (u.take τ.length))).entry (u.drop τ.length) b *
          (den ρ (N (u.take τ.length))).entry b (v.drop τ.length)
      else 0 := by
  rw [den_mul_entry, den_dsum_cols, sum_indices_append]
  by_cases h : u.take τ.length = v.take τ.length ∧ u.take τ.length ∈ indices (τ.eval ρ)
  · rw [if_pos h]
    refine (Finset.sum_eq_single (u.take τ.length) (fun a ha hne => ?_)
      (fun hn => absurd h.2 hn)).trans ?_
    · apply Finset.sum_eq_zero
      intro b _
      rw [den_dsum_entry_right_split ρ τ r m M u b ha,
        if_neg (show ¬(u.take τ.length = a ∧ u.take τ.length ∈ indices (τ.eval ρ)) from
          fun hh => hne hh.1.symm), zero_mul]
    · apply Finset.sum_congr rfl
      intro b _
      rw [den_dsum_entry_right_split ρ τ r m M u b h.2, den_dsum_entry_left_split ρ τ m c N b v h.2,
        if_pos (And.intro (rfl : u.take τ.length = u.take τ.length) h.2), if_pos h]
  · rw [if_neg h]
    apply Finset.sum_eq_zero
    intro a ha
    apply Finset.sum_eq_zero
    intro b _
    rw [den_dsum_entry_right_split ρ τ r m M u b ha, den_dsum_entry_left_split ρ τ m c N b v ha]
    by_cases h1 : u.take τ.length = a ∧ u.take τ.length ∈ indices (τ.eval ρ)
    · by_cases h2 : a = v.take τ.length ∧ a ∈ indices (τ.eval ρ)
      · exact (h ⟨h1.1.trans h2.1, h1.2⟩).elim
      · rw [if_neg h2, mul_zero]
    · rw [if_neg h1, zero_mul]

/-- The entry of a Kronecker product at a column index split as `v₁ ++ v₂`. -/
theorem den_kron_entry_right_split (ρ : Env) (A B : Term) (u v1 v2 : Index)
    (hv : v1.length = (den ρ A).cols.length) :
    (den ρ (.kron A B)).entry u (v1 ++ v2) =
      (den ρ A).entry (u.take (den ρ A).rows.length) v1 *
        (den ρ B).entry (u.drop (den ρ A).rows.length) v2 := by
  rw [den_kron_entry, List.take_left' hv, List.drop_left' hv]

/-- The entry of a Kronecker product at a row index split as `u₁ ++ u₂`. -/
theorem den_kron_entry_left_split (ρ : Env) (A B : Term) (u1 u2 v : Index)
    (hu : u1.length = (den ρ A).rows.length) :
    (den ρ (.kron A B)).entry (u1 ++ u2) v =
      (den ρ A).entry u1 (v.take (den ρ A).cols.length) *
        (den ρ B).entry u2 (v.drop (den ρ A).cols.length) := by
  rw [den_kron_entry, List.take_left' hu, List.drop_left' hu]

/-- The entry of an identity matrix on a shape. -/
theorem den_ident_entry (ρ : Env) (σ : Shape) (x y : Index) :
    (den ρ (Term.ident σ)).entry x y =
      if x ∈ indices (σ.eval ρ) ∧ y ∈ indices (σ.eval ρ) then bracket (x = y) else 0 :=
  den_comp_entry ρ σ σ (fun _ u v => bracket (u = v)) x y

/-- A sum over `t ∈ I` of a term that is nonzero only at `t = t0` and `t0 = v'` picks out one term. -/
theorem sum_selector (I : Finset Index) (t0 v' : Index) (g : Index → ℂ) (h : t0 ∈ I) :
    ∑ t ∈ I, bracket (t0 = t) * bracket (t = v') * g t = bracket (t0 = v') * g t0 := by
  rw [Finset.sum_eq_single t0]
  · rw [bracket_of_true (rfl : t0 = t0), one_mul]
  · intro t _ hne
    rw [bracket_of_false (show ¬(t0 = t) from fun h' => hne h'.symm), zero_mul, zero_mul]
  · intro hn
    exact absurd h hn

/-- The double sum that appears in the Kronecker sandwich: only the term `b₁ = w`, `b₂ = y` survives. -/
theorem sandwich_sum (C R : Finset Index) (a g : Index → ℂ) (y w : Index) :
    ∑ b1 ∈ C, ∑ b2 ∈ R,
        a b1 * (if y ∈ R ∧ b2 ∈ R then bracket (y = b2) else 0) *
          ((if b1 ∈ C ∧ w ∈ C then bracket (b1 = w) else 0) * g b2)
      = if w ∈ C ∧ y ∈ R then a w * g y else 0 := by
  by_cases hc : w ∈ C ∧ y ∈ R
  · rw [if_pos hc]
    refine (Finset.sum_eq_single w (fun b1 hb1 hne => ?_) (fun hn => absurd hc.1 hn)).trans ?_
    · apply Finset.sum_eq_zero
      intro b2 _
      rw [if_pos (And.intro hb1 hc.1), bracket_of_false (show ¬(b1 = w) from hne), zero_mul, mul_zero]
    · refine (Finset.sum_eq_single y (fun b2 hb2 hne => ?_) (fun hn => absurd hc.2 hn)).trans ?_
      · rw [if_pos (And.intro hc.2 hb2), bracket_of_false (show ¬(y = b2) from fun h => hne h.symm),
          mul_zero, zero_mul]
      · rw [if_pos (And.intro hc.2 hc.2), if_pos (And.intro hc.1 hc.1), bracket_of_true (rfl : y = y),
          bracket_of_true (rfl : w = w), mul_one, one_mul]
  · rw [if_neg hc]
    apply Finset.sum_eq_zero
    intro b1 _
    apply Finset.sum_eq_zero
    intro b2 _
    by_cases hw : w ∈ C
    · have hy : y ∉ R := fun hy => hc ⟨hw, hy⟩
      simp [hy]
    · simp [hw]

/-- The Kronecker sandwich: summing `(A ⊗ I) (I ⊗ B)` over the middle index gives `A ⊗ B`. -/
theorem kron_sandwich (ρ : Env) (A B : Term) (cA rB : Shape)
    (hA : WellTyped ρ A) (hB : WellTyped ρ B)
    (hAc : (den ρ A).cols = cA.eval ρ) (hBr : (den ρ B).rows = rB.eval ρ) (u v : Index) :
    ∑ b ∈ indices (cA.eval ρ ++ rB.eval ρ),
        (den ρ (.kron A (Term.ident rB))).entry u b * (den ρ (.kron (Term.ident cA) B)).entry b v
      = (den ρ (.kron A B)).entry u v := by
  have hlen : ∀ b1 ∈ indices (cA.eval ρ), b1.length = (den ρ A).cols.length := by
    intro b1 hb1
    rw [hAc]
    exact length_of_mem_indices hb1
  have hIrows : (den ρ (Term.ident cA)).rows = (den ρ A).cols := by
    rw [hAc]
    rfl
  have hIcols : (den ρ (Term.ident cA)).cols = (den ρ A).cols := by
    rw [hAc]
    rfl
  have hterm : ∀ b1 ∈ indices (cA.eval ρ), ∀ b2 ∈ indices (rB.eval ρ),
      (den ρ (.kron A (Term.ident rB))).entry u (b1 ++ b2) *
          (den ρ (.kron (Term.ident cA) B)).entry (b1 ++ b2) v =
        (den ρ A).entry (u.take (den ρ A).rows.length) b1 *
          (if u.drop (den ρ A).rows.length ∈ indices (rB.eval ρ) ∧ b2 ∈ indices (rB.eval ρ) then
            bracket (u.drop (den ρ A).rows.length = b2) else 0) *
          ((if b1 ∈ indices (cA.eval ρ) ∧ v.take (den ρ A).cols.length ∈ indices (cA.eval ρ) then
            bracket (b1 = v.take (den ρ A).cols.length) else 0) *
            (den ρ B).entry b2 (v.drop (den ρ A).cols.length)) := by
    intro b1 hb1 b2 _
    rw [den_kron_entry_right_split ρ A (Term.ident rB) u b1 b2 (hlen b1 hb1),
      den_kron_entry_left_split ρ (Term.ident cA) B b1 b2 v (by rw [hIrows]; exact hlen b1 hb1),
      hIcols, den_ident_entry, den_ident_entry]
  rw [sum_indices_append]
  refine Eq.trans (Finset.sum_congr rfl fun b1 hb1 => Finset.sum_congr rfl fun b2 hb2 =>
    hterm b1 hb1 b2 hb2) ?_
  rw [den_kron_entry]
  refine (sandwich_sum (indices (cA.eval ρ)) (indices (rB.eval ρ))
    (fun b1 => (den ρ A).entry (u.take (den ρ A).rows.length) b1)
    (fun b2 => (den ρ B).entry b2 (v.drop (den ρ A).cols.length))
    (u.drop (den ρ A).rows.length) (v.take (den ρ A).cols.length)).trans ?_
  by_cases hc : v.take (den ρ A).cols.length ∈ indices (cA.eval ρ) ∧
      u.drop (den ρ A).rows.length ∈ indices (rB.eval ρ)
  · rw [if_pos hc]
  · rw [if_neg hc]
    by_cases hw : v.take (den ρ A).cols.length ∈ indices (cA.eval ρ)
    · have hy : u.drop (den ρ A).rows.length ∉ indices (rB.eval ρ) := fun hy => hc ⟨hw, hy⟩
      have h0 : (den ρ B).entry (u.drop (den ρ A).rows.length) (v.drop (den ρ A).cols.length) = 0 :=
        WellTyped.entry_eq_zero_of_not_mem_rows hB (by rw [hBr]; exact hy)
      rw [h0, mul_zero]
    · have hI : indices (den ρ A).cols = indices (cA.eval ρ) := by rw [hAc]
      have h1 : (den ρ A).entry (u.take (den ρ A).rows.length) (v.take (den ρ A).cols.length) = 0 :=
        WellTyped.entry_eq_zero_of_not_mem_cols hA (by rw [hI]; exact hw)
      rw [h1, zero_mul]

/-- The double sum of the swapped Kronecker sandwich: only the term `b1 = y`, `b2 = w` survives. -/
theorem sandwich_sum_swap (C R : Finset Index) (a g : Index → ℂ) (y w : Index) :
    ∑ b1 ∈ C, ∑ b2 ∈ R,
        (if y ∈ C ∧ b1 ∈ C then bracket (y = b1) else 0) * g b2 *
          (a b1 * (if b2 ∈ R ∧ w ∈ R then bracket (b2 = w) else 0))
      = if y ∈ C ∧ w ∈ R then a y * g w else 0 := by
  by_cases hc : y ∈ C ∧ w ∈ R
  · rw [if_pos hc]
    refine (Finset.sum_eq_single y (fun b1 _ hne => ?_) (fun hn => absurd hc.1 hn)).trans ?_
    · apply Finset.sum_eq_zero
      intro b2 _
      rw [bracket_of_false (show ¬(y = b1) from fun h => hne h.symm), ite_self, zero_mul, zero_mul]
    · refine (Finset.sum_eq_single w (fun b2 hb2 hne => ?_) (fun hn => absurd hc.2 hn)).trans ?_
      · rw [if_pos (And.intro hb2 hc.2), bracket_of_false (show ¬(b2 = w) from hne), mul_zero, mul_zero]
      · rw [if_pos (And.intro hc.1 hc.1), if_pos (And.intro hc.2 hc.2), bracket_of_true (rfl : y = y),
          bracket_of_true (rfl : w = w)]
        ring
  · rw [if_neg hc]
    apply Finset.sum_eq_zero
    intro b1 _
    apply Finset.sum_eq_zero
    intro b2 _
    by_cases hy : y ∈ C
    · have hw : w ∉ R := fun hw => hc ⟨hy, hw⟩
      rw [if_neg (show ¬(b2 ∈ R ∧ w ∈ R) from fun h => hw h.2), mul_zero, mul_zero]
    · rw [if_neg (show ¬(y ∈ C ∧ b1 ∈ C) from fun h => hy h.1), zero_mul, zero_mul]

/-- The swapped Kronecker sandwich: summing `(I ⊗ B) (A ⊗ I)` over the middle index, which splits as an index of the
shape `rA` followed by one of the shape `cB`, gives `A ⊗ B`. -/
theorem kron_sandwich_swap (ρ : Env) (A B : Term) (rA cB : Shape)
    (hA : WellTyped ρ A) (hB : WellTyped ρ B)
    (hAr : (den ρ A).rows = rA.eval ρ) (hBc : (den ρ B).cols = cB.eval ρ) (u v : Index) :
    ∑ b ∈ indices (rA.eval ρ ++ cB.eval ρ),
        (den ρ (.kron (Term.ident rA) B)).entry u b * (den ρ (.kron A (Term.ident cB))).entry b v
      = (den ρ (.kron A B)).entry u v := by
  have hlen : ∀ a ∈ indices (rA.eval ρ), a.length = (den ρ A).rows.length := by
    intro a ha
    rw [hAr]
    exact length_of_mem_indices ha
  have hIc : ∀ σ : Shape, (den ρ (Term.ident σ)).cols = σ.eval ρ := fun σ => rfl
  have hIrows : (den ρ (Term.ident rA)).rows = (den ρ A).rows := by
    rw [hAr]
    rfl
  have hterm : ∀ a ∈ indices (rA.eval ρ), ∀ b ∈ indices (cB.eval ρ),
      (den ρ (.kron (Term.ident rA) B)).entry u (a ++ b) *
          (den ρ (.kron A (Term.ident cB))).entry (a ++ b) v =
        (if u.take (den ρ A).rows.length ∈ indices (rA.eval ρ) ∧ a ∈ indices (rA.eval ρ) then
            bracket (u.take (den ρ A).rows.length = a) else 0) *
          (den ρ B).entry (u.drop (den ρ A).rows.length) b *
          ((den ρ A).entry a (v.take (den ρ A).cols.length) *
            (if b ∈ indices (cB.eval ρ) ∧ v.drop (den ρ A).cols.length ∈ indices (cB.eval ρ) then
              bracket (b = v.drop (den ρ A).cols.length) else 0)) := by
    intro a ha b _
    have hv : a.length = (den ρ (Term.ident rA)).cols.length := by
      rw [hIc]
      exact length_of_mem_indices ha
    rw [den_kron_entry_right_split ρ (Term.ident rA) B u a b hv,
      den_kron_entry_left_split ρ A (Term.ident cB) a b v (hlen a ha), hIrows, den_ident_entry,
      den_ident_entry]
  rw [sum_indices_append]
  refine Eq.trans (Finset.sum_congr rfl fun a ha => Finset.sum_congr rfl fun b hb => hterm a ha b hb) ?_
  rw [den_kron_entry]
  refine (sandwich_sum_swap (indices (rA.eval ρ)) (indices (cB.eval ρ))
    (fun a => (den ρ A).entry a (v.take (den ρ A).cols.length))
    (fun b => (den ρ B).entry (u.drop (den ρ A).rows.length) b)
    (u.take (den ρ A).rows.length) (v.drop (den ρ A).cols.length)).trans ?_
  by_cases hc : u.take (den ρ A).rows.length ∈ indices (rA.eval ρ) ∧
      v.drop (den ρ A).cols.length ∈ indices (cB.eval ρ)
  · rw [if_pos hc]
  · rw [if_neg hc]
    by_cases hr : u.take (den ρ A).rows.length ∈ indices (rA.eval ρ)
    · have hcol : v.drop (den ρ A).cols.length ∉ indices (cB.eval ρ) := fun h => hc ⟨hr, h⟩
      have h0 : (den ρ B).entry (u.drop (den ρ A).rows.length) (v.drop (den ρ A).cols.length) = 0 :=
        WellTyped.entry_eq_zero_of_not_mem_cols hB (by rw [hBc]; exact hcol)
      rw [h0, mul_zero]
    · have hI : indices (den ρ A).rows = indices (rA.eval ρ) := by rw [hAr]
      have hrow : u.take (den ρ A).rows.length ∉ indices (den ρ A).rows := by
        rw [hI]
        exact hr
      have h1 : (den ρ A).entry (u.take (den ρ A).rows.length) (v.take (den ρ A).cols.length) = 0 :=
        WellTyped.entry_eq_zero_of_not_mem_rows hA hrow
      rw [h1, zero_mul]

/-- `⊕_t (A(t) @ B(t))`. -/
structure MulInst where
  /-- The shape `τ` that `t` ranges over. -/
  τ : Shape
  /-- The shapes of the rows of `A(t)`, of the columns of `A(t)` (= rows of `B(t)`), and of the columns of
  `B(t)`. -/
  rows : Shape
  mid : Shape
  cols : Shape
  A : Index → Term
  B : Index → Term

/-- `⊕_t (A(t) @ B(t))  →  (⊕_t A(t)) @ (⊕_t B(t))`. -/
noncomputable def ruleMul : Rule where
  name := "Selector pushing (@)"
  Inst := MulInst
  lhs θ := .dsum θ.τ θ.rows θ.cols fun t => .mul (θ.A t) (θ.B t)
  rhs θ := .mul (.dsum θ.τ θ.rows θ.mid θ.A) (.dsum θ.τ θ.mid θ.cols θ.B)
  side θ ρ := ∀ t ∈ indices (θ.τ.eval ρ), (den ρ (θ.A t)).cols = θ.mid.eval ρ

theorem ruleMul_meaning : ruleMul.PreservesMeaning := by
  intro θ ρ hside _
  have hside' : ∀ t ∈ indices (θ.τ.eval ρ), (den ρ (θ.A t)).cols = θ.mid.eval ρ := hside
  apply Mat.ext
  · simp [ruleMul]
  · simp [ruleMul]
  · funext u v
    show (den ρ (.dsum θ.τ θ.rows θ.cols fun t => .mul (θ.A t) (θ.B t))).entry u v =
      (den ρ (.mul (.dsum θ.τ θ.rows θ.mid θ.A) (.dsum θ.τ θ.mid θ.cols θ.B))).entry u v
    rw [den_mul_dsum_entry, den_dsum_entry]
    split_ifs with h
    · rw [den_mul_entry, hside' _ h.2]
    · rfl

/-- `⊕_t (A(t) ⊗ B(t))`. -/
structure KronInst where
  /-- The shape `τ` that `t` ranges over. -/
  τ : Shape
  /-- The shapes of the rows and columns of `A(t)` and of `B(t)`. -/
  rowsA : Shape
  colsA : Shape
  rowsB : Shape
  colsB : Shape
  A : Index → Term
  B : Index → Term

/-- `⊕_t (A(t) ⊗ B(t))  →  (⊕_t (A(t) ⊗ I)) @ (⊕_t (I ⊗ B(t)))`. -/
noncomputable def ruleKron : Rule where
  name := "Selector pushing (⊗)"
  Inst := KronInst
  lhs θ := .dsum θ.τ (θ.rowsA ++ θ.rowsB) (θ.colsA ++ θ.colsB) fun t => .kron (θ.A t) (θ.B t)
  rhs θ := .mul (.dsum θ.τ (θ.rowsA ++ θ.rowsB) (θ.colsA ++ θ.rowsB) fun t => .kron (θ.A t) (.ident θ.rowsB))
                (.dsum θ.τ (θ.colsA ++ θ.rowsB) (θ.colsA ++ θ.colsB) fun t => .kron (.ident θ.colsA) (θ.B t))
  side θ ρ := ∀ t ∈ indices (θ.τ.eval ρ),
    (den ρ (θ.A t)).rows = θ.rowsA.eval ρ ∧ (den ρ (θ.A t)).cols = θ.colsA.eval ρ ∧
    (den ρ (θ.B t)).rows = θ.rowsB.eval ρ ∧ (den ρ (θ.B t)).cols = θ.colsB.eval ρ

theorem ruleKron_meaning : ruleKron.PreservesMeaning := by
  intro θ ρ hside hwt
  have hside' : ∀ t ∈ indices (θ.τ.eval ρ), (den ρ (θ.A t)).rows = θ.rowsA.eval ρ ∧
      (den ρ (θ.A t)).cols = θ.colsA.eval ρ ∧ (den ρ (θ.B t)).rows = θ.rowsB.eval ρ ∧
      (den ρ (θ.B t)).cols = θ.colsB.eval ρ := hside
  have hwt' : ∀ t ∈ indices (θ.τ.eval ρ), WellTyped ρ (θ.A t) ∧ WellTyped ρ (θ.B t) := by
    intro t ht
    have h := hwt
    simp only [ruleKron, WellTyped] at h
    exact (h t ht).1
  apply Mat.ext
  · simp [ruleKron]
  · simp [ruleKron]
  · funext u v
    show (den ρ (.dsum θ.τ (θ.rowsA ++ θ.rowsB) (θ.colsA ++ θ.colsB) fun t => .kron (θ.A t) (θ.B t))).entry u v =
      (den ρ (.mul (.dsum θ.τ (θ.rowsA ++ θ.rowsB) (θ.colsA ++ θ.rowsB)
        fun t => .kron (θ.A t) (.ident θ.rowsB))
        (.dsum θ.τ (θ.colsA ++ θ.rowsB) (θ.colsA ++ θ.colsB) fun t => .kron (.ident θ.colsA) (θ.B t)))).entry u v
    rw [den_mul_dsum_entry, den_dsum_entry]
    split_ifs with h
    · rw [Shape.eval_append]
      exact (kron_sandwich ρ (θ.A (u.take θ.τ.length)) (θ.B (u.take θ.τ.length)) θ.colsA θ.rowsB
        (hwt' _ h.2).1 (hwt' _ h.2).2 (hside' _ h.2).2.1 (hside' _ h.2).2.2.1
        (u.drop θ.τ.length) (v.drop θ.τ.length)).symm
    · rfl

/-- `⊕_t (A(t) ⊗ B(t))  →  (⊕_t (I ⊗ B(t))) @ (⊕_t (A(t) ⊗ I))`, the same split with the factors in the other order;
here the first `I` is the identity on the rows of `A(t)` and the second the identity on the columns of `B(t)`. -/
noncomputable def ruleKronSwap : Rule where
  name := "Selector pushing (⊗, other order)"
  Inst := KronInst
  lhs θ := .dsum θ.τ (θ.rowsA ++ θ.rowsB) (θ.colsA ++ θ.colsB) fun t => .kron (θ.A t) (θ.B t)
  rhs θ := .mul (.dsum θ.τ (θ.rowsA ++ θ.rowsB) (θ.rowsA ++ θ.colsB) fun t => .kron (.ident θ.rowsA) (θ.B t))
                (.dsum θ.τ (θ.rowsA ++ θ.colsB) (θ.colsA ++ θ.colsB) fun t => .kron (θ.A t) (.ident θ.colsB))
  side θ ρ := ∀ t ∈ indices (θ.τ.eval ρ),
    (den ρ (θ.A t)).rows = θ.rowsA.eval ρ ∧ (den ρ (θ.A t)).cols = θ.colsA.eval ρ ∧
    (den ρ (θ.B t)).rows = θ.rowsB.eval ρ ∧ (den ρ (θ.B t)).cols = θ.colsB.eval ρ

theorem ruleKronSwap_meaning : ruleKronSwap.PreservesMeaning := by
  intro θ ρ hside hwt
  have hside' : ∀ t ∈ indices (θ.τ.eval ρ), (den ρ (θ.A t)).rows = θ.rowsA.eval ρ ∧
      (den ρ (θ.A t)).cols = θ.colsA.eval ρ ∧ (den ρ (θ.B t)).rows = θ.rowsB.eval ρ ∧
      (den ρ (θ.B t)).cols = θ.colsB.eval ρ := hside
  have hwt' : ∀ t ∈ indices (θ.τ.eval ρ), WellTyped ρ (θ.A t) ∧ WellTyped ρ (θ.B t) := by
    intro t ht
    have h := hwt
    simp only [ruleKronSwap, WellTyped] at h
    exact (h t ht).1
  apply Mat.ext
  · simp [ruleKronSwap]
  · simp [ruleKronSwap]
  · funext u v
    show (den ρ (.dsum θ.τ (θ.rowsA ++ θ.rowsB) (θ.colsA ++ θ.colsB) fun t => .kron (θ.A t) (θ.B t))).entry u v =
      (den ρ (.mul (.dsum θ.τ (θ.rowsA ++ θ.rowsB) (θ.rowsA ++ θ.colsB)
        fun t => .kron (.ident θ.rowsA) (θ.B t))
        (.dsum θ.τ (θ.rowsA ++ θ.colsB) (θ.colsA ++ θ.colsB) fun t => .kron (θ.A t) (.ident θ.colsB)))).entry u v
    rw [den_mul_dsum_entry, den_dsum_entry]
    split_ifs with h
    · rw [Shape.eval_append]
      exact (kron_sandwich_swap ρ (θ.A (u.take θ.τ.length)) (θ.B (u.take θ.τ.length)) θ.rowsA θ.colsB
        (hwt' _ h.2).1 (hwt' _ h.2).2 (hside' _ h.2).1 (hside' _ h.2).2.2.2
        (u.drop θ.τ.length) (v.drop θ.τ.length)).symm
    · rfl

/-- `⊕_t ⟦ s(t) ⟧`. -/
structure CompInst where
  /-- The shape `τ` that `t` ranges over. -/
  τ : Shape
  /-- The shapes of the rows and columns of each block. -/
  rows : Shape
  cols : Shape
  /-- The entry formula of the block for `t`. -/
  s : Index → EntryFormula

/-- `⊕_t ⟦ s(t) ⟧  →  ⟦ Σ_t [i₀ = t] · [t = j₀] · s(t) ⟧`. Here `i₀` is the first `|τ|` positions of the row index
and the block's row is the rest; likewise for the column. No side condition. -/
noncomputable def ruleComp : Rule where
  name := "Selector pushing (comprehension)"
  Inst := CompInst
  lhs θ := .dsum θ.τ θ.rows θ.cols fun t => .comp θ.rows θ.cols (θ.s t)
  rhs θ := .comp (θ.τ ++ θ.rows) (θ.τ ++ θ.cols) fun ρ u v =>
    ∑ t ∈ indices (θ.τ.eval ρ),
      bracket (u.take θ.τ.length = t) * bracket (t = v.take θ.τ.length) *
        θ.s t ρ (u.drop θ.τ.length) (v.drop θ.τ.length)
  side _ _ := True

theorem ruleComp_meaning : ruleComp.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · simp [ruleComp]
  · simp [ruleComp]
  · funext u v
    show (den ρ (.dsum θ.τ θ.rows θ.cols fun t => .comp θ.rows θ.cols (θ.s t))).entry u v =
      (den ρ (.comp (θ.τ ++ θ.rows) (θ.τ ++ θ.cols) fun ρ' u' v' =>
        ∑ t ∈ indices (θ.τ.eval ρ'), bracket (u'.take θ.τ.length = t) *
          bracket (t = v'.take θ.τ.length) * θ.s t ρ' (u'.drop θ.τ.length) (v'.drop θ.τ.length))).entry u v
    simp only [den_dsum_entry, den_comp_entry]
    by_cases hC : u ∈ indices ((θ.τ ++ θ.rows).eval ρ) ∧ v ∈ indices ((θ.τ ++ θ.cols).eval ρ)
    · rw [if_pos hC]
      have hC' := hC
      simp only [Shape.eval_append, mem_indices_append, Shape.length_eval] at hC'
      obtain ⟨⟨hu1, hu2⟩, hv1, hv2⟩ := hC'
      rw [sum_selector (indices (θ.τ.eval ρ)) (u.take θ.τ.length) (v.take θ.τ.length) _ hu1]
      by_cases hP : u.take θ.τ.length = v.take θ.τ.length
      · rw [if_pos (And.intro hP hu1), if_pos (And.intro hu2 hv2), bracket_of_true hP, one_mul]
      · rw [if_neg (show ¬(u.take θ.τ.length = v.take θ.τ.length ∧
            u.take θ.τ.length ∈ indices (θ.τ.eval ρ)) from fun h => hP h.1),
          bracket_of_false hP, zero_mul]
    · rw [if_neg hC]
      by_cases hP : u.take θ.τ.length = v.take θ.τ.length ∧ u.take θ.τ.length ∈ indices (θ.τ.eval ρ)
      · rw [if_pos hP]
        by_cases hcomp : u.drop θ.τ.length ∈ indices (θ.rows.eval ρ) ∧
            v.drop θ.τ.length ∈ indices (θ.cols.eval ρ)
        · exfalso
          apply hC
          simp only [Shape.eval_append, mem_indices_append, Shape.length_eval]
          exact ⟨⟨hP.2, hcomp.1⟩, by rw [← hP.1]; exact hP.2, hcomp.2⟩
        · rw [if_neg hcomp]
      · rw [if_neg hP]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleMul_preserves : ruleMul.PreservesTypes := by
  intro θ ρ hside hwt
  have hside' : ∀ t ∈ indices (θ.τ.eval ρ), (den ρ (θ.A t)).cols = θ.mid.eval ρ := hside
  have hL : ∀ t ∈ indices (θ.τ.eval ρ), WellTyped ρ (.mul (θ.A t) (θ.B t)) ∧
      (den ρ (.mul (θ.A t) (θ.B t))).rows = θ.rows.eval ρ ∧
      (den ρ (.mul (θ.A t) (θ.B t))).cols = θ.cols.eval ρ := hwt
  have hwt' : ∀ t ∈ indices (θ.τ.eval ρ), WellTyped ρ (θ.A t) ∧ WellTyped ρ (θ.B t) ∧
      (den ρ (θ.A t)).rows = θ.rows.eval ρ ∧ (den ρ (θ.B t)).cols = θ.cols.eval ρ ∧
      (den ρ (θ.A t)).cols = (den ρ (θ.B t)).rows := by
    intro t ht
    obtain ⟨hAB, hr, hc⟩ := hL t ht
    obtain ⟨hA, hB, hAB'⟩ := hAB
    rw [den_mul_rows] at hr
    rw [den_mul_cols] at hc
    exact ⟨hA, hB, hr, hc, hAB'⟩
  show WellTyped ρ (.mul (.dsum θ.τ θ.rows θ.mid θ.A) (.dsum θ.τ θ.mid θ.cols θ.B))
  refine And.intro ?_ (And.intro ?_ ?_)
  · intro t ht
    obtain ⟨hA, _, hr, _, _⟩ := hwt' t ht
    exact ⟨hA, hr, hside' t ht⟩
  · intro t ht
    obtain ⟨_, hB, _, hc, hAB⟩ := hwt' t ht
    exact ⟨hB, hAB.symm.trans (hside' t ht), hc⟩
  · rw [den_dsum_cols, den_dsum_rows]

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleKron_preserves : ruleKron.PreservesTypes := by
  intro θ ρ hside hwt
  have hside' : ∀ t ∈ indices (θ.τ.eval ρ), (den ρ (θ.A t)).rows = θ.rowsA.eval ρ ∧
      (den ρ (θ.A t)).cols = θ.colsA.eval ρ ∧ (den ρ (θ.B t)).rows = θ.rowsB.eval ρ ∧
      (den ρ (θ.B t)).cols = θ.colsB.eval ρ := hside
  have hL : ∀ t ∈ indices (θ.τ.eval ρ), WellTyped ρ (.kron (θ.A t) (θ.B t)) ∧
      (den ρ (.kron (θ.A t) (θ.B t))).rows = (θ.rowsA ++ θ.rowsB).eval ρ ∧
      (den ρ (.kron (θ.A t) (θ.B t))).cols = (θ.colsA ++ θ.colsB).eval ρ := hwt
  have hwt' : ∀ t ∈ indices (θ.τ.eval ρ), WellTyped ρ (θ.A t) ∧ WellTyped ρ (θ.B t) := by
    intro t ht
    obtain ⟨hAB, _, _⟩ := hL t ht
    obtain ⟨hA, hB⟩ := hAB
    exact ⟨hA, hB⟩
  have hIdRows : ∀ σ : Shape, (den ρ (Term.ident σ)).rows = σ.eval ρ := fun σ => rfl
  have hIdCols : ∀ σ : Shape, (den ρ (Term.ident σ)).cols = σ.eval ρ := fun σ => rfl
  have hX : ∀ t ∈ indices (θ.τ.eval ρ), WellTyped ρ (.kron (θ.A t) (.ident θ.rowsB)) ∧
      (den ρ (.kron (θ.A t) (.ident θ.rowsB))).rows = (θ.rowsA ++ θ.rowsB).eval ρ ∧
      (den ρ (.kron (θ.A t) (.ident θ.rowsB))).cols = (θ.colsA ++ θ.rowsB).eval ρ := by
    intro t ht
    obtain ⟨hA, _⟩ := hwt' t ht
    obtain ⟨hAr, hAc, _, _⟩ := hside' t ht
    refine ⟨And.intro hA True.intro, ?_, ?_⟩
    · rw [den_kron_rows, hIdRows, hAr, Shape.eval_append]
    · rw [den_kron_cols, hIdCols, hAc, Shape.eval_append]
  have hY : ∀ t ∈ indices (θ.τ.eval ρ), WellTyped ρ (.kron (.ident θ.colsA) (θ.B t)) ∧
      (den ρ (.kron (.ident θ.colsA) (θ.B t))).rows = (θ.colsA ++ θ.rowsB).eval ρ ∧
      (den ρ (.kron (.ident θ.colsA) (θ.B t))).cols = (θ.colsA ++ θ.colsB).eval ρ := by
    intro t ht
    obtain ⟨_, hB⟩ := hwt' t ht
    obtain ⟨_, _, hBr, hBc⟩ := hside' t ht
    refine ⟨And.intro True.intro hB, ?_, ?_⟩
    · rw [den_kron_rows, hIdRows, hBr, Shape.eval_append]
    · rw [den_kron_cols, hIdCols, hBc, Shape.eval_append]
  show WellTyped ρ (.mul (.dsum θ.τ (θ.rowsA ++ θ.rowsB) (θ.colsA ++ θ.rowsB)
      fun t => .kron (θ.A t) (.ident θ.rowsB))
    (.dsum θ.τ (θ.colsA ++ θ.rowsB) (θ.colsA ++ θ.colsB) fun t => .kron (.ident θ.colsA) (θ.B t)))
  refine And.intro ?_ (And.intro ?_ ?_)
  · exact hX
  · exact hY
  · rw [den_dsum_cols, den_dsum_rows]

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleComp_preserves : ruleComp.PreservesTypes := by
  intro θ ρ _ _
  exact True.intro


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleMul_sound : ruleMul.Sound := ⟨ruleMul_meaning, ruleMul_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleKron_sound : ruleKron.Sound := ⟨ruleKron_meaning, ruleKron_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleComp_sound : ruleComp.Sound := ⟨ruleComp_meaning, ruleComp_preserves⟩

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleKronSwap_preserves : ruleKronSwap.PreservesTypes := by
  intro θ ρ hside hwt
  have hside' : ∀ t ∈ indices (θ.τ.eval ρ), (den ρ (θ.A t)).rows = θ.rowsA.eval ρ ∧
      (den ρ (θ.A t)).cols = θ.colsA.eval ρ ∧ (den ρ (θ.B t)).rows = θ.rowsB.eval ρ ∧
      (den ρ (θ.B t)).cols = θ.colsB.eval ρ := hside
  have hL : ∀ t ∈ indices (θ.τ.eval ρ), WellTyped ρ (.kron (θ.A t) (θ.B t)) ∧
      (den ρ (.kron (θ.A t) (θ.B t))).rows = (θ.rowsA ++ θ.rowsB).eval ρ ∧
      (den ρ (.kron (θ.A t) (θ.B t))).cols = (θ.colsA ++ θ.colsB).eval ρ := hwt
  have hwt' : ∀ t ∈ indices (θ.τ.eval ρ), WellTyped ρ (θ.A t) ∧ WellTyped ρ (θ.B t) := by
    intro t ht
    obtain ⟨hAB, _, _⟩ := hL t ht
    obtain ⟨hA, hB⟩ := hAB
    exact ⟨hA, hB⟩
  have hIdRows : ∀ σ : Shape, (den ρ (Term.ident σ)).rows = σ.eval ρ := fun σ => rfl
  have hIdCols : ∀ σ : Shape, (den ρ (Term.ident σ)).cols = σ.eval ρ := fun σ => rfl
  have hX : ∀ t ∈ indices (θ.τ.eval ρ), WellTyped ρ (.kron (.ident θ.rowsA) (θ.B t)) ∧
      (den ρ (.kron (.ident θ.rowsA) (θ.B t))).rows = (θ.rowsA ++ θ.rowsB).eval ρ ∧
      (den ρ (.kron (.ident θ.rowsA) (θ.B t))).cols = (θ.rowsA ++ θ.colsB).eval ρ := by
    intro t ht
    obtain ⟨_, hB⟩ := hwt' t ht
    obtain ⟨_, _, hBr, hBc⟩ := hside' t ht
    refine ⟨And.intro True.intro hB, ?_, ?_⟩
    · rw [den_kron_rows, hIdRows, hBr, Shape.eval_append]
    · rw [den_kron_cols, hIdCols, hBc, Shape.eval_append]
  have hY : ∀ t ∈ indices (θ.τ.eval ρ), WellTyped ρ (.kron (θ.A t) (.ident θ.colsB)) ∧
      (den ρ (.kron (θ.A t) (.ident θ.colsB))).rows = (θ.rowsA ++ θ.colsB).eval ρ ∧
      (den ρ (.kron (θ.A t) (.ident θ.colsB))).cols = (θ.colsA ++ θ.colsB).eval ρ := by
    intro t ht
    obtain ⟨hA, _⟩ := hwt' t ht
    obtain ⟨hAr, hAc, _, _⟩ := hside' t ht
    refine ⟨And.intro hA True.intro, ?_, ?_⟩
    · rw [den_kron_rows, hAr, hIdRows, Shape.eval_append]
    · rw [den_kron_cols, hAc, hIdCols, Shape.eval_append]
  show WellTyped ρ (.mul (.dsum θ.τ (θ.rowsA ++ θ.rowsB) (θ.rowsA ++ θ.colsB)
      fun t => .kron (.ident θ.rowsA) (θ.B t))
    (.dsum θ.τ (θ.rowsA ++ θ.colsB) (θ.colsA ++ θ.colsB) fun t => .kron (θ.A t) (.ident θ.colsB)))
  refine And.intro ?_ (And.intro ?_ ?_)
  · exact hX
  · exact hY
  · rw [den_dsum_cols, den_dsum_rows]

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleKronSwap_sound : ruleKronSwap.Sound := ⟨ruleKronSwap_meaning, ruleKronSwap_preserves⟩

end Marble.Rules.SelectorPushing
