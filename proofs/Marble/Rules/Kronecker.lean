import Marble.Rules.Reduction.IdentityRemoval
import Marble.Rules.Reduction.KroneckerSplit

/-! Forward identities for Kronecker products of comprehensions and identity-padded products. -/

namespace Marble.Rules.Kronecker

/-- The Kronecker product of two comprehensions is the comprehension of their entrywise product on the
concatenated shapes. -/
noncomputable def merge : Rule where
  name := "Kronecker merge"
  Inst := KroneckerSplit.Inst
  lhs := KroneckerSplit.rule.rhs
  rhs := KroneckerSplit.rule.lhs
  side := KroneckerSplit.rule.side

theorem merge_sound : merge.Sound :=
  ⟨fun θ ρ _ _ => KroneckerSplit.den_kron_comp ρ θ.σ₁ θ.σ₂ θ.τ₁ θ.τ₂ θ.f θ.g,
    fun _ _ _ _ => trivial⟩

/-- In particular, the Kronecker product of identities is the identity on the concatenated shape. -/
theorem den_kron_ident (ρ : Env) (σ τ : Shape) :
    den ρ (.kron (.ident σ) (.ident τ)) = den ρ (.ident (σ ++ τ)) := by
  unfold Term.ident
  rw [KroneckerSplit.den_kron_comp]
  congr 2
  funext ρ' u v
  rw [bracket_mul_bracket]
  congr 1
  exact propext ⟨fun ⟨ht, hd⟩ => by
    rw [← List.take_append_drop σ.length u, ht, hd, List.take_append_drop],
    fun h => by simp only [h, and_self]⟩

/-- The mixed-product identity for Kronecker products. The inner index splits into the two inner indices. -/
theorem den_kron_mul (ρ : Env) (A B C D : Term) (h : (den ρ A).cols = (den ρ B).rows) :
    den ρ (.kron (.mul A B) (.mul C D)) = den ρ (.mul (.kron A C) (.kron B D)) := by
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_kron_entry, den_mul_rows, den_mul_cols, den_mul_entry, den_kron_cols]
    rw [Finset.sum_mul_sum, sum_indices_append]
    apply Finset.sum_congr rfl
    intro a ha
    apply Finset.sum_congr rfl
    intro c _
    simp only [← h, ← length_of_mem_indices ha, List.take_left, List.drop_left]
    ring

private theorem den_kron_congr {ρ : Env} {A A' B B' : Term}
    (hA : den ρ A = den ρ A') (hB : den ρ B = den ρ B') :
    den ρ (.kron A B) = den ρ (.kron A' B') := by
  simp only [den, hA, hB]

/-- The padding shapes and the two factors of a matrix product. -/
structure Padding where
  left : Shape
  right : Shape
  A : Term
  B : Term

/-- Identity padding distributes over a matrix product. -/
noncomputable def paddedProduct : Rule where
  name := "Identity-padded product"
  Inst := Padding
  lhs θ := .kron (.ident θ.left) (.kron (.mul θ.A θ.B) (.ident θ.right))
  rhs θ := .mul (.kron (.ident θ.left) (.kron θ.A (.ident θ.right)))
    (.kron (.ident θ.left) (.kron θ.B (.ident θ.right)))
  side _ _ := True

theorem paddedProduct_sound : paddedProduct.Sound := by
  constructor
  · intro θ ρ _ hw
    obtain ⟨_, _, hmid⟩ := wt_mul_elim (wt_kron_elim (wt_kron_elim hw).2).1
    have ident_mul (σ : Shape) :
        den ρ (.mul (.ident σ) (.ident σ)) = den ρ (.ident σ) :=
      IdentityRemoval.ruleLeft_sound.1 ⟨σ, .ident σ⟩ ρ trivial
        (wt_mul_intro trivial trivial rfl)
    have left_mid : (den ρ (.ident θ.left)).cols = (den ρ (.ident θ.left)).rows := rfl
    change den ρ (.kron (.ident θ.left) (.kron (.mul θ.A θ.B) (.ident θ.right))) =
      den ρ (.mul (.kron (.ident θ.left) (.kron θ.A (.ident θ.right)))
        (.kron (.ident θ.left) (.kron θ.B (.ident θ.right))))
    rw [← den_kron_mul ρ _ _ _ _ left_mid]
    exact den_kron_congr (ident_mul θ.left).symm
      ((den_kron_congr rfl (ident_mul θ.right).symm).trans (den_kron_mul ρ _ _ _ _ hmid))
  · intro θ ρ _ hw
    obtain ⟨ha, hb, hmid⟩ := wt_mul_elim (wt_kron_elim (wt_kron_elim hw).2).1
    refine wt_mul_intro (wt_kron_intro trivial (wt_kron_intro ha trivial))
      (wt_kron_intro trivial (wt_kron_intro hb trivial)) ?_
    simp only [den_kron_cols, den_kron_rows, Term.ident, den_comp_cols, den_comp_rows, hmid]

end Marble.Rules.Kronecker
