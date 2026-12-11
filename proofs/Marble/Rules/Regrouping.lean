import Marble.Rewriting.Rule

/-!
# Regrouping and reordering operands

The paper writes `+`, `@` and `⊗` as operations on any number of operands, and a rule applies to whichever operands
match its left side, not only to neighbours in one fixed bracketing. Here every operation has two operands, so these
rules regroup and reorder operands to bring the ones a rule needs next to each other:

* `A + B  →  B + A`;
* `(A + B) + C  →  A + (B + C)` and back;
* `(A @ B) @ C  →  A @ (B @ C)` and back;
* `(A ⊗ B) ⊗ C  →  A ⊗ (B ⊗ C)` and back.

Sums may be reordered; products and Kronecker products may only be regrouped. No side conditions.
-/

namespace Marble.Rules.Regrouping

/-- Two forms. -/
structure Inst2 where
  A : Term
  B : Term

/-- Three forms. -/
structure Inst3 where
  A : Term
  B : Term
  C : Term

/-- `A + B  →  B + A`. -/
def addComm : Rule where
  name := "Regrouping (+, order)"
  Inst := Inst2
  lhs θ := .add θ.A θ.B
  rhs θ := .add θ.B θ.A
  side _ _ := True

/-- `(A + B) + C  →  A + (B + C)`. -/
def addAssoc : Rule where
  name := "Regrouping (+, to the right)"
  Inst := Inst3
  lhs θ := .add (.add θ.A θ.B) θ.C
  rhs θ := .add θ.A (.add θ.B θ.C)
  side _ _ := True

/-- `A + (B + C)  →  (A + B) + C`. -/
def addAssocRev : Rule where
  name := "Regrouping (+, to the left)"
  Inst := Inst3
  lhs θ := .add θ.A (.add θ.B θ.C)
  rhs θ := .add (.add θ.A θ.B) θ.C
  side _ _ := True

/-- `(A @ B) @ C  →  A @ (B @ C)`. -/
def mulAssoc : Rule where
  name := "Regrouping (@, to the right)"
  Inst := Inst3
  lhs θ := .mul (.mul θ.A θ.B) θ.C
  rhs θ := .mul θ.A (.mul θ.B θ.C)
  side _ _ := True

/-- `A @ (B @ C)  →  (A @ B) @ C`. -/
def mulAssocRev : Rule where
  name := "Regrouping (@, to the left)"
  Inst := Inst3
  lhs θ := .mul θ.A (.mul θ.B θ.C)
  rhs θ := .mul (.mul θ.A θ.B) θ.C
  side _ _ := True

/-- `(A ⊗ B) ⊗ C  →  A ⊗ (B ⊗ C)`. -/
def kronAssoc : Rule where
  name := "Regrouping (⊗, to the right)"
  Inst := Inst3
  lhs θ := .kron (.kron θ.A θ.B) θ.C
  rhs θ := .kron θ.A (.kron θ.B θ.C)
  side _ _ := True

/-- `A ⊗ (B ⊗ C)  →  (A ⊗ B) ⊗ C`. -/
def kronAssocRev : Rule where
  name := "Regrouping (⊗, to the left)"
  Inst := Inst3
  lhs θ := .kron θ.A (.kron θ.B θ.C)
  rhs θ := .kron (.kron θ.A θ.B) θ.C
  side _ _ := True

theorem addComm_meaning : addComm.PreservesMeaning := by
  intro θ ρ _ hwt
  show den ρ (.add θ.A θ.B) = den ρ (.add θ.B θ.A)
  have hwt' : WellTyped ρ (.add θ.A θ.B) := hwt
  obtain ⟨_, _, hrows, hcols⟩ := wt_add_elim hwt'
  apply Mat.ext
  · exact hrows
  · exact hcols
  · funext u v
    simp only [den_add_entry]
    exact add_comm _ _

theorem addAssoc_meaning : addAssoc.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.add (.add θ.A θ.B) θ.C) = den ρ (.add θ.A (.add θ.B θ.C))
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_add_entry]
    exact add_assoc _ _ _

theorem addAssocRev_meaning : addAssocRev.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.add θ.A (.add θ.B θ.C)) = den ρ (.add (.add θ.A θ.B) θ.C)
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_add_entry]
    exact (add_assoc _ _ _).symm

theorem mulAssoc_meaning : mulAssoc.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.mul (.mul θ.A θ.B) θ.C) = den ρ (.mul θ.A (.mul θ.B θ.C))
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_mul_entry, den_mul_cols, Finset.sum_mul, Finset.mul_sum, mul_assoc]
    exact Finset.sum_comm

theorem mulAssocRev_meaning : mulAssocRev.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.mul θ.A (.mul θ.B θ.C)) = den ρ (.mul (.mul θ.A θ.B) θ.C)
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_mul_entry, den_mul_cols, Finset.sum_mul, Finset.mul_sum, mul_assoc]
    exact Finset.sum_comm

/-! The Kronecker rules split an index of `(A ⊗ B) ⊗ C` at the sizes of `A` and `B`. These facts about taking and
dropping the positions of an index with `m + n` positions are what the split needs. -/

theorem regroup_take_take (u : Index) (m n : ℕ) : (u.take (m + n)).take m = u.take m := by
  rw [List.take_take, Nat.min_eq_left (Nat.le_add_right m n)]

theorem regroup_drop_take (u : Index) (m n : ℕ) : (u.take (m + n)).drop m = (u.drop m).take n := by
  rw [List.drop_take, Nat.add_sub_cancel_left]

theorem regroup_drop_drop (u : Index) (m n : ℕ) : u.drop (m + n) = (u.drop m).drop n := by
  rw [List.drop_drop]

theorem kronAssoc_meaning : kronAssoc.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.kron (.kron θ.A θ.B) θ.C) = den ρ (.kron θ.A (.kron θ.B θ.C))
  apply Mat.ext
  · simp only [den_kron_rows, List.append_assoc]
  · simp only [den_kron_cols, List.append_assoc]
  · funext u v
    simp only [den_kron_entry, den_kron_rows, den_kron_cols, List.length_append,
      regroup_take_take, regroup_drop_take, regroup_drop_drop, mul_assoc]

theorem kronAssocRev_meaning : kronAssocRev.PreservesMeaning := by
  intro θ ρ _ _
  show den ρ (.kron θ.A (.kron θ.B θ.C)) = den ρ (.kron (.kron θ.A θ.B) θ.C)
  apply Mat.ext
  · simp only [den_kron_rows, List.append_assoc]
  · simp only [den_kron_cols, List.append_assoc]
  · funext u v
    simp only [den_kron_entry, den_kron_rows, den_kron_cols, List.length_append,
      regroup_take_take, regroup_drop_take, regroup_drop_drop, mul_assoc]

theorem addComm_preserves : addComm.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.add θ.A θ.B) := hwt
  obtain ⟨hA, hB, hrows, hcols⟩ := wt_add_elim hwt'
  exact wt_add_intro hB hA hrows.symm hcols.symm

theorem addAssoc_preserves : addAssoc.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.add (.add θ.A θ.B) θ.C) := hwt
  obtain ⟨hAB, hC, hrowsC, hcolsC⟩ := wt_add_elim hwt'
  obtain ⟨hA, hB, hrowsAB, hcolsAB⟩ := wt_add_elim hAB
  have hrowsC' : (den ρ θ.A).rows = (den ρ θ.C).rows := hrowsC
  have hcolsC' : (den ρ θ.A).cols = (den ρ θ.C).cols := hcolsC
  have hBC : WellTyped ρ (.add θ.B θ.C) :=
    wt_add_intro hB hC (hrowsAB.symm.trans hrowsC') (hcolsAB.symm.trans hcolsC')
  exact wt_add_intro hA hBC hrowsAB hcolsAB

theorem addAssocRev_preserves : addAssocRev.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.add θ.A (.add θ.B θ.C)) := hwt
  obtain ⟨hA, hBC, hrowsA, hcolsA⟩ := wt_add_elim hwt'
  obtain ⟨hB, hC, hrowsBC, hcolsBC⟩ := wt_add_elim hBC
  have hrowsA' : (den ρ θ.A).rows = (den ρ θ.B).rows := hrowsA
  have hcolsA' : (den ρ θ.A).cols = (den ρ θ.B).cols := hcolsA
  have hrowsB : (den ρ θ.B).rows = (den ρ θ.C).rows := hrowsBC
  have hcolsB : (den ρ θ.B).cols = (den ρ θ.C).cols := hcolsBC
  have hAB : WellTyped ρ (.add θ.A θ.B) := wt_add_intro hA hB hrowsA' hcolsA'
  exact wt_add_intro hAB hC (hrowsA'.trans hrowsB) (hcolsA'.trans hcolsB)

theorem mulAssoc_preserves : mulAssoc.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.mul (.mul θ.A θ.B) θ.C) := hwt
  obtain ⟨hAB, hC, hmid⟩ := wt_mul_elim hwt'
  obtain ⟨hA, hB, hmidAB⟩ := wt_mul_elim hAB
  have hmid' : (den ρ θ.B).cols = (den ρ θ.C).rows := hmid
  have hBC : WellTyped ρ (.mul θ.B θ.C) := wt_mul_intro hB hC hmid'
  exact wt_mul_intro hA hBC hmidAB

theorem mulAssocRev_preserves : mulAssocRev.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.mul θ.A (.mul θ.B θ.C)) := hwt
  obtain ⟨hA, hBC, hmid⟩ := wt_mul_elim hwt'
  obtain ⟨hB, hC, hmidBC⟩ := wt_mul_elim hBC
  have hmid' : (den ρ θ.A).cols = (den ρ θ.B).rows := hmid
  have hAB : WellTyped ρ (.mul θ.A θ.B) := wt_mul_intro hA hB hmid'
  have hmidBC' : (den ρ θ.B).cols = (den ρ θ.C).rows := hmidBC
  exact wt_mul_intro hAB hC hmidBC'

theorem kronAssoc_preserves : kronAssoc.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.kron (.kron θ.A θ.B) θ.C) := hwt
  obtain ⟨hAB, hC⟩ := wt_kron_elim hwt'
  obtain ⟨hA, hB⟩ := wt_kron_elim hAB
  exact wt_kron_intro hA (wt_kron_intro hB hC)

theorem kronAssocRev_preserves : kronAssocRev.PreservesTypes := by
  intro θ ρ _ hwt
  have hwt' : WellTyped ρ (.kron θ.A (.kron θ.B θ.C)) := hwt
  obtain ⟨hA, hBC⟩ := wt_kron_elim hwt'
  obtain ⟨hB, hC⟩ := wt_kron_elim hBC
  exact wt_kron_intro (wt_kron_intro hA hB) hC

/-! Each regrouping rule is sound: on a well-typed left side, the right side is well-typed and denotes the same
matrix. -/

theorem addComm_sound : addComm.Sound := ⟨addComm_meaning, addComm_preserves⟩
theorem addAssoc_sound : addAssoc.Sound := ⟨addAssoc_meaning, addAssoc_preserves⟩
theorem addAssocRev_sound : addAssocRev.Sound := ⟨addAssocRev_meaning, addAssocRev_preserves⟩
theorem mulAssoc_sound : mulAssoc.Sound := ⟨mulAssoc_meaning, mulAssoc_preserves⟩
theorem mulAssocRev_sound : mulAssocRev.Sound := ⟨mulAssocRev_meaning, mulAssocRev_preserves⟩
theorem kronAssoc_sound : kronAssoc.Sound := ⟨kronAssoc_meaning, kronAssoc_preserves⟩
theorem kronAssocRev_sound : kronAssocRev.Sound := ⟨kronAssocRev_meaning, kronAssocRev_preserves⟩

end Marble.Rules.Regrouping
