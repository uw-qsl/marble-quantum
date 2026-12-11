import Marble.Rewriting.Rule

/-! Reindexing a matrix sum along a bijection, including a bijection from a partition of its index set. -/

namespace Marble

/-- A sum over a shape can be reindexed by any bijection that preserves the well-typed summands' matrices.
The bijection and summand equalities may depend on the environment. -/
theorem sum_reindex_sound (ρ : Env) (τ τ' r c : Shape) (M M' : Index → Term)
    (e : (indices (τ'.eval ρ) : Type) ≃ (indices (τ.eval ρ) : Type))
    (h : ∀ x : indices (τ'.eval ρ), WellTyped ρ (M' x) ∧ den ρ (M' x) = den ρ (M (e x)))
    (hw : WellTyped ρ (.sum τ r c M)) :
    WellTyped ρ (.sum τ' r c M') ∧ den ρ (.sum τ r c M) = den ρ (.sum τ' r c M') := by
  refine ⟨wt_sum_intro ?_, Mat.ext rfl rfl ?_⟩
  · intro x hx
    obtain ⟨hw', hd⟩ := h ⟨x, hx⟩
    obtain ⟨_, hr, hc⟩ := wt_sum_elim hw _ (e ⟨x, hx⟩).property
    exact ⟨hw', by rw [hd, hr], by rw [hd, hc]⟩
  · funext u v
    let entry (A : Term) := (den ρ A).entry u v
    have equal := Fintype.sum_equiv e.symm (fun x => entry (M x)) (fun x => entry (M' x))
      (fun x => by
        dsimp only [entry]
        rw [(h (e.symm x)).2, e.apply_symm_apply])
    rw [den_sum_entry, den_sum_entry, ← Finset.sum_coe_sort (s := indices (τ.eval ρ)),
      ← Finset.sum_coe_sort (s := indices (τ'.eval ρ))]
    exact equal


/-- A sum can be split and reindexed at once: a bijection from a disjoint pair of index sets to the original
index set counts each summand once. In particular, a range can be split at any point into two ranges, with
the second reindexed by translation. -/
theorem sum_partition_sound (ρ : Env) (τ τ₁ τ₂ r c : Shape) (M M₁ M₂ : Index → Term)
    (e : ((indices (τ₁.eval ρ) : Type) ⊕ (indices (τ₂.eval ρ) : Type)) ≃
      (indices (τ.eval ρ) : Type))
    (h₁ : ∀ x : indices (τ₁.eval ρ), WellTyped ρ (M₁ x) ∧ den ρ (M₁ x) = den ρ (M (e (.inl x))))
    (h₂ : ∀ x : indices (τ₂.eval ρ), WellTyped ρ (M₂ x) ∧ den ρ (M₂ x) = den ρ (M (e (.inr x))))
    (hw : WellTyped ρ (.sum τ r c M)) :
    WellTyped ρ (.add (.sum τ₁ r c M₁) (.sum τ₂ r c M₂)) ∧
      den ρ (.sum τ r c M) = den ρ (.add (.sum τ₁ r c M₁) (.sum τ₂ r c M₂)) := by
  refine ⟨wt_add_intro (wt_sum_intro ?_) (wt_sum_intro ?_) rfl rfl, Mat.ext rfl rfl ?_⟩
  · intro x hx
    obtain ⟨hw', hd⟩ := h₁ ⟨x, hx⟩
    obtain ⟨_, hr, hc⟩ := wt_sum_elim hw _ (e (.inl ⟨x, hx⟩)).property
    exact ⟨hw', by rw [hd, hr], by rw [hd, hc]⟩
  · intro x hx
    obtain ⟨hw', hd⟩ := h₂ ⟨x, hx⟩
    obtain ⟨_, hr, hc⟩ := wt_sum_elim hw _ (e (.inr ⟨x, hx⟩)).property
    exact ⟨hw', by rw [hd, hr], by rw [hd, hc]⟩
  · funext u v
    change (den ρ (.sum τ r c M)).entry u v =
      (den ρ (.sum τ₁ r c M₁)).entry u v + (den ρ (.sum τ₂ r c M₂)).entry u v
    let entry (A : Term) := (den ρ A).entry u v
    have reindexed := Fintype.sum_equiv e (fun x => entry (M (e x))) (fun x => entry (M x)) (fun _ => rfl)
    have split : ∑ x, entry (M (e x)) =
        (∑ x : indices (τ₁.eval ρ), entry (M₁ x)) + ∑ x : indices (τ₂.eval ρ), entry (M₂ x) := by
      rw [Fintype.sum_sum_type]
      congr 1
      · exact Finset.sum_congr rfl fun x _ => congrArg (fun A : Mat => A.entry u v) (h₁ x).2.symm
      · exact Finset.sum_congr rfl fun x _ => congrArg (fun A : Mat => A.entry u v) (h₂ x).2.symm
    rw [den_sum_entry, den_sum_entry, den_sum_entry, ← Finset.sum_coe_sort (s := indices (τ.eval ρ)),
      ← Finset.sum_coe_sort (s := indices (τ₁.eval ρ)), ← Finset.sum_coe_sort (s := indices (τ₂.eval ρ))]
    exact reindexed.symm.trans split

end Marble
