import Marble.Rewriting.Rule

/-! Transposition of matrix forms reverses matrix products and exchanges rows and columns. -/

namespace Marble

/-- Matrix transposition exchanges the two shapes and the two entry indices. -/
def Mat.transpose (A : Mat) : Mat :=
  ⟨A.cols, A.rows, fun u v => A.entry v u⟩

/-- Transpose a matrix form, distributing transpose over each of its operations. -/
def Term.transpose : Term → Term
  | .comp r c f => .comp c r fun ρ u v => f ρ v u
  | .scale s M => .scale s M.transpose
  | .add A B => .add A.transpose B.transpose
  | .mul A B => .mul B.transpose A.transpose
  | .kron A B => .kron A.transpose B.transpose
  | .sum τ r c M => .sum τ c r fun x => (M x).transpose
  | .dsum τ r c M => .dsum τ c r fun x => (M x).transpose

@[simp] theorem Term.transpose_transpose (M : Term) : M.transpose.transpose = M := by
  induction M <;> simp_all only [Term.transpose]

private theorem transpose_typed_den (ρ : Env) (M : Term) (h : WellTyped ρ M) :
    WellTyped ρ M.transpose ∧ den ρ M.transpose = (den ρ M).transpose := by
  induction M with
  | comp r c f =>
      refine ⟨trivial, Mat.ext rfl rfl ?_⟩
      funext u v
      simp only [Term.transpose, Mat.transpose, den_comp_entry, and_comm]
  | scale s M ih =>
      obtain ⟨hw, hd⟩ := ih (wt_scale_elim h)
      exact ⟨wt_scale_intro hw, by simp only [Term.transpose, den, hd, Mat.transpose]⟩
  | add A B ihA ihB =>
      obtain ⟨ha, hb, hr, hc⟩ := wt_add_elim h
      obtain ⟨ha', da⟩ := ihA ha
      obtain ⟨hb', db⟩ := ihB hb
      refine ⟨wt_add_intro ha' hb' ?_ ?_, ?_⟩
      · simpa only [da, db, Mat.transpose] using hc
      · simpa only [da, db, Mat.transpose] using hr
      · simp only [Term.transpose, den, da, db, Mat.transpose]
  | mul A B ihA ihB =>
      obtain ⟨ha, hb, hm⟩ := wt_mul_elim h
      obtain ⟨ha', da⟩ := ihA ha
      obtain ⟨hb', db⟩ := ihB hb
      refine ⟨wt_mul_intro hb' ha' ?_, Mat.ext ?_ ?_ ?_⟩
      · simpa only [da, db, Mat.transpose] using hm.symm
      · simp only [Term.transpose, den_mul_rows, db, Mat.transpose, den_mul_cols]
      · simp only [Term.transpose, den_mul_cols, da, Mat.transpose, den_mul_rows]
      · funext u v
        change (den ρ (.mul B.transpose A.transpose)).entry u v = (den ρ (.mul A B)).entry v u
        simp only [den_mul_entry, da, db, Mat.transpose, hm, mul_comm]
  | kron A B ihA ihB =>
      obtain ⟨ha, hb⟩ := wt_kron_elim h
      obtain ⟨ha', da⟩ := ihA ha
      obtain ⟨hb', db⟩ := ihB hb
      exact ⟨wt_kron_intro ha' hb', by simp only [Term.transpose, den, da, db, Mat.transpose]⟩
  | sum τ r c M ih =>
      have hbody := wt_sum_elim h
      refine ⟨wt_sum_intro ?_, Mat.ext rfl rfl ?_⟩
      · intro x hx
        obtain ⟨hw, hr, hc⟩ := hbody x hx
        obtain ⟨hw', hd⟩ := ih x hw
        exact ⟨hw', by simpa only [hd, Mat.transpose] using hc,
          by simpa only [hd, Mat.transpose] using hr⟩
      · funext u v
        apply Finset.sum_congr rfl
        intro x hx
        change (den ρ (M x).transpose).entry u v = (den ρ (M x)).entry v u
        rw [(ih x (hbody x hx).1).2]
        rfl
  | dsum τ r c M ih =>
      have hbody := wt_dsum_elim h
      refine ⟨wt_dsum_intro ?_, Mat.ext rfl rfl ?_⟩
      · intro x hx
        obtain ⟨hw, hr, hc⟩ := hbody x hx
        obtain ⟨hw', hd⟩ := ih x hw
        exact ⟨hw', by simpa only [hd, Mat.transpose] using hc,
          by simpa only [hd, Mat.transpose] using hr⟩
      · funext u v
        change (den ρ (.dsum τ c r fun x => (M x).transpose)).entry u v =
          (den ρ (.dsum τ r c M)).entry v u
        simp only [den_dsum_entry]
        by_cases hx : u.take τ.length = v.take τ.length ∧ u.take τ.length ∈ indices (τ.eval ρ)
        · have hy : v.take τ.length = u.take τ.length ∧ v.take τ.length ∈ indices (τ.eval ρ) :=
            ⟨hx.1.symm, hx.1 ▸ hx.2⟩
          rw [ite_eq_left hx, ite_eq_left hy, (ih _ (hbody _ hx.2).1).2]
          simp only [Mat.transpose, hx.1]
        · have hy : ¬ (v.take τ.length = u.take τ.length ∧ v.take τ.length ∈ indices (τ.eval ρ)) :=
            fun h => hx ⟨h.1.symm, h.1 ▸ h.2⟩
          rw [ite_eq_right hx, ite_eq_right hy]

/-- The denotation of a well-typed form's transpose is its matrix's transpose. -/
theorem den_transpose {ρ : Env} {M : Term} (h : WellTyped ρ M) :
    den ρ M.transpose = (den ρ M).transpose :=
  (transpose_typed_den ρ M h).2

/-- Transposition preserves well-typedness in both directions. -/
theorem wellTyped_transpose {ρ : Env} {M : Term} :
    WellTyped ρ M.transpose ↔ WellTyped ρ M :=
  ⟨fun h => by simpa only [Term.transpose_transpose] using (transpose_typed_den ρ M.transpose h).1,
    fun h => (transpose_typed_den ρ M h).1⟩

/-- Transpose both sides of a rule under its original side condition. -/
def Rule.transpose (R : Rule) : Rule where
  name := R.name
  Inst := R.Inst
  lhs θ := (R.lhs θ).transpose
  rhs θ := (R.rhs θ).transpose
  side := R.side

/-- A sound rule also applies soundly to its transposed sides. -/
theorem Rule.Sound.transpose {R : Rule} (sound : R.Sound) : R.transpose.Sound := by
  constructor
  · intro θ ρ hs ht
    have hw := wellTyped_transpose.mp ht
    exact (den_transpose hw).trans
      ((congrArg Mat.transpose (sound.1 θ ρ hs hw)).trans (den_transpose (sound.2 θ ρ hs hw)).symm)
  · intro θ ρ hs ht
    exact wellTyped_transpose.mpr (sound.2 θ ρ hs (wellTyped_transpose.mp ht))

end Marble
