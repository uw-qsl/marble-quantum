import Marble.Rewriting.Rule

/-!
# Pinned-sum collapse

A sum over `x` whose term contains the bracket `[x = e]` keeps only the term where `x` equals `e`, and that term is
there only if `e` is one of the values `x` ranges over:

  `Σ_{x ∈ σ} [x = e] · s(x)   →   [e ∈ σ] · s(e)`

Here `e` does not read `x`; this is expressed by `e` not taking `x` as an argument. The sum can be any part of an
entry formula: `G` is the rest of the formula around it.
-/

namespace Marble.Rules.PinnedSumCollapse

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The shape `σ` that `x` ranges over. -/
  σ : Shape
  /-- The value `e` that `x` is pinned to (an index of the same length as `x`). It may read the row, the column and
  the environment, but not `x`. -/
  e : Env → Index → Index → Index
  /-- The term `s(x)` of the sum, which may read `x`. -/
  s : Index → EntryFormula
  /-- The rest of the entry formula around the sum. -/
  G : Context

/-- `Σ_{x ∈ σ} [x = e] · s(x)  →  [e ∈ σ] · s(e)`, anywhere in an entry formula. No side condition. -/
noncomputable def rule : Rule where
  name := "Pinned-sum collapse"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v (∑ x ∈ indices (θ.σ.eval ρ), bracket (x = θ.e ρ u v) * θ.s x ρ u v)
  rhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v (bracket (θ.e ρ u v ∈ indices (θ.σ.eval ρ)) * θ.s (θ.e ρ u v) ρ u v)
  side _ _ := True

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rule, den_comp_entry, sum_bracket_eq_mul]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  exact trivial


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

/-- If the pinned value belongs to the summation domain, its membership guard may be omitted. -/
noncomputable def ruleInRange : Rule where
  name := "Pinned-sum collapse (proved membership)"
  Inst := Inst
  lhs θ := rule.lhs θ
  rhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v (θ.s (θ.e ρ u v) ρ u v)
  side θ ρ := ∀ u ∈ indices (θ.rows.eval ρ), ∀ v ∈ indices (θ.cols.eval ρ),
    θ.e ρ u v ∈ indices (θ.σ.eval ρ)

theorem ruleInRange_meaning : ruleInRange.PreservesMeaning := by
  intro θ ρ hs _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleInRange, rule, den_comp_entry, sum_bracket_eq_mul]
    by_cases h : u ∈ indices (θ.rows.eval ρ) ∧ v ∈ indices (θ.cols.eval ρ)
    · simp [h, bracket_of_true (hs u h.1 v h.2)]
    · simp [h]

theorem ruleInRange_preserves : ruleInRange.PreservesTypes := by
  intro θ ρ _ _
  trivial

theorem ruleInRange_sound : ruleInRange.Sound := ⟨ruleInRange_meaning, ruleInRange_preserves⟩

/-- Under finitely many equality pins, each occurrence of the summation index can be replaced
by any pinned value. A distinguished pin determines the membership guard. -/
private theorem sum_pins {n : ℕ} (S : Finset Index) (e : Index) (p : Fin n → Index)
    (s : Index → (Fin n → Index) → ℂ) :
    (∑ x ∈ S, bracket (x = e) * ((∏ i, bracket (x = p i)) * s x (fun _ => x))) =
      bracket (e ∈ S) * ((∏ i, bracket (e = p i)) * s e p) := by
  classical
  rw [sum_bracket_eq_mul]
  by_cases h : ∀ i, e = p i
  · rw [show (fun _ : Fin n => e) = p from funext h]
  · obtain ⟨i, hi⟩ := not_forall.mp h
    have hz : (∏ j, bracket (e = p j)) = 0 :=
      Finset.prod_eq_zero (Finset.mem_univ i) (bracket_of_false hi)
    simp [hz]

/-- A distinguished equality pin, a finite family of further pins, and a residual formula.
The residual formula may use any of these pinned values independently. -/
structure PinsInst where
  rows : Shape
  cols : Shape
  σ : Shape
  n : ℕ
  e : Env → Index → Index → Index
  p : Fin n → Env → Index → Index → Index
  s : Index → (Fin n → Index) → EntryFormula

/-- Finite pinned-sum collapse inside an arbitrary entry-formula context. -/
structure FormulaPinsInst extends PinsInst where
  G : Context

/-- A finitely pinned sum collapses to the residual formula evaluated at its pinned values,
with their equality brackets and the summation-domain membership bracket. -/
noncomputable def rulePins : Rule where
  name := "Pinned-sum collapse (finite pins)"
  Inst := FormulaPinsInst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v
    (∑ x ∈ indices (θ.σ.eval ρ), bracket (x = θ.e ρ u v) *
      ((∏ i, bracket (x = θ.p i ρ u v)) * θ.s x (fun _ => x) ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v
    (bracket (θ.e ρ u v ∈ indices (θ.σ.eval ρ)) *
      ((∏ i, bracket (θ.e ρ u v = θ.p i ρ u v)) *
        θ.s (θ.e ρ u v) (fun i => θ.p i ρ u v) ρ u v))
  side _ _ := True

theorem rulePins_meaning : rulePins.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rulePins, den_comp_entry]
    rw [sum_pins (indices (θ.σ.eval ρ)) (θ.e ρ u v) (fun i => θ.p i ρ u v)
      (fun x p => θ.s x p ρ u v)]

theorem rulePins_preserves : rulePins.PreservesTypes := by
  intro θ ρ _ _
  trivial

theorem rulePins_sound : rulePins.Sound := ⟨rulePins_meaning, rulePins_preserves⟩

/-- A matrix sum of finitely pinned comprehensions collapses to one comprehension.
The empty family of further pins gives ordinary single-pin collapse. -/
noncomputable def ruleFamily : Rule where
  name := "Pinned-sum collapse (matrix family)"
  Inst := PinsInst
  lhs θ := .sum θ.σ θ.rows θ.cols fun x => .comp θ.rows θ.cols fun ρ u v =>
    bracket (x = θ.e ρ u v) *
      ((∏ i, bracket (x = θ.p i ρ u v)) * θ.s x (fun _ => x) ρ u v)
  rhs θ := .comp θ.rows θ.cols fun ρ u v =>
    bracket (θ.e ρ u v ∈ indices (θ.σ.eval ρ)) *
      ((∏ i, bracket (θ.e ρ u v = θ.p i ρ u v)) *
        θ.s (θ.e ρ u v) (fun i => θ.p i ρ u v) ρ u v)
  side _ _ := True

theorem ruleFamily_meaning : ruleFamily.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleFamily, den_sum_entry, den_comp_entry]
    by_cases h : u ∈ indices (θ.rows.eval ρ) ∧ v ∈ indices (θ.cols.eval ρ)
    · simp only [ite_eq_left h]
      exact sum_pins _ _ _ (fun x p => θ.s x p ρ u v)
    · simp [h]

theorem ruleFamily_preserves : ruleFamily.PreservesTypes := by
  intro θ ρ _ _
  trivial

theorem ruleFamily_sound : ruleFamily.Sound := ⟨ruleFamily_meaning, ruleFamily_preserves⟩

end Marble.Rules.PinnedSumCollapse
