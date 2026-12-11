import Marble.Rewriting.Rule

/-!
# Early split

A comprehension whose entry is a sum of terms becomes a sum of comprehensions, and every term that splits as a
product of a factor reading only the first parts of the indices and a factor reading only the second parts is
Kronecker-split right away:

  `⟦ Σ_t p_t ⟧   →   Σ_t ⟦ p_t ⟧`,   with `⟦ f(i₁, j₁) · g(i₂, j₂) ⟧` written as `⟦ f ⟧ ⊗ ⟦ g ⟧`.

Each term may split the indices at its own position. The side condition only says that each split covers the shape
of the comprehension.
-/

namespace Marble.Rules.EarlySplit

/-- One term of the entry formula: either a product `f(i₁, j₁) · g(i₂, j₂)` that splits the row shape into `σ₁`
followed by `σ₂` and the column shape into `τ₁` followed by `τ₂`, or a term `p` that is kept whole. -/
inductive Summand where
  | split (σ₁ σ₂ τ₁ τ₂ : Shape) (f g : EntryFormula)
  | whole (p : EntryFormula)

/-- The value of a term as part of the entry formula. -/
def Summand.formula : Summand → EntryFormula
  | .split σ₁ _ τ₁ _ f g => fun ρ u v =>
      f ρ (u.take σ₁.length) (v.take τ₁.length) * g ρ (u.drop σ₁.length) (v.drop τ₁.length)
  | .whole p => p

/-- The comprehension of a term, Kronecker-split if the term splits. -/
def Summand.term (rows cols : Shape) : Summand → Term
  | .split σ₁ σ₂ τ₁ τ₂ f g => .kron (.comp σ₁ τ₁ f) (.comp σ₂ τ₂ g)
  | .whole p => .comp rows cols p

/-- A split term covers the shape of the comprehension. -/
def Summand.Fits (rows cols : Shape) (ρ : Env) : Summand → Prop
  | .split σ₁ σ₂ τ₁ τ₂ _ _ => (σ₁ ++ σ₂).eval ρ = rows.eval ρ ∧ (τ₁ ++ τ₂).eval ρ = cols.eval ρ
  | .whole _ => True

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The first term `p₁` of the entry formula. -/
  first : Summand
  /-- The other terms `p₂, …, pₙ` of the entry formula. -/
  rest : List Summand

/-- `⟦ p₁ + p₂ + ⋯ + pₙ ⟧  →  ⟦ p₁ ⟧ + ⟦ p₂ ⟧ + ⋯ + ⟦ pₙ ⟧`, each split term Kronecker-split. The sum of matrices is
written by adding the terms one by one, starting from the first: `(⟦ p₁ ⟧ + ⟦ p₂ ⟧) + ⋯`. -/
noncomputable def rule : Rule where
  name := "Early split"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.first.formula ρ u v + (θ.rest.map fun t => t.formula ρ u v).sum
  rhs θ := θ.rest.foldl (fun acc t => .add acc (t.term θ.rows θ.cols)) (θ.first.term θ.rows θ.cols)
  side θ ρ := θ.first.Fits θ.rows θ.cols ρ ∧ ∀ t ∈ θ.rest, t.Fits θ.rows θ.cols ρ

/-- The Kronecker split of a term whose shapes cover the comprehension's shapes. -/
theorem den_split_term (ρ : Env) (rows cols σ₁ σ₂ τ₁ τ₂ : Shape) (f g : EntryFormula)
    (hr : (σ₁ ++ σ₂).eval ρ = rows.eval ρ) (hc : (τ₁ ++ τ₂).eval ρ = cols.eval ρ) :
    den ρ (.kron (.comp σ₁ τ₁ f) (.comp σ₂ τ₂ g)) =
      den ρ (.comp rows cols fun ρ' u v =>
        f ρ' (u.take σ₁.length) (v.take τ₁.length) * g ρ' (u.drop σ₁.length) (v.drop τ₁.length)) := by
  rw [Shape.eval_append] at hr hc
  apply Mat.ext
  · simp only [den_kron_rows, den_comp_rows]
    exact hr
  · simp only [den_kron_cols, den_comp_cols]
    exact hc
  · funext u v
    simp only [den_kron_entry, den_comp_rows, den_comp_cols, den_comp_entry, Shape.length_eval,
      ← hr, ← hc, mem_indices_append]
    by_cases h1 : u.take σ₁.length ∈ indices (σ₁.eval ρ) <;>
    by_cases h2 : u.drop σ₁.length ∈ indices (σ₂.eval ρ) <;>
    by_cases h3 : v.take τ₁.length ∈ indices (τ₁.eval ρ) <;>
    by_cases h4 : v.drop τ₁.length ∈ indices (τ₂.eval ρ) <;>
    simp [h1, h2, h3, h4]

/-- A term, as a comprehension, denotes the same matrix as the comprehension of its formula. -/
theorem den_term (ρ : Env) (rows cols : Shape) (t : Summand) (h : Summand.Fits rows cols ρ t) :
    den ρ (Summand.term rows cols t) = den ρ (.comp rows cols (Summand.formula t)) := by
  cases t with
  | split σ₁ σ₂ τ₁ τ₂ f g => exact den_split_term ρ rows cols σ₁ σ₂ τ₁ τ₂ f g h.1 h.2
  | whole p => rfl

/-- A term of the entry formula, as a comprehension or a Kronecker product of comprehensions, is well-typed. -/
theorem wellTyped_term (ρ : Env) (rows cols : Shape) (t : Summand) :
    WellTyped ρ (t.term rows cols) := by
  cases t <;> simp [Summand.term, WellTyped]

/-- Folding the terms of a list onto an accumulator denotes the comprehension of the accumulator's formula plus the
formulas of the terms. -/
theorem den_fold (ρ : Env) (rows cols : Shape) (rest : List Summand) :
    ∀ (acc : Term) (g : EntryFormula), den ρ acc = den ρ (.comp rows cols g) →
      (∀ t ∈ rest, Summand.Fits rows cols ρ t) →
      den ρ (rest.foldl (fun acc t => .add acc (t.term rows cols)) acc) =
        den ρ (.comp rows cols fun ρ' u v => g ρ' u v + (rest.map fun t => t.formula ρ' u v).sum) := by
  induction rest with
  | nil =>
    intro acc g h _
    simpa using h
  | cons t rest ih =>
    intro acc g h hfit
    have ht : Summand.Fits rows cols ρ t := hfit t (by simp)
    have hT := den_term ρ rows cols t ht
    have hacc : den ρ (.add acc (t.term rows cols)) =
        den ρ (.comp rows cols fun ρ' u v => g ρ' u v + t.formula ρ' u v) := by
      apply Mat.ext
      · simp only [den_add_rows, h, den_comp_rows]
      · simp only [den_add_cols, h, den_comp_cols]
      · funext u v
        simp only [den_add_entry, h, hT, den_comp_entry]
        split_ifs <;> simp
    have ih' := ih (.add acc (t.term rows cols)) (fun ρ' u v => g ρ' u v + t.formula ρ' u v) hacc
      (fun t' ht' => hfit t' (by simp [ht']))
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    rw [ih']
    simp only [add_assoc]

/-- Folding the terms of a list onto a well-typed accumulator with the comprehension's shapes is well-typed, when
every term fits. -/
theorem wellTyped_fold (ρ : Env) (rows cols : Shape) (rest : List Summand) :
    ∀ acc : Term, WellTyped ρ acc → (den ρ acc).rows = rows.eval ρ → (den ρ acc).cols = cols.eval ρ →
      (∀ t ∈ rest, Summand.Fits rows cols ρ t) →
      WellTyped ρ (rest.foldl (fun acc t => .add acc (t.term rows cols)) acc) := by
  induction rest with
  | nil =>
    intro acc hA _ _ _
    exact hA
  | cons t rest ih =>
    intro acc hA hr hc hfit
    have ht : Summand.Fits rows cols ρ t := hfit t (by simp)
    have hT := den_term ρ rows cols t ht
    have hTr : (den ρ (t.term rows cols)).rows = rows.eval ρ := by rw [hT, den_comp_rows]
    have hTc : (den ρ (t.term rows cols)).cols = cols.eval ρ := by rw [hT, den_comp_cols]
    have hAdd : WellTyped ρ (.add acc (t.term rows cols)) := by
      show WellTyped ρ acc ∧ WellTyped ρ (t.term rows cols) ∧ _ ∧ _
      exact ⟨hA, wellTyped_term ρ rows cols t, hr.trans hTr.symm, hc.trans hTc.symm⟩
    simp only [List.foldl_cons]
    exact ih _ hAdd (by rw [den_add_rows, hr]) (by rw [den_add_cols, hc])
      (fun t' ht' => hfit t' (by simp [ht']))

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ hside _
  obtain ⟨hf, hr⟩ := hside
  exact (den_fold ρ θ.rows θ.cols θ.rest (θ.first.term θ.rows θ.cols)
    (fun ρ' u v => θ.first.formula ρ' u v) (den_term ρ _ _ _ hf) hr).symm


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ hside _
  obtain ⟨hf, hr⟩ := hside
  have hT := den_term ρ θ.rows θ.cols θ.first hf
  exact wellTyped_fold ρ θ.rows θ.cols θ.rest (θ.first.term θ.rows θ.cols)
    (wellTyped_term ρ θ.rows θ.cols θ.first) (by rw [hT, den_comp_rows]) (by rw [hT, den_comp_cols]) hr


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

/-- Multiplication by a row selector composes the entry function with its index map. -/
private theorem rowMap_comp (ρ : Env) (rows target cols : Shape)
    (map : Env → Index → Index) (f : EntryFormula)
    (hm : ∀ u ∈ indices (rows.eval ρ), map ρ u ∈ indices (target.eval ρ)) :
    den ρ (.mul (.comp rows target (fun ρ u k => bracket (k = map ρ u)))
      (.comp target cols f)) =
    den ρ (.comp rows cols (fun ρ u v => f ρ (map ρ u) v)) := by
  classical
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_mul_entry, den_comp_cols, den_comp_entry]
    by_cases hu : u ∈ indices (rows.eval ρ)
    · by_cases hv : v ∈ indices (cols.eval ρ)
      · simp only [hu, hv, true_and, and_true, ite_true]
        have he : ∀ k ∈ indices (target.eval ρ),
            (if k ∈ indices (target.eval ρ) then bracket (k = map ρ u) else 0) *
              (if k ∈ indices (target.eval ρ) then f ρ k v else 0) =
              bracket (k = map ρ u) * f ρ k v := by
          intro k hk
          simp only [hk, ite_true]
        rw [Finset.sum_congr rfl he, sum_bracket_eq_mul, bracket_of_true (hm u hu), one_mul]
      · simp [hv]
    · simp [hu]

/-- Multiplication by a column selector composes the entry function with its index map. -/
private theorem colMap_comp (ρ : Env) (rows target cols : Shape)
    (map : Env → Index → Index) (f : EntryFormula)
    (hm : ∀ v ∈ indices (cols.eval ρ), map ρ v ∈ indices (target.eval ρ)) :
    den ρ (.mul (.comp rows target f)
      (.comp target cols (fun ρ k v => bracket (k = map ρ v)))) =
    den ρ (.comp rows cols (fun ρ u v => f ρ u (map ρ v))) := by
  classical
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den_mul_entry, den_comp_cols, den_comp_entry]
    by_cases hu : u ∈ indices (rows.eval ρ)
    · by_cases hv : v ∈ indices (cols.eval ρ)
      · simp only [hu, hv, true_and, and_true, ite_true]
        have he : ∀ k ∈ indices (target.eval ρ),
            (if k ∈ indices (target.eval ρ) then f ρ u k else 0) *
              (if k ∈ indices (target.eval ρ) then bracket (k = map ρ v) else 0) =
              bracket (k = map ρ v) * f ρ u k := by
          intro k hk
          simp only [hk, ite_true, mul_comm]
        rw [Finset.sum_congr rfl he, sum_bracket_eq_mul, bracket_of_true (hm v hv), one_mul]
      · simp [hv]
    · simp [hu]

/-- An entry function and independent maps from its new row and column indices to its old ones. -/
structure ReindexInst where
  rows : Shape
  cols : Shape
  targetRows : Shape
  targetCols : Shape
  rowMap : Env → Index → Index
  colMap : Env → Index → Index
  f : EntryFormula

/-- `⟦ f(p(i), q(j)) ⟧ → P @ ⟦ f ⟧ @ Q`, where the selectors represent `p` and `q`.
The maps need only send valid indices to valid indices; they need not be bijections.
The middle comprehension may then be split independently of the index maps. -/
noncomputable def ruleReindex : Rule where
  name := "Early split (reindexing)"
  Inst := ReindexInst
  lhs θ := .comp θ.rows θ.cols (fun ρ u v => θ.f ρ (θ.rowMap ρ u) (θ.colMap ρ v))
  rhs θ := .mul
    (.comp θ.rows θ.targetRows (fun ρ u k => bracket (k = θ.rowMap ρ u)))
    (.mul (.comp θ.targetRows θ.targetCols θ.f)
      (.comp θ.targetCols θ.cols (fun ρ k v => bracket (k = θ.colMap ρ v))))
  side θ ρ :=
    (∀ u ∈ indices (θ.rows.eval ρ), θ.rowMap ρ u ∈ indices (θ.targetRows.eval ρ)) ∧
    (∀ v ∈ indices (θ.cols.eval ρ), θ.colMap ρ v ∈ indices (θ.targetCols.eval ρ))

theorem ruleReindex_meaning : ruleReindex.PreservesMeaning := by
  intro θ ρ hs _
  have hc := colMap_comp ρ θ.targetRows θ.targetCols θ.cols θ.colMap θ.f hs.2
  have hr := rowMap_comp ρ θ.rows θ.targetRows θ.cols θ.rowMap
    (fun ρ u v => θ.f ρ u (θ.colMap ρ v)) hs.1
  have he : den ρ (ruleReindex.rhs θ) =
      den ρ (.mul
        (.comp θ.rows θ.targetRows (fun ρ u k => bracket (k = θ.rowMap ρ u)))
        (.comp θ.targetRows θ.cols (fun ρ u v => θ.f ρ u (θ.colMap ρ v)))) := by
    change den ρ (.mul _ (.mul _ _)) = _
    apply Mat.ext
    · rfl
    · rfl
    · funext u v
      change (∑ w ∈ indices _, _ * (den ρ (.mul _ _)).entry w v) =
        ∑ w ∈ indices _, _ * (den ρ (.comp _ _ _)).entry w v
      rw [hc]
  exact (he.trans hr).symm

theorem ruleReindex_preserves : ruleReindex.PreservesTypes := by
  intro θ ρ _ _
  exact ⟨trivial, ⟨trivial, trivial, rfl⟩, rfl⟩

theorem ruleReindex_sound : ruleReindex.Sound :=
  ⟨ruleReindex_meaning, ruleReindex_preserves⟩

end Marble.Rules.EarlySplit
