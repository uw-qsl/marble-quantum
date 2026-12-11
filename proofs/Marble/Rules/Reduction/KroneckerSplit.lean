import Marble.Rewriting.Rule

/-!
# Kronecker split

When the row index is a pair `i = (i₁, i₂)` and the column index a pair `j = (j₁, j₂)`, and the entry is a product
of a factor that reads only `(i₁, j₁)` and a factor that reads only `(i₂, j₂)`, the comprehension is the Kronecker
product of two comprehensions:

  `⟦ f(i₁, j₁) · g(i₂, j₂) ⟧   →   ⟦ f ⟧ ⊗ ⟦ g ⟧`

`i₁` is the first part of the row index (the positions of the shape `σ₁`) and `i₂` the rest (the positions of
`σ₂`); likewise for `j`. "No factor reads both parts" is expressed by `f` taking only the first parts and `g` only
the second parts.
-/

namespace Marble.Rules.KroneckerSplit

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The row shape is `σ₁` followed by `σ₂`. -/
  σ₁ : Shape
  σ₂ : Shape
  /-- The column shape is `τ₁` followed by `τ₂`. -/
  τ₁ : Shape
  τ₂ : Shape
  /-- `f ρ i₁ j₁`: reads only the first parts of the row and column. -/
  f : EntryFormula
  /-- `g ρ i₂ j₂`: reads only the second parts of the row and column. -/
  g : EntryFormula

/-- `⟦ f(i₁, j₁) · g(i₂, j₂) ⟧  →  ⟦ f ⟧ ⊗ ⟦ g ⟧`. No side condition. -/
noncomputable def rule : Rule where
  name := "Kronecker split"
  Inst := Inst
  lhs θ := .comp (θ.σ₁ ++ θ.σ₂) (θ.τ₁ ++ θ.τ₂) fun ρ u v =>
    θ.f ρ (u.take θ.σ₁.length) (v.take θ.τ₁.length) * θ.g ρ (u.drop θ.σ₁.length) (v.drop θ.τ₁.length)
  rhs θ := .kron (.comp θ.σ₁ θ.τ₁ θ.f) (.comp θ.σ₂ θ.τ₂ θ.g)
  side _ _ := True

/-- The Kronecker product of two comprehensions is the comprehension whose entry is the product of the two
entry formulas, with the row and column shapes concatenated. -/
theorem den_kron_comp (ρ : Env) (σ₁ σ₂ τ₁ τ₂ : Shape) (f g : EntryFormula) :
    den ρ (.kron (.comp σ₁ τ₁ f) (.comp σ₂ τ₂ g)) =
      den ρ (.comp (σ₁ ++ σ₂) (τ₁ ++ τ₂) fun ρ' u v =>
        f ρ' (u.take σ₁.length) (v.take τ₁.length) * g ρ' (u.drop σ₁.length) (v.drop τ₁.length)) := by
  apply Mat.ext
  · simp only [den_kron_rows, den_comp_rows, Shape.eval_append]
  · simp only [den_kron_cols, den_comp_cols, Shape.eval_append]
  · funext u v
    simp only [den_kron_entry, den_comp_rows, den_comp_cols, den_comp_entry, Shape.length_eval,
      Shape.eval_append, mem_indices_append]
    by_cases h1 : u.take σ₁.length ∈ indices (σ₁.eval ρ) <;>
    by_cases h2 : u.drop σ₁.length ∈ indices (σ₂.eval ρ) <;>
    by_cases h3 : v.take τ₁.length ∈ indices (τ₁.eval ρ) <;>
    by_cases h4 : v.drop τ₁.length ∈ indices (τ₂.eval ρ) <;>
    simp [h1, h2, h3, h4]

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  exact (den_kron_comp ρ θ.σ₁ θ.σ₂ θ.τ₁ θ.τ₂ θ.f θ.g).symm


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  exact ⟨trivial, trivial⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

/-- The concatenated shapes of a finite family of tensor factors. -/
def tensorShape : {n : ℕ} → (Fin n → Shape) → Shape
  | 0, _ => []
  | n + 1, σ => σ 0 ++ tensorShape (fun i : Fin n => σ i.succ)

/-- The product of independent entry formulas on their respective index blocks. -/
def tensorEntry : {n : ℕ} → (Fin n → Shape) → (Fin n → Shape) →
    (Fin n → EntryFormula) → EntryFormula
  | 0, _, _, _ => fun _ _ _ => 1
  | 1, _, _, f => f 0
  | n + 2, σ, τ, f => fun ρ u v =>
      f 0 ρ (u.take (σ 0).length) (v.take (τ 0).length) *
      tensorEntry (fun i : Fin (n + 1) => σ i.succ) (fun i : Fin (n + 1) => τ i.succ)
        (fun i : Fin (n + 1) => f i.succ) ρ (u.drop (σ 0).length) (v.drop (τ 0).length)

/-- The tensor product of a finite family, with the scalar identity as the empty product. -/
def tensorTerm : {n : ℕ} → (Fin n → Shape) → (Fin n → Shape) →
    (Fin n → EntryFormula) → Term
  | 0, _, _, _ => .comp [] [] (fun _ _ _ => 1)
  | 1, σ, τ, f => .comp (σ 0) (τ 0) (f 0)
  | n + 2, σ, τ, f => .kron (.comp (σ 0) (τ 0) (f 0))
      (tensorTerm (fun i : Fin (n + 1) => σ i.succ) (fun i : Fin (n + 1) => τ i.succ)
        (fun i : Fin (n + 1) => f i.succ))

private theorem den_tensorTerm {n : ℕ} (σ τ : Fin n → Shape) (f : Fin n → EntryFormula)
    (ρ : Env) :
    den ρ (tensorTerm σ τ f) = den ρ (.comp (tensorShape σ) (tensorShape τ) (tensorEntry σ τ f)) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    cases n with
    | zero => simp [tensorTerm, tensorShape, tensorEntry]
    | succ n =>
      change den ρ (.kron (.comp (σ 0) (τ 0) (f 0)) _) = _
      rw [show den ρ (.kron (.comp (σ 0) (τ 0) (f 0))
          (tensorTerm (fun i : Fin (n + 1) => σ i.succ) (fun i : Fin (n + 1) => τ i.succ)
            (fun i : Fin (n + 1) => f i.succ))) =
        den ρ (.kron (.comp (σ 0) (τ 0) (f 0))
          (.comp (tensorShape (fun i : Fin (n + 1) => σ i.succ))
            (tensorShape (fun i : Fin (n + 1) => τ i.succ))
            (tensorEntry (fun i : Fin (n + 1) => σ i.succ) (fun i : Fin (n + 1) => τ i.succ)
              (fun i : Fin (n + 1) => f i.succ)))) by simp only [den, ih]]
      exact den_kron_comp ρ _ _ _ _ _ _

private theorem tensorTerm_wellTyped {n : ℕ} (σ τ : Fin n → Shape)
    (f : Fin n → EntryFormula) (ρ : Env) : WellTyped ρ (tensorTerm σ τ f) := by
  induction n with
  | zero => trivial
  | succ n ih =>
    cases n with
    | zero => trivial
    | succ n => exact ⟨trivial, ih _ _ _⟩

/-- A finite family of independent entry formulas and their shapes. -/
structure FiniteInst where
  n : ℕ
  rows : Fin n → Shape
  cols : Fin n → Shape
  f : Fin n → EntryFormula

/-- A product of any finite family of independent entry formulas is their tensor product. -/
noncomputable def ruleFinite : Rule where
  name := "Kronecker split (finite family)"
  Inst := FiniteInst
  lhs θ := .comp (tensorShape θ.rows) (tensorShape θ.cols) (tensorEntry θ.rows θ.cols θ.f)
  rhs θ := tensorTerm θ.rows θ.cols θ.f
  side _ _ := True

theorem ruleFinite_meaning : ruleFinite.PreservesMeaning := by
  intro θ ρ _ _
  exact (den_tensorTerm θ.rows θ.cols θ.f ρ).symm

theorem ruleFinite_preserves : ruleFinite.PreservesTypes := by
  intro θ ρ _ _
  exact tensorTerm_wellTyped θ.rows θ.cols θ.f ρ

theorem ruleFinite_sound : ruleFinite.Sound := ⟨ruleFinite_meaning, ruleFinite_preserves⟩

/-- An entry formula pulled back along arbitrary row and column maps. -/
structure ReindexInst where
  rows : Shape
  cols : Shape
  targetRows : Shape
  targetCols : Shape
  rowMap : Env → Index → Index
  colMap : Env → Index → Index
  f : EntryFormula

/-- Reindexing a comprehension is multiplication by its row and column selector matrices.
Only membership in the target shapes is needed; the maps need not be bijections. -/
noncomputable def ruleReindex : Rule where
  name := "Kronecker split (index maps)"
  Inst := ReindexInst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.f ρ (θ.rowMap ρ u) (θ.colMap ρ v)
  rhs θ := .mul
    (.mul (.comp θ.rows θ.targetRows fun ρ u k => bracket (θ.rowMap ρ u = k))
      (.comp θ.targetRows θ.targetCols θ.f))
    (.comp θ.targetCols θ.cols fun ρ k v => bracket (θ.colMap ρ v = k))
  side θ ρ :=
    (∀ u ∈ indices (θ.rows.eval ρ), θ.rowMap ρ u ∈ indices (θ.targetRows.eval ρ)) ∧
    (∀ v ∈ indices (θ.cols.eval ρ), θ.colMap ρ v ∈ indices (θ.targetCols.eval ρ))

theorem ruleReindex_meaning : ruleReindex.PreservesMeaning := by
  classical
  intro θ ρ hs _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleReindex, den]
    by_cases hu : u ∈ indices (θ.rows.eval ρ)
    · by_cases hv : v ∈ indices (θ.cols.eval ρ)
      · simp [hu, hv, hs.1 u hu, hs.2 v hv, bracket]
      · simp [hv]
    · simp [hu]

theorem ruleReindex_preserves : ruleReindex.PreservesTypes := by
  intro θ ρ _ _
  exact ⟨⟨trivial, trivial, rfl⟩, trivial, rfl⟩

theorem ruleReindex_sound : ruleReindex.Sound := ⟨ruleReindex_meaning, ruleReindex_preserves⟩

end Marble.Rules.KroneckerSplit
