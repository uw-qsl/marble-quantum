import Marble.Rules.Reduction.IndexMapExtraction

/-!
# Image extraction

The same rewrites as index-map extraction (on the row side and on the column side), applied during exploration to an
integer formula `A` that is one-to-one with a known range:

  `⟦ s(A(i), j) ⟧   →   ⟦ [A(i) − ℓ = k] | i, k ⟧ @ ⟦ s(k + ℓ, j) | k, j ⟧`
  `⟦ s(i, A(j)) ⟧   →   ⟦ s(i, k + ℓ) | i, k ⟧ @ ⟦ [A(j) − ℓ = k] | k, j ⟧`

The side condition asks for the range (as index-map extraction does) and also that `A` is one-to-one. Being
one-to-one is not needed for soundness, but stating it keeps the rule as it is used.
-/

namespace Marble.Rules.ImageExtraction

/-- Index-map extraction's row rewrite, with the side condition that `ℓ ≤ A(i) < ℓ + w` for every row `i` and that
`A` takes different values on different rows. -/
noncomputable def ruleRow : Rule where
  name := "Image extraction (row)"
  Inst := IndexMapExtraction.Inst
  lhs := IndexMapExtraction.ruleRow.lhs
  rhs := IndexMapExtraction.ruleRow.rhs
  side θ ρ := IndexMapExtraction.ruleRow.side θ ρ ∧
    ∀ u ∈ indices (θ.rows.eval ρ), ∀ u' ∈ indices (θ.rows.eval ρ), θ.A ρ u = θ.A ρ u' → u = u'

theorem ruleRow_meaning : ruleRow.PreservesMeaning := by
  intro θ ρ h hwt
  exact IndexMapExtraction.ruleRow_meaning θ ρ (And.left h) hwt

/-- Index-map extraction's column rewrite, with the side condition that `ℓ ≤ A(j) < ℓ + w` for every column `j` and
that `A` takes different values on different columns. -/
noncomputable def ruleCol : Rule where
  name := "Image extraction (column)"
  Inst := IndexMapExtraction.ColInst
  lhs := IndexMapExtraction.ruleCol.lhs
  rhs := IndexMapExtraction.ruleCol.rhs
  side θ ρ := IndexMapExtraction.ruleCol.side θ ρ ∧
    ∀ v ∈ indices (θ.cols.eval ρ), ∀ v' ∈ indices (θ.cols.eval ρ), θ.A ρ v = θ.A ρ v' → v = v'

theorem ruleCol_meaning : ruleCol.PreservesMeaning := by
  intro θ ρ h hwt
  exact IndexMapExtraction.ruleCol_meaning θ ρ (And.left h) hwt


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleRow_preserves : ruleRow.PreservesTypes := by
  intro θ ρ h hwt
  exact IndexMapExtraction.ruleRow_preserves θ ρ (And.left h) hwt

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleCol_preserves : ruleCol.PreservesTypes := by
  intro θ ρ h hwt
  exact IndexMapExtraction.ruleCol_preserves θ ρ (And.left h) hwt


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleRow_sound : ruleRow.Sound := ⟨ruleRow_meaning, ruleRow_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleCol_sound : ruleCol.Sound := ⟨ruleCol_meaning, ruleCol_preserves⟩

/-- An image map and an encoding with a decoding that recovers its values.
The entry formula depends on the extracted index only through `A`. -/
structure EncodingInst where
  rows : Shape
  cols : Shape
  image : Shape
  A : Env → Index → Index
  encode : Env → Index → Index
  decode : Env → Index → Index
  s : EntryFormula

/-- Factor a row-dependent image through any encoding whose decoding recovers that image.
The encoded values must lie in the intermediate shape; the image map need not be injective. -/
noncomputable def ruleRowEncoded : Rule where
  name := "Image extraction (encoded row image)"
  Inst := EncodingInst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.s ρ (θ.A ρ u) v
  rhs θ := .mul
    (.comp θ.rows θ.image fun ρ u k => bracket (θ.encode ρ (θ.A ρ u) = k))
    (.comp θ.image θ.cols fun ρ k v => θ.s ρ (θ.decode ρ k) v)
  side θ ρ := ∀ u ∈ indices (θ.rows.eval ρ),
    θ.encode ρ (θ.A ρ u) ∈ indices (θ.image.eval ρ) ∧
      θ.decode ρ (θ.encode ρ (θ.A ρ u)) = θ.A ρ u

theorem ruleRowEncoded_meaning : ruleRowEncoded.PreservesMeaning := by
  intro θ ρ hside _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleRowEncoded, den_mul_entry, den_comp_entry, den_comp_cols]
    by_cases hu : u ∈ indices (θ.rows.eval ρ)
    · by_cases hv : v ∈ indices (θ.cols.eval ρ)
      · obtain ⟨hk, he⟩ := hside u hu
        rw [ite_eq_left ⟨hu, hv⟩, Finset.sum_eq_single_of_mem _ hk]
        · simp [hu, hv, hk, he, bracket_eq_ite]
        · intro b hb hne
          simp [hu, hv, hb, bracket_eq_ite, Ne.symm hne]
      · simp [hv]
    · simp [hu]

theorem ruleRowEncoded_preserves : ruleRowEncoded.PreservesTypes := by
  intro θ ρ _ _
  simp [WellTyped, ruleRowEncoded]

theorem ruleRowEncoded_sound : ruleRowEncoded.Sound := ⟨ruleRowEncoded_meaning, ruleRowEncoded_preserves⟩

/-- Factor a column-dependent image through any encoding whose decoding recovers that image.
The encoded values must lie in the intermediate shape; the image map need not be injective. -/
noncomputable def ruleColEncoded : Rule where
  name := "Image extraction (encoded column image)"
  Inst := EncodingInst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.s ρ u (θ.A ρ v)
  rhs θ := .mul
    (.comp θ.rows θ.image fun ρ u k => θ.s ρ u (θ.decode ρ k))
    (.comp θ.image θ.cols fun ρ k v => bracket (θ.encode ρ (θ.A ρ v) = k))
  side θ ρ := ∀ v ∈ indices (θ.cols.eval ρ),
    θ.encode ρ (θ.A ρ v) ∈ indices (θ.image.eval ρ) ∧
      θ.decode ρ (θ.encode ρ (θ.A ρ v)) = θ.A ρ v

theorem ruleColEncoded_meaning : ruleColEncoded.PreservesMeaning := by
  intro θ ρ hside _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleColEncoded, den_mul_entry, den_comp_entry, den_comp_cols]
    by_cases hu : u ∈ indices (θ.rows.eval ρ)
    · by_cases hv : v ∈ indices (θ.cols.eval ρ)
      · obtain ⟨hk, he⟩ := hside v hv
        rw [ite_eq_left ⟨hu, hv⟩, Finset.sum_eq_single_of_mem _ hk]
        · simp [hu, hv, hk, he, bracket_eq_ite]
        · intro b hb hne
          simp [hu, hv, hb, bracket_eq_ite, Ne.symm hne]
      · simp [hv]
    · simp [hu]

theorem ruleColEncoded_preserves : ruleColEncoded.PreservesTypes := by
  intro θ ρ _ _
  simp [WellTyped, ruleColEncoded]

theorem ruleColEncoded_sound : ruleColEncoded.Sound := ⟨ruleColEncoded_meaning, ruleColEncoded_preserves⟩

/-- A diagonal weight expressed through an injective image map. -/
structure DiagonalInst where
  shape : Shape
  image : Shape
  F : Env → Index → Index
  weight : Env → Index → ℂ

/-- Factor a weighted diagonal matrix through an injective map into an intermediate shape. -/
noncomputable def ruleDiagonalImage : Rule where
  name := "Image extraction (injective diagonal image)"
  Inst := DiagonalInst
  lhs θ := .comp θ.shape θ.shape fun ρ u v => θ.weight ρ (θ.F ρ u) * bracket (u = v)
  rhs θ := .mul
    (.comp θ.shape θ.image fun ρ u k => bracket (θ.F ρ u = k))
    (.comp θ.image θ.shape fun ρ k v => θ.weight ρ k * bracket (k = θ.F ρ v))
  side θ ρ := (∀ u ∈ indices (θ.shape.eval ρ), θ.F ρ u ∈ indices (θ.image.eval ρ)) ∧
    (∀ u ∈ indices (θ.shape.eval ρ), ∀ v ∈ indices (θ.shape.eval ρ), θ.F ρ u = θ.F ρ v → u = v)

theorem ruleDiagonalImage_meaning : ruleDiagonalImage.PreservesMeaning := by
  intro θ ρ hside _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleDiagonalImage, den_mul_entry, den_comp_entry, den_comp_cols]
    by_cases hu : u ∈ indices (θ.shape.eval ρ)
    · by_cases hv : v ∈ indices (θ.shape.eval ρ)
      · have hk := hside.1 u hu
        have he : θ.F ρ u = θ.F ρ v ↔ u = v :=
          ⟨hside.2 u hu v hv, fun h => congrArg (θ.F ρ) h⟩
        rw [ite_eq_left ⟨hu, hv⟩, Finset.sum_eq_single_of_mem _ hk]
        · simp [hu, hv, hk, he, bracket_eq_ite]
        · intro b hb hne
          simp [hu, hv, hb, bracket_eq_ite, Ne.symm hne]
      · simp [hv]
    · simp [hu]

theorem ruleDiagonalImage_preserves : ruleDiagonalImage.PreservesTypes := by
  intro θ ρ _ _
  simp [WellTyped, ruleDiagonalImage]

theorem ruleDiagonalImage_sound : ruleDiagonalImage.Sound :=
  ⟨ruleDiagonalImage_meaning, ruleDiagonalImage_preserves⟩

end Marble.Rules.ImageExtraction
