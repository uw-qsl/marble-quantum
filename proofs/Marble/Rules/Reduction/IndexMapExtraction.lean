import Marble.Rewriting.Rule

/-!
# Index-map extraction

If the entry reads the row `i` only through an integer formula `A(i)`, and `A(i)` always lies in a known range
`ℓ, ℓ + 1, …, ℓ + w − 1`, the comprehension factors through a new index `k` of `Range w`:

  `⟦ s(A(i), j) ⟧   →   ⟦ [A(i) − ℓ = k] | i, k ⟧ @ ⟦ s(k + ℓ, j) | k, j ⟧`

The left factor maps each row `i` to the position `k = A(i) − ℓ`; the right factor is the original entry with
`A(i)` replaced by `k + ℓ`. "The entry reads `i` only through `A(i)`" is expressed by `s` taking the value of
`A(i)`, not `i` itself. The only side condition is the range of `A(i)` over the rows.

The same holds on the other side of the product, for an entry that reads the column `j` only through `A(j)`:

  `⟦ s(i, A(j)) ⟧   →   ⟦ s(i, k + ℓ) | i, k ⟧ @ ⟦ [A(j) − ℓ = k] | k, j ⟧`
-/

namespace Marble.Rules.IndexMapExtraction

/-- What fills the metavariables of the row rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The integer formula `A(i)`, which reads only the row. -/
  A : Env → Index → ℤ
  /-- The low end `ℓ` of the range of `A(i)`. -/
  low : Env → ℤ
  /-- The number `w` of values in the range: `A(i)` lies in `ℓ, …, ℓ + w − 1`. -/
  width : Size
  /-- The entry formula `s(a, j)`, which reads the row only through the value `a = A(i)`. -/
  s : Env → ℤ → Index → ℂ

/-- The row rewrite, with the side condition that `ℓ ≤ A(i) < ℓ + w` for every row `i`. -/
noncomputable def ruleRow : Rule where
  name := "Index-map extraction (row)"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.s ρ (θ.A ρ u) v
  rhs θ := .mul (.comp θ.rows [θ.width] fun ρ u k => bracket (θ.A ρ u - θ.low ρ = k.val))
                (.comp [θ.width] θ.cols fun ρ k v => θ.s ρ (k.val + θ.low ρ) v)
  side θ ρ := ∀ u ∈ indices (θ.rows.eval ρ), θ.low ρ ≤ θ.A ρ u ∧ θ.A ρ u < θ.low ρ + θ.width ρ

theorem ruleRow_meaning : ruleRow.PreservesMeaning := by
  intro (θ : Inst) ρ hside _
  have hs : ∀ u ∈ indices (θ.rows.eval ρ),
      θ.low ρ ≤ θ.A ρ u ∧ θ.A ρ u < θ.low ρ + (θ.width ρ : ℤ) := hside
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleRow, den_mul_entry, den_comp_entry, den_comp_cols]
    by_cases hu : u ∈ indices (θ.rows.eval ρ)
    · by_cases hv : v ∈ indices (θ.cols.eval ρ)
      · obtain ⟨h1, h2⟩ := hs u hu
        obtain ⟨k0, hk0⟩ : ∃ k0 : ℕ, (k0 : ℤ) = θ.A ρ u - θ.low ρ :=
          ⟨(θ.A ρ u - θ.low ρ).toNat, Int.toNat_of_nonneg (by omega)⟩
        have hk0lt : k0 < θ.width ρ := by omega
        have hm : ([(k0 : ℤ)] : Index) ∈ indices (Shape.eval [θ.width] ρ) :=
          (mem_indices_singleton _ _).2 ⟨k0, hk0lt, rfl⟩
        rw [if_pos (And.intro hu hv), Finset.sum_eq_single_of_mem _ hm]
        · rw [if_pos (And.intro hu hm), if_pos (And.intro hm hv)]
          have e1 : Index.val [(k0 : ℤ)] = (k0 : ℤ) := rfl
          rw [e1, bracket_of_true hk0.symm, one_mul, show (k0 : ℤ) + θ.low ρ = θ.A ρ u by omega]
        · intro b hb hne
          obtain ⟨k, _, rfl⟩ := (mem_indices_singleton _ _).1 hb
          have hne' : k ≠ k0 := fun h => hne (by rw [h])
          have hb0 : bracket (θ.A ρ u - θ.low ρ = Index.val [(k : ℤ)]) = 0 :=
            bracket_of_false (fun h => hne' (by change θ.A ρ u - θ.low ρ = (k : ℤ) at h; omega))
          simp [hb0]
      · simp [hv]
    · simp [hu]

/-- What fills the metavariables of the column rule. -/
structure ColInst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The integer formula `A(j)`, which reads only the column. -/
  A : Env → Index → ℤ
  /-- The low end `ℓ` of the range of `A(j)`. -/
  low : Env → ℤ
  /-- The number `w` of values in the range: `A(j)` lies in `ℓ, …, ℓ + w − 1`. -/
  width : Size
  /-- The entry formula `s(i, a)`, which reads the column only through the value `a = A(j)`. -/
  s : Env → Index → ℤ → ℂ

/-- The column rewrite, with the side condition that `ℓ ≤ A(j) < ℓ + w` for every column `j`. -/
noncomputable def ruleCol : Rule where
  name := "Index-map extraction (column)"
  Inst := ColInst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.s ρ u (θ.A ρ v)
  rhs θ := .mul (.comp θ.rows [θ.width] fun ρ u k => θ.s ρ u (k.val + θ.low ρ))
                (.comp [θ.width] θ.cols fun ρ k v => bracket (θ.A ρ v - θ.low ρ = k.val))
  side θ ρ := ∀ v ∈ indices (θ.cols.eval ρ), θ.low ρ ≤ θ.A ρ v ∧ θ.A ρ v < θ.low ρ + θ.width ρ

theorem ruleCol_meaning : ruleCol.PreservesMeaning := by
  intro (θ : ColInst) ρ hside _
  have hs : ∀ v ∈ indices (θ.cols.eval ρ),
      θ.low ρ ≤ θ.A ρ v ∧ θ.A ρ v < θ.low ρ + (θ.width ρ : ℤ) := hside
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleCol, den_mul_entry, den_comp_entry, den_comp_cols]
    by_cases hu : u ∈ indices (θ.rows.eval ρ)
    · by_cases hv : v ∈ indices (θ.cols.eval ρ)
      · obtain ⟨h1, h2⟩ := hs v hv
        obtain ⟨k0, hk0⟩ : ∃ k0 : ℕ, (k0 : ℤ) = θ.A ρ v - θ.low ρ :=
          ⟨(θ.A ρ v - θ.low ρ).toNat, Int.toNat_of_nonneg (by omega)⟩
        have hk0lt : k0 < θ.width ρ := by omega
        have hm : ([(k0 : ℤ)] : Index) ∈ indices (Shape.eval [θ.width] ρ) :=
          (mem_indices_singleton _ _).2 ⟨k0, hk0lt, rfl⟩
        rw [if_pos (And.intro hu hv), Finset.sum_eq_single_of_mem _ hm]
        · rw [if_pos (And.intro hu hm), if_pos (And.intro hm hv)]
          have e1 : Index.val [(k0 : ℤ)] = (k0 : ℤ) := rfl
          rw [e1, bracket_of_true hk0.symm, mul_one, show (k0 : ℤ) + θ.low ρ = θ.A ρ v by omega]
        · intro b hb hne
          obtain ⟨k, _, rfl⟩ := (mem_indices_singleton _ _).1 hb
          have hne' : k ≠ k0 := fun h => hne (by rw [h])
          have hb0 : bracket (θ.A ρ v - θ.low ρ = Index.val [(k : ℤ)]) = 0 :=
            bracket_of_false (fun h => hne' (by change θ.A ρ v - θ.low ρ = (k : ℤ) at h; omega))
          simp [hb0]
      · simp [hv]
    · simp [hu]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleRow_preserves : ruleRow.PreservesTypes := by
  intro θ ρ _ _
  simp [WellTyped, ruleRow]

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleCol_preserves : ruleCol.PreservesTypes := by
  intro θ ρ _ _
  simp [WellTyped, ruleCol]


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleRow_sound : ruleRow.Sound := ⟨ruleRow_meaning, ruleRow_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleCol_sound : ruleCol.Sound := ⟨ruleCol_meaning, ruleCol_preserves⟩

/-- An index-valued formula, an encoding into an intermediate shape, and a decoding.
The remaining entry formula reads the extracted side only through this value. -/
structure EncodedInst where
  rows : Shape
  cols : Shape
  κ : Shape
  A : Env → Index → Index
  encode : Env → Index → Index
  decode : Env → Index → Index
  s : EntryFormula

/-- Extract a row formula through any encoding whose decoding recovers its values.
The encoded values must belong to the intermediate shape. -/
noncomputable def ruleEncodedRow : Rule where
  name := "Index-map extraction (encoded row)"
  Inst := EncodedInst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.s ρ (θ.A ρ u) v
  rhs θ := .mul
    (.comp θ.rows θ.κ fun ρ u k => bracket (θ.encode ρ (θ.A ρ u) = k))
    (.comp θ.κ θ.cols fun ρ k v => θ.s ρ (θ.decode ρ k) v)
  side θ ρ := ∀ u ∈ indices (θ.rows.eval ρ),
    θ.encode ρ (θ.A ρ u) ∈ indices (θ.κ.eval ρ) ∧
    θ.decode ρ (θ.encode ρ (θ.A ρ u)) = θ.A ρ u

theorem ruleEncodedRow_meaning : ruleEncodedRow.PreservesMeaning := by
  classical
  intro θ ρ hs _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleEncodedRow, den_mul_entry, den_comp_cols, den_comp_entry]
    by_cases hu : u ∈ indices (θ.rows.eval ρ)
    · by_cases hv : v ∈ indices (θ.cols.eval ρ)
      · simp [hu, hv, bracket, (hs u hu).1, (hs u hu).2]
      · simp [hv]
    · simp [hu]

theorem ruleEncodedRow_preserves : ruleEncodedRow.PreservesTypes := by
  intro θ ρ _ _
  exact ⟨trivial, trivial, rfl⟩

theorem ruleEncodedRow_sound : ruleEncodedRow.Sound := ⟨ruleEncodedRow_meaning, ruleEncodedRow_preserves⟩

/-- Extract a column formula through any encoding whose decoding recovers its values.
The encoded values must belong to the intermediate shape. -/
noncomputable def ruleEncodedCol : Rule where
  name := "Index-map extraction (encoded column)"
  Inst := EncodedInst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.s ρ u (θ.A ρ v)
  rhs θ := .mul
    (.comp θ.rows θ.κ fun ρ u k => θ.s ρ u (θ.decode ρ k))
    (.comp θ.κ θ.cols fun ρ k v => bracket (θ.encode ρ (θ.A ρ v) = k))
  side θ ρ := ∀ v ∈ indices (θ.cols.eval ρ),
    θ.encode ρ (θ.A ρ v) ∈ indices (θ.κ.eval ρ) ∧
    θ.decode ρ (θ.encode ρ (θ.A ρ v)) = θ.A ρ v

theorem ruleEncodedCol_meaning : ruleEncodedCol.PreservesMeaning := by
  classical
  intro θ ρ hs _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleEncodedCol, den_mul_entry, den_comp_cols, den_comp_entry]
    by_cases hu : u ∈ indices (θ.rows.eval ρ)
    · by_cases hv : v ∈ indices (θ.cols.eval ρ)
      · simp [hu, hv, bracket, (hs v hv).1, (hs v hv).2]
      · simp [hv]
    · simp [hu]

theorem ruleEncodedCol_preserves : ruleEncodedCol.PreservesTypes := by
  intro θ ρ _ _
  exact ⟨trivial, trivial, rfl⟩

theorem ruleEncodedCol_sound : ruleEncodedCol.Sound := ⟨ruleEncodedCol_meaning, ruleEncodedCol_preserves⟩

end Marble.Rules.IndexMapExtraction
