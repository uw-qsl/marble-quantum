import Marble.Semantics.Basic

/-!
# Helper lemmas for the semantics of symbolic matrix forms

Unfolding lemmas for `den`, facts about shapes and `indices` (membership, sums, cardinality), facts about the
Iverson bracket, and the fact that a well-typed form is `0` outside its row and column shapes. The rewrite-rule
soundness proofs use these.
-/

namespace Marble

/-! ## Shapes -/

@[simp] theorem Shape.eval_nil (ρ : Env) : Shape.eval [] ρ = [] := rfl

@[simp] theorem Shape.eval_cons (m : Size) (σ : Shape) (ρ : Env) :
    Shape.eval (m :: σ) ρ = m ρ :: σ.eval ρ := rfl

theorem Shape.eval_singleton (m : Size) (ρ : Env) : Shape.eval [m] ρ = [m ρ] := rfl

@[simp] theorem Shape.eval_append (σ τ : Shape) (ρ : Env) :
    (σ ++ τ).eval ρ = σ.eval ρ ++ τ.eval ρ := by
  simp [Shape.eval]

@[simp] theorem Shape.length_eval (σ : Shape) (ρ : Env) : (σ.eval ρ).length = σ.length := by
  simp [Shape.eval]

/-! ## Unfolding `den` -/

@[simp] theorem den_comp_rows (ρ : Env) (σ τ : Shape) (f : EntryFormula) :
    (den ρ (.comp σ τ f)).rows = σ.eval ρ := rfl

@[simp] theorem den_comp_cols (ρ : Env) (σ τ : Shape) (f : EntryFormula) :
    (den ρ (.comp σ τ f)).cols = τ.eval ρ := rfl

theorem den_comp_entry (ρ : Env) (σ τ : Shape) (f : EntryFormula) (u v : Index) :
    (den ρ (.comp σ τ f)).entry u v =
      if u ∈ indices (σ.eval ρ) ∧ v ∈ indices (τ.eval ρ) then f ρ u v else 0 := by
  rfl

@[simp] theorem den_scale_rows (ρ : Env) (s : Env → ℂ) (M : Term) :
    (den ρ (.scale s M)).rows = (den ρ M).rows := rfl

@[simp] theorem den_scale_cols (ρ : Env) (s : Env → ℂ) (M : Term) :
    (den ρ (.scale s M)).cols = (den ρ M).cols := rfl

@[simp] theorem den_scale_entry (ρ : Env) (s : Env → ℂ) (M : Term) (u v : Index) :
    (den ρ (.scale s M)).entry u v = s ρ * (den ρ M).entry u v := rfl

@[simp] theorem den_add_rows (ρ : Env) (A B : Term) :
    (den ρ (.add A B)).rows = (den ρ A).rows := rfl

@[simp] theorem den_add_cols (ρ : Env) (A B : Term) :
    (den ρ (.add A B)).cols = (den ρ A).cols := rfl

@[simp] theorem den_add_entry (ρ : Env) (A B : Term) (u v : Index) :
    (den ρ (.add A B)).entry u v = (den ρ A).entry u v + (den ρ B).entry u v := rfl

@[simp] theorem den_mul_rows (ρ : Env) (A B : Term) :
    (den ρ (.mul A B)).rows = (den ρ A).rows := rfl

@[simp] theorem den_mul_cols (ρ : Env) (A B : Term) :
    (den ρ (.mul A B)).cols = (den ρ B).cols := rfl

theorem den_mul_entry (ρ : Env) (A B : Term) (u v : Index) :
    (den ρ (.mul A B)).entry u v =
      ∑ w ∈ indices (den ρ A).cols, (den ρ A).entry u w * (den ρ B).entry w v := rfl

@[simp] theorem den_kron_rows (ρ : Env) (A B : Term) :
    (den ρ (.kron A B)).rows = (den ρ A).rows ++ (den ρ B).rows := rfl

@[simp] theorem den_kron_cols (ρ : Env) (A B : Term) :
    (den ρ (.kron A B)).cols = (den ρ A).cols ++ (den ρ B).cols := rfl

theorem den_kron_entry (ρ : Env) (A B : Term) (u v : Index) :
    (den ρ (.kron A B)).entry u v =
      (den ρ A).entry (u.take (den ρ A).rows.length) (v.take (den ρ A).cols.length) *
        (den ρ B).entry (u.drop (den ρ A).rows.length) (v.drop (den ρ A).cols.length) := rfl

@[simp] theorem den_sum_rows (ρ : Env) (τ r c : Shape) (M : Index → Term) :
    (den ρ (.sum τ r c M)).rows = r.eval ρ := rfl

@[simp] theorem den_sum_cols (ρ : Env) (τ r c : Shape) (M : Index → Term) :
    (den ρ (.sum τ r c M)).cols = c.eval ρ := rfl

theorem den_sum_entry (ρ : Env) (τ r c : Shape) (M : Index → Term) (u v : Index) :
    (den ρ (.sum τ r c M)).entry u v = ∑ x ∈ indices (τ.eval ρ), (den ρ (M x)).entry u v := rfl

@[simp] theorem den_dsum_rows (ρ : Env) (τ r c : Shape) (M : Index → Term) :
    (den ρ (.dsum τ r c M)).rows = τ.eval ρ ++ r.eval ρ := rfl

@[simp] theorem den_dsum_cols (ρ : Env) (τ r c : Shape) (M : Index → Term) :
    (den ρ (.dsum τ r c M)).cols = τ.eval ρ ++ c.eval ρ := rfl

theorem den_dsum_entry (ρ : Env) (τ r c : Shape) (M : Index → Term) (u v : Index) :
    (den ρ (.dsum τ r c M)).entry u v =
      if u.take τ.length = v.take τ.length ∧ u.take τ.length ∈ indices (τ.eval ρ) then
        (den ρ (M (u.take τ.length))).entry (u.drop τ.length) (v.drop τ.length)
      else 0 := by
  rfl

/-! ## Membership in `indices` -/

@[simp] theorem mem_indices_nil (u : Index) : u ∈ indices [] ↔ u = [] := by
  simp [indices]

theorem mem_indices_cons (m : ℕ) (ms : List ℕ) (u : Index) :
    u ∈ indices (m :: ms) ↔ ∃ k : ℕ, k < m ∧ ∃ t, t ∈ indices ms ∧ u = (k : ℤ) :: t := by
  simp only [indices, Finset.mem_image, Finset.mem_product, Finset.mem_range]
  constructor
  · rintro ⟨⟨k, t⟩, ⟨hk, ht⟩, rfl⟩
    exact ⟨k, hk, t, ht, rfl⟩
  · rintro ⟨k, hk, t, ht, rfl⟩
    exact ⟨⟨k, t⟩, ⟨hk, ht⟩, rfl⟩

theorem mem_indices_singleton (m : ℕ) (u : Index) :
    u ∈ indices [m] ↔ ∃ k : ℕ, k < m ∧ u = [(k : ℤ)] := by
  rw [mem_indices_cons]
  constructor
  · rintro ⟨k, hk, t, ht, rfl⟩
    rw [mem_indices_nil] at ht
    subst ht
    exact ⟨k, hk, rfl⟩
  · rintro ⟨k, hk, rfl⟩
    exact ⟨k, hk, [], (mem_indices_nil _).2 rfl, rfl⟩

theorem length_of_mem_indices {l : List ℕ} {u : Index} (h : u ∈ indices l) :
    u.length = l.length := by
  induction l generalizing u with
  | nil =>
    rw [mem_indices_nil] at h
    simp [h]
  | cons m ms ih =>
    obtain ⟨k, _, t, ht, rfl⟩ := (mem_indices_cons m ms u).1 h
    simp [ih ht]

theorem mem_indices_append (l₁ l₂ : List ℕ) (u : Index) :
    u ∈ indices (l₁ ++ l₂) ↔ u.take l₁.length ∈ indices l₁ ∧ u.drop l₁.length ∈ indices l₂ := by
  induction l₁ generalizing u with
  | nil => simp
  | cons m ms ih =>
    cases u with
    | nil => simp [mem_indices_cons]
    | cons a t =>
      rw [List.cons_append, mem_indices_cons, mem_indices_cons, List.length_cons,
        List.take_succ_cons, List.drop_succ_cons]
      constructor
      · rintro ⟨k, hk, t', ht', he⟩
        obtain ⟨hat, htt⟩ := List.cons.inj he
        have hm : t ∈ indices (ms ++ l₂) := by rw [htt]; exact ht'
        obtain ⟨h1, h2⟩ := (ih t).1 hm
        exact ⟨⟨k, hk, t.take ms.length, h1, by rw [hat]⟩, h2⟩
      · rintro ⟨⟨k, hk, t', ht', he⟩, h2⟩
        obtain ⟨hat, htt⟩ := List.cons.inj he
        have hm : t ∈ indices (ms ++ l₂) := (ih t).2 ⟨by rw [htt]; exact ht', h2⟩
        exact ⟨k, hk, t, hm, by rw [hat]⟩

theorem append_mem_indices_append {l₁ l₂ : List ℕ} {a b : Index} (ha : a.length = l₁.length) :
    a ++ b ∈ indices (l₁ ++ l₂) ↔ a ∈ indices l₁ ∧ b ∈ indices l₂ := by
  rw [mem_indices_append, List.take_left' ha, List.drop_left' ha]

theorem indices_append (l₁ l₂ : List ℕ) :
    indices (l₁ ++ l₂) = (indices l₁ ×ˢ indices l₂).image (fun p => p.1 ++ p.2) := by
  ext u
  rw [Finset.mem_image]
  constructor
  · intro h
    rw [mem_indices_append] at h
    exact ⟨(u.take l₁.length, u.drop l₁.length), Finset.mem_product.2 h, List.take_append_drop _ _⟩
  · rintro ⟨⟨a, b⟩, hab, rfl⟩
    rw [Finset.mem_product] at hab
    exact (append_mem_indices_append (length_of_mem_indices hab.1)).2 hab

theorem indices_singleton (m : ℕ) :
    indices [m] = (Finset.range m).image (fun k : ℕ => [(k : ℤ)]) := by
  ext u
  rw [mem_indices_singleton, Finset.mem_image]
  constructor
  · rintro ⟨k, hk, rfl⟩
    exact ⟨k, Finset.mem_range.2 hk, rfl⟩
  · rintro ⟨k, hk, rfl⟩
    exact ⟨k, Finset.mem_range.1 hk, rfl⟩

/-! ## Sums over `indices` -/

theorem sum_indices_append {M : Type*} [AddCommMonoid M] (l₁ l₂ : List ℕ) (f : Index → M) :
    ∑ u ∈ indices (l₁ ++ l₂), f u = ∑ a ∈ indices l₁, ∑ b ∈ indices l₂, f (a ++ b) := by
  rw [indices_append, Finset.sum_image, Finset.sum_product]
  rintro ⟨a, b⟩ hab ⟨a', b'⟩ hab' heq
  simp only [Finset.mem_coe, Finset.mem_product] at hab hab'
  have heq' : a ++ b = a' ++ b' := heq
  have ha : a.length = a'.length := by
    rw [length_of_mem_indices hab.1, length_of_mem_indices hab'.1]
  obtain ⟨h1, h2⟩ := List.append_inj heq' ha
  rw [h1, h2]

theorem sum_indices_singleton {M : Type*} [AddCommMonoid M] (m : ℕ) (f : Index → M) :
    ∑ u ∈ indices [m], f u = ∑ k ∈ Finset.range m, f [(k : ℤ)] := by
  rw [indices_singleton, Finset.sum_image]
  intro x _ y _ hxy
  simpa using hxy

theorem card_indices (l : List ℕ) : (indices l).card = l.prod := by
  induction l with
  | nil => simp [indices]
  | cons m ms ih =>
    have hinj : Function.Injective (fun p : ℕ × Index => (p.1 : ℤ) :: p.2) := by
      rintro ⟨a, b⟩ ⟨a', b'⟩ h
      simp only [List.cons.injEq, Nat.cast_inj] at h
      obtain ⟨rfl, rfl⟩ := h
      rfl
    rw [indices, Finset.card_image_of_injective _ hinj, Finset.card_product, ih, Finset.card_range,
      List.prod_cons]

/-! ## The Iverson bracket -/

theorem bracket_eq_ite (P : Prop) [Decidable P] : bracket P = if P then 1 else 0 := by
  by_cases h : P <;> simp [bracket, h]

theorem bracket_of_true {P : Prop} (h : P) : bracket P = 1 := by
  simp [bracket, h]

theorem bracket_of_false {P : Prop} (h : ¬P) : bracket P = 0 := by
  simp [bracket, h]

theorem bracket_mul_bracket (P Q : Prop) : bracket P * bracket Q = bracket (P ∧ Q) := by
  by_cases hp : P <;> by_cases hq : Q <;> simp [bracket, hp, hq]

theorem sum_bracket_eq_mul {α : Type*} [DecidableEq α] (s : Finset α) (a : α) (f : α → ℂ) :
    ∑ x ∈ s, bracket (x = a) * f x = bracket (a ∈ s) * f a := by
  have key : ∀ x, bracket (x = a) * f x = if x = a then f x else 0 := by
    intro x
    by_cases hx : x = a <;> simp [bracket, hx]
  simp only [key]
  rw [Finset.sum_ite_eq']
  by_cases ha : a ∈ s <;> simp [bracket, ha]

/-! ## Well-typed forms vanish outside their shapes -/

theorem entry_eq_zero_rows_aux (ρ : Env) (A : Term) :
    WellTyped ρ A → ∀ u v : Index, u ∉ indices (den ρ A).rows → (den ρ A).entry u v = 0 := by
  induction A with
  | comp σ τ f =>
    intro _ u v hu
    rw [den_comp_rows] at hu
    have hc : ¬ (u ∈ indices (σ.eval ρ) ∧ v ∈ indices (τ.eval ρ)) := fun h => hu h.1
    rw [den_comp_entry, ite_eq_right hc]
  | scale s M ih =>
    intro hW u v hu
    rw [den_scale_rows] at hu
    rw [den_scale_entry, ih hW u v hu, mul_zero]
  | add A B ihA ihB =>
    intro hW u v hu
    simp only [WellTyped] at hW
    obtain ⟨hA, hB, hrows, _⟩ := hW
    rw [den_add_rows] at hu
    rw [den_add_entry, ihA hA u v hu, ihB hB u v (by rw [← hrows]; exact hu), add_zero]
  | mul A B ihA ihB =>
    intro hW u v hu
    simp only [WellTyped] at hW
    rw [den_mul_rows] at hu
    rw [den_mul_entry]
    apply Finset.sum_eq_zero
    intro w _
    rw [ihA hW.1 u w hu, zero_mul]
  | kron A B ihA ihB =>
    intro hW u v hu
    simp only [WellTyped] at hW
    rw [den_kron_rows, mem_indices_append, not_and_or] at hu
    rw [den_kron_entry]
    rcases hu with h | h
    · rw [ihA hW.1 _ _ h, zero_mul]
    · rw [ihB hW.2 _ _ h, mul_zero]
  | sum τ r c M ih =>
    intro hW u v hu
    simp only [WellTyped] at hW
    rw [den_sum_rows] at hu
    rw [den_sum_entry]
    apply Finset.sum_eq_zero
    intro x hx
    obtain ⟨hWx, hrowsx, _⟩ := hW x hx
    exact ih x hWx u v (by rw [hrowsx]; exact hu)
  | dsum τ r c M ih =>
    intro hW u v hu
    simp only [WellTyped] at hW
    rw [den_dsum_rows, mem_indices_append, Shape.length_eval] at hu
    rw [den_dsum_entry]
    by_cases h : u.take τ.length = v.take τ.length ∧ u.take τ.length ∈ indices (τ.eval ρ)
    · rw [ite_eq_left h]
      obtain ⟨hWx, hrowsx, _⟩ := hW _ h.2
      refine ih _ hWx _ _ ?_
      rw [hrowsx]
      exact fun hd => hu ⟨h.2, hd⟩
    · rw [ite_eq_right h]

theorem entry_eq_zero_cols_aux (ρ : Env) (A : Term) :
    WellTyped ρ A → ∀ u v : Index, v ∉ indices (den ρ A).cols → (den ρ A).entry u v = 0 := by
  induction A with
  | comp σ τ f =>
    intro _ u v hv
    rw [den_comp_cols] at hv
    have hc : ¬ (u ∈ indices (σ.eval ρ) ∧ v ∈ indices (τ.eval ρ)) := fun h => hv h.2
    rw [den_comp_entry, ite_eq_right hc]
  | scale s M ih =>
    intro hW u v hv
    rw [den_scale_cols] at hv
    rw [den_scale_entry, ih hW u v hv, mul_zero]
  | add A B ihA ihB =>
    intro hW u v hv
    simp only [WellTyped] at hW
    obtain ⟨hA, hB, _, hcols⟩ := hW
    rw [den_add_cols] at hv
    rw [den_add_entry, ihA hA u v hv, ihB hB u v (by rw [← hcols]; exact hv), add_zero]
  | mul A B ihA ihB =>
    intro hW u v hv
    simp only [WellTyped] at hW
    rw [den_mul_cols] at hv
    rw [den_mul_entry]
    apply Finset.sum_eq_zero
    intro w _
    rw [ihB hW.2.1 w v hv, mul_zero]
  | kron A B ihA ihB =>
    intro hW u v hv
    simp only [WellTyped] at hW
    rw [den_kron_cols, mem_indices_append, not_and_or] at hv
    rw [den_kron_entry]
    rcases hv with h | h
    · rw [ihA hW.1 _ _ h, zero_mul]
    · rw [ihB hW.2 _ _ h, mul_zero]
  | sum τ r c M ih =>
    intro hW u v hv
    simp only [WellTyped] at hW
    rw [den_sum_cols] at hv
    rw [den_sum_entry]
    apply Finset.sum_eq_zero
    intro x hx
    obtain ⟨hWx, _, hcolsx⟩ := hW x hx
    exact ih x hWx u v (by rw [hcolsx]; exact hv)
  | dsum τ r c M ih =>
    intro hW u v hv
    simp only [WellTyped] at hW
    rw [den_dsum_cols, mem_indices_append, Shape.length_eval] at hv
    rw [den_dsum_entry]
    by_cases h : u.take τ.length = v.take τ.length ∧ u.take τ.length ∈ indices (τ.eval ρ)
    · rw [ite_eq_left h]
      obtain ⟨hWx, _, hcolsx⟩ := hW _ h.2
      refine ih _ hWx _ _ ?_
      rw [hcolsx]
      have hv' : v.take τ.length ∈ indices (τ.eval ρ) := by rw [← h.1]; exact h.2
      exact fun hd => hv ⟨hv', hd⟩
    · rw [ite_eq_right h]

/-- A well-typed form has entry `0` in every row whose index is not in its row shape. -/
theorem WellTyped.entry_eq_zero_of_not_mem_rows {ρ : Env} {A : Term} {u v : Index}
    (hA : WellTyped ρ A) (hu : u ∉ indices (den ρ A).rows) : (den ρ A).entry u v = 0 :=
  entry_eq_zero_rows_aux ρ A hA u v hu

/-- A well-typed form has entry `0` in every column whose index is not in its column shape. -/
theorem WellTyped.entry_eq_zero_of_not_mem_cols {ρ : Env} {A : Term} {u v : Index}
    (hA : WellTyped ρ A) (hv : v ∉ indices (den ρ A).cols) : (den ρ A).entry u v = 0 :=
  entry_eq_zero_cols_aux ρ A hA u v hv

end Marble
