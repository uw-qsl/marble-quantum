import Marble.Rewriting.Rule

/-!
# Windows

A periodic stencil `S` on `m` nodes (indices `0, …, m − 1`, arranged in a cycle) with constant coefficients `s_δ`,

  `S[i, j] = Σ_δ s_δ · [j = (i + δ) mod m]`,

is written with windows of `w` consecutive nodes. There is one window starting at each node `e`; position `z` of
window `e` (for `0 ≤ z < w`) is the node `(e + z) mod m`. Then

  `S   →   G @ (I ⊗ K) @ G†`

where

* `G[i, (e, z)] = [i = (e + z) mod m]` places position `z` of window `e` at its node, and `G†` is its transpose (`G`
  is real);
* `I ⊗ K` applies the same `w × w` block `K` to every window, with
  `K[z, z'] = Σ_δ s_δ · [z' = z + δ] / (w − |δ|)`.

Each offset `δ` appears in `w − |δ|` places of `K`, which is why its coefficient is divided by `w − |δ|`.

Side condition: every offset is shorter than a window, `|δ| < w`.
-/

namespace Marble.Rules.Windows

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The number of nodes `m`. -/
  m : Size
  /-- The offsets `δ` of the stencil. -/
  offsets : Finset ℤ
  /-- The coefficient `s_δ` of each offset. It depends only on the environment, not on any index: the stencil has
  constant coefficients. -/
  s : ℤ → Env → ℂ
  /-- The number of nodes `w` in a window. -/
  w : ℕ

/-- The size `w` of a window, as a size. -/
def windowSize (θ : Inst) : Size := fun _ => θ.w

/-- The node at position `z` of window `e`, for a window index `ez = (e, z)`. -/
def node (θ : Inst) (ρ : Env) (ez : Index) : ℤ := (ez.getD 0 0 + ez.getD 1 0) % (θ.m ρ : ℤ)

/-- The stencil `S[i, j] = Σ_δ s_δ · [j = (i + δ) mod m]` on `Range m`. -/
noncomputable def stencil (θ : Inst) : Term :=
  .comp [θ.m] [θ.m] fun ρ i j => ∑ δ ∈ θ.offsets, θ.s δ ρ * bracket (j.val = (i.val + δ) % (θ.m ρ : ℤ))

/-- `G[i, (e, z)] = [i = (e + z) mod m]`. -/
noncomputable def G (θ : Inst) : Term :=
  .comp [θ.m] [θ.m, windowSize θ] fun ρ i ez => bracket (i.val = node θ ρ ez)

/-- `G†[(e, z), j] = [j = (e + z) mod m]`, the transpose of `G`. -/
noncomputable def Gdagger (θ : Inst) : Term :=
  .comp [θ.m, windowSize θ] [θ.m] fun ρ ez j => bracket (j.val = node θ ρ ez)

/-- `K[z, z'] = Σ_δ s_δ · [z' = z + δ] / (w − |δ|)`. -/
noncomputable def K (θ : Inst) : Term :=
  .comp [windowSize θ] [windowSize θ] fun ρ z z' =>
    ∑ δ ∈ θ.offsets, θ.s δ ρ * bracket (z'.val = z.val + δ) / (((θ.w : ℤ) - |δ| : ℤ) : ℂ)

/-- `S  →  G @ (I ⊗ K) @ G†`, where every offset satisfies `|δ| < w`. -/
noncomputable def rule : Rule where
  name := "Windows"
  Inst := Inst
  lhs θ := stencil θ
  rhs θ := .mul (.mul (G θ) (.kron (.ident [θ.m]) (K θ))) (Gdagger θ)
  side θ _ := ∀ δ ∈ θ.offsets, |δ| < (θ.w : ℤ)

/-! ## Helper lemmas -/

/-- A weighted sum of brackets `[x = a]` over `range m` keeps only the term at `x = a`. -/
theorem sum_range_bracket_int (m : ℕ) (a : ℤ) (f : ℕ → ℂ) :
    ∑ x ∈ Finset.range m, bracket ((x : ℤ) = a) * f x =
      bracket (0 ≤ a ∧ a < (m : ℤ)) * f a.toNat := by
  by_cases h : 0 ≤ a ∧ a < (m : ℤ)
  · have hat : ((a.toNat : ℕ) : ℤ) = a := Int.toNat_of_nonneg h.1
    have hlt : a.toNat < m := by
      have := h.2
      omega
    rw [bracket_of_true h, one_mul, Finset.sum_eq_single a.toNat]
    · rw [bracket_of_true hat, one_mul]
    · intro x _ hne
      have hxa : ¬ ((x : ℤ) = a) := fun h' => hne (by omega)
      rw [bracket_of_false hxa, zero_mul]
    · intro hn
      exact absurd (Finset.mem_range.2 hlt) hn
  · rw [bracket_of_false h, zero_mul]
    apply Finset.sum_eq_zero
    intro x hx
    have hx' : x < m := Finset.mem_range.1 hx
    have hxa : ¬ ((x : ℤ) = a) := fun h' => h ⟨by omega, by omega⟩
    rw [bracket_of_false hxa, zero_mul]

/-- A weighted sum of brackets `[e = e']` over `range m` keeps only the term at `e = e'`. -/
theorem sum_range_bracket_natCast (m e' : ℕ) (he : e' < m) (F : ℕ → ℂ) :
    ∑ e ∈ Finset.range m, bracket ((e : ℤ) = (e' : ℤ)) * F e = F e' := by
  rw [Finset.sum_eq_single e']
  · rw [bracket_of_true (P := (e' : ℤ) = (e' : ℤ)) rfl, one_mul]
  · intro e _ hne
    have hee : ¬ ((e : ℤ) = (e' : ℤ)) := fun h => hne (by exact_mod_cast h)
    rw [bracket_of_false hee, zero_mul]
  · intro h
    exact absurd (Finset.mem_range.2 he) h

/-- For `0 ≤ u < m` and `0 ≤ e < m`: `(e + z) mod m = u` exactly when `e = (u - z) mod m`. -/
theorem emod_add_eq_iff {m u z e : ℤ} (hu : 0 ≤ u) (hu' : u < m) (he : 0 ≤ e)
    (he' : e < m) : (e + z) % m = u ↔ e = (u - z) % m := by
  constructor
  · intro h
    have h1 : Int.ModEq m (e + z) u := by
      unfold Int.ModEq
      rw [h, Int.emod_eq_of_lt hu hu']
    have h2 : Int.ModEq m e (u - z) := by
      have h3 := h1.sub_right z
      simpa using h3
    have h4 : e % m = (u - z) % m := h2
    rw [← h4, Int.emod_eq_of_lt he he']
  · intro h
    have h1 : Int.ModEq m ((u - z) % m + z) (u - z + z) :=
      (Int.mod_modEq (u - z) m).add_right z
    rw [← h, sub_add_cancel] at h1
    unfold Int.ModEq at h1
    rw [h1, Int.emod_eq_of_lt hu hu']

/-- Over the window starts `e`, exactly one `e` places position `z` on node `u` and position `z'` on node
`v` when `v = u + (z' - z)` (mod `m`): the sum of the products of the two brackets is one bracket. -/
theorem sum_emod_eq (m : ℕ) (u v z z' : ℤ) (hu0 : 0 ≤ u) (hu1 : u < (m : ℤ)) :
    ∑ e ∈ Finset.range m,
        bracket (u = ((e : ℤ) + z) % (m : ℤ)) * bracket (v = ((e : ℤ) + z') % (m : ℤ)) =
      bracket (v = (u + (z' - z)) % (m : ℤ)) := by
  have hm : (0 : ℤ) < (m : ℤ) := by omega
  have he0nn : 0 ≤ (u - z) % (m : ℤ) := Int.emod_nonneg _ hm.ne'
  have he0lt : (u - z) % (m : ℤ) < (m : ℤ) := Int.emod_lt_of_pos _ hm
  have step1 : ∀ e ∈ Finset.range m,
      bracket (u = ((e : ℤ) + z) % (m : ℤ)) * bracket (v = ((e : ℤ) + z') % (m : ℤ)) =
        bracket ((e : ℤ) = (u - z) % (m : ℤ)) * bracket (v = ((e : ℤ) + z') % (m : ℤ)) := by
    intro e he
    have he0 : (0 : ℤ) ≤ (e : ℤ) := Nat.cast_nonneg e
    have he1 : (e : ℤ) < (m : ℤ) := by
      have := Finset.mem_range.1 he
      exact_mod_cast this
    have hiff : (u = ((e : ℤ) + z) % (m : ℤ)) ↔ ((e : ℤ) = (u - z) % (m : ℤ)) :=
      (eq_comm).trans (emod_add_eq_iff hu0 hu1 he0 he1)
    rw [hiff]
  rw [Finset.sum_congr rfl step1,
    sum_range_bracket_int m ((u - z) % (m : ℤ)) (fun e => bracket (v = ((e : ℤ) + z') % (m : ℤ)))]
  have hcast : (((u - z) % (m : ℤ)).toNat : ℤ) = (u - z) % (m : ℤ) := Int.toNat_of_nonneg he0nn
  rw [bracket_of_true (And.intro he0nn he0lt), one_mul, hcast]
  have hmod : ((u - z) % (m : ℤ) + z') % (m : ℤ) = (u + (z' - z)) % (m : ℤ) := by
    have h1 : Int.ModEq (m : ℤ) ((u - z) % (m : ℤ) + z') (u - z + z') :=
      (Int.mod_modEq (u - z) (m : ℤ)).add_right z'
    have h2 : u - z + z' = u + (z' - z) := by ring
    rw [h2] at h1
    exact h1
  rw [hmod]

/-- The number of pairs `(z, z') ∈ [0, w)²` with `z' = z + δ` is `w - |δ|`, when `|δ| < w`. -/
theorem card_shift (w : ℕ) (δ : ℤ) (hδ : |δ| < (w : ℤ)) :
    ∑ z ∈ Finset.range w, ∑ z' ∈ Finset.range w, bracket ((z' : ℤ) = (z : ℤ) + δ) =
      ((((w : ℤ) - |δ|) : ℤ) : ℂ) := by
  have inner : ∀ z ∈ Finset.range w,
      ∑ z' ∈ Finset.range w, bracket ((z' : ℤ) = (z : ℤ) + δ) =
        bracket (0 ≤ (z : ℤ) + δ ∧ (z : ℤ) + δ < (w : ℤ)) := by
    intro z _
    have h := sum_range_bracket_int w ((z : ℤ) + δ) (fun _ => 1)
    simpa using h
  rw [Finset.sum_congr rfl inner]
  simp only [bracket_eq_ite]
  rw [Finset.sum_boole]
  rcases le_total 0 δ with h0 | h0
  · rw [abs_of_nonneg h0] at hδ ⊢
    have hd : (δ.toNat : ℤ) = δ := Int.toNat_of_nonneg h0
    have hf : (Finset.range w).filter (fun z : ℕ => 0 ≤ (z : ℤ) + δ ∧ (z : ℤ) + δ < (w : ℤ)) =
        Finset.range (w - δ.toNat) := by
      ext z
      simp only [Finset.mem_filter, Finset.mem_range]
      omega
    rw [hf, Finset.card_range]
    have hz : ((w - δ.toNat : ℕ) : ℤ) = (w : ℤ) - δ := by omega
    rw [← hz]
    norm_cast
  · rw [abs_of_nonpos h0] at hδ ⊢
    have hd : ((-δ).toNat : ℤ) = -δ := Int.toNat_of_nonneg (by omega)
    have hf : (Finset.range w).filter (fun z : ℕ => 0 ≤ (z : ℤ) + δ ∧ (z : ℤ) + δ < (w : ℤ)) =
        Finset.Ico (-δ).toNat w := by
      ext z
      simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]
      omega
    rw [hf, Nat.card_Ico]
    have hz : ((w - (-δ).toNat : ℕ) : ℤ) = (w : ℤ) - -δ := by omega
    rw [← hz]
    norm_cast

/-- The double sum `∑_{z, z'} K[z, z'] · B(z' - z)` for `K[z, z'] = ∑_δ s_δ [z' = z + δ] / (w - |δ|)` collapses
to the stencil sum `∑_δ s_δ B(δ)`. -/
theorem sum_offsets_eq (w : ℕ) (offsets : Finset ℤ) (s : ℤ → ℂ)
    (hside : ∀ δ ∈ offsets, |δ| < (w : ℤ)) (B : ℤ → ℂ) :
    ∑ z ∈ Finset.range w, ∑ z' ∈ Finset.range w,
        (∑ δ ∈ offsets, s δ * bracket ((z' : ℤ) = (z : ℤ) + δ) / ((((w : ℤ) - |δ|) : ℤ) : ℂ)) *
          B ((z' : ℤ) - (z : ℤ))
      = ∑ δ ∈ offsets, s δ * B δ := by
  have hpt : ∀ (z z' : ℕ) (δ : ℤ), bracket ((z' : ℤ) = (z : ℤ) + δ) * B ((z' : ℤ) - (z : ℤ)) =
      bracket ((z' : ℤ) = (z : ℤ) + δ) * B δ := by
    intro z z' δ
    by_cases h : (z' : ℤ) = (z : ℤ) + δ
    · rw [bracket_of_true h, one_mul, one_mul, show (z' : ℤ) - (z : ℤ) = δ by omega]
    · rw [bracket_of_false h, zero_mul, zero_mul]
  have hterm : ∀ (z z' : ℕ),
      (∑ δ ∈ offsets, s δ * bracket ((z' : ℤ) = (z : ℤ) + δ) / ((((w : ℤ) - |δ|) : ℤ) : ℂ)) *
          B ((z' : ℤ) - (z : ℤ)) =
        ∑ δ ∈ offsets, (s δ / ((((w : ℤ) - |δ|) : ℤ) : ℂ)) *
          (bracket ((z' : ℤ) = (z : ℤ) + δ) * B δ) := by
    intro z z'
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro δ _
    rw [← hpt z z' δ]
    ring
  simp only [hterm]
  calc ∑ z ∈ Finset.range w, ∑ z' ∈ Finset.range w, ∑ δ ∈ offsets,
        (s δ / ((((w : ℤ) - |δ|) : ℤ) : ℂ)) * (bracket ((z' : ℤ) = (z : ℤ) + δ) * B δ)
      = ∑ z ∈ Finset.range w, ∑ δ ∈ offsets, ∑ z' ∈ Finset.range w,
        (s δ / ((((w : ℤ) - |δ|) : ℤ) : ℂ)) * (bracket ((z' : ℤ) = (z : ℤ) + δ) * B δ) :=
        Finset.sum_congr rfl (fun z _ => Finset.sum_comm)
    _ = ∑ δ ∈ offsets, ∑ z ∈ Finset.range w, ∑ z' ∈ Finset.range w,
        (s δ / ((((w : ℤ) - |δ|) : ℤ) : ℂ)) * (bracket ((z' : ℤ) = (z : ℤ) + δ) * B δ) :=
        Finset.sum_comm
    _ = ∑ δ ∈ offsets, s δ * B δ := by
        apply Finset.sum_congr rfl
        intro δ hδ
        have hc : ((((w : ℤ) - |δ|) : ℤ) : ℂ) ≠ 0 := by
          have h1 := hside δ hδ
          exact_mod_cast (show (w : ℤ) - |δ| ≠ 0 by omega)
        simp only [← Finset.mul_sum, ← Finset.sum_mul]
        rw [card_shift w δ (hside δ hδ), ← mul_assoc, div_mul_cancel₀ _ hc]

/-- Swapping three sums over `ℕ`-indexed finsets. -/
theorem sum_swap3 {M : Type*} [AddCommMonoid M] (s t r : Finset ℕ) (F : ℕ → ℕ → ℕ → M) :
    ∑ e ∈ s, ∑ f ∈ t, ∑ g ∈ r, F e f g = ∑ g ∈ r, ∑ f ∈ t, ∑ e ∈ s, F e f g :=
  calc ∑ e ∈ s, ∑ f ∈ t, ∑ g ∈ r, F e f g = ∑ f ∈ t, ∑ e ∈ s, ∑ g ∈ r, F e f g := Finset.sum_comm
    _ = ∑ f ∈ t, ∑ g ∈ r, ∑ e ∈ s, F e f g := Finset.sum_congr rfl (fun _ _ => Finset.sum_comm)
    _ = ∑ g ∈ r, ∑ f ∈ t, ∑ e ∈ s, F e f g := Finset.sum_comm

/-- The window indices `[e, z]` of `Range m × Range w` are summed as a double sum. -/
theorem sum_indices_two {M : Type*} [AddCommMonoid M] (m w : ℕ) (f : Index → M) :
    ∑ x ∈ indices [m, w], f x = ∑ e ∈ Finset.range m, ∑ z ∈ Finset.range w, f [(e : ℤ), (z : ℤ)] := by
  have h : indices [m, w] = indices ([m] ++ [w]) := rfl
  rw [h, sum_indices_append]
  simp only [sum_indices_singleton, List.singleton_append]

/-! ## Entries of the forms on the right side -/

theorem entry_G (θ : Inst) (ρ : Env) {u : Index} (hu : u ∈ indices [θ.m ρ]) {e z : ℕ}
    (he : e < θ.m ρ) (hz : z < θ.w) :
    (den ρ (G θ)).entry u [(e : ℤ), (z : ℤ)] = bracket (u.val = ((e : ℤ) + z) % (θ.m ρ : ℤ)) := by
  have hmem : [(e : ℤ), (z : ℤ)] ∈ indices [θ.m ρ, θ.w] :=
    (mem_indices_cons _ _ _).2 ⟨e, he, [(z : ℤ)], (mem_indices_singleton _ _).2 ⟨z, hz, rfl⟩, rfl⟩
  unfold G
  rw [den_comp_entry]
  split_ifs with h
  · rfl
  · exact (h ⟨hu, hmem⟩).elim

theorem entry_Gd (θ : Inst) (ρ : Env) {v : Index} (hv : v ∈ indices [θ.m ρ]) {e z : ℕ}
    (he : e < θ.m ρ) (hz : z < θ.w) :
    (den ρ (Gdagger θ)).entry [(e : ℤ), (z : ℤ)] v =
      bracket (v.val = ((e : ℤ) + z) % (θ.m ρ : ℤ)) := by
  have hmem : [(e : ℤ), (z : ℤ)] ∈ indices [θ.m ρ, θ.w] :=
    (mem_indices_cons _ _ _).2 ⟨e, he, [(z : ℤ)], (mem_indices_singleton _ _).2 ⟨z, hz, rfl⟩, rfl⟩
  unfold Gdagger
  rw [den_comp_entry]
  split_ifs with h
  · rfl
  · exact (h ⟨hmem, hv⟩).elim

theorem entry_G_zero (θ : Inst) (ρ : Env) {u : Index} (hu : u ∉ indices [θ.m ρ]) (e z : ℤ) :
    (den ρ (G θ)).entry u [e, z] = 0 := by
  unfold G
  rw [den_comp_entry]
  split_ifs with h
  · exact (hu h.1).elim
  · rfl

theorem entry_Gd_zero (θ : Inst) (ρ : Env) {v : Index} (hv : v ∉ indices [θ.m ρ]) (e z : ℤ) :
    (den ρ (Gdagger θ)).entry [e, z] v = 0 := by
  unfold Gdagger
  rw [den_comp_entry]
  split_ifs with h
  · exact (hv h.2).elim
  · rfl

theorem entry_I (θ : Inst) (ρ : Env) {e e' : ℕ} (he : e < θ.m ρ) (he' : e' < θ.m ρ) :
    (den ρ (Term.ident [θ.m])).entry [(e : ℤ)] [(e' : ℤ)] = bracket ((e : ℤ) = (e' : ℤ)) := by
  unfold Term.ident
  rw [den_comp_entry]
  split_ifs with h
  · simp
  · exact (h ⟨(mem_indices_singleton (θ.m ρ) _).2 ⟨e, he, rfl⟩,
      (mem_indices_singleton (θ.m ρ) _).2 ⟨e', he', rfl⟩⟩).elim

theorem entry_K (θ : Inst) (ρ : Env) {z z' : ℕ} (hz : z < θ.w) (hz' : z' < θ.w) :
    (den ρ (K θ)).entry [(z : ℤ)] [(z' : ℤ)] =
      ∑ δ ∈ θ.offsets, θ.s δ ρ * bracket ((z' : ℤ) = (z : ℤ) + δ) / ((((θ.w : ℤ) - |δ|) : ℤ) : ℂ) := by
  unfold K
  rw [den_comp_entry]
  have h1 : [(z : ℤ)] ∈ indices [θ.w] := (mem_indices_singleton _ _).2 ⟨z, hz, rfl⟩
  have h2 : [(z' : ℤ)] ∈ indices [θ.w] := (mem_indices_singleton _ _).2 ⟨z', hz', rfl⟩
  split_ifs with h
  · rfl
  · exact (h ⟨h1, h2⟩).elim

theorem entry_KI (θ : Inst) (ρ : Env) (e z e' z' : ℤ) :
    (den ρ (.kron (Term.ident [θ.m]) (K θ))).entry [e, z] [e', z'] =
      (den ρ (Term.ident [θ.m])).entry [e] [e'] * (den ρ (K θ)).entry [z] [z'] := by
  rw [den_kron_entry]
  rfl

/-- The right side, entry by entry: a sum over the window indices of the two outer factors. -/
theorem rhs_entry (θ : Inst) (ρ : Env) (u v : Index) :
    (den ρ (.mul (.mul (G θ) (.kron (Term.ident [θ.m]) (K θ))) (Gdagger θ))).entry u v =
      ∑ e' ∈ Finset.range (θ.m ρ), ∑ z' ∈ Finset.range θ.w,
        (∑ e ∈ Finset.range (θ.m ρ), ∑ z ∈ Finset.range θ.w,
          (den ρ (G θ)).entry u [(e : ℤ), (z : ℤ)] *
            (den ρ (.kron (Term.ident [θ.m]) (K θ))).entry [(e : ℤ), (z : ℤ)] [(e' : ℤ), (z' : ℤ)]) *
          (den ρ (Gdagger θ)).entry [(e' : ℤ), (z' : ℤ)] v := by
  have hcGKI : (den ρ (.mul (G θ) (.kron (Term.ident [θ.m]) (K θ)))).cols = [θ.m ρ, θ.w] := rfl
  have hcG : (den ρ (G θ)).cols = [θ.m ρ, θ.w] := rfl
  rw [den_mul_entry, hcGKI, sum_indices_two]
  apply Finset.sum_congr rfl
  intro e' _
  apply Finset.sum_congr rfl
  intro z' _
  rw [den_mul_entry, hcG, sum_indices_two]

theorem meaning : rule.PreservesMeaning := by
  rintro (θ : Inst) ρ hside _
  have hside' : ∀ δ ∈ θ.offsets, |δ| < (θ.w : ℤ) := hside
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    dsimp only [rule]
    unfold stencil
    rw [den_comp_entry, rhs_entry]
    by_cases hu : u ∈ indices [θ.m ρ]
    swap
    · simp [hu, entry_G_zero θ ρ hu]
    by_cases hv : v ∈ indices [θ.m ρ]
    swap
    · simp [hv, entry_Gd_zero θ ρ hv]
    obtain ⟨a, ha, rfl⟩ := (mem_indices_singleton _ _).1 hu
    obtain ⟨b, hb, rfl⟩ := (mem_indices_singleton _ _).1 hv
    simp only [Shape.eval_cons, Shape.eval_nil, hu, hv, and_self, ite_true]
    have hmid : ∀ e' ∈ Finset.range (θ.m ρ), ∀ z' ∈ Finset.range θ.w,
        (∑ e ∈ Finset.range (θ.m ρ), ∑ z ∈ Finset.range θ.w,
          (den ρ (G θ)).entry [(a : ℤ)] [(e : ℤ), (z : ℤ)] *
            (den ρ (.kron (Term.ident [θ.m]) (K θ))).entry [(e : ℤ), (z : ℤ)] [(e' : ℤ), (z' : ℤ)]) =
        ∑ z ∈ Finset.range θ.w, bracket ((a : ℤ) = ((e' : ℤ) + (z : ℤ)) % (θ.m ρ : ℤ)) *
          (den ρ (K θ)).entry [(z : ℤ)] [(z' : ℤ)] := by
      intro e' he' z' hz'
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro z hz
      have key : ∀ e ∈ Finset.range (θ.m ρ),
          (den ρ (G θ)).entry [(a : ℤ)] [(e : ℤ), (z : ℤ)] *
            (den ρ (.kron (Term.ident [θ.m]) (K θ))).entry [(e : ℤ), (z : ℤ)] [(e' : ℤ), (z' : ℤ)] =
          bracket ((e : ℤ) = (e' : ℤ)) *
            (bracket ((a : ℤ) = ((e : ℤ) + (z : ℤ)) % (θ.m ρ : ℤ)) *
              (den ρ (K θ)).entry [(z : ℤ)] [(z' : ℤ)]) := by
        intro e he
        rw [entry_G θ ρ hu (Finset.mem_range.1 he) (Finset.mem_range.1 hz), entry_KI,
          entry_I θ ρ (Finset.mem_range.1 he) (Finset.mem_range.1 he')]
        simp only [Index.val, List.headD_cons]
        ring
      rw [Finset.sum_congr rfl key]
      exact sum_range_bracket_natCast (θ.m ρ) e' (Finset.mem_range.1 he') _
    have hGd : ∀ e' ∈ Finset.range (θ.m ρ), ∀ z' ∈ Finset.range θ.w,
        (den ρ (Gdagger θ)).entry [(e' : ℤ), (z' : ℤ)] [(b : ℤ)] =
          bracket ((b : ℤ) = ((e' : ℤ) + (z' : ℤ)) % (θ.m ρ : ℤ)) := by
      intro e' he' z' hz'
      exact entry_Gd θ ρ hv (Finset.mem_range.1 he') (Finset.mem_range.1 hz')
    have hstep : ∀ e' ∈ Finset.range (θ.m ρ), ∀ z' ∈ Finset.range θ.w,
        (∑ e ∈ Finset.range (θ.m ρ), ∑ z ∈ Finset.range θ.w,
          (den ρ (G θ)).entry [(a : ℤ)] [(e : ℤ), (z : ℤ)] *
            (den ρ (.kron (Term.ident [θ.m]) (K θ))).entry [(e : ℤ), (z : ℤ)] [(e' : ℤ), (z' : ℤ)]) *
          (den ρ (Gdagger θ)).entry [(e' : ℤ), (z' : ℤ)] [(b : ℤ)] =
        (∑ z ∈ Finset.range θ.w, bracket ((a : ℤ) = ((e' : ℤ) + (z : ℤ)) % (θ.m ρ : ℤ)) *
          (den ρ (K θ)).entry [(z : ℤ)] [(z' : ℤ)]) *
          bracket ((b : ℤ) = ((e' : ℤ) + (z' : ℤ)) % (θ.m ρ : ℤ)) := by
      intro e' he' z' hz'
      rw [hmid e' he' z' hz', hGd e' he' z' hz']
    rw [Finset.sum_congr rfl (fun e' he' => Finset.sum_congr rfl (fun z' hz' => hstep e' he' z' hz'))]
    simp only [Finset.sum_mul]
    rw [sum_swap3]
    have hfinal : ∀ z ∈ Finset.range θ.w, ∀ z' ∈ Finset.range θ.w,
        ∑ e' ∈ Finset.range (θ.m ρ),
            (bracket ((a : ℤ) = ((e' : ℤ) + (z : ℤ)) % (θ.m ρ : ℤ)) *
              (den ρ (K θ)).entry [(z : ℤ)] [(z' : ℤ)]) *
            bracket ((b : ℤ) = ((e' : ℤ) + (z' : ℤ)) % (θ.m ρ : ℤ))
          = (den ρ (K θ)).entry [(z : ℤ)] [(z' : ℤ)] *
            bracket ((b : ℤ) = ((a : ℤ) + ((z' : ℤ) - (z : ℤ))) % (θ.m ρ : ℤ)) := by
      intro z _ z' _
      rw [← sum_emod_eq (θ.m ρ) (a : ℤ) (b : ℤ) (z : ℤ) (z' : ℤ) (Nat.cast_nonneg a)
        (by exact_mod_cast ha), Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro e' _
      ring
    rw [Finset.sum_congr rfl (fun z hz => Finset.sum_congr rfl (fun z' hz' => hfinal z hz z' hz'))]
    have hK2 : ∀ z ∈ Finset.range θ.w, ∀ z' ∈ Finset.range θ.w,
        (den ρ (K θ)).entry [(z : ℤ)] [(z' : ℤ)] *
            bracket ((b : ℤ) = ((a : ℤ) + ((z' : ℤ) - (z : ℤ))) % (θ.m ρ : ℤ)) =
          (∑ δ ∈ θ.offsets, θ.s δ ρ * bracket ((z' : ℤ) = (z : ℤ) + δ) /
              ((((θ.w : ℤ) - |δ|) : ℤ) : ℂ)) *
            bracket ((b : ℤ) = ((a : ℤ) + ((z' : ℤ) - (z : ℤ))) % (θ.m ρ : ℤ)) := by
      intro z hz z' hz'
      rw [entry_K θ ρ (Finset.mem_range.1 hz) (Finset.mem_range.1 hz')]
    rw [Finset.sum_congr rfl (fun z hz => Finset.sum_congr rfl (fun z' hz' => hK2 z hz z' hz'))]
    exact (sum_offsets_eq θ.w θ.offsets (fun δ => θ.s δ ρ) hside'
      (fun d => bracket ((b : ℤ) = ((a : ℤ) + d) % (θ.m ρ : ℤ)))).symm


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  exact ⟨⟨trivial, ⟨trivial, trivial⟩, rfl⟩, trivial, rfl⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

/-- A finite family of cyclic shifts with coefficients independent of the matrix indices. -/
structure ShiftSumInst where
  m : Size
  family : Shape
  offset : Env → Index → ℤ
  coefficient : Env → Index → ℂ

/-- A periodic stencil is the same finite linear combination of cyclic shift matrices.
There is no restriction on the offsets or the number of nodes. -/
noncomputable def ruleShiftSum : Rule where
  name := "Windows (finite sum of cyclic shifts)"
  Inst := ShiftSumInst
  lhs θ := .comp [θ.m] [θ.m] fun ρ u v =>
    ∑ x ∈ indices (θ.family.eval ρ),
      θ.coefficient ρ x * bracket (v.val = (u.val + θ.offset ρ x) % (θ.m ρ : ℤ))
  rhs θ := .sum θ.family [θ.m] [θ.m] fun x =>
    .scale (fun ρ => θ.coefficient ρ x)
      (.comp [θ.m] [θ.m] fun ρ u v =>
        bracket (v.val = (u.val + θ.offset ρ x) % (θ.m ρ : ℤ)))
  side _ _ := True

theorem ruleShiftSum_meaning : ruleShiftSum.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleShiftSum, den_sum_entry, den_scale_entry, den_comp_entry]
    by_cases h : u ∈ indices [θ.m ρ] ∧ v ∈ indices [θ.m ρ] <;> simp [h]

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleShiftSum_preserves : ruleShiftSum.PreservesTypes := by
  intro θ ρ _ _
  simp [ruleShiftSum, WellTyped]

/-- Expanding a periodic stencil into its cyclic shifts preserves meaning and types. -/
theorem ruleShiftSum_sound : ruleShiftSum.Sound := ⟨ruleShiftSum_meaning, ruleShiftSum_preserves⟩

end Marble.Rules.Windows
