import Marble.Rewriting.Rule
import Marble.Rules.Exploration.Windows

/-!
# Offsets

On `Range N × Range N`, an entry that reads `i` and `j` only through their difference `i − j` is a sum of shifted
identity matrices, one for each possible difference `d`:

  `⟦ g(i − j) ⟧   →   Σ_d g(d) · ⟦ [i = j + d] ⟧`,   `d` running from `1 − N` to `N − 1`.

The sum is written over `d' = d + (N − 1)` in `Range (2N − 1)`. "Reads `i` and `j` only through `i − j`" is
expressed by `g` taking only the difference. No other side condition.
-/

namespace Marble.Rules.Offsets

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- Rows and columns range over `Range N`. -/
  N : Size
  /-- The entry as a function of the difference `i − j`. -/
  g : Env → ℤ → ℂ

/-- The difference `d = d' − (N − 1)` for an index `d'` of `Range (2N − 1)`. -/
def offset (θ : Inst) (ρ : Env) (d' : Index) : ℤ := d'.val - ((θ.N ρ : ℤ) - 1)

/-- `⟦ g(i − j) ⟧  →  Σ_d g(d) · ⟦ [i = j + d] ⟧` over `d = 1 − N, …, N − 1`. No side condition. -/
noncomputable def rule : Rule where
  name := "Offsets"
  Inst := Inst
  lhs θ := .comp [θ.N] [θ.N] fun ρ i j => θ.g ρ (i.val - j.val)
  rhs θ := .sum [fun ρ => 2 * θ.N ρ - 1] [θ.N] [θ.N] fun d' =>
    .scale (fun ρ => θ.g ρ (offset θ ρ d'))
      (.comp [θ.N] [θ.N] fun ρ i j => bracket (i.val = j.val + offset θ ρ d'))
  side _ _ := True

theorem meaning : rule.PreservesMeaning := by
  rintro (θ : Inst) ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    dsimp only [rule]
    rw [den_comp_entry, den_sum_entry]
    simp only [den_scale_entry, den_comp_entry, Shape.eval_cons, Shape.eval_nil]
    by_cases hu : u ∈ indices [θ.N ρ]
    swap
    · simp [hu]
    by_cases hv : v ∈ indices [θ.N ρ]
    swap
    · simp [hv]
    obtain ⟨a, ha, rfl⟩ := (mem_indices_singleton _ _).1 hu
    obtain ⟨b, hb, rfl⟩ := (mem_indices_singleton _ _).1 hv
    simp only [hu, hv, and_self, ite_true, Index.val, List.headD_cons]
    obtain ⟨n0, hn0⟩ : ∃ n0 : ℕ, (n0 : ℤ) = (a : ℤ) - b + ((θ.N ρ : ℤ) - 1) :=
      ⟨((a : ℤ) - b + ((θ.N ρ : ℤ) - 1)).toNat, Int.toNat_of_nonneg (by omega)⟩
    rw [sum_indices_singleton, Finset.sum_eq_single n0]
    · have hoff : offset θ ρ [(n0 : ℤ)] = (a : ℤ) - b := by
        simp only [offset, Index.val, List.headD_cons]
        omega
      have hbr : (a : ℤ) = (b : ℤ) + offset θ ρ [(n0 : ℤ)] := by
        rw [hoff]
        ring
      rw [bracket_of_true hbr, mul_one, hoff]
    · intro k hk hne
      have hk' : ¬ ((a : ℤ) = (b : ℤ) + offset θ ρ [(k : ℤ)]) := by
        simp only [offset, Index.val, List.headD_cons]
        intro h
        apply hne
        have := Finset.mem_range.1 hk
        omega
      rw [bracket_of_false hk', mul_zero]
    · intro h
      exfalso
      apply h
      rw [Finset.mem_range]
      omega


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _ x _
  exact ⟨trivial, rfl, rfl⟩


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

/-- A cyclic difference kernel is a sum of cyclic shift matrices, one per residue. -/
noncomputable def ruleCyclic : Rule where
  name := "Offsets (cyclic shifts)"
  Inst := Inst
  lhs θ := .comp [θ.N] [θ.N] fun ρ i j =>
    θ.g ρ ((i.val - j.val) % (θ.N ρ : ℤ))
  rhs θ := .sum [θ.N] [θ.N] [θ.N] fun d =>
    .scale (fun ρ => θ.g ρ d.val) (.comp [θ.N] [θ.N] fun ρ i j =>
      bracket (i.val = (j.val + d.val) % (θ.N ρ : ℤ)))
  side _ _ := True

/-- Each cyclic shift has exactly one representative in the offset register. -/
private theorem cyclic_sum (N : ℕ) (g : ℤ → ℂ) (i j : ℤ)
    (hi : 0 ≤ i) (hi' : i < (N : ℤ)) :
    g ((i - j) % (N : ℤ)) =
      ∑ d ∈ Finset.range N, g d * bracket (i =
        (j + (d : ℤ)) % (N : ℤ)) := by
  let r := (i - j) % (N : ℤ)
  have hN : (0 : ℤ) < N := by omega
  have hr : 0 ≤ r ∧ r < (N : ℤ) := ⟨Int.emod_nonneg _ hN.ne', Int.emod_lt_of_pos _ hN⟩
  have hpin : ∀ d ∈ Finset.range N,
      (i = (j + (d : ℤ)) % (N : ℤ)) ↔ (d : ℤ) = r := by
    intro d hd
    have hd' : (d : ℤ) < (N : ℤ) := by exact_mod_cast Finset.mem_range.mp hd
    have he := Windows.emod_add_eq_iff (m := (N : ℤ)) (u := i) (z := j) (e := (d : ℤ))
      hi hi' (Int.natCast_nonneg d) hd'
    simpa only [add_comm, eq_comm] using he
  change g r = _
  have hs : (∑ d ∈ Finset.range N, g d * bracket (i =
      (j + (d : ℤ)) % (N : ℤ))) =
      ∑ d ∈ Finset.range N, bracket ((d : ℤ) = r) * g d := by
    apply Finset.sum_congr rfl
    intro d hd
    rw [hpin d hd, mul_comm]
  rw [hs, Windows.sum_range_bracket_int, bracket_of_true hr, one_mul, Int.toNat_of_nonneg hr.1]

theorem ruleCyclic_meaning : ruleCyclic.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleCyclic, den_comp_entry, den_sum_entry, den_scale_entry, Shape.eval_cons, Shape.eval_nil]
    by_cases hu : u ∈ indices [θ.N ρ]
    · by_cases hv : v ∈ indices [θ.N ρ]
      · obtain ⟨i, hi, rfl⟩ := (mem_indices_singleton _ _).1 hu
        obtain ⟨j, hj, rfl⟩ := (mem_indices_singleton _ _).1 hv
        simp only [hu, hv, and_self, ite_true, sum_indices_singleton, Index.val, List.headD_cons]
        exact cyclic_sum _ _ _ _ (by omega) (by omega)
      · simp [hv]
    · simp [hu]

theorem ruleCyclic_preserves : ruleCyclic.PreservesTypes := by
  intro θ ρ _ _ x _
  exact ⟨trivial, rfl, rfl⟩

theorem ruleCyclic_sound : ruleCyclic.Sound := ⟨ruleCyclic_meaning, ruleCyclic_preserves⟩

/-- A square matrix given by an arbitrary entry function. -/
structure TranslationInst where
  N : Size
  B : Env → ℤ → ℤ → ℂ

/-- A matrix invariant under simultaneous interior shifts is the sum of its weighted diagonals.
The weight on a diagonal is its first-row or first-column entry. -/
noncomputable def ruleTranslation : Rule where
  name := "Offsets (translation-invariant matrices)"
  Inst := TranslationInst
  lhs θ := .comp [θ.N] [θ.N] fun ρ i j => θ.B ρ i.val j.val
  rhs θ := rule.rhs ⟨θ.N, fun ρ d => if 0 ≤ d then θ.B ρ d 0 else θ.B ρ 0 (-d)⟩
  side θ ρ := ∀ i j : ℕ, i + 1 < θ.N ρ → j + 1 < θ.N ρ →
    θ.B ρ ((i : ℤ) + 1) ((j : ℤ) + 1) = θ.B ρ i j

/-- Iterating simultaneous translation reaches the first row or the first column. -/
private theorem translation_boundary (N : ℕ) (B : ℕ → ℕ → ℂ)
    (h : ∀ i j, i + 1 < N → j + 1 < N → B (i + 1) (j + 1) = B i j)
    (i j : ℕ) (hi : i < N) (hj : j < N) :
    B i j = if j ≤ i then B (i - j) 0 else B 0 (j - i) := by
  induction i generalizing j with
  | zero => cases j <;> simp
  | succ i ih =>
    cases j with
    | zero => simp
    | succ j =>
      rw [h i j hi hj, ih j (by omega) (by omega)]
      simp

theorem ruleTranslation_meaning : ruleTranslation.PreservesMeaning := by
  rintro (θ : TranslationInst) ρ hside _
  let κ : Inst := ⟨θ.N, fun σ d => if 0 ≤ d then θ.B σ d 0 else θ.B σ 0 (-d)⟩
  change den ρ (ruleTranslation.lhs θ) = den ρ (rule.rhs κ)
  calc
    _ = den ρ (rule.lhs κ) := by
      apply Mat.ext
      · rfl
      · rfl
      · funext u v
        simp only [ruleTranslation, rule, den_comp_entry, Shape.eval_cons, Shape.eval_nil]
        by_cases hu : u ∈ indices [θ.N ρ]
        · by_cases hv : v ∈ indices [θ.N ρ]
          · obtain ⟨i, hi, rfl⟩ := (mem_indices_singleton _ _).1 hu
            obtain ⟨j, hj, rfl⟩ := (mem_indices_singleton _ _).1 hv
            simp only [κ, hu, hv, and_self, ite_true, Index.val, List.headD_cons]
            change θ.B ρ i j =
              if 0 ≤ (i : ℤ) - j then θ.B ρ ((i : ℤ) - j) 0 else θ.B ρ 0 (-((i : ℤ) - j))
            rw [translation_boundary (θ.N ρ) (fun a b => θ.B ρ a b)
              (fun a b ha hb => by simpa using hside a b ha hb) i j hi hj]
            by_cases hji : j ≤ i
            · rw [ite_eq_left hji, ite_eq_left (by omega : 0 ≤ (i : ℤ) - j)]
              congr 1
              omega
            · rw [ite_eq_right hji, ite_eq_right (by omega : ¬ 0 ≤ (i : ℤ) - j)]
              congr 1
              omega
          · simp [κ, hv]
        · simp [κ, hu]
    _ = _ := meaning κ ρ trivial trivial

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleTranslation_preserves : ruleTranslation.PreservesTypes := by
  intro θ ρ _ _
  exact preserves ⟨θ.N, fun σ d => if 0 ≤ d then θ.B σ d 0 else θ.B σ 0 (-d)⟩ ρ trivial trivial

/-- Expanding a translation-invariant matrix into its diagonals preserves meaning and types. -/
theorem ruleTranslation_sound : ruleTranslation.Sound :=
  ⟨ruleTranslation_meaning, ruleTranslation_preserves⟩

end Marble.Rules.Offsets
