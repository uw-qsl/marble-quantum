import Marble.Rewriting.Rule

/-!
# Order split

A double sum over `k` and `l` that range over the same set (the indices of one shape `τ`, for example `Range n` or a
tuple type) splits into the diagonal `k = l` and the pairs `k < l`, each pair taken in both orders:

  `Σ_k Σ_l B(k, l)   →   Σ_k B(k, k) + Σ_k Σ_l [k < l] · (B(k, l) + B(l, k))`

Indices are compared in lexicographic order (for `Range n`, the usual order of numbers). No side condition.
-/

namespace Marble.Rules.OrderSplit

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- `k` and `l` both range over the indices of the shape `τ`. -/
  τ : Shape
  /-- The shapes of the rows and columns of every `B(k, l)`. -/
  rows : Shape
  cols : Shape
  /-- The body `B(k, l)`. -/
  B : Index → Index → Term

/-- `Σ_k Σ_l B(k, l)  →  Σ_k B(k, k) + Σ_k Σ_l [k < l] · (B(k, l) + B(l, k))`, with `<` the lexicographic order of
indices. No side condition. -/
noncomputable def rule : Rule where
  name := "Order split"
  Inst := Inst
  lhs θ := .sum θ.τ θ.rows θ.cols fun k => .sum θ.τ θ.rows θ.cols fun l => θ.B k l
  rhs θ := .add (.sum θ.τ θ.rows θ.cols fun k => θ.B k k)
                (.sum θ.τ θ.rows θ.cols fun k => .sum θ.τ θ.rows θ.cols fun l =>
                  .scale (fun _ => bracket (k < l)) (.add (θ.B k l) (θ.B l k)))
  side _ _ := True

/-- Splitting a double sum over `Range n` into the diagonal and the pairs `k < l`, each taken in both orders. -/
theorem sum_order_split_range (n : ℕ) (F : ℕ → ℕ → ℂ) :
    ∑ k ∈ Finset.range n, ∑ l ∈ Finset.range n, F k l =
      ∑ k ∈ Finset.range n, F k k +
        ∑ k ∈ Finset.range n, ∑ l ∈ Finset.range n, bracket (k < l) * (F k l + F l k) := by
  have hpt : ∀ k l : ℕ,
      F k l = bracket (k < l) * F k l + bracket (l < k) * F k l + bracket (l = k) * F k l := by
    intro k l
    rcases lt_trichotomy k l with h | h | h
    · rw [bracket_of_true h, bracket_of_false (show ¬ (l < k) by omega),
        bracket_of_false (show ¬ (l = k) by omega)]
      ring
    · subst h
      rw [bracket_of_false (lt_irrefl k), bracket_of_true (rfl : k = k)]
      ring
    · rw [bracket_of_false (show ¬ (k < l) by omega), bracket_of_true h,
        bracket_of_false (show ¬ (l = k) by omega)]
      ring
  have hL : ∑ k ∈ Finset.range n, ∑ l ∈ Finset.range n, F k l =
      ∑ k ∈ Finset.range n, ∑ l ∈ Finset.range n,
        (bracket (k < l) * F k l + bracket (l < k) * F k l + bracket (l = k) * F k l) :=
    Finset.sum_congr rfl (fun k _ => Finset.sum_congr rfl (fun l _ => hpt k l))
  have hdiag : ∑ k ∈ Finset.range n, ∑ l ∈ Finset.range n, bracket (l = k) * F k l =
      ∑ k ∈ Finset.range n, F k k := by
    apply Finset.sum_congr rfl
    intro k hk
    rw [sum_bracket_eq_mul, bracket_of_true hk, one_mul]
  have hswap : ∑ k ∈ Finset.range n, ∑ l ∈ Finset.range n, bracket (k < l) * F l k =
      ∑ k ∈ Finset.range n, ∑ l ∈ Finset.range n, bracket (l < k) * F k l :=
    Finset.sum_comm
  rw [hL]
  simp only [mul_add, Finset.sum_add_distrib]
  rw [hdiag, hswap]
  ring

/-- Splitting a double sum over any finite set of indices into the diagonal and the pairs `k < l`, each taken in both
orders. This is `sum_order_split_range` for the lexicographic order on indices. -/
theorem sum_order_split_index (s : Finset Index) (F : Index → Index → ℂ) :
    ∑ k ∈ s, ∑ l ∈ s, F k l =
      ∑ k ∈ s, F k k + ∑ k ∈ s, ∑ l ∈ s, bracket (k < l) * (F k l + F l k) := by
  have htri : ∀ k l : Index, k < l ∨ k = l ∨ l < k := fun k l => lt_trichotomy k l
  have hpt : ∀ k l : Index,
      F k l = bracket (k < l) * F k l + bracket (l < k) * F k l + bracket (l = k) * F k l := by
    intro k l
    rcases htri k l with h | h | h
    · have h1 : ¬ l < k := List.lt_asymm h
      have h2 : ¬ l = k := fun e => List.lt_irrefl k (by rw [e] at h; exact h)
      rw [bracket_of_true h, bracket_of_false h1, bracket_of_false h2]
      ring
    · subst h
      rw [bracket_of_false (List.lt_irrefl k), bracket_of_true (rfl : k = k)]
      ring
    · have h1 : ¬ k < l := List.lt_asymm h
      have h2 : ¬ l = k := fun e => List.lt_irrefl k (by rw [e] at h; exact h)
      rw [bracket_of_false h1, bracket_of_true h, bracket_of_false h2]
      ring
  have hL : ∑ k ∈ s, ∑ l ∈ s, F k l =
      ∑ k ∈ s, ∑ l ∈ s, (bracket (k < l) * F k l + bracket (l < k) * F k l + bracket (l = k) * F k l) :=
    Finset.sum_congr rfl (fun k _ => Finset.sum_congr rfl (fun l _ => hpt k l))
  have hdiag : ∑ k ∈ s, ∑ l ∈ s, bracket (l = k) * F k l = ∑ k ∈ s, F k k := by
    apply Finset.sum_congr rfl
    intro k hk
    rw [sum_bracket_eq_mul, bracket_of_true hk, one_mul]
  have hswap : ∑ k ∈ s, ∑ l ∈ s, bracket (k < l) * F l k =
      ∑ k ∈ s, ∑ l ∈ s, bracket (l < k) * F k l :=
    Finset.sum_comm
  rw [hL]
  simp only [mul_add, Finset.sum_add_distrib]
  rw [hdiag, hswap]
  ring

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rule, den_sum_entry, den_add_entry, den_scale_entry]
    exact sum_order_split_index (indices (θ.τ.eval ρ)) (fun k l => (den ρ (θ.B k l)).entry u v)


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ hW
  have hB : ∀ k ∈ indices (θ.τ.eval ρ), ∀ l ∈ indices (θ.τ.eval ρ),
      WellTyped ρ (θ.B k l) ∧ (den ρ (θ.B k l)).rows = θ.rows.eval ρ ∧
        (den ρ (θ.B k l)).cols = θ.cols.eval ρ :=
    fun k hk l hl => (hW k hk).1 l hl
  have hS : ∀ k ∈ indices (θ.τ.eval ρ), ∀ l ∈ indices (θ.τ.eval ρ),
      WellTyped ρ (.scale (fun _ => bracket (k < l)) (.add (θ.B k l) (θ.B l k))) ∧
        (den ρ (.scale (fun _ => bracket (k < l)) (.add (θ.B k l) (θ.B l k)))).rows = θ.rows.eval ρ ∧
        (den ρ (.scale (fun _ => bracket (k < l)) (.add (θ.B k l) (θ.B l k)))).cols = θ.cols.eval ρ := by
    intro k hk l hl
    obtain ⟨h1, h1r, h1c⟩ := hB k hk l hl
    obtain ⟨h2, h2r, h2c⟩ := hB l hl k hk
    refine ⟨?_, h1r, h1c⟩
    show WellTyped ρ (θ.B k l) ∧ WellTyped ρ (θ.B l k) ∧
      (den ρ (θ.B k l)).rows = (den ρ (θ.B l k)).rows ∧
      (den ρ (θ.B k l)).cols = (den ρ (θ.B l k)).cols
    exact ⟨h1, h2, h1r.trans h2r.symm, h1c.trans h2c.symm⟩
  show _ ∧ _ ∧ _ ∧ _
  refine ⟨?_, ?_, rfl, rfl⟩
  · intro k hk
    exact hB k hk k hk
  · intro k hk
    refine ⟨?_, rfl, rfl⟩
    intro l hl
    exact hS k hk l hl


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.OrderSplit
