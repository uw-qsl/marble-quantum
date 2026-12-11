import Marble.Rewriting.Rule

/-!
# Shift interval

Shifting an integer `e` right by `k ≥ 0` bits divides it by `2^k` and rounds down, so `e >> k` is `c` exactly when `e`
lies in the interval from `c · 2^k` up to, but not including, `(c + 1) · 2^k`:

  `⟦ [e >> k = c] ⟧   →   ⟦ [c · 2^k ≤ e] · [e < (c + 1) · 2^k] ⟧`

The bracket can be any part of an entry formula: `G` is the rest of the formula around it. Side condition: `k ≥ 0`
at every entry (a negative shift moves the bits the other way). Where it holds, the shift is Lean's `>>>` by the
natural number `k`.
-/

namespace Marble.Rules.ShiftInterval

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The shifted value `e`, the shift `k` and the value `c` it is compared with. -/
  e : Env → Index → Index → ℤ
  k : Env → Index → Index → ℤ
  c : Env → Index → Index → ℤ
  /-- The rest of the entry formula around the bracket. -/
  G : Context

/-- `[e >> k = c]  →  [c · 2^k ≤ e] · [e < (c + 1) · 2^k]`, where `k ≥ 0` at every entry. -/
noncomputable def rule : Rule where
  name := "Shift interval"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v (bracket (θ.e ρ u v >>> (θ.k ρ u v).toNat = θ.c ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v (bracket (θ.c ρ u v * 2 ^ (θ.k ρ u v).toNat ≤ θ.e ρ u v) *
      bracket (θ.e ρ u v < (θ.c ρ u v + 1) * 2 ^ (θ.k ρ u v).toNat))
  side θ ρ := ∀ u ∈ indices (θ.rows.eval ρ), ∀ v ∈ indices (θ.cols.eval ρ), 0 ≤ θ.k ρ u v

/-- `e >> k = c` exactly when `c · 2^k ≤ e < (c + 1) · 2^k`. -/
theorem shiftRight_eq_iff (e c : ℤ) (k : ℕ) : e >>> k = c ↔ c * 2 ^ k ≤ e ∧ e < (c + 1) * 2 ^ k := by
  have hpos : (0 : ℤ) < 2 ^ k := pow_pos (by norm_num) k
  rw [Int.shiftRight_eq_div_pow]
  push_cast
  constructor
  · rintro rfl
    exact ⟨(Int.le_ediv_iff_mul_le hpos).1 le_rfl, (Int.ediv_lt_iff_lt_mul hpos).1 (lt_add_one _)⟩
  · rintro ⟨hlow, hhigh⟩
    have h1 : c ≤ e / 2 ^ k := (Int.le_ediv_iff_mul_le hpos).2 hlow
    have h2 : e / 2 ^ k < c + 1 := (Int.ediv_lt_iff_lt_mul hpos).2 hhigh
    omega

/-- The bracket form: `[e >> k = c] = [c · 2^k ≤ e] · [e < (c + 1) · 2^k]`. -/
theorem bracket_shiftRight (e c : ℤ) (k : ℕ) :
    bracket (e >>> k = c) = bracket (c * 2 ^ k ≤ e) * bracket (e < (c + 1) * 2 ^ k) := by
  rw [bracket_mul_bracket, propext (shiftRight_eq_iff e c k)]

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  simp only [rule, bracket_shiftRight]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  trivial


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.ShiftInterval
