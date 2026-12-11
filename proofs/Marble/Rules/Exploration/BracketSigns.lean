import Marble.Rewriting.Rule

/-!
# Bracket signs

When `a` and `b` only take the values `0` and `1`, the bracket `[a = b]` can be written with a sign:

  `⟦ [a = b] · s ⟧   →   ⟦ ½ (1 + (-1)^(a + b)) · s ⟧`

The bracket can be any part of an entry formula: `G` is the rest of the formula around it (in particular the factor
`s`). Side condition: `a` and `b` are `0` or `1` at every entry.
-/

namespace Marble.Rules.BracketSigns

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The two integer sides of the bracket. -/
  a : Env → Index → Index → ℤ
  b : Env → Index → Index → ℤ
  /-- The rest of the entry formula around the bracket. -/
  G : Context

/-- `[a = b]  →  ½ (1 + (-1)^(a + b))`, where `a, b ∈ {0, 1}` at every entry. -/
noncomputable def rule : Rule where
  name := "Bracket signs"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v (bracket (θ.a ρ u v = θ.b ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v ((1 / 2 : ℂ) * (1 + (-1 : ℂ) ^ (θ.a ρ u v + θ.b ρ u v)))
  side θ ρ := ∀ u ∈ indices (θ.rows.eval ρ), ∀ v ∈ indices (θ.cols.eval ρ),
    (θ.a ρ u v = 0 ∨ θ.a ρ u v = 1) ∧ (θ.b ρ u v = 0 ∨ θ.b ρ u v = 1)

/-- For `a, b ∈ {0, 1}`, the bracket `[a = b]` is `½ (1 + (-1)^(a + b))`. -/
theorem bracket_eq_sign (a b : ℤ) (ha : a = 0 ∨ a = 1) (hb : b = 0 ∨ b = 1) :
    bracket (a = b) = (1 / 2 : ℂ) * (1 + (-1 : ℂ) ^ (a + b)) := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> norm_num [bracket_eq_ite]

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ hside _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rule, den_comp_entry]
    split_ifs with h
    · congr 1
      exact bracket_eq_sign _ _ (hside u h.1 v h.2).1 (hside u h.1 v h.2).2
    · rfl


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  trivial


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

/-- Integer signs depend only on the residue modulo two, including negative exponents. -/
private theorem sign_emod_two (a : ℤ) : (-1 : ℂ) ^ a = (-1 : ℂ) ^ (a % 2) := by
  simp [neg_one_zpow_eq_ite, Int.even_iff]

/-- Equality of signs tests equality of their exponent residues. -/
theorem bracket_sign_eq (a b : ℤ) :
    bracket ((-1 : ℂ) ^ a = (-1 : ℂ) ^ b) =
      (1 / 2 : ℂ) * (1 + (-1 : ℂ) ^ (a + b)) := by
  rw [sign_emod_two a, sign_emod_two b, sign_emod_two (a + b), Int.add_emod]
  rcases Int.emod_two_eq_zero_or_one a with ha | ha <;>
    rcases Int.emod_two_eq_zero_or_one b with hb | hb <;>
    norm_num [ha, hb, bracket_eq_ite]

/-- `[(-1)^a = (-1)^b] → ½ (1 + (-1)^(a + b))` for arbitrary integer exponents.
Complementing the bracket in `G` also gives the corresponding inequality identity. -/
noncomputable def ruleSigns : Rule where
  name := "Bracket signs (integer powers)"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v (bracket ((-1 : ℂ) ^ θ.a ρ u v = (-1 : ℂ) ^ θ.b ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v ((1 / 2 : ℂ) * (1 + (-1 : ℂ) ^ (θ.a ρ u v + θ.b ρ u v)))
  side _ _ := True

theorem ruleSigns_meaning : ruleSigns.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleSigns, den_comp_entry, bracket_sign_eq]

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleSigns_preserves : ruleSigns.PreservesTypes := by
  intro θ ρ _ _
  trivial

/-- Equality of integer powers of `-1` can be replaced by its sign expression. -/
theorem ruleSigns_sound : ruleSigns.Sound := ⟨ruleSigns_meaning, ruleSigns_preserves⟩

end Marble.Rules.BracketSigns
