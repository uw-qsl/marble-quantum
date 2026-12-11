import Marble.Rewriting.Rule

/-!
# Exponential split

A power, an exponential or a phase whose exponent is a sum splits into a product:

* `c ^ (p + q)  →  c ^ p · c ^ q`, where at every entry either `c ≠ 0` or both `p` and `q` are nonnegative real
  numbers. Here `c ^ z` is the principal complex power, the meaning of a power with a non-integer exponent. The
  base may be a constant, but it need not be: the identity holds at each entry where the condition holds, so the
  statement covers a constant base `c ≠ 0` in particular.
* `e ^ (p + q)  →  e ^ p · e ^ q`, with no side condition.
* `phase(p + q, m)  →  phase(p, m) · phase(q, m)`, with no side condition.

The power can be any part of an entry formula: `G` is the rest of the formula around it. The rule needs no
condition on which indices `p` and `q` read.
-/

namespace Marble.Rules.ExponentialSplit

/-- `z` is a nonnegative real number. -/
def IsNonnegReal (z : ℂ) : Prop := z.im = 0 ∧ 0 ≤ z.re

/-- What fills the metavariables of the power rule. -/
structure PowInst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The base `c` (a constant is the case of a formula that reads no index). -/
  c : EntryFormula
  /-- The two summands of the exponent. -/
  p : EntryFormula
  q : EntryFormula
  /-- The rest of the entry formula around the power. -/
  G : Context

/-- `c ^ (p + q)  →  c ^ p · c ^ q`, where at every entry `c ≠ 0` or `p` and `q` are nonnegative real numbers. -/
noncomputable def rulePow : Rule where
  name := "Exponential split (power)"
  Inst := PowInst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v (θ.c ρ u v ^ (θ.p ρ u v + θ.q ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v (θ.c ρ u v ^ θ.p ρ u v * θ.c ρ u v ^ θ.q ρ u v)
  side θ ρ := ∀ u ∈ indices (θ.rows.eval ρ), ∀ v ∈ indices (θ.cols.eval ρ),
    θ.c ρ u v ≠ 0 ∨ (IsNonnegReal (θ.p ρ u v) ∧ IsNonnegReal (θ.q ρ u v))

/-- A sum of two nonnegative reals is nonzero when the first summand is nonzero. -/
theorem isNonnegReal_add_ne_zero {p q : ℂ} (hp : IsNonnegReal p) (hq : IsNonnegReal q) (hp0 : p ≠ 0) :
    p + q ≠ 0 := by
  intro h
  apply hp0
  have hre : p.re + q.re = 0 := by
    have := congrArg Complex.re h
    simpa using this
  refine Complex.ext ?_ ?_
  · rw [Complex.zero_re]
    linarith [hp.2, hq.2]
  · rw [Complex.zero_im]
    exact hp.1

/-- `c ^ (p + q) = c ^ p · c ^ q` when `c ≠ 0`, or when `p` and `q` are nonnegative reals. -/
theorem cpow_add_of_isNonnegReal (c p q : ℂ) (h : c ≠ 0 ∨ (IsNonnegReal p ∧ IsNonnegReal q)) :
    c ^ (p + q) = c ^ p * c ^ q := by
  rcases h with hc | ⟨hp, hq⟩
  · exact Complex.cpow_add p q hc
  by_cases hc : c = 0
  · subst hc
    by_cases hp0 : p = 0
    · subst hp0
      by_cases hq0 : q = 0
      · subst hq0
        simp
      · simp [Complex.zero_cpow hq0]
    · by_cases hq0 : q = 0
      · subst hq0
        simp [Complex.zero_cpow hp0]
      · rw [Complex.zero_cpow (isNonnegReal_add_ne_zero hp hq hp0), Complex.zero_cpow hp0,
          Complex.zero_cpow hq0, zero_mul]
  · exact Complex.cpow_add p q hc

theorem rulePow_meaning : rulePow.PreservesMeaning := by
  intro θ ρ hside _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rulePow, den_comp_entry]
    split_ifs with hu
    · rw [cpow_add_of_isNonnegReal (θ.c ρ u v) (θ.p ρ u v) (θ.q ρ u v) (hside u hu.1 v hu.2)]
    · rfl

/-- What fills the metavariables of the exponential and phase rules. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The two summands of the exponent. -/
  p : EntryFormula
  q : EntryFormula
  /-- The modulus `m` of the phase (unused by the exponential rule). -/
  m : EntryFormula
  /-- The rest of the entry formula around the exponential or phase. -/
  G : Context

/-- `e ^ (p + q)  →  e ^ p · e ^ q`. No side condition. -/
noncomputable def ruleExp : Rule where
  name := "Exponential split (exponential)"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v (Complex.exp (θ.p ρ u v + θ.q ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v (Complex.exp (θ.p ρ u v) * Complex.exp (θ.q ρ u v))
  side _ _ := True

theorem ruleExp_meaning : ruleExp.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleExp, den_comp_entry, Complex.exp_add]

/-- `phase(p + q, m)  →  phase(p, m) · phase(q, m)`. No side condition. -/
noncomputable def rulePhase : Rule where
  name := "Exponential split (phase)"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v (phase (θ.p ρ u v + θ.q ρ u v) (θ.m ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v (phase (θ.p ρ u v) (θ.m ρ u v) * phase (θ.q ρ u v) (θ.m ρ u v))
  side _ _ := True

/-- `phase(p + q, m) = phase(p, m) · phase(q, m)`: the exponent `2πi·x/m` is linear in `x`. -/
theorem phase_add_split (p q m : ℂ) : phase (p + q) m = phase p m * phase q m := by
  unfold phase
  rw [← Complex.exp_add]
  congr 1
  ring

theorem rulePhase_meaning : rulePhase.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rulePhase, den_comp_entry, phase_add_split]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem rulePow_preserves : rulePow.PreservesTypes := by
  intro θ ρ _ _
  exact trivial

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleExp_preserves : ruleExp.PreservesTypes := by
  intro θ ρ _ _
  exact trivial

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem rulePhase_preserves : rulePhase.PreservesTypes := by
  intro θ ρ _ _
  exact trivial


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem rulePow_sound : rulePow.Sound := ⟨rulePow_meaning, rulePow_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleExp_sound : ruleExp.Sound := ⟨ruleExp_meaning, ruleExp_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem rulePhase_sound : rulePhase.Sound := ⟨rulePhase_meaning, rulePhase_preserves⟩

end Marble.Rules.ExponentialSplit
