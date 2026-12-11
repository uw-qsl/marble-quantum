import Marble.Rewriting.Rule

/-!
# Phase extraction

The part of an exponent that is π·i times a number leaves the exponential as a phase of modulus 2:

  `⟦ e^(π·i·t + z) ⟧   →   ⟦ phase(t, 2) · e^z ⟧`

since `phase(t, 2) = e^(2π·i·t / 2) = e^(π·i·t)`. The exponential can be any part of an entry formula: `G` is the rest of
the formula around it. It holds for every number `t` and `z`: no side condition.
-/

namespace Marble.Rules.PhaseExtraction

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The turn `t` (the exponent's terms that carry π·i, without it) and the rest `z` of the exponent. -/
  t : EntryFormula
  z : EntryFormula
  /-- The rest of the entry formula around the exponential. -/
  G : Context

/-- `e^(π·i·t + z)  →  phase(t, 2) · e^z`. No side condition. -/
noncomputable def rule : Rule where
  name := "Phase extraction"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v (Complex.exp (Real.pi * Complex.I * θ.t ρ u v + θ.z ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v (phase (θ.t ρ u v) 2 * Complex.exp (θ.z ρ u v))
  side _ _ := True

/-- `e^(π·i·t + z) = phase(t, 2) · e^z`, for any numbers `t` and `z`. -/
theorem exp_eq_phase_mul_exp (t z : ℂ) :
    Complex.exp (Real.pi * Complex.I * t + z) = phase t 2 * Complex.exp z := by
  unfold phase
  rw [Complex.exp_add]
  congr 2
  ring

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  simp only [rule, exp_eq_phase_mul_exp]

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  trivial

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.PhaseExtraction
