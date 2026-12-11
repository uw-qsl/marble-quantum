import Marble.Rewriting.Rule

/-!
# Or split

The bracket of "P or Q" is the bracket of P plus the bracket of Q, less the bracket of both, which the first two
count twice:

  `⟦ [P or Q] ⟧   →   ⟦ [P] + [Q] − [P] · [Q] ⟧`

The bracket can be any part of an entry formula: `G` is the rest of the formula around it. No side condition.
-/

namespace Marble.Rules.OrSplit

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The two conditions. -/
  P : Env → Index → Index → Prop
  Q : Env → Index → Index → Prop
  /-- The rest of the entry formula around the bracket. -/
  G : Context

/-- `[P or Q]  →  [P] + [Q] − [P] · [Q]`. No side condition. -/
noncomputable def rule : Rule where
  name := "Or split"
  Inst := Inst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v (bracket (θ.P ρ u v ∨ θ.Q ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v (bracket (θ.P ρ u v) + bracket (θ.Q ρ u v) - bracket (θ.P ρ u v) * bracket (θ.Q ρ u v))
  side _ _ := True

/-- `[P or Q] = [P] + [Q] − [P] · [Q]`, for any two propositions. -/
theorem bracket_or (P Q : Prop) : bracket (P ∨ Q) = bracket P + bracket Q - bracket P * bracket Q := by
  classical
  by_cases hP : P <;> by_cases hQ : Q <;> simp [bracket_eq_ite, hP, hQ]

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  simp only [rule, bracket_or]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  trivial


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.OrSplit
