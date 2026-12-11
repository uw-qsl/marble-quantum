import Marble.Rewriting.Rule

/-!
# Side cut

A phase or a sign whose exponent is a sum splits into a product, whatever indices the two summands read:

* `phase(p + q, m)  →  phase(p, m) · phase(q, m)`;
* `(-1) ^ (p + q)  →  (-1) ^ p · (-1) ^ q`, for integer exponents `p` and `q`.

The phase or sign can be any part of an entry formula: `G` is the rest of the formula around it. No side condition.
-/

namespace Marble.Rules.SideCut

/-- What fills the metavariables of the phase rule. -/
structure PhaseInst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The two summands of the exponent, and the modulus. -/
  p : EntryFormula
  q : EntryFormula
  m : EntryFormula
  /-- The rest of the entry formula around the phase. -/
  G : Context

/-- `phase(p + q, m)  →  phase(p, m) · phase(q, m)`. No side condition. -/
noncomputable def rulePhase : Rule where
  name := "Side cut (phase)"
  Inst := PhaseInst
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

/-- What fills the metavariables of the sign rule. -/
structure SignInst where
  /-- The shapes of the rows and columns of the comprehension. -/
  rows : Shape
  cols : Shape
  /-- The two integer summands of the exponent. -/
  p : Env → Index → Index → ℤ
  q : Env → Index → Index → ℤ
  /-- The rest of the entry formula around the sign. -/
  G : Context

/-- `(-1) ^ (p + q)  →  (-1) ^ p · (-1) ^ q`. No side condition. -/
noncomputable def ruleSign : Rule where
  name := "Side cut (sign)"
  Inst := SignInst
  lhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v ((-1 : ℂ) ^ (θ.p ρ u v + θ.q ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v => θ.G ρ u v ((-1 : ℂ) ^ θ.p ρ u v * (-1 : ℂ) ^ θ.q ρ u v)
  side _ _ := True

theorem ruleSign_meaning : ruleSign.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleSign, den_comp_entry, zpow_add₀ (by norm_num : (-1 : ℂ) ≠ 0)]


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem rulePhase_preserves : rulePhase.PreservesTypes := by
  intro θ ρ _ _
  trivial

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleSign_preserves : ruleSign.PreservesTypes := by
  intro θ ρ _ _
  trivial


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem rulePhase_sound : rulePhase.Sound := ⟨rulePhase_meaning, rulePhase_preserves⟩

/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem ruleSign_sound : ruleSign.Sound := ⟨ruleSign_meaning, ruleSign_preserves⟩

/-- The phase of a finite sum is the product of its phases. -/
theorem phase_sum_split {ι : Type*} (s : Finset ι) (p : ι → ℂ) (m : ℂ) :
    phase (∑ i ∈ s, p i) m = ∏ i ∈ s, phase (p i) m := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [phase]
  | @insert i s hi ih => simp [hi, phase_add_split, ih]

/-- Principal complex powers of `-1` split over any finite sum. -/
theorem complex_sign_sum_split {ι : Type*} (s : Finset ι) (p : ι → ℂ) :
    (-1 : ℂ) ^ (∑ i ∈ s, p i) = ∏ i ∈ s, (-1 : ℂ) ^ p i := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert i s hi ih =>
    simp [hi, Complex.cpow_add _ _ (by norm_num : (-1 : ℂ) ≠ 0), ih]

/-- Complex powers of `-1` are periodic under even integer shifts of the exponent. -/
theorem complex_sign_even_shift (z : ℂ) (k : ℤ) :
    (-1 : ℂ) ^ (z + ((2 * k : ℤ) : ℂ)) = (-1 : ℂ) ^ z := by
  rw [Complex.cpow_add _ _ (by norm_num : (-1 : ℂ) ≠ 0), Complex.cpow_intCast]
  have he : Even (2 * k) := ⟨k, by ring⟩
  rw [he.neg_one_zpow, mul_one]

/-- A finite family of complex exponents in an arbitrary entry context. -/
structure SignFamilyInst where
  rows : Shape
  cols : Shape
  n : ℕ
  p : Fin n → EntryFormula
  G : Context

/-- A finite family of phase exponents with a common modulus. -/
structure PhaseFamilyInst extends SignFamilyInst where
  m : EntryFormula

/-- `phase(∑ i, pᵢ, m) → ∏ i, phase(pᵢ, m)`. No side condition. -/
noncomputable def rulePhaseFamily : Rule where
  name := "Side cut (finite phase family)"
  Inst := PhaseFamilyInst
  lhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v (phase (∑ i, θ.p i ρ u v) (θ.m ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v (∏ i, phase (θ.p i ρ u v) (θ.m ρ u v))
  side _ _ := True

theorem rulePhaseFamily_meaning : rulePhaseFamily.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rulePhaseFamily, den_comp_entry, phase_sum_split]

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem rulePhaseFamily_preserves : rulePhaseFamily.PreservesTypes := by
  intro θ ρ _ _
  trivial

/-- Splitting a phase over a finite family preserves meaning and types. -/
theorem rulePhaseFamily_sound : rulePhaseFamily.Sound :=
  ⟨rulePhaseFamily_meaning, rulePhaseFamily_preserves⟩

/-- `(-1)^(∑ i, pᵢ) → ∏ i, (-1)^pᵢ` for arbitrary complex exponents. -/
noncomputable def ruleComplexSignFamily : Rule where
  name := "Side cut (finite complex exponent family)"
  Inst := SignFamilyInst
  lhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v ((-1 : ℂ) ^ (∑ i, θ.p i ρ u v))
  rhs θ := .comp θ.rows θ.cols fun ρ u v =>
    θ.G ρ u v (∏ i, (-1 : ℂ) ^ θ.p i ρ u v)
  side _ _ := True

theorem ruleComplexSignFamily_meaning : ruleComplexSignFamily.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [ruleComplexSignFamily, den_comp_entry, complex_sign_sum_split]

/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem ruleComplexSignFamily_preserves : ruleComplexSignFamily.PreservesTypes := by
  intro θ ρ _ _
  trivial

/-- Splitting a complex power of `-1` over a finite family preserves meaning and types. -/
theorem ruleComplexSignFamily_sound : ruleComplexSignFamily.Sound :=
  ⟨ruleComplexSignFamily_meaning, ruleComplexSignFamily_preserves⟩

end Marble.Rules.SideCut
