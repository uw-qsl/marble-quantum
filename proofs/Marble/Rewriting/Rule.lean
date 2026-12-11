import Marble.Semantics.Basic
import Marble.Semantics.Lemmas

/-!
# Rewrite rules, the IR, and the soundness of rewriting

A rewrite rule has a left side and a right side with metavariables, and a side condition. Filling in the
metavariables gives two forms; the rule replaces a part of a form equal to the left side by the right side.

* `Rule.Sound`: a sound rule turns every well-typed instance of its left side, where its side condition holds, into
  a well-typed right side that denotes the same matrix. It is made of `Rule.PreservesMeaning` (the two sides denote
  the same matrix) and `Rule.PreservesTypes` (the right side is well-typed).
* `Reduces rules D A B`: `B` is reached from `A` by applying rules forwards to parts of a form (reduction).
  `Rewrites rules D A B`: `B` is reached from `A` by applying rules forwards or backwards to well-typed parts of a
  form (exploration, whose classes of equal forms let a right side stand in for a left side).
* `reduction_sound` and `rewriting_sound_typed` are the paper's theorem on the soundness of rewriting (Section 5.2):
  if `P` is a well-typed program and every rule is sound, every form reached from `P` is well-typed and denotes the
  matrix of `P` at every environment of the size domain. `rewriting_sound` gives the equality of matrices for
  `Rewrites` with only `Rule.PreservesMeaning` and no assumption about `P`.
-/

namespace Marble

/-- A rewrite rule.

`Inst` is everything the rule's metavariables can be filled with (forms, entry formulas, sizes, shapes). For a
filling `θ`, `lhs θ` and `rhs θ` are the two sides and `side θ ρ` is the side condition under the environment `ρ`.
-/
structure Rule where
  /-- The rule's name. -/
  name : String
  /-- What the rule's metavariables can be filled with. -/
  Inst : Type
  /-- The left side, for a filling of the metavariables. -/
  lhs : Inst → Term
  /-- The right side, for a filling of the metavariables. -/
  rhs : Inst → Term
  /-- The side condition, for a filling of the metavariables, under an environment. -/
  side : Inst → Env → Prop

/-- A rule **preserves meaning** if, for every filling of its metavariables and every environment where its side
condition holds and its left side is well-typed, the left side and the right side denote the same matrix.

This is asked only where the left side is well-typed. Without it no rule with a product could preserve meaning: for
example `I @ A → A` changes the shape of the matrix when the identity `I` does not have the shape of the rows of `A`.
Denoting the same matrix includes having the same shapes, since a `Mat` records its row and column sizes. -/
def Rule.PreservesMeaning (R : Rule) : Prop :=
  ∀ (θ : R.Inst) (ρ : Env), R.side θ ρ → WellTyped ρ (R.lhs θ) → den ρ (R.lhs θ) = den ρ (R.rhs θ)

/-- A rule **preserves types** if, for every filling of its metavariables and every environment where its side
condition holds and its left side is well-typed, its right side is well-typed too. -/
def Rule.PreservesTypes (R : Rule) : Prop :=
  ∀ (θ : R.Inst) (ρ : Env), R.side θ ρ → WellTyped ρ (R.lhs θ) → WellTyped ρ (R.rhs θ)

/-- A rule is **sound** if, for every filling of its metavariables and every environment where its side condition
holds and its left side is well-typed, its right side is well-typed and denotes the same matrix as its left side.

Both parts are needed for rewriting a well-typed program to keep its matrix. Preserving meaning alone is not enough:
a rule `A → A + Z`, with `Z` a matrix of zeros of another shape, preserves meaning (the sum takes the shape of its
first operand), and so does `A + B → B + A` on well-typed sums; applied one after the other they would turn a
well-typed `P` into `Z + P`, which denotes a different matrix. The first rule does not preserve types. -/
def Rule.Sound (R : Rule) : Prop :=
  R.PreservesMeaning ∧ R.PreservesTypes

/-- The rest of an entry formula around the part a rule rewrites: `G ρ u v z` is the value of the whole entry
formula at row `u` and column `v` when the rewritten part has the value `z` there. Rules that rewrite part of an
entry formula (for example one factor) take such a `G`, so they apply wherever that part sits in the formula, except
inside a sum written within the formula whose variable the part reads. The exception matters only for rules whose
identity needs a condition on the indices (a side condition, or indices within the shape, as for bitwise brackets);
for the other rules the two sides compute the same function, so the two forms are equal outright. -/
abbrev Context := Env → Index → Index → ℂ → ℂ

/-- `Rewrites rules D A B`: the form `B` is reached from the form `A` by applying rules from `rules`, forwards or
backwards, to any part of the form, any number of times. `D` is the size domain: the environments the program is
compiled for.

* A rule is applied to a part only if its side condition holds and its left side is well-typed at every
  environment in `D` (`rule`). This matches the paper: MARBLE applies a rule only after proving its side condition
  at every point of the size domain.
* A rule may be applied backwards (`symm`). Exploration (equality saturation) groups forms already shown equal into
  classes, and lets any form of a class stand in for another, which can replace a right side by a left side.
* A part may sit anywhere in a form (`scale`, `add`, `mul`, `kron`, `sum`, `dsum`). Inside `Σ x : τ` or `⊕ x : τ`
  the part may depend on `x`, and its side condition is needed only for the values of `x` that are indices of `τ`:
  the size domain is narrowed to those environments where `x` is an index of `τ`.

This models the forms of MARBLE's IR after exploration. Equality saturation adds the right side of a rule to the class
of every part of a form it holds that matches the left side, and two forms of one class may replace each other
anywhere. Every equation it adds is thus a rule applied to a part of a form already in the e-graph; that form is
well-typed by `rewriting_sound_typed` (by induction on the order in which the e-graph grows), so the part is too,
which is the premise `hwt`. That equality saturation only ever applies rules to parts of the forms it holds is the
one step of this correspondence that is argued rather than proved. The relation may also contain forms that MARBLE
never builds (for example, two comprehensions whose formulas agree at every index of their shapes are related); a
statement about every form it reaches covers MARBLE's forms in particular. -/
inductive Rewrites (rules : List Rule) : (Env → Prop) → Term → Term → Prop
  | refl (D : Env → Prop) (A : Term) : Rewrites rules D A A
  | symm {D A B} : Rewrites rules D A B → Rewrites rules D B A
  | trans {D A B C} : Rewrites rules D A B → Rewrites rules D B C → Rewrites rules D A C
  | rule {D} (R : Rule) (hR : R ∈ rules) (θ : R.Inst)
      (hside : ∀ ρ, D ρ → R.side θ ρ) (hwt : ∀ ρ, D ρ → WellTyped ρ (R.lhs θ)) :
      Rewrites rules D (R.lhs θ) (R.rhs θ)
  | scale {D M M'} (s : Env → ℂ) : Rewrites rules D M M' → Rewrites rules D (.scale s M) (.scale s M')
  | add {D A A' B B'} : Rewrites rules D A A' → Rewrites rules D B B' →
      Rewrites rules D (.add A B) (.add A' B')
  | mul {D A A' B B'} : Rewrites rules D A A' → Rewrites rules D B B' →
      Rewrites rules D (.mul A B) (.mul A' B')
  | kron {D A A' B B'} : Rewrites rules D A A' → Rewrites rules D B B' →
      Rewrites rules D (.kron A B) (.kron A' B')
  | sum {D} (τ r c : Shape) {M M' : Index → Term} :
      (∀ x, Rewrites rules (fun ρ => D ρ ∧ x ∈ indices (τ.eval ρ)) (M x) (M' x)) →
      Rewrites rules D (.sum τ r c M) (.sum τ r c M')
  | dsum {D} (τ r c : Shape) {M M' : Index → Term} :
      (∀ x, Rewrites rules (fun ρ => D ρ ∧ x ∈ indices (τ.eval ρ)) (M x) (M' x)) →
      Rewrites rules D (.dsum τ r c M) (.dsum τ r c M')

/-- A sum of forms denotes the same matrix when the summands agree at every index of the sum's shape. -/
theorem den_sum_congr (ρ : Env) (τ r c : Shape) (M M' : Index → Term)
    (h : ∀ x ∈ indices (τ.eval ρ), den ρ (M' x) = den ρ (M x)) :
    den ρ (.sum τ r c M') = den ρ (.sum τ r c M) := by
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    exact Finset.sum_congr rfl (fun x hx => by rw [h x hx])

/-- A block-diagonal sum of forms denotes the same matrix when the blocks agree at every index of the sum's shape. -/
theorem den_dsum_congr (ρ : Env) (τ r c : Shape) (M M' : Index → Term)
    (h : ∀ x ∈ indices (τ.eval ρ), den ρ (M' x) = den ρ (M x)) :
    den ρ (.dsum τ r c M') = den ρ (.dsum τ r c M) := by
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [den]
    split_ifs with hc
    · rw [h _ hc.2]
    · rfl

/-- **Rewriting forwards and backwards keeps the matrix.** If every rule preserves meaning, then every form `F` reached
from a form `P` with size domain `D` by `Rewrites` denotes the same matrix as `P` at every environment in `D`. Nothing
is assumed about `P`. (`rewriting_sound_typed` adds that a well-typed `P` stays well-typed.) -/
theorem rewriting_sound {rules : List Rule} (hsound : ∀ R ∈ rules, R.PreservesMeaning) {D : Env → Prop}
    {P F : Term} (hF : Rewrites rules D P F) : ∀ ρ, D ρ → den ρ F = den ρ P := by
  induction hF with
  | @refl D A => intro ρ _; rfl
  | @symm D A B h ih => intro ρ hρ; exact (ih ρ hρ).symm
  | @trans D A B C h1 h2 ih1 ih2 => intro ρ hρ; exact (ih2 ρ hρ).trans (ih1 ρ hρ)
  | @rule D R hR θ hside hwt =>
      intro ρ hρ
      exact (hsound R hR θ ρ (hside ρ hρ) (hwt ρ hρ)).symm
  | @scale D M M' s h ih => intro ρ hρ; simp only [den, ih ρ hρ]
  | @add D A A' B B' h1 h2 ih1 ih2 => intro ρ hρ; simp only [den, ih1 ρ hρ, ih2 ρ hρ]
  | @mul D A A' B B' h1 h2 ih1 ih2 => intro ρ hρ; simp only [den, ih1 ρ hρ, ih2 ρ hρ]
  | @kron D A A' B B' h1 h2 ih1 ih2 => intro ρ hρ; simp only [den, ih1 ρ hρ, ih2 ρ hρ]
  | @sum D τ r c M M' h ih =>
      intro ρ hρ
      exact den_sum_congr ρ τ r c M M' (fun x hx => ih x ρ ⟨hρ, hx⟩)
  | @dsum D τ r c M M' h ih =>
      intro ρ hρ
      exact den_dsum_congr ρ τ r c M M' (fun x hx => ih x ρ ⟨hρ, hx⟩)

/-- `Reduces rules D A B`: the form `B` is reached from the form `A` by applying rules from `rules` forwards, to any
part of the form, any number of times. A rule is applied only where its side condition holds at every environment
in the size domain `D`; nothing is assumed about the part it is applied to. Inside `Σ x : τ` or `⊕ x : τ` the side
condition is needed only for the values of `x` that are indices of `τ`. This models how reduction rewrites a
program; it may also contain forms that reduction never builds. Exploration, which can also replace a form by
another of its class, is modelled by `Rewrites`. -/
inductive Reduces (rules : List Rule) : (Env → Prop) → Term → Term → Prop
  | refl (D : Env → Prop) (A : Term) : Reduces rules D A A
  | trans {D A B C} : Reduces rules D A B → Reduces rules D B C → Reduces rules D A C
  | rule {D} (R : Rule) (hR : R ∈ rules) (θ : R.Inst) (hside : ∀ ρ, D ρ → R.side θ ρ) :
      Reduces rules D (R.lhs θ) (R.rhs θ)
  | scale {D M M'} (s : Env → ℂ) : Reduces rules D M M' → Reduces rules D (.scale s M) (.scale s M')
  | add {D A A' B B'} : Reduces rules D A A' → Reduces rules D B B' → Reduces rules D (.add A B) (.add A' B')
  | mul {D A A' B B'} : Reduces rules D A A' → Reduces rules D B B' → Reduces rules D (.mul A B) (.mul A' B')
  | kron {D A A' B B'} : Reduces rules D A A' → Reduces rules D B B' → Reduces rules D (.kron A B) (.kron A' B')
  | sum {D} (τ r c : Shape) {M M' : Index → Term} :
      (∀ x, Reduces rules (fun ρ => D ρ ∧ x ∈ indices (τ.eval ρ)) (M x) (M' x)) →
      Reduces rules D (.sum τ r c M) (.sum τ r c M')
  | dsum {D} (τ r c : Shape) {M M' : Index → Term} :
      (∀ x, Reduces rules (fun ρ => D ρ ∧ x ∈ indices (τ.eval ρ)) (M x) (M' x)) →
      Reduces rules D (.dsum τ r c M) (.dsum τ r c M')

/-! ## Well-typedness, one constructor at a time

Each `wt_*_elim` lemma says what `WellTyped` asks of a form built by one constructor; each `wt_*_intro` lemma gives
`WellTyped` of such a form from the facts it asks for. The proof of `reduction_sound` moves between a form and its
parts with them. -/

theorem wt_scale_elim {ρ : Env} {s : Env → ℂ} {M : Term} (h : WellTyped ρ (.scale s M)) :
    WellTyped ρ M := by
  simp only [WellTyped] at h
  exact h

theorem wt_scale_intro {ρ : Env} {s : Env → ℂ} {M : Term} (h : WellTyped ρ M) :
    WellTyped ρ (.scale s M) := by
  simp only [WellTyped]
  exact h

theorem wt_add_elim {ρ : Env} {A B : Term} (h : WellTyped ρ (.add A B)) :
    WellTyped ρ A ∧ WellTyped ρ B ∧ (den ρ A).rows = (den ρ B).rows ∧ (den ρ A).cols = (den ρ B).cols := by
  simp only [WellTyped] at h
  exact h

theorem wt_add_intro {ρ : Env} {A B : Term} (hA : WellTyped ρ A) (hB : WellTyped ρ B)
    (hrows : (den ρ A).rows = (den ρ B).rows) (hcols : (den ρ A).cols = (den ρ B).cols) :
    WellTyped ρ (.add A B) := by
  simp only [WellTyped]
  exact ⟨hA, hB, hrows, hcols⟩

theorem wt_mul_elim {ρ : Env} {A B : Term} (h : WellTyped ρ (.mul A B)) :
    WellTyped ρ A ∧ WellTyped ρ B ∧ (den ρ A).cols = (den ρ B).rows := by
  simp only [WellTyped] at h
  exact h

theorem wt_mul_intro {ρ : Env} {A B : Term} (hA : WellTyped ρ A) (hB : WellTyped ρ B)
    (hmid : (den ρ A).cols = (den ρ B).rows) : WellTyped ρ (.mul A B) := by
  simp only [WellTyped]
  exact ⟨hA, hB, hmid⟩

theorem wt_kron_elim {ρ : Env} {A B : Term} (h : WellTyped ρ (.kron A B)) :
    WellTyped ρ A ∧ WellTyped ρ B := by
  simp only [WellTyped] at h
  exact h

theorem wt_kron_intro {ρ : Env} {A B : Term} (hA : WellTyped ρ A) (hB : WellTyped ρ B) :
    WellTyped ρ (.kron A B) := by
  simp only [WellTyped]
  exact ⟨hA, hB⟩

theorem wt_sum_elim {ρ : Env} {τ r c : Shape} {M : Index → Term} (h : WellTyped ρ (.sum τ r c M)) :
    ∀ x ∈ indices (τ.eval ρ),
      WellTyped ρ (M x) ∧ (den ρ (M x)).rows = r.eval ρ ∧ (den ρ (M x)).cols = c.eval ρ := by
  simp only [WellTyped] at h
  exact h

theorem wt_sum_intro {ρ : Env} {τ r c : Shape} {M : Index → Term}
    (h : ∀ x ∈ indices (τ.eval ρ),
      WellTyped ρ (M x) ∧ (den ρ (M x)).rows = r.eval ρ ∧ (den ρ (M x)).cols = c.eval ρ) :
    WellTyped ρ (.sum τ r c M) := by
  simp only [WellTyped]
  exact h

theorem wt_dsum_elim {ρ : Env} {τ r c : Shape} {M : Index → Term} (h : WellTyped ρ (.dsum τ r c M)) :
    ∀ x ∈ indices (τ.eval ρ),
      WellTyped ρ (M x) ∧ (den ρ (M x)).rows = r.eval ρ ∧ (den ρ (M x)).cols = c.eval ρ := by
  simp only [WellTyped] at h
  exact h

theorem wt_dsum_intro {ρ : Env} {τ r c : Shape} {M : Index → Term}
    (h : ∀ x ∈ indices (τ.eval ρ),
      WellTyped ρ (M x) ∧ (den ρ (M x)).rows = r.eval ρ ∧ (den ρ (M x)).cols = c.eval ρ) :
    WellTyped ρ (.dsum τ r c M) := by
  simp only [WellTyped]
  exact h

/-- **Soundness of rewriting, for reduction** (the paper's theorem in Section 5.2). Let `P` be a well-typed program with
size domain `D`. If every rule is sound, then every form `F` that applying rules forwards reaches from `P` is
well-typed and denotes the same matrix as `P`, at every environment in `D`. -/
theorem reduction_sound {rules : List Rule} (hsound : ∀ R ∈ rules, R.Sound) {D : Env → Prop} {P F : Term}
    (hP : ∀ ρ, D ρ → WellTyped ρ P) (hF : Reduces rules D P F) :
    ∀ ρ, D ρ → WellTyped ρ F ∧ den ρ F = den ρ P := by
  revert hP
  induction hF with
  | @refl D A =>
      intro hP ρ hρ
      exact ⟨hP ρ hρ, rfl⟩
  | @trans D A B C h1 h2 ih1 ih2 =>
      intro hP ρ hρ
      have hB := ih1 hP ρ hρ
      have hC := ih2 (fun σ hσ => (ih1 hP σ hσ).1) ρ hρ
      exact ⟨hC.1, hC.2.trans hB.2⟩
  | @rule D R hR θ hside =>
      intro hP ρ hρ
      have hL : WellTyped ρ (R.lhs θ) := hP ρ hρ
      exact ⟨(hsound R hR).2 θ ρ (hside ρ hρ) hL, ((hsound R hR).1 θ ρ (hside ρ hρ) hL).symm⟩
  | @scale D M M' s h ih =>
      intro hP ρ hρ
      have hM := ih (fun σ hσ => wt_scale_elim (hP σ hσ)) ρ hρ
      refine ⟨wt_scale_intro hM.1, ?_⟩
      simp only [den, hM.2]
  | @add D A A' B B' h1 h2 ih1 ih2 =>
      intro hP ρ hρ
      obtain ⟨-, -, hrows, hcols⟩ := wt_add_elim (hP ρ hρ)
      have hA := ih1 (fun σ hσ => (wt_add_elim (hP σ hσ)).1) ρ hρ
      have hB := ih2 (fun σ hσ => (wt_add_elim (hP σ hσ)).2.1) ρ hρ
      refine ⟨wt_add_intro hA.1 hB.1 ?_ ?_, ?_⟩
      · rw [hA.2, hB.2]; exact hrows
      · rw [hA.2, hB.2]; exact hcols
      · simp only [den, hA.2, hB.2]
  | @mul D A A' B B' h1 h2 ih1 ih2 =>
      intro hP ρ hρ
      obtain ⟨-, -, hmid⟩ := wt_mul_elim (hP ρ hρ)
      have hA := ih1 (fun σ hσ => (wt_mul_elim (hP σ hσ)).1) ρ hρ
      have hB := ih2 (fun σ hσ => (wt_mul_elim (hP σ hσ)).2.1) ρ hρ
      refine ⟨wt_mul_intro hA.1 hB.1 ?_, ?_⟩
      · rw [hA.2, hB.2]; exact hmid
      · simp only [den, hA.2, hB.2]
  | @kron D A A' B B' h1 h2 ih1 ih2 =>
      intro hP ρ hρ
      have hA := ih1 (fun σ hσ => (wt_kron_elim (hP σ hσ)).1) ρ hρ
      have hB := ih2 (fun σ hσ => (wt_kron_elim (hP σ hσ)).2) ρ hρ
      refine ⟨wt_kron_intro hA.1 hB.1, ?_⟩
      simp only [den, hA.2, hB.2]
  | @sum D τ r c M M' h ih =>
      intro hP ρ hρ
      have hbody : ∀ x ∈ indices (τ.eval ρ), WellTyped ρ (M' x) ∧ den ρ (M' x) = den ρ (M x) := by
        intro x hx
        have hM : ∀ σ, D σ ∧ x ∈ indices (τ.eval σ) → WellTyped σ (M x) :=
          fun σ hσ => (wt_sum_elim (hP σ hσ.1) x hσ.2).1
        exact ih x hM ρ ⟨hρ, hx⟩
      have hW : WellTyped ρ (.sum τ r c M') := by
        apply wt_sum_intro
        intro x hx
        obtain ⟨hW', hd⟩ := hbody x hx
        obtain ⟨-, hrows, hcols⟩ := wt_sum_elim (hP ρ hρ) x hx
        refine ⟨hW', ?_, ?_⟩
        · rw [hd]; exact hrows
        · rw [hd]; exact hcols
      exact ⟨hW, den_sum_congr ρ τ r c M M' (fun x hx => (hbody x hx).2)⟩
  | @dsum D τ r c M M' h ih =>
      intro hP ρ hρ
      have hbody : ∀ x ∈ indices (τ.eval ρ), WellTyped ρ (M' x) ∧ den ρ (M' x) = den ρ (M x) := by
        intro x hx
        have hM : ∀ σ, D σ ∧ x ∈ indices (τ.eval σ) → WellTyped σ (M x) :=
          fun σ hσ => (wt_dsum_elim (hP σ hσ.1) x hσ.2).1
        exact ih x hM ρ ⟨hρ, hx⟩
      have hW : WellTyped ρ (.dsum τ r c M') := by
        apply wt_dsum_intro
        intro x hx
        obtain ⟨hW', hd⟩ := hbody x hx
        obtain ⟨-, hrows, hcols⟩ := wt_dsum_elim (hP ρ hρ) x hx
        refine ⟨hW', ?_, ?_⟩
        · rw [hd]; exact hrows
        · rw [hd]; exact hcols
      exact ⟨hW, den_dsum_congr ρ τ r c M M' (fun x hx => (hbody x hx).2)⟩

/-- Well-typedness of a binary sum or product is preserved by replacing its operands by ones that are well-typed
exactly when the originals are and denote the same matrices. -/
theorem wt_add_congr {ρ : Env} {A A' B B' : Term} (hA : WellTyped ρ A ↔ WellTyped ρ A')
    (hB : WellTyped ρ B ↔ WellTyped ρ B') (hdA : den ρ A' = den ρ A) (hdB : den ρ B' = den ρ B) :
    WellTyped ρ (.add A B) ↔ WellTyped ρ (.add A' B') := by
  constructor
  · intro hw
    obtain ⟨hA0, hB0, hrows, hcols⟩ := wt_add_elim hw
    refine wt_add_intro (hA.1 hA0) (hB.1 hB0) ?_ ?_
    · rw [hdA, hdB]; exact hrows
    · rw [hdA, hdB]; exact hcols
  · intro hw
    obtain ⟨hA0, hB0, hrows, hcols⟩ := wt_add_elim hw
    refine wt_add_intro (hA.2 hA0) (hB.2 hB0) ?_ ?_
    · rw [← hdA, ← hdB]; exact hrows
    · rw [← hdA, ← hdB]; exact hcols

theorem wt_mul_congr {ρ : Env} {A A' B B' : Term} (hA : WellTyped ρ A ↔ WellTyped ρ A')
    (hB : WellTyped ρ B ↔ WellTyped ρ B') (hdA : den ρ A' = den ρ A) (hdB : den ρ B' = den ρ B) :
    WellTyped ρ (.mul A B) ↔ WellTyped ρ (.mul A' B') := by
  constructor
  · intro hw
    obtain ⟨hA0, hB0, hmid⟩ := wt_mul_elim hw
    refine wt_mul_intro (hA.1 hA0) (hB.1 hB0) ?_
    rw [hdA, hdB]; exact hmid
  · intro hw
    obtain ⟨hA0, hB0, hmid⟩ := wt_mul_elim hw
    refine wt_mul_intro (hA.2 hA0) (hB.2 hB0) ?_
    rw [← hdA, ← hdB]; exact hmid

theorem wt_kron_congr {ρ : Env} {A A' B B' : Term} (hA : WellTyped ρ A ↔ WellTyped ρ A')
    (hB : WellTyped ρ B ↔ WellTyped ρ B') : WellTyped ρ (.kron A B) ↔ WellTyped ρ (.kron A' B') := by
  constructor
  · intro hw
    obtain ⟨hA0, hB0⟩ := wt_kron_elim hw
    exact wt_kron_intro (hA.1 hA0) (hB.1 hB0)
  · intro hw
    obtain ⟨hA0, hB0⟩ := wt_kron_elim hw
    exact wt_kron_intro (hA.2 hA0) (hB.2 hB0)

/-- Well-typedness of a sum is preserved when every body is replaced by one that is well-typed exactly when the
original is and denotes the same matrix. -/
theorem wt_sum_congr {ρ : Env} {τ r c : Shape} {M M' : Index → Term}
    (h : ∀ x ∈ indices (τ.eval ρ), (WellTyped ρ (M x) ↔ WellTyped ρ (M' x)) ∧ den ρ (M' x) = den ρ (M x)) :
    WellTyped ρ (.sum τ r c M) ↔ WellTyped ρ (.sum τ r c M') := by
  constructor
  · intro hw
    apply wt_sum_intro
    intro x hx
    obtain ⟨hW, hrows, hcols⟩ := wt_sum_elim hw x hx
    obtain ⟨hiff, hd⟩ := h x hx
    exact ⟨hiff.1 hW, by rw [hd]; exact hrows, by rw [hd]; exact hcols⟩
  · intro hw
    apply wt_sum_intro
    intro x hx
    obtain ⟨hW, hrows, hcols⟩ := wt_sum_elim hw x hx
    obtain ⟨hiff, hd⟩ := h x hx
    exact ⟨hiff.2 hW, by rw [← hd]; exact hrows, by rw [← hd]; exact hcols⟩

/-- Well-typedness of a block-diagonal sum is preserved in the same way as that of a sum. -/
theorem wt_dsum_congr {ρ : Env} {τ r c : Shape} {M M' : Index → Term}
    (h : ∀ x ∈ indices (τ.eval ρ), (WellTyped ρ (M x) ↔ WellTyped ρ (M' x)) ∧ den ρ (M' x) = den ρ (M x)) :
    WellTyped ρ (.dsum τ r c M) ↔ WellTyped ρ (.dsum τ r c M') := by
  constructor
  · intro hw
    apply wt_dsum_intro
    intro x hx
    obtain ⟨hW, hrows, hcols⟩ := wt_dsum_elim hw x hx
    obtain ⟨hiff, hd⟩ := h x hx
    exact ⟨hiff.1 hW, by rw [hd]; exact hrows, by rw [hd]; exact hcols⟩
  · intro hw
    apply wt_dsum_intro
    intro x hx
    obtain ⟨hW, hrows, hcols⟩ := wt_dsum_elim hw x hx
    obtain ⟨hiff, hd⟩ := h x hx
    exact ⟨hiff.2 hW, by rw [← hd]; exact hrows, by rw [← hd]; exact hcols⟩

/-- The invariant behind `rewriting_sound_typed`: under the size domain `D`, a form `B` reached from `A` by `Rewrites`
is well-typed exactly when `A` is, and denotes the same matrix as `A`. Both directions are kept, because `Rewrites`
applies rules backwards as well. -/
theorem rewrites_inv {rules : List Rule} (hsound : ∀ R ∈ rules, R.Sound) {D : Env → Prop} {A B : Term}
    (hF : Rewrites rules D A B) :
    ∀ ρ, D ρ → (WellTyped ρ A ↔ WellTyped ρ B) ∧ den ρ B = den ρ A := by
  induction hF with
  | @refl D A => intro ρ _; exact ⟨Iff.rfl, rfl⟩
  | @symm D A B h ih =>
      intro ρ hρ
      obtain ⟨hiff, hd⟩ := ih ρ hρ
      exact ⟨hiff.symm, hd.symm⟩
  | @trans D A B C h1 h2 ih1 ih2 =>
      intro ρ hρ
      obtain ⟨hiff1, hd1⟩ := ih1 ρ hρ
      obtain ⟨hiff2, hd2⟩ := ih2 ρ hρ
      exact ⟨hiff1.trans hiff2, hd2.trans hd1⟩
  | @rule D R hR θ hside hwt =>
      intro ρ hρ
      have hL : WellTyped ρ (R.lhs θ) := hwt ρ hρ
      have hRt : WellTyped ρ (R.rhs θ) := (hsound R hR).2 θ ρ (hside ρ hρ) hL
      exact ⟨⟨fun _ => hRt, fun _ => hL⟩, ((hsound R hR).1 θ ρ (hside ρ hρ) hL).symm⟩
  | @scale D M M' s h ih =>
      intro ρ hρ
      obtain ⟨hiff, hd⟩ := ih ρ hρ
      refine ⟨⟨fun hw => wt_scale_intro (hiff.1 (wt_scale_elim hw)),
        fun hw => wt_scale_intro (hiff.2 (wt_scale_elim hw))⟩, ?_⟩
      simp only [den, hd]
  | @add D A A' B B' h1 h2 ih1 ih2 =>
      intro ρ hρ
      obtain ⟨hiffA, hdA⟩ := ih1 ρ hρ
      obtain ⟨hiffB, hdB⟩ := ih2 ρ hρ
      refine ⟨wt_add_congr hiffA hiffB hdA hdB, ?_⟩
      simp only [den, hdA, hdB]
  | @mul D A A' B B' h1 h2 ih1 ih2 =>
      intro ρ hρ
      obtain ⟨hiffA, hdA⟩ := ih1 ρ hρ
      obtain ⟨hiffB, hdB⟩ := ih2 ρ hρ
      refine ⟨wt_mul_congr hiffA hiffB hdA hdB, ?_⟩
      simp only [den, hdA, hdB]
  | @kron D A A' B B' h1 h2 ih1 ih2 =>
      intro ρ hρ
      obtain ⟨hiffA, hdA⟩ := ih1 ρ hρ
      obtain ⟨hiffB, hdB⟩ := ih2 ρ hρ
      refine ⟨wt_kron_congr hiffA hiffB, ?_⟩
      simp only [den, hdA, hdB]
  | @sum D τ r c M M' h ih =>
      intro ρ hρ
      have hbody : ∀ x ∈ indices (τ.eval ρ),
          (WellTyped ρ (M x) ↔ WellTyped ρ (M' x)) ∧ den ρ (M' x) = den ρ (M x) :=
        fun x hx => ih x ρ ⟨hρ, hx⟩
      exact ⟨wt_sum_congr (M := M) (M' := M') hbody,
        den_sum_congr ρ τ r c M M' (fun x hx => (hbody x hx).2)⟩
  | @dsum D τ r c M M' h ih =>
      intro ρ hρ
      have hbody : ∀ x ∈ indices (τ.eval ρ),
          (WellTyped ρ (M x) ↔ WellTyped ρ (M' x)) ∧ den ρ (M' x) = den ρ (M x) :=
        fun x hx => ih x ρ ⟨hρ, hx⟩
      exact ⟨wt_dsum_congr (M := M) (M' := M') hbody,
        den_dsum_congr ρ τ r c M M' (fun x hx => (hbody x hx).2)⟩

/-- **Soundness of rewriting, for exploration** (the paper's theorem in Section 5.2). Let `P` be a well-typed program
with size domain `D`. If every rule is sound, then every form `F` reached from `P` by applying rules forwards or
backwards to well-typed parts is well-typed and denotes the same matrix as `P`, at every environment in `D`. -/
theorem rewriting_sound_typed {rules : List Rule} (hsound : ∀ R ∈ rules, R.Sound) {D : Env → Prop} {P F : Term}
    (hP : ∀ ρ, D ρ → WellTyped ρ P) (hF : Rewrites rules D P F) :
    ∀ ρ, D ρ → WellTyped ρ F ∧ den ρ F = den ρ P := by
  intro ρ hρ
  obtain ⟨hiff, hd⟩ := rewrites_inv hsound hF ρ hρ
  exact ⟨hiff.mp (hP ρ hρ), hd⟩

end Marble
