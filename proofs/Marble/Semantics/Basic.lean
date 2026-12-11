import Mathlib.Analysis.SpecialFunctions.Pow.Complex
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Int.Bitwise

/-!
# Symbolic matrix forms and what they mean

This file gives the forms that MARBLE's rewrite rules act on, and the matrix each form denotes, following
Section 4.2 of the paper ("Syntax and Semantics of Symbolic Matrix Forms").

## How the paper's notions appear here

* An **environment** `ρ` fixes the value of every parameter (such as `N`) and the entries of every coefficient
  table. A program describes one matrix per environment.
* A **size** is a natural number fixed by the environment, such as `N`, `27` or `2 ^ N`.
* A **shape** is the type of a row or column index, written as the list of its sizes: `Range m` is `[m]`, a tuple
  type such as `Range 3 × Range 3 × Range 3` is `[3, 3, 3]`, and `Unit` is `[]`.
* An **index** of a shape is a list of integers, one per position, each at least `0` and below that position's
  size. Indices are ordered lexicographically, as in the paper.
* An **entry formula** gives the entry of a matrix at row index `u` and column index `v`.

## Formulas are represented by what they compute

An entry formula is represented by the number it computes: a Lean function of the environment, the row index and
the column index. We do not model the syntax of formulas. Every formula that MARBLE's language can write computes
such a function, so a statement proved for every function holds in particular for every formula. Two consequences
make the statements easier to read:

* "`h` does not read `x`" is expressed by writing `h` as a function that does not take `x` as an argument.
* A sum over a variable inside a formula is an ordinary finite sum `∑ x ∈ indices …, …`.

Matrix-level structure (sums, products, Kronecker products, Σ and ⊕ over a type) *is* modelled as syntax, because
the soundness of rewriting is about replacing one part of a form by another.
-/

namespace Marble

/-- An environment fixes the values of a program's parameters and the entries of its coefficient tables. -/
structure Env where
  /-- The value of each parameter, such as `N`. -/
  param : String → ℕ
  /-- The entries of each coefficient table: `table t k` is the entry of table `t` at position `k`. -/
  table : String → ℤ → ℂ

/-- A size, such as `N`, `27` or `2 ^ N`: a natural number fixed by the environment. -/
abbrev Size := Env → ℕ

/-- A shape: the sizes of the positions of an index. `Range m` is `[m]`; a tuple of ranges lists their sizes in
order; `Unit` is `[]`. -/
abbrev Shape := List Size

/-- The sizes of a shape under an environment. -/
def Shape.eval (σ : Shape) (ρ : Env) : List ℕ := σ.map (fun m => m ρ)

/-- An index of a row or column: one integer per position of its shape. -/
abbrev Index := List ℤ

/-- The value of an index with a single position, such as an index of `Range m`. -/
def Index.val (u : Index) : ℤ := u.headD 0

/-- All indices for a list of sizes `[m₁, …, mₙ]`: the lists `[x₁, …, xₙ]` with `0 ≤ xₖ < mₖ`. -/
def indices : List ℕ → Finset Index
  | [] => {[]}
  | m :: ms => (Finset.range m ×ˢ indices ms).image (fun p => (p.1 : ℤ) :: p.2)

/-- A matrix: the sizes of its row index, the sizes of its column index, and its entries. For the matrix of every
well-typed form (`WellTyped` below), an entry whose row or column is not an index of the right shape is `0`
(`WellTyped.entry_eq_zero_of_not_mem_rows` and `_cols` in `Lemmas.lean`). -/
@[ext] structure Mat where
  /-- The sizes of the row index. -/
  rows : List ℕ
  /-- The sizes of the column index. -/
  cols : List ℕ
  /-- `entry u v` is the entry at row `u` and column `v`. -/
  entry : Index → Index → ℂ

/-- An entry formula: its value under the environment `ρ` at row index `u` and column index `v`. -/
abbrev EntryFormula := Env → Index → Index → ℂ

/-- The Iverson bracket `[P]`: `1` if `P` holds and `0` otherwise. -/
noncomputable def bracket (P : Prop) : ℂ := by classical exact if P then 1 else 0

/-- `phase(x, m) = e^{2πi·x/m}`. (When `m = 0`, Lean's division gives `x / 0 = 0`, so `phase(x, 0) = 1`.) -/
noncomputable def phase (x m : ℂ) : ℂ := Complex.exp (2 * Real.pi * Complex.I * x / m)

/-- Symbolic matrix forms: the paper's matrix grammar (Figures 4 and 5) together with Σ and ⊕ over a type, which
the rewrite rules use.

The paper's named matrices (such as the identity `I`, the all-ones matrix `J` and diagonals `D`) are entry
comprehensions with fixed entry formulas; see `Term.ident` and `Term.ones`. -/
inductive Term where
  /-- The entry comprehension `⟦ f | i : σ, j : τ ⟧`: rows indexed by the shape `σ`, columns by `τ`, and the
  entry `f ρ u v` at row `u` and column `v`. -/
  | comp (σ τ : Shape) (f : EntryFormula)
  /-- `s · M`: every entry of `M` multiplied by the number `s`, which may depend on the environment. -/
  | scale (s : Env → ℂ) (M : Term)
  /-- `A + B`. -/
  | add (A B : Term)
  /-- The matrix product, written `A @ B` in the paper. -/
  | mul (A B : Term)
  /-- The Kronecker product `A ⊗ B`. -/
  | kron (A B : Term)
  /-- `Σ x : τ. M x`: the sum of the matrices `M x` over every index `x` of the shape `τ`. Each `M x` has rows of
  shape `r` and columns of shape `c`. The body is a function of `x`, so a part of it that is not a function of `x`
  does not read `x`. -/
  | sum (τ r c : Shape) (M : Index → Term)
  /-- `⊕ x : τ. M x`: the block-diagonal matrix with one block `M x` for every index `x` of the shape `τ`. Each
  block has rows of shape `r` and columns of shape `c`; the rows of the whole matrix are indexed by `x` followed by
  a row of the block, and likewise for columns. -/
  | dsum (τ r c : Shape) (M : Index → Term)

namespace Term

/-- The identity matrix `I` on the shape `σ`: the comprehension `⟦ [i = j] | i, j : σ ⟧`. -/
noncomputable def ident (σ : Shape) : Term := comp σ σ (fun _ u v => bracket (u = v))

/-- The all-ones matrix `J` with rows of shape `σ` and columns of shape `τ`: `⟦ 1 | i : σ, j : τ ⟧`. -/
def ones (σ τ : Shape) : Term := comp σ τ (fun _ _ _ => 1)

end Term

/-- The matrix that a form denotes under the environment `ρ` (Section 4.2, "Denotational Semantics"):

* an entry comprehension has the entry `f ρ u v` at every row `u` and column `v` of its shapes, and `0` elsewhere;
* `s · M`, `A + B` and `A @ B` are the usual scalar multiple, sum and product;
* `(A ⊗ B)[u, v] = A[u.1, v.1] · B[u.2, v.2]`, where `u.1` is the first part of `u` (as many positions as `A` has
  row positions) and `u.2` the rest, and likewise for `v`;
* `Σ x : τ. M x` adds the matrices `M x` over the indices `x` of `τ`;
* `(⊕ x : τ. M x)[(x, u), (x', v)]` is `(M x)[u, v]` when `x = x'` is an index of `τ`, and `0` otherwise. -/
noncomputable def den (ρ : Env) : Term → Mat
  | .comp σ τ f =>
      { rows := σ.eval ρ, cols := τ.eval ρ
        entry := fun u v => by
          classical exact if u ∈ indices (σ.eval ρ) ∧ v ∈ indices (τ.eval ρ) then f ρ u v else 0 }
  | .scale s M =>
      { rows := (den ρ M).rows, cols := (den ρ M).cols
        entry := fun u v => s ρ * (den ρ M).entry u v }
  | .add A B =>
      { rows := (den ρ A).rows, cols := (den ρ A).cols
        entry := fun u v => (den ρ A).entry u v + (den ρ B).entry u v }
  | .mul A B =>
      { rows := (den ρ A).rows, cols := (den ρ B).cols
        entry := fun u v => ∑ w ∈ indices (den ρ A).cols, (den ρ A).entry u w * (den ρ B).entry w v }
  | .kron A B =>
      { rows := (den ρ A).rows ++ (den ρ B).rows, cols := (den ρ A).cols ++ (den ρ B).cols
        entry := fun u v =>
          (den ρ A).entry (u.take (den ρ A).rows.length) (v.take (den ρ A).cols.length) *
          (den ρ B).entry (u.drop (den ρ A).rows.length) (v.drop (den ρ A).cols.length) }
  | .sum τ r c M =>
      { rows := r.eval ρ, cols := c.eval ρ
        entry := fun u v => ∑ x ∈ indices (τ.eval ρ), (den ρ (M x)).entry u v }
  | .dsum τ r c M =>
      { rows := τ.eval ρ ++ r.eval ρ, cols := τ.eval ρ ++ c.eval ρ
        entry := fun u v => by
          classical exact
            if u.take τ.length = v.take τ.length ∧ u.take τ.length ∈ indices (τ.eval ρ) then
              (den ρ (M (u.take τ.length))).entry (u.drop τ.length) (v.drop τ.length)
            else 0 }

/-- A form is well-typed under `ρ` when the shapes of the operands of every operation match, as Section 4.2
requires: the two sides of `+` have the same shapes, the columns of the left factor of `@` have the shape of the
rows of the right factor, and every body of a `Σ` or `⊕` has the declared shapes. Shapes are compared position by
position, so `Range 6` and `Range 2 × Range 3` are different shapes, as they are different types in the paper. Tuple
types are written flat: a tuple of tuples lists all its sizes in order, so `(Range 3 × Range 3) × Range 3` and
`Range 3 × (Range 3 × Range 3)` are both the shape `[3, 3, 3]`, and `Unit` adds no position. -/
noncomputable def WellTyped (ρ : Env) : Term → Prop
  | .comp _ _ _ => True
  | .scale _ M => WellTyped ρ M
  | .add A B => WellTyped ρ A ∧ WellTyped ρ B ∧
      (den ρ A).rows = (den ρ B).rows ∧ (den ρ A).cols = (den ρ B).cols
  | .mul A B => WellTyped ρ A ∧ WellTyped ρ B ∧ (den ρ A).cols = (den ρ B).rows
  | .kron A B => WellTyped ρ A ∧ WellTyped ρ B
  | .sum τ r c M => ∀ x ∈ indices (τ.eval ρ),
      WellTyped ρ (M x) ∧ (den ρ (M x)).rows = r.eval ρ ∧ (den ρ (M x)).cols = c.eval ρ
  | .dsum τ r c M => ∀ x ∈ indices (τ.eval ρ),
      WellTyped ρ (M x) ∧ (den ρ (M x)).rows = r.eval ρ ∧ (den ρ (M x)).cols = c.eval ρ

end Marble
