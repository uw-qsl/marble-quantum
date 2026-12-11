import Marble.Rewriting.Rule

/-!
# Bitwise brackets

On `Range (2^w) × Range (2^w)`, a bracket `[e(i, j) = 0]`, where `e` is built from `i` and `j` by bitwise and (`&`)
and exclusive or (`xor`), is the product over the `w` bit positions of the same bracket on single bits:

  `⟦ [e(i, j) = 0] ⟧   →   ⟦ ∏_{k < w} [e(bit k of i, bit k of j) = 0] ⟧`

`e` is given as an expression (`BitExpr`) so that "built from `i` and `j` by `&` and `xor`" is exact. The bracket can
be any part of an entry formula: `G` is the rest of the formula around it.
-/

namespace Marble.Rules.BitwiseBrackets

/-- Expressions built from the row index `i` and the column index `j` by bitwise and and exclusive or. -/
inductive BitExpr where
  /-- The row index `i`. -/
  | row
  /-- The column index `j`. -/
  | col
  /-- Bitwise and. -/
  | and (a b : BitExpr)
  /-- Bitwise exclusive or. -/
  | xor (a b : BitExpr)

/-- The value of an expression when the row index is `i` and the column index is `j`. -/
def BitExpr.eval : BitExpr → ℤ → ℤ → ℤ
  | .row, i, _ => i
  | .col, _, j => j
  | .and a b, i, j => Int.land (a.eval i j) (b.eval i j)
  | .xor a b, i, j => Int.xor (a.eval i j) (b.eval i j)

/-- Bit `k` of the integer `x`, as `0` or `1`. -/
def bitOf (k : ℕ) (x : ℤ) : ℤ := if x.testBit k then 1 else 0

/-- What fills the metavariables of the rule. -/
structure Inst where
  /-- The number of bits `w`; rows and columns range over `Range (2^w)`. -/
  w : Size
  /-- The expression `e`. -/
  e : BitExpr
  /-- The rest of the entry formula around the bracket. -/
  G : Context

/-- The size `2^w`. -/
def pow2 (w : Size) : Size := fun ρ => 2 ^ w ρ

/-- `⟦ [e(i, j) = 0] ⟧  →  ⟦ ∏_{k < w} [e(bit k of i, bit k of j) = 0] ⟧` on `Range (2^w)`. No side condition. -/
noncomputable def rule : Rule where
  name := "Bitwise brackets"
  Inst := Inst
  lhs θ := .comp [pow2 θ.w] [pow2 θ.w] fun ρ u v => θ.G ρ u v (bracket (θ.e.eval u.val v.val = 0))
  rhs θ := .comp [pow2 θ.w] [pow2 θ.w] fun ρ u v =>
    θ.G ρ u v (∏ k ∈ Finset.range (θ.w ρ), bracket (θ.e.eval (bitOf k u.val) (bitOf k v.val) = 0))
  side _ _ := True

/-! ### Helper lemmas

Bits of integers, the value of an expression on single bits, and the product of brackets over bit positions. -/

/-- The integer `1` for `true` and `0` for `false`. -/
def bitVal (b : Bool) : ℤ := if b then 1 else 0

/-- The value of an expression on single bits: `e.evalBool a b` is the bit of `e.eval i j` at a position where `i`
and `j` have the bits `a` and `b`. -/
def BitExpr.evalBool : BitExpr → Bool → Bool → Bool
  | .row, a, _ => a
  | .col, _, b => b
  | .and x y, a, b => x.evalBool a b && y.evalBool a b
  | .xor x y, a, b => Bool.xor (x.evalBool a b) (y.evalBool a b)

theorem land_bitVal (p q : Bool) : Int.land (bitVal p) (bitVal q) = bitVal (p && q) := by
  cases p <;> cases q <;> decide

theorem xor_bitVal (p q : Bool) : Int.xor (bitVal p) (bitVal q) = bitVal (Bool.xor p q) := by
  cases p <;> cases q <;> decide

theorem bitOf_eq_bitVal (k : ℕ) (x : ℤ) : bitOf k x = bitVal (x.testBit k) := rfl

/-- An expression on the bits `a` and `b` gives the bit of the expression on the integers. -/
theorem eval_bitVal (e : BitExpr) (a b : Bool) :
    e.eval (bitVal a) (bitVal b) = bitVal (e.evalBool a b) := by
  induction e with
  | row => rfl
  | col => rfl
  | and x y ihx ihy => simp only [BitExpr.eval, BitExpr.evalBool, ihx, ihy, land_bitVal]
  | xor x y ihx ihy => simp only [BitExpr.eval, BitExpr.evalBool, ihx, ihy, xor_bitVal]

/-- Bit `k` of an expression is the expression on bit `k` of its operands. -/
theorem testBit_eval (e : BitExpr) (i j : ℤ) (k : ℕ) :
    (e.eval i j).testBit k = e.evalBool (i.testBit k) (j.testBit k) := by
  induction e with
  | row => rfl
  | col => rfl
  | and x y ihx ihy => simp only [BitExpr.eval, BitExpr.evalBool, Int.testBit_land, ihx, ihy]
  | xor x y ihx ihy => simp only [BitExpr.eval, BitExpr.evalBool, Int.testBit_lxor, ihx, ihy]

theorem evalBool_false_false (e : BitExpr) : e.evalBool false false = false := by
  induction e with
  | row => rfl
  | col => rfl
  | and x y ihx ihy => simp [BitExpr.evalBool, ihx, ihy]
  | xor x y ihx ihy => simp [BitExpr.evalBool, ihx, ihy]

/-- Bit `k` of a nonnegative integer below `2 ^ w` is `0` for every `k ≥ w`. -/
theorem testBit_eq_false_of_lt_two_pow {i : ℤ} (hi0 : 0 ≤ i) {w k : ℕ} (hi : i < 2 ^ w) (hk : w ≤ k) :
    i.testBit k = false := by
  obtain ⟨n, rfl⟩ : ∃ n : ℕ, i = n := ⟨i.toNat, (Int.toNat_of_nonneg hi0).symm⟩
  have hn : n < 2 ^ w := by exact_mod_cast hi
  exact Nat.testBit_eq_false_of_lt (lt_of_lt_of_le hn (Nat.pow_le_pow_right (by norm_num) hk))

/-- An integer whose bits are all `0` is `0`. -/
theorem eq_zero_of_testBit_false {x : ℤ} (h : ∀ k : ℕ, x.testBit k = false) : x = 0 := by
  cases x with
  | ofNat m =>
    have hm : m = 0 := Nat.zero_of_testBit_eq_false (fun k => h k)
    subst hm
    rfl
  | negSucc m =>
    have h1 : Nat.testBit m m = true := by
      simpa [Int.testBit] using h m
    have h2 : Nat.testBit m m = false := Nat.testBit_eq_false_of_lt Nat.lt_two_pow_self
    rw [h2] at h1
    simp at h1

theorem bitVal_eq_zero {b : Bool} (h : bitVal b = 0) : b = false := by
  cases b
  · rfl
  · simp [bitVal] at h

theorem forall_lt_succ_iff (P : ℕ → Prop) (n : ℕ) :
    (∀ k < n + 1, P k) ↔ (∀ k < n, P k) ∧ P n := by
  constructor
  · intro h
    exact ⟨fun k hk => h k (by omega), h n (by omega)⟩
  · rintro ⟨h1, h2⟩ k hk
    rcases (by omega : k < n ∨ k = n) with hk' | rfl
    · exact h1 k hk'
    · exact h2

/-- A product of brackets over `range n` is the bracket of the conjunction of the factors. -/
theorem prod_bracket_range (P : ℕ → Prop) (n : ℕ) :
    ∏ k ∈ Finset.range n, bracket (P k) = bracket (∀ k < n, P k) := by
  induction n with
  | zero =>
    have h : ∀ k < 0, P k := fun k hk => absurd hk (Nat.not_lt_zero k)
    rw [Finset.prod_range_zero, bracket_of_true h]
  | succ n ih =>
    rw [Finset.prod_range_succ, ih, bracket_mul_bracket]
    exact congrArg bracket (propext (forall_lt_succ_iff P n).symm)

/-- The bracket `[e(i, j) = 0]` on integers `0 ≤ i, j < 2 ^ w` is the product over the `w` bit positions of the
bracket on single bits. -/
theorem bracket_eq_prod_bits (e : BitExpr) (w : ℕ) (i j : ℤ) (hi0 : 0 ≤ i) (hi : i < 2 ^ w)
    (hj0 : 0 ≤ j) (hj : j < 2 ^ w) :
    bracket (e.eval i j = 0) = ∏ k ∈ Finset.range w, bracket (e.eval (bitOf k i) (bitOf k j) = 0) := by
  have hbit : ∀ k : ℕ, e.eval (bitOf k i) (bitOf k j) = bitVal ((e.eval i j).testBit k) := by
    intro k
    rw [testBit_eval]
    exact eval_bitVal e _ _
  have hzero : e.eval i j = 0 ↔ ∀ k < w, e.eval (bitOf k i) (bitOf k j) = 0 := by
    constructor
    · intro h k _
      have h0 : (0 : ℤ).testBit k = false := Nat.zero_testBit k
      rw [hbit k, h, h0]
      rfl
    · intro h
      have hall : ∀ k : ℕ, (e.eval i j).testBit k = false := by
        intro k
        by_cases hk : k < w
        · exact bitVal_eq_zero ((hbit k).symm.trans (h k hk))
        · rw [testBit_eval, testBit_eq_false_of_lt_two_pow hi0 hi (by omega),
            testBit_eq_false_of_lt_two_pow hj0 hj (by omega), evalBool_false_false]
      exact eq_zero_of_testBit_false hall
  have key := prod_bracket_range (fun k => e.eval (bitOf k i) (bitOf k j) = 0) w
  rw [key]
  exact congrArg bracket (propext hzero)

theorem meaning : rule.PreservesMeaning := by
  intro θ ρ _ _
  apply Mat.ext
  · rfl
  · rfl
  · funext u v
    simp only [rule, den_comp_entry]
    split_ifs with h
    · obtain ⟨i, hi, rfl⟩ := (mem_indices_singleton _ _).1 h.1
      obtain ⟨j, hj, rfl⟩ := (mem_indices_singleton _ _).1 h.2
      have hi' : i < 2 ^ θ.w ρ := hi
      have hj' : j < 2 ^ θ.w ρ := hj
      have hi2 : (i : ℤ) < 2 ^ θ.w ρ := by exact_mod_cast hi'
      have hj2 : (j : ℤ) < 2 ^ θ.w ρ := by exact_mod_cast hj'
      congr 1
      exact bracket_eq_prod_bits θ.e (θ.w ρ) i j (by positivity) hi2 (by positivity) hj2
    · rfl


/-- Applying the rule to a well-typed part gives a well-typed part. -/
theorem preserves : rule.PreservesTypes := by
  intro θ ρ _ _
  trivial


/-- The rule is sound: on a well-typed left side where its side condition holds, the right side is well-typed and
denotes the same matrix. -/
theorem sound : rule.Sound := ⟨meaning, preserves⟩

end Marble.Rules.BitwiseBrackets
