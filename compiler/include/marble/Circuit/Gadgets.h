#pragma once

// The gadgets the constructions are built from: arithmetic, comparison, state preparation, multiplexed rotations and
// unary iteration. Each writes its exact circuit and costs exactly what its lemma states under Count.h's counting.
// Registers are little-endian: bit 0 holds a value's lowest bit. Constants are exact integers; angles exact
// expressions.

#include <expected>
#include <optional>
#include <string>
#include <vector>

#include "llvm/ADT/STLFunctionalExtras.h"

#include "marble/Circuit/Builder.h"
#include "marble/Circuit/ModularInverse.h"
#include "marble/math/Integer.h"

namespace marble::circuit {

// The low zero bits of k, as a qubit count (marble_math's trailing_zeros).
unsigned tz(const math::Integer &k);

// U_m: |0⟩ → m^(−1/2)·Σ_{x<m} |x⟩ on `reg` (w(m) ≤ its width, the rest left |0⟩), or its inverse. Hadamards for a power
// of 2; otherwise a binary tree's decisions top down and free bits bottom up, single controls, no ancilla:
// T = 2(w − 1 − tz(m)) from controlled-H, R = 2·popcount(m) − 3.
void uniform(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const math::Integer &m, bool inverse = false);

// G_n(r): |0⟩ → Σ_{x<n} r^(x/2)|x⟩ / √(Σ_{x<n} r^x) on `reg` (w(n) ≤ its width), r a closed real > 0, r ≠ 1, or its
// inverse: U_n's tree with the Hadamards of the free bits Ry(φ_i), cos²(φ_i/2) = 1/(1 + r^(2^i)), and the decisions
// cos²(θ_s/2) = (1 − r^(2^b_s))/(1 − r^(rest_s)): the blocks' weights over the weight left. The same gates as U_n's
// with Ry for H, so R = 2·popcount(n) − 3 + tz(n) + 2·max(0, w − 1 − tz(n)).
void geometric(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const math::Integer &n, math::XId ratio,
               bool inverse = false);

// flag ⊕= [x ≥ k] for 0 < k < 2^w, x on `reg` (w bits): w − 1 − tz(k) temporary ANDs, the ladder uncomputed.
void compareAtLeast(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const math::Integer &k, Qubit flag);

// x ← x + k mod 2^w, in place: max(0, w − 2 − tz(k mod 2^w)) temporary ANDs.
void addConstant(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const math::Integer &k);

// x ← x + [ctl]·k mod 2^w: max(0, w − 1 − tz(k mod 2^w)) temporary ANDs (the carry as a majority, one AND each).
void addConstantControlled(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const math::Integer &k, Control ctl);

// x ← x + [controls]·k mod 2^w where `own` and the controls in force all hold, c of them, in the form with fewer ANDs
// and, at equal ANDs, fewer gates. Folded: all c in one qubit by whenAll under no control in force (c − 1 temporary
// ANDs for c ≥ 2, none for one), the controlled adder under it, the fold uncomputed: (c − 1) + (w − 1 − tz(k mod 2^w))
// ANDs, one per carry whatever k's popcount, where every gate of the adder under the controls would take them all.
// Plain, the adder under the controls (addConstant): with no control, no carry (a bit flip: the same c − 1 ANDs), or
// one carry under one control (one AND either way). Nothing where k ≡ 0 mod 2^w.
void addConstantUnder(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const math::Integer &k,
                      llvm::ArrayRef<Control> own = {});

// x ← u·x mod 2^w in place, u odd: u·x = x + Σ_j x_j·(u − 1)·2^j, added from the top bit down, each under bit j, which
// none of them changes (each adds a multiple of 2^(j + 1), above it): w controlled constant additions, no other qubit
// but their carries. Nothing where u ≡ 1.
void multiplyOdd(CircuitBuilder &b, llvm::ArrayRef<Qubit> x, const math::Integer &u);

// x ← (x + k) mod M on [0, M), 0 < k < M, M not a power of 2: (w−1−tz(M−k)) + max(0, w−2−tz(k)) + (w−1−tz(M)) +
// (w−1−tz(k)) ANDs. Its flag is a temporary, returned clean on [0, M); where padding inputs reach it (`padded`), it is
// a persistent register, returned for the caller to postselect.
std::optional<mlir::Value> addConstantModulo(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const math::Integer &k,
                                             const math::Integer &modulus, bool padded);

// flag ⊕= [a ≥ b] for two registers of w bits (comparator values): w temporary ANDs, 10(w − 1) + 1 CNOTs,
// 2 X; one X at w = 0.
void compareAtLeast(CircuitBuilder &b, llvm::ArrayRef<Qubit> a, llvm::ArrayRef<Qubit> bReg, Qubit flag);

// flag ⊕= [x = k]: w − 1 temporary ANDs.
void equals(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const math::Integer &k, Qubit flag);

// The AND of `controls` held as one control while the object lives, and uncomputed when it ends: a chain of n − 1
// temporary ANDs for n ≥ 2 controls, the one control for n = 1, none for n = 0 (control() is nullopt). Its ANDs take
// the controls in force, as every gate does. whenAll's scope, for a body written over several steps, such as a part
// lowered on the shared frames inside it (Lower/LowerBlocks.cpp).
class AllControlsHeld {
public:
  AllControlsHeld(CircuitBuilder &b, llvm::ArrayRef<Control> controls);
  AllControlsHeld(const AllControlsHeld &) = delete;
  AllControlsHeld &operator=(const AllControlsHeld &) = delete;
  ~AllControlsHeld();
  [[nodiscard]] std::optional<Control> control() const { return control_; }

private:
  CircuitBuilder &b_;
  std::vector<Control> controls_;
  std::vector<std::pair<Control, mlir::Value>> steps_; // each AND's earlier accumulator and its temporary
  std::optional<Control> control_;
};

// body(c) with c the AND of `controls` (AllControlsHeld: body(nullopt) for none), the chain uncomputed after.
void whenAll(CircuitBuilder &b, llvm::ArrayRef<Control> controls,
             llvm::function_ref<void(std::optional<Control>)> body);

// The literals x_i = k_i whose AND is [x = k] on `reg`, the lowest bit first; none where k is outside [0, 2^w), which
// no x equals.
std::optional<std::vector<Control>> equalityLiterals(llvm::ArrayRef<Qubit> reg, const math::Integer &k);

// body(c) with c the control [x = k]: whenAll over its equalityLiterals (the chain of w − 1 temporary ANDs for w ≥ 2,
// x's one qubit for w = 1, none for w = 0, where x = k holds: body(nullopt)); nothing where k is outside [0, 2^w),
// which no x equals. A flag that is only a control: the copy to a flag qubit and its uncompute are not written.
void whenEquals(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const math::Integer &k,
                llvm::function_ref<void(std::optional<Control>)> body);

// x ← x + v mod 2^w for two registers of w bits, x in place, v as it was: the ripple-carry adder with temporary ANDs, w
// − 1 of them (c₁ = x₀ ∧ v₀, then c_(i+1) = c_i ⊕ ((x_i ⊕ c_i) ∧ (v_i ⊕ c_i)), the majority), then top down x_i ⊕=
// v_i ⊕ c_i, each carry uncomputed; 10·max(0, w − 2) + w + max(0, w − 1) CNOTs (five to compute and five to uncompute a
// middle majority, w from v, w − 1 from the carries).
void addRegister(CircuitBuilder &b, llvm::ArrayRef<Qubit> x, llvm::ArrayRef<Qubit> v);

// x ← x + k mod M on [0, M), any M ≥ 2 and x on w(M) qubits or more (the modulus a power of 2: the constant adder; else
// addConstantModulo with a temporary flag, so x < M): nothing where k ≡ 0 mod M.
void addConstantModulus(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const math::Integer &k,
                        const math::Integer &modulus);

// x ← x + v mod M (or x − v mod M when `inverse`) for two registers of w = w(M) qubits holding values in [0, M), M not
// a power of 2, v as it was: the sum on w + 1 bits by the ripple-carry adder (v extended by a |0⟩), the flag [x + v ≥
// M], M subtracted where it is set (the controlled constant adder), the flag uncomputed by [x < v] (the register
// comparator, an X). Its inverse is those steps backwards, the sum's adder run on complements. ANDs: (w) + (w − 1 −
// tz(M)) + w + w, all temporaries. Where `padded` (an input x ≥ M can reach it) the flag is a persistent register,
// returned for the caller to postselect: it ends at 1 on such an input (x = M, v = 0), as addConstantModulo's.
std::optional<mlir::Value> addRegisterModulus(CircuitBuilder &b, llvm::ArrayRef<Qubit> x, llvm::ArrayRef<Qubit> v,
                                              const math::Integer &modulus, bool inverse = false, bool padded = false);

// x ← c·x mod M on [0, M) (a power of 2, or M ≥ 3 with x < M), gcd(c, M) = 1, in place: a fresh register Y ← c·x by
// one controlled constant addition of c·2^j mod M per bit of x, then x ← x − c⁻¹·Y by one per bit of Y (x is 0), and Y
// swapped onto x's qubits. Nothing where c ≡ 1.
void multiplyInPlace(CircuitBuilder &b, llvm::ArrayRef<Qubit> x, const math::Integer &c, const math::Integer &modulus);

// The multiplexed rotation's angles, in the order it applies them: the Walsh angles φ_i = 2^(−κ)·Σ_j
// (−1)^popcount(i ∧ j)·θ_j at the Gray code's i; θ_0 alone for κ = 0. What a lemma classifies, so that it prices the
// rotations the circuit applies. Each is exact: a flat sum where few values survive in it, else the θ's Walsh
// transform as a defined value (ExactExprs::walsh_angles) where its balls decide its class, else its sum of the θ.
// Charged math::walsh_transform_ops(2^κ) before any θ is read (a loader's estimate: Construct/Loader.cpp), then its
// work as it is done. A budget cut leaves the angles unavailable.
std::vector<math::XId> walshAngles(math::ExactExprs &x, llvm::ArrayRef<math::XId> thetas);

// Ry(θ_j) on `target` where `controls` (the first most significant) read j: the multiplexed Ry, 2^κ rotations at the
// Walsh angles φ_i = 2^(−κ)·Σ_j (−1)^popcount(i ∧ j)·θ_j in Gray-code order, each followed by a CNOT (the uniformly
// controlled rotation's Gray-code form); for κ = 0, one Ry.
// Its inverse when `inverse`: backwards, each angle negated.
void multiplexedRy(CircuitBuilder &b, llvm::ArrayRef<Qubit> controls, Qubit target, llvm::ArrayRef<math::XId> thetas,
                   bool inverse = false);
// The same with Rz, for the phases of complex values.
void multiplexedRz(CircuitBuilder &b, llvm::ArrayRef<Qubit> controls, Qubit target, llvm::ArrayRef<math::XId> thetas,
                   bool inverse = false);

// |0⟩ → t/‖t‖ on `reg`, t real with its signs (state preparation by a binary tree of angles): one multiplexed Ry per
// level, at most 2^w − 1 rotations; a value of t past its length is 0; on no qubit, the one value's sign a global
// phase. Its inverse when `inverse`. Refused where a value's sign is not decided (no circuit is exact then), or t is
// longer than 2^w. `nonnegative`: the caller keeps every value at least 0 (square roots of weights), so that no sign is
// asked.
std::expected<void, std::string> tableState(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                                            llvm::ArrayRef<math::XId> values, bool inverse = false,
                                            bool nonnegative = false);
// |0⟩ → Σ_j √(w_j)|j⟩ / √(Σ w) on `reg`, the weights w_j ≥ 0 real (a weight past the table's length is 0): the table
// state of the square roots of the weights, with its angles from the weights' sums (no root squared again), so that
// equal halves have equal angles and the angles that cancel by symmetry fold to 0 (weightStateAngles).
std::expected<void, std::string> weightState(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg,
                                             llvm::ArrayRef<math::XId> weights, bool inverse = false);
// Its angles: level ℓ multiplexes 2^ℓ angles over the ℓ bits above bit w − 1 − ℓ (levels[ℓ]); on no qubit, whether the
// one value is negative (a global phase π). The same refusals.
struct TableAngles {
  std::vector<std::vector<math::XId>> levels;
  bool negative = false;
};

// The state the angles describe, on `reg` (or its inverse): their levels' multiplexed rotations, top bit first.
void applyTableAngles(CircuitBuilder &b, llvm::ArrayRef<Qubit> reg, const TableAngles &angles, bool inverse = false);
std::expected<TableAngles, std::string> tableStateAngles(math::ExactExprs &x, unsigned w,
                                                         llvm::ArrayRef<math::XId> values, bool nonnegative = false);
// Its angles for the weights' state (weightState): the same levels, the same lemma.
std::expected<TableAngles, std::string> weightStateAngles(math::ExactExprs &x, unsigned w,
                                                          llvm::ArrayRef<math::XId> weights);

// ---- Unary iteration and anchored sweeps.

// A register read as one digit of a position: its qubits (little-endian) and the number of values it takes, 1 ≤ extent
// ≤ 2^w. Its values past the extent never occur.
struct Digit {
  std::vector<Qubit> reg;
  std::uint64_t extent = 1;
  // Sorted indices of the leaves that write, for a digit read from a fixed table.
  std::optional<llvm::ArrayRef<std::uint64_t>> activeValues;
};

// body(p, flag) for every position p < Π extent, in increasing order, with `flag` the control [digits read p] ∧ ctl:
// the digits are the mixed-radix digits of p, the first highest. Unary iteration: one AND per internal node of each
// digit's tree, extent − 1 in all for one digit, Π extent − 1 for several (each leaf of a digit is the control of the
// next). `flag` is a qubit the iteration restores after `body`, which may read it (as a control) and may not change it.
// No controls may be in force: ctl is the whole condition (fold the controls in force into it first).
void iterate(CircuitBuilder &b, llvm::ArrayRef<Digit> digits, Control ctl,
             llvm::function_ref<void(std::uint64_t, Control)> body);
// The same iteration (the same gates where `node` writes none), with node(depth, prefix, flag, after) at each node of
// the depths above the last digit's: before the digits below it (after false) and after them, `flag` the control [the
// first `depth` digits read prefix] ∧ ctl (at depth 0, ctl itself). Like `body`, `node` may read the flag as a control
// and may not change it. A gate there runs once per value of the first `depth` digits.
void iterate(CircuitBuilder &b, llvm::ArrayRef<Digit> digits, Control ctl,
             llvm::function_ref<void(std::size_t, std::uint64_t, Control, bool)> node,
             llvm::function_ref<void(std::uint64_t, Control)> body);

// A one-qubit gate that maps basis states to basis states (a monomial matrix): I, X, Y, Z, S = diag(1, i), S†.
enum class Mono : std::uint8_t { I, X, Y, Z, S, Sd };
Mono inverse(Mono g);
// The gate on q, under the controls in force and `own` (a Y as S·X·S†: only its X takes the controls).
void apply(CircuitBuilder &b, Mono g, Qubit q, llvm::ArrayRef<Control> own = {});

// An anchored family's selection: for the anchor value p read on `anchor`, B(p) = before^⊗(k < a) ⊗ W ⊗
// after^⊗(k > a) on the system qubits, a = base + stride·p the anchor's qubit, W the gates `core` on the qubits
// a + offset (an offset in `core` is a window qubit, the others are tails by their side of a; a window qubit with no
// gate in `core` is given I). One sweep of unary iteration over the positions: an accumulator on before the anchor, one
// on after it, the tails applied on them (at each position's leaf on its stride qubits a … a + stride − 1, so that
// every qubit takes its tail once) and the window's gates corrected to R⁻¹·W, so that R meets them once.
struct SweepOp {
  std::uint64_t offset = 0;
  Mono gate = Mono::I;
};
struct Sweep {
  std::vector<Digit> anchor;
  std::uint64_t base = 0;
  std::vector<SweepOp> core;
  Mono before = Mono::I;
  Mono after = Mono::I;
  std::uint64_t stride = 1; // the qubits between neighbouring positions, at least 1
  // false: the window's gates are not corrected by R⁻¹ (the negative control of the reference check)
  bool correct = true;
};
// B(p) on `system` where `ctl` holds and the anchor reads p < Π extent; the identity where ctl does not hold. Π extent
// − 1 ANDs, and the window's gates' own controls; the accumulators are temporaries, |0⟩ again at the end. No controls
// may be in force.
void sweep(CircuitBuilder &b, llvm::ArrayRef<Qubit> system, Control ctl, const Sweep &s);

} // namespace marble::circuit
