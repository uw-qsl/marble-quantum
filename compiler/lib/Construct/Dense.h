#pragma once

// Dense, the construction for a block B on parameter-free shapes (DenseCircuit.h): a unitary U whose first n columns
// are V = [B/A; L] (DenseCore.cpp) block-encodes B at α = A. U is written as two-level rotations, each an Ry on one bit
// of the d-qubit register controlled on every other, between CNOTs that relabel the rows (DenseMinors.cpp;
// DenseReduce.cpp's reduction serves the frames and the changes of basis).

#include <algorithm>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "Construct/Construction.h"
#include "marble/math/Spectral.h"

namespace marble::construct {

// Inventory of mandatory two-level turns. Generic turns contribute both halves
// of a controlled rotation; unknown angles contribute only the controls' cost.
select::Inventory rotationFloor(math::ExactExprs &x, unsigned width, unsigned ancillas, unsigned controls,
                                std::uint64_t turns, std::uint64_t generic = 0);
// d₀ = max(w(R), w(C), 1): the core's data qubits, the ancilla past them.
inline unsigned denseBits(unsigned rowWidth, unsigned colWidth) { return std::max({rowWidth, colWidth, 1U}); }
// A dense block's register widths, w(R) and w(C), and d₀ = denseBits of them. Example: 3 × 5 rows and columns, 2 and 3
// qubits, d₀ = 3.
struct DenseWidths {
  unsigned rows = 0;
  unsigned cols = 0;
  unsigned bits = 0;
  friend bool operator==(const DenseWidths &, const DenseWidths &) = default;
};
// The widths of a block on these shapes where it is one dense builds: n³ within Budget::value_size, n = 2^d₀ (the
// completion's LDLᵀ, the reduction by minors' rank-one updates, O(m·n²) on m = 2n rows, and its replays, a rotation on
// n columns each of O(m·n): the same order); checked before anything of the block is made. nullopt where it is not,
// the limit it passed recorded (MatchContext::permitsWidth, permitsNodes).
std::optional<DenseWidths> denseWidthsIfFits(const MatchContext &cx, llvm::ArrayRef<math::Integer> rows,
                                             llvm::ArrayRef<math::Integer> cols, std::string_view attempt);
// Dense's leaf of a block given by its values, rows × columns in the shapes' stored order (storedValues), rather than
// read from a comprehension: k + Ẑ. `detail` follows σ₁ in the realization. none where its core is not built.
mlir::FailureOr<std::optional<Leaf>> denseOf(MatchContext &cx, const std::vector<std::vector<math::Rational>> &values,
                                             const std::vector<math::Integer> &rows,
                                             const std::vector<math::Integer> &cols, const std::string &detail);

// Ry(angle), or Rz(angle) where `gate` says so, on bit `bit` of a d-qubit register, on the pair of rows that differ
// there, controlled on every other bit holding `at`'s: a two-level rotation. Ry(θ) takes the pair (lo, hi) to
// (c·lo − s·hi, s·lo + c·hi), c = cos θ/2, s = sin θ/2; Rz(θ) multiplies lo by e^(−iθ/2) and hi by e^(iθ/2), the phase
// between the pair's rows that a complex vector's reduction needs (real vectors' take Ry alone). `before`: the CNOTs
// (control, target) applied just before it in the reduction's order and kept (DenseCore's: rows relabeled so that the
// pair is one bit apart; the core's CNOTs multiply to the identity, so a control in force takes the rotations only).
enum class TwoLevelGate : std::uint8_t { ry, rz };
struct TwoLevel {
  std::uint64_t at = 0;
  unsigned bit = 0;
  math::XId angle;
  std::vector<std::pair<unsigned, unsigned>> before;
  TwoLevelGate gate = TwoLevelGate::ry;
  friend bool operator==(const TwoLevel &, const TwoLevel &) = default;
};

// Whether e is 0, decided: the number 0, or is_zero yes (an entry a reduction or a frame skips).
bool decidedZero(math::ExactExprs &x, math::XId e);

// The two-level rotations, in order, that take V (2^d rows, orthonormal columns, exact, complex or real) to the first
// columns of the identity: Ry rotations alone unless an entry is decided not real (math::is_real), then each Ry after
// an Rz that gives its pair one phase, and an Rz that takes a column's last entry to 1 (DenseTree.h). The columns go in
// their order, or with `sparsest` the sparsest first where that takes fewer rotations (a
// change of basis, whose lists' vectors are few and shared by its two sides); otherwise in their order, since values'
// angles compound rotation by rotation and another order can make one angle's expression huge. For each column j, a
// spanning tree of the hypercube on the rows not finished (no column's before it), its leaves first, each rotation
// moving a row's entry onto its parent's; Ry(2π) on row j and a partner not finished where the column's last entry is
// −1. Its V is a frame's or a change of basis's (OrthogonalSum.h), fewer columns than rows, its unitary's first columns
// (Dense's own goes through reduceByMinors). An entry decided 0 is skipped. Each angle is atan2 of the pair, which
// needs one sign decided (the moved entry's, or else its parent's); nullopt where neither is, so that the piece is
// left to another construction. A complex V (an entry decided not real) declines also where an entry's zero is not
// decided, where a column's last phase has no partner row left (a full basis), where an angle cannot be written
// (circuit::writable, either way round) and where the meter refuses its work, each row update charged before it.
std::expected<std::vector<TwoLevel>, select::UnfinishedReason>
reduce(math::ExactExprs &x, std::vector<std::vector<math::XId>> v, unsigned d, bool sparsest = false);

// V by its rows' and columns' square roots: entry (r, c) = √rows[r]·√cols[c]·k[r][c], rationals, every scale positive
// (a frame's rows 2^−w/2 and columns 1/√n; a change of basis of rational vectors; Dense's V is FieldColumns, reduced by
// minors). A rotation keeps the form (DenseScaled.cpp): the pair's new k are rational combinations of its rows' by the
// moved column's k and their scales, the parent's scale 1/N and the other's s_p·s_q/N, N = s_p·k_p² + s_q·k_q², each
// row then divided by its first nonzero k's modulus, so that every k is a ratio of two of its row's entries. Every
// sign and 0 is decided, and each angle is arccos of k·√(s/N), whereas the values' entries would compound a radical
// per rotation. Its work is charged to the meter as it runs; its numbers are bounded by n·(2B + bit_width(n)) bits, n
// columns of B bits, past which an order is reduced by V's values (`byScales` false then), as heights do grow on dense
// blocks, and where those leave a sign not decided, by the scales with no bound but the meter's. Over Q(√δ), δ > 1,
// the same form's heights grow from the start, so that a quadratic σ₁'s core keeps its values.
struct ScaledColumns {
  std::vector<math::Rational> rows;
  std::vector<math::Rational> cols;
  std::vector<std::vector<math::Rational>> k;
};
using ScaledReduction = std::expected<std::vector<TwoLevel>, std::variant<select::UnfinishedReason, math::Error>>;
ScaledReduction reduce(math::ExactExprs &x, const ScaledColumns &v, unsigned d, bool sparsest = false,
                       bool *byScales = nullptr);
// Report an invalid set of scales before the caller handles an unfinished attempt.
mlir::LogicalResult checkReduction(mlir::Location where, const ScaledReduction &result);
std::vector<std::vector<math::XId>> scaledValues(math::ExactExprs &x, const ScaledColumns &v);
// The vectors (each of `rows` values, not all 0) over their norms by their scales: each column's 1/‖g‖², the rows' 1;
// none where a value is not rational.
std::optional<ScaledColumns> normalizedColumns(const math::ExactExprs &x,
                                               const std::vector<std::vector<math::XId>> &vectors, std::size_t rows);

// V by its rows' and columns' square roots over Q(√δ) (δ ≥ 1; δ = 1 is Q): entry (r, c) = √rows[r]·√cols[c]·k[r][c],
// rows nonnegative (0 for a row of zeros), cols positive. Dense's V where σ₁² (or A²) is rational or quadratic.
struct FieldColumns {
  math::Integer delta;
  std::vector<math::Quadratic> rows;
  std::vector<math::Rational> cols;
  std::vector<std::vector<math::Quadratic>> k;
};
// a + b·√δ as an exact expression
math::XId fieldValue(math::ExactExprs &x, const math::Quadratic &q, const math::Integer &delta);
// A rotation of V's rows: Ry(angle) taking rows (first, second) to (c·first − s·second, s·first + c·second), c =
// cos angle/2, s = sin angle/2, any two rows.
struct Turn {
  std::uint64_t first = 0;
  std::uint64_t second = 0;
  math::XId angle;
};
// Turns as two-level rotations on a d-qubit register (DensePlace.cpp): each pair made one bit apart by CNOTs that are
// kept (TwoLevel's before), and `after`, the CNOTs that undo the relabeling at the end, wholly: all of them multiply to
// the identity, so that a control in force takes the rotations only. The rows' labels start as V's own or as their
// Gray codes, whichever takes fewer CNOTs: the same rotations either way (the same α, T, R and qubits), so the choice
// is a dominance, not a trade-off between costs. An error's text where the CNOTs do not multiply to the identity, or a
// turn is on one row or off the register.
struct Placed {
  std::vector<TwoLevel> rotations;
  std::vector<std::pair<unsigned, unsigned>> after;
};
std::expected<Placed, std::string> placeTurns(math::ExactExprs &x, const std::vector<Turn> &turns, unsigned d);
// The reduction by minors (DenseMinors.cpp): the turns, in order, that take V (2^d rows, n < 2^d orthonormal columns)
// to the identity's first columns, column j by a chain on consecutive rows from its last nonzero one up to row j,
// zeros relabeled past, not rotated. Every angle is read from V's minors, never from a rotated V, so no number grows
// past V's minors (the Hadamard bound) and every sign is decided exactly; the turns are then placed (placeTurns). The
// turns, and then the placed program as written, are replayed in balls and every reduced column certified (an
// independent check of the exact construction and of the placement). nullopt where the meter refuses the work or an
// angle's nearest double is not decided (the piece is left to another construction); an error's text where V is not
// orthonormal or a check fails (an internal error: never a circuit that is not V's).
std::expected<std::optional<Placed>, std::string> reduceByMinors(math::ExactExprs &x, const FieldColumns &v,
                                                                 unsigned d);

// A block B = diag(√r)·m·diag(√c): m of n × n rationals (n = 2^d₀), r and c positive rationals, each row's and each
// column's scale squared (all 1 for Dense's own block; a fused sum's core is scaled by its bases' norms,
// FusedCore.h).
struct ScaledBlock {
  std::vector<std::vector<math::Rational>> m;
  std::vector<math::Rational> rows;
  std::vector<math::Rational> cols;

  // m itself: every scale 1.
  static ScaledBlock unscaled(std::vector<std::vector<math::Rational>> m) {
    const std::size_t n = m.size();
    const std::size_t c = m.front().size();
    return ScaledBlock{
        .m = std::move(m), .rows = std::vector(n, math::Rational(1)), .cols = std::vector(c, math::Rational(1))};
  }
};
// U on d = d₀ + 1 qubits (the ancilla the top bit), whose first c columns are V = [B/α; L], as the reduction's
// rotations: U is their inverses, last first (DenseCore.cpp).
struct DenseCore {
  math::XId alpha;
  bool bound = false; // α a rational A ≥ σ₁ within 2^−τ (Spectral.h), not σ₁
  unsigned d = 0;
  std::vector<TwoLevel> rotations;
  // the CNOTs after the last rotation in the reduction's order (placeTurns's), which undo its relabelings
  std::vector<std::pair<unsigned, unsigned>> after;
  friend bool operator==(const DenseCore &, const DenseCore &) = default;
};
// none where B is 0, σ₁'s root is not separated, a sign is not decided or the angles' text passes the budget; nullopt
// after a diagnostic. At α = `at` where given (a rational at least σ₁, which the caller certifies), not σ₁ or a bound
// of its own.
std::optional<std::optional<DenseCore>>
denseCore(MatchContext &cx, const ScaledBlock &b, unsigned d0, const std::optional<math::Rational> &at = std::nullopt,
          llvm::function_ref<mlir::FailureOr<bool>(math::XId, std::uint64_t)> dominated = {});

// The core of a block given by its values (denseOf's), at α = `at`: a rational its caller certifies at least the
// block's σ₁ (two-phase assembly's bound common to its phases, Phases.h), the completion over Q. With `weights` (one
// positive rational per row of the square block), the block diag(√w)·values·diag(√w) (a tight frame's middle,
// Boundary.h), `at` at least its σ₁. none where it is not built (past Dense's size, a zero block).
mlir::FailureOr<std::optional<DenseCore>> denseCoreAt(MatchContext &cx,
                                                      const std::vector<std::vector<math::Rational>> &values,
                                                      const std::vector<math::Integer> &rows,
                                                      const std::vector<math::Integer> &cols, const math::Rational &at,
                                                      std::span<const math::Rational> weights = {});
// U's gates for a lemma: each rotation inverted, with d − 1 controls.
void coreLemma(math::ExactExprs &x, const DenseCore &core, select::Inventory &inventory);
// U on `work`, its d qubits, the ancilla last.
void writeCore(LowerContext &lx, const DenseCore &core, llvm::ArrayRef<circuit::Qubit> work);
// The d₀ + 1 qubits a core runs on (Construction.h's registers): `in`'s first (at most d₀), `out`'s past `in` (|0⟩),
// fresh ones up to d₀, the ancilla last, so that the core's rows are `out`'s first, in place; release postselects the
// ancilla and the fresh qubits.
struct CoreWork {
  std::vector<circuit::Qubit> qubits;
  std::optional<mlir::Value> fresh;
  mlir::Value ancilla;

  void release(circuit::CircuitBuilder &b) const;
};
CoreWork coreWork(circuit::CircuitBuilder &b, llvm::ArrayRef<circuit::Qubit> in, llvm::ArrayRef<circuit::Qubit> out,
                  unsigned d0);

} // namespace marble::construct
