#pragma once

// The builder of the unfolded program behind --marble-unfold (Unfold.cpp). A swap is a kind of two bits: rows and
// columns exchanged, and entries conjugated. Mᵀ sets the first, the conjugate the second, M† both; kinds compose by
// exclusive or, so Mᵀ† is M's conjugate and M†† is M. Internal to the Transforms library.

#include <cstdint>
#include <deque>
#include <utility>

#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/Budget.h"
#include "marble/math/TraversalFrame.h"

namespace marble::detail {

using Kind = unsigned;
inline constexpr Kind kSwap = 1; // rows and columns exchanged
inline constexpr Kind kConj = 2; // entries conjugated

// The kind a swap operation applies, or 0 for another operation.
Kind kindOf(mlir::Operation *op);

// The value of `x`, once the caller has ruled out mlir::failed(x). bugprone-unchecked-optional-access cannot see that
// check, since llvm::FailureOr holds its std::optional privately, so one suppression lives here instead.
template <class T> T checked(const mlir::FailureOr<T> &x) {
  return *x; // NOLINT(bugprone-unchecked-optional-access): every caller has asked mlir::failed(x)
}

// A term of the program with a kind applied: a term of the unfolded program.
using Pair = std::pair<mlir::Value, Kind>;
// The pair with every swap around its value folded into its kind by exclusive or, through the whole chain, so that
// the value is never a swap (stopping where the kind cancels, as in M†ᵀᵀ†, would keep a swap about to be erased).
Pair throughSwaps(Pair pair);

// Rebuilds the program from what its result reads, with each swap pushed down to the comprehensions. Each pair is
// built once in each block of the unfolded program that reads it (a value used twice keeps one swap), and a binder's
// body once for each kind it is read with. What each block holds is collected first, so the unfolded program's size
// is known before anything is built: past the budget of expanded trees it is refused, never truncated, and it is at
// most the expanded tree, since it holds each of that tree's terms at most once. Nothing is built that the result does
// not read; editing in place instead would copy a swapped binder beside the plain one, with swaps built for the swaps
// inside it, which costs Fibonacci(d) operations for a chain of d transposed sums.
class Unfolder {
public:
  explicit Unfolder(MarbleDialect &dialect) : dialect_(dialect) {}

  // Replaces `program`'s terms with the unfolded program's.
  mlir::LogicalResult unfold(ProgramOp program);

private:
  // What one block of the unfolded program holds: the pairs of a source block, in its order; the pairs they read from
  // the blocks around it, and the bodies of the binders among them, which read more (each capture listed once, in the
  // body that reads it, not again in every body around it, whose lists would then grow with the nesting depth); and
  // the count of operations it builds, its binders' bodies' included (a count, Budget.h: exact below 2^128, so that one
  // past every setting of the budget is told apart from one a setting allows; no yield).
  struct Body {
    llvm::SmallVector<Pair> pairs;
    llvm::SmallVector<Pair> captures;
    llvm::SmallVector<const Body *> inner;
    math::SaturatingCount operations{0};
  };

  // The body of `block` that reads `roots`: their pairs, their operands' with the same kind, and what the bodies of
  // the binders among them read from `block`.
  Traversal<Body> collect(mlir::Block &block, llvm::ArrayRef<Pair> roots);
  // A binder's body for the binder's kind, collected once per pair; it stays where it is made, in bodies_.
  Traversal<const Body *> collectBody(Pair binder);

  // Builds `body`'s pairs into `builder`'s block, each reading what this block or the blocks around it hold (scopes_),
  // and returns the value `root` names there.
  Traversal<mlir::FailureOr<mlir::Value>> build(mlir::OpBuilder &builder, mlir::Block &from, const Body &body,
                                                Pair root);
  // Builds one pair: its operation with its kind applied, and for a binder its body built inside it.
  Traversal<mlir::FailureOr<mlir::Value>> make(mlir::OpBuilder &builder, Pair pair);
  // E_t on `shape`, ⟦[x = t]·[y = t]⟧: the selector the injected fault unfold-dsum unfolds ⊕ into (Faults.def).
  mlir::FailureOr<mlir::Value> selector(mlir::OpBuilder &builder, mlir::Operation *op, llvm::StringRef var,
                                        ShapeType shape);
  // s, or conj s for a kind that conjugates; failure() after a diagnostic at `op`, past the arena's budget.
  mlir::FailureOr<ScalarAttr> entry(mlir::Operation *op, ScalarAttr s, Kind kind);
  // The value a pair is built as, in the block being built that holds it or one around it.
  [[nodiscard]] mlir::Value built(Pair pair) const;

  // The refusal past the budget of expanded trees, reported at its cause: the deepest binder read in several forms,
  // where the copying starts (at `program` where none is).
  [[nodiscard]] mlir::LogicalResult refuse(ProgramOp program, math::SaturatingCount operations) const;

  MarbleDialect &dialect_;
  std::deque<Body> bodies_;                                                         // where each is made
  llvm::DenseMap<Pair, const Body *> made_;                                         // each binder's body by its pair
  llvm::DenseMap<mlir::Block *, const llvm::DenseMap<Pair, mlir::Value> *> scopes_; // the blocks being built
};

} // namespace marble::detail
