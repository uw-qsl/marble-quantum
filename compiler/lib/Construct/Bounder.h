#pragma once

// Magnitude.h's bounds: one Bounder per question, the brackets in force as it descends (its facts). A product is 0
// where one of its brackets fails, so its other factors need bounding only where the brackets hold: each bracket
// comparing two indices, a ⋈ b, is a fact g ≥ 0 (b − a − 1 for a < b), and an index formula equal to g + c, c a
// constant, is at least c there (one equal to c − g at most c). [j ≤ i]·log(i − j) is real and |·| ≤ log(N − 1).

#include <cstdlib>
#include <optional>
#include <unordered_map>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "Construct/Construction.h"
#include "marble/math/Interval.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct {

// A real value's range [lo, hi], as expressions in the parameters.
struct RealRange {
  math::XId lo;
  math::XId hi;
};

// An index formula's range: range analysis's, narrowed by the facts.
struct IndexRange {
  math::PolyId p; // its canonical form
  math::Interval interval;
  std::optional<math::Rational> above; // at least this, by a fact
  std::optional<math::Rational> below; // at most this, by a fact
};

class Bounder {
public:
  using Bound = std::optional<math::XId>;

  Bounder(MatchContext &cx, const normalize::Term &comp) : cx_(cx), x_(cx.exact), comp_(comp) {}

  // Magnitude.cpp: a bound on |e|, nullopt where none is known.
  mlir::FailureOr<Bound> of(math::ExprId e, const normalize::Env &env);

  // MagnitudeRange.cpp: a real formula's range, nullopt where its real endpoints are unknown; whether e may be off the
  // real line.
  mlir::FailureOr<std::optional<RealRange>> range(math::ExprId e, const normalize::Env &env);
  mlir::FailureOr<bool> complex(math::ExprId e, const normalize::Env &env);

private:
  // A comparison of two indices in force, a ⋈ b by their canonical forms: its facts g ≥ 0 (b − a − 1 for a < b, b − a
  // for a ≤ b, mirrored for > and ≥, both for =), each also divided by its coefficients' common factor, made where an
  // index's range first reads them (factsOf); and the symbols a and b read, by which indexRange finds it.
  struct Comparison {
    math::PolyId a;
    math::PolyId b;
    bool up = false;   // b above a: a < b, a ≤ b or a = b
    bool down = false; // a above b
    std::int64_t strict = 0;
    std::vector<std::uint32_t> symbols; // each once
    std::optional<std::vector<math::PolyId>> facts;
  };

  // The comparisons a scope assumed, dropped as it ends.
  class Assumed {
  public:
    explicit Assumed(Bounder &b) : b_(b), before_(b.comparisons_.size()) {}
    ~Assumed() { b_.dropComparisonsFrom(before_); }
    Assumed(const Assumed &) = delete;
    Assumed &operator=(const Assumed &) = delete;

  private:
    Bounder &b_;
    std::size_t before_;
  };

  // MagnitudeFacts.cpp: the facts. The brackets among e's factors (math::factors); a condition, or its negation where
  // `holds` is false (none for a negated = or ≠). Either adds a comparison until the caller's Assumed ends.
  mlir::LogicalResult assumeFactors(math::ExprId e, const normalize::Env &env);
  mlir::LogicalResult assume(math::ExprId condition, const normalize::Env &env, bool holds);
  void dropComparisonsFrom(std::size_t count);
  mlir::FailureOr<llvm::ArrayRef<math::PolyId>> factsOf(Comparison &c);
  mlir::FailureOr<std::optional<IndexRange>> indexRange(math::ExprId e, const normalize::Env &env);
  // Whether e ≥ k wherever the facts hold, by a fact or by the decider on comp's scope.
  mlir::FailureOr<bool> atLeast(const normalize::Env &env, const IndexRange &r, std::int64_t k);
  math::XId lo(const IndexRange &r);
  math::XId hi(const IndexRange &r);

  // MagnitudeRange.cpp: the rules of `range`. An index range's ends, with the sign the decider proves on comp's scope
  // where they cross 0 (range analysis can lose the sign of an expanded square: i·i − 2·i·j + j·j is at least 0).
  mlir::FailureOr<RealRange> signedIndexRange(const IndexRange &r, const normalize::Env &env);
  // range's and complex's steps on the shared frames, with those of the ranges they read: formulas nested at any depth.
  Traversal<mlir::FailureOr<std::optional<RealRange>>> productRangeStep(math::ExprId e, const normalize::Env &env);
  Traversal<mlir::FailureOr<std::optional<RealRange>>> conditionalRangeStep(const math::Formula &f,
                                                                            const normalize::Env &env);
  Traversal<mlir::FailureOr<std::optional<RealRange>>> rangeStep(math::ExprId e, const normalize::Env &env);
  Traversal<mlir::FailureOr<bool>> complexStep(math::ExprId e, const normalize::Env &env);
  mlir::FailureOr<std::optional<RealRange>> logRange(math::ExprId argument, const normalize::Env &env);

  // Magnitude.cpp: the rules of `of` past the leaves.
  // s^k with s's bound, or nullopt for a fixed s (its value read).
  mlir::FailureOr<Bound> power(const math::Formula &f, const normalize::Env &env, std::optional<math::XId> base);
  mlir::FailureOr<Bound> log(const math::Formula &f, const normalize::Env &env);
  // of's step on the shared frames, with those of a binder's and a table's bound: formulas nested at any depth.
  Traversal<mlir::FailureOr<Bound>> ofStep(math::ExprId e, const normalize::Env &env);
  Traversal<mlir::FailureOr<Bound>> binderStep(math::ExprId e, const math::Formula &f, const normalize::Env &env);
  Traversal<mlir::FailureOr<Bound>> tableStep(llvm::StringRef name, const normalize::Env &env);
  [[nodiscard]] llvm::ArrayRef<math::ExprId> entriesOf(llvm::StringRef name) const;
  // e reads no variable, so its value is fixed at each target size; `written` too: no binder in it, so that value is
  // written without visiting a shape's indices (ExactEval's binders are iterated).
  [[nodiscard]] bool closed(math::ExprId e) const;
  bool written(math::ExprId e);

  MatchContext &cx_;
  math::ExactExprs &x_;
  const normalize::Term &comp_;
  std::vector<Comparison> comparisons_; // in comp's variables, in the order assumed
  // each symbol's comparisons, by their places in comparisons_ (ascending): those whose facts can tell an index whose
  // form reads it, since a fact g tells p only where p − g or p + g is a constant, which needs g to read p's symbols
  ankerl::unordered_dense::map<std::uint32_t, std::vector<std::size_t>> comparisonsBySymbol_;
  std::unordered_map<std::uint32_t, bool> written_;
};

} // namespace marble::construct
