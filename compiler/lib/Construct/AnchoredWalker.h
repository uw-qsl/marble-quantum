#pragma once

// The reader of an anchored family's terms (AnchoredRead.cpp: sums, scales, products, ⊗; AnchoredReadComp.cpp: one
// comprehension), private to the two.

#include "Construct/Anchored.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct::detail {

using normalize::TermId;
using Read = mlir::FailureOr<std::optional<std::vector<Monomial>>>;

class Walker {
public:
  explicit Walker(MatchContext &cx) : cx_(cx), x_(cx.exact) {}

  Read term(TermId t, const normalize::Env &env);

private:
  [[nodiscard]] static Read decline() { return std::optional<std::vector<Monomial>>(); }
  Read comp(TermId t, const normalize::Env &env);
  Read product(const std::vector<Read> &operands) const;
  // A scale `f`, a product, as a weight (the product of its factors that read the family's indices, which must be a
  // weight weightOf reads) and a coefficient (the product of the others, which read no index); none where f is no
  // product or the factors that read an index are no weight. failure() after the meter's diagnostic.
  mlir::FailureOr<std::optional<std::pair<Weight, math::ExprId>>> splitWeight(math::ExprId f);
  // The operands of a ⊗ as one operator on the concatenated registers (the first highest): each operand's anchors moved
  // up by the qubits of the operands after it. A prefix parity of an operand that is not the lowest runs over qubits of
  // the others: declined. A step on the shared frames, as term's is: terms nest as deep as the program.
  Traversal<Read> kronStep(const normalize::Term &t, const normalize::Env &env);
  Traversal<Read> termStep(TermId t, const normalize::Env &env);

  MatchContext &cx_;
  math::ExactExprs &x_;
  Scope scope_;
  std::size_t next_ = 0;
};

} // namespace marble::construct::detail
