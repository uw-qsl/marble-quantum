#pragma once

// How the termination measure reads a comprehension's body (Measure.h): through the formula views, just as the
// rules write a body from them, so a bracket on tuples is read one way in a product and another way alone.

#include <cstdint>

#include "marble/math/Integer.h"

#include "Queries.h"

namespace marble::normalize {

// How the views read a node: a sum (+, − and a conditional with no branch 0: the summands view's, math::reads_as_sum),
// a product (×, −x, s/t, a bracket on tuples, `and`, a conditional with a branch 0: the factors view's,
// math::reads_as_product), 1/t (the factors view's inverse, a factor of its own), or neither.
enum class View : std::uint8_t { none, sum, product, inverse };
View viewOf(const math::Formulas &formulas, math::ExprId e);
// e's size as the views read it, as the rules write a body (−(s/t), and the s·(1/t) constant extraction
// writes of it, sized alike as written): a sum and a product one for each operand past the first, a factor written 1
// among them; 1/t one more than t; any other node one more than its arguments; the unit 1 none. Each node at each use
// (exact, a number of any size), so that removing a factor another shares lowers it.
mlir::FailureOr<math::Integer> viewSize(Queries &queries, math::ExprId e);
// The weight of comp's mixed skeleton, a natural number that distribution lowers (used in place of a multiset path
// ordering of the same tree): a subformula that does not name both comp's row and column variable, which
// no distribution reaches, weighs 2, as does a pin of an axis to a formula of the other side (a diagonal's, a map's);
// at every other node, a sum by the summands view weighs its items' sum plus one for each item past the first; a
// product by the factors view the product of its items', its one-sided factors one item of weight 2 for each side, its
// closed ones one more where it has no one-sided factor, and its pins one more, and 2 at least; 1/t one more than t;
// exp(e) and c^e 2 to the weight of e; any other node one more than its arguments'. On the spine, the body and the
// summands and factors of its sums and products, each summand of a sum is one item, so s·(s₁ + ⋯ + s_k), weighing
// w(s)·(Σw(s_i) + k − 1), distributes to Σ s·s_i, weighing at most Σ w(s)·w(s_i) + k − 1; below any other node a sum's
// one-sided summands are one item for each side, the closed ones with them, as index-map extraction's k + lo flattens
// into one. Exact: 2^w is refused past the bits budget (an internal error of the dev check, never a saturated number).
mlir::FailureOr<math::Integer> mixedWeight(Queries &queries, const Term &comp);

} // namespace marble::normalize
