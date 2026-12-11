#pragma once

// The measure of a comprehension that a rule may still rewrite: a tuple of counts, compared lexicographically, each
// lowered by some rule. The termination order (Order.h) uses it as the exponent of the comprehension's weight. Every
// count is read through the views the rules write a body in (BodyViews.h), so a rule's output is counted as it was
// written. Each count is an exact integer, so nothing saturates and the comparison stays sound.

#include "Queries.h"
#include "marble/math/Integer.h"

namespace marble::normalize {

struct Measure {
  math::Integer debts;    // the ⊕s around it; selector pushing merges it into one, trading a debt for a binder
  math::Integer binders;  // its formula Σs (each node once) and the indices it reads of the Σs around it
  math::Integer liftable; // its formula Σs whose bodies are mixed, which sum lifting moves to a family
  math::Integer nonPiece; // 0 for a map or a diagonal, 1 for any other comprehension
  math::Integer splits;   // its exps' and powers' exponents' summands less one, which the exponential split lowers
  math::Integer mixed;    // its mixed skeleton's weight (BodyViews.h), which distribution lowers
  math::Integer parts;    // the non-bare index parts of its mixed factors, those holding a binder left out
  math::Integer sinkable; // the Σ indices it reads whose factors are not mixed, which sum sinking moves into it
  math::Integer size;     // its size as the views read it
  math::Integer axes;
  friend auto operator<=>(const Measure &, const Measure &) = default; // lexicographic, in this order
};

// comp's measure under the families `env`.
mlir::FailureOr<Measure> measureOf(Queries &queries, TermId comp, const Env &env);
// The ⊕s around a comprehension under `env`: the measure's first component, and the termination order's key.
std::uint64_t debtsOf(const Queries &queries, const Env &env);

} // namespace marble::normalize
