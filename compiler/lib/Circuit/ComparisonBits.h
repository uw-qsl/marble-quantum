#pragma once

#include "marble/math/ExactExpr.h"

namespace marble::circuit {

// The bits in a comparison with a positive threshold. For x ≥ 6 on four
// bits the first bit is 1, two later bits combine predicates, and one
// requires the inverted form of the combination (an OR).
template <class Value> struct ComparisonBits {
  Value first;
  Value combinations;
  Value invertedCombinations;
};

// The threshold must fit the given width and be positive.
std::optional<ComparisonBits<std::uint64_t>> comparisonBits(std::uint64_t width, const math::Integer &threshold);

// The same facts as exact expressions for use under the predicate
// 0 < threshold < 2^width.
ComparisonBits<math::XId> comparisonBits(math::ExactExprs &exact, math::XId width, math::XId threshold);

// A positive extent leaves padding in its minimum-width register if it is not a power of two.
bool hasPadding(const math::Integer &extent);
math::XId hasPadding(math::ExactExprs &exact, math::XId extent);

} // namespace marble::circuit
