#pragma once

// The counts of the measure (Measure.h) that are read off a body's formula: its nodes, its index parts, and the splits
// of its exponentials' and powers' exponents.

#include <cstdint>
#include <vector>

#include "Queries.h"

namespace marble::normalize {

// The nodes of e, each once.
std::vector<math::ExprId> nodesOf(const math::Formulas &formulas, math::ExprId e);
// The number of index parts in comp's `body`: its maximal one-sided index subformulas that are not bare (index-map
// extraction's A), plus one for each product with two or more index factors that read the same side alone.
mlir::FailureOr<std::uint64_t> partsOf(Queries &queries, const Term &comp, const Env &env, math::ExprId body);
// One exp's, phase's or power's share of the splits: its exponent's summands as the exponential split reads them
// (math::components) less one, where the summands reading no axis count as one and a one-sided index part that is not
// bare counts twice. For a sign (`sign`) the split reads the exponent through a modulus even at every size and skips
// its even summands (math::even); 0 where none is left.
mlir::FailureOr<std::uint64_t> splitsOf(Queries &queries, const Term &comp, const Env &env, math::ExprId exponent,
                                        bool sign);

} // namespace marble::normalize
