#pragma once

#include "Normalize/Queries.h"
#include "marble/math/AdditiveProducts.h"

namespace marble::normalize {

// Read partitions on a comprehension's coordinate. For a proved diagonal, its pin lets both index names read
// the same coordinate.
mlir::FailureOr<std::optional<math::IntervalPartitionProduct>>
readIntervalPartitions(Queries &queries, const Term &entry, const Env &env, llvm::ArrayRef<math::ExprId> factors,
                       bool diagonal = false);

} // namespace marble::normalize
