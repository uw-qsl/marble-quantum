#pragma once

#include "marble/math/AdditiveProducts.h"
#include "marble/math/ExactExpr.h"

namespace marble::math {

// An integer weight at zero and its changes at the positive cuts strictly inside the extent.
struct IntervalValues {
  Integer first{1};
  llvm::SmallVector<std::pair<Integer, Integer>> changes;
  Integer maximum;
};

// The extent, followed by a cut and two integer weights per partition. The scale restores the rational weights.
struct ScaledPartitions {
  llvm::SmallVector<XId> arguments;
  XId scale;
};

std::expected<IntervalValues, Error> interval_partition_values(std::span<const Integer> args, const Context &context);
ScaledPartitions scale_interval_partitions(ExactExprs &exact, PolyId extent, const IntervalPartitionProduct &product);
std::expected<XId, Error> interval_partition_maximum(ExactExprs &exact, const ScaledPartitions &partitions);
std::expected<XId, Error> interval_partition_squared_sum(ExactExprs &exact, PolyId extent,
                                                         const IntervalPartitionProduct &product);

// The same description is used wherever an expression reports a value or work of the interval sweep.
std::string interval_partition_arguments(std::span<const std::string> arguments);

} // namespace marble::math
