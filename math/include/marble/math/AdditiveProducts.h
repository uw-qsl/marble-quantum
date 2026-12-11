#pragma once

#include "marble/math/Canonical.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

namespace marble::math {

// Each summand retains its canonical factors. A whole sum can cancel complementary brackets to a constant.
using CanonicalSummandFactors = llvm::SmallVector<PolyId, 4>;
using SummandsOfCanonicalFactors = llvm::SmallVector<CanonicalSummandFactors>;

// A count proved for the written summands as interval supports, or no answer outside the supported class. Three or more
// partitions of one axis fit where all their cuts are ordered against each other, and do not where an order is
// undecided (multiplied out one sum at a time they would write up to 2^k pieces).
[[nodiscard]] std::optional<bool> interval_products_fit(Context &context, const Scope &scope,
                                                        llvm::ArrayRef<SummandsOfCanonicalFactors> sums);

// a · [x < cut] + b · [cut ≤ x], for rational weights a and b.
struct IntervalPartition {
  PolyId cut;
  Rational below;
  Rational at_or_above;
};

struct IntervalPartitionProduct {
  Axis axis;
  llvm::SmallVector<IntervalPartition> partitions;
};

// Read a nonempty product of partitions of the same coordinate without multiplying out their sums.
[[nodiscard]] std::expected<std::optional<IntervalPartitionProduct>, Error>
interval_partition_product(Context &context, Formulas &formulas, const Scope &scope, llvm::ArrayRef<ExprId> factors);

// Put the partitions in their common domain order when the affine endpoints prove it.
void order_interval_partitions(Context &context, IntervalPartitionProduct &product);

} // namespace marble::math
