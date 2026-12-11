#pragma once

#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/Distribution.h"
#include "Normalize/Rules/EntrySum.h"
#include "Normalize/Rules/ExponentialSplit.h"
#include "Normalize/Rules/InnerSumProduct.h"
#include "Normalize/Rules/PinnedSumCollapse.h"
#include "Normalize/Rules/SumLifting.h"

namespace marble::declaration {

// The factors of an entry that read no index come out of the matrix as a scale.
struct ConstantExtraction
    : Rule<"constant extraction",
           WaitsFor<PinnedSumCollapse, InnerSumProduct, SumLifting, EntrySum, Distribution, ExponentialSplit>> {
  Each<Formula> constant{does_not_read(any_index)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(constant * rest); }
  [[nodiscard]] Matrix rhs() const { return constant * entry_comprehension(rest); }
  [[nodiscard]] Condition when() const { return constant.size() >= 1; }
};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::ConstantExtraction;
} // namespace marble::normalize
