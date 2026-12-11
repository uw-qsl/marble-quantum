#pragma once

#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/ConstantExtraction.h"
#include "Normalize/Rules/Distribution.h"
#include "Normalize/Rules/EntrySum.h"
#include "Normalize/Rules/ExponentialSplit.h"
#include "Normalize/Rules/InnerSumProduct.h"
#include "Normalize/Rules/PinnedSumCollapse.h"
#include "Normalize/Rules/SumLifting.h"

namespace marble::declaration {

// The factors of an entry that read the row and not the column come out as a diagonal matrix on the left; those that
// read the column and not the row, as one on the right. Not where the entry is already diagonal.
struct ScaleExtractionOfRowScale : Case {
  Each<Formula> scale{reads(row), does_not_read(column)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(scale * rest); }
  [[nodiscard]] Matrix rhs() const { return diagonal_with_entry(scale, row.range()) * entry_comprehension(rest); }
  [[nodiscard]] Condition when() const { return scale.size() >= 1 && !is_diagonal(entry_comprehension(scale * rest)); }
};

struct ScaleExtractionOfColumnScale : Case {
  Each<Formula> scale{reads(column), does_not_read(row)};
  Each<Formula> rest;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(scale * rest); }
  [[nodiscard]] Matrix rhs() const { return entry_comprehension(rest) * diagonal_with_entry(scale, column.range()); }
  [[nodiscard]] Condition when() const { return scale.size() >= 1 && !is_diagonal(entry_comprehension(rest * scale)); }
};

struct ScaleExtraction : Rule<"scale extraction", Cases<ScaleExtractionOfRowScale, ScaleExtractionOfColumnScale>,
                              WaitsFor<PinnedSumCollapse, InnerSumProduct, SumLifting, EntrySum, Distribution,
                                       ExponentialSplit, ConstantExtraction>> {};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::ScaleExtraction;
} // namespace marble::normalize
