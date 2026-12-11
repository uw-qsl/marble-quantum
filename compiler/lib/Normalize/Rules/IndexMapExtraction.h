#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/ConstantExtraction.h"
#include "Normalize/Rules/KroneckerSplit.h"
#include "Normalize/Rules/ScaleExtraction.h"

namespace marble::declaration {

[[nodiscard]] inline Condition index_map_extraction_applies_on(Formula entry, Index side) {
  const Matrix matrix = entry_comprehension(entry);
  return index_images(entry, side).size() >= 1 && !is_matrix_of_a_function(matrix) && !is_diagonal(matrix);
}

struct IndexMapExtractionOnRows : Case {
  Matched<Formula> entry;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return index_map(entry, row); }
  [[nodiscard]] Condition when() const { return index_map_extraction_applies_on(entry, row); }
};

struct IndexMapExtractionOnColumns : Case {
  Matched<Formula> entry;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return index_map(entry, column); }
  [[nodiscard]] Condition when() const {
    return index_images(entry, row).size() == 0 && index_map_extraction_applies_on(entry, column);
  }
};

struct IndexMapExtraction
    : Rule<"index-map extraction", Cases<IndexMapExtractionOnRows, IndexMapExtractionOnColumns>,
           WaitsFor<PinnedSumCollapse, InnerSumProduct, SumLifting, EntrySum, normalize::Distribution, ExponentialSplit,
                    ConstantExtraction, ScaleExtraction, normalize::KroneckerSplit>> {};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::IndexMapExtraction;
} // namespace marble::normalize
