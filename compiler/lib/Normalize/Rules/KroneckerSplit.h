#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/ConstantExtraction.h"
#include "Normalize/Rules/ScaleExtraction.h"

namespace marble::declaration {

// Exploration can split independent groups even when they need axis reorderings.
struct KroneckerSplitByAxes : Rule<"Kronecker split"> {
  Matched<Formula> entry;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return kronecker_product_by_groups_of_axes(entry); }
  [[nodiscard]] Condition when() const { return splits_into_groups_of_axes(entry); }
};

// Reduction keeps a diagonal or an index map whole when splitting it requires reordering axes.
struct KroneckerSplit : Rule<"Kronecker split",
                             WaitsFor<PinnedSumCollapse, InnerSumProduct, SumLifting, EntrySum, normalize::Distribution,
                                      ExponentialSplit, ConstantExtraction, ScaleExtraction>> {
  Matched<Formula> entry;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const { return kronecker_product_by_groups_of_axes(entry); }
  [[nodiscard]] Condition when() const {
    return (groups_of_axes_in_order(entry) ||
            !(is_matrix_of_a_function(entry_comprehension(entry), images_read_input) ||
              is_diagonal(entry_comprehension(entry)))) &&
           splits_into_groups_of_axes(entry);
  }
};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::KroneckerSplit;
using ::marble::declaration::KroneckerSplitByAxes;
} // namespace marble::normalize
