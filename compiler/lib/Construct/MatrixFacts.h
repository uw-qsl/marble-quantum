#pragma once

// Facts about the matrix a construction places, for the certifier: not circuit vocabulary. Each
// is an exact indicator over the sizes (a Formula that is 1 or 0, as a check's indicator is) or an exact value. The
// adapter claims a fact only where it folds to 1 over the domain (is_zero(1 - fact) == yes, the test of the leaves'
// own certificates), so a fact that is not decided is not claimed. A header without `facts` claims none.

#include <vector>

#include "Normalize/Declarations/DeclarationFormula.h"

namespace marble::declaration {

struct MatrixFacts {
  // The header's subnormalization is sigma_1. A circuit offered at another subnormalization (an alternative with its
  // own) does not claim it.
  Formula largest_singular_value_is_subnormalization;
  Formula isometry;   // the columns are orthonormal
  Formula coisometry; // the rows are orthonormal
  // At most one entry: sigma_1 itself, where the reader knows it (the subnormalization of one of its readings, which
  // an entry reaches). A circuit at that subnormalization is at sigma_1; for any other it is a lower bound.
  std::vector<Formula> largest_singular_value;
  std::vector<Formula> row_sum;    // at most one entry: every row sums to it
  std::vector<Formula> column_sum; // at most one entry: every column sums to it
  // The magnitude of an entry of the diagonal at a point is at most sigma_1, whatever the circuit:
  std::vector<Formula> first_diagonal_entry_magnitude; // at most one entry: |M[0, 0]|
  std::vector<Formula> last_diagonal_entry_magnitude;  // at most one entry: |M[x, x]| at the last x of a full register
};

} // namespace marble::declaration
