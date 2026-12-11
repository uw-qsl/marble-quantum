#pragma once

// The canonical order of a set of candidates (Selection.cpp), which makes reports independent of request order.
// Candidates compare by their costs at each target size, the sizes taken in order of their values whatever order they
// were requested in (Selector::targetOrder): whether α is open there, α's enclosure, T, R, qubits, gates. Then
// efficient before not, then the realization's text (shorter first). It orders a class's frontier for the report and
// for what is read in order (thinning's ties); it does not choose which of two candidates equal in every cost is kept:
// that is the first found (SelectionFrontier.cpp).

#include <string_view>

#include "Selection.h"

namespace marble::select {

// The order of two descriptions: the shorter first, equal lengths by their characters.
int textBefore(std::string_view a, std::string_view b);
// −1, 0 or 1: a before, equal to, or after b. A pricing fault returns failure.
mlir::FailureOr<int> compareCanonical(Selector &selector, math::ExactExprs &exact, const RealizationRef &a,
                                      const RealizationRef &b);
// Validates each candidate's prices before sorting. A pricing fault leaves the order intact.
mlir::LogicalResult canonicalOrder(Selector &selector, std::vector<RealizationRef> &set, math::ExactExprs &exact);

} // namespace marble::select
