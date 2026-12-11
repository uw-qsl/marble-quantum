#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/KroneckerSplit.h"

namespace marble::declaration {

// Gather summands with the same leading Kronecker factor.
struct EarlySplitGatheringALeadingFactor : Case {
  Each<Formula> scale;
  Any<Matrix> lead;
  Each<Matrix> rest;
  Matched<Matrix> others;

  [[nodiscard]] Pattern lhs() const { return each_group(sum_over(rest, scale * kronecker(lead, rest))) + others; }
  [[nodiscard]] Matrix rhs() const { return each_group(kronecker(lead, sum_over(rest, scale * rest))) + others; }
  [[nodiscard]] Condition when() const { return true; }
};

struct EarlySplit : Rule<"early split"> {
  Each<Formula> scale{does_not_read(any_index)};
  Each<Formula> body;

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(sum_over(body, scale * body)); }
  [[nodiscard]] Matrix rhs() const {
    return rewritten_by<EarlySplitGatheringALeadingFactor>(
        sum_over(body, scale * rewritten_by<KroneckerSplitByAxes>(entry_comprehension(body))));
  }
  [[nodiscard]] Condition when() const {
    return sum_over(body, bracket(applies<KroneckerSplitByAxes>(entry_comprehension(body)))) >= 1;
  }
};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::EarlySplit;
} // namespace marble::saturate::exploration
