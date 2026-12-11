#pragma once

#include "Normalize/Declarations/MatrixLanguage.h"
#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/SumNarrowing.h"

namespace marble::declaration {

struct SelectorPushingThroughAProduct : Case {
  Matched<Index> selector;
  Each<Matrix> factor;

  [[nodiscard]] Pattern lhs() const { return direct_sum_over(selector, product_over(factor, factor)); }
  [[nodiscard]] Matrix rhs() const { return product_over(factor, direct_sum_over(selector, factor)); }
  [[nodiscard]] Condition when() const { return true; }
};

struct SelectorPushingIntoOneEntryComprehension : Case {
  Matched<Index> selector;
  Each<Matrix> factor;

  [[nodiscard]] Pattern lhs() const { return direct_sum_over(selector, kronecker_factors(factor)); }
  [[nodiscard]] Matrix rhs() const { return as_one_entry_comprehension(selector, factor); }
  [[nodiscard]] Condition when() const { return matches(factor, entry_comprehension(Formula{})); }
};

struct SelectorPushingPerFactor : Case {
  Matched<Index> selector;
  Each<Matrix> factor;
  const Each<Matrix> selected = those_where(factor, !is_identity(factor));
  const KroneckerPadding padding = identity_padding(factor, selected);

  [[nodiscard]] Pattern lhs() const { return direct_sum_over(selector, kronecker_over(factor, factor)); }
  [[nodiscard]] Matrix rhs() const {
    return product_over(selected,
                        direct_sum_over(selector, kronecker(padding.before(), kronecker(selected, padding.after()))));
  }
  [[nodiscard]] Condition when() const {
    return !matches(factor, entry_comprehension(Formula{})) && selected.size() >= 2 && padding.exists();
  }
};

struct SelectorPushingThroughAnInnerProduct : Case {
  Matched<Index> selector;
  Each<Matrix> factor;
  const Each<Matrix> selected = those_where(factor, !is_identity(factor));
  const Each<Matrix> operand = product_factors(first_of(selected));
  const KroneckerPadding padding = identity_padding(factor, first_of(selected));

  [[nodiscard]] Pattern lhs() const { return direct_sum_over(selector, kronecker_over(factor, factor)); }
  [[nodiscard]] Matrix rhs() const {
    return product_over(operand,
                        direct_sum_over(selector, kronecker(padding.before(), kronecker(operand, padding.after()))));
  }
  [[nodiscard]] Condition when() const { return selected.size() == 1 && padding.exists() && operand.size() >= 2; }
};

struct SelectorPushing : Rule<"selector pushing",
                              Cases<SelectorPushingThroughAProduct, SelectorPushingIntoOneEntryComprehension,
                                    SelectorPushingPerFactor, SelectorPushingThroughAnInnerProduct>,
                              WaitsFor<SumNarrowing>> {};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::SelectorPushing;
} // namespace marble::normalize
