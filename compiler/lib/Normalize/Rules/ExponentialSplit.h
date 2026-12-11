#pragma once

#include "Normalize/Declarations/Rule.h"
#include "Normalize/Rules/Distribution.h"
#include "Normalize/Rules/EntrySum.h"

namespace marble::declaration {

// A factor whose exponent is a sum splits into one factor for each group of its terms that share an axis.

// The sums of the exponent's terms, grouped so that no two groups share an axis.
[[nodiscard]] inline Each<Formula> groups_of_terms_sharing_an_axis(Formula exponent) {
  return summands_of(exponent, groups_of_axes_sharing_a_term(summands_of(exponent)));
}

// (-1)^e is the product of (-1)^g over the groups g of e's terms that share an index, its even terms left out.
struct ExponentialSplitOfSign : Case {
  Each<Formula> evenTerms{is_even()};
  Each<Formula> oddTerms;

  [[nodiscard]] Pattern lhs() const { return power(-1, evenTerms + oddTerms); }
  [[nodiscard]] Formula rhs() const {
    const Each<Formula> group = grouped_by_shared_index(oddTerms);
    return product_over(group, power(-1, group));
  }
  [[nodiscard]] Condition when() const {
    const Each<Formula> group = grouped_by_shared_index(oddTerms);
    return group.size() >= 1 && (evenTerms.size() >= 1 || group.size() >= 2);
  }
};

struct ExponentialSplitOfExp : Case {
  Matched<Formula> exponent;

  [[nodiscard]] Pattern lhs() const { return exp(exponent); }
  [[nodiscard]] Formula rhs() const {
    const Each<Formula> part = groups_of_terms_sharing_an_axis(exponent);
    return product_over(part, exp(part));
  }
  [[nodiscard]] Condition when() const { return groups_of_terms_sharing_an_axis(exponent).size() >= 2; }
};

struct ExponentialSplitOfPhase : Case {
  Matched<Formula> exponent;
  Matched<Formula> modulus;

  [[nodiscard]] Pattern lhs() const { return phase(exponent, modulus); }
  [[nodiscard]] Formula rhs() const {
    const Each<Formula> part = groups_of_terms_sharing_an_axis(exponent);
    return product_over(part, phase(part, modulus));
  }
  [[nodiscard]] Condition when() const { return groups_of_terms_sharing_an_axis(exponent).size() >= 2; }
};

// A power typed as a Value splits where its base is 1, -1 or a nonzero rational number, or where every group is at
// least 0.
struct ExponentialSplitOfValuePower : Case {
  Matched<Formula> base;
  Matched<Formula> exponent;
  Matched<Formula> raised{typed_as_value(), matches(power(base, exponent))};

  [[nodiscard]] Pattern lhs() const { return raised; }
  [[nodiscard]] Formula rhs() const {
    const Each<Formula> part = groups_of_terms_sharing_an_axis(exponent);
    return product_over(part, power(base, part));
  }
  [[nodiscard]] Condition when() const {
    const Each<Formula> part = groups_of_terms_sharing_an_axis(exponent);
    return part.size() >= 2 && (matches(base, 1) || matches(base, -1) || (is_rational(base) && base != 0) ||
                                product_over(part, bracket(part >= 0)) == 1);
  }
};

// A power typed as an Index splits where its base is 1, or where every group is at least 0. A power of -1 is a sign,
// whose even terms belong to no group (ExponentialSplitOfSign leaves them out): it splits here whatever its groups'
// signs, and only where no group is even, so that no factor it writes is 1.
struct ExponentialSplitOfIndexPower : Case {
  Matched<Formula> base;
  Matched<Formula> exponent;
  Matched<Index> raised{matches(power(base, exponent))};

  [[nodiscard]] Pattern lhs() const { return raised; }
  [[nodiscard]] Formula rhs() const {
    const Each<Formula> part = groups_of_terms_sharing_an_axis(exponent);
    return product_over(part, power(base, part));
  }
  [[nodiscard]] Condition when() const {
    const Each<Formula> part = groups_of_terms_sharing_an_axis(exponent);
    return part.size() >= 2 && (matches(base, 1) || (base == -1 && product_over(part, bracket(!is_even(part))) == 1) ||
                                (product_over(part, bracket(part >= 0)) == 1 && (!is_rational(base) || base != -1)));
  }
};

struct ExponentialSplit : Rule<"exponential split",
                               Cases<ExponentialSplitOfSign, ExponentialSplitOfExp, ExponentialSplitOfPhase,
                                     ExponentialSplitOfValuePower, ExponentialSplitOfIndexPower>,
                               WaitsFor<EntrySum, Distribution>> {};

} // namespace marble::declaration

namespace marble::normalize {
using ::marble::declaration::ExponentialSplit;
} // namespace marble::normalize
