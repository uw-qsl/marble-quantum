#pragma once

#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// rest·[c] = rest − rest·[not c]. Every spelling of a condition is one bracket: [i ≠ j], 1 − [i = j] and [not i = j]
// are [not i = j], an ordered comparison is a bracket like any other, and [not c] is written in that spelling too, so
// applying the rule to its own [not c]·rest gives back rest·[c]: the e-graph closes. One complement per entry (the
// rest holds no other bracket to complement): with two, each rest would hold the other and be complemented again,
// once per subset of them.
struct BracketComplement : Rule<"bracket complement"> {
  Matched<Condition> condition;
  Any<Formula> factor{matches(bracket(condition))};
  Each<Formula> rest{!matches(bracket(Formula{})) || matches(bracket(Formula{} == Formula{}))};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(factor * rest); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(rest) + Formula(-1) * entry_comprehension(bracket(!condition) * rest);
  }
  [[nodiscard]] Condition when() const {
    return !matches(factor, bracket(Formula{} == Formula{})) && factors_of(factor).size() == 1;
  }
};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::BracketComplement;
} // namespace marble::saturate::exploration
