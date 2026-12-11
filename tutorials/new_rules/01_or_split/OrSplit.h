#pragma once

#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

struct OrSplit : Rule<"or split"> {
  Matched<Condition> first;
  Matched<Condition> second;

  const Formula selected = bracket(first || second);
  Matched<Formula> entry{contains_exactly_one(selected)};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const {
    return entry_comprehension(
        substitute(entry, selected, bracket(first) + bracket(second) - bracket(first) * bracket(second)));
  }
  // An or inside either condition is left as it is: splitting k conditions this way writes 2^k terms.
  [[nodiscard]] Condition when() const {
    const Formula anOr = bracket(Condition{} || Condition{});
    return !contains(bracket(first), anOr) && !contains(bracket(second), anOr);
  }
};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::OrSplit;
} // namespace marble::saturate::exploration
