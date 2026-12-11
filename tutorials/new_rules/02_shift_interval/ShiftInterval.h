#pragma once

#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

struct ShiftInterval : Rule<"shift interval"> {
  Matched<Index> value{reads(any_index)};
  Matched<Index> shift{does_not_read(any_index)};
  Matched<Index> quotient{does_not_read(any_index)};

  const Formula selected = bracket((value >> shift) == quotient);
  Matched<Formula> entry{contains_exactly_one(selected)};

  [[nodiscard]] Pattern lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] Matrix rhs() const {
    const Formula scale = power(2, shift);
    return entry_comprehension(
        substitute(entry, selected, bracket(quotient * scale <= value) * bracket(value < (quotient + 1) * scale)));
  }
  [[nodiscard]] Condition when() const { return shift >= 0; }
};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::ShiftInterval;
} // namespace marble::saturate::exploration
