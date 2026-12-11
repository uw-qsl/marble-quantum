#pragma once

#include "Normalize/Declarations/Rule.h"

namespace marble::declaration {

// exp(π·i·t + z) is phase(t, 2)·exp(z): the terms of an exponential's exponent whose own exponential is a phase leave
// together as one phase, and the other terms stay. exp((2·π·i − 1)·x / 2^n) is also tried as
// phase(2·x / 2^n, 2)·exp(−x / 2^n), a phase on the diagonal beside a real exponential.
struct PhaseExtraction : Rule<"phase extraction"> {
  // The exponent is a sum times the other factors (none where it is a sum): its terms are the summands times them.
  Each<Formula> summand;
  Matched<Formula> sum{matches(sum_over(summand, summand))};
  Each<Formula> others;
  const Formula scale = product_over(others, others);
  const Each<Formula> turn = those_where(summand, matches(exp(summand *scale), phase(Formula{}, Formula{})));
  const Each<Formula> rest = those_where(summand, !matches(exp(summand * scale), phase(Formula{}, Formula{})));

  [[nodiscard]] Pattern lhs() const { return exp(sum * others); }
  [[nodiscard]] Formula rhs() const {
    return phase(sum_over(turn, turn) * scale / (pi() * im()), 2) * exp(sum_over(rest, rest) * scale);
  }
  // All of the turn's terms leave in one application, so k of them give one new form, not 2^k.
  [[nodiscard]] Condition when() const { return turn.size() >= 1 && rest.size() >= 1; }
};

} // namespace marble::declaration

namespace marble::saturate::exploration {
using ::marble::declaration::PhaseExtraction;
} // namespace marble::saturate::exploration
