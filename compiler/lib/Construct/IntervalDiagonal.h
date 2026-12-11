#pragma once

#include "Construct/Declaration.h"
#include "Construct/DiagonalWeightTerms.h"

namespace marble::declaration {

// A closed coefficient times comparisons that keep one range of the coordinate,
// for example 2 · [1 ≤ row] · [row < n] · [row = column].
struct IntervalDiagonal : Construction<{.family = "diagonal", .name = "interval"}> {
  Matched<Formula> weight;

  struct Prepared {
    Range kept;
    Formula coefficient;
  };

  [[nodiscard]] Pattern lhs() const { return as_written(diagonal_with_entry(weight, row.range())); }
  [[nodiscard]] Accepted<Prepared> when() const {
    const auto factors = closed_and_varying_factors(weight);
    const auto kept = range_kept_by_comparisons(factors);
    return accept_if(row.axes().size() == 1 && kept.has_value(),
                     Prepared{.kept = kept.range(), .coefficient = factors.closed_product()});
  }
  [[nodiscard]] Formula subnormalization(const Prepared &prepared) const { return abs(prepared.coefficient); }
  [[nodiscard]] Circuit circuit(const Prepared &prepared) const {
    return sequence(postselect(row.in(prepared.kept)), phase(arg(prepared.coefficient)));
  }
};

} // namespace marble::declaration
