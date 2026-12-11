#pragma once

#include "Construct/Declaration.h"

namespace marble::declaration {

// The identity on the stored coordinates of a shape. A closed coefficient
// on this diagonal supplies its magnitude and phase through the scale combinator.
struct IdentityDiagonal : Construction<{.family = "diagonal", .name = "identity"}> {
  struct Prepared {};

  [[nodiscard]] Pattern lhs() const { return identity(); }
  [[nodiscard]] Accepted<Prepared> when() const { return Prepared{}; }
  [[nodiscard]] Formula subnormalization(const Prepared &) const { return 1; }
  [[nodiscard]] Circuit circuit(const Prepared &) const { return postselect(row.in(row.range())); }
};

} // namespace marble::declaration
