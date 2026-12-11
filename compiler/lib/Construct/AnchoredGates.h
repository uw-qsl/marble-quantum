#pragma once

// The one-qubit monomial gates of the words route (AnchoredWords.cpp) as exact 2×2 matrices: a factor's matrix read as
// s·G for a gate G, and gates on one qubit multiplied in order.

#include <array>
#include <optional>
#include <utility>
#include <vector>

#include "marble/Circuit/Gadgets.h"
#include "marble/math/ExactExpr.h"

namespace marble::construct {

using Gate2 = std::array<std::array<math::XId, 2>, 2>;

class MonomialGates {
public:
  explicit MonomialGates(math::ExactExprs &x) : x_(x) {}

  [[nodiscard]] Gate2 matrix(circuit::Mono g) const;
  [[nodiscard]] Gate2 product(const Gate2 &a, const Gate2 &b) const; // a·b
  // s·G for a gate G, s ≠ 0, every entry decided; none where m is no such matrix
  [[nodiscard]] std::optional<std::pair<math::XId, circuit::Mono>> classify(const Gate2 &m) const;
  // The gates replaced by their product `m` (its scalar into `coef`), as one gate or X and a diagonal in either order,
  // with no phase wherever such a form has none (a phase costs the word a gate); a single gate is kept as it is.
  // Taken once a piece's gates are all there, so that its phase is its product's, not that of a prefix.
  void normalize(const Gate2 &m, std::vector<circuit::Mono> &gates, math::XId &coef) const;

private:
  [[nodiscard]] math::XId n(std::int64_t v) const { return x_.number(math::Rational(v)); }

  math::ExactExprs &x_;
};

} // namespace marble::construct
