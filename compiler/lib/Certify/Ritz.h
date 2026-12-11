#pragma once

// The Ritz bound over a few witnesses, in closed form:
// for vectors x₁ … x_k with Gram matrix G and B_ab = x_aᴴ·M·x_b, all polynomials in the parameters,
// σ₁(M) ≥ σ₁(G^(−1/2)·B·G^(−1/2)) = √λ, λ the largest root of χ(λ) = det(Bᵀ·adj(G)·B − λ·det(G)·G), which has real
// roots (G positive definite) and is of degree k. For k ≤ 3 the root is explicit (the quotient, the quadratic formula,
// Viète's trigonometric form of the cubic), so the bound is an expression in the parameters.

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "Certify/Failures.h"
#include "Certify/Thresholds.h"
#include "marble/math/ExactExpr.h"

namespace marble::certify {

struct RitzBound {
  math::XId value;
  // From where the Ritz bound is a bound: the Gram matrix positive definite (full column rank), and
  // for k = 3 the cubic's roots distinct (b² > 3ac, so that Viète's form divides by a nonzero).
  Thresholds from;
  std::vector<math::PolyId> characteristicPolynomial;
};

enum class RitzRank : std::uint8_t { unrestricted, atMostOne };

// The bound for k = 1, 2 or 3 witnesses (G and B are k × k); none for another k, where a product is refused, or where
// the decider does not settle those signs for one parameter.
std::optional<RitzBound> ritz(math::ExactExprs &x, Failures &failures,
                              const std::vector<std::vector<math::PolyId>> &gram,
                              const std::vector<std::vector<math::PolyId>> &b, RitzRank rank = RitzRank::unrestricted);

} // namespace marble::certify
