#pragma once

// Polynomials of one variable with rational coefficients, the lowest degree first: their product, and their sum over
// a range of integers, each by FLINT's product of integer polynomials over one denominator. Each function's cost is
// charged before its work (Cost.h).

#include <expected>
#include <span>
#include <vector>

#include "Metered.h"
#include "marble/math/Integer.h"
#include "marble/math/Rational.h"

namespace marble::math::detail {

// a·b, of a.size() + b.size() − 1 coefficients (none where either has none).
std::expected<std::vector<Rational>, Error> polynomial_product(std::span<const Rational> a, std::span<const Rational> b,
                                                               Meter &meter);

// Σ_{lower ≤ x < upper} p(x) for integers lower ≤ upper. With F(X) = Σ_{0 ≤ x < X} p(x), a polynomial, it is
// F(upper) − F(lower); F's coefficient of X^k is (1/k!)·Σ_i (p[k − 1 + i]·(k − 1 + i)!)·(B_i / i!) (Faulhaber's sums
// with B_1 = −1/2, their factorials taken apart), so all of them are one product of two polynomials. A row of
// Faulhaber's coefficients for each degree (OpenPoly.h's power_sum) is Θ(degree²) products of large numbers.
std::expected<Rational, Error> polynomial_sum(std::span<const Rational> p, const Integer &lower, const Integer &upper,
                                              Meter &meter);
// Its price in operations (Cost.h) beside its Bernoulli numbers', from sizes alone: p of `terms` coefficients whose
// numerators have at most `numerator` bits and whose denominators have `denominators` bits together, the larger end
// of `end` bits. What polynomial_sum charges, and what a caller weighs the sum by before p is made.
SaturatingCount polynomial_sum_ops(std::uint64_t terms, std::uint64_t numerator, std::uint64_t denominators,
                                   std::uint64_t end);
// The bits of that sum's numerator, at most: what its number takes, known before it is computed.
SaturatingCount polynomial_sum_bits(std::span<const Rational> p, const Integer &lower, const Integer &upper);

} // namespace marble::math::detail
