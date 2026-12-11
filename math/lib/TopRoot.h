#pragma once

// The largest root of the characteristic polynomial of a symmetric matrix of rationals (or one similar to a symmetric
// one), the core of Spectral.h's squared_norm and largest_eigenvalue. Internal to math/lib.

#include <expected>
#include <optional>
#include <span>
#include <vector>

#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Spectral.h"

namespace marble::math::detail {

// The largest root λ of the characteristic polynomial of `g`, symmetric or similar to a symmetric matrix, so that all
// its roots are real and, for the callers' matrices, at least 0: exactly in Q(√delta) where its irreducible factor has
// degree at most 2, and, when the factor has a larger degree or `bound_always`, a rational `sqrt_bound` A ≥ √λ with
// A < √λ·(1 + 2^−τ) (τ the budget's tau), checked by balls; √λ itself where λ is a rational square (0 where λ is 0).
// error.misuse where λ is negative; error.domain (undecided) where no ball at kEnclosureBits separates λ from the other
// factors' roots. `characteristic_ops` limb operations (Cost.h) are charged first, for the characteristic polynomial
// and its factoring, whose cost the caller knows; the balls' work after, all to ctx's meter.
struct TopRoot {
  Integer delta{1};
  std::optional<Quadratic> exact;
  std::optional<Rational> sqrt_bound;
};
std::expected<TopRoot, Error> top_root(const Context &ctx, const std::vector<std::vector<Rational>> &g,
                                       bool bound_always, SaturatingCount characteristic_ops);

// The same question for a block diagonal matrix, without multiplying the blocks' characteristic polynomials.
std::expected<TopRoot, Error> top_root(const Context &ctx, std::span<const std::vector<std::vector<Rational>>> blocks,
                                       bool bound_always, SaturatingCount characteristic_ops);

// The limbs of the largest entry of m: the work of its arithmetic grows with their square (Cost.h).
std::uint64_t limbs(const std::vector<std::vector<Rational>> &m);

} // namespace marble::math::detail
