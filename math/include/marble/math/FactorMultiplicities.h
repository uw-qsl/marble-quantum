#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

#include "marble/math/Error.h"
#include "marble/math/Ids.h"
#include "marble/math/Integer.h"

namespace marble::math {

class Context;
class Formulas;

// Each distinct operand of a product and the number of times it occurs, in order of first occurrence.
// Both index and real interval arithmetic use these powers to keep repeated factors dependent.
std::vector<std::pair<ExprId, std::uint32_t>> factor_multiplicities(std::span<const ExprId> factors);

// A factor of a product as written: `written`, which is base^count for a power to a positive integer literal and else
// the base itself (count 1), reached by `up` paths from the product through its operands and numerators, and by `down`
// through divisors.
struct WrittenFactor {
  ExprId written;
  ExprId base;
  Integer count;
  Integer up;
  Integer down;
};

// e's written factors through its products (*), negations (their operand) and quotients (s / t: s's factors, and t's
// on the divisors' side, under s / 0 = 0; a divisor's divisor is on the product's side, 1 / (1 / x) being x), in the
// order first met. The paths are counted over the graph, each node read once (the weighted traversal of as_powers'
// factors, FormulaPowers.cpp), so a factor shared d levels deep is reached 2^d times without 2^d visits. Each node and
// edge read is charged to ctx's meter as an operation.
std::expected<std::vector<WrittenFactor>, Error> written_factors(const Context &ctx, const Formulas &formulas,
                                                                 ExprId e);

} // namespace marble::math
