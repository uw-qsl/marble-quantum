#pragma once

// The matrices Z that assemble to zero (ZeroSummand.h): an exact basis of the kernel of the groups' constraints.
// Internal to math/lib.

#include <cstddef>
#include <expected>
#include <utility>
#include <vector>

#include "Metered.h"
#include "marble/math/Error.h"
#include "marble/math/Rational.h"

namespace marble::math::detail {

using RationalMatrix = std::vector<std::vector<Rational>>;

// "Assembles to zero": each group a set of entries (row, col) whose sum must be 0 (ZeroSummandProblem's).
using Groups = std::vector<std::vector<std::pair<std::size_t, std::size_t>>>;

// A basis of the n × n matrices (symmetric ones where `symmetric`) each of whose groups has entries summing to 0;
// empty where the constraints leave only Z = 0. The constraints' matrix (a row a group, a column a free entry: the
// upper triangle where symmetric, all n² else) is integer, so its kernel is FLINT's `fmpz_mat_nullspace`, exact.
// Its work, the matrices' entries built among it, is charged to `meter` before any of them is made. The groups'
// entries must be within n × n.
std::expected<std::vector<RationalMatrix>, Error> zero_kernel(Meter &meter, std::size_t n, const Groups &groups,
                                                              bool symmetric);

} // namespace marble::math::detail
