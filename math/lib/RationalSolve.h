#pragma once

// A linear system over Q solved exactly (Gauss–Jordan elimination), by which the sector pinch places what a pinch
// forces (ZeroSectors.cpp). Internal to math/lib.

#include <expected>
#include <optional>
#include <vector>

#include "Metered.h"
#include "marble/math/Error.h"
#include "marble/math/Rational.h"

namespace marble::math::detail {

// Every solution of a·x = b: `particular` plus any combination of `nullspace`, a basis of a's nullspace.
struct Solutions {
  std::vector<Rational> particular;
  std::vector<std::vector<Rational>> nullspace;
};

// a is rows × cols (every row of `cols` entries; rows may be 0), b one entry per row; nullopt where the system has no
// solution. The elimination's work, rows·cols·min(rows, cols) operations at the entries' size, is charged to `meter`
// first.
std::expected<std::optional<Solutions>, Error> solve_rational(Meter &meter, std::vector<std::vector<Rational>> a,
                                                              std::vector<Rational> b, std::size_t cols);

// The x (`cols` entries) of the least ‖q·x + c‖, any where several reach it: q·x's normal equations, qᵀq·x = −qᵀc,
// solved as above.
std::expected<std::vector<Rational>, Error> least_squares(Meter &meter, const std::vector<std::vector<Rational>> &q,
                                                          const std::vector<Rational> &c, std::size_t cols);

} // namespace marble::math::detail
