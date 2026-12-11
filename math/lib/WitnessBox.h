#pragma once

// The box of the witness search, one definition shared by the decider's search (Witness.cpp) and find_point
// (Points.cpp): its dimensions, its cap, and the walk over its points. Internal to math/lib.
//
// A parameter takes {k_p, ..., k_p + 4}; a variable takes {0, ..., 4} and the values a caller adds, below its extent at
// the point's parameters, and where the caller asks the last two values of that extent (n - 2 and n - 1): the top end
// is a written literal of the extent, with its neighbours as every literal has, so that an index that must reach the
// end of its range to cross a bound (`1 / (i - 2 N - 3)` on Range (2 N + 4)) is found at a small N and not only at a
// large one. The box is searched only while its points times the polynomials' terms are at most kMaxWitnessTerms.

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <vector>

#include "LocalForm.h"
#include "marble/math/Assignment.h"
#include "marble/math/FunctionRef.h"

namespace marble::math::detail {

// The witness search runs when its points times e's terms are at most this many: part of the decider's definition, so
// whether it runs does not depend on the budget. The value is a judgment call, sized for five parameters of 300 terms
// (5^5 · 300 ≈ 2^20).
inline constexpr std::uint64_t kMaxWitnessTerms = std::uint64_t{1} << 20U;
// The witness box's width: {k_p, ..., k_p + 4}.
inline constexpr std::int64_t kWitnessWidth = 5;

struct Box {
  LocalVariables variables;                     // the parameters, then the variables
  std::vector<std::vector<Integer>> parameters; // each parameter's values: one where the caller fixed it
  std::vector<std::optional<Integer>> pinned;   // each variable's fixed value
  std::vector<Integer> tried;                   // the values every variable takes below its extent, ascending
  bool ends = false;                            // and the last two values of its extent
  bool searched = true;                         // false: past the cap, nothing is to be tried
};

// The box of `variables` for polynomials of `terms` terms in all. `extra` are values for every variable, `fixed` gives
// symbols a value, `ends` adds each extent's last two values.
Box make_box(const Context &ctx, LocalVariables variables, std::uint64_t terms, std::span<const Integer> extra,
             const Assignment *fixed, bool ends);

// The point whose parameters and variables have the values (in variables.params order).
Assignment witness_at(const LocalVariables &variables, const std::vector<Integer> &values);

// A lookup's value at `at`, from the table the Context declares.
std::expected<Rational, Error> declared_lookup(const Context &ctx, const Assignment &at, Meter &meter,
                                               std::string_view name, std::span<const Integer> index);

// Calls visit at each point of the box, parameters outermost, in the lexicographic order of their names, then the
// variables, each below its extent. `stopped` once visit says so; `abandoned` where an extent cannot be evaluated at a
// point of the parameters (nothing past it was tried).
enum class Walk : std::uint8_t { done, stopped, abandoned };
std::expected<Walk, Error> walk_points(const Context &ctx, const Box &box, const Scope &scope, Meter &meter,
                                       FunctionRef<std::expected<bool, Error>(const Assignment &)> visit);

} // namespace marble::math::detail
