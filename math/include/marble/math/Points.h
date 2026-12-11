#pragma once

// Points of the witness box where a caller's condition holds: the one search the decider's witnesses and the
// compiler's obligations both use. The box is each parameter at {k_p, ..., k_p + 4} and each variable at {0, ..., 4}
// below its extent at the point's parameters, in the lexicographic order of the names; a caller may add values for the
// variables (the literals a formula writes) and fix the values of some symbols; each variable also takes the last two
// values of its extent at the point (WitnessBox.h). Every evaluation is charged to the Context's meter, and a refusal
// there refuses the search. The box is searched only while its points times the polynomials' terms are at most 2^20,
// a fixed cap so that whether the search runs does not depend on the budget: past it `searched` is false and nothing
// was tried. Where the evaluator has no value for a polynomial at a point, a caller's exact value (PointOptions::exact)
// is used, else the point says nothing.

#include <cstdint>
#include <expected>
#include <optional>
#include <span>

#include "marble/math/Assignment.h"
#include "marble/math/Context.h"
#include "marble/math/Error.h"
#include "marble/math/Formula.h"
#include "marble/math/FunctionRef.h"
#include "marble/math/Integer.h"
#include "marble/math/Sign.h"

namespace marble::math {

// A missing rational polynomial value at a point: its exact rational value where known, nullopt where no such
// value is known, or the error that prevented the reading. The call is charged to the point.
using ExactValue = FunctionRef<std::expected<std::optional<Rational>, Error>(std::size_t index, const Assignment &at)>;

// Test a point that has operands without a rational reading. Each entry is the rational value already computed
// there, or nullopt for a value the caller must read. True witnesses, false rejects this point, and nullopt says it
// could not be decided. The same probe pays for this test and the evaluation.
using ExactPointTest = FunctionRef<std::expected<std::optional<bool>, Error>(std::span<const std::optional<Rational>>,
                                                                             const Assignment &)>;

struct PointOptions {
  std::span<const Integer> extra = {};
  const Assignment *fixed = nullptr;
  ExactValue exact = {};
  std::span<const bool> valued = {}; // polynomials the caller can read at a point, where the evaluator cannot
  ExactPointTest exactTest = {};
};

struct PointSearch {
  std::optional<Assignment> point; // the first point `accept` took
  bool searched = true;            // false: the box was past the cap, and nothing was tried
  bool abandoned = false;   // an extent could not be evaluated at a point of the parameters: the rest was not tried
  bool unevaluable = false; // an atom has no value (a const's, an irrational factor): no point says anything
};

// The first point, in the box's order, where `accept` holds of the polynomials' values there (a table's entry outside
// its shape is 0).
using PointTest = FunctionRef<bool(std::span<const Rational> values)>;
std::expected<PointSearch, Error> find_point(Context &ctx, std::span<const PolyId> polys, const Scope &scope,
                                             const PointOptions &options, PointTest accept);

} // namespace marble::math
