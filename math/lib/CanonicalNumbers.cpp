// The integer operations of numbers, and powers with number exponents (Canonicalizer.h): a div m is floor(Re(a / m)),
// a lookup at a number is the entry where the number is an integer and 0 elsewhere, and s^x for a non-integer x is the
// principal power (the bitwise operations, the shifts and parity take their operands' floors, which their formulas
// write: Formulas.cpp).
// A fraction over a constant, X / L with X an integer (over_constant), is handled by the integers' operations:
// floor(X / L) is X div L, and X / L is an integer exactly where L divides X. A number that is no such fraction (a
// const, a root, a number power) goes through the atom floor(x) (floor_within). Each of these agrees with the integers'
// operation where its operands are integers, so a program over integer operands gets the integers' forms.

#include <array>
#include <format>
#include <limits>

#include "Canonicalizer.h"
#include "Metered.h"
#include "Predicates.h"

namespace marble::math::detail {

Canonicalizer::Step<PolyId> Canonicalizer::divided(PolyId a, PolyId m) {
  if (ctx_.sort(a) == Sort::index && ctx_.sort(m) == Sort::index) {
    const std::array parts = {a, m};
    co_return opaque(OpaqueOp::div, parts);
  }
  MARBLE_CO_TRY(x, over_constant(ctx_, a, meter_));
  MARBLE_CO_TRY(y, over_constant(ctx_, m, meter_));
  if (x.has_value() && y.has_value()) { // (A / L) / (M / K) = A K / (M L) for L, K >= 1: one floor; M = 0 where m = 0
    MARBLE_CO_TRY(numerator, scale(ctx_, x->numerator, Rational(y->denominator), &meter_));
    MARBLE_CO_TRY(denominator, scale(ctx_, y->numerator, Rational(x->denominator), &meter_));
    const std::array parts = {numerator, denominator};
    co_return opaque(OpaqueOp::div, parts);
  }
  // a / 0 = 0, whose floor is a div 0 = 0
  MARBLE_CO_TRY(q, (co_await visit(&Canonicalizer::quotient, this, a, m)));
  co_return floor_within(ctx_, q, meter_);
}

// A lookup at numbers is the entry at their floors times [x - floor(Re x) = 0] for each number x, which is 1 exactly
// where x is an integer: a real x is below its next integer, and a complex one is never an integer.
std::expected<PolyId, Error> Canonicalizer::subscripted(OpaqueOp op, std::span<const PolyId> args,
                                                        std::string_view table) {
  if (std::ranges::all_of(args, [&](PolyId a) { return ctx_.sort(a) == Sort::index; })) {
    return opaque(op, args, table);
  }
  PolyId tests = ctx_.constant(Rational(1));
  std::vector<PolyId> at;
  at.reserve(args.size());
  for (const PolyId arg : args) {
    if (ctx_.sort(arg) == Sort::index) {
      at.push_back(arg);
      continue;
    }
    MARBLE_TRY(floor, floor_within(ctx_, arg, meter_));
    MARBLE_TRY(rest, difference(arg, floor));
    MARBLE_TRY(test, zero_bracket(rest));
    MARBLE_ASSIGN_OR_RETURN(tests, product(tests, test));
    at.push_back(floor);
  }
  MARBLE_TRY(entry, opaque(op, at, table));
  return product(tests, entry);
}

// s^(p/q) for q >= 2 is (s^(1/q))^p, as exp((p/q) log s) = exp((1/q) log s)^p, with s^(1/2) the root sqrt(s), so
// x^0.5 and sqrt(x) are one form; 0 at s = 0 for p > 0 (sqrt(0) = 0), and for p < 0 by 1/0 = 0. A non-constant
// exponent stays the atom spow.
std::expected<PolyId, Error> Canonicalizer::principal_power(PolyId s, PolyId x) {
  const std::optional<Rational> t = ctx_.constant_value(x);
  if (!t.has_value()) {
    MARBLE_TRY(base, scalar_within(ctx_, s, &meter_));
    const std::array parts = {base, x};
    return opaque(OpaqueOp::spow, parts);
  }
  PolyId root;
  if (t->denominator() == Integer(2)) {
    MARBLE_ASSIGN_OR_RETURN(root, transcendental(OpaqueOp::sqrt, s));
  } else {
    MARBLE_TRY(unit, Rational::fraction(Integer(1), t->denominator()));
    const std::array parts = {s, ctx_.constant(unit, Sort::scalar)};
    MARBLE_ASSIGN_OR_RETURN(root, opaque(OpaqueOp::spow, parts));
  }
  const std::optional<std::uint64_t> magnitude =
      abs(t->numerator()).as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
  if (!magnitude.has_value() || *magnitude > kMaxExponent) {
    return meter_.over("math.exponent", "exponent", magnitude, kMaxExponent,
                       std::format("the exponent {} is too large", t->text()));
  }
  PolyId b = root;
  if (t->sign() < 0) {
    MARBLE_ASSIGN_OR_RETURN(b, inverse(root));
  }
  MARBLE_TRY(out, pow_within(ctx_, b, static_cast<std::uint32_t>(*magnitude), meter_));
  return reduce(out);
}

} // namespace marble::math::detail
