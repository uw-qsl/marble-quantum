// The integer operations of numbers in the exact denotation (ExactEval.h): an operand that is not an index formula is
// a closed value, read by its floor, floor(Re x), by its real part (an order), or by whether it is an integer (a
// subscript). Each is decided exactly by ExactExprs and refused where it is not, never guessed.

#include <format>

#include "ExactEvalRequests.h"
#include "FormulaArena.h"
#include "Metered.h"
#include "marble/math/Denotation.h"
#include "marble/math/ExactEval.h"
#include "marble/math/ExactValueQueries.h"

namespace marble::math {
namespace {

std::unexpected<Error> undecided(std::string message) {
  return refuse_undecided("math.undecided-number", std::move(message));
}

} // namespace

const std::optional<Error> &expression_refusal(const ExactExprs &expressions) {
  return detail::meter_of(expressions.context()).refusal();
}

// Re v as a real expression, by v's parts (a complex form of a real value too: (im sqrt(6) / 2)^2 is -3/2 by them),
// which the decider settles; v itself where it has none and is decided real.
std::expected<XId, Error> real_part(ExactExprs &expressions, XId v) {
  if (const std::optional<std::pair<XId, XId>> parts = expressions.parts(v); parts.has_value()) {
    return parts->first;
  }
  if (expressions.is_real(v) == Truth::yes) {
    return v;
  }
  return undecided(std::format("the real part of {} is not decided", expressions.text(v)));
}

std::expected<Integer, Error> floor_of_real(ExactExprs &expressions, XId x, Powers powers) {
  MARBLE_TRY(real, real_part(expressions, x));
  const std::optional<Integer> out = expressions.floor_of(real);
  if (const auto limit =
          out ? std::nullopt
              : expressions.open_power_limit(real, powers)) { // an integer past the bits budget: a value past it
    return over_resource("math.floor-open", knobName(Knob::number_bits), std::nullopt,
                         expressions.context().budget().number_bits,
                         "the floor of a power past the bits budget, kept as an expression", std::nullopt, limit);
  }
  if (!out.has_value()) {
    return undecided(std::format("the floor of {} is not decided", expressions.text(x)));
  }
  return *out;
}

std::expected<std::optional<Integer>, Error> as_integer(ExactExprs &expressions, XId value, Powers powers) {
  MARBLE_TRY(k, floor_of_real(expressions, value, powers));
  const Truth whole = expressions.equals(value, expressions.number(Rational(k)));
  if (whole == Truth::unknown) {
    return undecided(std::format("whether {} is an integer is not decided", expressions.text(value)));
  }
  return whole == Truth::yes ? std::optional(k) : std::nullopt;
}

Denoter::Step<Integer> Denoter::dividedStep(ExprId a, ExprId m, Frame &frame) {
  MARBLE_CO_TRY(x, (co_await scalar(a, frame)));
  MARBLE_CO_TRY(y, (co_await scalar(m, frame)));
  co_return floor_of_real(exprs_, exprs_.quotient(x, y), powers_); // a / 0 = 0, so a div 0 = 0
}

Denoter::Step<std::optional<IndexValue>> Denoter::subscriptsStep(std::span<const ExprId> args, Frame &frame) {
  IndexValue items;
  for (const ExprId a : args) {
    if (sort(exprs_.formulas(), a) != Sort::scalar) {
      MARBLE_CO_TRY(value, (co_await index(a, frame)));
      items.insert(items.end(), value.begin(), value.end());
      continue;
    }
    MARBLE_CO_TRY(x, (co_await scalar(a, frame)));
    MARBLE_CO_TRY(k, as_integer(exprs_, x, powers_));
    if (!k) {
      co_return std::nullopt;
    }
    items.push_back(*k);
  }
  co_return items;
}

Denoter::Step<XId> Denoter::remainderStep(ExprId a, ExprId m, Frame &frame) {
  // Charge the operation's expression bookkeeping even when every resulting node is already interned.
  MARBLE_CO_RETURN_IF_ERROR(exprs_.context().spend_ops(SaturatingCount(detail::kSumTermOps), "a scalar remainder"));
  MARBLE_CO_TRY(x, (co_await scalar(a, frame)));
  MARBLE_CO_TRY(y, (co_await scalar(m, frame)));
  // an integer past the bits budget modulo a number: its residue by its form, its quotient never built (4^N mod 3)
  if (const std::optional<Rational> modulus = exprs_.rational(y);
      modulus && modulus->is_integer() && modulus->sign() > 0 && !exprs_.rational(x)) {
    if (const std::optional<Integer> r = exprs_.residue(x, modulus->numerator())) {
      co_return exprs_.number(Rational(*r));
    }
  }
  // floor(Re(x / y)) of the values in hand (a / 0 = 0): each operand is read once, so a nesting of mods costs its
  // depth, not 2^depth.
  MARBLE_CO_TRY(q, floor_of_real(exprs_, exprs_.quotient(x, y), powers_));
  co_return exprs_.sub(x, exprs_.mul(y, exprs_.number(Rational(q))));
}

Denoter::Step<bool> Denoter::comparedStep(FormulaOp op, ExprId a, ExprId b, Frame &frame) {
  MARBLE_CO_TRY(x, (co_await scalar(a, frame)));
  MARBLE_CO_TRY(y, (co_await scalar(b, frame)));
  if (op == FormulaOp::eq || op == FormulaOp::ne) {
    const Truth equal = exprs_.equals(x, y);
    if (equal == Truth::unknown) {
      co_return undecided(std::format("whether {} = {} is not decided", exprs_.text(x), exprs_.text(y)));
    }
    co_return (equal == Truth::yes) == (op == FormulaOp::eq);
  }
  MARBLE_CO_TRY(rx, real_part(exprs_, x)); // an order is of the real parts
  MARBLE_CO_TRY(ry, real_part(exprs_, y));
  const bool swapped = op == FormulaOp::gt || op == FormulaOp::le; // a > b is b < a, a <= b is not b < a
  const Truth below = swapped ? exprs_.less(ry, rx) : exprs_.less(rx, ry);
  if (below == Truth::unknown) {
    co_return undecided(std::format("the order of {} and {} is not decided", exprs_.text(x), exprs_.text(y)));
  }
  const bool holds = below == Truth::yes;
  co_return op == FormulaOp::lt || op == FormulaOp::gt ? holds : !holds;
}

} // namespace marble::math
