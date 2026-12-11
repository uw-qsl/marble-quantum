#include "marble/math/RepeatedPhase.h"

#include <algorithm>

#include "llvm/ADT/SmallVector.h"

namespace marble::math {
namespace {

bool integerFactor(const ExactExprs &exact, XId value) {
  const auto &node = exact.node(value);
  if (node.op == XOp::size) {
    return exact.context().sort(PolyId(node.leaf)) == Sort::index;
  }
  return node.op == XOp::number && node.number.is_integer();
}

bool integerProduct(const ExactExprs &exact, XId value) {
  const auto &node = exact.node(value);
  return node.op == XOp::mul ? std::ranges::all_of(node.args, [&](XId factor) { return integerFactor(exact, factor); })
                             : integerFactor(exact, value);
}

// For any integer k, k·arg(exp(z)) and k·Im(z) differ by an integer number of turns.
XId unwrapIntegerMultiple(ExactExprs &exact, XId angle) {
  const auto &node = exact.node(angle);
  const auto factors = node.op == XOp::mul ? std::span<const XId>(node.args) : std::span<const XId>(&angle, 1);
  XId exponent;
  llvm::SmallVector<XId, 4> integers;
  for (const auto factor : factors) {
    const auto &term = exact.node(factor);
    if (integerFactor(exact, factor)) {
      integers.push_back(factor);
    } else if (exponent == XId{} && term.op == XOp::arg && exact.node(term.args.front()).op == XOp::exp) {
      exponent = exact.node(term.args.front()).args.front();
    } else {
      return angle;
    }
  }
  if (exponent != XId{}) {
    if (const auto parts = exact.parts(exponent)) {
      integers.push_back(parts->second);
      return exact.mul(integers);
    }
  }
  return angle;
}

std::optional<XId> rationalTurnPresence(ExactExprs &exact, XId angle) {
  const auto twoPi = exact.mul(exact.number(Rational(2)), exact.pi());
  const auto turns = exact.quotient(unwrapIntegerMultiple(exact, angle), twoPi);
  if (const auto value = exact.rational(turns)) {
    return exact.number(Rational(!value->is_integer()));
  }
  const auto &node = exact.node(turns);
  const auto factors = node.op == XOp::mul ? std::span<const XId>(node.args) : std::span<const XId>(&turns, 1);
  llvm::SmallVector<XId, 4> numerator;
  XId denominator;
  for (const auto factor : factors) {
    const auto &term = exact.node(factor);
    if (integerFactor(exact, factor)) {
      numerator.push_back(factor);
    } else if (denominator == XId{} && term.op == XOp::quotient && integerProduct(exact, term.args.front()) &&
               integerProduct(exact, term.args.back())) {
      numerator.push_back(term.args.front());
      denominator = term.args.back();
    } else {
      return std::nullopt;
    }
  }
  if (denominator == XId{}) {
    return exact.number(Rational(0));
  }
  const auto residue = exact.mod(exact.mul(numerator), denominator);
  // Division by zero denotes zero. For either nonzero sign the whole-turn test is exact divisibility.
  return exact.mul(exact.positive(exact.abs(denominator)), exact.positive(exact.abs(residue)));
}

} // namespace

std::optional<XId> phase_is_nonidentity(ExactExprs &exact, XId angle) {
  if (!exact.closed(angle)) {
    return rationalTurnPresence(exact, angle);
  }
  const auto classification = exact.rotation(angle);
  if (const auto &multiple = classification.pi_multiple) {
    const auto turns = divide(*multiple, Rational(2));
    return exact.number(Rational(!turns->is_integer()));
  }
  // A proved angle off the π/4 grid is also off the whole-turn grid.
  if (classification.decided && classification.rotation == Rotation::r) {
    return exact.number(Rational(1));
  }
  return std::nullopt;
}

RepeatedPhase repeat_phase(ExactExprs &exact, XId angle, XId copies) {
  if (const auto multiple = exact.multiple_of_pi(angle)) {
    const auto denominator = exact.number(Rational(multiple->denominator()));
    const auto numerator = exact.number(Rational(multiple->numerator()));
    const auto period = exact.mul(exact.number(Rational(2)), denominator);
    const auto reducedNumerator = exact.mod(numerator, period);
    const auto reducedCopies = exact.mod(copies, period);
    const auto residue = exact.mod(exact.mul(reducedNumerator, reducedCopies), period);
    return {.angle = exact.mul(exact.pi(), exact.quotient(residue, denominator)), .present = exact.positive(residue)};
  }
  const auto total = exact.mul(copies, angle);
  return {.angle = total, .present = phase_is_nonidentity(exact, total)};
}

} // namespace marble::math
