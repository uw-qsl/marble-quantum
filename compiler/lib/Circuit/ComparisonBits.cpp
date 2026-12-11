#include "ComparisonBits.h"

namespace marble::circuit {
namespace {

using math::Rational;
using math::XId;

template <class Value, class Difference, class Subtract>
ComparisonBits<Value> readBits(Value width, Value first, Value ones, Value one, Difference &&difference,
                               Subtract &&subtract) {
  const auto used = difference(width, first);
  return {.first = first, .combinations = subtract(used, one), .invertedCombinations = subtract(used, ones)};
}

} // namespace

std::optional<ComparisonBits<std::uint64_t>> comparisonBits(std::uint64_t width, const math::Integer &threshold) {
  if (threshold.sign() <= 0 || threshold.bits() > width) {
    return std::nullopt;
  }
  const auto difference = [](std::uint64_t left, std::uint64_t right) { return left - right; };
  return readBits(width, math::trailing_zeros(threshold), math::popcount(threshold), std::uint64_t{1}, difference,
                  difference);
}

ComparisonBits<XId> comparisonBits(math::ExactExprs &exact, XId width, XId threshold) {
  const auto zero = exact.number(Rational(0));
  const auto one = exact.number(Rational(1));
  return readBits(
      width, exact.tz(threshold), exact.popcount(threshold), one,
      [&](XId left, XId right) { return exact.sub(left, right); },
      [&](XId left, XId right) { return exact.max(zero, exact.sub(left, right)); });
}

bool hasPadding(const math::Integer &extent) { return math::popcount(extent) > 1; }

XId hasPadding(math::ExactExprs &exact, XId extent) {
  return exact.positive(exact.sub(exact.popcount(extent), exact.number(Rational(1))));
}

} // namespace marble::circuit
