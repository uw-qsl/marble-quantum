#include "marble/math/ExactValueQueries.h"

#include <array>
#include <format>
#include <limits>

#include "Cost.h"
#include "ExactDecider.h"
#include "Lexer.h"

namespace marble::math {
namespace {

// Inside the display decision's meter scope. RoundedDecimal owns all decimal rounding.
std::expected<std::string, Error> rounded(ExactExprs &expressions, XId value, int digits) {
  const auto decimal = expressions.rounded_decimal(value, digits);
  if (const auto &failure = expression_refusal(expressions)) {
    return std::unexpected(*failure);
  }
  if (!decimal) {
    return refuse_undecided("math.undecided-number", "the requested decimal digits could not be certified");
  }
  return decimal->text();
}

// A power can stay open even when a quotient of powers is small. Reconstruct a candidate from its modular
// image, then prove equality. Only pow_open's working precision is used, regardless of the exponent.
std::expected<std::string, Error> open_rational(ExactExprs &expressions, XId value, const ExactExprs::TwoAdic &residue,
                                                std::uint64_t width) {
  const auto shift = abs(residue.valuation).as_natural_at_most(width);
  if (shift) {
    MARBLE_RETURN_IF_ERROR(expressions.context().spend_ops(detail::gcd_ops(detail::limbs(width), detail::limbs(width)),
                                                           "rational reconstruction for display"));
    Rational candidate;
    if (fmpq_reconstruct_fmpz(candidate.raw(), residue.unit.raw(), power2(width).raw()) != 0) {
      (residue.valuation.sign() < 0 ? fmpq_div_2exp : fmpq_mul_2exp)(candidate.raw(), candidate.raw(), *shift);
      const XId number = expressions.number(candidate);
      // Both values are nonzero. Equal principal logarithms prove equality without expanding a power:
      // log(b^(n+k) / b^n) already collects as k*log(b) in the expression arena.
      if ((!candidate.is_zero() && expressions.log(value) == expressions.log(number)) ||
          expressions.equals(value, number) == Truth::yes) {
        return exact_shared_text(expressions, number);
      }
    }
  }
  return refuse_undecided("math.undecided-number", "a rational part is held as an open expression");
}

std::expected<DisplayedValue, Error> component(ExactExprs &expressions, XId value, std::optional<int> digits) {
  if (expressions.rational(value)) {
    std::string text;
    MARBLE_ASSIGN_OR_RETURN(text, exact_shared_text(expressions, value));
    return DisplayedValue{.text = std::move(text)};
  }
  const auto width = std::min<std::uint64_t>(kEnclosureBits.back(), expressions.context().budget().number_bits);
  if (width > 0 && expressions.open_power_limit(value, Powers::open).has_value()) {
    if (const auto residue = expressions.two_adic(value, width)) {
      std::string text;
      MARBLE_ASSIGN_OR_RETURN(text, open_rational(expressions, value, *residue, width));
      return DisplayedValue{.text = std::move(text)};
    }
  }
  if (!digits) {
    return refuse_undecided("math.undecided-number", "the requested precision is outside the decimal reader's range");
  }
  std::string text;
  MARBLE_ASSIGN_OR_RETURN(text, rounded(expressions, value, *digits));
  const bool roundedPart = text != "0"; // a zero at significant-digit precision has been proved exactly
  return DisplayedValue{.text = std::move(text), .rounded = roundedPart};
}

std::expected<DisplayedValue, Error> display_parts(ExactExprs &expressions, XId value, std::optional<int> digits) {
  if (expressions.rational(value)) {
    return component(expressions, value, digits);
  }
  const auto parts = expressions.parts(value);
  if (!parts) {
    return refuse_undecided("math.undecided-number", "the real and imaginary parts could not be separated");
  }
  DisplayedValue real;
  MARBLE_ASSIGN_OR_RETURN(real, component(expressions, parts->first, digits));
  MARBLE_TRY(imaginary, component(expressions, parts->second, digits));
  if (imaginary.text == "0") {
    return real;
  }
  if (real.text == "0") {
    return DisplayedValue{.text = imaginary.text + "*im", .rounded = imaginary.rounded};
  }
  const std::string signedPart =
      imaginary.text.starts_with('-') ? " - " + imaginary.text.substr(1) : " + " + imaginary.text;
  return DisplayedValue{.text = real.text + signedPart + "*im", .rounded = real.rounded || imaginary.rounded};
}

} // namespace

std::expected<std::string, Error> certified_decimal(ExactExprs &expressions, XId value, int digits) {
  const MeterScope scope(expressions.context(), ScopeKind::decision, expressions.context().budget().decision_steps);
  return rounded(expressions, value, digits);
}

std::expected<DisplayedValue, Error> display_value(ExactExprs &expressions, XId value, std::optional<int> digits) {
  std::optional<Error> reason;
  {
    const MeterScope scope(expressions.context(), ScopeKind::decision, expressions.context().budget().decision_steps);
    auto display = display_parts(expressions, value, digits);
    if (scope.refusal()) {
      reason = scope.refusal();
    } else if (!display) {
      reason = std::move(display.error());
    } else {
      return display;
    }
  }
  if (implementation_fault(reason->code)) {
    return std::unexpected(*std::move(reason));
  }
  std::string text;
  MARBLE_ASSIGN_OR_RETURN(text, exact_shared_text(expressions, value));
  return DisplayedValue{.text = std::move(text), .fallback = std::move(reason)};
}

std::expected<std::string, Error> exact_shared_text(const ExactExprs &expressions, XId value) {
  const auto text = expressions.shared_text(std::array{value});
  std::string out = text.roots.front();
  if (out.starts_with(detail::kUnprinted)) { // the shared text, which a budget of its size prints
    return over_resource("math.text", knobName(Knob::text_size), text.size, expressions.context().budget().text_size,
                         out);
  }
  for (const auto &[name, definition] : text.definitions) {
    out += std::format(" ({} = {})", name, definition);
  }
  return out;
}

std::string readable_text(const ExactExprs &expressions, XId value) {
  ExactExprs::SharedText shared = expressions.shared_text(std::array{value});
  // the tree counted only as far as it takes to pass the shared spelling
  const std::uint64_t graph = shared.size.atMost(std::numeric_limits<std::uint64_t>::max() - 1)
                                  .value_or(std::numeric_limits<std::uint64_t>::max() - 1);
  if (shared.definitions.empty() || !expressions.text_size(value, graph + 1).tree.exceeds(graph)) {
    return expressions.text(value);
  }
  std::string out = std::move(shared.roots.front());
  for (const auto &[name, definition] : shared.definitions) {
    out += std::format(" ({} = {})", name, definition);
  }
  return out;
}

} // namespace marble::math
