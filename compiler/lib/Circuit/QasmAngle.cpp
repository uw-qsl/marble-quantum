// Writing angles for OpenQASM 3: an exact reduction into the period, a multiple of π by its rational, any other angle
// by its correctly rounded double; and what a reader computes from each literal, used for δ.

#include "QasmAngle.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <numbers>

#include "marble/Transforms/Faults.h"

namespace marble::circuit {
namespace {

using math::Integer;
using math::Rational;
using math::XId;

// An integer factor of π's multiple. Past 2^53 it gets a decimal point, making it a float literal, which a reader in
// doubles rounds as it rounds the other operands.
std::string factor(const Integer &k) {
  const std::string digits = k.text();
  return k.bits() > static_cast<std::uint64_t>(std::numeric_limits<double>::digits) ? digits + ".0" : digits;
}

std::string piText(const Rational &r) { // r > 0
  const Integer p = r.numerator();
  const Integer q = r.denominator();
  if (compilerFault(CompilerFault::angle_integer_division)) { // fault: 3/8*pi, which OpenQASM 3 reads as 0
    return factor(p) + (q == Integer(1) ? "" : "/" + factor(q)) + "*pi";
  }
  std::string out = "pi";
  if (p != Integer(1)) {
    out += "*" + factor(p);
  }
  if (q != Integer(1)) {
    out += "/" + factor(q);
  }
  return out;
}

// A double in the shortest form that reads back as it, with a point or an exponent: a float literal.
std::string doubleText(double d) {
  std::array<char, 32> buffer{};
  const std::to_chars_result end = std::to_chars(buffer.data(), buffer.data() + buffer.size(), d);
  std::string out(buffer.data(), end.ptr);
  if (out.find_first_of(".eE") == std::string::npos) {
    out += ".0";
  }
  return out;
}

} // namespace

std::expected<WrittenAngle, std::string> writeAngle(math::ExactExprs &x, XId angle, bool rotation) {
  const auto reduced = x.reduce_angle(angle, rotation, compilerFault(CompilerFault::angle_printed_unreduced));
  if (!reduced) {
    return std::unexpected(reduced.error());
  }
  WrittenAngle out{.exact = reduced->value, .negative = reduced->negative};
  // a multiple is written as one only where a reader in doubles reads it within its period, else as its nearest
  // double: p and q exact doubles (odd parts of at most 53 bits, below 2^1021, so fl(π)·p stays finite as π < 2^2),
  // and the reader's value fl(fl(π)·p)/q below 2π, but for a rotation's full turn
  const auto exact = [](const math::Integer &v) {
    return v.bits() <= 1021 && v.bits() - math::trailing_zeros(v) <= 53;
  };
  const auto held = [&](const Rational &q) {
    const Rational m = q.sign() < 0 ? -q : q;
    return m.is_zero() ||
           (exact(m.numerator()) && exact(m.denominator()) &&
            ((rotation && m == Rational(2)) ||
             std::numbers::pi * m.numerator().to_double() / m.denominator().to_double() < 2 * std::numbers::pi));
  };
  if (reduced->pi_multiple && held(*reduced->pi_multiple)) {
    out.fullTurn = rotation && *reduced->pi_multiple == Rational(2);
    const Rational magnitude = out.negative ? -*reduced->pi_multiple : *reduced->pi_multiple;
    out.piMultiple = magnitude;
    out.text = magnitude.is_zero() ? "0.0" : piText(magnitude);
    return out;
  }
  // rounding to nearest is odd, so |θ|'s nearest double is θ's without its sign; building −θ would distribute over a
  // shared sum
  const std::optional<double> d = reduced->nearest ? reduced->nearest : x.nearest(out.exact);
  if (!d) {
    return std::unexpected("an angle whose nearest double is not decided: " +
                           x.text(x.real_form(angle).value_or(angle)));
  }
  // |θ| < 2π, but its nearest double can be fl(2π), which a reader in doubles takes as a full turn, outside the
  // period; the double just below it is written then, and δ reads that literal
  out.nearest = std::min(std::abs(*d), std::nextafter(2 * std::numbers::pi, 0.0));
  out.text = doubleText(*out.nearest);
  return out;
}

bool writable(math::ExactExprs &x, XId angle, bool rotation) { return writeAngle(x, angle, rotation).has_value(); }

XId readInDoubles(math::ExactExprs &x, const std::optional<Rational> &multiple, std::optional<double> nearest) {
  const auto rounded = [](const Rational &r) { return *Rational::of_double(r.to_double()); };
  if (nearest) {
    return x.number(*Rational::of_double(*nearest));
  }
  const Rational &m = *multiple;
  if (m.is_zero()) {
    return x.number(Rational(0));
  }
  // pi*p/q left to right in doubles: fl(fl(π)·p), then that over q, each operand a double
  Rational v = *Rational::of_double(std::numbers::pi);
  if (m.numerator() != Integer(1)) {
    v = rounded(v * rounded(Rational(m.numerator())));
  }
  if (m.denominator() != Integer(1)) {
    v = rounded(*math::divide(v, rounded(Rational(m.denominator()))));
  }
  return x.number(v);
}

XId readAsPrinted(math::ExactExprs &x, std::string_view text, const std::optional<Rational> &multiple) {
  if (multiple) {
    return x.mul(x.number(*multiple), x.pi());
  }
  return x.number(decimalValue(text));
}

math::Rational decimalValue(std::string_view text) {
  const std::string t(text);
  const std::size_t e = t.find_first_of("eE");
  const std::string mantissa = t.substr(0, e);
  std::int64_t exponent = e == std::string::npos ? 0 : std::stoll(t.substr(e + 1));
  std::string digits;
  for (const char ch : mantissa) {
    if (ch == '.') {
      continue;
    }
    digits += ch;
  }
  if (const std::size_t point = mantissa.find('.'); point != std::string::npos) {
    exponent -= static_cast<std::int64_t>(mantissa.size() - point - 1);
  }
  const bool negative = !digits.empty() && digits.front() == '-';
  const Integer n = *Integer::from_decimal(negative ? digits.substr(1) : digits);
  const Rational value = math::times_prime_power(Rational(n), Integer(10), exponent);
  return negative ? -value : value;
}

} // namespace marble::circuit
