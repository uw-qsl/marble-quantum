// A rational as a decimal literal (FormulaArena.h, detail::decimal): the program syntax's spelling of a finite decimal.

#include <algorithm>
#include <string>

#include "FormulaArena.h"

namespace marble::math::detail {

// A decimal literal: q times 10^k is an integer for its denominator 2^a 5^b and k = max(a, b), formed as
// numerator * 2^(k - a) * 5^(k - b); "2.0" for an integer.
std::string decimal(const Rational &q) {
  const Valuation twos = remove_prime(q.denominator(), Integer(2));
  const Valuation fives = remove_prime(twos.rest, Integer(5));
  const std::uint64_t places = std::max(twos.exponent, fives.exponent);
  const Budget unbounded{.number_bits = UINT64_MAX};
  std::string digits = (abs(q.numerator()) * *pow(Integer(2), places - twos.exponent, unbounded) *
                        *pow(Integer(5), places - fives.exponent, unbounded))
                           .text();
  if (digits.size() <= places) {
    digits.insert(0, places + 1 - digits.size(), '0');
  }
  digits.insert(digits.size() - places, ".");
  if (places == 0) {
    digits += '0';
  }
  return q.sign() < 0 ? "-" + digits : digits;
}

} // namespace marble::math::detail
