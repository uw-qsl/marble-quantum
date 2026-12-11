// Polynomials in t = 2^param with exponents of any size (PowersOfTwo.h).

#include "Certify/PowersOfTwo.h"

#include <algorithm>
#include <functional>
#include <map>
#include <ranges>
#include <utility>

#include "Certify/Decided.h"
#include "marble/math/Rational.h"

namespace marble::certify {

using math::Integer;
using math::PolyId;
using math::Rational;

namespace {

// The largest exponent v the dense Taylor test of a polynomial in 2^param runs at, as 2^v (its coefficients at a number
// of v bits): 2^10, 1,024 qubits' worth of growth. The sparse tests take any v: their exponents
// are integers, never numbers 2^v.
constexpr std::uint64_t kMostExponent = 1024;

// Whether the dense polynomial P(t) − `shift` (shift 0 or 1) is nonnegative for every t ≥ 2^v: its Taylor coefficients
// at 2^v all nonnegative (so are its derivatives there, and they only grow).
bool taylorNonnegative(std::vector<Rational> c, std::uint64_t v, std::uint64_t shift) {
  if (c.empty()) {
    return shift == 0;
  }
  c[0] -= Rational(static_cast<std::int64_t>(shift));
  const Rational at(math::power2(v));
  // the shift P(at + x) by repeated synthetic division (Horner's, from the top)
  for (std::size_t i = 0; i + 1 < c.size(); ++i) {
    for (std::size_t j = c.size() - 1; j > i; --j) {
      c[j - 1] += c[j] * at;
    }
  }
  return std::ranges::all_of(c, [](const Rational &r) { return r.sign() >= 0; });
}

// p densely, a coefficient per degree, where that is no larger than p itself: every degree and offset at most p's size
// in bits, so the Taylor test's work is a polynomial in what the program wrote; none past it.
std::optional<std::vector<Rational>> dense(const std::vector<TwoTerm> &p) {
  std::uint64_t size = 1;
  for (const TwoTerm &t : p) {
    size += t.coefficient.numerator().bits() + t.coefficient.denominator().bits() + t.degree.bits() + t.offset.bits();
  }
  const Integer most(static_cast<std::int64_t>(size));
  std::vector<Rational> out;
  for (const TwoTerm &t : p) {
    const std::optional<std::uint64_t> degree = t.degree.as_natural_at_most(size);
    const std::optional<std::int64_t> offset =
        math::abs(t.offset) <= most ? t.offset.as_int64_safe_to_add() : std::nullopt;
    if (!degree || !offset) {
      return std::nullopt;
    }
    if (out.size() <= *degree) {
      out.resize(*degree + 1);
    }
    out[*degree] += math::times_prime_power(t.coefficient, Integer(2), *offset);
  }
  return out;
}

} // namespace

// p's terms in t = 2^param, degrees and offsets kept as integers so that each costs its bits, never its value
// (PowersOfTwo.h).
std::optional<std::vector<TwoTerm>> inPowerOfTwo(const math::Context &ctx, PolyId p, const std::string &param) {
  std::vector<TwoTerm> out;
  for (const math::Term &term : ctx.terms(p)) {
    TwoTerm two{.degree = Integer(0), .offset = Integer(0), .coefficient = term.coefficient};
    for (const math::Factor &f : ctx.factors(term.monomial)) {
      const std::optional<PowerOfTwo> power = powerOfTwo(ctx, ctx.data(f.symbol));
      if (!power || power->param != param || !power->slope.is_integer() || !power->offset.is_integer() ||
          power->slope.sign() <= 0) {
        return std::nullopt;
      }
      const Integer times(static_cast<std::int64_t>(f.exponent));
      two.degree += power->slope.numerator() * times;
      two.offset += power->offset.numerator() * times;
    }
    out.push_back(std::move(two));
  }
  return out;
}

// Descartes' rule of signs where it decides exactly, else two sufficient tests: the dense Taylor test, then Abel's
// summation from the top degree (PowersOfTwo.h).
bool nonnegativeFrom(const std::vector<TwoTerm> &p, const Integer &v, std::uint64_t shift) {
  // P(2^v s)'s terms by degree, highest first: c · 2^(offset + v·degree), and − shift at degree 0
  std::map<Integer, std::vector<std::pair<Rational, Integer>>, std::greater<>> degrees;
  for (const TwoTerm &t : p) {
    degrees[t.degree].emplace_back(t.coefficient, t.offset + (v * t.degree));
  }
  if (shift != 0) {
    degrees[Integer(0)].emplace_back(Rational(-static_cast<std::int64_t>(shift)), Integer(0));
  }
  std::vector<int> signs; // each degree's coefficient's sign, the zero ones left out
  for (const auto &[degree, terms] : degrees) {
    if (const int sign = math::sign_of_powers_of_two(terms); sign != 0) {
      signs.push_back(sign);
    }
  }
  if (signs.empty()) {
    return true; // P − shift is 0
  }
  if (signs.front() < 0) {
    return false; // negative for every t past its roots
  }
  const auto changes = std::ranges::count_if(std::views::iota(std::size_t{1}, signs.size()),
                                             [&](std::size_t i) { return signs[i] != signs[i - 1]; });
  std::vector<std::pair<Rational, Integer>> from_the_top; // the coefficients summed from the top degree down
  if (changes <= 1) {
    for (const auto &[degree, terms] : degrees) {
      from_the_top.insert(from_the_top.end(), terms.begin(), terms.end());
    }
    return math::sign_of_powers_of_two(from_the_top) >= 0; // P(2^v) − shift, s = 1
  }
  if (const std::optional<std::uint64_t> exponent = v.as_natural_at_most(kMostExponent)) {
    if (const std::optional<std::vector<Rational>> c = dense(p); c.has_value()) {
      return taylorNonnegative(*c, *exponent, shift);
    }
  }
  for (const auto &[degree, terms] : degrees) {
    from_the_top.insert(from_the_top.end(), terms.begin(), terms.end());
    if (math::sign_of_powers_of_two(from_the_top) < 0) {
      return false;
    }
  }
  return true;
}

} // namespace marble::certify
