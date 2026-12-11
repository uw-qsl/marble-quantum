// The powers of canonical forms (Canonical.h): the index power b^e and the scalar power s^e, each a monomial where the
// Laurent power agrees with the language's and an opaque atom elsewhere; and the residue of a constant power past any
// number, mod a constant (constant_mod).

#include <array>
#include <format>
#include <limits>

#include "CanonicalRequests.h"
#include "Canonicalizer.h"
#include "IntegerTerms.h"
#include "Monomials.h"
#include "Predicates.h"
#include "Residues.h"

namespace marble::math::detail {

// The index power b^e: (-1)^e split by e's terms (sign_power); else the store's one rule for an index power
// (index_power_within): the Laurent monomial where e is decided >= 0, the expansion, or the atom pow(b, e); reduced as
// a product is, so that ((-1)^N)^2 is 1 just as (-1)^N · (-1)^N is.
Canonicalizer::Step<PolyId> Canonicalizer::index_power(ExprId base, ExprId exponent) {
  MARBLE_CO_TRY(b, (co_await form_of(base)));
  MARBLE_CO_TRY(x, (co_await form_of(exponent)));
  if (ctx_.constant_value(b) == Rational(-1)) {
    co_return sign_power(x);
  }
  const std::array parts = {b, x};
  MARBLE_CO_TRY(out, opaque(OpaqueOp::pow, parts));
  co_return reduce(out);
}

Canonicalizer::Step<std::optional<PolyId>> Canonicalizer::constant_mod(ExprId a, ExprId m) {
  if (sort(formulas_, a) != Sort::index) {
    co_return std::nullopt; // a number's remainder is its definition's, a - m (a div m)
  }
  MARBLE_CO_TRY(dividend, (co_await form_of(a)));
  MARBLE_CO_TRY(modulus, (co_await form_of(m)));
  const std::optional<Rational> d = ctx_.constant_value(modulus);
  if (!d.has_value() || !d->is_integer() || d->is_zero()) {
    co_return std::nullopt;
  }
  MARBLE_CO_TRY(residue, constant_residue(ctx_, dividend, d->numerator(), meter_));
  if (!residue.has_value()) {
    co_return std::nullopt;
  }
  co_return ctx_.constant(Rational(*residue));
}

// s^e for an integer exponent, else the principal power (principal_power): the expansion for a constant e, of
// 1/s below 0 (1/0 = 0, so 0^-k = 0); a nonzero rational's Laurent powers for an exponent in parameters ((1/2)^k and
// 0.5^k are 2^-k), and a parameter's where it makes one (Context::power: d^-n * d^n is 1 on d >= 1, the reader's
// form); else spow(s, e).
Canonicalizer::Step<PolyId> Canonicalizer::scalar_power(ExprId base, ExprId exponent) {
  MARBLE_CO_TRY(s, (co_await form_of(base)));
  MARBLE_CO_TRY(written, (co_await form_of(exponent)));
  PolyId x = written;
  if (ctx_.sort(x) == Sort::scalar) { // a number exponent: the integer power where the number is an integer
    MARBLE_CO_TRY(whole, integer_form(ctx_, x, meter_));
    if (!whole.has_value()) {
      co_return principal_power(s, x);
    }
    x = *whole;
  }
  const std::optional<Rational> k = ctx_.constant_value(x);
  if (!k.has_value()) {
    if (const std::optional<Rational> q = ctx_.constant_value(s);
        q.has_value() && !q->is_zero() && is_exponent(ctx_, x)) {
      std::expected<PolyId, Error> powers = rational_power(*q, x);
      if (powers.has_value() || powers.error().code != ErrorCode::domain) {
        co_return powers;
      }
    }
    MARBLE_CO_TRY(laurent, laurent_within(ctx_, s, x, meter_)); // a parameter's
    if (laurent.has_value()) {
      co_return *laurent;
    }
    const std::array parts = {s, x};
    co_return opaque(OpaqueOp::spow, parts);
  }
  const std::optional<std::uint64_t> magnitude =
      abs(k->numerator()).as_natural_at_most(std::numeric_limits<std::uint64_t>::max());
  if (const std::optional<Rational> q = ctx_.constant_value(s);
      q.has_value() && k->is_integer() && folds_as_constant(*q, k->numerator())) {
    // 0, 1 and -1 at an exponent of any size their value (0^k is 0 for k != 0, 1/0 = 0 below 0); a rational's power
    // past any number its parts' powers, numbers while they fit together and atoms past them (constant_power:
    // (1/2)^(2^100) is 2^(-2^100), (2/3)^7000000 the number 2^7000000 times the atom 3^-7000000), never refused for
    // its exponent's size
    co_return constant_power(ctx_, *q, x, Sort::scalar, meter_);
  }
  if (!magnitude.has_value() || *magnitude > kMaxExponent) {
    co_return meter_.over("math.exponent", "exponent", magnitude, kMaxExponent,
                          std::format("the exponent {} is too large", k->text()));
  }
  PolyId b = s;
  if (k->sign() < 0) {
    MARBLE_CO_ASSIGN_OR_RETURN(b, inverse(s));
  }
  MARBLE_CO_TRY(out, pow_within(ctx_, b, static_cast<std::uint32_t>(*magnitude), meter_));
  co_return reduce(out);
}

// q^x for a nonzero rational q and x in parameters: (-1)^x (the index power of -1, the same) times p^(v x) over the
// primes p^v of q's numerator and p^(-v x) over its denominator's, Laurent powers; refused when q does not split.
std::expected<PolyId, Error> Canonicalizer::rational_power(const Rational &q, PolyId x) {
  PolyId out = ctx_.constant(Rational(1));
  if (q.sign() < 0) {
    MARBLE_ASSIGN_OR_RETURN(out, sign_power(x));
  }
  for (const auto &[part, sign] : {std::pair{abs(q.numerator()), 1}, std::pair{q.denominator(), -1}}) {
    if (part == Integer(1)) {
      continue;
    }
    MARBLE_TRY(primes, prime_factors_charged(part, meter_, "a power's base"));
    for (const PrimePower &prime : primes) {
      MARBLE_TRY(exponent, scale(ctx_, x, Rational(sign * static_cast<std::int64_t>(prime.exponent)), &meter_));
      MARBLE_TRY(power, power_within(ctx_, prime.prime, exponent, meter_));
      MARBLE_ASSIGN_OR_RETURN(out, product(out, power));
    }
  }
  return out;
}

// (-1)^x for an index x, an integer by its sort. Since (-1)^(a + b) = (-1)^a (-1)^b, an x with integer coefficients in
// its integer form (integer_terms: integer atoms) splits by its terms: an even term gives 1, an odd one c u the atom
// pow(-1, u), u = term / c an integer, whose square reduce() makes 1, and the constant term k the sign (-1)^k. The
// atoms are distinct, so their product is one monomial, built once. The stored coefficients would not do:
// 2 * 2^(mn - m - n) is odd at n = m = 1 although its coefficient is even. An x with no integer form, or with a
// fractional coefficient in it (n(n + 1)/2), whose terms are not integers, is pow(-1, x) whole.
std::expected<PolyId, Error> Canonicalizer::sign_power(PolyId x) {
  const PolyId minus_one = ctx_.constant(Rational(-1));
  const std::span<const Term> terms = ctx_.terms(x);
  MARBLE_TRY(integers, integer_terms(ctx_, terms, meter_));
  if (!integers.has_value() ||
      !std::ranges::all_of(*integers, [](const IntegerTerm &term) { return term.coefficient.is_integer(); })) {
    const std::array whole = {minus_one, x};
    return opaque(OpaqueOp::pow, whole);
  }
  Rational sign(1);
  std::vector<Factor> sign_factors;
  for (std::size_t i = 0; i < terms.size(); ++i) {
    const Rational &integer = (*integers)[i].coefficient; // the term is integer * u, u an integer
    if (divides(Integer(2), integer.numerator())) {
      continue;
    }
    if (ctx_.factors(terms[i].monomial).empty()) {
      sign = -sign;
      continue;
    }
    MARBLE_TRY(unit, divide(terms[i].coefficient, integer));
    const std::array parts = {
        minus_one, intern_poly(ctx_, {Term{.coefficient = unit, .monomial = terms[i].monomial}}, Sort::index)};
    MARBLE_TRY(sign_atom, opaque(OpaqueOp::pow, parts));
    sign_factors.push_back(ctx_.factors(ctx_.terms(sign_atom).front().monomial).front());
  }
  return scale(ctx_, monomial_poly(ctx_, std::move(sign_factors), Sort::index), sign, &meter_);
}

} // namespace marble::math::detail
