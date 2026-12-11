// The roots of an integer polynomial as algebraic numbers (ExactAlgebraic.h), and the reading of an entry's text.
// locate_roots leaves the charge to its caller; reading charges the compilation's meter before it factors.

#include <charconv>

#include <flint/fmpz_poly_factor.h>

#include "Cost.h"
#include "ExactAlgebraic.h"
#include "Flint.h"
#include "Metered.h"

namespace marble::math {

namespace {

// The polynomial with these coefficients (lowest first), its degree, and its coefficients' greatest size in bits.
struct Polynomial {
  detail::IntPoly value;
  std::uint64_t degree = 0;
  std::uint64_t bits = 0;
};

std::expected<Polynomial, Error> polynomial_of(std::span<const Integer> coefficients) {
  Polynomial out;
  for (std::size_t i = 0; i < coefficients.size(); ++i) {
    fmpz_poly_set_coeff_fmpz(out.value.get(), static_cast<slong>(i), coefficients[i].raw());
    out.bits = std::max(out.bits, coefficients[i].bits());
  }
  if (out.value.degree() < 1) {
    return fail(ErrorCode::misuse, "the roots of a constant polynomial");
  }
  out.degree = static_cast<std::uint64_t>(out.value.degree());
  return out;
}

std::expected<void, Error> charged(const Context &ctx, const Polynomial &p) {
  return detail::meter_of(ctx).spend_ops(detail::algebraic_roots_ops(p.degree, p.bits), "the roots of a polynomial");
}

} // namespace

std::vector<LocatedRoot> locate_roots(const detail::IntPoly &polynomial) {
  std::vector<LocatedRoot> out;
  fmpz_poly_factor_t factors;
  fmpz_poly_factor_init(factors);
  fmpz_poly_factor(factors, polynomial.get());
  for (slong i = 0; i < factors->num; ++i) {
    const slong degree = fmpz_poly_degree(factors->p + i);
    qqbar_ptr roots = _qqbar_vec_init(degree);
    qqbar_roots_fmpz_poly(roots, factors->p + i, QQBAR_ROOTS_IRREDUCIBLE);
    for (slong k = 0; k < degree; ++k) {
      LocatedRoot l;
      qqbar_swap(l.value.get(), roots + k);
      l.place = static_cast<std::uint32_t>(k);
      l.multiplicity = static_cast<std::uint64_t>(factors->exp[i]);
      out.push_back(std::move(l));
    }
    _qqbar_vec_clear(roots, degree);
  }
  fmpz_poly_factor_clear(factors);
  return out;
}

// "c0, c1, …; k": the minimal polynomial's coefficients (integers, lowest first) and the root's place k.
std::expected<XId, Error> ExactExprs::Algebraic::read(std::string_view word, std::string_view body) {
  if (word != "alg" && word != "algre" && word != "algim" && word != "algmod") {
    return fail(ErrorCode::parse, "an algebraic number is alg, algre, algim or algmod");
  }
  std::vector<Integer> coefficients;
  std::uint64_t place = 0;
  std::size_t at = 0;
  const auto skip = [&] {
    while (at < body.size() && body[at] == ' ') {
      ++at;
    }
  };
  const auto digits = [&]() -> std::expected<std::string_view, Error> {
    skip();
    const std::size_t start = at;
    at += (at < body.size() && body[at] == '-') ? 1 : 0;
    while (at < body.size() && body[at] >= '0' && body[at] <= '9') {
      ++at;
    }
    if (at == start) {
      return fail(ErrorCode::parse, "expected an integer in an algebraic number's text",
                  static_cast<std::uint32_t>(at));
    }
    return body.substr(start, at - start);
  };
  while (true) {
    MARBLE_TRY(text, digits());
    MARBLE_TRY(c, Integer::from_decimal(text, x.context().budget()));
    coefficients.push_back(c);
    skip();
    if (at < body.size() && body[at] == ',') {
      ++at;
      continue;
    }
    break;
  }
  skip();
  if (at >= body.size() || body[at] != ';') {
    return fail(ErrorCode::parse, "expected ';' and a place in an algebraic number's text",
                static_cast<std::uint32_t>(at));
  }
  ++at;
  MARBLE_TRY(placeText, digits());
  if (std::from_chars(placeText.data(), placeText.data() + placeText.size(), place).ec != std::errc()) {
    return fail(ErrorCode::parse, "a place in an algebraic number's text", static_cast<std::uint32_t>(at));
  }
  MARBLE_TRY(p, polynomial_of(coefficients));
  MARBLE_RETURN_IF_ERROR(charged(x.context(), p));
  fmpz_poly_factor_t factors;
  fmpz_poly_factor_init(factors);
  fmpz_poly_factor(factors, p.value.get());
  const bool irreducible = factors->num == 1 && factors->exp[0] == 1;
  fmpz_poly_factor_clear(factors);
  if (!irreducible || place >= p.degree) {
    return fail(ErrorCode::parse, "an algebraic number's polynomial is irreducible and its place below its degree");
  }
  const std::vector<LocatedRoot> all = locate_roots(p.value);
  XId out = node(all[place].value, all[place].place);
  if (word == "alg") {
    return out;
  }
  return part(out, word == "algre" ? Kind::re : word == "algim" ? Kind::im : Kind::abs2);
}

} // namespace marble::math
