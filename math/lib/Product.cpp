// Products: one multiplication, memoized by its arguments' ids and metered, and the checks of its result.

#include <algorithm>
#include <array>
#include <format>

#include "Monomials.h"
#include "Store.h"
#include "marble/math/Faults.h"

namespace marble::math::detail {
namespace {

std::uint64_t mul_key(PolyId a, PolyId b) {
  return fault_on(Fault::memo_key) ? std::uint64_t{a.value()}
                                   : pair_key(std::min(a.value(), b.value()), std::max(a.value(), b.value()));
}

// A side of a product over the least common denominator of its coefficients: each term's numerator there. With both
// sides so, a pair multiplies two integers and like terms add integers, and each term of the product is divided once;
// a pair of fractions costs two gcds to multiply and one or more to add.
struct OverOneDenominator {
  std::vector<Integer> numerators; // a term's coefficient times `denominator`
  Integer denominator = Integer(1);
};

// That side, while its common denominator has no more limbs than its longest denominator. Denominators that share
// their factors (1/2, 1/6, 1/30) have a common one of their own size. Denominators that share nothing (1/3, 1/5,
// 1/7, ...) have one as long as all of them together: over it every numerator would be that long, and a product of
// N terms would cost N times more for each pair than its fractions do. None then, and the pairs stay fractions.
std::expected<std::optional<OverOneDenominator>, Error> over_one_denominator(std::span<const Term> terms,
                                                                             Meter &meter) {
  std::uint64_t longest = 0; // in limbs
  for (const Term &term : terms) {
    if (!term.coefficient.is_integer()) {
      longest = std::max(longest, limbs(term.coefficient.denominator_bits()));
    }
  }
  OverOneDenominator out;
  SaturatingCount ops(0);
  bool within = true;
  for (const Term &term : terms) {
    if (within && !term.coefficient.is_integer()) {
      const std::uint64_t size = limbs(term.coefficient.denominator_bits());
      ops = ops + gcd_ops(limbs(out.denominator.bits()), size) + product_ops(limbs(out.denominator.bits()), size);
      out.denominator = lcm(out.denominator, term.coefficient.denominator());
      within = limbs(out.denominator.bits()) <= longest;
    }
  }
  if (!within) {
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(ops, "a product"));
    return std::optional<OverOneDenominator>();
  }
  const std::uint64_t size = limbs(out.denominator.bits());
  for (const Term &term : terms) {
    ops = ops + product_ops(limbs(term.coefficient.numerator_bits()), size) + (SaturatingCount(size) * kBuiltLimbOps);
  }
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(ops, "a product"));
  out.numerators.reserve(terms.size());
  for (const Term &term : terms) {
    out.numerators.push_back(term.coefficient.is_integer()
                                 ? term.coefficient.numerator() * out.denominator
                                 : term.coefficient.numerator() *
                                       divexact(out.denominator, term.coefficient.denominator()));
  }
  return std::optional(std::move(out));
}

// `terms`, each coefficient divided by `denominator`.
std::expected<std::vector<Term>, Error> divided_by(std::vector<Term> terms, const Integer &denominator, Meter &meter) {
  SaturatingCount ops(0);
  for (const Term &term : terms) {
    ops = ops + gcd_ops(limbs(term.coefficient.numerator_bits()), limbs(denominator.bits())) +
          built_ops(term.coefficient);
  }
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(ops, "a product"));
  const Rational divisor(denominator);
  for (Term &term : terms) {
    MARBLE_ASSIGN_OR_RETURN(term.coefficient, divide(term.coefficient, divisor));
  }
  return terms;
}

// The product of two sides without powers of primes, a coefficient of one a fraction: the pairs' monomials as multiply
// makes them, their coefficients integers over the two denominators, and each term of the sum divided by both at the
// end. None where a side has no common denominator of its own size (over_one_denominator).
std::expected<std::optional<PolyId>, Error>
multiply_over_denominators(Context &ctx, std::span<const Term> x, std::span<const Term> y, Sort sort, Meter &meter) {
  MARBLE_TRY(xSide, over_one_denominator(x, meter));
  MARBLE_TRY(ySide, over_one_denominator(y, meter));
  if (!xSide || !ySide) {
    return std::optional<PolyId>();
  }
  const OverOneDenominator &xs = *xSide;
  const OverOneDenominator &ys = *ySide;
  std::vector<Term> products;
  products.reserve(x.size() * y.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    SaturatingCount row(0);
    const std::uint64_t size = limbs(xs.numerators[i].bits());
    for (const Integer &numerator : ys.numerators) {
      const std::uint64_t other = limbs(numerator.bits());
      row = row + product_ops(size, other) + (SaturatingCount(size + other) * kBuiltLimbOps);
    }
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(row, "a product"));
    const std::size_t interned = ctx.store().monomials.size();
    for (std::size_t j = 0; j < y.size(); ++j) {
      MARBLE_TRY(m, monomial_product(ctx, x[i].monomial, y[j].monomial, meter));
      products.push_back(
          Term{.coefficient = Rational(xs.numerators[i] * ys.numerators[j]) * m.coefficient, .monomial = m.monomial});
    }
    MARBLE_RETURN_IF_ERROR(
        meter.spend_ops(SaturatingCount(ctx.store().monomials.size() - interned) * kStepOps, "a product"));
  }
  const Integer denominator = xs.denominator * ys.denominator;
  std::vector<Term> terms;
  MARBLE_ASSIGN_OR_RETURN(terms, collected_terms(ctx, std::move(products), sort, &meter));
  MARBLE_ASSIGN_OR_RETURN(terms, divided_by(std::move(terms), denominator, meter));
  return std::optional(intern_poly(ctx, std::move(terms), sort));
}

bool has_fraction(std::span<const Term> terms) {
  return std::ranges::any_of(terms, [](const Term &term) { return !term.coefficient.is_integer(); });
}

// The product of two scalar sides with powers of primes, by base (product_terms_by_base). Over the sides' denominators
// as multiply_over_denominators is, where those have no part in a prime of the powers: a pair's shift is its
// coefficient's part in those primes, which such a factor leaves as it is.
std::expected<PolyId, Error> multiply_by_base(Context &ctx, std::span<const Term> x, std::span<const Term> y,
                                              Meter &meter) {
  if (has_fraction(x) || has_fraction(y)) {
    MARBLE_TRY(xs, over_one_denominator(x, meter));
    MARBLE_TRY(ys, over_one_denominator(y, meter));
    const Integer denominator = xs && ys ? xs->denominator * ys->denominator : Integer(1);
    if (xs && ys && !has_part_in_a_power_prime(ctx, x, denominator) &&
        !has_part_in_a_power_prime(ctx, y, denominator)) {
      const auto with_numerators = [](std::span<const Term> side, const std::vector<Integer> &numerators) {
        std::vector<Term> out;
        out.reserve(side.size());
        for (std::size_t i = 0; i < side.size(); ++i) {
          out.push_back(Term{.coefficient = Rational(numerators[i]), .monomial = side[i].monomial});
        }
        return out;
      };
      const std::vector<Term> xTerms = with_numerators(x, xs->numerators);
      const std::vector<Term> yTerms = with_numerators(y, ys->numerators);
      std::vector<Term> terms;
      MARBLE_ASSIGN_OR_RETURN(terms, product_terms_by_base(ctx, xTerms, yTerms, meter));
      MARBLE_ASSIGN_OR_RETURN(terms, divided_by(std::move(terms), denominator, meter));
      return sum_terms(ctx, std::move(terms), Sort::scalar, &meter);
    }
  }
  std::vector<Term> terms;
  MARBLE_ASSIGN_OR_RETURN(terms, product_terms_by_base(ctx, x, y, meter));
  return sum_terms(ctx, std::move(terms), Sort::scalar, &meter);
}

// A pair of terms merges two factor lists and multiplies two coefficients: a quarter step, and a step per 8 factors
// merged and per 8 terms of the exponents of powers, which merge when a base has powers on both sides. This is charged
// first, so that a product of too many pairs is refused before any is made. Then each row's coefficients are charged
// by their sizes before the row is made, and a step for each monomial the row interns.
std::expected<PolyId, Error> multiply(Context &ctx, PolyId a, PolyId b, Meter &meter) {
  std::array both = {a, b};
  MARBLE_TRY(sort, joined(ctx, both, &meter)); // index operands embedded where the product is scalar
  a = both[0];
  b = both[1];
  if (is_zero(a) || is_zero(b)) {
    return zero(sort);
  }
  const std::uint64_t key = mul_key(a, b);
  if (const auto found = ctx.store().mul_memo.find(key); found != ctx.store().mul_memo.end()) {
    return PolyId(found->second);
  }
  const std::span<const Term> x = ctx.terms(a);
  const std::span<const Term> y = ctx.terms(b);
  const auto merged = [&](std::span<const Term> side, std::size_t pairs) { // its factors and exponents' terms
    SaturatingCount out(0);
    for (const Term &term : side) {
      std::uint64_t size = ctx.factors(term.monomial).size();
      if (ctx.store().monomials[term.monomial.value()].has_power) {
        for (const Factor &factor : ctx.factors(term.monomial)) {
          const Symbol &symbol = ctx.data(factor.symbol);
          size += symbol.kind == SymbolKind::power ? ctx.terms(symbol.args.front()).size() : 0;
        }
      }
      out = out + (SaturatingCount(size) * pairs);
    }
    return out;
  };
  MARBLE_RETURN_IF_ERROR(meter.spend_ops((SaturatingCount(x.size()) * y.size() * kTermPairOps) +
                                             ((merged(x, y.size()) + merged(y, x.size())) * kExponentMergeOps),
                                         "a product"));
  // Several terms on each side, so that like terms can come of the pairs (x + 1 times x^2 + x has x^2 twice): a scalar
  // value with powers of primes is the product by base (an index value's powers have exponents decided >= 0 pair by
  // pair, the loop below); without such powers and with a fraction, the product over the sides' denominators where
  // each side has one of its own size.
  if (x.size() > 1 && y.size() > 1) {
    if (has_prime_power(ctx, x) || has_prime_power(ctx, y)) {
      if (sort == Sort::scalar) {
        MARBLE_TRY(out, multiply_by_base(ctx, x, y, meter));
        ctx.store().mul_memo.memoize(key, out.value());
        return out;
      }
    } else if (has_fraction(x) || has_fraction(y)) {
      MARBLE_TRY(out, multiply_over_denominators(ctx, x, y, sort, meter));
      if (out) {
        ctx.store().mul_memo.memoize(key, out->value());
        return *out;
      }
    }
  }
  std::vector<Term> products;
  products.reserve(x.size() * y.size());
  for (const Term &s : x) {
    SaturatingCount row(0);
    for (const Term &t : y) {
      row = row + product_ops(s.coefficient, t.coefficient) + built_ops(s.coefficient) + built_ops(t.coefficient);
    }
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(row, "a product"));
    const std::size_t interned = ctx.store().monomials.size();
    for (const Term &t : y) {
      MARBLE_TRY(m, monomial_product(ctx, s.monomial, t.monomial, meter));
      products.push_back(Term{.coefficient = s.coefficient * t.coefficient * m.coefficient, .monomial = m.monomial});
    }
    MARBLE_RETURN_IF_ERROR(
        meter.spend_ops(SaturatingCount(ctx.store().monomials.size() - interned) * kStepOps, "a product"));
  }
  MARBLE_TRY(out, sum_terms(ctx, std::move(products), sort, &meter));
  ctx.store().mul_memo.memoize(key, out.value());
  return out;
}

} // namespace

std::expected<PolyId, Error> mul_within(Context &ctx, PolyId a, PolyId b, Meter &meter) {
  if (ctx.degree(a) + ctx.degree(b) > kMaxExponent) {
    return meter.over("math.exponent", "exponent", ctx.degree(a) + ctx.degree(b), kMaxExponent,
                      "a product of degree past 2^32 - 1");
  }
  MARBLE_TRY(out, multiply(ctx, a, b, meter)); // within the nodes budget, as every value (intern_poly)
  for (const Term &term : ctx.terms(out)) {
    if (term.coefficient.numerator_bits() + term.coefficient.denominator_bits() > meter.budget().number_bits) {
      return meter.over(
          "math.value-bits", knobName(Knob::number_bits),
          term.coefficient.numerator_bits() + term.coefficient.denominator_bits(), meter.budget().number_bits,
          std::format("a product has a coefficient of more than {} bits (the budget)", meter.budget().number_bits));
    }
  }
  return out;
}

// The product of `parts`, each a single term, built at once: the coefficients multiplied under the bits and degree
// budgets as mul_within's are, the factors of every part collected and merged and sorted once by build_within, where a
// product at a time rebuilds the monomial so far at each factor, quadratic in the factors. A parameter's powers merge
// or stay apart as one group (canonical_monomial), as in the value a text prints, where a product at a time could
// merge only part of the group (e * e^B * e^L becoming e^(B + 1) * e^L, another id).
std::expected<PolyId, Error> monomials_product(Context &ctx, std::vector<PolyId> parts, Meter &meter) {
  SaturatingCount degree(0);
  for (const PolyId part : parts) {
    degree = degree + ctx.degree(part);
  }
  if (degree.exceeds(kMaxExponent)) {
    return meter.over("math.exponent", "exponent", degree, kMaxExponent, "a product of degree past 2^32 - 1");
  }
  MARBLE_TRY(sort, joined(ctx, parts, &meter));
  RawTerm raw{.coefficient = Rational(1)};
  for (const PolyId part : parts) {
    const Term &term = ctx.terms(part).front();
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(product_ops(raw.coefficient, term.coefficient), "a product"));
    raw.coefficient *= term.coefficient;
    if (raw.coefficient.numerator_bits() + raw.coefficient.denominator_bits() > meter.budget().number_bits) {
      return meter.over(
          "math.value-bits", knobName(Knob::number_bits),
          raw.coefficient.numerator_bits() + raw.coefficient.denominator_bits(), meter.budget().number_bits,
          std::format("a product has a coefficient of more than {} bits (the budget)", meter.budget().number_bits));
    }
    raw.factors.insert(raw.factors.end(), ctx.factors(term.monomial).begin(), ctx.factors(term.monomial).end());
  }
  return build_within(ctx, {std::move(raw)}, sort, &meter);
}

} // namespace marble::math::detail
