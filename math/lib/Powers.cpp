// Powers of polynomials of several terms (pow), in time linear in the output, where square-and-multiply costs about
// its square.
//
// In the exponent lattice (Lattice.h), p = sum_j c_j x^(v_j), and the terms of p^k lie on the sums of k of the v_j.
//   - When the v_j are affinely independent, distinct compositions a of k give distinct sums, so p^k has exactly
//     C(k + m - 1, m - 1) terms, each a single product: the multinomial theorem expands it, or it is refused at once
//     past the term budget.
//   - Otherwise the derivative recurrence (Recurrence.cpp), each term of the output in m steps, when k is past the
//     rank of the lattice and 2, and products when it is not (expand_power). When p's coefficients have one sign
//     nothing cancels, and the terms number at least k (m - 1) + 1, so a power past the term budget is refused before
//     it is built.

#include "marble/math/TraversalFrame.h"

#include <algorithm>
#include <bit>
#include <format>
#include <span>

#include "Powers.h"
#include "marble/math/PolynomialPower.h"

namespace marble::math::detail {
namespace {

// C(k + m - 1, m - 1), the number of compositions of k into m parts, as a count (Budget.h): exact below 2^128,
// saturated past it, where the product formula stops, since its partial products C(k + i, i) only grow.
SaturatingCount compositions(std::uint32_t k, std::size_t m) {
  Integer count(1);
  for (std::size_t i = 1; i < m; ++i) {
    count = divexact(count * Integer(static_cast<std::int64_t>(k + i)), Integer(static_cast<std::int64_t>(i)));
    if (!count_of(count).bitWidth().has_value()) {
      return SaturatingCount::pastAnyBudget();
    }
  }
  return count_of(count);
}

// (t_1 + ... + t_m)^k by the multinomial theorem: the sum over the compositions a of k of
// k! / (a_1! ... a_m!) prod_i t_i^(a_i), each a product of the terms' powers. A product's numerator and denominator are
// kept apart and reduced once, at its leaf: a common denominator of the terms would make every number larger.
class Multinomial {
public:
  Multinomial(Context *ctx, std::span<const Term> terms, std::uint32_t k) : ctx_(*ctx), terms_(terms), k_(k) {}

  std::expected<std::vector<Term>, Error> expand(Meter &meter) {
    for (std::size_t i = 0; i < terms_.size(); ++i) {
      MARBLE_RETURN_IF_ERROR(add_powers(i, meter));
    }
    MARBLE_RETURN_IF_ERROR(
        compose(0, k_, Fraction{.numerator = 1, .denominator = 1}, intern_monomial(ctx_, {}), meter));
    return std::move(out_);
  }

private:
  struct Fraction { // not reduced
    Integer numerator;
    Integer denominator;
  };
  struct Power {
    Fraction value;      // c_i^e, times the monomial's constant (from prime constants)
    MonomialId monomial; // the monomial with every exponent times e
  };

  // numerator * (x's numerator) / (denominator * x's denominator).
  static Fraction times(const Fraction &f, const Rational &x) {
    return {.numerator = f.numerator * x.numerator(), .denominator = f.denominator * x.denominator()};
  }

  // Appends t_i^e for e = 0 .. k.
  std::expected<void, Error> add_powers(std::size_t i, Meter &meter) {
    const Rational &c = terms_[i].coefficient;
    std::vector<Power> out;
    Fraction value{.numerator = 1, .denominator = 1};
    for (std::uint32_t e = 0; e <= k_; ++e) {
      const SaturatingCount products = product_ops(limbs(value.numerator.bits()), limbs(c.numerator_bits())) +
                                       product_ops(limbs(value.denominator.bits()), limbs(c.denominator_bits()));
      MARBLE_RETURN_IF_ERROR(meter.spend_ops(
          (SaturatingCount(ctx_.factors(terms_[i].monomial).size() + 2) * kStepOps) + products, "a multinomial power"));
      MARBLE_TRY(factors, scaled_factors(ctx_, terms_[i].monomial, e));
      MARBLE_TRY(monomial, canonical_monomial(ctx_, factors, &meter));
      out.push_back(Power{.value = times(value, monomial.coefficient), .monomial = monomial.monomial});
      value = times(value, c);
    }
    powers_.push_back(std::move(out));
    return {};
  }

  // The compositions extending one whose parts so far, all on terms before i, multiply to `value` times `product`
  // (multinomial coefficient included), and leave `rest` > 0. Each step gives the next term with a positive part its
  // part, so a node of this recursion is a composition of less than k into the first m - 1 terms, C(k + m - 2, m - 1)
  // of them, fewer than the C(k + m - 1, m - 1) leaves: stepping over the zero parts one at a time would visit about
  // m / k times as many when m > k.
  std::expected<void, Error> compose(std::size_t start, std::uint32_t remaining, const Fraction &rootValue,
                                     MonomialId rootProduct, Meter &meter) {
    struct Request {
      std::size_t i;
      std::uint32_t rest;
      const Fraction &value; // borrowed from the root or suspended parent
      MonomialId product;
    };
    using Walk = TraversalFrame<Request, std::expected<void, Error>>;
    return Walk::run(
        Request{.i = start, .rest = remaining, .value = rootValue, .product = rootProduct},
        [&](Request request) -> Walk {
          auto &[i, rest, value, product] = request;
          for (std::size_t j = i; j < terms_.size(); ++j) {
            const bool last = j + 1 == terms_.size(); // the last term takes all of the rest
            Integer choose(1);                        // C(rest, a)
            for (std::uint32_t a = last ? rest : 1; a <= rest; ++a) {
              if (!last) {
                choose = divexact(choose * Integer(static_cast<std::int64_t>(rest - a + 1)),
                                  Integer(static_cast<std::int64_t>(a)));
              }
              const Power &power = powers_[j][a];
              const SaturatingCount products =
                  product_ops(limbs(value.numerator.bits() + choose.bits()), limbs(power.value.numerator.bits())) +
                  product_ops(limbs(value.denominator.bits()), limbs(power.value.denominator.bits()));
              const std::uint64_t merged = ctx_.factors(product).size() + ctx_.factors(power.monomial).size();
              MARBLE_CO_RETURN_IF_ERROR(
                  meter.spend_ops((SaturatingCount(merged) * kExponentMergeOps) + kMultinomialTermOps + products,
                                  "a multinomial power"));
              MARBLE_CO_TRY(m, monomial_product(ctx_, product, power.monomial, meter));
              const Fraction child = times({.numerator = value.numerator * choose * power.value.numerator,
                                            .denominator = value.denominator * power.value.denominator},
                                           m.coefficient);
              if (a == rest) {
                MARBLE_CO_RETURN_IF_ERROR(meter.spend_ops(
                    gcd_ops(limbs(child.numerator.bits()), limbs(child.denominator.bits())) +
                        kBuiltLimbOps * (limbs(child.numerator.bits()) + limbs(child.denominator.bits())),
                    "a multinomial power"));
                Rational coefficient;
                MARBLE_CO_ASSIGN_OR_RETURN(coefficient, Rational::fraction(child.numerator, child.denominator));
                out_.push_back(Term{.coefficient = std::move(coefficient), .monomial = m.monomial});
              } else {
                MARBLE_CO_RETURN_IF_ERROR(
                    (co_await Request{.i = j + 1, .rest = rest - a, .value = child, .product = m.monomial}));
              }
            }
          }
          co_return {};
        });
  }

  Context &ctx_;
  std::span<const Term> terms_;
  std::uint32_t k_;
  std::vector<std::vector<Power>> powers_;
  std::vector<Term> out_;
};

std::uint64_t widest_coefficient(std::span<const Term> terms) {
  std::uint64_t widest = 0;
  for (const Term &term : terms) {
    widest = std::max<std::uint64_t>(widest, term.coefficient.numerator_bits() + term.coefficient.denominator_bits());
  }
  return widest;
}

SaturatingCount power_coefficient_bits(std::uint32_t exponent, std::uint64_t widest, std::size_t terms) {
  return exponent * (SaturatingCount(widest) + static_cast<std::uint64_t>(std::bit_width(terms)));
}

} // namespace

std::expected<void, Error> power_bits_within(std::uint32_t k, std::uint64_t widest, std::size_t m, Meter &meter) {
  const Budget &budget = meter.budget();
  const auto bits = power_coefficient_bits(k, widest, m);
  if (bits.exceeds(budget.number_bits)) {
    return meter.over("math.value-bits", knobName(Knob::number_bits), bits, budget.number_bits,
                      std::format("a power has a coefficient of more than {} bits (the budget)", budget.number_bits));
  }
  return {};
}

namespace {

bool expansion_is_compact(const Context &ctx, PolyId base, std::uint32_t exponent, const Budget &budget) {
  if (exponent <= 1) {
    return true;
  }
  if (ctx.degree(base) * exponent > kMaxExponent) {
    return false;
  }
  const auto terms = ctx.terms(base);
  if (terms.size() <= 1) {
    return true;
  }
  const auto bits = power_coefficient_bits(exponent, widest_coefficient(terms), terms.size());
  if (bits.exceeds(budget.number_bits)) {
    return false;
  }
  // An optional expansion must stay proportional to the description of the power. Every base term has a
  // coefficient and a monomial, and every monomial includes its written factors.
  SaturatingCount baseSize(0);
  for (const Term &term : terms) {
    baseSize = baseSize + 2 + ctx.factors(term.monomial).size();
  }
  // Count every multinomial term even when some would combine: doing the expansion to find out can cost more.
  const auto written = baseSize * (1U + std::bit_width(exponent));
  const auto termsAllowed = written.atMost(budget.value_size).value_or(budget.value_size);
  return !compositions(exponent, terms.size()).exceeds(termsAllowed);
}

} // namespace

std::expected<PolyId, Error> compact_power_within(Context &ctx, PolyId base, std::uint32_t exponent, Meter &meter) {
  if (expansion_is_compact(ctx, base, exponent, meter.budget())) {
    return pow_within(ctx, base, exponent, meter);
  }
  const auto literal = ctx.constant(Rational(exponent));
  return opaque_symbol(ctx, ctx.sort(base) == Sort::index ? OpaqueOp::pow : OpaqueOp::spow, {base, literal}, {});
}

std::expected<PolyId, Error> expand_power(Context &ctx, PolyId base, std::uint32_t k, Meter &meter) {
  const Budget &budget = meter.budget();
  const std::span<const Term> terms = ctx.terms(base); // stable: the arenas are deques (Store.h)
  const std::size_t m = terms.size();
  MARBLE_RETURN_IF_ERROR(power_bits_within(k, widest_coefficient(terms), m, meter));
  Lattice lattice(&ctx);
  std::vector<Vector> vectors; // a term's monomial, a point (powers whose constants are near merge in the sum, so
                               // the count of distinct points is a bound: it only refuses earlier near the nodes)
  for (const Term &term : terms) {
    MARBLE_TRY(v, lattice.vector_of(term.monomial));
    vectors.push_back(v);
  }
  MARBLE_TRY(basis, pivots(differences(vectors), meter));
  const std::size_t rank = basis.size();
  std::expected<std::vector<Term>, Error> out;
  if (rank == m - 1) {
    if (const SaturatingCount count = compositions(k, m); count.exceeds(budget.value_size)) {
      return meter.over("math.nodes", knobName(Knob::value_size), count, budget.value_size,
                        std::format("a power has C({}, {}) terms, more than {} nodes (the budget)",
                                    std::uint64_t{k} + m - 1, m - 1, budget.value_size));
    }
    out = Multinomial(&ctx, terms, k).expand(meter);
  } else {
    // With coefficients of one sign nothing cancels: the terms of p^k are the sums of k of its m vectors, and along a
    // grading that tells those apart they take at least k (m - 1) + 1 values (|kB| >= k (|B| - 1) + 1 for a set B of
    // integers), each a term of its own.
    const bool one_sign = std::ranges::all_of(
        terms, [&](const Term &t) { return t.coefficient.sign() == terms.front().coefficient.sign(); });
    const SaturatingCount needed = SaturatingCount(k) * (m - 1) + 1;
    if (one_sign && needed.exceeds(budget.value_size)) {
      return meter.over("math.nodes", knobName(Knob::value_size), needed, budget.value_size,
                        std::format("a power has at least {} terms, more than {} nodes (the budget)",
                                    needed.decimal().value_or("more"), budget.value_size));
    }
    // The derivative recurrence costs m steps a point of p^k it meets, and p^(k - 1) * p as many a term of p^(k - 1).
    // With r the rank of the lattice, sums of at most k of r independent vectors number C(k + r, r), (k + r) / k times
    // those of k - 1: the recurrence is the cheaper when k > r, and products, all the way down, when the output at
    // least doubles. At k = 2 the product is m^2 term products, and the recurrence meets every sum of two of the m
    // vectors, at least 2m - 1 of them (|B + B| >= 2|B| - 1 in an ordered group), each m cursor steps of about a term
    // product's cost: products again.
    if (k == 2 || k <= rank) {
      PolyId power = base;
      for (std::uint32_t i = 1; i < k; ++i) {
        MARBLE_ASSIGN_OR_RETURN(power, mul_within(ctx, power, base, meter));
      }
      return power;
    }
    out = expand_by_recurrence(lattice, terms, vectors, basis, k, meter);
  }
  if (!out.has_value()) {
    return std::unexpected(std::move(out).error());
  }
  return sum_terms(ctx, *std::move(out), ctx.sort(base), &meter); // within the nodes budget (intern_poly)
}

} // namespace marble::math::detail

namespace marble::math {

std::expected<std::optional<PolyId>, Error> expand_power_if_compact(Context &ctx, PolyId base, std::uint32_t exponent) {
  return detail::metered(ctx, [&]() -> std::expected<std::optional<PolyId>, Error> {
    auto &meter = detail::meter_of(ctx);
    if (!detail::expansion_is_compact(ctx, base, exponent, meter.budget())) {
      return std::nullopt;
    }
    MARBLE_TRY(value, detail::pow_within(ctx, base, exponent, meter));
    return value;
  });
}

} // namespace marble::math
