// The largest root of the characteristic polynomial of a symmetric matrix of rationals (TopRoot.h). FLINT factors the
// polynomial over Q; a certified ball around each factor's largest root (largestRoot) tells which factor holds the
// overall largest, and a factor of degree 1 or 2 gives it exactly. The bound A is √λ itself where λ is a rational
// square; otherwise, or on request, it is the root's ball square-rooted and rounded up to a rational of τ + 2 bits,
// checked to lie below √λ·(1 + 2^−τ) by the same balls.

#include "TopRoot.h"

#include <algorithm>
#include <format>

#include <flint/arb.h>
#include <flint/arb_poly.h>
#include <flint/fmpq_mat.h>
#include <flint/fmpz_poly_factor.h>

#include "ExactDecider.h"
#include "Flint.h"
#include "Metered.h"

namespace marble::math::detail {
namespace {

// Owners of the FLINT values this file uses, freed on every return path.
using RealBall = Owned<arb_struct, arb_init, arb_clear>;
using Float = Owned<arf_struct, arf_init, arf_clear>;
using Factors = Owned<fmpz_poly_factor_struct, fmpz_poly_factor_init, fmpz_poly_factor_clear>;
using ArbPoly = Owned<arb_poly_struct, arb_poly_init, arb_poly_clear>;

// The characteristic polynomial of g (symmetric, or similar to a symmetric matrix).
IntPoly characteristic(const std::vector<std::vector<Rational>> &g) {
  const auto n = static_cast<slong>(g.size());
  fmpq_mat_t matrix;
  fmpq_mat_init(matrix, n, n);
  for (slong i = 0; i < n; ++i) {
    for (slong j = 0; j < n; ++j) {
      fmpq_set(fmpq_mat_entry(matrix, i, j), g[i][j].raw());
    }
  }
  IntPoly out;
  fmpz_poly_fit_length(out.get(), n + 1);
  Integer denominator;
  _fmpq_mat_charpoly(out.get()->coeffs, denominator.raw(), matrix);
  _fmpz_poly_set_length(out.get(), n + 1);
  _fmpz_poly_normalise(out.get());
  fmpq_mat_clear(matrix);
  return out;
}

// The sign changes of p's coefficients, zeros skipped.
std::uint64_t variations(const fmpz_poly_struct *p) {
  std::uint64_t out = 0;
  int last = 0;
  for (slong k = 0; k < fmpz_poly_length(p); ++k) {
    const int sign = fmpz_sgn(p->coeffs + k);
    if (sign != 0 && last != 0 && sign != last) {
      ++out;
    }
    last = sign != 0 ? sign : last;
  }
  return out;
}

// The roots of f above c = m·2^e, exactly: Descartes' rule of signs on f(c + y), exact for a polynomial whose roots
// are all real. f(c + y) up to positive factors: K(t) = Σ f_i·2^(−e(d − i))·t^i shifted by m where e < 0 (y = 2^e·t),
// f shifted by m·2^e where e ≥ 0. Charged as the shift's d² products of the coefficients' size by m's.
std::expected<std::uint64_t, Error> rootsAbove(const fmpz_poly_struct *f, const arf_t c, Meter &meter) {
  Integer m;
  Integer e;
  arf_get_fmpz_2exp(m.raw(), e.raw(), c);
  const std::optional<std::int64_t> exponent = e.as_int64_safe_to_add();
  if (!exponent.has_value()) {
    return internal_error("a root's estimate has a 64-bit exponent");
  }
  const slong d = fmpz_poly_degree(f);
  IntPoly scaled;
  fmpz_poly_set(scaled.get(), f);
  Integer shift = m;
  // the scaling's bits, checked against the bits budget before any number is made: a coefficient of f takes |e|·(d - i)
  // more bits below 1, at most |e|·d
  const auto scale = static_cast<std::uint64_t>(*exponent < 0 ? -*exponent : *exponent);
  const SaturatingCount scaled_bits = SaturatingCount(scale) * static_cast<std::uint64_t>(*exponent < 0 ? d : 1);
  if (scaled_bits.exceeds(meter.budget().number_bits)) {
    return meter.over("math.value-bits", knobName(Knob::number_bits), scaled_bits, meter.budget().number_bits,
                      "a root's estimate scaled past the bits budget");
  }
  if (*exponent >= 0) {
    fmpz_mul_2exp(shift.raw(), m.raw(), static_cast<ulong>(scale));
  } else {
    for (slong i = 0; i < d; ++i) {
      fmpz_mul_2exp(scaled.get()->coeffs + i, scaled.get()->coeffs + i, scale * static_cast<ulong>(d - i));
    }
  }
  const auto n = static_cast<std::uint64_t>(d) + 1;
  // its coefficients grow to their bits and n bits(shift) more
  const SaturatingCount width =
      (SaturatingCount(n) * shift.bits()) + static_cast<std::uint64_t>(std::abs(fmpz_poly_max_bits(scaled.get())));
  MARBLE_RETURN_IF_ERROR(
      meter.spend_ops(SaturatingCount(n) * n * product_ops(limbs(width), SaturatingCount(limbs(shift.bits()))),
                      "a characteristic polynomial's shift"));
  IntPoly moved;
  fmpz_poly_taylor_shift(moved.get(), scaled.get(), shift.raw());
  return variations(moved.get());
}

// The largest real root of an irreducible f, all of whose roots are real, as a ball [lo, hi] of relative width at most
// 2^−target, into `out`. Newton's iteration from above every root (FLINT's bound) decreases to the largest root without
// resolving the others, whose isolation would be most of a full root finder's work; the bracket is certified exactly
// by Descartes' rule: no root above hi, at least one above lo. Each step is charged before it runs (Horner's 2d
// products at the precision); the precision doubles while the iterate is not certified, undecided past `most` bits.
std::expected<void, Error> largestRoot(const fmpz_poly_struct *f, slong target, arb_t out, Meter &meter,
                                       std::uint64_t most) {
  const slong degree = fmpz_poly_degree(f);
  if (degree == 1) { // −c0/c1, exactly
    Rational c0;
    Rational c1;
    fmpz_poly_get_coeff_fmpz(fmpq_numref(c0.raw()), f, 0);
    fmpz_poly_get_coeff_fmpz(fmpq_numref(c1.raw()), f, 1);
    MARBLE_TRY(root, divide(-c0, c1));
    arb_set_fmpq(out, root.raw(), target);
    return {};
  }
  Integer bound;
  fmpz_poly_bound_roots(bound.raw(), f);
  const auto d = static_cast<std::uint64_t>(degree);
  const SaturatingCount steps =
      SaturatingCount(d) * (SaturatingCount(bound.bits()) + static_cast<std::uint64_t>(target));
  const std::uint64_t precisionLimit = std::min<std::uint64_t>(most, std::numeric_limits<slong>::max());
  std::uint64_t prec = 2 * static_cast<std::uint64_t>(target);
  for (; prec <= precisionLimit; prec *= 2) {
    const auto bits = static_cast<slong>(prec);
    ArbPoly poly;
    arb_poly_set_fmpz_poly(poly.get(), f, bits);
    RealBall x;
    arb_set_fmpz(x.get(), bound.raw());
    arb_add_ui(x.get(), x.get(), 1, bits); // above every root
    RealBall value;
    RealBall slope;
    RealBall step;
    bool converged = false;
    // the far phase shrinks x − λ by at least 1 − 1/d a step, then quadratically: d·(bits of the bound + target)
    for (std::uint64_t k = 0; steps.exceeds(k) && !converged; ++k) {
      MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(2 * d) * product_ops(limbs(prec), limbs(prec)),
                                             "a characteristic polynomial's largest root"));
      arb_poly_evaluate2(value.get(), slope.get(), poly.get(), x.get(), bits);
      if (arb_contains_zero(slope.get()) != 0) {
        break; // the precision does not resolve f′ here
      }
      arb_div(step.get(), value.get(), slope.get(), bits);
      arb_sub(x.get(), x.get(), step.get(), bits);
      arb_get_mid_arb(x.get(), x.get());
      RealBall scale;
      arb_mul_2exp_si(scale.get(), x.get(), -(target + 8));
      arb_abs(scale.get(), scale.get());
      arb_abs(step.get(), step.get());
      converged = arb_le(step.get(), scale.get()) != 0;
    }
    if (!converged) {
      continue;
    }
    Float lo;
    Float hi;
    Float width;
    arf_abs(width.get(), arb_midref(x.get()));
    arf_mul_2exp_si(width.get(), width.get(), -(target + 2));
    arf_sub(lo.get(), arb_midref(x.get()), width.get(), ARF_PREC_EXACT, ARF_RND_DOWN);
    arf_add(hi.get(), arb_midref(x.get()), width.get(), ARF_PREC_EXACT, ARF_RND_UP);
    MARBLE_TRY(aboveHi, rootsAbove(f, hi.get(), meter));
    MARBLE_TRY(aboveLo, rootsAbove(f, lo.get(), meter));
    if (aboveHi == 0 && aboveLo > 0) { // the largest root in (lo, hi]
      arb_set_interval_arf(out, lo.get(), hi.get(), bits);
      return {};
    }
  }
  return refuse_undecided("math.unseparated-roots",
                          std::format("the largest root of a factor of degree {} of a characteristic polynomial is not "
                                      "certified within {} bits",
                                      degree, most),
                          prec <= static_cast<std::uint64_t>(std::numeric_limits<slong>::max())
                              ? BudgetRemedy::forSetting(knobName(Knob::number_bits), most, std::to_string(prec))
                              : BudgetRemedy{.kind = BudgetRemedy::Kind::fixed,
                                             .limit = "root precision",
                                             .need = std::to_string(prec),
                                             .maximum = std::numeric_limits<slong>::max()});
}

// √q where q is a rational square (b = 0, a ≥ 0 a square of a rational), else none.
std::optional<Rational> rationalSqrt(const Quadratic &q) {
  if (!q.b.is_zero() || q.a.sign() < 0 || fmpz_is_square(fmpq_numref(q.a.raw())) == 0 ||
      fmpz_is_square(fmpq_denref(q.a.raw())) == 0) {
    return std::nullopt;
  }
  Integer p;
  Integer r;
  fmpz_sqrt(p.raw(), fmpq_numref(q.a.raw()));
  fmpz_sqrt(r.raw(), fmpq_denref(q.a.raw()));
  return *Rational::fraction(p, r); // r > 0, since q's denominator is positive
}

// An arf's exact value, mantissa·2^exponent.
std::expected<Rational, Error> ofArf(const arf_t value) {
  Integer mantissa;
  Integer exponent;
  arf_get_fmpz_2exp(mantissa.raw(), exponent.raw(), value);
  const std::optional<std::int64_t> e = exponent.as_int64_safe_to_add();
  if (!e.has_value()) {
    return internal_error("a singular value's exponent fits 64 bits");
  }
  return times_prime_power(Rational(mantissa), Integer(2), *e);
}

} // namespace

std::uint64_t limbs(const std::vector<std::vector<Rational>> &m) {
  std::uint64_t out = 1;
  for (const std::vector<Rational> &row : m) {
    for (const Rational &q : row) {
      out = std::max<std::uint64_t>(out, fmpz_size(fmpq_numref(q.raw())) + fmpz_size(fmpq_denref(q.raw())));
    }
  }
  return out;
}

std::expected<TopRoot, Error> top_root(const Context &ctx, const std::vector<std::vector<Rational>> &g,
                                       bool bound_always, SaturatingCount characteristic_ops) {
  return top_root(ctx, std::span(&g, 1), bound_always, characteristic_ops);
}

std::expected<TopRoot, Error> top_root(const Context &ctx, std::span<const std::vector<std::vector<Rational>>> blocks,
                                       bool bound_always, SaturatingCount characteristic_ops) {
  Meter &meter = meter_of(ctx);
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(characteristic_ops, "a characteristic polynomial"));
  Factors owned;
  fmpz_poly_factor_struct *factors = owned.get();
  std::size_t n = 0;
  SaturatingCount ballWork(0);
  for (const auto &block : blocks) {
    n += block.size();
    ballWork = ballWork + SaturatingCount(block.size()) * block.size();
    const IntPoly p = characteristic(block);
    Factors factored;
    fmpz_poly_factor(factored.get(), p.get());
    // Separate factors can occur in several blocks; the root isolation only needs each one once.
    for (slong k = 0; k < factored.get()->num; ++k) {
      fmpz_poly_factor_insert(factors, factored.get()->p + k, 1);
    }
  }
  const std::uint64_t tau = ctx.budget().tau;
  std::optional<TopRoot> out;
  for (const std::int64_t bits : kEnclosureBits) {
    if (static_cast<std::uint64_t>(bits) < tau + 2) {
      continue;
    }
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(ballWork * static_cast<std::uint64_t>(bits), "the roots' balls"));
    std::vector<RealBall> tops(static_cast<std::size_t>(factors->num));
    slong best = 0;
    for (slong k = 0; k < factors->num; ++k) {
      MARBLE_RETURN_IF_ERROR(largestRoot(factors->p + k, bits, tops[k].get(), meter, ctx.budget().number_bits));
      if (arb_gt(tops[k].get(), tops[best].get()) != 0) {
        best = k;
      }
    }
    bool separated = true;
    for (slong k = 0; k < factors->num; ++k) {
      separated = separated && (k == best || arb_gt(tops[best].get(), tops[k].get()) != 0);
    }
    if (!separated) {
      continue;
    }
    if (arb_is_negative(tops[best].get()) != 0) {
      return fail(ErrorCode::misuse,
                  "the largest eigenvalue of a matrix that is not positive semidefinite is negative");
    }
    const fmpz_poly_struct *f = factors->p + best;
    const auto coefficient = [&](slong k) {
      Integer c;
      fmpz_poly_get_coeff_fmpz(c.raw(), f, k);
      return Rational(c);
    };
    const slong degree = fmpz_poly_degree(f);
    TopRoot found;
    if (degree == 1) { // c1·λ + c0
      MARBLE_TRY(root, divide(-coefficient(0), coefficient(1)));
      found.exact = QuadraticField::of(root);
    } else if (degree == 2) { // c2·λ² + c1·λ + c0: the larger root, (−c1 + sign(c2)·√D) / (2·c2)
      const Rational c2 = coefficient(2);
      const Rational c1 = coefficient(1);
      const Rational disc = c1 * c1 - Rational(4) * c2 * coefficient(0);
      MARBLE_TRY(a, divide(-c1, Rational(2) * c2));
      MARBLE_TRY(b, divide(Rational(c2.sign()), Rational(2) * c2));
      found.delta = disc.numerator();
      found.exact = Quadratic{.a = a, .b = b};
    }
    const std::optional<Rational> root = found.exact ? rationalSqrt(*found.exact) : std::nullopt;
    if (root.has_value()) { // λ a rational square (0 among them): A = √λ itself
      found.sqrt_bound = root;
    } else if (!found.exact.has_value() || bound_always) { // A: √λ's ball rounded up to τ + 2 bits, below √λ·(1 + 2^−τ)
      RealBall sigma;
      arb_sqrtpos(sigma.get(), tops[best].get(), bits);
      Float upper;
      arb_get_ubound_arf(upper.get(), sigma.get(), bits);
      arf_set_round(upper.get(), upper.get(), static_cast<slong>(tau + 2), ARF_RND_CEIL);
      RealBall limit;
      arb_mul_2exp_si(limit.get(), sigma.get(), -static_cast<slong>(tau));
      arb_add(limit.get(), limit.get(), sigma.get(), bits);
      RealBall a;
      arb_set_arf(a.get(), upper.get());
      if (arb_lt(a.get(), limit.get()) == 0) {
        continue;
      }
      MARBLE_TRY(bound, ofArf(upper.get()));
      found.sqrt_bound = bound;
    }
    out = std::move(found);
    break;
  }
  if (!out.has_value()) {
    return refuse_undecided("math.unseparated-roots",
                            std::format("no ball at {} bits separates the largest root of the characteristic "
                                        "polynomial of a {} × {} matrix",
                                        kEnclosureBits.back(), n, n),
                            BudgetRemedy::fixed("root enclosure precision"));
  }
  return *std::move(out);
}

} // namespace marble::math::detail
