// The symbol's supremum, exactly (Circulant.h): the stencil as integer polynomials, and the maximum of |ĉ|² over
// [−1, 1] in x = cos θ, which lies at an endpoint or a real root of its derivative; candidates are compared in qqbar.

#include <bit>
#include <format>
#include <limits>
#include <numeric>

#include <flint/arb.h>
#include <flint/arb_fmpz_poly.h>
#include <flint/fmpz_poly.h>

#include "CirculantInternal.h"
#include "Cost.h"
#include "Metered.h"
#include "marble/math/CheckForCompilationStop.h"

namespace marble::math::circulant {

enum class StencilPowers : std::uint8_t { written, reduced };

static std::expected<std::optional<Prepared>, Error> prepare(const ExactExprs &x, const Stencil &stencil,
                                                             StencilPowers powers) {
  if (stencil.terms.empty()) {
    return std::optional<Prepared>();
  }
  detail::Meter &meter = detail::meter_of(x.context());
  MARBLE_RETURN_IF_ERROR(
      meter.spend_ops(SaturatingCount(stencil.terms.size()) * detail::kCompareOps, "checking stencil offsets"));
  // Strictly ascending offsets give positive differences.
  for (std::size_t i = 0; i < stencil.terms.size(); ++i) {
    if (stencil.terms[i].second.is_zero() || (i > 0 && stencil.terms[i - 1].first >= stencil.terms[i].first)) {
      return fail(ErrorCode::misuse, "a stencil's offsets ascend, each with a coefficient that is not 0");
    }
  }
  Prepared out;
  out.shift = stencil.terms.front().first;
  // The offsets ascend, so unsigned subtraction gives their exact nonnegative difference.
  out.span = static_cast<std::uint64_t>(stencil.terms.back().first) - static_cast<std::uint64_t>(out.shift);
  // FLINT uses a signed polynomial length. The last offset needs index span in a polynomial of length span + 1.
  constexpr auto maximumSpan = static_cast<std::uint64_t>(std::numeric_limits<slong>::max()) - 1;
  if (out.span > maximumSpan) {
    return meter.over("math.symbol-index", "stencil polynomial indices", out.span, maximumSpan,
                      "a stencil whose polynomial length is past the fixed representable limit", std::nullopt,
                      BudgetRemedy::fixed("stencil polynomial indices"));
  }
  if (out.span > meter.budget().stencil_span) {
    return meter.over("math.symbol-span", knobName(Knob::stencil_span), out.span, meter.budget().stencil_span,
                      std::format("a stencil whose offsets span more than the {} limit", knobName(Knob::stencil_span)));
  }
  const auto difference = [&](std::int64_t offset) {
    return static_cast<std::uint64_t>(offset) - static_cast<std::uint64_t>(out.shift);
  };
  std::uint64_t stride = 1;
  if (powers == StencilPowers::reduced && out.span != 0) {
    // A common shift drops out of the modulus, and z -> z^stride is onto on the unit circle.
    // Factor the common stride only for the certificate. The circuit still uses the written offset differences.
    stride = out.span;
    for (const auto &[offset, coefficient] : stencil.terms) {
      if (stride == 1) {
        break;
      }
      MARBLE_RETURN_IF_ERROR(meter.spend_ops(detail::gcd_ops(1, 1), "finding a certificate stencil's stride"));
      stride = std::gcd(stride, difference(offset));
    }
    out.span /= stride;
  }
  const auto checkWork = [&](SaturatingCount ops) -> std::expected<void, Error> {
    if (!meter.fits_ops(ops, "preparing a stencil's dense polynomials")) {
      return std::unexpected(*meter.refusal());
    }
    return {};
  };
  MARBLE_RETURN_IF_ERROR(checkWork(detail::symbol_prepare_ops(out.span, 1)));
  out.scale = Integer(1);
  for (const auto &[offset, coefficient] : stencil.terms) {
    const auto scaleLimbs = detail::limbs(out.scale.bits());
    const auto denominatorLimbs = detail::limbs(coefficient.denominator_bits());
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(detail::gcd_ops(scaleLimbs, denominatorLimbs) +
                                               detail::division_ops(scaleLimbs, denominatorLimbs) +
                                               detail::product_ops(scaleLimbs, denominatorLimbs) +
                                               (SaturatingCount(scaleLimbs) + denominatorLimbs) * detail::kBuiltLimbOps,
                                           "clearing the stencil's denominators"));
    out.scale = lcm(out.scale, coefficient.denominator());
  }
  std::vector<Integer> scaled;
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(SaturatingCount(stencil.terms.size()) * detail::kVectorEntryOps,
                                         "allocating stencil coefficients"));
  scaled.reserve(stencil.terms.size());
  std::uint64_t bits = 1;
  for (const auto &[offset, coefficient] : stencil.terms) {
    const auto scaleLimbs = detail::limbs(out.scale.bits());
    const auto numeratorLimbs = detail::limbs(coefficient.numerator_bits());
    const auto denominatorLimbs = detail::limbs(coefficient.denominator_bits());
    const SaturatingCount productLimbs = SaturatingCount(scaleLimbs) + numeratorLimbs;
    MARBLE_RETURN_IF_ERROR(
        meter.spend_ops(detail::product_ops(scaleLimbs, numeratorLimbs) +
                            detail::product_ops(productLimbs, SaturatingCount(denominatorLimbs)) * 2 +
                            (productLimbs + denominatorLimbs) * detail::kBuiltLimbOps,
                        "scaling the stencil's coefficients"));
    scaled.push_back(divexact(coefficient.numerator() * out.scale, coefficient.denominator()));
    bits = std::max(bits, scaled.back().bits());
  }
  const SaturatingCount ops = detail::symbol_prepare_ops(out.span, bits);
  MARBLE_RETURN_IF_ERROR(checkWork(ops));
  MARBLE_RETURN_IF_ERROR(meter.spend_ops(ops, "a stencil's polynomials"));
  for (std::size_t i = 0; i < scaled.size(); ++i) {
    MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
    const auto offset = static_cast<slong>(difference(stencil.terms[i].first) / stride);
    fmpz_poly_set_coeff_fmpz(out.c.get(), offset, scaled[i].raw());
  }
  // c̃_(L−j) = ε·c̃_j for every j: the sum (ε = −1) or the difference (ε = +1) of each pair is 0
  for (const int sign : {1, -1}) {
    bool all = true;
    Integer gap;
    for (std::uint64_t j = 0; j <= out.span && all; ++j) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
      const fmpz *a = fmpz_poly_get_coeff_ptr(out.c.get(), static_cast<slong>(j));
      const fmpz *b = fmpz_poly_get_coeff_ptr(out.c.get(), static_cast<slong>(out.span - j));
      sign > 0 ? fmpz_sub(gap.raw(), a, b) : fmpz_add(gap.raw(), a, b);
      all = gap.is_zero();
    }
    if (all) {
      out.symmetry = sign;
      break;
    }
  }
  // b_k = Σ_j c̃_j c̃_(j+k); Q̃ = b₀ + 2 Σ b_k T_k
  detail::IntPoly chebyshev;
  Integer b;
  for (std::uint64_t k = 0; k <= out.span; ++k) {
    fmpz_zero(b.raw());
    for (std::uint64_t j = 0; j + k <= out.span; ++j) {
      MARBLE_RETURN_IF_ERROR(check_for_compilation_stop(meter));
      fmpz_addmul(b.raw(), fmpz_poly_get_coeff_ptr(out.c.get(), static_cast<slong>(j)),
                  fmpz_poly_get_coeff_ptr(out.c.get(), static_cast<slong>(j + k)));
    }
    if (k == 0) {
      fmpz_poly_set_fmpz(chebyshev.get(), b.raw());
      fmpz_poly_add(out.q.get(), out.q.get(), chebyshev.get());
      continue;
    }
    fmpz_poly_chebyshev_t(chebyshev.get(), k);
    fmpz_mul_2exp(b.raw(), b.raw(), 1);
    fmpz_poly_scalar_addmul_fmpz(out.q.get(), chebyshev.get(), b.raw());
  }
  return std::optional(std::move(out));
}

std::expected<std::optional<Prepared>, Error> prepare(const ExactExprs &x, const Stencil &stencil) {
  return prepare(x, stencil, StencilPowers::written);
}

std::expected<void, Error> spend(const ExactExprs &x, SaturatingCount ops, std::string_view what) {
  return detail::meter_of(x.context()).spend_ops(ops, what);
}

static std::expected<std::vector<Qqbar>, Error> critical_points(const ExactExprs &x, const Prepared &p) {
  const auto degree = static_cast<std::uint64_t>(p.q.degree());
  const auto width = detail::limbs(poly_bits(p.q));
  MARBLE_RETURN_IF_ERROR(spend(x, (SaturatingCount(degree) + 1) * (SaturatingCount(width) + detail::kVectorEntryOps),
                               "preparing a symbol's critical points and endpoints"));
  detail::IntPoly slope;
  fmpz_poly_derivative(slope.get(), p.q.get());
  std::vector<Qqbar> points(2);
  qqbar_set_si(points[0].get(), 1);
  qqbar_set_si(points[1].get(), -1);
  if (slope.degree() >= 1) {
    const std::uint64_t slopeBits = poly_bits(slope);
    MARBLE_RETURN_IF_ERROR(
        spend(x, detail::algebraic_roots_ops(degree - 1, slopeBits), "the critical points of a symbol"));
    for (LocatedRoot &root : locate_roots(slope)) {
      if (qqbar_is_real(root.value.get()) != 0 && qqbar_cmp_re(root.value.get(), points[0].get()) < 0 &&
          qqbar_cmp_re(root.value.get(), points[1].get()) > 0) {
        points.push_back(std::move(root.value));
      }
    }
  }
  return points;
}

std::expected<Qqbar, Error> peak(const ExactExprs &x, const Prepared &p) {
  MARBLE_TRY(points, critical_points(x, p));
  const auto degree = static_cast<std::uint64_t>(p.q.degree());
  std::vector<Qqbar> candidates;
  candidates.reserve(points.size());
  for (const Qqbar &at : points) {
    const std::uint64_t d = degree_of(at.get());
    const std::uint64_t h = height_of(at.get());
    if (d > 1) {
      MARBLE_RETURN_IF_ERROR(
          spend(x, SaturatingCount(degree) * detail::algebraic_binary_ops(d, d, h, h), "a symbol at a critical point"));
    }
    Qqbar value;
    qqbar_evaluate_fmpz_poly(value.get(), p.q.get(), at.get());
    candidates.push_back(std::move(value));
  }
  std::size_t best = 0;
  for (std::size_t i = 1; i < candidates.size(); ++i) {
    if (qqbar_cmp_re(candidates[i].get(), candidates[best].get()) > 0) {
      best = i;
    }
  }
  return std::move(candidates[best]);
}

SymbolSupremum supremum_of(ExactExprs &x, const Prepared &p, const Qqbar &peak) {
  const Integer square = p.scale * p.scale;
  Qqbar a2;
  qqbar_div_fmpz(a2.get(), peak.get(), square.raw());
  const XId squared = x.algebraic().node(std::move(a2));
  return SymbolSupremum{.alpha = x.sqrt(squared), .squared = squared};
}

} // namespace marble::math::circulant

namespace marble::math {

std::expected<std::pair<Rational, Rational>, Error> symbol_supremum_bounds(const ExactExprs &x, const Stencil &stencil,
                                                                           std::uint64_t bits) {
  using Bounds = std::pair<Rational, Rational>;
  MARBLE_TRY(prepared, circulant::prepare(x, stencil, circulant::StencilPowers::reduced));
  if (!prepared) {
    return Bounds{};
  }
  MARBLE_TRY(points, circulant::critical_points(x, *prepared));
  auto &meter = detail::meter_of(x.context());
  const auto terms = static_cast<std::uint64_t>(prepared->q.degree()) + 1;
  const auto coefficientBits = circulant::poly_bits(prepared->q);
  const auto scaleLimbs = detail::limbs(prepared->scale.bits());
  // The abscissae lie in [-1, 1]. Horner's intermediates there have magnitude at most
  // terms * 2^coefficientBits, and its error bound gains at most another factor of terms.
  // Start with these bits of headroom and verify the relative precision on the actual enclosure.
  auto workingBits = SaturatingCount(bits) + coefficientBits + std::uint64_t{2} * std::bit_width(terms) + 4;
  using Ball = detail::Owned<arb_struct, arb_init, arb_clear>;
  using Float = detail::Owned<arf_struct, arf_init, arf_clear>;
  Ball argument;
  Ball value;
  Float low;
  Float high;
  Float end;
  Float width;
  while (true) {
    const auto precision = workingBits.atMost(std::numeric_limits<slong>::max());
    const auto limbs = detail::limbs(workingBits);
    MARBLE_RETURN_IF_ERROR(meter.spend_ops(detail::product_ops(limbs, limbs) * terms * points.size() +
                                               (SaturatingCount(terms) + points.size()) * limbs,
                                           "enclosing the symbol at its critical points"));
    if (!precision) {
      return meter.work_refusal("the precision of a symbol's supremum");
    }
    const auto prec = static_cast<slong>(*precision);
    arf_zero(low.get());
    arf_zero(high.get());
    for (const Qqbar &point : points) {
      qqbar_get_arb(argument.get(), point.get(), prec);
      arb_fmpz_poly_evaluate_arb(value.get(), prepared->q.get(), argument.get(), prec);
      arb_get_lbound_arf(end.get(), value.get(), prec);
      if (arf_cmp(end.get(), low.get()) > 0) {
        arf_set(low.get(), end.get());
      }
      arb_get_ubound_arf(end.get(), value.get(), prec);
      if (arf_cmp(end.get(), high.get()) > 0) {
        arf_set(high.get(), end.get());
      }
    }
    // The largest lower end is a lower bound on the maximum, and the largest upper end an upper bound.
    // Compare the width with low · 2^-bits without forming a power of two.
    arf_sub(width.get(), high.get(), low.get(), prec, ARF_RND_CEIL);
    arf_mul_2exp_si(width.get(), width.get(), static_cast<slong>(bits));
    if (arf_cmp(width.get(), low.get()) <= 0) {
      const auto endpointLimbs = detail::limbs(workingBits + coefficientBits + std::bit_width(terms));
      MARBLE_RETURN_IF_ERROR(
          meter.spend_ops(endpointLimbs * 2 + detail::product_ops(scaleLimbs, scaleLimbs) +
                              detail::product_ops(endpointLimbs, SaturatingCount(scaleLimbs) * 2) * 2,
                          "rounding the supremum of a symbol outwards"));
      Bounds result;
      arf_get_fmpq(result.first.raw(), low.get());
      arf_get_fmpq(result.second.raw(), high.get());
      const Rational square(prepared->scale * prepared->scale);
      return Bounds{*divide(result.first, square), *divide(result.second, square)};
    }
    workingBits = workingBits * 2;
  }
}

} // namespace marble::math
