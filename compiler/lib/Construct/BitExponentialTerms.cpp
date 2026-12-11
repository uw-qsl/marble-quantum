#include "Construct/BitExponentialTerms.h"

#include "marble/Support/Check.h"

namespace marble::declaration {
namespace {

// The weights on the one branches of a register of fixed width, none where its width is a parameter.
std::optional<std::vector<math::XId>> geometric_one_weights(math::ExactExprs &exact, math::XId base, math::XId step,
                                                            math::XId width) {
  const auto bits = exact.rational(width);
  if (!bits)
    return {};
  std::vector<math::XId> ones;
  for (std::int64_t bit = 0; math::Rational(bit) < *bits; ++bit) {
    const auto power = exact.number(math::Rational(math::power2(static_cast<std::uint64_t>(bit))));
    ones.push_back(exact.pow_open(base, exact.mul(step, power)));
  }
  return ones;
}

math::XId product_of_branch_maxima(math::ExactExprs &exact, const std::optional<std::vector<math::XId>> &one_weights,
                                   math::XId ratio, math::XId width) {
  const auto one = exact.number(math::Rational(1));
  if (one_weights) {
    std::vector<math::XId> maxima;
    maxima.reserve(one_weights->size());
    for (const auto weight : *one_weights)
      maxima.push_back(exact.max(one, exact.abs(weight)));
    return exact.mul(maxima);
  }
  const auto codes = exact.pow(exact.number(math::Rational(2)), width);
  return exact.pow(exact.max(one, exact.abs(ratio)), exact.sub(codes, one));
}

} // namespace

std::optional<BitExponentialTerms> bit_exponential_terms(const EntryRegisters &registers) {
  return read_diagonal_entry_as<BitExponentialTerms>(
      registers, [&](const DiagonalEntry &entry) -> mlir::FailureOr<std::optional<BitExponentialTerms>> {
        MARBLE_CHECK(extents, entry.extents());
        const auto factors = entry.varying_factors();
        const auto axes = entry.factor_coordinates(0);
        if (entry.reads_family_indices() || extents->size() != 1 || factors.size() != 1 || axes.size() != 1 ||
            !axes.front().path.empty())
          return std::optional<BitExponentialTerms>{};

        MARBLE_CHECK(coordinates, entry.coordinates_of(factors.front()));
        if (coordinates->size() != 1)
          return std::optional<BitExponentialTerms>{};
        const auto &coordinate = coordinates->front().name;
        auto &exact = entry.exact();
        const auto width = exact.width(exact.size(extents->front()));
        const auto one = exact.number(math::Rational(1));
        const auto zero = exact.number(math::Rational(0));
        auto step = one;
        const auto power = entry.exponential_form(factors.front());
        if (!power)
          return std::optional<BitExponentialTerms>{};
        auto base = zero;
        if (power->base) {
          MARBLE_CHECK(real, entry.is_closed_real(*power->base));
          if (!*real)
            return std::optional<BitExponentialTerms>{};
          base = exact.scalar(*power->base);
        } else {
          base = exact.exp(one);
        }
        if (!entry.is_coordinate(power->exponent, coordinate)) {
          MARBLE_CHECK(coefficient, entry.zero_offset_coefficient(power->exponent, coordinate));
          if (!*coefficient)
            return std::optional<BitExponentialTerms>{};
          MARBLE_CHECK(real, entry.is_closed_real(**coefficient));
          if (!*real)
            return std::optional<BitExponentialTerms>{};
          // A positive base or an integer exponent coefficient gives real weights on both branches.
          if (power->base && !entry.is_integer(**coefficient) && exact.less(zero, base) != math::Truth::yes)
            return std::optional<BitExponentialTerms>{};
          const auto exponent = entry.exact_scalar(**coefficient);
          if (power->base)
            step = exponent;
          else
            base = exact.exp(exponent);
        }
        const auto ratio = exact.pow_open(base, step);
        if (exact.is_zero(ratio) == math::Truth::yes || exact.equals(ratio, one) == math::Truth::yes)
          return std::optional<BitExponentialTerms>{};

        MARBLE_CHECK(closedFactor, entry.closed_coefficient());
        const auto bound =
            product_of_branch_maxima(exact, geometric_one_weights(exact, base, step, width), ratio, width);
        return std::optional(BitExponentialTerms{.scale = exact_number(registers, exact.scalar(*closedFactor)),
                                                 .base = exact_number(registers, base),
                                                 .step = exact_number(registers, step),
                                                 .norm = exact_number(registers, bound)});
      });
}

} // namespace marble::declaration
