#include "Construct/BitProductPhases.h"

#include "Construct/BitProductPhaseArguments.h"
#include "marble/math/Denotation.h"

namespace marble::construct::bit_product_phases {

std::optional<Arguments> argumentsOf(std::span<const Integer> args) {
  // below 2^32 - 1: the loops to e and the e + 1 coefficients below are uint32
  const auto small = [&](std::size_t i) -> std::optional<std::uint32_t> {
    const std::optional<std::uint64_t> v =
        i < args.size() ? args[i].as_natural_at_most(std::numeric_limits<std::uint32_t>::max() - 1) : std::nullopt;
    return v ? std::optional(static_cast<std::uint32_t>(*v)) : std::nullopt;
  };
  const std::optional<std::uint32_t> k = small(0);
  if (!k) {
    return std::nullopt;
  }
  Arguments out;
  for (std::uint32_t c = 0; c < *k; ++c) {
    if (1 + c >= args.size() || args[1 + c].sign() < 0) {
      return std::nullopt;
    }
    out.widths.push_back(args[1 + c]);
  }
  const std::size_t at = 1 + *k;
  if (at + 3 < args.size() && args[at + 1] == Integer(-1) && out.widths.size() == 1) {
    const auto zeroOffsets = small(at + 2);
    if (!zeroOffsets || *zeroOffsets > args.size() - at - 4) {
      return std::nullopt;
    }
    out.modulus = args[at];
    out.zeroOffsets = *zeroOffsets;
    out.polynomial.productIsNegated = args[at + 3] == Integer(-1);
    out.polynomial.factorOffsets.assign(args.begin() + static_cast<std::ptrdiff_t>(at + 4), args.end());
    return out;
  }
  const std::optional<std::uint32_t> n = small(at + 1);
  if (!n || at + 2 + (std::size_t{*n} * (*k + 1)) > args.size()) {
    return std::nullopt;
  }
  out.modulus = args[at];
  for (std::uint32_t m = 0; m < *n; ++m) {
    PhaseMonomial mono;
    const std::size_t base = at + 2 + (std::size_t{m} * (*k + 1));
    for (std::uint32_t c = 0; c < *k; ++c) {
      const std::optional<std::uint32_t> e = small(base + c);
      if (!e) {
        return std::nullopt;
      }
      mono.exponents.push_back(*e);
    }
    mono.coefficient = args[base + *k];
    out.polynomial.monomials.push_back(std::move(mono));
  }
  return out;
}

} // namespace marble::construct::bit_product_phases

namespace marble::construct {

using math::Integer;
using math::Rational;
using math::XId;

std::vector<XId> bitPhaseArguments(math::ExactExprs &exact, const BitPhaseCoefficients &coefficients) {
  const auto number = [&](std::int64_t value) { return exact.number(Rational(value)); };
  std::vector<XId> operands{number(static_cast<std::int64_t>(coefficients.widths.size()))};
  operands.insert(operands.end(), coefficients.widths.begin(), coefficients.widths.end());
  operands.push_back(coefficients.modulus);
  if (const auto *product = std::get_if<BitPhaseCoefficients::ShiftedProduct>(&coefficients.numerator)) {
    operands.push_back(number(-1)); // the exact count function's encoding for shifted factors
    operands.push_back(number(static_cast<std::int64_t>(product->zeroOffsets)));
    operands.push_back(number(product->negative ? -1 : 1));
    operands.insert(operands.end(), product->offsets.begin(), product->offsets.end());
  } else {
    const auto &monomials = std::get<std::vector<BitPhaseCoefficients::Monomial>>(coefficients.numerator);
    operands.push_back(number(static_cast<std::int64_t>(monomials.size())));
    for (const auto &monomial : monomials) {
      for (const auto power : monomial.powers)
        operands.push_back(number(power));
      operands.push_back(monomial.coefficient);
    }
  }
  return operands;
}

mlir::LogicalResult writeBitMonomialPhases(LowerContext &lx, llvm::ArrayRef<math::XId> arguments,
                                           llvm::ArrayRef<circuit::Qubit> in) {
  using bit_product_phases::Arguments;
  using bit_product_phases::argumentsOf;
  using circuit::Qubit;
  std::vector<Integer> args;
  for (const XId a : arguments) {
    MARBLE_CHECK(v, countAt(lx, a, "a phase polynomial's modulus or coefficient"));
    args.push_back(*v);
  }
  std::optional<Arguments> read = argumentsOf(args);
  if (!read) { // pricing read the same arguments at this size (prepareClassCounts)
    return lx.reportInternalError("lowering a phase polynomial",
                                  "A phase polynomial's arguments at the target must read back as its terms");
  }
  const std::optional<std::vector<std::uint32_t>> widths = read->walked(); // a written register's: small
  // the bits' order: each component's from its lowest, the components in order. The register lists the LAST component
  // first (components() of Registers.h), so it is cut by the widths from the last component and put back in order.
  std::vector<Qubit> order;
  bool placed = false;
  if (widths) {
    std::size_t at = 0;
    std::vector<std::pair<std::size_t, std::size_t>> part(widths->size()); // component k: where it starts, its width
    for (std::size_t k = widths->size(); k-- > 0;) {
      part[k] = {at, (*widths)[k]};
      at += (*widths)[k];
    }
    placed = at == in.size();
    if (placed)
      for (const auto &[start, width] : part)
        order.insert(order.end(), in.begin() + static_cast<std::ptrdiff_t>(start),
                     in.begin() + static_cast<std::ptrdiff_t>(start + width));
  }
  math::ExactExprs &x = lx.exact;
  const Integer &m = read->modulus;
  const Integer den = math::abs(m);
  const auto write = [&](llvm::ArrayRef<std::uint32_t> bits, const Integer &n) {
    const Integer num = m.sign() < 0 ? math::denotation::mod(-n, den) : n; // n/M as turns in [0, 1)
    std::expected<Rational, math::Error> t = Rational::fraction(num, den);
    if (num.is_zero() || !t.has_value()) {
      return true; // a whole turn
    }
    std::vector<circuit::Control> controls;
    for (std::size_t k = 0; k + 1 < bits.size(); ++k) {
      controls.push_back(circuit::Control{.qubit = order[bits[k]], .value = true});
    }
    lx.builder.phase(order[bits.back()], x.mul(std::vector<XId>{x.number(Rational(2)), x.number(*t), x.pi()}),
                     controls);
    return true;
  };
  if (!m.is_zero() &&
      (!placed || !forEachPhaseTerm(*widths, read->polynomial, read->modulus, lx.queries.context(), write))) {
    // the meter stopped the walk, or a register too wide to walk was written (its gates pass circuit_gates first)
    const std::optional<math::Error> &stopped = lx.queries.context().meter_refusal();
    return lx.declineOrReportFault(
        "lowering a phase polynomial", "cannot lower a phase polynomial",
        stopped ? *stopped
                : math::internal_error("A phase polynomial's terms must be walked on a register written at the target")
                      .error());
  }
  return mlir::success();
}

} // namespace marble::construct

namespace marble::declaration {

std::vector<math::XId> bit_phase_arguments(math::ExactExprs &exact, const BitPhaseCoefficients &coefficients) {
  return construct::bitPhaseArguments(exact, coefficients);
}

} // namespace marble::declaration
