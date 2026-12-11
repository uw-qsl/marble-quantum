#include "Construct/TransformTerms.h"
#include "Construct/RegisterPlanTerms.h"

#include "Construct/Fourier.h"
#include "Construct/Registers.h"
#include "Construct/SymbolCircuit.h"

namespace marble::declaration {
namespace {

using math::Rational;

} // namespace

std::optional<BilinearPhase> bilinear_phase(const EntryRegisters &registers) {
  auto form = detail::readRegisterEntry(registers, scaled_bilinear_phase(), construct::characterOf);
  if (!form)
    return std::nullopt;
  return BilinearPhase{.coefficientFactors = std::move(form->constants),
                       .modulus = form->modulus,
                       .restriction = form->narrow,
                       .twist = std::move(form->a),
                       .restrictRows = form->narrowRows};
}

std::optional<RegisterWidth> power_of_two_exponent(const EntryRegisters &registers, RegisterExtent extent) {
  auto &match = detail::EntryRegistersAccess::reading(registers).context;
  return construct::powerOf2(match.exact, match.queries.context(), extent);
}

FactoredTwist factor_out_twos(const ClosedInteger &twist) {
  const auto halvings = math::trailing_zeros(twist);
  return {.halvings = halvings, .odd = math::divexact(twist, math::power2(halvings))};
}

bool is_unit_modulo(const EntryRegisters &registers, const ClosedInteger &twist, RegisterExtent modulus) {
  auto &exact = detail::EntryRegistersAccess::reading(registers).context.exact;
  return construct::unitModulo(exact, exact.size(modulus), twist);
}

std::optional<ExactNumber> closed_product(const EntryRegisters &registers, const EntryFactors &factors) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  const auto product = entry_factor_product(registers, factors);
  if (!product)
    return std::nullopt;
  return reading.exact_number(reading.context.exact.scalar(*product));
}

namespace {

// s' = min(s, tz N), the factors of two the twist and the modulus share: the number s where s <= n is decided on the
// domain, else -max(-s, -n).
math::XId common_twos_of(const EntryRegisters &registers, RegisterExtent modulus, std::optional<RegisterWidth> exponent,
                         std::uint64_t halvings) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &match = reading.context;
  auto &exact = match.exact;
  const auto split = exact.number(Rational(static_cast<std::int64_t>(halvings)));
  const auto n = exact.size(modulus);
  if (exponent) {
    const auto within = construct::atMost(match, reading.entry, reading.environment, *exponent, halvings);
    if (mlir::failed(within))
      reading.recordFailure();
    if (mlir::succeeded(within) && *within)
      return split;
  }
  const auto twos = exponent ? *exponent : exact.tz(n);
  return exact.neg(exact.max(exact.neg(split), exact.neg(twos)));
}

} // namespace

CyclicPieces cyclic_pieces(const EntryRegisters &registers, const BilinearPhase &entry, const FactoredTwist &twist,
                           const ExactNumber &coefficient, std::optional<RegisterWidth> exponent) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &exact = reading.context.exact;
  const auto sizeOf = [&](RegisterExtent extent) { return exact_size(registers, extent); };
  const bool narrowColumns = entry.restriction && !entry.restrictRows;
  const bool narrowRows = entry.restriction && entry.restrictRows;
  const Qubits rows = row.qubits();
  const Qubits columns = column.qubits();
  CyclicPieces pieces{.coefficient = coefficient,
                      .modulus = count_index(registers, sizeOf(entry.modulus)),
                      .twist = count_index(registers, exact.number(Rational(entry.twist))),
                      .commonTwos =
                          count_index(registers, common_twos_of(registers, entry.modulus, exponent, twist.halvings)),
                      // the columns' narrower side: the transform acts on the rows' qubits
                      // the wider side's register; of 2^n codes, its n qubits, written so (its width reads w(2^n))
                      .wide = exponent ? (narrowColumns ? rows : columns).lowest(count_index(registers, *exponent))
                                       : (narrowColumns ? rows : columns),
                      .moveFrom = narrowRows ? columns.lowest(rows.width()) : columns,
                      .moveOnto = narrowColumns ? rows.lowest(columns.width()) : rows,
                      .narrowedColumns = {},
                      .narrowedRows = {}};
  if (narrowColumns) // the columns' padding, by their shape
    pieces.narrowedColumns.push_back(column.range());
  if (narrowRows)
    pieces.narrowedRows.push_back(Range(Index(0), count_index(registers, sizeOf(*entry.restriction))));
  return pieces;
}

std::optional<StencilSignal> polynomial_signal(const EntryRegisters &registers, const Stencil &stencil,
                                               RegisterWidth width) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto route = construct::readSymbolRoute(reading.context, stencil);
  if (mlir::failed(route)) {
    reading.recordFailure();
    return std::nullopt;
  }
  if (!*route)
    return std::nullopt;
  auto &signal = **route;
  auto &exact = reading.context.exact;
  StencilSignal read{.width = count_index(registers, width),
                     .modulus = count_index(registers, exact.pow(exact.number(math::Rational(2)), width)),
                     .supremum = formula_of(registers, signal.supremum.alpha),
                     .firstAngle = formula_of(registers, signal.rotations.front()),
                     .laterAngles = {},
                     .lowestPower = {}};
  for (std::size_t at = 1; at < signal.rotations.size(); ++at)
    read.laterAngles.push_back(formula_of(registers, signal.rotations[at]));
  if (signal.shift != 0)
    read.lowestPower.push_back(Index(signal.shift));
  return read;
}

} // namespace marble::declaration
