#include "Construct/ComputedRegisterTerms.h"
#include <algorithm>

#include "Construct/RegisterPlanTerms.h"
#include "Construct/Registers.h"

#include <ranges>

namespace marble::declaration {

std::optional<CoordinateRegisterReading> diagonal_read_through_coordinates(const EntryRegisters &registers) {
  if (!detail::EntryRegistersAccess::reading(registers).context.loads)
    return std::nullopt;
  return detail::readRegisterEntry(registers, diagonal_entries(),
                                   [](construct::MatchContext &match, const normalize::Term &entry,
                                      const normalize::Env &env) { return construct::registerOf(match, entry, env); });
}

std::optional<CoordinateQubits> coordinate_qubits(const EntryRegisters &registers,
                                                  const CoordinateRegisterReading &coordinates, Qubits input) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &x = reading.context.exact;
  const construct::CoordinateRegister &reg = coordinates.reg;
  const std::optional<std::vector<math::PolyId>> extents = reading.context.queries.extents(reg.shape);
  if (!extents)
    return std::nullopt;
  const auto index = [&](math::XId value) { return exact_index(registers, value); };
  const auto number = [&](const math::Integer &value) { return x.number(math::Rational(value)); };
  // x's component k: the components after it below it (the last lowest).
  const auto component = [&](std::size_t k) {
    std::vector<math::XId> below{x.number(math::Rational(0))};
    for (std::size_t j = k + 1; j < extents->size(); ++j)
      below.push_back(x.width(x.size((*extents)[j])));
    return input.slice(index(x.add(below)), index(x.width(x.size((*extents)[k]))));
  };
  std::vector<Qubits> wholes;
  for (const construct::Whole &whole : std::views::reverse(reg.wholes)) {
    wholes.push_back(whole.family.empty() ? component(whole.component)
                                          : qubits_holding(family_index(registers, whole.family,
                                                                        static_cast<unsigned>(whole.component))));
  }
  const auto own = [&](Qubits low) {
    return CoordinateQubits{
        .low = low, .residue_of = {}, .coefficient = 0, .offset = 0, .modulus = 0, .wholes = joined(wholes)};
  };
  if (!reg.part)
    return own(joined(std::vector<Qubits>{}));
  const Qubits part = component(*reg.part);
  if (reg.lowBits != 0)
    return own(part.lowest(index(number(math::Integer::from_natural(reg.lowBits)))));
  if (reg.modulus.is_zero()) {
    std::vector<Qubits> bits;
    bits.reserve(reg.places.size());
    for (const math::XId place : reg.places)
      bits.push_back(part.slice(index(place), 1));
    return own(joined(bits));
  }
  return CoordinateQubits{.low = joined(std::vector<Qubits>{}),
                          .residue_of = {part},
                          .coefficient = index(number(reg.coefficient)),
                          .offset = index(number(reg.offset)),
                          .modulus = index(number(reg.modulus)),
                          .wholes = joined(wholes)};
}

std::optional<DiagonalOnCoordinates> diagonal_on_coordinates(const EntryRegisters &registers, Qubits input) {
  const auto coordinates = diagonal_read_through_coordinates(registers);
  if (!coordinates)
    return std::nullopt;
  auto children = child_candidates(registers, coordinates->small, ChildOffers::withoutFallbacks);
  if (children.empty() || !entry_width(registers, EntrySide::row))
    return std::nullopt;
  const auto qubits = coordinate_qubits(registers, *coordinates, input);
  if (!qubits)
    return std::nullopt;
  const auto scalar = closed_factor(registers, coordinates->constants);
  if (!scalar)
    return std::nullopt;
  // A tied circuit with a proved diagonal norm comes first among these loads.
  std::ranges::stable_partition(children, [](const ChildCircuit &child) { return child.provesFixedDiagonalNorm(); });
  return DiagonalOnCoordinates{.low = qubits->low,
                               .residue_of = qubits->residue_of,
                               .coefficient = qubits->coefficient,
                               .offset = qubits->offset,
                               .modulus = qubits->modulus,
                               .wholes = qubits->wholes,
                               .weight = found_matrix(registers, described_within(*coordinates, std::move(children))),
                               .scalar = *scalar};
}

std::optional<Formula> closed_factor(const EntryRegisters &registers, llvm::ArrayRef<math::ExprId> factors) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &match = reading.context;
  const std::optional<math::ExprId> product = match.build.product(factors);
  if (!product) {
    reading.recordFailure();
    return std::nullopt;
  }
  return reading.exact_number(match.exact.scalar(*product));
}

std::vector<construct::ChildCircuit> described_within(const CoordinateRegisterReading &coordinates,
                                                      std::vector<construct::ChildCircuit> children) {
  for (auto &child : children)
    child = child.describedWithin(coordinates.detail);
  return children;
}

} // namespace marble::declaration
