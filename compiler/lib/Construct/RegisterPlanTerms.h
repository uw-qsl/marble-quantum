#pragma once

#include <functional>
#include <memory>
#include <type_traits>
#include <utility>

#include "Construct/RegisterCircuit.h"
#include "Construct/RegisterConstructionTerms.h"

namespace marble::declaration::detail {

[[nodiscard]] inline construct::declaration::RegisterMatch *
building_register_circuit(source_location source = source_location::current()) {
  auto *reading = construct::declaration::RegisterMatch::active;
  if (!reading)
    DeclarationBuild::reportIssue("Use a placed register circuit with an EntryRegisters when()", source);
  return reading;
}

template <class Reading>
std::optional<Reading> checked(construct::declaration::RegisterMatch &reading,
                               mlir::FailureOr<std::optional<Reading>> result) {
  if (mlir::failed(result)) {
    reading.recordFailure();
    return std::nullopt;
  }
  return *std::move(result);
}

// The reader is given the original entry, so it can use the same exact views as selection.
template <class Read>
[[nodiscard]] auto readRegisterEntry(const EntryRegisters &registers, EntryPattern pattern, Read &&read,
                                     source_location source = source_location::current()) {
  auto &registerMatch = EntryRegistersAccess::reading(registers);
  using Result =
      std::invoke_result_t<Read &&, construct::MatchContext &, const normalize::Term &, const normalize::Env &>;
  using Value = typename Result::value_type;
  if (!registerMatch.readPattern(pattern, source))
    return Value{};
  auto value =
      std::invoke(std::forward<Read>(read), registerMatch.context, registerMatch.entry, registerMatch.environment);
  if (mlir::failed(value)) {
    registerMatch.recordFailure();
    return Value{};
  }
  if (*value)
    registerMatch.confirmPatternMatch();
  return *std::move(value);
}

} // namespace marble::declaration::detail
