#include "Construct/SeparatedEntryTerms.h"

#include "Construct/RegisterPlanTerms.h"
#include "Select/Combinators.h"

namespace marble::declaration {

std::optional<SeparatedEntryFactors> separate_entry_factors(const EntryRegisters &registers) {
  return detail::readRegisterEntry(
      registers, separable_entries(),
      [](construct::MatchContext &match, const normalize::Term &term,
         const normalize::Env &environment) -> mlir::FailureOr<std::optional<SeparatedEntryFactors>> {
        using Result = std::optional<SeparatedEntryFactors>;
        const std::optional<std::vector<math::ExprId>> factors = match.queries.factors(term, environment, term.formula);
        if (!factors)
          return mlir::failure();
        SeparatedEntryFactors parts;
        for (const auto factor : *factors) {
          const std::optional<std::vector<math::Axis>> axes = match.queries.reads(term, environment, factor);
          if (!axes)
            return mlir::failure();
          const auto reads = [&](std::string_view name) {
            return llvm::any_of(*axes, [&](const math::Axis &axis) { return axis.name == name; });
          };
          const bool readsRow = reads(term.row);
          const bool readsColumn = reads(term.col);
          if ((readsRow && readsColumn) || (!readsRow && !readsColumn && !axes->empty()))
            return Result{};
          (readsRow ? parts.rows : readsColumn ? parts.columns : parts.closed).push_back(factor);
        }
        return Result(std::move(parts));
      });
}

std::optional<StateTables> state_tables(const EntryRegisters &registers, const SeparatedEntryFactors &factors) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &match = reading.context;
  const auto &term = reading.entry;
  auto rows = construct::readVectorTable(match, term.row, term.type.getRows(), factors.rows);
  if (mlir::failed(rows)) {
    reading.recordFailure();
    return std::nullopt;
  }
  auto columns = construct::readVectorTable(match, term.col, term.type.getCols(), factors.columns);
  if (mlir::failed(columns)) {
    reading.recordFailure();
    return std::nullopt;
  }
  if ((!factors.rows.empty() && !*rows) || (!factors.columns.empty() && !*columns))
    return std::nullopt;
  auto required = math::SaturatingCount(0);
  std::uint64_t widths = 0;
  for (const auto *table : {&*rows, &*columns}) {
    if (!table->has_value())
      continue;
    required = required + (*table)->readWork;
    const auto codes = (*table)->codes;
    if ((widths & codes) == 0 && (!match.fixedVectorAngles || !match.fixedVectorAngles->hasPreparationFor(codes))) {
      required = required + construct::statePreparationOps(codes);
      widths |= codes;
    }
  }
  if (!match.queries.context().fits_ops(required, "evaluating and preparing the rank-one tables")) {
    reading.recordFailure();
    return std::nullopt;
  }
  return StateTables{.rows = *std::move(rows), .columns = *std::move(columns)};
}

std::optional<StatePreparation> read_state(const EntryRegisters &registers, EntrySide side,
                                           const std::optional<FixedVectorTable> &table) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  const auto type = reading.entry.type;
  auto state = construct::readState(reading.context, side == EntrySide::row ? type.getRows() : type.getCols(),
                                    table ? &*table : nullptr);
  if (mlir::failed(state)) {
    reading.recordFailure();
    return std::nullopt;
  }
  return *std::move(state);
}

std::optional<StatePreparation> with_rotation_angles(const EntryRegisters &registers, StatePreparation state) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  if (mlir::failed(construct::prepareAngles(reading.context, state))) {
    reading.recordFailure();
    return std::nullopt;
  }
  return state;
}

std::vector<Formula> listed_amplitudes(const EntryRegisters &registers, const StatePreparation &state) {
  std::vector<Formula> amplitudes;
  if (!state.preparation)
    return amplitudes;
  amplitudes.reserve(state.preparation->values.size());
  for (const math::XId value : state.preparation->values)
    amplitudes.push_back(exact_number(registers, value));
  return amplitudes;
}

ExactNumber norm_of(const StatePreparation &state) {
  if (auto *reading = construct::declaration::RegisterMatch::active)
    return reading->exact_number(state.norm);
  detail::DeclarationBuild::reportIssue("Use norm_of in an EntryRegisters when()", source_location::current());
  return 0;
}

std::optional<RankOneStates> rank_one_states(const EntryRegisters &registers) {
  const auto factors = separate_entry_factors(registers);
  if (!factors)
    return std::nullopt;
  const auto tables = state_tables(registers, *factors);
  if (!tables)
    return std::nullopt;
  auto rows = read_state(registers, EntrySide::row, tables->rows);
  if (!rows)
    return std::nullopt;
  auto columns = read_state(registers, EntrySide::column, tables->columns);
  if (!columns)
    return std::nullopt;
  const auto closed = entry_factor_product(registers, factors->closed);
  if (!closed)
    return std::nullopt;
  auto columnState = with_rotation_angles(registers, *std::move(columns));
  if (!columnState)
    return std::nullopt;
  auto rowState = with_rotation_angles(registers, *std::move(rows));
  if (!rowState)
    return std::nullopt;
  return RankOneStates{.coefficient = factored_exact_number(registers, *closed),
                       .rows = listed_amplitudes(registers, *rowState),
                       .columns = listed_amplitudes(registers, *columnState),
                       .row_norm = norm_of(*rowState),
                       .column_norm = norm_of(*columnState)};
}

} // namespace marble::declaration
