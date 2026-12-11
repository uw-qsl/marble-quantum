#include "Construct/RegisterConstructionTerms.h"
#include "Construct/PartsWords.h"
#include <algorithm>

#include "Construct/ClassMatch.h"
#include "Construct/RegisterPlanTerms.h"
#include "marble/math/CompactScalar.h"

#include "Construct/Boundary.h"
#include "Construct/IntervalBounds.h"
#include "Construct/Map.h"
#include "Construct/Registers.h"
#include "Construct/StepFormsManyBody.h"

namespace marble::declaration {

Index exact_index(const EntryRegisters &registers, math::XId value) {
  return detail::EntryRegistersAccess::reading(registers).exact_index(value);
}

Index family_index(const EntryRegisters &registers, std::string_view family, unsigned component) {
  return detail::EntryRegistersAccess::reading(registers).family_index(family, component);
}

Matrix found_matrix(const EntryRegisters &registers, std::vector<construct::ChildCircuit> circuits) {
  return detail::EntryRegistersAccess::reading(registers).found_matrix(std::move(circuits));
}

Formula subnormalization_of(Matrix matrix) {
  if (auto *reading = construct::declaration::RegisterMatch::active) {
    const auto *circuits = reading->circuits_of(detail::Access::id(matrix));
    if (circuits && reading->candidate < circuits->size())
      return reading->exact_number((*circuits)[reading->candidate].subnormalization());
    if (const auto ofParts = reading->node_parts_subnormalization(detail::Access::id(matrix)))
      return reading->exact_number(*ofParts);
  }
  if (construct::declaration::ClassMatch::active != nullptr) // the reading in force is a class: its own answer
    return detail::subnormalizationAtClass(matrix);
  detail::DeclarationBuild::reportIssue("Use subnormalization_of on a matrix found from the register entry",
                                        source_location::current());
  return 0;
}

ExactNumber exact_number(const EntryRegisters &registers, math::XId value) {
  return detail::EntryRegistersAccess::reading(registers).exact_number(value);
}

Index exact_index(const EntryRegisters &registers, const math::Integer &value) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  return reading.exact_index(reading.context.exact.number(math::Rational(value)));
}

std::vector<Index> component_sizes(const EntryRegisters &registers, EntrySide side) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto &match = reading.context;
  const auto shape = side == EntrySide::row ? reading.entry.type.getRows() : reading.entry.type.getCols();
  const auto extents = match.queries.extents(shape);
  if (mlir::failed(extents)) {
    reading.recordFailure();
    return {};
  }
  std::vector<Index> sizes;
  sizes.reserve(extents->size());
  for (const auto extent : *extents)
    sizes.push_back(reading.exact_index(match.exact.size(extent)));
  return sizes;
}

Matrix part_chosen_by_selection(const EntryRegisters &registers, unsigned index) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  if (index >= reading.nodeParts.size())
    detail::DeclarationBuild::reportIssue("part_chosen_by_selection names a part selection does not compose here",
                                          source_location::current());
  return reading.found_value(construct::declaration::FoundValue::of(construct::steps::NodePart{.index = index}));
}

Matrix product_of(const std::vector<Matrix> &factors) {
  if (factors.empty()) {
    detail::DeclarationBuild::reportIssue("Give product_of one matrix at least", source_location::current());
    return Matrix();
  }
  std::optional<Matrix> product(factors.front());
  for (std::size_t k = 1; k < factors.size(); ++k) {
    const Matrix next = *product * factors[k];
    product.emplace(next);
  }
  return *product;
}

Matrix matrix_with_completion(const EntryRegisters &registers, std::optional<construct::DenseCore> completion) {
  return detail::EntryRegistersAccess::reading(registers).found_value(
      construct::declaration::FoundValue::of(construct::steps::UnitaryCompletion{.core = std::move(completion)}));
}

BoxBlocks box_blocks(const EntryRegisters &registers, const std::vector<construct::Literal> &box,
                     std::optional<construct::DenseCore> inside, std::optional<construct::DenseCore> outside) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  std::vector<Index> compared;
  std::vector<Index> thresholds;
  std::vector<Index> holding_values;
  std::vector<Index> failing_values;
  for (const auto &literal : box) {
    compared.push_back(Index(literal.component));
    thresholds.push_back(exact_index(registers, literal.threshold));
    holding_values.push_back(literal.above ? 1 : 0);
    failing_values.push_back(literal.above ? 0 : 1);
  }
  const Matrix listed = reading.found_value(construct::declaration::FoundValue::of(
      construct::steps::ListedCompletion{.completion = std::make_shared<const construct::steps::UnitaryCompletion>(
                                             construct::steps::UnitaryCompletion{.core = std::move(inside)}),
                                         .listing = {.kind = construct::steps::BlockListing::Kind::box}}));
  return BoxBlocks{.compared = std::move(compared),
                   .thresholds = std::move(thresholds),
                   .holding_values = std::move(holding_values),
                   .failing_values = std::move(failing_values),
                   .inside = listed,
                   .outside = matrix_with_completion(registers, std::move(outside))};
}

ClassBlocks class_blocks(const EntryRegisters &registers, const std::vector<construct::BoundaryClass> &classes,
                         const construct::BoundaryRegime &regime, const std::vector<std::size_t> &free) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  ClassBlocks read;
  for (const auto &block : classes) {
    if (!read.blocks.empty()) {
      read.blocks.push_back(matrix_with_completion(registers, block.core));
      continue;
    }
    construct::steps::BlockListing listing{.kind = construct::steps::BlockListing::Kind::classes,
                                           .classes = classes.size()};
    for (std::size_t index = 0; index < free.size(); ++index) {
      listing.exact.push_back(regime.exact[index]);
      listing.least.push_back(regime.reduced[index]);
    }
    read.blocks.push_back(reading.found_value(construct::declaration::FoundValue::of(
        construct::steps::ListedCompletion{.completion = std::make_shared<const construct::steps::UnitaryCompletion>(
                                               construct::steps::UnitaryCompletion{.core = block.core}),
                                           .listing = std::move(listing)})));
  }
  // a component of size exactly 1 has no side to flag
  const auto flagged = [&](std::size_t index) {
    return !(regime.exact[index] && regime.reduced[index] == math::Integer(1));
  };
  for (const auto [index, component] : llvm::enumerate(free)) {
    const Index size = exact_index(registers, exact_size(registers, regime.extents[index]));
    const Index reduced = exact_index(registers, regime.reduced[index]);
    read.regime.push_back(regime.exact[index] ? size == reduced : size >= reduced);
    if (!flagged(index))
      continue;
    read.flagged_components.push_back(Index(component));
    read.flagged_sizes.push_back(size);
  }
  for (const auto &block : classes) {
    for (const auto [index, sides] : llvm::enumerate(block.sides)) {
      if (!flagged(index))
        continue;
      read.flag_values.push_back(sides.first ? 0 : 1);
      read.flag_values.push_back(sides.second ? 1 : 0);
    }
  }
  return read;
}

Index completion_width(const EntryRegisters &registers, const std::vector<Matrix> &matrices) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  for (const Matrix matrix : matrices) {
    const auto *found = reading.found_of(detail::Access::id(matrix));
    const auto *listed = found ? found->as<construct::steps::ListedCompletion>() : nullptr;
    const auto *completion = listed  ? listed->completion.get()
                             : found ? found->as<construct::steps::UnitaryCompletion>()
                                     : nullptr;
    if (completion && completion->core)
      return Index(static_cast<std::int64_t>(completion->core->d) - 1);
  }
  reading.recordFailure();
  return 0;
}

ExactNumber exact_number(const EntryRegisters &registers, const math::Rational &value) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  return reading.exact_number(reading.context.exact.number(value));
}

math::XId exact_size(const EntryRegisters &registers, RegisterExtent extent) {
  return detail::EntryRegistersAccess::reading(registers).context.exact.size(extent);
}

Formula exact_formula(const EntryRegisters &registers, math::XId value) {
  return detail::RegisterTermAccess::formula(exact_number(registers, value));
}

Index integer_index(const EntryRegisters &registers, const math::Integer &value) {
  auto &exact = detail::EntryRegistersAccess::reading(registers).context.exact;
  return exact_index(registers, exact.number(math::Rational(value)));
}

Range extent_range(const EntryRegisters &registers, RegisterExtent extent) {
  return Range(exact_index(registers, exact_size(registers, extent)));
}

math::ExactExprs &exact_expressions(const EntryRegisters &registers) {
  return detail::EntryRegistersAccess::reading(registers).context.exact;
}

Range range_cut_where_positive(const EntryRegisters &registers, math::XId extent, math::XId indicator,
                               math::XId width) {
  auto &exact = exact_expressions(registers);
  const math::XId one = exact.number(math::Rational(1));
  // The indicator that the extent is no power of 2, on a register exactly as wide as the extent needs: where it is 0
  // the extent is 2^width, so the range is the extent's own at every size, and is given as that (the component's
  // padding, which a circuit reads as such without asking whether the two forms are one).
  if (indicator == exact.positive(exact.sub(exact.popcount(extent), one)) && width == exact.width(extent))
    return Range(exact_index(registers, extent));
  const math::XId whole = exact.pow(exact.number(math::Rational(2)), width);
  // m where the indicator is 1, 2^width where it is 0
  const math::XId end = exact.add(extent, exact.mul(exact.sub(one, indicator), exact.sub(whole, extent)));
  return Range(exact_index(registers, end));
}

ExactNumber sqrt(ExactNumber value) {
  auto *reading = construct::declaration::RegisterMatch::active;
  if (reading) {
    const auto operand = reading->exact_value(detail::RegisterTermAccess::formula(value));
    if (operand)
      return reading->exact_number(reading->context.exact.sqrt(*operand));
  }
  detail::DeclarationBuild::reportIssue("Use sqrt on an exact number from the register entry",
                                        source_location::current());
  return value;
}

ExactNumber product_of(std::initializer_list<ExactNumber> factors) {
  if (auto *reading = construct::declaration::RegisterMatch::active) {
    std::vector<math::XId> values;
    values.reserve(factors.size());
    for (const ExactNumber factor : factors) {
      const auto value = reading->exact_value(detail::RegisterTermAccess::formula(factor));
      if (!value)
        break;
      values.push_back(*value);
    }
    if (values.size() == factors.size())
      return reading->exact_number(reading->context.exact.mul(values));
  }
  detail::DeclarationBuild::reportIssue("Use product_of on exact numbers from the register entry",
                                        source_location::current());
  return 1;
}

std::optional<math::ExprId> entry_factor_product(const EntryRegisters &registers,
                                                 llvm::ArrayRef<math::ExprId> factors) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  const auto product = reading.context.build.product(factors);
  if (mlir::failed(product)) {
    reading.recordFailure();
    return std::nullopt;
  }
  const math::ExprId value = *product;
  return value;
}

ExactNumber factored_exact_number(const EntryRegisters &registers, math::ExprId product) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  return reading.exact_number(math::factored_scalar(reading.context.exact, product));
}

PlacedCircuit alternatives(llvm::ArrayRef<PlacedCircuit> terms) {
  auto *active = detail::building_register_circuit();
  if (!active)
    return detail::RegisterTermAccess::unavailableCircuit();
  construct::declaration::RegisterCircuitChoices choices;
  for (const PlacedCircuit term : terms) {
    const auto *placed = active->choices(detail::RegisterTermAccess::circuit(term));
    if (!placed) {
      detail::DeclarationBuild::reportIssue("Offer placed register circuits as alternatives",
                                            source_location::current());
      return detail::RegisterTermAccess::unavailableCircuit();
    }
    llvm::append_range(choices, *placed);
  }
  return active->placed_registers(std::move(choices));
}

PlacedCircuit alternatives(PlacedCircuit first, PlacedCircuit second) { return alternatives({first, second}); }

// ---- arithmetic-maps: reversible_tracks ----
namespace {

// The equations read (the plan of MapMatch.cpp) and placed (the priced tracks of MapLeaf.cpp).
struct ReadCoordinateEquations {
  std::shared_ptr<const construct::MapPlan> equations;
  bool diagonal;
};
struct CoordinateEquations {
  ExactNumber coefficient;
  std::shared_ptr<const construct::CoordinateTracks> coordinates;
};

std::optional<EntryFactors> entry_factors(const EntryRegisters &registers) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  if (!reading.readPattern(EntryPattern::coordinateEqualities, source_location::current()))
    return std::nullopt;
  auto factors = reading.context.queries.factors(reading.entry, reading.environment, reading.entry.formula);
  if (mlir::failed(factors)) {
    reading.recordFailure();
    return std::nullopt;
  }
  return factors;
}

std::optional<ReadCoordinateEquations> reversible_coordinate_equations(const EntryRegisters &registers,
                                                                       const EntryFactors &factors, bool transpose) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  if (!reading.readPattern(EntryPattern::coordinateEqualities, source_location::current()))
    return std::nullopt;
  auto plan = detail::checked(
      reading, construct::planOf(reading.context, reading.entry, reading.environment, factors, transpose));
  if (!plan)
    return std::nullopt;
  reading.confirmPatternMatch();
  const bool diagonal = construct::isDiagonalMap(reading.entry, *plan);
  return ReadCoordinateEquations{.equations = std::make_shared<const construct::MapPlan>(std::move(*plan)),
                                 .diagonal = diagonal};
}

std::optional<CoordinateEquations> place_coordinate_tracks(const EntryRegisters &registers,
                                                           const ReadCoordinateEquations &equations) {
  auto &reading = detail::EntryRegistersAccess::reading(registers);
  auto placed = detail::checked(
      reading, construct::prepareMap(reading.context, reading.entry, reading.environment, *equations.equations));
  if (!placed)
    return std::nullopt;
  return CoordinateEquations{.coefficient = reading.exact_number(placed->scalar),
                             .coordinates = std::move(placed->coordinates)};
}

// The value a track builds: its priced steps applied to `start` as formulas. Each constant is the one the step's gadget
// takes (a subtraction as the addition of 2^W - k; a register's table entries reduced as its adder takes them), so the
// circuit reads the formula as it stands. A reflection is k - v with the k of the formula (its gadget adds k + 1 after
// the complement of every qubit: MapWidth.cpp prices k + 1). The value is an Index throughout: a table's entry is an
// Index (value_at of a list of Index), so an xor after a table's entry is read like any other step.
std::optional<Index> image_of(const EntryRegisters &registers, const construct::TrackMap &track, math::XId width,
                              Index start) {
  auto &exact = exact_expressions(registers);
  const math::XId one = exact.number(math::Rational(1));
  const Index full = exact_index(registers, exact.pow(exact.number(math::Rational(2)), width)); // 2^W
  std::optional<Index> index(start); // an Index is not assignable
  const auto apply = [&](const auto &step) { index.emplace(step(*index)); };
  for (const construct::PricedStep &step : track.steps) {
    const Index k = exact_index(registers, step.k);
    const auto modulus = [&] { return exact_index(registers, step.modulus); };
    if (step.reg) { // a register's value, or a table read at it
      const construct::PricedOperand &operand = *step.reg;
      const Qubits held = operand.operand.family
                              ? qubits_holding(family_index(registers, operand.operand.name,
                                                            static_cast<unsigned>(operand.operand.component)))
                              : column.qubits().component(integer_index(
                                    registers, math::Integer(static_cast<std::int64_t>(operand.operand.component))));
      if (operand.lookup) { // its entries already negated where the step subtracts
        std::vector<Index> table;
        for (const construct::lookup_map::Entry &entry : operand.lookup->entries)
          table.push_back(exact_index(registers, entry.value));
        const Index entry = value_at(table, held.value());
        switch (step.kind) {
        case construct::StepKind::add:
        case construct::StepKind::subtract:
          index.emplace(*index + entry);
          break;
        case construct::StepKind::modular:
          index.emplace(mod(*index + entry, modulus()));
          break;
        case construct::StepKind::exclusive:
        case construct::StepKind::reflect:
        case construct::StepKind::shift:
        case construct::StepKind::multiply:
          return std::nullopt; // no other step reads a table (MapSteps.h)
        }
        continue;
      }
      const Index added = held.value();
      const bool negative = operand.operand.negative;
      switch (step.kind) {
      case construct::StepKind::exclusive:
        index.emplace(*index ^ added);
        break;
      case construct::StepKind::add:
      case construct::StepKind::subtract: // a register subtracted mod 2^W: `k - z` would read as a reflection
        apply([&](const auto &v) { return negative ? mod(v - added, full) : v + added; });
        break;
      case construct::StepKind::modular:
        apply([&](const auto &v) { return mod(negative ? v - added : v + added, modulus()); });
        break;
      case construct::StepKind::reflect:
      case construct::StepKind::shift:
      case construct::StepKind::multiply:
        return std::nullopt; // no other step reads a register (MapSteps.h)
      }
      continue;
    }
    switch (step.kind) {
    case construct::StepKind::exclusive:
      index.emplace(*index ^ k);
      break;
    case construct::StepKind::add:
    case construct::StepKind::subtract:
      apply([&](const auto &v) { return v + k; });
      break;
    case construct::StepKind::reflect: {
      const Index before = exact_index(registers, exact.sub(step.k, one));
      apply([&](const auto &v) { return before - v; });
      break;
    }
    case construct::StepKind::modular:
      apply([&](const auto &v) { return mod(v + k, modulus()); });
      break;
    case construct::StepKind::multiply:
      apply([&](const auto &v) { return mod(v * k, modulus()); });
      break;
    case construct::StepKind::shift: {
      const Index factor = exact_index(registers, exact.pow(exact.number(math::Rational(2)), step.k)); // 2^k
      apply([&](const auto &v) { return v * factor; });
      break;
    }
    }
  }
  return index;
}

Formula indicator(bool fact) { return Formula(fact ? 1 : 0); }

std::optional<ReversibleTracks> tracks_of(const EntryRegisters &registers, const CoordinateEquations &placed) {
  auto &exact = exact_expressions(registers);
  const math::XId zero = exact.number(math::Rational(0));
  const construct::CoordinateTracks &coordinates = *placed.coordinates;
  ReversibleTracks tracks{.rows = {},
                          .pins = {},
                          .coefficient = detail::RegisterTermAccess::formula(placed.coefficient),
                          .facts = {.largest_singular_value_is_subnormalization = indicator(coordinates.sigma1),
                                    .isometry = indicator(coordinates.isometry),
                                    .coisometry = indicator(coordinates.coisometry),
                                    .row_sum = {},
                                    .column_sum = {}},
                          .table_values = {},
                          .steps = coordinates.description};
  if (coordinates.rowSum)
    tracks.facts.row_sum.push_back(exact_formula(registers, *coordinates.rowSum));
  if (coordinates.colSum)
    tracks.facts.column_sum.push_back(exact_formula(registers, *coordinates.colSum));
  for (const construct::AxisMap &axis : coordinates.axes) {
    RowComponent row{.extent = Range(exact_index(registers, axis.rowExtent)),
                     .width = exact_index(registers, axis.width),
                     .tracks = {},
                     .host_position = axis.host,
                     .check = range_cut_where_positive(registers, axis.rowExtent, axis.rowFlag, axis.width),
                     .padding =
                         exact_index(registers, exact.max(zero, exact.sub(exact.width(axis.rowExtent), axis.width)))};
    for (const construct::TrackMap &track : axis.tracks) {
      const bool constant = track.column == construct::kNoColumn;
      const math::XId columnWidth = constant ? zero : exact.width(track.columnExtent);
      std::vector<Index> starts_at;
      if (!constant)
        starts_at.push_back(integer_index(registers, math::Integer(static_cast<std::int64_t>(track.column))));
      // a constant starts at 0: its register is fresh qubits alone
      const auto image = image_of(registers, track, axis.width,
                                  constant ? Index(0) : column.qubits().component(starts_at.front()).value());
      if (!image)
        return std::nullopt;
      row.tracks.push_back(
          CoordinateTrack{.column = std::move(starts_at),
                          .extension = exact_index(registers, exact.sub(axis.width, columnWidth)),
                          .image = *image,
                          .padded = exact_formula(registers, track.padded),
                          .column_check = range_cut_where_positive(registers, track.columnExtent,
                                                                   constant ? zero : track.flag, columnWidth)});
      // the per-value adders are a second circuit only where the map takes them (CoordinateTracks::table: none under
      // a modulus past powers of 2, whose adder is the modular register adder's)
      for (const construct::PricedStep &step : track.steps)
        if (coordinates.table && step.reg && step.reg->lookup)
          for (const construct::lookup_map::Entry &entry : step.reg->lookup->entries)
            tracks.table_values.push_back(exact_index(registers, entry.value));
    }
    tracks.rows.push_back(std::move(row));
  }
  for (const construct::PinMap &pin : coordinates.pins) {
    const math::XId columnWidth = exact.width(pin.columnExtent);
    tracks.pins.push_back(
        PinnedColumn{.column = integer_index(registers, math::Integer(static_cast<std::int64_t>(pin.column))),
                     .value = exact_index(registers, pin.k),
                     .extension = exact_index(registers, exact.sub(pin.width, columnWidth)),
                     .check = range_cut_where_positive(registers, pin.columnExtent, pin.flag, columnWidth)});
  }
  return tracks;
}

} // namespace

std::optional<ReversibleTracks> reversible_tracks(const EntryRegisters &registers) {
  const auto factors = entry_factors(registers);
  if (!factors)
    return std::nullopt;
  for (const bool transposed : {false, true}) {
    const auto equations = reversible_coordinate_equations(registers, *factors, transposed);
    if (!equations)
      continue;
    if (equations->diagonal)
      return std::nullopt;
    const auto placed = place_coordinate_tracks(registers, *equations);
    if (!placed)
      return std::nullopt;
    return tracks_of(registers, *placed);
  }
  return std::nullopt;
}

} // namespace marble::declaration
