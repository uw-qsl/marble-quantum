// DeclarationReading's readers of the loaded-value words (EntryReaders.h, DeclarationFormula.h): the largest value of
// a formula over a range, a proved bound on its magnitude, whether a value is real, the coordinates a formula reads,
// a formula's step function (its cuts, values and first value), the product of a weight's varying factors and whether
// a weight leaves the row unread. They read what the loaders read (Magnitude.h, familiesRead, the interval
// partitions, the stored values through the denoter), so the values are the same exact values.

#include <format>
#include <ranges>

#include <cstdio>
#include <cstdlib>
#include <map>

#include "Normalize/Declarations/DeclarationReading.h"

#include "Construct/Diagonal.h"
#include "Construct/Loader.h"
#include "Construct/Magnitude.h"
#include "Construct/RegisterCircuit.h"
#include "Construct/Registers.h"
#include "Normalize/IntervalPartitions.h"
#include "marble/Support/Check.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/ExactEval.h"
#include "marble/math/IntervalPartitionValues.h"
#include "marble/math/Rewrite.h"

namespace marble::normalize::declaration {

using marble::declaration::detail::Operation;

std::optional<math::ExprId> DeclarationReading::formulaValue(Term term) { return valueOf(scope_, formula(term)); }

std::optional<DeclarationReading::CoordinatesRead> DeclarationReading::coordinatesRead(Term formulaTerm) {
  const auto value = formulaValue(formulaTerm);
  if (!value)
    return std::nullopt;
  const auto &entry = scope_.entry();
  const auto families = scope_.answer(construct::familiesRead(match_, entry, scope_.env, *value));
  if (!families)
    return std::nullopt;
  const auto variables = math::free_variables(scope_.queries.formulas(), *value);
  return CoordinatesRead{.families = families->families,
                         .row = llvm::is_contained(variables, entry.row) || llvm::is_contained(variables, entry.col)};
}

std::shared_ptr<const DeclarationReading::PartitionReading> DeclarationReading::stepsReading(Term steps) {
  // steps_of(f, index): one axis of the entry's row
  return stepsOf(operands(steps).front());
}

// f's factors (a weight's varying factors where f is their product) as interval partitions of the row's one axis,
// ordered and scaled to the extent, and their largest magnitude. Read once for a weight: every steps_of and
// maximum_over a header writes of the same weight's product is a term of its own, and each read the factors again
// (the ladder of both_indices_of_a_diagonal: 6 to 7 reads of its 2k factors).
std::shared_ptr<const DeclarationReading::PartitionReading> DeclarationReading::stepsOf(Term subject) {
  const bool product = node(subject).operation == Operation::varyingProduct;
  const std::size_t key = product ? operands(subject).front().position : subject.position;
  if (const auto known = stepReadings_.find(key); known != stepReadings_.end())
    return known->second;
  const auto save = [&](std::shared_ptr<const PartitionReading> result) {
    stepReadings_.try_emplace(key, result);
    return result;
  };
  std::vector<math::ExprId> factors;
  if (product) {
    const auto *weight = weightFactors(operands(subject).front());
    if (!weight || weight->reading.empty())
      return save(nullptr);
    factors = weight->reading;
  } else if (const auto value = formulaValue(subject)) {
    factors.push_back(*value);
  } else {
    return save(nullptr);
  }
  const auto &entry = scope_.entry();
  const auto extents = scope_.answer(scope_.queries.extents(entry.type.getRows()));
  if (!extents || extents->size() != 1)
    return save(nullptr);
  auto read = scope_.answer(normalize::readIntervalPartitions(scope_.queries, entry, scope_.env, factors, true));
  if (!read || !*read)
    return save(nullptr);
  math::order_interval_partitions(scope_.queries.context(), **read);
  auto scaled = math::scale_interval_partitions(exact_, extents->front(), **read);
  const auto bound = scope_.answer(scope_.queries.answered(math::interval_partition_maximum(exact_, scaled)));
  if (!bound)
    return save(nullptr);
  return save(std::make_shared<PartitionReading>(PartitionReading{.partitions = std::move(scaled), .maximum = *bound}));
}

namespace {

// The step function's value at 0 at the target: interval_partition_values' first, a polylog function of the scaled
// partitions' arguments (the extent, then each partition's cut and integer weights).
std::expected<math::XId, math::Error> firstStepValue(math::ExactExprs &exact, llvm::ArrayRef<math::XId> arguments) {
  const auto function = exact.function(
      "interval product first value",
      [](std::span<const math::Integer> values,
         const math::Context &context) -> std::expected<std::optional<math::Integer>, math::Error> {
        auto steps = math::interval_partition_values(values, context);
        if (!steps)
          return std::unexpected(steps.error());
        return std::optional(steps->first);
      },
      math::Growth::constant, math::interval_partition_arguments);
  return exact.call(function, arguments);
}

// The largest |v| over the values a weight takes at the target, found when lowering writes the circuit (a weight with
// no bound by its form): the values of the coordinates it reads, as the loader decodes its register's codes.
struct FoundMaximum {
  std::uint32_t id;
  math::ExprId formula;
  std::string row, col;
  ShapeType rows;
  std::vector<std::string> families; // the families the weight reads, outermost first
  bool index = true;                 // the weight reads the row or the column

  [[nodiscard]] mlir::LogicalResult foundBound(construct::LowerContext &lx, math::Names &values) const {
    using construct::Slot;
    if (values.found.contains(id))
      return mlir::success();
    std::optional<std::vector<math::Integer>> extents = construct::extentsAt(lx, rows);
    if (!extents)
      return mlir::failure();
    std::vector<Slot> slots;
    for (const std::string &name : families) {
      const auto found = std::ranges::find_if(std::views::reverse(lx.families),
                                              [&](const construct::FamilyRegister &r) { return r.name == name; });
      if (found == lx.families.rend())
        return lx.reportInternalError("lowering a loader",
                                      std::format("A register must hold the family {}, found none", name));
      std::optional<std::vector<math::Integer>> familyExtents = construct::extentsAt(lx, found->shape);
      if (!familyExtents)
        return mlir::failure();
      slots.insert(slots.begin(), Slot{.name = name, .extents = *familyExtents}); // the later register higher
    }
    if (index)
      slots.push_back(Slot{.name = row, .extents = *extents});
    math::ExactExprs &x = lx.exact;
    math::Denoter denoter(x, lx.names, math::Powers::open); // as the circuit reads its values
    std::uint64_t slotBits = 0;
    for (const Slot &slot : slots) {
      MARBLE_CHECK(slotWidth, construct::widthOf(lx.builder, slot.extents));
      slotBits += *slotWidth;
    }
    std::vector<math::XId> moduli{x.number(math::Rational(0))};
    for (std::uint64_t code = 0; code < (std::uint64_t{1} << slotBits); ++code) { // as many as the loader's rotations
      std::optional<math::Denoter::Variables> at = construct::decode(code, slots);
      if (!at)
        continue; // padding
      if (index)
        (*at)[col] = (*at)[row]; // on a diagonal the column is the row
      std::expected<math::XId, math::Error> v = denoter.scalar(formula, *at);
      if (!v.has_value())
        return lx.declineOrReportFault("evaluating a stored value", "cannot evaluate a stored value", v.error());
      moduli.push_back(x.abs(*v));
    }
    values.found[id] = x.max(moduli);
    return mlir::success();
  }
};

// Fault `fallback-prices-by-evaluation`: the bound taken from the stored values, Σ f over the piece's rows (and
// columns), a closed formula that every target size evaluates by visiting each of them.
std::optional<math::XId> summedBound(construct::MatchContext &cx, const normalize::Term &comp, math::ExprId f) {
  math::Formulas &formulas = cx.queries.formulas();
  const auto summed = [&](math::ExprId body, const std::string &variable,
                          ShapeType shape) -> std::optional<math::ExprId> {
    std::optional<math::ExprId> bound =
        cx.queries.answered(math::abstract(formulas, body, variable, cx.queries.dialect().getBudget()));
    if (!bound)
      return std::nullopt;
    mlir::FailureOr<math::ExprId> sum = cx.build.formula(math::Formula{
        .op = math::FormulaOp::sum, .args = {*bound}, .shape = {shape.getSizes().begin(), shape.getSizes().end()}});
    return sum;
  };
  std::optional<math::ExprId> over = summed(f, comp.col, comp.type.getCols());
  over = over ? summed(*over, comp.row, comp.type.getRows()) : over;
  return over ? std::optional(cx.exact.abs(cx.exact.scalar(*over))) : std::nullopt;
}

} // namespace

std::optional<math::XId> DeclarationReading::foundMaximum(Term weight, math::ExprId value) {
  const auto read = coordinatesRead(weight);
  if (!read)
    return std::nullopt;
  const auto &entry = scope_.entry();
  const auto &env = scope_.env;
  // What the value reads names it: the match and the attach of one construction make one id.
  const auto shapeKey = [&](ShapeType shape) {
    std::string key;
    if (const auto extents = scope_.answer(scope_.queries.extents(shape)))
      for (const auto &extent : *extents)
        key += std::format("{},", extent.value());
    return key;
  };
  FoundMaximum found{.id = 0,
                     .formula = value,
                     .row = entry.row,
                     .col = entry.col,
                     .rows = entry.type.getRows(),
                     .families = {},
                     .index = read->row};
  std::string key = std::format("{} {} {} [{}]", value.value(), entry.row, entry.col, shapeKey(found.rows));
  for (const std::size_t family : read->families) {
    found.families.push_back(env[family].name);
    key += std::format(" {}[{}]", env[family].name, shapeKey(env[family].shape));
  }
  found.id = match_.foundId(key);
  if (!foundMade_.contains(found.id))
    foundMade_.try_emplace(found.id, std::make_shared<const construct::declaration::FoundValue>(
                                         construct::declaration::FoundValue::of(found)));
  return exact_.found(found.id);
}

std::optional<std::optional<math::XId>> DeclarationReading::entryReaderValue(Term term) {
  const auto operation = node(term).operation;
  const auto parts = operands(term);
  const auto &entry = scope_.entry();
  if (operation == Operation::magnitudeBound) {
    // A bound by the formula's form (Magnitude.h), else one found when lowering writes the circuit (foundMaximum).
    const auto value = formulaValue(parts.front());
    if (!value)
      return std::optional<math::XId>();
    // Read once for a weight: the subnormalization and each angle of the circuit name the same bound, and each
    // reading of it walked the weight's factors again (the ladder of both_indices_of_a_diagonal: twice a piece).
    if (const auto known = magnitudeBounds_.find(value->value()); known != magnitudeBounds_.end())
      return known->second;
    const auto read = [&]() -> std::optional<math::XId> {
      const auto bound = scope_.answer(construct::magnitudeBound(match_, entry, scope_.env, *value));
      if (!bound)
        return std::nullopt;
      if (compilerFault(CompilerFault::fallback_prices_by_evaluation))
        return summedBound(match_, entry, *value);
      if (*bound)
        return *bound;
      return foundMaximum(parts.front(), *value);
    };
    const std::optional<math::XId> bound = read();
    if (bound && !scope_.failed)
      magnitudeBounds_.try_emplace(value->value(), bound);
    return bound;
  }
  if (operation == Operation::stepsFirst) {
    const auto reading = stepsReading(parts.front());
    if (!reading)
      return std::optional<math::XId>();
    return scope_.answer(scope_.queries.answered(firstStepValue(exact_, reading->partitions.arguments)));
  }
  if (operation != Operation::maximumOver)
    return std::nullopt;
  // maximum_over(range, f): over a range of the row whose stored values are closed, the largest value of f at them
  // (a table: |v| at each code, the signed value under the fault table_bound_signed); else, where f is the
  // magnitude of a step function of the row, the largest magnitude of its scaled partitions (the interval
  // product).
  const auto subject = parts[1];
  const bool magnitude = node(subject).operation == Operation::magnitude;
  const auto inner = magnitude ? operands(subject).front() : subject;
  const auto range = parts[0];
  const bool ofRow =
      node(range).operation == Operation::ofIndex && node(operands(range).front()).operation == Operation::row;
  if (!ofRow)
    return std::optional<math::XId>();
  const auto shape = scope_.answer(scope_.queries.extents(entry.type.getRows()));
  if (!shape)
    return std::optional<math::XId>();
  std::vector<math::Integer> extents;
  for (const auto extent : *shape) {
    const auto number = exact_.count(exact_.size(extent), match_.fixed);
    if (!number)
      break;
    extents.push_back(*number);
  }
  if (extents.size() != shape->size()) {
    if (!magnitude || node(inner).operation != Operation::varyingProduct)
      return std::optional<math::XId>();
    // A step function of the row: the largest magnitude of its factors' scaled partitions (read once: stepsOf).
    const auto reading = stepsOf(inner);
    return reading ? std::optional(reading->maximum) : std::optional<math::XId>();
  }
  const auto value = formulaValue(inner);
  if (!value)
    return std::optional<math::XId>();
  const std::uint64_t wide = construct::unnarrowedWidthOf(extents);
  if (wide > math::kLargestTableWidth) // has_fixed_size answers false past the limits, with their notes
    return std::optional<math::XId>();
  const std::uint64_t codes = std::uint64_t{1} << wide;
  const auto &context = scope_.queries.context();
  // The table's mandatory work (its values, its stored codes and its angle transforms) is checked against the
  // allowance before any value is read, as its price checks it (StepFormsLoadedValues.cpp), and is spent once, there.
  if (construct::angleRefusal(context, static_cast<unsigned>(wide), false,
                              construct::fixedTableReadOps(extents, codes, extents.size())))
    return std::optional<math::XId>();
  math::Denoter denoter(exact_, match_.fixed); // a value that reads a parameter has no closed maximum
  const std::vector<construct::Slot> slots{construct::Slot{.name = entry.row, .extents = extents}};
  std::vector<math::XId> values;
  for (std::uint64_t code = 0; code < codes; ++code) {
    auto at = construct::decode(code, slots);
    if (!at)
      continue;
    (*at)[entry.col] = (*at)[entry.row];
    const auto v = denoter.scalar(*value, *at);
    if (!v)
      return std::optional<math::XId>();
    const bool signedBound = compilerFault(CompilerFault::table_bound_signed) && exact_.is_real(*v) == math::Truth::yes;
    values.push_back(magnitude && !signedBound ? exact_.abs(*v) : *v);
    if (context.meter_refused())
      return std::optional<math::XId>();
  }
  return std::optional(values.empty() ? exact_.number(math::Rational(0)) : exact_.max(values));
}

std::optional<ConditionAnswer> DeclarationReading::entryReaderCondition(Term term) {
  const auto operation = node(term).operation;
  const auto parts = operands(term);
  if (operation == Operation::isReal) {
    // Real by its form (as in the loaders: no part may be complex), else not: a value whose form allows a complex value
    // is loaded with its phase, which is right for a real value as well.
    const auto value = formulaValue(parts.front());
    if (!value)
      return ConditionAnswer("the value has no formula");
    const auto complex = scope_.answer(construct::mayBeComplex(match_, scope_.entry(), scope_.env, *value));
    if (!complex)
      return ConditionAnswer("the value's form is not read");
    return ConditionAnswer(!*complex);
  }
  if (operation == Operation::hasCoordinates)
    return ConditionAnswer(node(parts.front()).operation == Operation::coordinatesReadBy &&
                           coordinatesRead(operands(parts.front()).front()).has_value());
  if (operation == Operation::fixedSize && parts.size() == 1) {
    // has_fixed_size(the matched entry): every extent of its rows is a number.
    const auto extents = scope_.answer(scope_.queries.extents(scope_.entry().type.getRows()));
    if (!extents)
      return ConditionAnswer("the entry's extents are not read");
    const auto &context = scope_.queries.context();
    if (!llvm::all_of(*extents, [&](math::PolyId extent) { return context.constant_value(extent).has_value(); }))
      return ConditionAnswer(false);
    // A fixed size is one a table can hold: the limits are checked before any value is read, leaving their
    // notes (a table past them is not offered).
    std::vector<math::Integer> numbers;
    for (const auto extent : *extents) {
      const auto number = exact_.count(exact_.size(extent), match_.fixed);
      if (!number)
        return ConditionAnswer(false);
      numbers.push_back(*number);
    }
    const std::uint64_t wide = construct::unnarrowedWidthOf(numbers);
    return ConditionAnswer(match_.permitsWidth(wide, math::kLargestTableWidth, "diagonal table") &&
                           construct::permitsTable(match_, std::uint64_t{1} << wide, "diagonal table"));
  }
  if (operation == Operation::hasSteps)
    return ConditionAnswer(stepsReading(parts.front()) != nullptr);
  return std::nullopt;
}

ExpressionRef DeclarationReading::entryReaderExpression(Term term) {
  const auto &entry = node(term);
  const auto parts = operands(term);
  const auto expression = [](Formula formula) { return FrameworkAccess::expression(std::move(formula)); };
  if (entry.operation == Operation::varyingProduct) {
    const auto *weight = weightFactors(parts.front());
    const auto product = weight ? scope_.answer(match_.build.product(weight->reading)) : std::nullopt;
    if (!product) {
      (void)fault("Read the varying product of a weight's factors", entry.source);
      return expression(Formula());
    }
    return expression(readFormula(scope_, *product));
  }
  if (entry.operation == Operation::coordinatesNotRead) {
    const auto read = coordinatesRead(parts.front());
    if (!read) {
      (void)fault("Read the coordinates of a formula", entry.source);
      return expression(Formula());
    }
    return expression(Formula(read->row ? 0 : 1));
  }
  if (entry.operation == Operation::selectFormula) {
    const auto answer = decide(parts[0]);
    if (answer.truth == math::Tri::unknown) {
      (void)fault("Decide the condition of if_then_else where it is read", entry.source);
      return expression(Formula());
    }
    return expressions_.lookup(parts[answer.truth == math::Tri::true_ ? 1 : 2].position);
  }
  return nullptr;
}

} // namespace marble::normalize::declaration
