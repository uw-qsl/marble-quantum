// The step list on an entry's registers: a header whose when() reads EntryRegisters writes its circuit in the verbs;
// this reads it into register circuit choices (one per alternative), each a StepPlan priced once and written per size.

#include <ranges>

#include "Construct/CircuitTermEquality.h"
#include "Construct/RegisterCircuit.h"
#include "Construct/StepList.h"
#include "Select/Combinators.h"
#include "marble/Support/Check.h"

namespace marble::construct::steps {

mlir::FailureOr<declaration::RegisterCircuitPrice> priceRegisterCircuit(const StepPlan &plan, MatchContext &match) {
  MARBLE_CHECK(priced, price(plan.list, match.exact, match.queries, PriceMode::leaf, &match.fixed));
  return declaration::RegisterCircuitPrice{.inventory = std::move(priced->inventory),
                                           .claim = std::move(priced->claim),
                                           .declined = std::move(priced->declined),
                                           .unfinished = std::move(priced->unfinished)};
}

mlir::LogicalResult writeRegisterCircuit(const StepPlan &plan, LowerContext &lower,
                                         llvm::ArrayRef<circuit::Qubit> input, llvm::ArrayRef<circuit::Qubit> output) {
  return writeAll(plan.list, lower, input, output);
}

namespace {

using marble::declaration::detail::Access;
using marble::declaration::detail::TableKind;

// Operands on the entry's registers: values found by the exact reader, row.qubits() the output and column.qubits()
// the input, found matrices, the entry's shapes.
class RegisterReader final : public OperandReader {
public:
  RegisterReader(declaration::RegisterMatch &reading, Value rowWidth, Value columnWidth)
      : reading_(reading), rowWidth_(rowWidth), columnWidth_(columnWidth) {}

  std::optional<Value> value(Term term) override { return reading_.exact_value(term); }

  std::optional<Wires> wires(Term term) override {
    const auto *node = reading_.terms.find(term);
    if (!node || node->operation != Verb::qubits)
      return std::nullopt;
    return coordinateWires(reading_.terms.operands(*node).front());
  }

  // row the output, column the input (their qubits() too).
  std::optional<Wires> coordinateWires(Term coordinate) override {
    const auto *side = reading_.terms.find(coordinate);
    if (!side || (side->operation != Verb::row && side->operation != Verb::column))
      return std::nullopt;
    const bool rows = side->operation == Verb::row;
    return Wires{.spans = {Span{.slot = rows ? Slot::output() : Slot::input(),
                                .start = reading_.context.exact.number(math::Rational(0)),
                                .width = rows ? rowWidth_ : columnWidth_}}};
  }

  // Each component's extent of the row (the output's shape) or the column (the input's), the first component first.
  std::optional<llvm::SmallVector<Value, 2>> coordinateExtents(Term coordinate) override {
    const auto *side = reading_.terms.find(coordinate);
    if (!side || (side->operation != Verb::row && side->operation != Verb::column))
      return std::nullopt;
    const auto type = reading_.entry.type;
    const std::optional<std::vector<math::PolyId>> extents =
        reading_.context.queries.extents(side->operation == Verb::row ? type.getRows() : type.getCols());
    if (!extents)
      return std::nullopt;
    llvm::SmallVector<Value, 2> sizes;
    for (const auto extent : *extents)
      sizes.push_back(reading_.context.exact.size(extent));
    return sizes;
  }

  const declaration::FoundValue *found(Term matrix) override { return reading_.found_of(matrix); }

  void bind(Term binder, Value variable) override { reading_.bind_binder(binder, variable); }

  std::vector<ChildCircuit> circuitsOf(Term matrix) override {
    const auto *circuits = reading_.circuits_of(matrix);
    return circuits ? *circuits : std::vector<ChildCircuit>();
  }

  // An enclosing family's index (family_index): the innermost family of its name in the entry's
  // environment, its register's components the last lowest.
  std::optional<FamilyComponent> familyComponent(Term index) override {
    const auto *named = reading_.family_index_of(index);
    if (!named)
      return std::nullopt;
    const auto &env = reading_.environment;
    const auto newestFirst = std::views::reverse(env);
    const auto family =
        std::ranges::find_if(newestFirst, [&](const normalize::Family &f) { return f.name == named->family; });
    if (family == newestFirst.end())
      return std::nullopt;
    const auto extents = reading_.context.queries.extents(family->shape);
    if (mlir::failed(extents) || named->component >= extents->size())
      return std::nullopt;
    auto &exact = reading_.context.exact;
    std::vector<Value> widths;
    for (const auto extent : *extents)
      widths.push_back(exact.width(exact.size(extent)));
    std::vector<Value> below{exact.number(math::Rational(0))};
    for (std::size_t later = named->component + 1; later < widths.size(); ++later)
      below.push_back(widths[later]);
    return FamilyComponent{.family = named->family,
                           .registerWidth = exact.add(widths),
                           .start = exact.add(below),
                           .width = widths[named->component]};
  }

  std::optional<StatePreparation> state(Term prepareState, const Wires &q) override {
    const auto *node = reading_.terms.find(prepareState);
    if (!node)
      return std::nullopt;
    const auto operands = reading_.terms.operands(*node);
    const auto kind = static_cast<TableKind>(node->literal.magnitude);
    const bool onInput = q.spans.size() == 1 && q.spans.front().slot == Slot::input();
    const auto type = reading_.entry.type;
    if (kind == TableKind::uniformRange) {
      const auto range = shape(operands[1]);
      if (!range)
        return std::nullopt;
      return StatePreparation{.shape = *range};
    }
    if (kind != TableKind::listed)
      return std::nullopt;
    StatePreparation table{.shape = onInput ? type.getCols() : type.getRows(), .table = true};
    for (const Term amplitude : operands.drop_front()) {
      const auto found = reading_.exact_value(amplitude);
      if (!found)
        return std::nullopt;
      table.values.push_back(*found);
    }
    if (mlir::failed(prepareAngles(reading_.context, table)))
      return std::nullopt;
    return table;
  }

  std::optional<ShapeType> shape(Term range) override {
    const auto *node = reading_.terms.find(range);
    if (!node || node->operation != Verb::ofIndex)
      return std::nullopt;
    const auto *side = reading_.terms.find(reading_.terms.operands(*node).front());
    if (!side)
      return std::nullopt;
    if (side->operation == Verb::row)
      return reading_.entry.type.getRows();
    if (side->operation == Verb::column)
      return reading_.entry.type.getCols();
    return std::nullopt;
  }

private:
  declaration::RegisterMatch &reading_;
  Value rowWidth_;
  Value columnWidth_;
};

// A size as the record names it: an extent's polynomial as written (L, 2^n), else the exact value's text.
std::string sizeText(const math::ExactExprs &exact, Value size) {
  const auto &node = exact.node(size);
  if (node.op == math::XOp::size)
    return exact.context().text(math::PolyId(node.leaf));
  return exact.text(size);
}

// The condition of accept_at_sizes_where as premises: `size == bound` and `size >= bound` joined by &&, each side an
// exact value of the entry, in the order written.
mlir::FailureOr<std::vector<SizePremise>> sizePremises(const declaration::RegisterMatch &reading,
                                                       marble::declaration::Condition condition,
                                                       std::string_view printedName) {
  using marble::declaration::detail::Operation;
  const auto &exact = reading.context.exact;
  std::vector<SizePremise> premises;
  llvm::SmallVector<Term, 4> waiting{Access::id(condition)};
  while (!waiting.empty()) {
    const Term term = waiting.pop_back_val();
    const auto *node = reading.terms.find(term);
    const auto operands = node ? reading.terms.operands(*node) : llvm::ArrayRef<Term>();
    if (node && node->operation == Operation::conjunction) {
      waiting.append(operands.rbegin(), operands.rend());
      continue;
    }
    if (!node || (node->operation != Operation::equal && node->operation != Operation::atLeast) || operands.size() != 2)
      return reading.context.reportInternalError(
          printedName, "accept_at_sizes_where takes sizes compared with bounds (size == bound, size >= bound) joined "
                       "by &&");
    const auto size = reading.exact_value(operands[0]);
    const auto bound = reading.exact_value(operands[1]);
    if (!size || !bound)
      return reading.context.reportInternalError(printedName,
                                                 "accept_at_sizes_where compares exact values of the entry's sizes");
    premises.push_back({.size = *size,
                        .bound = *bound,
                        .atLeast = node->operation == Operation::atLeast,
                        .sizeText = sizeText(exact, *size)});
  }
  return premises;
}

} // namespace
} // namespace marble::construct::steps

namespace marble::construct::declaration {

namespace {

// Evaluates its values and writes nothing.
mlir::LogicalResult writeEvaluated(steps::WriteContext &ctx, const steps::Step &step) {
  for (const steps::Value value : step.values)
    MARBLE_CHECK_OK(steps::exactValue(ctx, value));
  return mlir::success();
}
const steps::StepKind evaluatedFirst{.name = "values evaluated first", .write = writeEvaluated, .writtenWires = 0};

} // namespace

mlir::FailureOr<std::shared_ptr<const steps::StepList>>
readNodeSteps(RegisterMatch &reading, marble::declaration::Circuit circuit, std::string_view printedName) {
  using steps::Term;
  auto &match = reading.context;
  const auto type = reading.entry.type;
  const auto rows = select::widthOf(match.exact, match.queries, type.getRows());
  const auto columns = select::widthOf(match.exact, match.queries, type.getCols());
  if (mlir::failed(rows) || mlir::failed(columns))
    return mlir::failure();
  steps::RegisterReader reader(reading, *rows, *columns);
  steps::StepBuilder builder(reader, reading.terms, match.exact, printedName, *columns, *rows);
  const Term root = marble::declaration::detail::Access::id(circuit);
  // the angles of the circuit's rotations, in the order written
  steps::Step angles{.kind = &evaluatedFirst, .source = builder.sourceOf(root)};
  llvm::SmallVector<Term, 16> waiting{root};
  while (!waiting.empty()) {
    const Term term = waiting.pop_back_val();
    const auto operands = builder.operands(term);
    if (builder.verbOf(term) == steps::Verb::rotate && operands.size() == 2)
      if (const auto angle = builder.value(operands[1]))
        angles.values.push_back(*angle);
    waiting.append(operands.rbegin(), operands.rend());
  }
  if (!angles.values.empty())
    builder.emit(std::move(angles));
  MARBLE_CHECK(lists, std::move(builder).finish(root));
  if (lists->size() != 1)
    return match.reportInternalError(printedName, "a construction selection composes writes one circuit");
  return std::make_shared<const steps::StepList>(std::move(lists->front()));
}

mlir::FailureOr<RegisterCircuitChoices> readStepChoices(RegisterMatch &reading, marble::declaration::Circuit circuit,
                                                        std::string_view printedName, std::string_view detail,
                                                        llvm::function_ref<marble::declaration::Circuit()> rebuild,
                                                        llvm::function_ref<std::optional<math::XId>()> subnormalization,
                                                        std::optional<marble::declaration::Condition> sizes) {
  auto &match = reading.context;
  std::vector<steps::SizePremise> premises;
  if (sizes) {
    MARBLE_CHECK(read, steps::sizePremises(reading, *sizes, printedName));
    premises = *std::move(read);
  }
  const auto type = reading.entry.type;
  const auto rows = select::widthOf(match.exact, match.queries, type.getRows());
  const auto columns = select::widthOf(match.exact, match.queries, type.getCols());
  if (mlir::failed(rows) || mlir::failed(columns))
    return mlir::failure();
  steps::RegisterReader reader(reading, *rows, *columns);
  const auto build = [&](steps::Term term) {
    steps::StepBuilder builder(reader, reading.terms, match.exact, printedName, *columns, *rows);
    return std::move(builder).finish(term);
  };
  const auto read = [&](marble::declaration::Circuit term) {
    return steps::alternativesOf(marble::declaration::detail::Access::id(term), reading.terms, build);
  };
  MARBLE_CHECK(alternatives, read(circuit));
  if (rebuild) {
    // a development check, charged to no meter: the circuit read again
    const math::MeterScope check(match.exact.context(), math::ScopeKind::check, match.queries.checkSteps());
    const auto again = read(rebuild());
    if (!check.refusal() && (mlir::failed(again) || again->size() != alternatives->size() ||
                             llvm::any_of(llvm::zip_equal(*again, *alternatives), [](const auto &pair) {
                               return std::get<0>(pair).lists != std::get<1>(pair).lists;
                             })))
      return match.reportInternalError(printedName, kRepeatableCircuitMessage);
  }
  RegisterCircuitChoices choices;
  for (auto &written : *alternatives) {
    for (std::size_t alternative = 0; alternative < written.lists.size(); ++alternative) {
      auto &list = written.lists[alternative];
      const auto facts = steps::derive(list);
      std::optional<math::XId> alpha;
      if (written.subnormalization || alternative > 0) {
        // The subnormalization written beside the circuit in alternatives(...), else the header's, with
        // subnormalization_of(matrix) reading this list's circuit of a found part.
        reading.candidate = alternative;
        alpha = written.subnormalization ? reading.exact_value(*written.subnormalization) : subnormalization();
        reading.candidate = 0;
        if (!alpha)
          return match.reportInternalError(printedName, written.subnormalization
                                                            ? "alternatives(...) needs a subnormalization with an "
                                                              "exact value for each circuit"
                                                            : "subnormalization() must have an exact value for each "
                                                              "circuit");
      }
      choices.push_back({.circuit = RegisterCircuit(std::make_shared<const steps::StepPlan>(
                             steps::StepPlan{.list = std::move(list), .sizes = premises})),
                         .detail = facts.description.empty() ? std::string(detail) : facts.description,
                         .sigma1 = facts.sigma1,
                         .state = facts.states,
                         .provesFixedDiagonalNorm = facts.provesFixedDiagonalNorm,
                         .fixedStates = facts.fixedStates,
                         .fallback = facts.fallback,
                         .alpha = alpha});
    }
  }
  return choices;
}

} // namespace marble::construct::declaration
