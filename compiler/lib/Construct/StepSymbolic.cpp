// The step list of a Pattern header: the symbolic reader of its circuit's operands (StepSymbolic.h).

#include "Construct/StepSymbolic.h"

#include "Construct/ComparisonParity.h"
#include "Construct/IntervalBounds.h"
#include "Select/Combinators.h"
#include "Support/PowerOfTwo.h"
#include "marble/Support/Check.h"
#include "marble/Transforms/Faults.h"
#include "marble/math/GuardSupport.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::construct::steps {

using marble::declaration::detail::TableKind;
using normalize::declaration::readFormula;
using normalize::declaration::valueOf;

bool SymbolicReader::bindBinders(Term term) {
  llvm::SmallVector<Term> pending{term};
  llvm::SmallVector<std::size_t> visited;
  while (!pending.empty()) {
    const auto next = pending.pop_back_val();
    if (checked_.contains(next.position) || llvm::is_contained(visited, next.position))
      continue;
    visited.push_back(next.position);
    if (substituted_.contains(next.position))
      continue; // read as its substituted formula: the binders under it are not read
    if (reading_.node(next).operation != Verb::binder) {
      llvm::append_range(pending, reading_.operands(next));
      continue;
    }
    if (fixed_.contains(next.position))
      continue;
    const auto binder = builder_ ? builder_->binderOf(next) : std::nullopt;
    if (!binder)
      return false;
    // The binder's exact parameter; the reading reads the binder as it.
    normalize::Build build(scope_.queries);
    const auto parameter = scope_.answer(
        build.formula(math::Formula{.op = math::FormulaOp::param, .name = std::string(builder_->binderName(*binder))}));
    if (!parameter || match_.exact.scalar(*parameter) != binder->variable)
      return false;
    reading_.bind(next, readFormula(scope_, *parameter));
  }
  checked_.insert(visited.begin(), visited.end());
  return true;
}

std::optional<Value> SymbolicReader::value(Term term) {
  if (!bindSubstitutions(term) || !bindBinders(term))
    return std::nullopt;
  const auto value = reading_.exactValue(term);
  // A value the reading found at the target (a bound with no closed form) belongs to the list that reads it.
  if (builder_)
    for (auto &found : reading_.foundValues())
      builder_->noteFound(std::move(found));
  return value;
}

std::optional<SymbolicReader::ListCoordinates> SymbolicReader::listCoordinates(Term list) {
  if (reading_.node(list).operation != marble::declaration::detail::Operation::coordinatesReadBy || !builder_)
    return std::nullopt;
  const auto read = reading_.coordinatesRead(reading_.operands(list).front());
  if (!read)
    return std::nullopt;
  ListCoordinates out;
  const auto &entry = scope_.entry();
  const auto axesOf = [&](const std::string &name, const std::string &column,
                          ShapeType shape) -> std::optional<llvm::SmallVector<ListAxis, 2>> {
    const auto extents = scope_.answer(match_.queries.extents(shape));
    if (!extents)
      return std::nullopt;
    llvm::SmallVector<ListAxis, 2> axes;
    for (std::size_t k = 0; k < extents->size(); ++k)
      axes.push_back(ListAxis{.name = name,
                              .column = column,
                              .path = extents->size() == 1
                                          ? std::vector<std::uint32_t>()
                                          : std::vector<std::uint32_t>{static_cast<std::uint32_t>(k + 1)},
                              .extent = match_.exact.size((*extents)[k])});
    return axes;
  };
  // The row lowest, then the families outermost first; in significance the innermost family first.
  if (read->row) {
    const auto side = Wires{.spans = {Span{.slot = shared_ ? Slot::input() : Slot::output(),
                                           .start = match_.exact.number(math::Rational(0)),
                                           .width = shared_ ? columnWidth_ : rowWidth_}}};
    llvm::append_range(out.wires.spans, side.spans);
  }
  for (const std::size_t f : read->families) {
    const auto &family = scope_.env[f];
    const auto width = select::widthOf(match_.exact, match_.queries, family.shape);
    if (mlir::failed(width))
      return std::nullopt;
    llvm::append_range(out.wires.spans, builder_->familyRegister(family.name, *width).spans);
  }
  for (const auto f : llvm::reverse(read->families)) {
    const auto axes = axesOf(scope_.env[f].name, "", scope_.env[f].shape);
    if (!axes)
      return std::nullopt;
    llvm::append_range(out.axes, *axes);
  }
  if (read->row) {
    const auto axes = axesOf(entry.row, entry.col, entry.type.getRows());
    if (!axes)
      return std::nullopt;
    llvm::append_range(out.axes, *axes);
  }
  return out;
}

bool SymbolicReader::bindSubstitutions(Term term) {
  using marble::declaration::detail::Operation;
  llvm::SmallVector<Term> pending{term};
  llvm::SmallVector<std::size_t> visited;
  while (!pending.empty()) {
    const auto next = pending.pop_back_val();
    if (llvm::is_contained(visited, next.position))
      continue;
    visited.push_back(next.position);
    if (reading_.node(next).operation != Operation::substituteValues) {
      llvm::append_range(pending, reading_.operands(next));
      continue;
    }
    // substituting(f, coordinates_read_by(f), values) or substituting(f, {c...}, {v...}): each axis of each coordinate
    // replaced by its binder's exact parameter (element k of a list's one binder, axis k of a coordinate's binder).
    const auto parts = reading_.operands(next);
    std::vector<std::pair<ListAxis, std::optional<Binder>>> axes;
    if (reading_.node(parts[1]).operation == Operation::coordinatesReadBy) {
      const auto list = listCoordinates(parts[1]);
      if (!list || parts.size() != 3)
        return false;
      for (std::size_t k = 0; k < list->axes.size(); ++k)
        axes.emplace_back(list->axes[k], builder_->binderOf(parts[2], static_cast<std::uint32_t>(k)));
    } else {
      const std::size_t count = (parts.size() - 1) / 2;
      const auto &entry = scope_.entry();
      for (std::size_t c = 0; c < count; ++c) {
        const auto side = reading_.node(parts[1 + c]).operation;
        if (side != Verb::row && side != Verb::column)
          return false;
        const auto extents = coordinateExtents(parts[1 + c]);
        if (!extents)
          return false;
        for (std::size_t k = 0; k < extents->size(); ++k) {
          const std::vector<std::uint32_t> path = extents->size() == 1
                                                      ? std::vector<std::uint32_t>()
                                                      : std::vector<std::uint32_t>{static_cast<std::uint32_t>(k + 1)};
          axes.emplace_back(ListAxis{.name = entry.row, .column = entry.col, .path = path, .extent = (*extents)[k]},
                            builder_->binderOf(parts[1 + count + c], static_cast<std::uint32_t>(k)));
        }
      }
    }
    const auto subject = reading_.formulaValue(parts[0]);
    if (!subject)
      return false;
    normalize::Build build(scope_.queries);
    std::vector<math::Substitution> substitutions;
    for (const auto &[axis, binder] : axes) {
      if (!binder)
        return false;
      const auto parameter = scope_.answer(build.formula(
          math::Formula{.op = math::FormulaOp::param, .name = std::string(builder_->binderName(*binder))}));
      if (!parameter)
        return false;
      substitutions.push_back(math::Substitution{.name = axis.name, .path = axis.path, .image = *parameter});
      if (!axis.column.empty())
        substitutions.push_back(math::Substitution{.name = axis.column, .path = axis.path, .image = *parameter});
    }
    const auto substituted = scope_.answer(scope_.queries.answered(
        math::substitute(scope_.queries.formulas(), *subject, substitutions, scope_.queries.dialect().getBudget())));
    if (!substituted)
      return false;
    math::ExprId loaded = *substituted;
    if (compilerFault(CompilerFault::loader_modulus_only)) {
      // Fault `loader-modulus-only`: the modulus of a weight's value at a code is loaded, sqrt(conj(v) * v), not v.
      const auto made = [&](math::FormulaOp op, std::vector<math::ExprId> args) {
        return scope_.answer(build.formula(math::Formula{.op = op, .args = std::move(args)}));
      };
      const auto conjugate = made(math::FormulaOp::conj, {loaded});
      const auto square = conjugate ? made(math::FormulaOp::mul, {*conjugate, loaded}) : std::nullopt;
      const auto modulus = square ? made(math::FormulaOp::sqrt, {*square}) : std::nullopt;
      if (!modulus)
        return false;
      loaded = *modulus;
    }
    reading_.bind(next, readFormula(scope_, loaded));
    substituted_.insert(next.position);
  }
  return true;
}

std::optional<std::vector<Value>> SymbolicReader::stepArguments(Term steps) {
  const auto reading = reading_.stepsReading(steps);
  if (!reading)
    return std::nullopt;
  return std::vector<Value>(reading->partitions.arguments.begin(), reading->partitions.arguments.end());
}

Wires SymbolicReader::coordinate(bool rows) const {
  const bool output = rows && !shared_;
  return Wires{.spans = {Span{.slot = output ? Slot::output() : Slot::input(),
                              .start = match_.exact.number(math::Rational(0)),
                              .width = output ? rowWidth_ : columnWidth_}}};
}

std::optional<Wires> SymbolicReader::coordinate(Term side) const {
  const auto operation = reading_.node(side).operation;
  if (operation != Verb::row && operation != Verb::column)
    return std::nullopt;
  return coordinate(operation == Verb::row);
}

std::optional<ShapeType> SymbolicReader::shapeOf(Term side) const {
  const auto operation = reading_.node(side).operation;
  if (operation == Verb::row)
    return scope_.type().getRows();
  if (operation == Verb::column)
    return scope_.type().getCols();
  return std::nullopt;
}

std::optional<Wires> SymbolicReader::wires(Term term) {
  if (reading_.node(term).operation != Verb::qubits)
    return std::nullopt;
  return coordinate(reading_.operands(term).front());
}

std::optional<Wires> SymbolicReader::coordinateWires(Term coordinate) {
  if (const auto list = listCoordinates(coordinate))
    return list->wires;
  return this->coordinate(coordinate);
}

std::optional<llvm::SmallVector<Value, 2>> SymbolicReader::coordinateExtents(Term coordinate) {
  if (const auto list = listCoordinates(coordinate)) {
    llvm::SmallVector<Value, 2> extents;
    for (const auto &axis : list->axes)
      extents.push_back(axis.extent);
    return extents;
  }
  const auto shape = shapeOf(coordinate);
  if (!shape)
    return std::nullopt;
  const auto extents = scope_.answer(match_.queries.extents(*shape));
  if (!extents)
    return std::nullopt;
  llvm::SmallVector<Value, 2> sizes;
  for (const auto extent : *extents)
    sizes.push_back(match_.exact.size(extent));
  return sizes;
}

std::optional<ShapeType> SymbolicReader::shape(Term range) {
  if (reading_.node(range).operation != Verb::ofIndex)
    return std::nullopt;
  return shapeOf(reading_.operands(range).front());
}

std::optional<StatePreparation> SymbolicReader::state(Term prepareState, const Wires &q) {
  const auto &node = reading_.node(prepareState);
  const auto operands = reading_.operands(prepareState);
  const auto kind = static_cast<TableKind>(node.literal.magnitude);
  if (kind == TableKind::uniformRange) {
    const auto range = shape(operands[1]);
    if (!range)
      return std::nullopt;
    return StatePreparation{.shape = *range};
  }
  if (kind != TableKind::listed)
    return std::nullopt;
  const bool onInput = q.spans.size() == 1 && q.spans.front().slot == Slot::input();
  StatePreparation table{.shape = onInput ? scope_.type().getCols() : scope_.type().getRows(), .table = true};
  for (const Term amplitude : operands.drop_front()) {
    const auto found = value(amplitude);
    if (!found)
      return std::nullopt;
    table.values.push_back(*found);
  }
  if (mlir::failed(prepareAngles(match_, table)))
    return std::nullopt;
  return table;
}

std::optional<bool> SymbolicReader::decided(Term condition) {
  if (!bindBinders(condition))
    return std::nullopt;
  const auto answer = reading_.decide(condition);
  if (answer.truth == math::Tri::unknown)
    return std::nullopt;
  return answer.truth == math::Tri::true_;
}

std::optional<Value> SymbolicReader::extent(Term range) {
  if (!bindBinders(range))
    return std::nullopt;
  const auto size = valueOf(scope_, reading_.range(range).size());
  if (!size || scope_.failed)
    return std::nullopt;
  return match_.exact.scalar(*size);
}

bool SymbolicReader::readAt(Term binder, Value value) {
  const auto number = match_.exact.rational(value);
  if (reading_.node(binder).operation != Verb::binder || !number || !number->is_integer())
    return false;
  normalize::Build build(scope_.queries);
  const auto integer = scope_.answer(build.integer(number->numerator()));
  if (!integer)
    return false;
  reading_.bind(binder, readFormula(scope_, *integer));
  fixed_.insert(binder.position);
  return true;
}

namespace {

// A test's tree while it is read: a node's index, or a constant where the formula decides it.
using TestRead = std::variant<bool, std::uint32_t>;

// The nodes of a coordinate test, a connective of constants folded (an `all` with a false part is false, ...).
struct TestNodes {
  CoordinateTest &test;
  TestRead negate(TestRead read) {
    if (const auto *answer = std::get_if<bool>(&read))
      return !*answer;
    auto &node = test.nodes[std::get<std::uint32_t>(read)];
    node.negated = !node.negated;
    return read;
  }
  TestRead connective(CoordinateTest::Node::Kind kind, llvm::ArrayRef<TestRead> parts) {
    const bool absorbing = kind == CoordinateTest::Node::Kind::any;
    CoordinateTest::Node node{.kind = kind};
    for (const auto &part : parts) {
      if (const auto *answer = std::get_if<bool>(&part)) {
        if (*answer == absorbing)
          return absorbing;
      } else {
        node.children.push_back(std::get<std::uint32_t>(part));
      }
    }
    if (node.children.empty())
      return !absorbing;
    if (node.children.size() == 1)
      return node.children.front();
    test.nodes.push_back(std::move(node));
    return static_cast<std::uint32_t>(test.nodes.size() - 1);
  }
};

} // namespace

std::optional<CoordinateTest> SymbolicReader::coordinateTest(Term condition) {
  if (!bindBinders(condition))
    return std::nullopt;
  const auto formula = valueOf(scope_, reading_.formula(condition));
  if (!formula || scope_.failed)
    return std::nullopt;
  auto &formulas = scope_.queries.formulas();
  CoordinateTest test{.wires = coordinate(true), .shape = scope_.type().getRows()};
  TestNodes nodes{test};
  bool failed = false;
  using Out = std::optional<TestRead>;
  using Frame = TraversalFrame<math::ExprId, Out>;
  const auto read = Frame::run(*formula, [&](math::ExprId e) -> Frame {
    const auto guard = math::as_guard_support(formulas, e);
    if (!guard)
      co_return Out();
    const auto operation = math::node(formulas, guard->predicate).op;
    const auto arguments = math::node(formulas, guard->predicate).args; // a copy: the arena may grow below
    const bool negated = guard->negated;
    if (operation == math::FormulaOp::logical_and || operation == math::FormulaOp::logical_or) {
      llvm::SmallVector<TestRead, 2> parts;
      for (const auto argument : arguments) {
        const auto part = co_await argument;
        if (!part)
          co_return Out();
        parts.push_back(*part);
      }
      const auto kind =
          operation == math::FormulaOp::logical_and ? CoordinateTest::Node::Kind::all : CoordinateTest::Node::Kind::any;
      const auto joined = nodes.connective(kind, parts);
      co_return Out(negated ? nodes.negate(joined) : joined);
    }
    auto comparison = guard->predicate;
    const bool unequal = operation == math::FormulaOp::ne; // a != b is not (a == b)
    if (unequal) {
      const auto equal = scope_.answer(
          normalize::Build(scope_.queries).formula(math::Formula{.op = math::FormulaOp::eq, .args = arguments}));
      if (!equal) {
        failed = true;
        co_return Out();
      }
      comparison = *equal;
    } else if (operation != math::FormulaOp::eq && operation != math::FormulaOp::lt &&
               operation != math::FormulaOp::le && operation != math::FormulaOp::gt &&
               operation != math::FormulaOp::ge) {
      co_return Out();
    }
    const auto conjunction = scope_.answer(literalsOf(match_, scope_.entry(), scope_.env, comparison));
    if (!conjunction || !*conjunction)
      co_return Out();
    TestRead result = !(*conjunction)->never;
    if (!(*conjunction)->never) {
      llvm::SmallVector<TestRead, 2> parts;
      for (const auto &literal : (*conjunction)->literals) {
        test.comparisons.push_back({.axis = static_cast<std::uint32_t>(literal.component),
                                    .bound = literal.threshold,
                                    .atLeast = literal.above});
        test.nodes.push_back({.comparison = static_cast<std::uint32_t>(test.comparisons.size() - 1)});
        parts.emplace_back(static_cast<std::uint32_t>(test.nodes.size() - 1));
      }
      result = nodes.connective(CoordinateTest::Node::Kind::all, parts);
    }
    co_return Out(negated != unequal ? nodes.negate(result) : result);
  });
  if (failed || scope_.failed)
    return std::nullopt;
  if (read) {
    // Decided on every value of the coordinate (a comparison its range settles): no comparison to write.
    if (const auto *decided = std::get_if<bool>(&*read))
      return CoordinateTest{.decided = *decided, .wires = test.wires, .shape = test.shape};
    test.root = std::get<std::uint32_t>(*read);
    return test;
  }
  // A parity of the coordinate's bits (its outer negations taken off).
  auto inner = *formula;
  bool negated = false;
  while (math::node(formulas, inner).op == math::FormulaOp::logical_not) {
    negated = !negated;
    inner = math::node(formulas, inner).args.front();
  }
  const auto parity = scope_.answer(readComparisonParity(match_, scope_.entry(), scope_.env, inner));
  if (!parity || !*parity)
    return std::nullopt;
  test.comparisons.clear();
  test.nodes.clear();
  for (const auto &reading : (*parity)->readings)
    test.parity.push_back(
        {.axis = static_cast<std::uint32_t>(reading.component), .position = reading.position, .mask = reading.mask});
  test.holdsWhenOdd = (*parity)->failsOnOdd == negated;
  return test;
}

mlir::FailureOr<std::vector<StepList>> readPatternSteps(normalize::declaration::DeclarationReading &reading,
                                                        normalize::declaration::Scope &scope, MatchContext &match,
                                                        const marble::declaration::detail::Arena &terms, Term circuit,
                                                        std::string_view header, bool fallback, Value rowWidth,
                                                        Value columnWidth, bool sharedCoordinates) {
  SymbolicReader reader(reading, scope, match, rowWidth, columnWidth, sharedCoordinates);
  StepBuilder builder(reader, terms, match.exact, header, columnWidth, rowWidth);
  reader.attach(builder);
  builder.setFallback(fallback);
  return std::move(builder).finish(circuit);
}

mlir::FailureOr<bool> unitaryBlock(const StepList &list, const select::Inventory &inventory, MatrixType type,
                                   math::ExactExprs &exact, normalize::Queries &queries) {
  if (type.getRows() != type.getCols() || !list.fresh().empty() || !list.opening().empty() || !list.parts().empty() ||
      exact.is_zero(inventory.temporaries) != math::Truth::yes || exact.is_zero(inventory.ancillas) != math::Truth::yes)
    return false;
  // No qubit beside the coordinates' (the priced circuit keeps none and borrows none: a kind that projects inside
  // its own gates, as the character block's top bits, counts the qubits it projects among the ancillas), and no step
  // that runs projects or holds storage. The steps that run are walked from the root: a repeat whose count is proved
  // 0 runs none of its body (the narrowed ranges of a transform that narrows nothing); belowBound postselects its
  // register below its bound.
  llvm::SmallVector<BlockId, 8> pending{list.root()};
  while (!pending.empty()) {
    for (const auto index : list.block(pending.pop_back_val())) {
      const Step &step = list.steps()[index];
      if (step.kind == &padding || step.kind == &postselectZero || step.kind == &belowBound || step.kind == &allocate ||
          step.kind == &part)
        return false;
      if (step.kind == &repeat && !step.values.empty() && exact.is_zero(step.values.front()) == math::Truth::yes)
        continue;
      llvm::append_range(pending, step.blocks);
    }
  }
  const auto extents = queries.extents(type.getRows());
  if (mlir::failed(extents))
    return mlir::failure();
  return llvm::all_of(*extents, [&](math::PolyId extent) {
    const auto exponent = compiler::exponentOfTwo(queries.context(), extent);
    if (!exponent)
      return false;
    const auto *polynomial = std::get_if<math::PolyId>(&*exponent);
    return !polynomial || queries.context().is_integral(*polynomial);
  });
}

} // namespace marble::construct::steps
