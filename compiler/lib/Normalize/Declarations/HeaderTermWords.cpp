// Reading the rule words beyond a header's core forms (HeaderReading.h): lists of matrices and their groups, choices in
// a right side, index images, exchanges and substitutions of matrices, two-index coordinates, and the conditions these
// words ask.

#include "Normalize/Declarations/HeaderReadingSupport.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/SaveAndRestore.h"

#include <array>

namespace marble::normalize::declaration {

using namespace header_reading;

namespace {

bool requiresValue(Operation operation) {
  return operation == Operation::baseTwoLogarithm || operation == Operation::powerBase ||
         operation == Operation::integerExponent || operation == Operation::firstOf;
}

// The row or the column a coordinate node names; none for any other node.
std::optional<Axis> sideOf(const Node &coordinate) {
  if (coordinate.operation == Operation::row) {
    return Axis::row;
  }
  if (coordinate.operation == Operation::column) {
    return Axis::column;
  }
  return std::nullopt;
}

} // namespace

// A header's terms are read by descending through them: as deep as the terms of one case nest, a depth fixed by the
// header's own text when it is compiled, never by the program being compiled.
// NOLINTBEGIN(misc-no-recursion)
// The index images of index_images(entry, side), kept for the match (an image list is read when it is asked).
IndexImages &HeaderReading::imagesOf(NodeId id, Mode mode) {
  const auto parts = operands(node(id));
  const auto side =
      node(id).operation == Operation::indexImages && parts.size() == 2 ? coordinate(parts[1]) : std::nullopt;
  if (!side) {
    unsupported(node(id));
    return images_.emplace_front(FormulaOperand(keep(Formula())), Axis::row);
  }
  return images_.emplace_front(FormulaOperand(formula(parts.front(), mode)), *side);
}

std::int64_t HeaderReading::axesCount(const Node &axes, Mode mode) {
  const NodeId subject = operands(axes).front();
  if (const auto side = sideOf(node(subject))) {
    return static_cast<std::int64_t>(Coordinate(*side).axes().size());
  }
  return static_cast<std::int64_t>(index(subject, mode).axes().size());
}

// The values of a one_of(...) requirement of `slot`; none where it has none.
std::optional<llvm::SmallVector<std::int64_t>> HeaderReading::literalChoicesOf(const Node &slot) const {
  for (const NodeId required : operands(slot)) {
    const Node &choice = node(required);
    if (choice.operation != Operation::oneOf) {
      continue;
    }
    llvm::SmallVector<std::int64_t> values;
    for (const NodeId value : operands(choice)) {
      const auto literal = smallInteger(node(value).literal);
      if (!literal) {
        return std::nullopt;
      }
      values.push_back(*literal);
    }
    return values;
  }
  return std::nullopt;
}

// A comprehension coordinate: the row, the column, an index, or pair(start, offset), whose two indices are the two
// axes of one new coordinate.
std::optional<ComprehensionCoordinates> HeaderReading::coordinates(NodeId side, Mode mode) {
  const Node &coordinate = node(side);
  if (const auto axis = sideOf(coordinate)) {
    return ComprehensionCoordinates(*axis == Axis::row ? row : column);
  }
  if (coordinate.operation == Operation::pairOfIndices) {
    const auto parts = operands(coordinate);
    const Index &start = index(parts.front(), mode);
    const Index &offset = index(parts[1], mode);
    const Index &both = keep(Index(start.range(), offset.range()));
    // The entry reads each index of the pair as that axis of the coordinate.
    written_[parts.front().position] = Value{.formula = &keep(both.axis(0))};
    written_[parts[1].position] = Value{.formula = &keep(both.axis(1))};
    return ComprehensionCoordinates(both);
  }
  if (const Value bound = read(side, mode); bound.index) {
    return ComprehensionCoordinates(*bound.index);
  }
  return std::nullopt;
}

std::optional<HeaderReading::Value> HeaderReading::readRuleWord(const Node &current, Mode mode) {
  const llvm::SmallVector<NodeId, 3> parts(operands(current));
  const auto keepFormula = [&](Formula value) { return Value{.formula = &keep(std::move(value))}; };
  const auto keepMatrix = [&](Matrix value) { return Value{.matrix = &keep(std::move(value))}; };
  const bool matrixSort = current.sort == Sort::matrix;
  const Operation operation = current.operation;
  if (operation == Operation::reduced) {
    return keepMatrix(reduced(matrix(parts.front(), mode)));
  }
  if (operation == Operation::exactValue) {
    return keepFormula(exact_value(formula(parts.front(), mode)));
  }
  if (operation == Operation::branch) {
    // if_ in a right side: the branch its condition decides (choicesDecided has made sure it is decided).
    if (mode != Mode::written || parts.size() != 3) {
      unsupported(current);
      return matrixSort ? keepMatrix(Matrix()) : keepFormula(Formula());
    }
    FormulaCondition decided = test(parts.front());
    if (matrixSort) {
      return keepMatrix(choose(std::move(decided), matrix(parts[1], mode), matrix(parts[2], mode)));
    }
    return keepFormula(choose(std::move(decided), formula(parts[1], mode), formula(parts[2], mode)));
  }
  if (operation == Operation::magnitude && mode == Mode::written) {
    // abs(value): -value where value is proved negative, value where that is refuted (choicesDecided).
    Formula &value = formula(parts.front(), mode);
    return keepFormula(choose(proves(value < Formula(0)), Formula(-1) * value, value));
  }
  if (operation == Operation::axes) {
    return keepFormula(Formula(axesCount(current, mode)));
  }
  if (operation == Operation::eachGroup) {
    const llvm::SaveAndRestore grouped(inGroupPattern_, mode == Mode::pattern);
    const Matrix &pattern = matrix(parts.front(), mode);
    if (mode == Mode::pattern && !groupedSummandPattern(pattern)) {
      fault("write each_group around a sum_over of scaled matrix terms in lhs()", current.source);
    }
    return keepMatrix(Each(pattern));
  }
  if (operation == Operation::exchange) {
    const Matrix &body = matrix(parts.front(), mode);
    const Index &first = index(parts[1], mode);
    const Index &second = index(parts[2], mode);
    const std::array renames{IndexRename{.from = first, .to = second}, IndexRename{.from = second, .to = first}};
    // A matrix built in the right side is written first, so that its indices can be renamed.
    return keepMatrix(substitute(isSlot(node(parts.front()).operation) ? body : as_value(body), renames));
  }
  if (operation == Operation::substitute && matrixSort) {
    const Matrix &body = matrix(parts.front(), mode);
    const Matrix subject = isSlot(node(parts.front()).operation) ? body : as_value(body);
    if (node(parts[1]).sort == Sort::matrix) {
      return keepMatrix(substitute(subject, matrix(parts[1], mode), matrix(parts[2], mode)));
    }
    return keepMatrix(substitute(subject, index(parts[1], mode), index(parts[2], mode)));
  }
  if (operation == Operation::comprehension && parts.size() == 3 &&
      (node(parts[1]).operation == Operation::pairOfIndices || node(parts[2]).operation == Operation::pairOfIndices)) {
    // The coordinates first: a pair's indices read, in the entry, as the axes of its coordinate. Only there: what is
    // read meanwhile is forgotten afterwards, so that a later use of the same indices (another pair of them, say)
    // reads them as indices again.
    llvm::DenseMap<std::size_t, Value> outside = written_;
    const auto rows = coordinates(parts[1], mode);
    const auto columns = coordinates(parts[2], mode);
    if (!rows || !columns) {
      unsupported(current);
      written_ = std::move(outside);
      return keepMatrix(Matrix());
    }
    const Value made = keepMatrix(entry_comprehension(formula(parts.front(), mode), *rows, *columns));
    written_ = std::move(outside);
    return made;
  }
  return std::nullopt;
}

// A one_of(...) placeholder is made while the case is made, wherever the case uses it: the matcher tries the case once
// with each of its values, and it knows only the choices made then (LegacyRule.h, fillChoices). One that only when() or
// the right side reads would otherwise be made later, and never take a value.
void HeaderReading::readChoiceSlots() {
  llvm::SmallDenseSet<std::size_t, 16> seen;
  llvm::SmallVector<NodeId, 16> pending{terms_.left, terms_.right, terms_.condition};
  while (!pending.empty()) {
    const NodeId next = pending.pop_back_val();
    if (!seen.insert(next.position).second) {
      continue;
    }
    const Node &part = node(next);
    if (isSlot(part.operation) && !pattern_.contains(next.position) && literalChoicesOf(part)) {
      (void)readSlot(next, part);
    }
    llvm::append_range(pending, operands(part));
  }
}

// The decisions and partial values the right side reads, with their enclosing list, if any.
void HeaderReading::findRightSideChoices() {
  struct Visit {
    NodeId id;
    std::optional<NodeId> list;
  };
  llvm::SmallDenseSet<std::size_t, 16> seen;
  llvm::SmallVector<Visit, 16> pending{{.id = terms_.right, .list = std::nullopt}};
  while (!pending.empty()) {
    const Visit next = pending.pop_back_val();
    if (!seen.insert(next.id.position).second) {
      continue;
    }
    const Node &part = node(next.id);
    const auto parts = operands(part);
    // An exchange or a substitution of the indices of a matrix has no value where a family or a comprehension of the
    // matrix is named as one of them (the renaming would capture it): a partial value like the others.
    const bool renamesIndices =
        part.sort == Sort::matrix &&
        (part.operation == Operation::exchange ||
         (part.operation == Operation::substitute && parts.size() == 3 && node(parts[1]).sort != Sort::matrix));
    if ((part.operation == Operation::branch && (part.sort == Sort::formula || part.sort == Sort::matrix)) ||
        part.operation == Operation::magnitude || requiresValue(part.operation) || renamesIndices) {
      rightSideChoices_.push_back({.node = next.id, .list = next.list});
    }
    std::optional<NodeId> list = next.list;
    if ((part.operation == Operation::sum || part.operation == Operation::product) && !parts.empty() &&
        listSlots_.contains(parts.front().position)) {
      list = parts.front();
    }
    for (const NodeId operand : parts) {
      pending.push_back({.id = operand, .list = list});
    }
  }
}

// Each decision and partial value must be known for every term it reads: where one is not, the case does not apply.
bool HeaderReading::choicesDecided() {
  auto *scope = FrameworkAccess::currentScope();
  const auto decided = [&](const RightSideChoice &choice) {
    written_.clear();
    const Node &part = node(choice.node);
    if (requiresValue(part.operation)) {
      return !formula(choice.node, Mode::written).empty();
    }
    if (part.operation == Operation::exchange || part.operation == Operation::substitute) {
      return !matrix(choice.node, Mode::written).empty(); // the indices renamed: findRightSideChoices
    }
    const NodeId operand = operands(part).front();
    const FormulaCondition condition =
        part.operation == Operation::branch ? test(operand) : proves(formula(operand, Mode::written) < Formula(0));
    return condition.decide().truth != math::Tri::unknown;
  };
  for (const RightSideChoice &choice : rightSideChoices_) {
    if (!choice.list) {
      if (!decided(choice)) {
        return false;
      }
      continue;
    }
    const Each<Formula> *terms = read(*choice.list, Mode::written).terms;
    if (scope == nullptr || terms == nullptr) {
      return false;
    }
    const std::size_t count = FrameworkAccess::expression(*terms)->boundFormulas().size();
    for (std::size_t ordinal = 0; ordinal < count; ++ordinal) {
      const llvm::SaveAndRestore position(scope->formulaOrdinal, std::optional(ordinal));
      if (!decided(choice)) {
        return false;
      }
    }
  }
  written_.clear();
  return true;
}

// Under each_group the matcher asks when() of each group it reads (MatrixGroups.cpp, groupIfAllowed): the condition
// becomes one of the group's body, the matrix its pattern scales.
void HeaderReading::askConditionOfEachGroup() {
  const Node &pattern = node(terms_.left);
  llvm::SmallVector<NodeId, 8> pending(operands(pattern));
  std::optional<NodeId> group;
  while (!pending.empty() && !group) {
    const NodeId next = pending.pop_back_val();
    if (node(next).operation == Operation::eachGroup) {
      group = next;
    }
    llvm::append_range(pending, operands(node(next)));
  }
  if (!group) {
    return;
  }
  const Value read = pattern_.lookup(group->position);
  if (!read.matrix) {
    return;
  }
  // Each(sum_over(list, scale * body)): the repeated pattern, its sum over the list, the scaled term, its body.
  ExpressionRef body = FrameworkAccess::expression(*read.matrix);
  for (int depth = 0; depth < 3 && body && !body->operands.empty(); ++depth) {
    body = body->operands.back();
  }
  if (body && body->form == Form::matrixJoin) {
    const auto separate = llvm::find_if(body->operands, [](const ExpressionRef &part) { return part->separate; });
    body = separate == body->operands.end() ? nullptr : *separate;
  }
  if (!body) {
    unsupported(node(*group));
    return;
  }
  written_.clear();
  body->conditions.push_back(test(terms_.condition));
  written_.clear();
  conditionPerGroup_ = true;
}

// sum_over(list, bracket(c)) >= 1: c holds for some term of the list. For a list of formulas, asked of one term at a
// time with the list read as that term; for a list of matrices, of each matrix the list took.
std::optional<FormulaCondition> HeaderReading::forSomeTerm(const Node &comparison) {
  const auto sides = operands(comparison);
  if (comparison.operation != Operation::atLeast || sides.size() != 2) {
    return std::nullopt;
  }
  const Node &sum = node(sides.front());
  const Node &one = node(sides.back());
  const auto parts = operands(sum);
  if (sum.operation != Operation::sum || sum.sort == Sort::matrix || parts.size() != 2 ||
      one.operation != Operation::integer || smallInteger(one.literal) != 1) {
    return std::nullopt;
  }
  const Node &body = node(parts.back());
  if (body.operation != Operation::bracket || body.operandCount != 1 ||
      node(operands(body).front()).sort != Sort::condition) {
    return std::nullopt;
  }
  const NodeId list = parts.front();
  const NodeId condition = operands(body).front();
  const auto &termTest = node(condition);
  if (const auto asked = operands(termTest); termTest.operation == Operation::applies && asked.size() == 1) {
    const Node &subject = node(asked.front());
    if (subject.operation == Operation::comprehension && subject.operandCount == 1 &&
        operands(subject).front() == list) {
      auto queried =
          appliesNow(namedRule(termTest), matrix(asked.front(), Mode::written), termTest.literal.magnitude == 0);
      return FormulaCondition([queried = std::move(queried)] { return declaration::some(queried); });
    }
  }
  if (node(list).sort == Sort::matrix) {
    // reads(list, index) of a list of matrices: whether some matrix of the list reads the index.
    const Node &reads = node(condition);
    const auto read = operands(reads);
    const Value matrices = this->read(list, Mode::written);
    if (reads.operation != Operation::reads || read.size() != 2 || read.front() != list || !matrices.matrixParts) {
      unsupported(reads);
      return constant(false);
    }
    FormulaCondition some = depends_on(*matrices.matrixParts, index(read.back(), Mode::written));
    return FormulaCondition([some = std::move(some)] { return some.any(); });
  }
  const Each<Formula> *terms = read(list, Mode::written).terms;
  if (terms == nullptr) {
    return std::nullopt;
  }
  oneTerm_ = OneTerm{.list = list.position, .term = &keep(Formula())};
  written_.clear();
  (void)test(condition);
  oneTerm_.reset();
  written_.clear();
  return FormulaCondition(
      std::function<ConditionAnswer(bool, math::Tri)>([this, terms, list, condition](bool, math::Tri sought) {
        ConditionAnswer none(false);
        auto *scope = FrameworkAccess::currentScope();
        if (scope == nullptr) {
          return ConditionAnswer(std::string_view("a list read outside a match"));
        }
        llvm::SmallVector<math::ExprId, 4> values;
        for (const FormulaPart &part : FrameworkAccess::expression(*terms)->boundFormulas()) {
          values.push_back(part.value);
        }
        for (const math::ExprId value : values) {
          oneTerm_ = OneTerm{.list = list.position, .term = &keep(readFormula(*scope, value))};
          written_.clear();
          const ConditionAnswer answer = test(condition).decide(false, sought);
          oneTerm_.reset();
          written_.clear();
          if (answer.truth == math::Tri::true_) {
            return answer;
          }
          if (answer.truth == math::Tri::unknown) {
            none = answer;
          }
        }
        return none;
      }));
}

// The conditions of the rule words (Language.h) a header asks in when(); none for another node.
std::optional<FormulaCondition> HeaderReading::ruleWordTest(const Node &current) {
  const llvm::SmallVector<NodeId, 2> parts(operands(current));
  const Operation operation = current.operation;
  if (operation == Operation::anyParameter) {
    const Formula *subject = &formula(parts.front(), Mode::written);
    return FormulaCondition([subject] { return readsAParameter(*subject); });
  }
  if (operation == Operation::signKnown) {
    const Formula &value = formula(parts.front(), Mode::written);
    return proves(value > Formula(0)) || proves(value < Formula(0)) || proves(value == Formula(0));
  }
  if (operation == Operation::containsPart) {
    if (parts.size() != 2 || node(parts.front()).sort == Sort::matrix) {
      unsupported(current);
      return constant(false);
    }
    const Formula *subject = &formula(parts.front(), Mode::written);
    const Formula *pattern = &formula(parts.back(), Mode::pattern);
    // A pattern that leaves something open (Formula{}, Condition{}) is matched at every part of the value; one that
    // leaves nothing open is a value, found where a part is that value.
    if (holdsAWildcard(parts.back())) {
      return FormulaCondition([subject, pattern] { return contains_a_match(*subject, *pattern); });
    }
    return FormulaCondition([subject, pattern] { return contains(*subject, *pattern); });
  }
  if (operation == Operation::reads && parts.size() == 2 && node(parts.front()).sort == Sort::matrix) {
    const Value subject = read(parts.front(), Mode::written);
    if (!subject.matrixParts) {
      unsupported(current);
      return constant(false);
    }
    return depends_on(*subject.matrixParts, index(parts.back(), Mode::written));
  }
  if (operation == Operation::equal && parts.size() == 2 && node(parts.front()).sort == Sort::matrix &&
      node(parts.back()).operation == Operation::identity) {
    // A matrix and the identity: whether the matrix, as it was matched, is the identity.
    const Matrix *subject = &matrix(parts.front(), Mode::written);
    return FormulaCondition([subject] { return is_identity(as_written(*subject)); });
  }
  if (operation == Operation::oneToOne) {
    // is_one_to_one(index_images(entry, side)): the images, together, determine the coordinate.
    const Node &images = node(parts.front());
    const auto side = images.operation == Operation::indexImages && images.operandCount == 2
                          ? coordinate(operands(images)[1])
                          : std::nullopt;
    if (!side) {
      unsupported(current);
      return constant(false);
    }
    const IndexImages *read = &imagesOf(parts.front(), Mode::written);
    return FormulaCondition([read, axis = *side] { return distinct(read->inverse_axes(axis)); });
  }
  if (operation == Operation::imagesFillTheOtherSide) {
    // images_fill_the_other_side(index_images(entry, side)): undecided where an extent or a start cannot be read.
    const IndexImages *read = &imagesOf(parts.front(), Mode::written);
    return FormulaCondition(
        std::function<ConditionAnswer(bool, math::Tri)>([read](bool, math::Tri) { return read->fillTheOtherSide(); }));
  }
  return std::nullopt;
}
// NOLINTEND(misc-no-recursion)

} // namespace marble::normalize::declaration
