#include "Normalize/Declarations/DeclarationReading.h"

#include "Construct/Diagonal.h"
#include "Construct/Registers.h"
#include "Normalize/IntegerPhase.h"
#include "Normalize/Written.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/Canonical.h"
#include "marble/math/GuardSupport.h"
#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

namespace marble::normalize::declaration {
namespace {
using marble::declaration::detail::Operation;
using marble::declaration::detail::Sort;

std::optional<math::FormulaOp> formulaOperation(Operation operation, Sort sort) {
  using enum math::FormulaOp;
  if (operation == Operation::divide)
    return sort == Sort::index ? div : quotient;
  static constexpr auto readings = std::to_array<std::pair<Operation, math::FormulaOp>>({
      {Operation::subtract, sub},
      {Operation::shiftRight, shr},
      {Operation::bitAnd, bit_and},
      {Operation::bitXor, bit_xor},
      {Operation::modulo, mod},
      {Operation::power, pow},
      {Operation::parity, parity},
      {Operation::phase, phase},
      {Operation::exponential, exp},
      {Operation::equal, eq},
      {Operation::unequal, ne},
      {Operation::less, lt},
      {Operation::atMost, le},
      {Operation::greater, gt},
      {Operation::atLeast, ge},
      {Operation::conjunction, logical_and},
      {Operation::disjunction, logical_or},
      {Operation::negation, logical_not},
  });
  const auto found = llvm::find_if(readings, [&](const auto &reading) { return reading.first == operation; });
  return found == std::end(readings) ? std::nullopt : std::optional(found->second);
}

} // namespace

namespace {

bool matchesSignExponent(Scope &scope, math::ExprId exponent, const Expression &pattern) {
  llvm::SmallVector<const Expression *> pending{&pattern};
  llvm::SmallPtrSet<const Expression *, 8> seen;
  while (!pending.empty()) {
    const auto &operand = *pending.pop_back_val();
    if (!seen.insert(&operand).second)
      continue;
    if (operand.form != Form::coordinate && operand.form != Form::formulaOperation && !operand.literal)
      return false;
    for (const auto &child : operand.operands)
      pending.push_back(child.get());
  }
  const auto &formulas = scope.queries.formulas();
  const auto expected = valueOf(scope, Formula(std::make_shared<Expression>(pattern)));
  if (!expected || !math::integral(formulas, *expected))
    return false;
  Build build(scope.queries);
  const auto difference = scope.answer(build.formula({.op = math::FormulaOp::sub, .args = {exponent, *expected}}));
  return difference && scope.answer(scope.queries.even(scope.entry(), scope.env, *difference)).value_or(false);
}

} // namespace

std::optional<EquivalentOperation> readEquivalentOperation(Scope &scope, math::ExprId subject,
                                                           const Expression &pattern) {
  using enum math::FormulaOp;
  auto &queries = scope.queries;
  if (pattern.operation != pow || pattern.operands.size() != 2 || pattern.operands.front()->literal != -1)
    return std::nullopt;

  Build build(queries);
  const auto reading = scope.answer(integerPhaseOf(build, scope.entry(), scope.env, subject));
  if (!reading || !*reading)
    return std::nullopt;
  const auto modulus = scope.answer(queries.canonicalIn(scope.entry(), scope.env, (**reading).m));
  if (!modulus || queries.context().constant_value(*modulus) != math::Rational(2))
    return std::nullopt;
  const auto base = scope.answer(build.integer(-1));
  if (!base)
    return std::nullopt;
  return EquivalentOperation{.arguments = {*base, (**reading).e}, .matchesLastArgument = matchesSignExponent};
}

// A failed check of the construction's own while its declaration is read, reported as every such check is
// (MatchContext::reportInternalError): a compiler fault, or, after the meter in force refused, that refusal.
bool DeclarationReading::fault(std::string_view message, std::source_location source) {
  scope_.failed = true;
  (void)match_.reportInternalError("reading a construction declaration", message, source);
  return false;
}

std::optional<Axis> DeclarationReading::side(Term term) const {
  if (node(term).operation == Operation::row)
    return Axis::row;
  if (node(term).operation == Operation::column)
    return Axis::column;
  return std::nullopt;
}

bool DeclarationReading::isCoordinateRange(Term term) const {
  return node(term).operation == Operation::ofIndex && side(operands(term).front()).has_value();
}

Matrix DeclarationReading::pattern(Term term) {
  const Term pattern = operands(term).front();
  Term body = pattern;
  while (node(body).operation == Operation::asWritten)
    body = operands(body).front();
  if (node(body).operation == Operation::diagonal)
    matchedDiagonalWeight_ = operands(body).front();
  return Matrix(read(pattern));
}

bool DeclarationReading::symmetricPattern(Term term) const {
  llvm::SmallVector<Term> pending{term};
  llvm::SmallDenseSet<std::size_t, 8> seen;
  while (!pending.empty()) {
    const auto next = pending.pop_back_val();
    if (!seen.insert(next.position).second)
      continue;
    const auto operation = node(next).operation;
    const auto parts = operands(next);
    if (operation == Operation::row || operation == Operation::column)
      return false;
    if (operation == Operation::diagonal && isCoordinateRange(parts[1])) {
      pending.push_back(parts.front());
      continue;
    }
    if (operation == Operation::bitAnd || operation == Operation::bitXor || operation == Operation::equal ||
        operation == Operation::unequal || operation == Operation::add || operation == Operation::multiply) {
      if (side(parts[0]) && side(parts[1]) && side(parts[0]) != side(parts[1]))
        continue;
    }
    // Equal shapes have the same range and the same number of axes on both sides.
    if (scope_.type().getRows() == scope_.type().getCols() &&
        (operation == Operation::ofIndex || operation == Operation::axes) && side(parts.front()))
      continue;
    llvm::append_range(pending, parts);
  }
  return true;
}

Formula DeclarationReading::formula(Term term) { return Formula(read(term)); }

std::optional<math::XId> DeclarationReading::exactValue(Term term,
                                                        llvm::function_ref<math::XId(math::ExprId)> scopedValue) {
  using Frame = TraversalFrame<Term, std::optional<math::XId>>;
  llvm::DenseMap<std::size_t, std::optional<math::XId>> values;
  return Frame::run(term, [&](Term next) -> Frame {
    if (const auto found = values.find(next.position); found != values.end())
      co_return found->second;
    const auto parts = operands(next);
    const auto operation = node(next).operation;
    const auto save = [&](std::optional<math::XId> value) {
      values.try_emplace(next.position, value);
      return value;
    };
    // A Value term bound to a formula (a weight at a code) is read at points only: one opaque leaf of its formula,
    // valued at a point by the denoter, never its exact operations (a product of k sums multiplied out into its
    // polynomial, k² work where the base read the formula once a point).
    if (boundValues_.contains(next.position)) {
      const auto value = valueOf(scope_, formula(next));
      if (!value)
        co_return save(std::nullopt);
      if (math::reads_free(scope_.queries.formulas(), *value))
        co_return save(scopedValue ? std::optional(scopedValue(*value)) : std::nullopt);
      co_return save(exact_.opaque_scalar(*value));
    }
    if (operation == Operation::closedProduct) {
      const auto product = closedProduct(parts.front());
      if (!product && !scope_.failed)
        (void)fault("Check a reading of the weight's factors before reading their closed product", node(next).source);
      co_return save(product);
    }
    if (operation == Operation::selectFormula) {
      // if_then_else: the branch its decided condition picks; the other is never read.
      const auto answer = decide(parts[0]);
      if (answer.truth == math::Tri::unknown)
        co_return save(std::nullopt);
      co_return save(co_await parts[answer.truth == math::Tri::true_ ? 1 : 2]);
    }
    if (const auto loaded = entryReaderValue(next))
      co_return save(*loaded);
    if (operation == Operation::piConstant)
      co_return save(exact_.pi());
    if (operation == Operation::imaginaryUnit)
      co_return save(exact_.imag());
    if (operation == Operation::argument || operation == Operation::arccosine) {
      const auto value = co_await parts.front();
      if (!value)
        co_return save(std::nullopt);
      co_return save(operation == Operation::argument ? exact_.arg(*value) : exact_.acos(*value));
    }
    if (operation == Operation::magnitude || operation == Operation::sign) {
      const auto value = co_await parts.front();
      if (!value)
        co_return save(std::nullopt);
      const auto magnitude = exact_.abs(*value);
      co_return save(operation == Operation::magnitude ? magnitude : exact_.quotient(*value, magnitude));
    }
    if (operation == Operation::add || operation == Operation::subtract || operation == Operation::multiply ||
        operation == Operation::divide) {
      const auto left = co_await parts[0];
      const auto right = co_await parts[1];
      if (!left || !right)
        co_return save(std::nullopt);
      if (operation == Operation::add)
        co_return save(exact_.add(*left, *right));
      if (operation == Operation::subtract)
        co_return save(exact_.sub(*left, *right));
      if (operation == Operation::multiply)
        co_return save(exact_.mul(*left, *right));
      if (node(next).sort == Sort::formula)
        co_return save(exact_.quotient(*left, *right));
    }
    const auto value = valueOf(scope_, formula(next));
    if (!value)
      co_return save(std::nullopt);
    if (math::reads_free(scope_.queries.formulas(), *value))
      co_return save(scopedValue ? std::optional(scopedValue(*value)) : std::nullopt);
    co_return save(exact_.scalar(*value));
  });
}

std::optional<math::XId> DeclarationReading::normalization(Term term, Build &build) {
  llvm::SmallVector<Term> pending{term};
  llvm::SmallDenseSet<std::size_t, 8> seen;
  while (!pending.empty()) {
    const auto next = pending.pop_back_val();
    if (!seen.insert(next.position).second)
      continue;
    const auto operation = node(next).operation;
    if (operation == Operation::magnitude || operation == Operation::sign || operation == Operation::closedProduct ||
        operation == Operation::maximumOver || operation == Operation::magnitudeBound ||
        operation == Operation::stepsFirst || operation == Operation::selectFormula)
      return exactValue(term);
    llvm::append_range(pending, operands(next));
  }
  bool missingRange = false;
  const auto value = scope_.answer(write(build, formula(term), Written::tightened, &missingRange));
  if (missingRange)
    FormulaCondition::noteMissingRange();
  return value.transform([&](math::ExprId id) { return exact_.scalar(id); });
}

Range DeclarationReading::range(Term term) {
  (void)read(term);
  if (const auto found = ranges_.find(term.position); found != ranges_.end())
    return found->second;
  (void)fault("Use an interval or a matched index's range", node(term).source);
  return Range(Formula(0));
}

ExpressionRef DeclarationReading::slot(Term term) {
  const auto &entry = node(term);
  auto expression = std::make_shared<Expression>(
      Expression{.form = entry.sort == Sort::matrix ? Form::matrix : Form::formula,
                 .category = entry.sort == Sort::index ? FormulaCategory::integral : FormulaCategory::any,
                 .separate = entry.operation == Operation::eachSlot,
                 .oneOccurrence = entry.operation == Operation::anySlot});
  for (const Term requirement : operands(term)) {
    const auto parts = operands(requirement);
    const auto operation = node(requirement).operation;
    if (operation == Operation::noIndex || operation == Operation::anyIndex) {
      expression->readings.push_back({.axis = Axis::any_index, .required = operation == Operation::anyIndex});
    } else if (operation == Operation::matches) {
      expression->operands.push_back(expressions_.lookup(parts.front().position));
    } else {
      (void)fault("Use a supported placeholder requirement", node(requirement).source);
    }
  }
  return expression;
}

ExpressionRef DeclarationReading::substituteValue(Term term) {
  const auto parts = operands(term);
  const auto at = [&](std::size_t index) { return Formula(expressions_.lookup(parts[index].position)); };
  const auto subject = valueOf(scope_, at(0));
  const auto selected = valueOf(scope_, at(1));
  const auto replacement = valueOf(scope_, at(2));
  auto &formulas = scope_.queries.formulas();
  if (!subject || !selected || !replacement) {
    (void)fault("Substitution needs a value for the formula, its selected part and the replacement", node(term).source);
    return FrameworkAccess::expression(Formula());
  }
  const auto &selection = math::node(formulas, *selected);
  llvm::SmallVector<std::pair<math::ExprId, math::ExprId>, 2> substitutions{{*selected, *replacement}};
  if (selection.op == math::FormulaOp::eq || selection.op == math::FormulaOp::ne) {
    Build build(scope_.queries);
    const auto reverse =
        scope_.answer(build.formula({.op = selection.op, .args = {selection.args[1], selection.args[0]}}));
    if (reverse && *reverse != *selected)
      substitutions.emplace_back(*reverse, *replacement);
  }
  const auto result = scope_.answer(scope_.queries.answered(math::replace(formulas, *subject, substitutions)));
  return result ? FrameworkAccess::expression(readFormula(scope_, *result)) : FrameworkAccess::expression(Formula());
}

void DeclarationReading::clearMatchViews() {
  intervalSupports_.clear();
  stepReadings_.clear();
  magnitudeBounds_.clear();
  partitionProducts_.clear();
  predicateSupports_.clear();
  weightFactors_.clear();
  closedProducts_.clear();
}

void DeclarationReading::bind(Term term, Formula formula) {
  clearMatchViews();
  // Only the expressions that read this index change when a qubit filter tries its next position.
  if (expressions_.contains(term.position)) {
    llvm::SmallVector<std::size_t> pending{term.position};
    llvm::SmallDenseSet<std::size_t, 8> seen;
    while (!pending.empty()) {
      const auto next = pending.pop_back_val();
      if (!seen.insert(next).second)
        continue;
      expressions_.erase(next);
      ranges_.erase(next);
      if (const auto users = expressionUsers_.find(next); users != expressionUsers_.end())
        llvm::append_range(pending, users->second);
    }
  }
  expressions_.insert_or_assign(term.position, FrameworkAccess::expression(std::move(formula)));
  if (node(term).sort == Sort::formula)
    boundValues_.insert(term.position);
  else
    boundValues_.erase(term.position);
}

ExpressionRef DeclarationReading::read(Term term) {
  using Frame = TraversalFrame<Term, ExpressionRef>;
  return Frame::run(term, [&](Term current) -> Frame {
    if (const auto previous = expressions_.find(current.position); previous != expressions_.end())
      co_return previous->second;
    const auto &entry = node(current);
    if (entry.operation == Operation::slot || entry.operation == Operation::eachSlot ||
        entry.operation == Operation::anySlot) {
      for (const auto condition : operands(current))
        if (node(condition).operation == Operation::matches)
          (void)(co_await operands(condition).front());
    } else {
      const bool newExpression = registeredExpressions_.insert(current.position).second;
      for (const auto child : operands(current)) {
        if (newExpression)
          expressionUsers_[child.position].push_back(current.position);
        (void)(co_await child);
      }
    }
    if (entry.sort == Sort::weightFactors) {
      expressions_.try_emplace(current.position, nullptr);
      co_return nullptr;
    }
    if (entry.sort == Sort::range) {
      const auto parts = operands(current);
      const auto operand = [&](std::size_t index) { return Formula(expressions_.lookup(parts[index].position)); };
      if (entry.operation == Operation::interval) {
        ranges_.try_emplace(current.position, operand(0), operand(1));
      } else if (entry.operation == Operation::ofIndex) {
        const auto axis = side(parts.front());
        const auto bounds =
            axis ? Coordinate(*axis).range() : Range::ofIndex(expressions_.lookup(parts.front().position));
        ranges_.try_emplace(current.position, bounds);
      }
      expressions_.try_emplace(current.position, nullptr);
      co_return nullptr;
    }
    auto result = readNode(current);
    expressions_.try_emplace(current.position, result);
    co_return result;
  });
}

std::optional<std::int64_t> DeclarationReading::wholeNumber(const ExpressionRef &expression) {
  const auto value = valueOf(scope_, Formula(expression));
  if (!value)
    return std::nullopt;
  const auto &number = math::node(scope_.queries.formulas(), *value);
  if (number.op != math::FormulaOp::integer || !number.number.is_integer())
    return std::nullopt;
  return number.number.numerator().as_int64_safe_to_negate();
}

ExpressionRef DeclarationReading::readNode(Term term) {
  const auto &entry = node(term);
  const auto parts = operands(term);
  const auto operand = [&](std::size_t index) { return expressions_.lookup(parts[index].position); };
  const auto asFormula = [&](std::size_t index) { return Formula(operand(index)); };
  const auto expression = [](Formula formula) { return FrameworkAccess::expression(std::move(formula)); };
  if (entry.operation == Operation::row || entry.operation == Operation::column) {
    return expression(Coordinate(*side(term)));
  }
  if (entry.operation == Operation::powerOfTwo)
    return expression(Formula(powerOfTwo(asFormula(0)) ? 1 : 0));
  if (entry.operation == Operation::truth) {
    return expression(entry.literal.magnitude == 0 ? bracket(Formula(0) != Formula(0))
                                                   : bracket(Formula(0) == Formula(0)));
  }
  if (entry.operation == Operation::substitute)
    return substituteValue(term);
  if (entry.operation == Operation::integer) {
    auto value = math::Integer::from_natural(entry.literal.magnitude);
    if (entry.literal.negative)
      value = -value;
    if (const auto small = value.as_int64_safe_to_negate())
      return expression(Formula(*small));
    const auto result =
        scope_.answer(Build(scope_.queries).formula({.op = math::FormulaOp::integer, .number = math::Rational(value)}));
    return result ? expression(readFormula(scope_, *result)) : expression(Formula());
  }
  if (entry.operation == Operation::slot || entry.operation == Operation::eachSlot ||
      entry.operation == Operation::anySlot) {
    return slot(term);
  }
  if (entry.operation == Operation::wildcard) {
    return expression(Formula());
  }
  if (entry.operation == Operation::asWritten && entry.sort == Sort::matrix)
    return operand(0);
  if (entry.operation == Operation::comprehension) {
    return FrameworkAccess::expression(entry_comprehension(asFormula(0)));
  }
  if (entry.operation == Operation::sum && entry.sort == Sort::matrix)
    return std::make_shared<Expression>(
        Expression{.form = Form::matrixFamily, .matrixOperation = Kind::sum, .operands = {operand(0), operand(1)}});
  if (entry.operation == Operation::diagonal) {
    // Matching a diagonal proves that the two coordinate shapes agree.
    if (isCoordinateRange(parts[1]))
      return FrameworkAccess::expression(diagonal_with_entry(asFormula(0)));
    const auto bounds = ranges_.find(parts[1].position);
    if (bounds == ranges_.end()) {
      (void)fault("Use an interval or a matched index's range", entry.source);
      return FrameworkAccess::expression(Matrix());
    }
    auto diagonal = FrameworkAccess::expression(diagonal_with_entry(asFormula(0)));
    diagonal->conditions.push_back(row.range() == bounds->second && column.range() == bounds->second);
    return diagonal;
  }
  if (entry.operation == Operation::identity) {
    return FrameworkAccess::expression(Matrix(FormulaCondition([&scope = scope_] {
      return scope.answer(scope.queries.isIdentityOnSupport(scope.term, scope.env)).value_or(false);
    })));
  }
  if (entry.operation == Operation::add) {
    return expression(asFormula(0) + asFormula(1));
  }
  if (entry.operation == Operation::multiply) {
    return expression(asFormula(0) * asFormula(1));
  }
  if (entry.operation == Operation::bracket) {
    return operand(0);
  }
  if (entry.operation == Operation::in) {
    const auto found = ranges_.find(parts[1].position);
    if (found != ranges_.end())
      return expression(bracket(asFormula(0).in(found->second)));
    (void)fault("Read a bound range in the condition", entry.source);
    return expression(Formula());
  }
  if (entry.operation == Operation::size) {
    if (node(parts.front()).sort == Sort::range) {
      const auto found = ranges_.find(parts.front().position);
      if (found != ranges_.end())
        return expression(found->second.size());
      (void)fault("Read the size of a bound range", entry.source);
      return expression(Formula());
    }
    return expression(Formula(static_cast<std::int64_t>(operand(0)->boundFormulas().size())));
  }
  if (entry.operation == Operation::closedCount || entry.operation == Operation::varyingCount) {
    const auto *weight = weightFactors(parts.front());
    const auto counted = entry.operation == Operation::closedCount ? &construct::DiagonalWeight::constants
                                                                   : &construct::DiagonalWeight::reading;
    return expression(Formula(static_cast<std::int64_t>(weight ? (weight->*counted).size() : 0)));
  }
  if (auto loaded = entryReaderExpression(term))
    return loaded;
  if (entry.operation == Operation::varyingFactor) {
    // The position must be a whole number where it is read (a repeat's binder bound to one value).
    const auto *weight = weightFactors(parts[0]);
    const auto position = wholeNumber(operand(1));
    if (!weight || !position || *position < 0 || static_cast<std::size_t>(*position) >= weight->reading.size()) {
      (void)fault("Read a varying factor at a whole-number position below varying_count()", entry.source);
      return expression(Formula());
    }
    return expression(readFormula(scope_, weight->reading[static_cast<std::size_t>(*position)]));
  }
  if (entry.operation == Operation::testOf) {
    // A factor that is a bracket [c] is the Boolean test c (a condition is read as its bracket formula); its complement
    // written by value (1 - [c]) is the test not c: what the predicate plan reads as a test is one here, with its sign.
    const auto factor = asFormula(0);
    const auto value = valueOf(scope_, factor);
    auto &formulas = scope_.queries.formulas();
    const auto guard = value ? math::as_guard_support(formulas, *value) : std::nullopt;
    if (!guard) {
      (void)fault("Read test_of on a factor that is a bracket of a condition", entry.source);
      return expression(Formula());
    }
    if (!guard->arithmeticComplement)
      return operand(0);
    normalize::Build build(scope_.queries);
    const auto test =
        scope_.answer(build.formula(math::Formula{.op = math::FormulaOp::logical_not, .args = {guard->bracket}}));
    if (!test) {
      (void)fault("Read test_of on the complement of a bracket", entry.source);
      return expression(Formula());
    }
    return expression(readFormula(scope_, *test));
  }
  if (entry.operation == Operation::axes) {
    const auto type = scope_.type();
    const auto shape = side(parts.front()) == Axis::row ? type.getRows() : type.getCols();
    return expression(Formula(static_cast<std::int64_t>(shape.getSizes().size())));
  }
  {
    if (const auto operation = formulaOperation(entry.operation, entry.sort)) {
      std::vector<ExpressionRef> arguments;
      for (const auto part : parts)
        arguments.push_back(expressions_.lookup(part.position));
      return std::make_shared<Expression>(
          Expression{.form = Form::formulaOperation, .operands = std::move(arguments), .operation = *operation});
    }
    (void)fault("Use a supported construction formula", entry.source);
    return expression(Formula());
  }
}

} // namespace marble::normalize::declaration
