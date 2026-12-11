#include "Normalize/Declarations/Matching.h"

#include "marble/math/Rewrite.h"
#include "marble/math/TraversalFrame.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/SaveAndRestore.h"

#include <algorithm>

namespace marble::normalize::declaration {
namespace {

// `parts`, the operands of `term` from `at` on, bound to `placeholder`. Bound to none of a product's operands, it
// stands for the identity between the operands around it: its shape is the rows of the operand at `at`, or the columns
// of `term` where nothing follows.
void bindMatrices(Scope &scope, const ExpressionRef &placeholder, llvm::ArrayRef<TermId> parts,
                  const normalize::Term &term, std::size_t at) {
  scope.attach(placeholder);
  placeholder->matrixSlice = parts;
  placeholder->matrixOperation = term.kind;
  placeholder->matchedMatrixType = term.type;
  if (parts.empty() && term.kind == Kind::matmul) {
    placeholder->neutralShape =
        at < term.operands.size() ? scope.queries.terms().at(term.operands[at]).type.getRows() : term.type.getCols();
  }
}

struct MatchMatrix {
  ExpressionRef pattern;
  TermId subject;
  std::shared_ptr<const Env> environment;
  // The operand of the matched term (Scope::term) that `subject` is or lies in, where known (readOperand).
  std::optional<std::uint32_t> operand;
};

// The operand that the part at `index` of `match.subject` is or lies in.
std::optional<std::uint32_t> operandOfPart(const Scope &scope, const MatchMatrix &match, std::size_t index) {
  return match.subject == scope.term ? std::optional(static_cast<std::uint32_t>(index)) : match.operand;
}

// Whether matching `pattern` reads the term it is tried at (a bare placeholder only carries it), and for what.
std::optional<ReadFor> readOfSubject(const Expression &pattern) {
  switch (pattern.form) {
  case Form::matrix:
    return pattern.readings.empty() && pattern.conditions.empty() ? std::nullopt : std::optional(ReadFor::anything);
  case Form::eachMatrix:
    return pattern.matrixOperation == Kind::add ? ReadFor::itsSummands : ReadFor::anything;
  case Form::matrixSum:
  case Form::matrixJoin:
  case Form::matrixFamily:
  case Form::scale:
  case Form::productBoundary:
  case Form::comprehension:
    return ReadFor::anything;
  case Form::formula:
  case Form::coordinate:
  case Form::rangeSize:
  case Form::formulaProduct:
  case Form::formulaSum:
  case Form::first:
  case Form::eachSum:
  case Form::indexSum:
  case Form::choice:
  case Form::rangeBracket:
  case Form::matrixComposition:
  case Form::bracket:
  case Form::writtenOrder:
  case Form::writtenFormula:
  case Form::writtenMatrix:
  case Form::deferredMatrix:
  case Form::formulaOperation:
  case Form::formulaSubstitution:
  case Form::repeatedFormula:
  case Form::repeatedMatrix:
  case Form::negatedBracket:
  case Form::formulaFamily:
  case Form::recursivePattern:
  case Form::alternatives:
  case Form::eachProduct:
    return std::nullopt; // a form that matches no matrix (bindPattern)
  }
  return std::nullopt;
}

bool acceptsMatrix(const Scope &scope, const Expression &pattern, TermId subject) {
  return llvm::all_of(pattern.readings, [&](const Reading &reading) {
    const auto index = reading.index.lock();
    return index && index->index && scope.queries.termReads(subject, index->index->name) == reading.required;
  });
}

bool hasReading(const ExpressionRef &part) { return !part->readings.empty(); }

bool splitAtUnreadEnd(Scope &scope, const MatchMatrix &match, llvm::ArrayRef<ExpressionRef> parts) {
  const auto &term = scope.queries.terms().at(match.subject);
  const llvm::ArrayRef<TermId> values(term.operands);
  const bool canReadFirst = parts.size() == 3;
  const bool last = !canReadFirst || scope.matrixPosition == 1;
  const auto &checked = last ? parts.back() : parts.front();
  const TermId boundary = scope.queries.boundary(match.subject, last);
  // Each operand tested at an end is read: whether it reads the index changes as it is normalized.
  const auto readsEnd = [&](const Expression &pattern, TermId value, std::size_t index) {
    return readOperand(scope, value, ReadFor::anything, operandOfPart(scope, match, index)) &&
           acceptsMatrix(scope, pattern, value);
  };
  if (!readsEnd(*checked, boundary, last ? values.size() - 1 : 0)) {
    return false;
  }
  const auto &middle = parts[canReadFirst ? 1 : 0];
  std::size_t first = 0;
  std::size_t end = values.size();
  if (canReadFirst) {
    while (first < end && readsEnd(*parts.front(), values[first], first)) {
      ++first;
    }
  }
  while (end > first && readsEnd(*parts.back(), values[end - 1], end - 1)) {
    --end;
  }
  if (first == end) {
    return false;
  }
  const bool edgeOnly = first == 0 && end == values.size();
  if (canReadFirst) {
    bindMatrices(scope, parts.front(), values.take_front(first), term, 0);
  }
  bindMatrices(scope, parts.back(), values.drop_front(end), term, end);
  bindMatrices(scope, middle, values.slice(first, end - first), term, first);
  if (edgeOnly) {
    checked->matrices = {boundary};
    middle->matrixSlice = {};
    middle->withoutBoundary = {match.subject, last};
  }
  scope.positions.push_back(last ? 1 : 0);
  return true;
}

std::vector<ExpressionRef> window(const ExpressionRef &search, Kind operation) {
  const auto &pattern = search->operands.front();
  if (!search->oneOccurrence && pattern->form == Form::matrixJoin && pattern->matrixOperation == operation) {
    return operands(pattern, Form::matrixJoin);
  }
  return {pattern};
}

bool matchJoin(Scope &scope, const MatchMatrix &match, llvm::SmallVectorImpl<MatchMatrix> &pending) {
  const auto &term = scope.queries.terms().at(match.subject);
  if (term.kind != match.pattern->matrixOperation) {
    return false;
  }
  const auto parts = operands(match.pattern, match.pattern->form);
  const llvm::ArrayRef<TermId> values(term.operands);
  if (parts.size() == 3 && parts[1]->form == Form::first && scope.matrixPosition) {
    const std::uint32_t position = *scope.matrixPosition;
    const auto sought = window(parts[1], term.kind);
    if (position > values.size() || sought.size() > values.size() - position) {
      return false;
    }
    if (parts[1]->oneOccurrence) {
      if (sought.size() != 1) {
        return false;
      }
      bindMatrices(scope, parts[1]->operands.back(), values.slice(position, 1), term, position);
    }
    bindMatrices(scope, parts.front(), values.take_front(position), term, 0);
    bindMatrices(scope, parts.back(), values.drop_front(position + sought.size()), term, position + sought.size());
    for (std::size_t offset = sought.size(); offset-- > 0;) { // the first on top
      pending.push_back({.pattern = sought[offset],
                         .subject = values[position + offset],
                         .environment = match.environment,
                         .operand = operandOfPart(scope, match, position + offset)});
    }
    scope.positions.push_back(position);
    return true;
  }
  if (scope.matrixPosition && (parts.size() == 2 || parts.size() == 3) && hasReading(parts.back())) {
    return splitAtUnreadEnd(scope, match, parts);
  }
  if (match.pattern->matrixOperation == Kind::add && parts.size() == 2 && values.size() >= 2 &&
      llvm::all_of(parts, [](const auto &part) {
        return part->form == Form::matrix && part->conditions.empty() && part->readings.empty();
      })) {
    bindMatrices(scope, parts.front(), values.take_front(), term, 0);
    bindMatrices(scope, parts.back(), values.drop_front(), term, 1);
    return true;
  }
  if (values.size() != parts.size()) {
    return false;
  }
  for (std::size_t index = parts.size(); index-- > 0;) { // the first on top
    pending.push_back({.pattern = parts[index],
                       .subject = values[index],
                       .environment = match.environment,
                       .operand = operandOfPart(scope, match, index)});
  }
  return true;
}

} // namespace

std::optional<MatrixAlternatives> matrixAlternatives(const Scope &scope, const Matrix &pattern) {
  const auto &expression = FrameworkAccess::expression(pattern);
  if (expression->form == Form::matrixFamily && expression->operands.back()->form == Form::matrixJoin) {
    const auto &subject = scope.queries.terms().at(scope.term);
    if (subject.kind != expression->matrixOperation) {
      return MatrixAlternatives{.positions = 0};
    }
    const auto parts = operands(expression->operands.back(), Form::matrixJoin);
    if (hasReading(parts.back())) {
      return MatrixAlternatives{.positions = parts.size() == 3 ? 2U : 1U};
    }
  }
  if (expression->form != Form::matrixJoin) {
    return std::nullopt;
  }
  const auto &subject = scope.queries.terms().at(scope.term);
  const auto parts = operands(expression, Form::matrixJoin);
  if (parts.size() == 3 && parts[1]->form == Form::first) {
    const auto width = window(parts[1], expression->matrixOperation).size();
    const auto count = subject.operands.size();
    return MatrixAlternatives{.positions =
                                  subject.kind == expression->matrixOperation && count >= width ? count - width + 1 : 0,
                              .firstOnly = parts[1]->firstOnly || (width > 1 && !parts[1]->oneOccurrence)};
  }
  return std::nullopt;
}

namespace {

bool bindDiagonalWeight(Scope &scope, const normalize::Term &term, const Env &env, const ExpressionRef &capture) {
  const auto weight = scope.answer(scope.queries.diagonalWeight(term, env));
  if (!weight || !*weight) {
    return false;
  }
  scope.attach(capture);
  capture->grouping = Form::formulaProduct;
  capture->diagonal = true;
  for (const auto &[position, factor] : llvm::enumerate(**weight)) {
    capture->formulas.push_back({.value = factor, .position = position});
  }
  return true;
}

using MatrixMatchWalk = TraversalFrame<MatchMatrix, bool>;
using ActiveMatrixPatterns = llvm::SmallDenseSet<std::pair<const Expression *, std::uint32_t>, 8>;

MatrixMatchWalk bindPattern(Scope &scope, MatchMatrix root, ActiveMatrixPatterns &active) {
  llvm::SmallVector<MatchMatrix, 4> pending{std::move(root)};
  while (!pending.empty()) {
    const MatchMatrix match = pending.pop_back_val();
    const auto &[expression, subject, environment, inOperand] = match;
    const auto &term = scope.queries.terms().at(subject);
    ++scope.operandsRead;
    if (const std::optional<ReadFor> wanted = readOfSubject(*expression);
        wanted && !readOperand(scope, subject, *wanted, inOperand)) {
      co_return false;
    }
    switch (expression->form) {
    case Form::matrix: {
      if (!acceptsMatrix(scope, *expression, subject)) {
        co_return false;
      }
      scope.attach(expression);
      expression->matrices = {subject};
      expression->matchedMatrixType = term.type;
      expression->environment = environment;
      const llvm::SaveAndRestore currentValue(scope.conditionMatrix, expression);
      if (!llvm::all_of(expression->conditions, [](const FormulaCondition &condition) { return condition; })) {
        co_return false;
      }
      break;
    }
    case Form::matrixSum:
    case Form::matrixJoin:
      if (!matchJoin(scope, match, pending)) {
        co_return false;
      }
      break;
    case Form::eachMatrix: {
      const auto &placeholder = expression->operands.front();
      if (expression->matrixOperation == Kind::kron && term.keepsKroneckerGroups) {
        // A Kronecker iteration reads its factors in written order,
        // including the factors inside shared products.
        scope.attach(placeholder);
        placeholder->matrixOperation = Kind::kron;
        llvm::append_range(placeholder->matrices, scope.queries.terms().kroneckerFactors(subject));
      } else if (term.kind == expression->matrixOperation && term.operands.size() >= 2) {
        bindMatrices(scope, placeholder, term.operands, term, 0);
      } else if (expression->acceptSingleton) {
        scope.attach(placeholder);
        placeholder->matrices = {subject};
      } else {
        co_return false;
      }
      placeholder->matchedMatrixType = term.type;
      placeholder->environment = environment;
      if (expression->matrixOperation != Kind::add && placeholder->separate) {
        for (auto [position, part] : llvm::enumerate(placeholder->boundMatrices())) {
          ++scope.operandsRead;
          const auto value = std::make_shared<Expression>(Expression{.form = Form::matrix,
                                                                     .matrices = {part},
                                                                     .environment = environment,
                                                                     .position = static_cast<std::uint32_t>(position)});
          scope.attach(value);
          placeholder->matrixParts.emplace_back(value);
          if (!placeholder->conditions.empty()) {
            const llvm::SaveAndRestore currentValue(scope.conditionMatrix, value);
            const llvm::SaveAndRestore singlePart(placeholder->matrixParts,
                                                  std::vector{placeholder->matrixParts.back()});
            if (!llvm::all_of(placeholder->conditions, [](const FormulaCondition &condition) { return condition; })) {
              co_return false;
            }
          }
        }
      }
      break;
    }
    case Form::matrixFamily: {
      if (term.kind != expression->matrixOperation) {
        co_return false;
      }
      const auto &index = expression->operands.front();
      scope.attach(index);
      index->index = IndexBinding{.name = term.var, .shape = term.shape};
      index->formulaBinder = false;
      const llvm::SaveAndRestore currentIndex(scope.conditionIndex, static_cast<const Expression *>(index.get()));
      if (!llvm::all_of(index->conditions, [](const FormulaCondition &condition) { return condition; })) {
        co_return false;
      }
      pending.push_back({.pattern = expression->operands.back(),
                         .subject = term.operands.front(),
                         .environment = std::make_shared<const Env>(
                             operandEnv(scope.queries.terms(), term, environment ? *environment : scope.env, 0)),
                         .operand = operandOfPart(scope, match, 0)});
      if (expression->operands.back()->form == Form::eachMatrix &&
          expression->operands.back()->matrixOperation == Kind::add) {
        scope.positions.push_back(0);
      }
      break;
    }
    case Form::scale: {
      const auto &factor = expression->operands.front();
      const auto &body = expression->operands.back();
      if (body->form == Form::eachMatrix) {
        auto operand = subject;
        llvm::SmallVector<math::ExprId> scales;
        const auto &terms = scope.queries.terms();
        for (const auto *scaled = &term; scaled->kind == Kind::scale; scaled = &terms.at(operand)) {
          scales.push_back(scaled->formula);
          operand = scaled->operands.front();
        }
        const auto scale = scope.answer(Build(scope.queries).product(scales));
        if (!scale || !matchFormula(scope, *scale, Formula(factor))) {
          co_return false;
        }
        pending.push_back({.pattern = body,
                           .subject = operand,
                           .environment = environment,
                           .operand = operandOfPart(scope, match, 0)});
        break;
      }
      if (term.kind != Kind::scale) {
        co_return false;
      }
      if (factor->form == Form::formula) {
        // A placeholder whose requirement is a pattern (matches(...)) takes a coefficient that matches it.
        if (!acceptsScale(scope, *factor, term.formula) ||
            (!factor->operands.empty() && !matchFormula(scope, term.formula, Formula(factor->operands.front())))) {
          co_return false;
        }
        scope.attach(factor);
        factor->formulas.push_back({.value = term.formula, .position = 0});
      } else if (!matchFormula(scope, term.formula, Formula(factor))) {
        co_return false;
      }
      pending.push_back({.pattern = expression->operands.back(),
                         .subject = term.operands.front(),
                         .environment = environment,
                         .operand = operandOfPart(scope, match, 0)});
      break;
    }
    case Form::productBoundary: {
      const auto &whole = expression->operands.front();
      scope.attach(whole);
      if (expression->bindsRemainder) {
        whole->bindsRemainder = true;
        whole->withoutBoundary = {subject, expression->lastBoundary};
      } else {
        whole->matrices = {subject};
      }
      whole->environment = environment;
      const TermId boundary =
          term.kind == Kind::matmul ? scope.queries.boundary(subject, expression->lastBoundary) : subject;
      pending.push_back(
          {.pattern = expression->operands.back(),
           .subject = boundary,
           .environment = environment,
           .operand = boundary == subject
                          ? inOperand
                          : operandOfPart(scope, match, expression->lastBoundary ? term.operands.size() - 1 : 0)});
      break;
    }
    case Form::comprehension: {
      if (term.kind != Kind::comp) {
        co_return false;
      }
      const auto &entry = expression->operands.front();
      if (expression->diagonal) {
        if (!bindDiagonalWeight(scope, term, environment ? *environment : scope.env, entry)) {
          co_return false;
        }
        break;
      }
      Scope inner{.queries = scope.queries,
                  .term = subject,
                  .env = environment ? *environment : scope.env,
                  .workReason = scope.workReason,
                  .projectFormula = scope.projectFormula,
                  .orientation = scope.orientation};
      const llvm::SaveAndRestore reading(FrameworkAccess::currentScope(), &inner);
      const bool matched = matches(inner, Matrix(expression), [] { return true; });
      scope.failed |= inner.failed;
      if (!matched) {
        co_return false;
      }
      for (const auto &binding : inner.releaseBindings()) {
        scope.attach(binding);
      }
      break;
    }
    case Form::recursivePattern: {
      const auto target = expression->recursive.lock();
      if (!target || !(co_await MatchMatrix{
                         .pattern = target, .subject = subject, .environment = environment, .operand = inOperand})) {
        co_return false;
      }
      break;
    }
    case Form::alternatives: {
      const auto key = std::pair{expression.get(), subject.value};
      if (!active.insert(key).second) {
        co_return false;
      }
      const llvm::scope_exit release([&] { active.erase(key); });
      bool found = false;
      for (const auto &branch : expression->operands) {
        PatternBindings bindings(branch);
        const auto notes = scope.attemptNotedAnOperand;
        const auto undecided = scope.attemptUndecided;
        const auto positions = scope.positions.size();
        if ((co_await MatchMatrix{
                .pattern = branch, .subject = subject, .environment = environment, .operand = inOperand}) &&
            !scope.failed && !scope.attemptNotedAnOperand && !scope.attemptUndecided) {
          found = true;
          break;
        }
        bindings.restore();
        scope.positions.resize(positions);
        scope.attemptNotedAnOperand = notes;
        scope.attemptUndecided = undecided;
        if (scope.failed) {
          co_return false;
        }
      }
      if (!found) {
        co_return false;
      }
      break;
    }
    case Form::formula:
    case Form::formulaProduct:
    case Form::formulaSum:
    case Form::first:
    case Form::indexSum:
    case Form::formulaOperation:
    case Form::formulaSubstitution:
    case Form::repeatedFormula:
    case Form::repeatedMatrix:
    case Form::negatedBracket:
    case Form::bracket:
    case Form::formulaFamily:
    case Form::eachProduct:
    case Form::matrixComposition:
    case Form::coordinate:
    case Form::rangeSize:
    case Form::choice:
    case Form::rangeBracket:
    case Form::writtenOrder:
    case Form::eachSum:
    case Form::writtenFormula:
    case Form::writtenMatrix:
    case Form::deferredMatrix:
      co_return false;
    }
  }
  co_return true;
}

bool matchMatrixPattern(Scope &scope, MatchMatrix root) {
  ActiveMatrixPatterns active;
  return MatrixMatchWalk::run(std::move(root),
                              [&](MatchMatrix input) { return bindPattern(scope, std::move(input), active); });
}

} // namespace

bool matchesMatrix(Scope &scope, TermId subject, const Matrix &pattern, llvm::function_ref<bool()> when) {
  PatternBindings bindings(FrameworkAccess::expression(pattern));
  auto positions = std::exchange(scope.positions, {});
  const bool matched = matchMatrixPattern(scope, {.pattern = FrameworkAccess::expression(pattern), .subject = subject});
  if (matched && when() && !scope.failed) {
    return true;
  }
  bindings.restore();
  scope.positions = std::move(positions);
  return false;
}

FormulaCondition matches(const Each<Matrix> &parts, const Matrix &pattern) {
  return FormulaCondition([&parts, pattern](bool any) {
    const auto &expression = *FrameworkAccess::expression(pattern);
    auto *scope = FrameworkAccess::expression(parts)->scope;
    if (!any && scope && expression.form == Form::scale && expression.operands.front()->separate &&
        expression.operands.back()->separate) {
      const auto &scale = expression.operands.front();
      const auto &body = expression.operands.back();
      scope->attach(scale);
      scope->attach(body);
      for (const auto &part : parts) {
        const auto &value = *FrameworkAccess::expression(part);
        if (value.matrices.size() != 1 || !readOperand(*scope, value.matrices.front(), ReadFor::anything)) {
          return false;
        }
        const auto &term = scope->queries.terms().at(value.matrices.front());
        if (term.kind == Kind::scale) {
          scale->formulas.push_back({.value = term.formula, .position = scale->formulas.size()});
          scale->formulaParts.push_back(readFormula(*scope, term.formula));
          body->matrixParts.push_back(readMatrix(*scope, term.operands.front()));
        } else {
          body->matrixParts.push_back(part);
        }
      }
      for (const auto &part : body->matrixParts) {
        llvm::append_range(body->matrices, FrameworkAccess::expression(part)->boundMatrices());
      }
      return true;
    }
    if (!any && expression.form == Form::matrixJoin && expression.matrixOperation == Kind::kron &&
        expression.operands.size() == 3) {
      return bindKroneckerSides(parts, expression);
    }
    const auto matchesPart = [&](const Matrix &part) { return matches(part, pattern); };
    return any ? llvm::any_of(parts, matchesPart) : llvm::all_of(parts, matchesPart);
  });
}

namespace {

bool pairedProducts(Scope &scope, const Expression &subject, const Expression &pattern) {
  if (subject.form != Form::matrixJoin || subject.matrixOperation != Kind::matmul || pattern.form != Form::matrixJoin ||
      pattern.matrixOperation != Kind::matmul || subject.operands.size() != 2 || pattern.operands.size() != 2) {
    return false;
  }
  const auto eachKronecker = [](const ExpressionRef &input) {
    return input->form == Form::eachMatrix && input->matrixOperation == Kind::kron;
  };
  if (!llvm::all_of(subject.operands, eachKronecker) || !llvm::all_of(pattern.operands, eachKronecker)) {
    return false;
  }
  const auto left = subject.operands.front()->operands.front()->boundMatrices();
  const auto right = subject.operands.back()->operands.front()->boundMatrices();
  if (left.empty() || right.empty()) {
    return false;
  }
  const auto &terms = scope.queries.terms();
  const auto leftColumns = [&](std::size_t index) { return terms.at(left[index]).type.getCols().getSizes(); };
  const auto rightRows = [&](std::size_t index) { return terms.at(right[index]).type.getRows().getSizes(); };
  llvm::SmallVector<std::pair<std::size_t, std::size_t>> ends;
  std::size_t leftAxes = 0;
  std::size_t rightAxes = 0;
  std::size_t leftEnd = 0;
  std::size_t rightEnd = 0;
  while (leftEnd < left.size() || rightEnd < right.size()) {
    if (leftEnd < left.size() && (leftAxes <= rightAxes || rightEnd == right.size())) {
      leftAxes += leftColumns(leftEnd++).size();
    } else {
      rightAxes += rightRows(rightEnd++).size();
    }
    const auto [previousLeft, previousRight] = ends.empty() ? std::pair<std::size_t, std::size_t>{} : ends.back();
    if (leftAxes == rightAxes && leftEnd > previousLeft && rightEnd > previousRight) {
      ends.emplace_back(leftEnd, rightEnd);
    }
  }
  if (ends.empty() || leftAxes != rightAxes) {
    return false;
  }
  ends.back() = {left.size(), right.size()};
  const auto &leftGroups = pattern.operands.front()->operands.front();
  const auto &rightGroups = pattern.operands.back()->operands.front();
  scope.attach(leftGroups);
  scope.attach(rightGroups);
  leftGroups->matrixOperation = Kind::kron;
  rightGroups->matrixOperation = Kind::kron;
  leftGroups->pairedParts = true;
  rightGroups->pairedParts = true;
  Build build(scope.queries);
  std::size_t leftStart = 0;
  std::size_t rightStart = 0;
  for (const auto &[lastLeft, lastRight] : ends) {
    const auto lhs = scope.answer(build.joined(Kind::kron, left.slice(leftStart, lastLeft - leftStart)));
    const auto rhs = scope.answer(build.joined(Kind::kron, right.slice(rightStart, lastRight - rightStart)));
    if (!lhs || !rhs || terms.at(*lhs).type.getCols() != terms.at(*rhs).type.getRows()) {
      return false;
    }
    leftGroups->matrices.push_back(*lhs);
    leftGroups->matrixParts.push_back(readMatrix(scope, *lhs));
    rightGroups->matrices.push_back(*rhs);
    rightGroups->matrixParts.push_back(readMatrix(scope, *rhs));
    leftStart = lastLeft;
    rightStart = lastRight;
  }
  return true;
}

} // namespace

bool matches(const Matrix &matrix, const Matrix &pattern) {
  const auto &value = FrameworkAccess::expression(matrix);
  if (value->boundMatrices().size() != 1) {
    if (auto *scope = scopeOf(value)) {
      PatternBindings saved(FrameworkAccess::expression(pattern));
      if (value->form == Form::comprehension && !value->rowIndex && !value->columnIndex &&
          FrameworkAccess::expression(pattern)->diagonal) {
        auto term = scope->entry();
        const auto formula = valueOf(*scope, Formula(value->operands.front()));
        if (formula) {
          term.formula = *formula;
          if (bindDiagonalWeight(*scope, term, scope->env, FrameworkAccess::expression(pattern)->operands.front())) {
            return true;
          }
        }
      }
      if (pairedProducts(*scope, *value, *FrameworkAccess::expression(pattern))) {
        return true;
      }
      saved.restore();
    }
    return false;
  }
  if (!value->scope) {
    return false;
  }
  Scope &scope = *value->scope;
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
  auto positions = std::exchange(scope.positions, {});
  PatternBindings bindings(FrameworkAccess::expression(pattern));
  const TermId subject = value->boundMatrices().front();
  const bool matched = matchMatrixPattern(scope, {.pattern = FrameworkAccess::expression(pattern),
                                                  .subject = subject,
                                                  .environment = value->environment,
                                                  .operand = firstOperandEqualTo(scope, subject)}) &&
                       !scope.failed;
  if (!matched) {
    bindings.restore();
  }
  scope.positions = std::move(positions);
  return matched;
}

} // namespace marble::normalize::declaration
