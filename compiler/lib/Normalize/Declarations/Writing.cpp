#include "Normalize/Declarations/Matching.h"

#include "Normalize/RuleBuilds.h"

#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/Support/Check.h"
#include "marble/Support/InternalDiagnostic.h"
#include "marble/math/Formula.h"
#include "marble/math/Rewrite.h"
#include "marble/math/Views.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/SaveAndRestore.h"

#include <algorithm>
#include <deque>
#include <iterator>
#include <ranges>

namespace marble::normalize::declaration {
namespace {

struct SelectedPart {
  const Expression *placeholder;
  const FormulaPart *part;
};

std::optional<std::size_t> ordinalOf(SelectedPart selection) {
  const auto parts = selection.placeholder->boundFormulas();
  if (parts.empty()) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(selection.part - parts.data());
}

std::size_t chosenBranch(const Expression &expression, std::optional<std::size_t> ordinal) {
  if (auto *scope = FrameworkAccess::currentScope()) {
    const llvm::SaveAndRestore position(scope->formulaOrdinal, ordinal);
    return *expression.choice ? 0 : 1;
  }
  return *expression.choice ? 0 : 1;
}

struct SelectedMatrix {
  const Expression *placeholder;
  TermId part;
  std::size_t ordinal = 0;
};

template <class Part> std::vector<Part> inMatchedOrder(std::vector<Part> parts) {
  std::size_t bound = 0;
  for (const auto &part : parts) {
    const std::optional<std::size_t> position = part.position;
    if (position) {
      bound = std::max(bound, *position + 1);
    }
  }
  std::vector<std::vector<Part>> groups(bound + 1);
  for (auto &part : parts) {
    groups[std::optional<std::size_t>(part.position).value_or(bound)].push_back(std::move(part));
  }
  parts.clear();
  for (auto &group : groups) {
    parts.insert(parts.end(), std::make_move_iterator(group.begin()), std::make_move_iterator(group.end()));
  }
  return parts;
}

struct Operand {
  ExpressionRef expression;
  std::optional<std::size_t> position;
  std::optional<SelectedPart> selection;
  std::optional<SelectedMatrix> matrixSelection;
  std::optional<std::size_t> ordinal;
  llvm::SmallVector<SelectedPart, 2> occurrence;
  const MatrixGroup *group = nullptr;
  std::optional<math::ExprId> copies;
};

std::optional<std::size_t> firstPosition(const ExpressionRef &expression) {
  std::optional<std::size_t> first;
  std::vector<ExpressionRef> pending{expression};
  while (!pending.empty()) {
    const auto current = std::move(pending.back());
    pending.pop_back();
    if (current->position) {
      first = std::min(first.value_or(*current->position), static_cast<std::size_t>(*current->position));
    }
    if (!current->boundFormulas().empty()) {
      first = std::min(first.value_or(current->boundFormulas().front().position),
                       current->boundFormulas().front().position);
    }
    if (current->form != Form::formula && current->form != Form::eachSum) {
      llvm::append_range(pending, current->operands);
    }
  }
  return first;
}

// A placeholder bound from a sum: the sum of its parts, so with no part it is 0 and in a sum it adds its parts.
bool boundFromSum(const Expression &placeholder) {
  return placeholder.grouping == Form::formulaSum || placeholder.grouping == Form::matrixSum ||
         (placeholder.form == Form::matrix && placeholder.matrixOperation == Kind::add);
}

// A summand that adds nothing: a placeholder bound from a sum that matched no part (the sum of no summands is 0). A
// placeholder bound from another operation and empty is that operation's identity, written as a summand like any other.
bool emptySummand(const ExpressionRef &expression) {
  if (expression->form == Form::comprehension) {
    const auto &entry = expression->operands.front();
    return entry->form == Form::formula && entry->boundFormulas().empty() && boundFromSum(*entry);
  }
  return expression->form == Form::matrix && expression->boundMatrices().empty() && !expression->withoutBoundary &&
         boundFromSum(*expression);
}

std::vector<Operand> joinOperands(const ExpressionRef &expression, Form grouping,
                                  llvm::ArrayRef<MatrixGroup> groups = {}) {
  std::vector<Operand> parts;
  for (const auto &operand : operands(expression, grouping)) {
    if (grouping == Form::matrixSum && emptySummand(operand)) {
      continue;
    }
    if (grouping == Form::matrixSum && operand->form == Form::repeatedMatrix) {
      for (const auto &group : groups) {
        parts.push_back({.expression = operand->operands.front(), .position = group.position, .group = &group});
      }
      continue;
    }
    if (grouping == Form::matrixSum && operand->form == Form::matrix && operand->grouping == grouping) {
      for (const auto &[ordinal, term] : llvm::enumerate(operand->matrices)) {
        const auto position =
            operand->matrixPositions.empty() ? std::nullopt : std::optional(operand->matrixPositions[ordinal]);
        parts.push_back({.expression = operand,
                         .position = position,
                         .matrixSelection = SelectedMatrix{.placeholder = operand.get(), .part = term}});
      }
      continue;
    }
    if (grouping == Form::matrixSum && operand->form == Form::comprehension) {
      const auto &entry = operand->operands.front();
      // ⟦a + b⟧ is ⟦a⟧ + ⟦b⟧: a placeholder bound from a sum may be written as a summand per part; one bound from a
      // product is one comprehension of its product.
      if (entry->separate && boundFromSum(*entry)) {
        for (const auto &part : entry->boundFormulas()) {
          parts.push_back({.expression = operand,
                           .position = part.position,
                           .selection = SelectedPart{.placeholder = entry.get(), .part = &part}});
        }
        continue;
      }
    }
    const bool isSum = grouping == Form::matrixSum || grouping == Form::formulaSum;
    parts.push_back({.expression = operand, .position = isSum ? firstPosition(operand) : std::nullopt});
  }
  if (grouping == Form::formulaSum || grouping == Form::matrixSum) {
    return inMatchedOrder(std::move(parts));
  }
  return parts;
}

void appendInWrittenOrder(llvm::SmallVectorImpl<math::ExprId> &parts, const ExpressionRef &expression) {
  std::vector<FormulaPart> ordered;
  for (const auto &operand : operands(expression, Form::formulaProduct)) {
    llvm::append_range(ordered, operand->boundFormulas());
  }
  for (const auto &part : inMatchedOrder(std::move(ordered))) {
    parts.push_back(part.written.value_or(part.value));
  }
}

mlir::FailureOr<math::ExprId> renameIndex(Build &build, math::ExprId value, const std::string &from,
                                          const std::string &to) {
  if (from == to) {
    return value;
  }
  return renamed(build, value, from, to);
}

struct FormulaFrame {
  ExpressionRef expression;
  Form grouping;
  std::optional<SelectedPart> selection;
  llvm::ArrayRef<SelectedPart> occurrence;
  const FormulaFrame *enclosing = nullptr;
  std::optional<std::size_t> ordinal;
  std::vector<Operand> children;
  llvm::SmallVector<math::ExprId> parts;
  std::size_t next = 0;
  bool started = false;
};

const FormulaPart *selectedFormula(const FormulaFrame &frame, const Expression &expression) {
  for (const FormulaFrame *active = &frame; active != nullptr; active = active->enclosing) {
    if (active->selection && active->selection->placeholder == &expression) {
      return active->selection->part;
    }
    for (const auto &[placeholder, part] : active->occurrence) {
      if (placeholder == &expression) {
        return part;
      }
    }
  }
  if (frame.ordinal && expression.separate && *frame.ordinal < expression.boundFormulas().size()) {
    return &expression.boundFormulas()[*frame.ordinal];
  }
  return nullptr;
}

std::vector<Operand> formulaOccurrences(const ExpressionRef &body) {
  llvm::SmallVector<const Expression *> pending{body.get()};
  llvm::DenseSet<const Expression *> seen;
  llvm::MapVector<std::size_t, llvm::SmallVector<SelectedPart, 2>> positions;
  while (!pending.empty()) {
    const auto *current = pending.pop_back_val();
    if (!seen.insert(current).second) {
      continue;
    }
    if (current->separate) {
      for (const auto &part : current->boundFormulas()) {
        positions[part.position].push_back({.placeholder = current, .part = &part});
      }
    }
    for (const auto &operand : llvm::reverse(current->operands)) {
      pending.push_back(operand.get());
    }
  }
  std::vector<Operand> result;
  result.reserve(positions.size());
  for (auto &[position, selected] : positions) {
    result.push_back({.expression = body, .position = position, .occurrence = std::move(selected)});
  }
  return result;
}

// A formula placeholder standing for the parts it matched (none here), not a literal, index or transform of one.
bool emptyPlaceholder(const Expression &expression) {
  return (expression.form == Form::formula || expression.form == Form::writtenFormula) && !expression.literal &&
         !expression.index && !expression.formulaBinder && !expression.transform && expression.boundFormulas().empty();
}

mlir::FailureOr<math::ExprId> writeFormula(Build &build, const ExpressionRef &expression,
                                           std::optional<SelectedPart> selection = std::nullopt,
                                           std::optional<std::size_t> ordinal = std::nullopt,
                                           Written how = Written::tightened, bool *missingRange = nullptr) {
  const Form grouping = expression->form == Form::formulaSum || expression->form == Form::eachSum
                            ? Form::formulaSum
                            : expression->matched().grouping;
  std::deque<FormulaFrame> pending{
      {.expression = expression, .grouping = grouping, .selection = selection, .ordinal = ordinal}};
  while (!pending.empty()) {
    auto &frame = pending.back();
    const Expression &current = *frame.expression;
    if (!frame.started) {
      frame.started = true;
      if (const auto *chosen = selectedFormula(frame, current)) {
        frame.parts.push_back(chosen->value);
      } else if (current.form == Form::formulaOperation && current.boundFormulas().size() == 1) {
        frame.parts.push_back(current.boundFormulas().front().value);
      } else if (current.form == Form::choice) {
        const auto partPosition = frame.ordinal ? frame.ordinal : frame.selection.and_then(ordinalOf);
        frame.children.push_back({.expression = current.operands[chosenBranch(current, partPosition)]});
      } else if (current.transform || current.form == Form::first || current.form == Form::bracket) {
        frame.children.push_back({.expression = current.operands.front()});
      } else if (current.form == Form::coordinate) {
        const auto *scope = FrameworkAccess::currentScope();
        if (!scope) {
          return mlir::failure();
        }
        const auto &term = scope->constructionMatch ? scope->entry() : build.terms().at(scope->term);
        const bool onRows = current.side == Axis::row;
        const auto type = scope->type();
        const auto shape = onRows ? type.getRows() : type.getCols();
        const auto &name = onRows ? term.row : term.col;
        if (current.axisComponent) {
          MARBLE_CHECK(axis, build.variableAxis(name, *current.axisComponent, shape.getSizes().size()));
          frame.parts.push_back(*axis);
        } else {
          MARBLE_CHECK(whole, build.whole(name, shape));
          if (!*whole) {
            return mlir::failure();
          }
          frame.parts.push_back(**whole);
        }
      } else if (current.form == Form::rangeSize) {
        const auto extents = current.declaredRange->values();
        if (!extents) {
          if (missingRange)
            *missingRange = true;
          return mlir::failure();
        }
        for (const auto &extent : *extents) {
          frame.children.push_back({.expression = FrameworkAccess::expression(extent)});
        }
      } else if (const auto &matchedIndex = current.matched().index) {
        MARBLE_CHECK(value, build.variable(matchedIndex->name));
        if (matchedIndex->lower) {
          MARBLE_CHECK(shifted, build.sum({*matchedIndex->lower, *value}));
          frame.parts.push_back(*shifted);
        } else {
          frame.parts.push_back(*value);
        }
      } else if (current.formulaBinder) {
        MARBLE_CHECK(value, build.formula({.op = math::FormulaOp::variable, .bound = 1}));
        frame.parts.push_back(*value);
      } else if (current.literal) {
        MARBLE_CHECK(value, build.integer(*current.literal));
        frame.parts.push_back(*value);
      } else if (current.form == Form::rangeBracket) {
        const auto &index = *current.operands.front()->index;
        const auto &value = current.operands.back()->boundFormulas().front();
        MARBLE_CHECK(member, build.member(value.value, index.shape));
        MARBLE_CHECK(one, build.integer(1));
        const Scope &scope = *current.operands.front()->scope;
        MARBLE_CHECK(proved, build.queries().equal(scope.entry(), scope.env, *member, *one));
        frame.parts.push_back(*proved || omitRangeGuard() ? *one : *member);
      } else if (current.form == Form::writtenOrder) {
        appendInWrittenOrder(frame.parts, current.operands.front());
      } else if (current.form == Form::indexSum) {
        frame.children.push_back({.expression = current.operands.back()});
      } else if (current.form == Form::eachSum || current.form == Form::eachProduct) {
        const auto &placeholder = current.operands.front();
        for (const auto &part : placeholder->boundFormulas()) {
          frame.children.push_back({.expression = current.operands.back(),
                                    .selection = SelectedPart{.placeholder = placeholder.get(), .part = &part}});
        }
      } else if (current.form == Form::repeatedFormula) {
        frame.children = formulaOccurrences(current.operands.front());
      } else if (current.form == Form::formulaSum || current.form == Form::formulaProduct) {
        frame.children = joinOperands(frame.expression, current.form);
      } else if (current.form == Form::formulaOperation || current.form == Form::negatedBracket ||
                 current.form == Form::formulaFamily || current.form == Form::formulaSubstitution) {
        for (const auto &operand : current.operands) {
          frame.children.push_back({.expression = operand});
        }
      } else {
        llvm::append_range(frame.parts, current.boundFormulas() | std::views::transform(&FormulaPart::value));
      }
    }
    if (frame.next < frame.children.size()) {
      const auto &child = frame.children[frame.next++];
      const auto &node = *child.expression;
      const auto &bound = node.matched();
      const bool selecting =
          (child.selection && child.selection->placeholder == &node) || selectedFormula(frame, node) != nullptr;
      const bool fixedArity = current.form == Form::formulaOperation || current.form == Form::formulaFamily ||
                              current.form == Form::indexSum || current.form == Form::negatedBracket ||
                              current.form == Form::formulaSubstitution;
      // An empty placeholder in its own operation adds nothing; in any other place it is written as that operation's
      // identity (below).
      if (!fixedArity && node.form == Form::formula && !node.literal && !bound.index && !node.formulaBinder &&
          node.boundFormulas().empty() && !selecting && bound.grouping == frame.grouping) {
        continue;
      }
      if (node.form == Form::writtenOrder && frame.grouping == Form::formulaProduct) {
        appendInWrittenOrder(frame.parts, node.operands.front());
        continue;
      }
      // A placeholder filled from one operator contributes its original operands to that same operator.
      if ((node.form == Form::formula || node.form == Form::writtenFormula) && !node.literal &&
          bound.grouping == frame.grouping && !bound.index && !node.formulaBinder && !node.transform && !selecting &&
          !fixedArity) {
        llvm::append_range(frame.parts, node.boundFormulas() | std::views::transform(&FormulaPart::value));
        continue;
      }
      const auto partPosition = child.ordinal ? child.ordinal
                                : child.selection && child.selection->placeholder->pairedParts
                                    ? ordinalOf(*child.selection)
                                    : frame.ordinal;
      const Form childGrouping =
          node.form == Form::formulaSum || node.form == Form::eachSum ? Form::formulaSum : bound.grouping;
      pending.push_back({.expression = child.expression,
                         .grouping = childGrouping,
                         .selection = child.selection,
                         .occurrence = child.occurrence,
                         .enclosing = &frame,
                         .ordinal = partPosition});
      continue;
    }
    const auto writeFrame = [&]() -> mlir::FailureOr<math::ExprId> {
      if (current.transform) {
        auto *scope = FrameworkAccess::currentScope();
        if (!scope || frame.parts.size() != 1) {
          return mlir::failure();
        }
        const Formula result = current.transform(readFormula(*scope, frame.parts.front()));
        const auto value = valueOf(*scope, result);
        return value ? mlir::FailureOr<math::ExprId>(*value) : mlir::FailureOr<math::ExprId>(mlir::failure());
      }
      if (current.form == Form::formulaSubstitution) {
        const auto *scope = FrameworkAccess::currentScope();
        if (!scope) {
          return mlir::failure();
        }
        const auto &term = build.terms().at(scope->term);
        llvm::SmallVector<math::Substitution> replacements;
        for (const auto &[axis, image] :
             llvm::zip_equal(current.replacedAxes, llvm::ArrayRef(frame.parts).drop_front())) {
          replacements.push_back({.name = axis == row ? term.row : term.col, .image = image});
        }
        return build.queries().answered(math::substitute(build.queries().formulas(), frame.parts.front(), replacements,
                                                         build.queries().dialect().getBudget()));
      }
      if (current.form == Form::indexSum) {
        const auto &index = *current.operands.front()->index;
        MARBLE_CHECK(body, build.queries().answered(math::abstract(build.queries().formulas(), frame.parts.front(),
                                                                   index.name, build.queries().dialect().getBudget())));
        return build.formula({.op = math::FormulaOp::sum,
                              .args = {*body},
                              .shape = {index.shape.getSizes().begin(), index.shape.getSizes().end()}});
      }
      if (current.form == Form::formulaFamily) {
        return build.formula(
            {.op = math::FormulaOp::prod, .args = {frame.parts.back()}, .shape = {frame.parts.front()}});
      }
      if (current.form == Form::formulaOperation || current.form == Form::negatedBracket) {
        if (!current.boundFormulas().empty()) {
          return mlir::FailureOr<math::ExprId>(frame.parts.front());
        }
        if (current.comparison && !*current.comparison) {
          return mlir::failure();
        }
        const auto operation = current.form == Form::negatedBracket ? math::FormulaOp::logical_not
                               : current.comparison                 ? **current.comparison
                                                                    : current.operation;
        MARBLE_CHECK(written, build.formula({.op = operation, .args = {frame.parts.begin(), frame.parts.end()}}));
        if (current.form != Form::negatedBracket) {
          return written;
        }
        // [not c] in the one spelling of its condition (Written.h): [not i < j] is [j <= i], [not not c] is [c].
        auto &queries = build.queries();
        MARBLE_CHECK(asBracket, queries.answered(
                                    math::complement_as_one_bracket(queries.context(), queries.formulas(), *written)));
        return asBracket->value_or(*written);
      }
      if (frame.parts.empty() && emptyPlaceholder(current)) { // the sum of no summands is 0, the product of none 1
        return build.integer(frame.grouping == Form::formulaSum ? 0 : 1);
      }
      if (frame.grouping == Form::formulaSum) {
        return build.sum(frame.parts);
      }
      MARBLE_CHECK(product, build.product(frame.parts));
      if (current.form == Form::formulaProduct) {
        if (how == Written::tightened) {
          MARBLE_CHECK(narrowed, narrowSumsByBounds(build, *product));
          return tightenProduct(build, *narrowed);
        }
        return tightenProduct(build, *product);
      }
      return *product;
    };
    MARBLE_CHECK(value, writeFrame());
    pending.pop_back();
    if (pending.empty()) {
      return *value;
    }
    pending.back().parts.push_back(*value);
  }
  return mlir::failure();
}

mlir::FailureOr<TermId> writeEntry(Build &build, const normalize::Term &scope, MatrixType type, math::ExprId entry) {
  if (scope.kind == Kind::comp) {
    return build.comp(type, scope.row, scope.col, entry);
  }
  const auto row = build.fresh("row");
  const auto column = build.fresh("column");
  return build.comp(type, row, column, entry);
}

// The zero matrix of `type` in its one written form: the integer 0 times ⟦1⟧, its variables named as Build::identity
// names them, so that every zero of one type a rule writes is one term (fresh names made each a term of its own).
mlir::FailureOr<TermId> writeZero(Build &build, MatrixType type) {
  MARBLE_CHECK(zero, build.integer(0));
  MARBLE_CHECK(one, build.integer(1));
  MARBLE_CHECK(entries, build.comp(type, "x", "y", *one));
  return build.scale(*zero, *entries);
}

mlir::FailureOr<TermId> writeScaled(Build &build, const Scope &scope, math::ExprId factor, std::optional<TermId> body,
                                    std::optional<math::ExprId> entry) {
  const auto &term = build.terms().at(scope.term);
  const auto &matrix = body ? build.terms().at(*body) : term;
  if (body && matrix.kind == Kind::comp) {
    entry = matrix.formula;
  }
  const auto isLiteralZero = [&](math::ExprId value) {
    const auto &formula = math::node(build.queries().formulas(), value);
    return (formula.op == math::FormulaOp::integer || formula.op == math::FormulaOp::rational) &&
           formula.number.is_zero();
  };
  if (!entry || !isLiteralZero(*entry)) {
    const auto &literal = math::node(build.queries().formulas(), factor);
    const bool numeric = literal.op == math::FormulaOp::integer || literal.op == math::FormulaOp::rational;
    const auto matrixValue = [&] {
      return body ? mlir::FailureOr<TermId>(*body) : writeEntry(build, term, term.type, entry.value());
    };
    const auto scaled = [&]() -> mlir::FailureOr<TermId> {
      MARBLE_CHECK(value, matrixValue());
      return build.scale(factor, *value);
    };
    if (numeric && literal.number == math::Rational(1)) {
      return matrixValue();
    }
    if (numeric && !literal.number.is_zero()) {
      return scaled();
    }
    if (!numeric) {
      const auto equals = [&](std::int64_t value) -> mlir::FailureOr<bool> {
        MARBLE_CHECK(literal, build.integer(value));
        return build.queries().equal(term, scope.env, factor, *literal);
      };
      MARBLE_CHECK(one, equals(1));
      if (*one) {
        return matrixValue();
      }
      MARBLE_CHECK(zero, equals(0));
      if (!*zero) {
        return scaled();
      }
    }
  }
  return writeZero(build, matrix.type);
}

// Remove the first or last operand while preserving every untouched nested product.
mlir::FailureOr<TermId> withoutBoundary(Build &build, TermId subject, bool last) {
  const Kind operation = build.terms().at(subject).kind;
  llvm::SmallVector<TermId> path;
  while (build.terms().at(subject).kind == operation) {
    path.push_back(subject);
    const auto &operands = build.terms().at(subject).operands;
    subject = last ? operands.back() : operands.front();
  }
  std::optional<TermId> replacement;
  for (const TermId parent : llvm::reverse(path)) {
    llvm::SmallVector<TermId> operands(llvm::ArrayRef(build.terms().at(parent).operands));
    const auto end = last ? std::prev(operands.end()) : operands.begin();
    if (replacement) {
      *end = *replacement;
    } else {
      operands.erase(end);
    }
    MARBLE_CHECK(made, build.joined(operation, operands));
    replacement = *made;
  }
  return *replacement;
}

// Only the boundary path can change. Every other operand is already a complete product or matrix.
mlir::LogicalResult appendProductRemainder(Build &build, TermId term, bool last, llvm::SmallVectorImpl<TermId> &parts) {
  const auto &subject = build.terms().at(term);
  if (subject.kind != Kind::matmul) {
    return mlir::success();
  }
  const llvm::ArrayRef operands(subject.operands);
  const auto boundary = last ? operands.back() : operands.front();
  const auto untouched = last ? operands.drop_back() : operands.drop_front();
  if (last) {
    llvm::append_range(parts, untouched);
  }
  if (build.terms().at(boundary).kind == Kind::matmul) {
    MARBLE_CHECK(remainder, withoutBoundary(build, boundary, last));
    parts.push_back(*remainder);
  }
  if (!last) {
    llvm::append_range(parts, untouched);
  }
  return mlir::success();
}

// Both a bare placeholder and an iteration of its parts use the same matched boundary.
mlir::FailureOr<TermId> writeEmptyMatrix(Build &build, Kind operation, const Expression &binding,
                                         MatrixType fallbackType, std::optional<MatrixType> sumType = std::nullopt) {
  if (operation == Kind::add) {
    return writeZero(build, sumType.value_or(binding.matchedMatrixType.value_or(fallbackType)));
  }
  if (operation == Kind::kron) {
    return build.identity(build.shape({}));
  }
  if (binding.neutralShape) {
    return build.identity(*binding.neutralShape);
  }
  return reportInternalError(build.terms().here(), "writing the rule's right side",
                             math::internal_error("The right side must build a matrix").error());
}

struct MatrixFrame {
  ExpressionRef expression;
  std::optional<SelectedPart> selection;
  std::optional<SelectedMatrix> matrixSelection;
  const MatrixFrame *enclosing = nullptr;
  std::optional<std::size_t> formulaOrdinal;
  bool repeatsMatrix = false;
  bool keepsKroneckerGroups = false;
  std::vector<Operand> children;
  llvm::SmallVector<TermId> parts;
  std::optional<math::ExprId> factor;
  std::string familyName;
  std::optional<math::ExprId> copies;
  std::size_t next = 0;
  bool started = false;
};

std::optional<SelectedPart> formulaSelection(const MatrixFrame &frame) {
  for (const MatrixFrame *active = &frame; active != nullptr; active = active->enclosing) {
    if (active->selection) {
      return active->selection;
    }
  }
  return std::nullopt;
}

std::optional<TermId> selectedMatrix(const MatrixFrame &frame, const Expression &expression) {
  for (const MatrixFrame *active = &frame; active != nullptr; active = active->enclosing) {
    if (active->matrixSelection) {
      const auto &selected = *active->matrixSelection;
      if (selected.placeholder == &expression) {
        return selected.part;
      }
      if (expression.pairedParts && selected.placeholder->pairedParts &&
          selected.ordinal < expression.boundMatrices().size()) {
        return expression.boundMatrices()[selected.ordinal];
      }
    }
  }
  return std::nullopt;
}

} // namespace

mlir::FailureOr<math::ExprId> write(Build &build, const Formula &formula, Written how, bool *missingRange) {
  const auto *scope = FrameworkAccess::currentScope();
  return writeFormula(build, FrameworkAccess::expression(formula), std::nullopt,
                      scope ? scope->formulaOrdinal : std::nullopt, how, missingRange);
}

// A repeated group's body is written by a call of its own: its depth is the nesting of repeated groups in a rule's
// declared right side, a fixed text, never the program's.
// NOLINTNEXTLINE(misc-no-recursion): bounded by the repeated groups nested in a rule's declaration
static mlir::FailureOr<TermId> writeMatrix(Build &build, const Scope &scope, const Matrix &expression,
                                           std::optional<std::size_t> occurrence, const MatrixGroup *group) {
  const normalize::Term &term = scope.entry();
  std::deque<MatrixFrame> pending{
      {.expression = FrameworkAccess::expression(expression), .formulaOrdinal = occurrence}};
  llvm::SmallDenseMap<const Expression *, TermId, 4> sharedOperands;
  while (!pending.empty()) {
    auto &frame = pending.back();
    const Expression &current = *frame.expression;
    if (!frame.started) {
      frame.started = true;
      switch (current.form) {
      case Form::choice: {
        const auto ordinal = frame.formulaOrdinal ? frame.formulaOrdinal : formulaSelection(frame).and_then(ordinalOf);
        frame.children.push_back({.expression = current.operands[chosenBranch(current, ordinal)]});
        break;
      }
      case Form::comprehension: {
        auto entry = writeFormula(build, current.operands.front(), formulaSelection(frame), frame.formulaOrdinal);
        MARBLE_CHECK_OK(entry);
        for (const MatrixFrame *ancestor = frame.enclosing; ancestor; ancestor = ancestor->enclosing) {
          if (ancestor->expression->form == Form::matrixFamily &&
              ancestor->expression->operands.front()->formulaBinder) {
            entry =
                renameIndex(build, *entry, ancestor->expression->operands.front()->index->name, ancestor->familyName);
            MARBLE_CHECK_OK(entry);
          }
        }
        auto rows = term.type.getRows();
        auto columns = term.type.getCols();
        if (current.rowIndex) {
          const auto &index = *current.rowIndex->index;
          rows = index.shape;
          entry = renameIndex(build, *entry, index.name, term.row);
          MARBLE_CHECK_OK(entry);
        }
        if (current.columnIndex) {
          const auto &index = *current.columnIndex->index;
          columns = index.shape;
          entry = renameIndex(build, *entry, index.name, term.col);
          MARBLE_CHECK_OK(entry);
        }
        MARBLE_CHECK(comprehension, writeEntry(build, term, build.type(rows, columns), *entry));
        frame.parts.push_back(*comprehension);
        break;
      }
      case Form::matrixFamily: {
        const auto &index = *current.operands.front()->index;
        frame.familyName = current.operands.front()->formulaBinder && !current.operands.front()->declaredRange
                               ? build.fresh("k")
                               : index.name;
        frame.children.push_back({.expression = current.operands.back()});
        break;
      }
      case Form::matrixSum:
        frame.children = joinOperands(frame.expression, current.form, scope.matchedGroups);
        break;
      case Form::matrixJoin:
        frame.children = joinOperands(frame.expression, current.form);
        break;
      case Form::deferredMatrix: {
        const auto ordinal = frame.formulaOrdinal ? frame.formulaOrdinal : formulaSelection(frame).and_then(ordinalOf);
        std::optional<llvm::SaveAndRestore<std::optional<std::size_t>>> position;
        if (auto *active = FrameworkAccess::currentScope()) {
          position.emplace(active->formulaOrdinal, ordinal);
        }
        MARBLE_CHECK(value, current.buildMatrix(build));
        frame.parts.push_back(*value);
        break;
      }
      case Form::repeatedMatrix:
        for (const auto &choice : scope.matchedGroups) {
          const GroupBindings chosen(choice);
          MARBLE_CHECK(part, writeMatrix(build, scope, Matrix(current.operands.front()), std::nullopt, &choice));
          frame.parts.push_back(*part);
        }
        break;
      case Form::eachMatrix: {
        const auto &placeholder = current.operands.front();
        for (const auto &[ordinal, part] : llvm::enumerate(placeholder->boundMatrices())) {
          const auto copies = group && group->body == placeholder ? group->copies[ordinal] : std::nullopt;
          frame.children.push_back(
              {.expression = current.operands.back(),
               .matrixSelection = SelectedMatrix{.placeholder = placeholder.get(), .part = part, .ordinal = ordinal},
               .copies = copies});
        }
        for (const auto &[ordinal, part] : llvm::enumerate(placeholder->boundFormulas())) {
          frame.children.push_back({.expression = current.operands.back(),
                                    .selection = SelectedPart{.placeholder = placeholder.get(), .part = &part},
                                    .ordinal = ordinal});
        }
        break;
      }
      case Form::matrixComposition:
      case Form::first:
        frame.children.push_back({.expression = current.operands.front()});
        break;
      case Form::scale: {
        const auto &scale = current.operands.front();
        std::optional<SelectedPart> selection;
        if (scale->separate) {
          for (const MatrixFrame *parent = &frame; parent != nullptr; parent = parent->enclosing) {
            if (parent->matrixSelection && parent->matrixSelection->ordinal < scale->boundFormulas().size()) {
              selection = SelectedPart{.placeholder = scale.get(),
                                       .part = &scale->boundFormulas()[parent->matrixSelection->ordinal]};
              break;
            }
          }
        }
        MARBLE_CHECK(factor, writeFormula(build, scale, selection, frame.formulaOrdinal));
        const auto &body = current.operands.back();
        if (body->form == Form::comprehension) {
          const auto entry = writeFormula(build, body->operands.front(), formulaSelection(frame), frame.formulaOrdinal);
          MARBLE_CHECK_OK(entry);
          MARBLE_CHECK(scaled, writeScaled(build, scope, *factor, std::nullopt, entry));
          frame.parts.push_back(*scaled);
        } else {
          frame.factor = *factor;
          frame.children.push_back({.expression = body});
        }
        break;
      }
      case Form::writtenMatrix:
        for (const auto &operand : current.operands) {
          frame.children.push_back({.expression = operand});
        }
        break;
      case Form::matrix:
        if (const auto chosen = selectedMatrix(frame, current)) {
          frame.parts.push_back(*chosen);
        } else if (current.withoutBoundary) {
          const auto [subject, last] = *current.withoutBoundary;
          MARBLE_CHECK(remainder, withoutBoundary(build, subject, last));
          frame.parts.push_back(*remainder);
        } else {
          llvm::append_range(frame.parts, current.boundMatrices());
        }
        break;
      case Form::productBoundary:
      case Form::formula:
      case Form::coordinate:
      case Form::rangeSize:
      case Form::formulaProduct:
      case Form::formulaSum:
      case Form::eachSum:
      case Form::indexSum:
      case Form::rangeBracket:
      case Form::writtenOrder:
      case Form::writtenFormula:
      case Form::formulaOperation:
      case Form::formulaSubstitution:
      case Form::repeatedFormula:
      case Form::negatedBracket:
      case Form::bracket:
      case Form::formulaFamily:
      case Form::recursivePattern:
      case Form::alternatives:
      case Form::eachProduct:
        break;
      }
    }
    if (frame.next < frame.children.size()) {
      const auto &child = frame.children[frame.next++];
      if (current.form == Form::matrixJoin && current.matrixOperation == Kind::matmul &&
          child.expression->bindsRemainder && child.expression->withoutBoundary) {
        const auto [subject, last] = *child.expression->withoutBoundary;
        MARBLE_CHECK_OK(appendProductRemainder(build, subject, last, frame.parts));
        continue;
      }
      if (child.group) {
        const GroupBindings chosen(*child.group);
        MARBLE_CHECK(part, writeMatrix(build, scope, Matrix(child.expression), std::nullopt, child.group));
        frame.parts.push_back(*part);
        continue;
      }
      if (current.form == Form::matrixJoin && current.matrixOperation == Kind::kron &&
          !child.expression->boundaryIdentities.empty()) {
        std::size_t index = 0;
        for (const MatrixFrame *active = &frame; active != nullptr; active = active->enclosing) {
          if (child.expression->pairedParts && active->matrixSelection &&
              active->matrixSelection->placeholder->pairedParts) {
            index = active->matrixSelection->ordinal;
            break;
          }
        }
        if (index < child.expression->boundaryIdentities.size()) {
          if (const auto identity = child.expression->boundaryIdentities[index]) {
            frame.parts.push_back(*identity);
          }
          continue;
        }
        return mlir::failure();
      }
      if (current.form == Form::matrixJoin && child.expression->form == Form::matrix &&
          !child.expression->withoutBoundary && child.expression->matrixOperation == current.matrixOperation &&
          !selectedMatrix(frame, *child.expression)) {
        const auto operands = child.expression->boundMatrices();
        if (!frame.repeatsMatrix || operands.size() < 2) {
          llvm::append_range(frame.parts, operands);
        } else {
          // Each copy has the same prefix or suffix, with only its selected part changing.
          auto found = sharedOperands.find(child.expression.get());
          if (found == sharedOperands.end()) {
            MARBLE_CHECK(shared, build.joined(current.matrixOperation, operands, true));
            found = sharedOperands.try_emplace(child.expression.get(), *shared).first;
          }
          frame.parts.push_back(found->second);
          frame.keepsKroneckerGroups = true;
        }
        continue;
      }
      if (current.form == Form::matrixJoin && child.expression->form == Form::matrix && child.expression->written) {
        frame.keepsKroneckerGroups = true;
      }
      pending.push_back({.expression = child.expression,
                         .selection = child.selection,
                         .matrixSelection = child.matrixSelection,
                         .enclosing = &frame,
                         .formulaOrdinal = child.ordinal ? child.ordinal : frame.formulaOrdinal,
                         .repeatsMatrix = frame.repeatsMatrix || current.form == Form::eachMatrix,
                         .copies = child.copies});
      continue;
    }
    const bool groupedSum = current.form == Form::matrixSum && !current.operands.empty() &&
                            current.operands.front()->form == Form::repeatedMatrix;
    const bool summingParts = current.form == Form::eachMatrix && current.matrixOperation == Kind::add;
    // The type of the sum, kept for its zero when every summand is dropped: a sum nested in a product has its own.
    std::optional<MatrixType> sumType;
    if ((summingParts || groupedSum) && frame.parts.size() > 1) {
      sumType = build.terms().at(frame.parts.front()).type;
      llvm::erase_if(frame.parts, [&](TermId part) {
        const auto &summand = build.terms().at(part);
        if (summand.kind != Kind::comp && summand.kind != Kind::scale) {
          return false;
        }
        const auto &factor = math::node(build.queries().formulas(), summand.formula);
        return (factor.op == math::FormulaOp::integer || factor.op == math::FormulaOp::rational) &&
               factor.number.is_zero();
      });
    }
    if (frame.parts.empty()) {
      if (current.form == Form::matrix && !current.withoutBoundary && !selectedMatrix(frame, current)) {
        const Kind operation = boundFromSum(current) ? Kind::add : current.matrixOperation;
        MARBLE_CHECK(identity, writeEmptyMatrix(build, operation, current, term.type));
        frame.parts.push_back(*identity);
      } else if (current.form == Form::eachMatrix && current.matrixOperation == Kind::matmul && frame.enclosing &&
                 frame.enclosing->expression->form == Form::matrixJoin &&
                 frame.enclosing->expression->matrixOperation == Kind::matmul &&
                 !current.operands.front()->neutralShape && !current.rewrite && !frame.factor && !frame.copies) {
        // A product over no terms is the identity: as a factor of a product it is left out, the product's value
        // the same without it.
        pending.pop_back();
        continue;
      } else if (current.form == Form::eachMatrix) {
        MARBLE_CHECK(identity,
                     writeEmptyMatrix(build, current.matrixOperation, *current.operands.front(), term.type, sumType));
        frame.parts.push_back(*identity);
      } else if (current.form == Form::writtenMatrix) {
        MARBLE_CHECK(identity, build.identity(term.type.getRows()));
        frame.parts.push_back(*identity);
      } else if (current.form == Form::matrixSum || current.form == Form::repeatedMatrix) {
        MARBLE_CHECK(zero, writeZero(build, sumType.value_or(term.type)));
        frame.parts.push_back(*zero);
      } else {
        return reportInternalError(build.terms().here(), "writing the rule's right side",
                                   math::internal_error("The right side must build a matrix").error());
      }
    }
    const auto writeFrame = [&] {
      if (current.form == Form::matrixFamily) {
        return build.family(current.matrixOperation, frame.familyName, current.operands.front()->index->shape,
                            frame.parts.front());
      }
      if (current.form == Form::matrixJoin || current.form == Form::eachMatrix ||
          (current.form == Form::matrix && frame.parts.size() > 1)) {
        return current.matrixOperation == Kind::add
                   ? build.join(Kind::add, build.terms().at(frame.parts.front()).type, frame.parts)
                   : build.joined(current.matrixOperation, frame.parts, frame.keepsKroneckerGroups);
      }
      if (current.form == Form::matrixSum || current.form == Form::repeatedMatrix) {
        return build.join(Kind::add, build.terms().at(frame.parts.front()).type, frame.parts);
      }
      return build.join(Kind::matmul, term.type, frame.parts);
    };
    MARBLE_CHECK(written, writeFrame());
    TermId value = *written;
    if (current.rewrite) {
      if (Scope *input = current.operands.front()->scope) { // a rule composed with another reads what it rewrites
        (void)readOperand(*input, value, ReadFor::anything);
      }
      MARBLE_CHECK(rewritten, current.rewrite(build, value, scope.env));
      value = *rewritten;
    }
    if (frame.factor) {
      MARBLE_CHECK(scaled, writeScaled(build, scope, *frame.factor, value, std::nullopt));
      value = *scaled;
    }
    if (frame.copies) {
      // Copies multiply the summand as a whole, preserving the coefficient the rule matched.
      MARBLE_CHECK(scaled, build.scale(*frame.copies, value));
      value = *scaled;
    }
    pending.pop_back();
    if (pending.empty()) {
      return value;
    }
    pending.back().parts.push_back(value);
  }
  return mlir::failure();
}

mlir::FailureOr<TermId> write(Build &build, const Scope &scope, const Matrix &expression,
                              std::optional<std::size_t> occurrence) {
  return writeMatrix(build, scope, expression, occurrence, nullptr);
}

Matrix readMatrix(Scope &scope, TermId value) {
  auto expression = std::make_shared<Expression>(Expression{.form = Form::matrix, .matrices = {value}});
  scope.attach(expression);
  return Matrix(std::move(expression));
}

Matrix compose(const Matrix &matrix, MatrixRewrite rewrite) {
  return Matrix(std::make_shared<Expression>(Expression{.form = Form::matrixComposition,
                                                        .operands = {FrameworkAccess::expression(matrix)},
                                                        .rewrite = std::move(rewrite)}));
}

mlir::FailureOr<Built> writeRightSide(Build &build, const Redex &redex, const Env &env) {
  Built out;
  MARBLE_CHECK_OK(redex.readRight(build.queries(), env, redex.operands, [&](const Matrix &right, const Scope &scope) {
    if (!scope.operandReads.known()) { // rhs() had to read an operand not yet normal: its answers were not answers
      out.reads = scope.operandReads;
      return mlir::success();
    }
    MARBLE_CHECK(written, write(build, scope, right));
    out.reads = scope.operandReads;
    if (out.reads.known()) {
      out.term = *written;
    }
    return mlir::success();
  }));
  out.reads.uses.resize(build.terms().at(redex.term).operands.size(), OperandUse::carried);
  return out;
}

mlir::FailureOr<llvm::SmallVector<std::uint32_t, 4>> applicationPositions(Queries &queries, const Redex &redex,
                                                                          const Env &env) {
  const auto &term = queries.terms().at(redex.term);
  if (!redex.readRight || !redex.positions.empty() || term.kind != Kind::matmul) {
    return redex.positions;
  }
  llvm::SmallVector<std::uint32_t, 4> positions;
  // The positions this application takes away, read as the operands stand: a description of it, not an answer.
  MARBLE_CHECK_OK(redex.readRight(queries, env, Operands::readAsTheyStand,
                                  [&](const Matrix &matrix, const Scope &) -> mlir::LogicalResult {
                                    const auto &right = *FrameworkAccess::expression(matrix);
                                    if (right.form != Form::writtenMatrix) {
                                      return mlir::success();
                                    }
                                    std::vector<bool> retained(term.operands.size());
                                    // A product replaced by its unit affects every original position.
                                    if (right.operands.size() != 1 || !right.operands.front()->position ||
                                        !is_identity(Matrix(right.operands.front()))) {
                                      for (const auto &operand : right.operands) {
                                        if (operand->position && *operand->position < retained.size()) {
                                          retained[*operand->position] = true;
                                        }
                                      }
                                    }
                                    for (std::uint32_t position = 0; position < retained.size(); ++position) {
                                      if (!retained[position]) {
                                        positions.push_back(position);
                                      }
                                    }
                                    return mlir::success();
                                  }));
  return positions;
}

} // namespace marble::normalize::declaration
