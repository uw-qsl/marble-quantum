#include "Normalize/Declarations/Matching.h"

#include "Normalize/RuleReads.h"
#include "marble/math/Formula.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::normalize::declaration {
namespace {

bool matchBody(Scope &scope, Scope &bodyScope, const ExpressionRef &pattern, math::ExprId body,
               const ExpressionRef &index, IndexBinding binding, bool formulaBinder) {
  scope.attach(index);
  index->index = std::move(binding);
  index->formulaBinder = formulaBinder;
  if (pattern->form == Form::formulaProduct) {
    const auto parts = operands(pattern, Form::formulaProduct);
    if (parts.size() == 2 && parts.front()->form == Form::formulaOperation &&
        parts.front()->operation == math::FormulaOp::eq && parts.front()->operands.front() == index &&
        parts.back()->form == Form::formula) {
      const auto *factors = bodyScope.factors(body, true);
      if (!factors) {
        scope.failed = true;
        return false;
      }
      const auto &bound = *index->index;
      const auto plan =
          scope.answer(collapse(scope.queries, bodyScope.entry(), bodyScope.env, bound.name, bound.shape, *factors));
      if (!plan || !*plan) {
        return false;
      }
      const auto &pins = **plan;
      const auto &value = parts.front()->operands.back();
      scope.attach(value);
      value->formulas = {{.value = pins.image, .position = pins.primaries.front()}};
      value->otherPin = pins.other;
      value->primaryPinOnColumn = pins.side == math::Reading::column_only;
      const auto &rest = parts.back();
      scope.attach(rest);
      const llvm::DenseSet<std::size_t> removed(pins.primaries.begin(), pins.primaries.end());
      for (const auto [position, factor] : llvm::enumerate(*factors)) {
        if (!removed.contains(position)) {
          rest->formulas.push_back({.value = factor, .position = position});
        }
      }
      return true;
    }
  }
  bool matched = false;
  if (pattern->form == Form::formulaProduct) {
    const auto *factors = bodyScope.factors(body, true);
    matched = factors && matchFactors(bodyScope, operands(pattern, Form::formulaProduct), *factors);
  } else {
    matched = matchAt(bodyScope, pattern, body, scope.selectedFactor.value_or(0));
  }
  if (matched) {
    scope.boundEnvironment = bodyScope.env;
  }
  for (const auto &expression : bodyScope.releaseBindings()) {
    scope.attach(expression);
  }
  scope.operandsRead += bodyScope.operandsRead;
  scope.failed = scope.failed || bodyScope.failed;
  return matched;
}

} // namespace

bool matchBoundSum(Scope &scope, const ExpressionRef &pattern, math::ExprId subject) {
  if (pattern->form != Form::indexSum || math::node(scope.queries.formulas(), subject).op != math::FormulaOp::sum) {
    return false;
  }
  const auto *opened = scope.openedBinder(subject);
  if (!opened) {
    return false;
  }
  Scope bodyScope{.queries = scope.queries, .term = scope.comprehension.value_or(scope.term), .env = opened->env};
  return matchBody(scope, bodyScope, pattern->operands.back(), opened->body, pattern->operands.front(),
                   {.name = opened->probe(), .shape = opened->env.back().shape}, true);
}

bool matchFamily(Scope &scope, const ExpressionRef &pattern, llvm::function_ref<bool()> when) {
  const auto &family = scope.queries.terms().at(scope.term);
  if (family.kind != Kind::sum || pattern->operands.back()->form != Form::comprehension) {
    return false;
  }
  const TermId body = family.operands.front();
  const auto &entry = scope.queries.terms().at(body);
  if (!readOperand(scope, body, ReadFor::anything, 0) || entry.kind != Kind::comp || entry.row == family.var ||
      entry.col == family.var) {
    return false;
  }
  const Env inner = operandEnv(scope.queries.terms(), family, scope.env, 0);
  Scope bodyScope{.queries = scope.queries, .term = body, .env = inner};
  scope.comprehension = body;
  return matchBody(scope, bodyScope, pattern->operands.back()->operands.front(), entry.formula,
                   pattern->operands.front(), {.name = family.var, .shape = family.shape}, false) &&
         when();
}

std::optional<EntryBinder> entryBinder(const Matrix &pattern) {
  const auto &expression = FrameworkAccess::expression(pattern);
  if (expression->form != Form::comprehension) {
    return std::nullopt;
  }
  EntryBinder binder;
  for (const auto &part : operands(expression->operands.front(), Form::formulaProduct)) {
    const bool first = part->form == Form::first;
    const auto &candidate = first ? part->operands.front() : part;
    if (candidate->form == Form::indexSum) {
      binder.sum = candidate;
      binder.first = first && !part->byValue;
      binder.byValue = first && part->byValue;
    } else {
      binder.beside.push_back(part);
    }
  }
  return binder.sum ? std::optional(std::move(binder)) : std::nullopt;
}

bool matchEntryBinder(Scope &scope, const EntryBinder &pattern, llvm::function_ref<bool()> when) {
  const auto position = *scope.selectedFactor;
  if (!matchBoundSum(scope, pattern.sum, (*scope.entryFactors)[position]) ||
      !matchFactors(scope, pattern.beside, *scope.entryFactors, position) || !when()) {
    return false;
  }
  scope.positions = {position};
  return true;
}

llvm::SmallVector<std::uint32_t> formulaSumFactors(Scope &scope) {
  llvm::SmallVector<std::uint32_t> sums;
  const auto &entry = scope.entry();
  if (entry.kind != Kind::comp) {
    return sums;
  }
  if (const auto *factors = scope.factors(entry.formula, true)) {
    for (const auto [position, factor] : llvm::enumerate(*factors)) {
      ++scope.operandsRead;
      if (math::node(scope.queries.formulas(), factor).op == math::FormulaOp::sum) {
        sums.push_back(static_cast<std::uint32_t>(position));
      }
    }
    if (!sums.empty()) {
      scope.entryFactors = std::make_shared<const std::vector<math::ExprId>>(*factors);
    }
  }
  return sums;
}

bool matches(Scope &scope, const Formula &pattern, llvm::function_ref<bool()> when) {
  const auto position = *scope.selectedFactor;
  if (!matchBoundSum(scope, FrameworkAccess::expression(pattern), (*scope.entryFactors)[position]) || !when()) {
    return false;
  }
  scope.positions = {position};
  return true;
}

Formula writtenFactors(Scope &scope, llvm::ArrayRef<math::ExprId> factors) {
  auto expression = std::make_shared<Expression>(Expression{.form = Form::writtenFormula});
  scope.attach(expression);
  for (const auto [position, factor] : llvm::enumerate(factors)) {
    expression->formulas.push_back({.value = factor, .position = position});
  }
  return Formula(std::move(expression));
}

Matrix replaceEntryFactor(Scope &scope, const Formula &replacement) {
  const auto factors = llvm::ArrayRef(*scope.entryFactors);
  const auto position = *scope.selectedFactor;
  return entry_comprehension(writtenFactors(scope, factors.take_front(position)) * replacement *
                             writtenFactors(scope, factors.drop_front(position + 1)));
}

} // namespace marble::normalize::declaration
