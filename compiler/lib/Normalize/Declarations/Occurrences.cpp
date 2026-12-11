#include "Normalize/Declarations/Matching.h"

#include "marble/Support/Check.h"
#include "marble/math/Rewrite.h"
#include "marble/math/Views.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::normalize::declaration {

struct ScalarOccurrences {
  math::ExprId source;
  math::ExprId selected;
  llvm::SmallVector<math::ExprId> operandsFirst;
};

Formula bracket(const Formula &condition) {
  const auto &expression = FrameworkAccess::expression(condition);
  if (!expression->scope && expression->form == Form::formula) {
    return Formula(std::make_shared<Expression>(Expression{.form = Form::bracket, .operands = {expression}}));
  }
  if (!expression->scope || !expression->complementOf) {
    return condition;
  }
  auto &scope = *expression->scope;
  const auto value =
      scope.answer(scope.queries.answered(math::negate_condition(scope.queries.formulas(), *expression->complementOf)));
  return value ? readFormula(scope, *value) : Formula();
}

bool contains_exactly_one(const Formula &entry, const Formula &pattern) {
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  if (scope == nullptr) {
    return false;
  }
  const auto source = valueOf(*scope, entry);
  if (!source) {
    return false;
  }
  llvm::DenseSet<std::uint32_t> visited;
  std::optional<math::ExprId> selected;
  llvm::SmallVector<math::ExprId> operandsFirst;
  struct Visit {
    math::ExprId formula;
    std::optional<std::size_t> nextOperand;
  };
  llvm::SmallVector<Visit> pending{{.formula = *source}};
  while (!pending.empty()) {
    Visit &visit = pending.back();
    const auto &formula = math::node(scope->queries.formulas(), visit.formula);
    if (!visit.nextOperand) {
      if (!visited.insert(visit.formula.value()).second) {
        pending.pop_back();
        continue;
      }
      if (!charge(*scope, 1 + formula.args.size())) {
        return false;
      }
      visit.nextOperand = 0;
    }
    if (*visit.nextOperand == formula.args.size()) {
      operandsFirst.push_back(visit.formula);
      pending.pop_back();
      continue;
    }
    const std::size_t operand = (*visit.nextOperand)++;
    pending.push_back({.formula = formula.args[operand]});
  }
  // Count paths through shared parents without unfolding them. Two paths suffice to disprove uniqueness.
  struct Uses {
    unsigned paths = 0;
    unsigned scalar = 0;
  };
  llvm::DenseMap<std::uint32_t, Uses> uses{{source->value(), {.paths = 1, .scalar = 1}}};
  for (const auto id : llvm::reverse(operandsFirst)) {
    const auto count = uses.at(id.value());
    if (count.scalar && matchFormula(*scope, id, pattern, /*retainBindings=*/false)) {
      if (count.scalar > 1 || selected) {
        return false;
      }
      selected = id;
    }
    const auto &formula = math::node(scope->queries.formulas(), id);
    if (!charge(*scope, 1 + formula.args.size())) {
      return false;
    }
    for (const auto [index, arg] : llvm::enumerate(formula.args)) {
      auto &use = uses[arg.value()];
      use.paths = std::min(2U, use.paths + count.paths);
      if (!math::requires_bracket(formula.op, index)) {
        use.scalar = std::min(2U, use.scalar + count.paths);
      }
    }
  }
  if (!selected || scope->failed || !matchFormula(*scope, *selected, pattern)) {
    return false;
  }
  FrameworkAccess::expression(entry)->occurrences = std::make_shared<const ScalarOccurrences>(
      ScalarOccurrences{.source = *source, .selected = *selected, .operandsFirst = std::move(operandsFirst)});
  return true;
}

bool contains(const Formula &entry, const Formula &pattern) {
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  const auto subject = scope ? valueOf(*scope, entry) : std::nullopt;
  const auto wanted = scope ? valueOf(*scope, pattern) : std::nullopt;
  if (!subject || !wanted) {
    return false;
  }
  llvm::SmallVector<math::ExprId> pending{*subject};
  llvm::DenseSet<std::uint32_t> seen;
  while (!pending.empty()) {
    const auto part = pending.pop_back_val();
    if (part == *wanted) {
      return true;
    }
    if (seen.insert(part.value()).second) {
      llvm::append_range(pending, math::node(scope->queries.formulas(), part).args);
    }
  }
  return false;
}

bool contains_a_match(const Formula &entry, const Formula &pattern) {
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  const auto subject = scope ? valueOf(*scope, entry) : std::nullopt;
  if (!subject) {
    return false;
  }
  llvm::SmallVector<math::ExprId> pending{*subject};
  llvm::DenseSet<std::uint32_t> seen;
  while (!pending.empty()) {
    const auto part = pending.pop_back_val();
    if (!seen.insert(part.value()).second) {
      continue;
    }
    const auto &formula = math::node(scope->queries.formulas(), part);
    if (!charge(*scope, 1 + formula.args.size())) {
      return false;
    }
    if (matchFormula(*scope, part, pattern, /*retainBindings=*/false)) {
      return true;
    }
    llvm::append_range(pending, formula.args);
  }
  return false;
}

Formula substitute(const Formula &entry, const Any<Formula> &selected, const Formula &replacement) {
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  const auto source = scope ? valueOf(*scope, entry) : std::nullopt;
  const auto part = FrameworkAccess::expression(selected)->boundFormulas();
  if (!source || part.size() != 1) {
    return entry;
  }
  const auto *written = scope->factors(*source);
  if (!written || part.front().position >= written->size() || (*written)[part.front().position] != part.front().value) {
    return entry;
  }
  const auto value = valueOf(*scope, replacement);
  if (!value) {
    return {};
  }
  llvm::SmallVector<math::ExprId> product(written->begin(), written->end());
  product[part.front().position] = *value;
  const auto changed = scope->answer(Build(scope->queries).product(product));
  return changed ? readFormula(*scope, *changed) : Formula{};
}

Formula substitute(const Formula &entry, const Formula &pattern, const Formula &replacement) {
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  if (scope == nullptr || scope->failed) {
    return entry;
  }
  const auto &occurrences = FrameworkAccess::expression(entry)->occurrences;
  if (!occurrences) {
    const auto result = substitute(entry, {{.from = pattern, .to = replacement}});
    return result.value_or(entry);
  }
  if (!matchFormula(*scope, occurrences->selected, pattern)) {
    return entry;
  }
  Build build(scope->queries);
  const auto substitute = scope->answer(write(build, replacement));
  if (!substitute) {
    return Formula();
  }
  llvm::DenseMap<std::uint32_t, math::ExprId> changed{{occurrences->selected.value(), *substitute}};
  // Rebuild once per changed parent. A shared condition remains a condition in every guard slot.
  for (const auto id : occurrences->operandsFirst) {
    const auto &formula = math::node(scope->queries.formulas(), id);
    if (!charge(*scope, 1 + formula.args.size())) {
      return Formula();
    }
    std::optional<math::Formula> parent;
    for (std::size_t index = 0; index < formula.args.size(); ++index) {
      const auto operand = formula.args[index];
      const auto found = changed.find(operand.value());
      if (found == changed.end() || (operand == occurrences->selected && math::requires_bracket(formula.op, index))) {
        continue;
      }
      if (!parent) {
        if (!charge(*scope, formula.args.size())) {
          return Formula();
        }
        parent = formula;
      }
      parent->args[index] = found->second;
    }
    if (parent) {
      const auto rebuilt = scope->answer(build.formula(*std::move(parent)));
      if (!rebuilt) {
        return Formula();
      }
      changed.try_emplace(id.value(), *rebuilt);
    }
  }
  return readFormula(*scope, changed.at(occurrences->source.value()));
}

Formula substitute(const Formula &entry, const Formula &pattern, const Index &replacement) {
  return substitute(entry, pattern, replacement.value("shift"));
}

Formula substitute(const Formula &entry, Coordinate side, const Index &replacement) {
  return substitute(entry, static_cast<Axis>(side), replacement.value("shift"));
}

std::optional<Formula> substitute(const Formula &formula, llvm::ArrayRef<FormulaReplacement> replacements) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto source = scope ? valueOf(*scope, formula) : std::nullopt;
  if (!source) {
    return std::nullopt;
  }
  llvm::SmallVector<std::pair<math::ExprId, math::ExprId>> images;
  for (const auto &replacement : replacements) {
    const auto from = valueOf(*scope, replacement.from);
    const auto to = valueOf(*scope, replacement.to);
    if (!from || !to) {
      return std::nullopt;
    }
    images.emplace_back(*from, *to);
  }
  const auto rewritten = scope->answer(scope->queries.answered(
      math::replace(scope->queries.formulas(), *source, images, scope->queries.dialect().getBudget())));
  return rewritten ? std::optional(readFormula(*scope, *rewritten)) : std::nullopt;
}

} // namespace marble::normalize::declaration
