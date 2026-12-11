#include "Normalize/Declarations/Matching.h"

#include "marble/Support/Check.h"
#include "marble/math/Rewrite.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::normalize::declaration {
namespace {

mlir::FailureOr<std::optional<TermId>> renameMatrix(const Build &build, TermId root,
                                                    llvm::ArrayRef<math::Substitution> substitutions,
                                                    const llvm::DenseSet<llvm::StringRef> &names) {
  struct Frame {
    TermId term;
    std::size_t nextOperand = 0;
  };
  llvm::SmallVector<Frame> pending{{.term = root}};
  llvm::DenseMap<TermId, TermId> rebuilt;
  while (!pending.empty()) {
    Frame &frame = pending.back();
    const normalize::Term &term = build.terms().at(frame.term);
    if (frame.nextOperand == 0 &&
        ((normalize::isFamily(term.kind) && names.contains(term.var)) ||
         (term.kind == Kind::comp && (names.contains(term.row) || names.contains(term.col))))) {
      return std::optional<TermId>();
    }
    if (frame.nextOperand < term.operands.size()) {
      const TermId operand = term.operands[frame.nextOperand++];
      if (!rebuilt.contains(operand)) {
        pending.push_back({.term = operand});
      }
      continue;
    }
    normalize::Term result = term;
    for (TermId &operand : result.operands) {
      operand = rebuilt.lookup(operand);
    }
    if (term.kind == Kind::comp || term.kind == Kind::scale) {
      auto &queries = build.queries();
      MARBLE_CHECK(formula, queries.answered(math::substitute(queries.formulas(), term.formula, substitutions,
                                                              queries.dialect().getBudget())));
      result.formula = *formula;
    }
    MARBLE_CHECK(made, build.terms().make(std::move(result)));
    rebuilt.try_emplace(frame.term, *made);
    pending.pop_back();
  }
  return std::optional(rebuilt.lookup(root));
}

const IndexBinding *binding(const ExpressionRef &expression, std::string_view purpose = "index") {
  if (!expression->index && expression->declaredRange && FrameworkAccess::currentScope()) {
    const auto *range = &*expression->declaredRange;
    llvm::DenseSet<const Expression *> seen{expression.get()};
    ShapeType shape;
    while (const auto subject = range->indexExpression()) {
      if (!seen.insert(subject.get()).second) {
        return nullptr;
      }
      const auto &source = *subject;
      if (source.index) {
        shape = source.index->shape;
        break;
      }
      if (!source.declaredRange) {
        return nullptr;
      }
      range = &*source.declaredRange;
    }
    const Build build(FrameworkAccess::currentScope()->queries);
    if (!shape) {
      llvm::SmallVector<math::ExprId> extents;
      const auto sizes = range->values();
      if (!sizes)
        return nullptr;
      for (const auto &extent : *sizes) {
        const auto value = valueOf(*FrameworkAccess::currentScope(), extent);
        if (!value) {
          return nullptr;
        }
        extents.push_back(*value);
      }
      shape = build.shape(extents);
    }
    std::optional<math::ExprId> lower;
    if (const auto offset = expression->declaredRange->lower_bound()) {
      lower = valueOf(*FrameworkAccess::currentScope(), *offset);
      if (!lower) {
        return nullptr;
      }
    }
    expression->index = IndexBinding{.name = build.fresh(std::string(purpose)), .shape = shape, .lower = lower};
    FrameworkAccess::currentScope()->attach(expression);
  }
  return expression->index ? &*expression->index : nullptr;
}

const IndexBinding *binding(const Index &index, std::string_view purpose = "index") {
  return binding(FrameworkAccess::expression(index), purpose);
}

Formula indexValue(Scope &scope, math::ExprId coordinate, const IndexBinding &index) {
  const auto variable = readFormula(scope, coordinate);
  return index.lower ? readFormula(scope, *index.lower) + variable : variable;
}

} // namespace

Formula Index::value(std::string_view purpose) const {
  const auto *matched = binding(*this, purpose);
  auto *scope = scopeOf(FrameworkAccess::expression(*this));
  if (!matched || !scope) {
    return {};
  }
  const auto formula = scope->answer(Build(scope->queries).whole(matched->name, matched->shape));
  return formula && *formula ? indexValue(*scope, **formula, *matched) : Formula{};
}

Formula Index::axis(std::size_t component) const {
  const auto *matched = binding(*this);
  auto *scope = scopeOf(FrameworkAccess::expression(*this));
  if (!matched || !scope || component >= matched->shape.getSizes().size()) {
    return {};
  }
  const auto formula =
      scope->answer(Build(scope->queries).variableAxis(matched->name, component, matched->shape.getSizes().size()));
  return formula ? indexValue(*scope, *formula, *matched) : Formula{};
}

llvm::SmallVector<Formula> Index::axes() const {
  const auto *matched = binding(*this);
  auto *scope = scopeOf(FrameworkAccess::expression(*this));
  if (!matched || !scope) {
    return {};
  }
  Build build(scope->queries);
  llvm::SmallVector<Formula> result;
  const auto count = matched->shape.getSizes().size();
  for (std::size_t i = 0; i < count; ++i) {
    const auto value = scope->answer(build.variableAxis(matched->name, i, count));
    if (!value) {
      return {};
    }
    result.push_back(indexValue(*scope, *value, *matched));
  }
  return result;
}

Formula as_value(const Formula &weight, const Index &index) {
  auto *scope = scopeOf(FrameworkAccess::expression(weight));
  const auto value = scope ? valueOf(*scope, weight) : std::nullopt;
  const auto *family = binding(index);
  if (!value || !family) {
    return {};
  }
  Build build(scope->queries);
  const auto diagonal = scope->answer(build.diagonal(family->shape, family->name, *value));
  const auto simple =
      diagonal ? scope->answer(scope->queries.asPowers(build.terms().at(*diagonal), scope->env, *value)) : std::nullopt;
  return simple ? readFormula(*scope, *simple) : Formula{};
}

bool reads_only(const Formula &formula, const Index &index) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  const auto *variable = binding(index);
  if (!value || !variable) {
    return false;
  }
  const auto names = math::free_variables(scope->queries.formulas(), *value);
  return names.size() == 1 && names.front() == variable->name;
}

bool same_range(const ExpressionRef &left, const ExpressionRef &right) {
  const auto *a = binding(left);
  const auto *b = binding(right);
  return a && b && a->shape == b->shape;
}

FormulaCondition same_range(const Index &other) {
  return FormulaCondition([&other] {
    const auto *scope = FrameworkAccess::currentScope();
    const auto *bound = binding(other);
    return scope && scope->conditionIndex && scope->conditionIndex->index && bound &&
           scope->conditionIndex->index->shape == bound->shape;
  });
}

bool reads(const Matrix &matrix, const Index &index) {
  auto *scope = scopeOf(FrameworkAccess::expression(matrix));
  const auto *variable = binding(index);
  return scope && variable && llvm::any_of(FrameworkAccess::expression(matrix)->matrices, [&](TermId part) {
           return readOperand(*scope, part, ReadFor::anything) &&
                  scope->queries.terms().indices(part).contains(variable->name);
         });
}

FormulaCondition reads(const Each<Matrix> &parts, const Index &index) {
  return FormulaCondition([&parts, &index](bool any) {
    const auto readsIndex = [&](const Matrix &part) { return reads(part, index); };
    return any ? llvm::any_of(parts, readsIndex) : llvm::all_of(parts, readsIndex);
  });
}

Matrix substitute(const Matrix &matrix, llvm::ArrayRef<IndexRename> renames) {
  auto *scope = scopeOf(FrameworkAccess::expression(matrix));
  const auto terms = FrameworkAccess::expression(matrix)->boundMatrices();
  if (!scope || terms.size() != 1 || !readOperand(*scope, terms.front(), ReadFor::anything)) {
    return {};
  }
  Build build(scope->queries);
  llvm::SmallVector<math::Substitution> substitutions;
  llvm::DenseSet<llvm::StringRef> names;
  for (const auto &rename : renames) {
    const auto *from = binding(rename.from);
    const auto *to = binding(rename.to);
    if (!from || !to) {
      return {};
    }
    const auto image = scope->answer(build.variable(to->name));
    if (!image) {
      return {};
    }
    substitutions.push_back({.name = from->name, .image = *image});
    names.insert(from->name);
    names.insert(to->name);
  }
  const auto rewritten = scope->answer(renameMatrix(build, terms.front(), substitutions, names));
  return rewritten && *rewritten ? readMatrix(*scope, **rewritten) : Matrix{};
}

Matrix substitute(const Matrix &matrix, const Index &from, const Index &to) {
  return substitute(matrix, {{.from = from, .to = to}});
}

} // namespace marble::normalize::declaration
