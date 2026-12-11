#include "Normalize/Declarations/Matching.h"

namespace marble::normalize::declaration {

Matrix diagonal_with_entry(const Formula &weight) {
  return Matrix(std::make_shared<Expression>(
      Expression{.form = Form::comprehension, .diagonal = true, .operands = {FrameworkAccess::expression(weight)}}));
}

namespace {

Matrix diagonalInShape(Scope &scope, ShapeType shape, llvm::ArrayRef<Formula> weights) {
  Build build(scope.queries);
  const auto &term = scope.entry();
  const auto x = scope.answer(build.whole(term.row, shape));
  const auto y = scope.answer(build.whole(term.col, shape));
  const auto pin = x && y ? scope.answer(build.pin(*x, *y)) : std::nullopt;
  if (!pin) {
    return {};
  }
  llvm::SmallVector<math::ExprId> factors;
  for (const auto &weight : weights) {
    const auto value = valueOf(scope, weight);
    if (!value) {
      return {};
    }
    factors.push_back(*value);
  }
  factors.push_back(*pin);
  const auto body = scope.answer(build.product(factors));
  const auto matrix =
      body ? scope.answer(build.comp(build.type(shape, shape), term.row, term.col, *body)) : std::nullopt;
  return matrix ? readMatrix(scope, *matrix) : Matrix{};
}

Matrix writeDiagonal(Scope &scope, const Formula &weight, const Range &range) {
  const auto &expression = *FrameworkAccess::expression(weight);
  llvm::SmallVector<Formula> factors;
  const auto parts = expression.boundFormulas();
  if (scope.formulaOrdinal && expression.separate && *scope.formulaOrdinal < parts.size()) {
    factors.push_back(readFormula(scope, parts[*scope.formulaOrdinal].value));
  } else {
    for (const auto &part : parts) {
      factors.push_back(readFormula(scope, part.value));
    }
    if (factors.empty() && !weight.empty()) {
      for (const auto &part : operands(FrameworkAccess::expression(weight), Form::formulaProduct)) {
        factors.emplace_back(part);
      }
    }
  }
  const auto type = scope.entry().type;
  if (range.side) {
    return diagonalInShape(scope, *range.side == row ? type.getRows() : type.getCols(), factors);
  }
  const Build build(scope.queries);
  llvm::SmallVector<math::ExprId> sizes;
  const auto extents = range.values();
  if (!extents) {
    return {};
  }
  for (const auto &extent : *extents) {
    const auto size = valueOf(scope, extent);
    if (!size) {
      return {};
    }
    sizes.push_back(*size);
  }
  return diagonalInShape(scope, build.shape(sizes), factors);
}

} // namespace

Matrix diagonal_with_entry(const Formula &weight, const Range &range) {
  auto *scope = scopeOf(FrameworkAccess::expression(weight));
  if (!scope) {
    scope = FrameworkAccess::currentScope();
  }
  if (!scope) {
    return {};
  }
  if (FrameworkAccess::expression(weight)->separate && !scope->formulaOrdinal) {
    return deferred_matrix([weight, range, scope](Build &) -> mlir::FailureOr<TermId> {
      const auto result = writeDiagonal(*scope, weight, range);
      const auto parts = FrameworkAccess::expression(result)->boundMatrices();
      return parts.empty() ? mlir::FailureOr<TermId>(mlir::failure()) : mlir::FailureOr<TermId>(parts.front());
    });
  }
  return writeDiagonal(*scope, weight, range);
}

} // namespace marble::normalize::declaration
