#include "Build.h"
#include "marble/Support/Check.h"

#include <format>

#include "marble/math/Rewrite.h"

namespace marble::normalize {

mlir::FailureOr<TermId> Build::comp(MatrixType type, const std::string &row, const std::string &col,
                                    math::ExprId body) {
  return terms().make(Term{.kind = Kind::comp, .type = type, .formula = body, .row = row, .col = col});
}

mlir::FailureOr<TermId> Build::diagonal(ShapeType shape, const std::string &var, math::ExprId weight) {
  // The column is bound only here. Reuse its name so identical axes share the same scoped queries.
  const auto names = math::free_variables(queries().formulas(), weight);
  const std::string &preferred = queries().freshAt("y", 0);
  const std::string column = preferred == var || llvm::is_contained(names, preferred) ? fresh("y") : preferred;
  mlir::FailureOr<math::ExprId> x = variable(var);
  mlir::FailureOr<math::ExprId> y = variable(column);
  if (mlir::failed(x) || mlir::failed(y)) {
    return mlir::failure();
  }
  MARBLE_CHECK(pin, this->pin(*x, *y));
  MARBLE_CHECK(body, product({weight, *pin}));
  return comp(type(shape, shape), var, column, *body);
}

mlir::FailureOr<TermId> Build::identity(ShapeType shape) {
  if (shape.getSizes().empty()) {
    mlir::FailureOr<math::ExprId> one = integer(1);
    return mlir::failed(one) ? mlir::FailureOr<TermId>() : comp(type(shape, shape), "x", "y", *one);
  }
  mlir::FailureOr<math::ExprId> x = variable("x");
  mlir::FailureOr<math::ExprId> y = variable("y");
  mlir::FailureOr<math::ExprId> pin =
      mlir::failed(x) || mlir::failed(y) ? mlir::FailureOr<math::ExprId>() : this->pin(*x, *y);
  MARBLE_CHECK_OK(pin);
  llvm::SmallVector<TermId> axes;
  for (const math::ExprId size : shape.getSizes()) {
    const ShapeType axis = this->shape({size});
    MARBLE_CHECK(part, comp(type(axis, axis), "x", "y", *pin));
    axes.push_back(*part);
  }
  return joined(Kind::kron, axes);
}

mlir::FailureOr<TermId> Build::cut(const Term &comp, ShapeType kappa, math::ExprId left, math::ExprId right) {
  MARBLE_CHECK(a, this->comp(type(comp.type.getRows(), kappa), comp.row, comp.col, left));
  MARBLE_CHECK(b, this->comp(type(kappa, comp.type.getCols()), comp.row, comp.col, right));
  return join(Kind::matmul, comp.type, {*a, *b});
}

mlir::FailureOr<TermId> Build::join(Kind kind, MatrixType type, llvm::ArrayRef<TermId> operands) {
  if (operands.size() == 1) {
    return operands.front();
  }
  MARBLE_CHECK_OK(terms().chargeOperands(operands.size()));
  return terms().make(Term{.kind = kind, .type = type, .operands = {operands.begin(), operands.end()}});
}

mlir::FailureOr<TermId> Build::joined(Kind kind, llvm::ArrayRef<TermId> operands, bool keepsKroneckerGroups) {
  if (kind == Kind::matmul) {
    return join(kind, type(terms().at(operands.front()).type.getRows(), terms().at(operands.back()).type.getCols()),
                operands);
  }
  llvm::SmallVector<math::ExprId> rows;
  llvm::SmallVector<math::ExprId> cols;
  for (const TermId t : operands) {
    const auto rowsOfPart = terms().at(t).type.getRows().getSizes();
    const auto colsOfPart = terms().at(t).type.getCols().getSizes();
    MARBLE_CHECK_OK(terms().chargeOperands(rowsOfPart.size() + colsOfPart.size()));
    llvm::append_range(rows, rowsOfPart);
    llvm::append_range(cols, colsOfPart);
  }
  if (operands.size() == 1) {
    return operands.front();
  }
  MARBLE_CHECK_OK(terms().chargeOperands(operands.size()));
  return terms().make(Term{.kind = kind,
                           .type = type(shape(rows), shape(cols)),
                           .operands = {operands.begin(), operands.end()},
                           .keepsKroneckerGroups = keepsKroneckerGroups});
}

mlir::FailureOr<TermId> Build::scale(math::ExprId factor, TermId operand) {
  const MatrixType type = terms().at(operand).type;
  return terms().make(Term{.kind = Kind::scale, .type = type, .operands = {operand}, .formula = factor});
}

mlir::FailureOr<TermId> Build::family(Kind kind, const std::string &var, ShapeType shape, TermId body) {
  const MatrixType inner = terms().at(body).type;
  MatrixType type = inner;
  if (kind == Kind::dsum) { // ⊕: its index's shape before the body's rows and its columns
    MARBLE_CHECK_OK(terms().chargeOperands(2 * shape.getSizes().size() + inner.getRows().getSizes().size() +
                                           inner.getCols().getSizes().size()));
    llvm::SmallVector<math::ExprId> rows(shape.getSizes());
    llvm::SmallVector<math::ExprId> cols(shape.getSizes());
    llvm::append_range(rows, inner.getRows().getSizes());
    llvm::append_range(cols, inner.getCols().getSizes());
    type = this->type(this->shape(rows), this->shape(cols));
  }
  return terms().make(Term{.kind = kind, .type = type, .operands = {body}, .var = var, .shape = shape});
}

mlir::FailureOr<math::ExprId> FormulaBuilder::formula(math::Formula node) {
  return queries_.answered(math::formula(queries_.formulas(), std::move(node), queries_.dialect().getBudget()));
}

mlir::FailureOr<math::ExprId> FormulaBuilder::product(llvm::ArrayRef<math::ExprId> factors) {
  return queries_.answered(math::without_units(
      queries_.formulas(), math::Formula{.op = math::FormulaOp::mul, .args = {factors.begin(), factors.end()}},
      queries_.dialect().getBudget()));
}

mlir::FailureOr<math::ExprId> FormulaBuilder::sum(llvm::ArrayRef<math::ExprId> summands) {
  if (summands.size() == 2) {
    const auto opposite = [&](math::ExprId left, math::ExprId right) {
      const auto &term = math::node(queries_.formulas(), left);
      return term.op == math::FormulaOp::neg && term.args.front() == right;
    };
    if (opposite(summands.front(), summands.back()) || opposite(summands.back(), summands.front())) {
      const auto sort = math::sort(queries_.formulas(), summands.front());
      return formula({.op = sort == math::Sort::index ? math::FormulaOp::integer : math::FormulaOp::rational});
    }
  }
  return queries_.answered(math::without_units(
      queries_.formulas(), math::Formula{.op = math::FormulaOp::add, .args = {summands.begin(), summands.end()}},
      queries_.dialect().getBudget()));
}

mlir::FailureOr<math::ExprId> FormulaBuilder::variable(const std::string &name, std::vector<std::uint32_t> path) {
  return formula(math::Formula{.op = math::FormulaOp::variable, .name = name, .path = std::move(path)});
}

mlir::FailureOr<math::ExprId> FormulaBuilder::integer(const math::Integer &k) {
  return formula(math::Formula{.op = math::FormulaOp::integer, .number = math::Rational(k)});
}

mlir::FailureOr<math::ExprId> FormulaBuilder::pin(math::ExprId a, math::ExprId b) {
  return formula(math::Formula{.op = math::FormulaOp::eq, .args = {a, b}});
}

mlir::FailureOr<math::ExprId> FormulaBuilder::pin(std::optional<math::ExprId> a, std::optional<math::ExprId> b) {
  assert(a.has_value() == b.has_value() && "a pin of two values over different numbers of axes");
  return a.has_value() ? pin(*a, *b) : integer(1);
}

mlir::FailureOr<math::ExprId> FormulaBuilder::member(math::ExprId e, ShapeType shape) {
  const llvm::ArrayRef<math::ExprId> sizes = shape.getSizes();
  MARBLE_CHECK(zero, integer(0));
  std::vector<math::ExprId> brackets;
  for (std::size_t k = 0; k < sizes.size(); ++k) {
    MARBLE_CHECK(axis, queries_.component(e, static_cast<std::uint32_t>(k + 1), sizes.size()));
    mlir::FailureOr<math::ExprId> low = formula(math::Formula{.op = math::FormulaOp::le, .args = {*zero, *axis}});
    mlir::FailureOr<math::ExprId> high = formula(math::Formula{.op = math::FormulaOp::lt, .args = {*axis, sizes[k]}});
    if (mlir::failed(low) || mlir::failed(high)) {
      return mlir::failure();
    }
    brackets.push_back(*low);
    brackets.push_back(*high);
  }
  return product(brackets);
}

mlir::FailureOr<std::optional<math::ExprId>>
FormulaBuilder::valueOfComponents(llvm::ArrayRef<math::ExprId> components) {
  using Out = std::optional<math::ExprId>;
  if (components.empty()) {
    return Out();
  }
  if (components.size() == 1) {
    return Out(components.front());
  }
  const auto tuple =
      formula(math::Formula{.op = math::FormulaOp::tuple, .args = {components.begin(), components.end()}});
  MARBLE_CHECK_OK(tuple);
  return Out(tuple);
}

mlir::FailureOr<math::ExprId> FormulaBuilder::variableAxis(const std::string &name, std::size_t k, std::size_t axes) {
  return axes == 1 ? variable(name) : variable(name, {static_cast<std::uint32_t>(k + 1)});
}

mlir::FailureOr<std::optional<math::ExprId>> FormulaBuilder::valueOfAxes(const std::string &name, std::size_t axes,
                                                                         std::size_t first, std::size_t count) {
  std::vector<math::ExprId> components;
  for (std::size_t k = first; k < first + count; ++k) {
    MARBLE_CHECK(axis, variableAxis(name, k, axes));
    components.push_back(*axis);
  }
  return valueOfComponents(components);
}

mlir::FailureOr<std::optional<math::ExprId>> FormulaBuilder::whole(const std::string &name, ShapeType shape) {
  const std::size_t axes = shape.getSizes().size();
  return valueOfAxes(name, axes, 0, axes);
}

// e with the variable `from` (a probe or an index) renamed to `to`.
mlir::FailureOr<math::ExprId> renamed(Build &build, math::ExprId e, const std::string &from, const std::string &to) {
  MARBLE_CHECK(image, build.variable(to));
  const std::array substitution = {math::Substitution{.name = from, .image = *image}};
  return build.queries().answered(
      math::substitute(build.queries().formulas(), e, substitution, build.queries().dialect().getBudget()));
}

} // namespace marble::normalize
