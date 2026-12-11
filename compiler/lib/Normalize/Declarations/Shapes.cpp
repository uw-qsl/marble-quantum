#include "Normalize/Declarations/Matching.h"
#include "marble/Support/Check.h"

#include "marble/math/Rewrite.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::normalize::declaration {

namespace {

// The selector indices occupy the first axes. Rename each factor to its own axes after them.
mlir::FailureOr<TermId> writeFamilyEntry(Build &build, const ExpressionRef &index, const ExpressionRef &source) {
  const auto factors = source->boundMatrices();
  if (source->scope != nullptr) {
    for (const TermId factor : factors) { // their entries are read: the right side is written of what they say
      (void)readOperand(*source->scope, factor, ReadFor::anything);
    }
  }
  const auto &family = *index->index;
  const std::string x = build.fresh("x");
  const std::string y = build.fresh("y");
  MARBLE_CHECK(productTerm, build.joined(Kind::kron, factors));
  MARBLE_CHECK(familyTerm, build.family(Kind::dsum, family.name, family.shape, *productTerm));
  const MatrixType type = build.terms().at(*familyTerm).type;
  const std::size_t rows = type.getRows().getSizes().size();
  const std::size_t cols = type.getCols().getSizes().size();
  const std::size_t s = family.shape.getSizes().size();
  MARBLE_CHECK(t, build.whole(family.name, family.shape)); // by its axes, as x₀ and y₀
  MARBLE_CHECK(x0, build.valueOfAxes(x, rows, 0, s));
  MARBLE_CHECK(y0, build.valueOfAxes(y, cols, 0, s));
  MARBLE_CHECK(left, build.pin(*x0, *t));
  MARBLE_CHECK(right, build.pin(*t, *y0));
  std::vector<math::ExprId> body = {*left, *right};
  std::size_t r = s;
  std::size_t c = s;
  Queries &queries = build.queries();
  for (const TermId f : factors) {
    const auto &matrix = build.terms().at(f);
    const std::size_t p = matrix.type.getRows().getSizes().size();
    const std::size_t q = matrix.type.getCols().getSizes().size();
    // m's variables as their axes of the merged ones; a side over Unit has no axis, and nothing reads its variable
    MARBLE_CHECK(rowImage, build.valueOfAxes(x, rows, r, p));
    MARBLE_CHECK(colImage, build.valueOfAxes(y, cols, c, q));
    std::vector<math::Substitution> renames;
    if (rowImage->has_value()) {
      renames.push_back(math::Substitution{.name = matrix.row, .image = **rowImage});
    }
    if (colImage->has_value()) {
      renames.push_back(math::Substitution{.name = matrix.col, .image = **colImage});
    }
    mlir::FailureOr<math::ExprId> g =
        queries.answered(math::substitute(queries.formulas(), matrix.formula, renames, queries.dialect().getBudget()));
    MARBLE_CHECK_OK(g);
    body.push_back(*g);
    r += p;
    c += q;
  }
  mlir::FailureOr<math::ExprId> product = build.product(body);
  mlir::FailureOr<math::ExprId> bound =
      mlir::failed(product)
          ? mlir::FailureOr<math::ExprId>()
          : queries.answered(math::abstract(queries.formulas(), *product, family.name, queries.dialect().getBudget()));
  MARBLE_CHECK_OK(bound);
  mlir::FailureOr<math::ExprId> sum =
      build.formula(math::Formula{.op = math::FormulaOp::sum,
                                  .args = {*bound},
                                  .shape = {family.shape.getSizes().begin(), family.shape.getSizes().end()}});
  MARBLE_CHECK_OK(sum);
  return build.comp(type, x, y, *sum);
}

} // namespace

Matrix entry_comprehension(const Index &selector, const Matrix &factors) {
  return deferred_matrix(writeFamilyEntry, FrameworkAccess::expression(selector), FrameworkAccess::expression(factors));
}
namespace {

std::string_view coordinateName(Axis axis) { return axis == row ? "i" : "j"; }

Scope *rangeScope(const Range &range) {
  // A matched Unit range has a scope even though it contributes no extents.
  if (const auto subject = range.indexExpression(); subject && subject->scope) {
    return subject->scope;
  }
  const auto extents = range.values();
  if (!extents)
    return nullptr;
  for (const auto &size : *extents) {
    if (auto *scope = scopeOf(FrameworkAccess::expression(size))) {
      return scope;
    }
  }
  return nullptr;
}

ShapeType writtenShape(Scope &scope, const Range &range) {
  if (const auto subject = range.indexExpression(); subject && subject->matched().index) {
    return subject->matched().index->shape;
  }
  const auto extents = range.values();
  if (!extents)
    return {};
  llvm::SmallVector<math::ExprId> values;
  for (const auto &size : *extents) {
    const auto written = valueOf(scope, size);
    if (!written) {
      return {};
    }
    values.push_back(*written);
  }
  return Build(scope.queries).shape(values);
}

bool hasUnselectedParts(const Formula &entry) {
  llvm::SmallVector<ExpressionRef> pending{FrameworkAccess::expression(entry)};
  llvm::SmallDenseSet<const Expression *, 8> seen;
  while (!pending.empty()) {
    const auto part = pending.pop_back_val();
    if (!seen.insert(part.get()).second)
      continue;
    if (part->separate)
      return true;
    // Iteration here selects its own parts when it writes the entry.
    if (part->form != Form::eachSum && part->form != Form::eachProduct && part->form != Form::repeatedFormula)
      llvm::append_range(pending, part->operands);
  }
  return false;
}

mlir::FailureOr<TermId> writeShapedEntry(Build &build, Scope &scope, const Formula &entry, const Range &rows,
                                         const Range &columns) {
  const auto written = valueOf(scope, entry);
  const auto rowShape = writtenShape(scope, rows);
  const auto columnShape = writtenShape(scope, columns);
  if (!written || !rowShape || !columnShape)
    return mlir::failure();
  return build.comp(build.type(rowShape, columnShape), std::string(coordinateName(row)),
                    std::string(coordinateName(column)), *written);
}

} // namespace

Formula coordinate(const Range &range, Axis axis, std::size_t component) {
  auto *scope = rangeScope(range);
  if (!scope) {
    scope = FrameworkAccess::currentScope();
  }
  const auto extents = range.values();
  if (!scope || !extents || component >= extents->size() || axis == any_index) {
    return {};
  }
  const auto written =
      scope->answer(Build(scope->queries).variableAxis(std::string(coordinateName(axis)), component, extents->size()));
  if (!written) {
    return {};
  }
  const auto value = readFormula(*scope, *written);
  const auto lower = range.lower_bound();
  return lower ? *lower + value : value;
}

Matrix entry_comprehension(const Formula &entry, const Range &rows, const Range &columns) {
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  if (!scope) {
    scope = rangeScope(rows);
  }
  if (!scope) {
    scope = rangeScope(columns);
  }
  if (!scope) {
    return {};
  }
  if (!scope->formulaOrdinal && hasUnselectedParts(entry)) {
    return deferred_matrix(
        [scope, entry, rows, columns](Build &build) { return writeShapedEntry(build, *scope, entry, rows, columns); });
  }
  Build build(scope->queries);
  const auto matrix = scope->answer(writeShapedEntry(build, *scope, entry, rows, columns));
  return matrix ? readMatrix(*scope, *matrix) : Matrix{};
}

// The comprehension of `entry` on the given coordinates, a declared index or the row or the column each, written in
// `build`; failure where a coordinate has no value yet or the entry cannot be written.
static mlir::FailureOr<TermId> writeOnCoordinates(Build &build, Scope &scope, const Formula &entry,
                                                  ComprehensionCoordinates rows, ComprehensionCoordinates columns) {
  const auto &term = build.terms().at(scope.term);
  const auto coordinate = [&](ComprehensionCoordinates coordinates) -> std::optional<IndexBinding> {
    if (coordinates.index) {
      const auto own = coordinates.index->value();
      if (!own.empty()) {
        return FrameworkAccess::expression(*coordinates.index)->index;
      }
      return std::nullopt;
    }
    return coordinates.side == row ? IndexBinding{.name = term.row, .shape = term.type.getRows()}
                                   : IndexBinding{.name = term.col, .shape = term.type.getCols()};
  };
  const auto rowBinding = coordinate(rows);
  const auto columnBinding = coordinate(columns);
  if (!rowBinding || !columnBinding || rowBinding->name == columnBinding->name) {
    return mlir::failure();
  }
  const auto value = valueOf(scope, entry);
  if (!value) {
    return mlir::failure();
  }

  llvm::SmallVector<math::Substitution, 2> images;
  for (const auto &[slot, target] : {std::pair(&*rowBinding, std::string(coordinateName(row))),
                                     std::pair(&*columnBinding, std::string(coordinateName(column)))}) {
    if (slot->name != target) {
      const auto variable = scope.answer(build.variable(target));
      if (!variable) {
        return mlir::failure();
      }
      images.push_back({.name = slot->name, .image = *variable});
    }
  }
  const auto body = images.empty()
                        ? value
                        : scope.answer(scope.queries.answered(math::substitute(scope.queries.formulas(), *value, images,
                                                                               scope.queries.dialect().getBudget())));
  if (!body) {
    return mlir::failure();
  }
  return build.comp(build.type(rowBinding->shape, columnBinding->shape), std::string(coordinateName(row)),
                    std::string(coordinateName(column)), *body);
}

Matrix entry_comprehension(const Formula &entry, ComprehensionCoordinates rows, ComprehensionCoordinates columns) {
  // A coordinate taken from a matched binder uses the matched comprehension's
  // names. A declared range supplies new coordinates, independent of that input.
  if ((rows.index && !FrameworkAccess::expression(*rows.index)->declaredRange) ||
      (columns.index && !FrameworkAccess::expression(*columns.index)->declaredRange)) {
    auto expression = FrameworkAccess::expression(entry_comprehension(entry));
    expression->rowIndex = rows.index ? FrameworkAccess::expression(*rows.index) : nullptr;
    expression->columnIndex = columns.index ? FrameworkAccess::expression(*columns.index) : nullptr;
    return Matrix(std::move(expression));
  }
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  if (!scope) {
    scope = FrameworkAccess::currentScope();
  }
  if (!scope) {
    return {};
  }
  // An entry that reads one term of a list at a time (under a sum over the list) is written once the term is chosen,
  // as on ranges above: written now, it would read the whole list.
  if (!scope->formulaOrdinal && hasUnselectedParts(entry)) {
    return deferred_matrix([scope, entry, rows, columns](Build &build) {
      return writeOnCoordinates(build, *scope, entry, rows, columns);
    });
  }
  Build build(scope->queries);
  const auto matrix = scope->answer(writeOnCoordinates(build, *scope, entry, rows, columns));
  return matrix ? readMatrix(*scope, *matrix) : Matrix{};
}

Matrix identity(const Range &range) {
  auto *scope = rangeScope(range);
  if (!scope) {
    return {};
  }
  const auto shape = writtenShape(*scope, range);
  const auto result = shape ? scope->answer(Build(scope->queries).identity(shape)) : std::nullopt;
  return result ? readMatrix(*scope, *result) : Matrix{};
}

} // namespace marble::normalize::declaration
