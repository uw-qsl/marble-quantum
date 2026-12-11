#include "Normalize/Declarations/Matching.h"

#include "Normalize/Driver.h"

namespace marble::normalize::declaration {
namespace {

std::optional<TermId> writtenMatrix(Scope &scope, const Matrix &matrix) {
  if (const auto &terms = FrameworkAccess::expression(matrix)->matrices; terms.size() == 1) {
    return terms.front();
  }
  Build build(scope.queries);
  return scope.answer(write(build, scope, matrix));
}

} // namespace

ShapeType MatrixShape::shape() const {
  const auto &expression = *FrameworkAccess::expression(*matrix);
  const auto operands = expression.boundMatrices();
  const auto &terms = expression.scope->queries.terms();
  return side == row ? terms.at(operands.front()).type.getRows() : terms.at(operands.back()).type.getCols();
}

MatrixShape rows_of(const Matrix &matrix) { return {.matrix = &matrix, .side = row}; }
MatrixShape columns_of(const Matrix &matrix) { return {.matrix = &matrix, .side = column}; }

namespace {

bool isParameterFree(Scope &scope, const Matrix &matrix) {
  const auto &expression = *FrameworkAccess::expression(matrix);
  if (expression.form == Form::matrixSum && expression.matrices.empty()) {
    return scope.queries.parameterFree(scope.entry().type);
  }
  if (!expression.matrices.empty()) {
    return llvm::all_of(expression.matrices,
                        [&](TermId term) { return scope.queries.parameterFree(scope.queries.terms().at(term).type); });
  }
  const auto value = writtenMatrix(scope, matrix);
  return value && scope.queries.parameterFree(scope.queries.terms().at(*value).type);
}

} // namespace

FormulaCondition parameter_free() {
  return FormulaCondition([] {
    auto *scope = FrameworkAccess::currentScope();
    return scope && scope->conditionMatrix && isParameterFree(*scope, Matrix(scope->conditionMatrix));
  });
}

FormulaCondition parameter_free(const Matrix &matrix) {
  return FormulaCondition([&matrix] {
    auto *scope = scopeOf(FrameworkAccess::expression(matrix));
    return scope && isParameterFree(*scope, matrix);
  });
}

FormulaCondition parameter_free(MatrixShape rows, MatrixShape columns) {
  return FormulaCondition([rows, columns] {
    auto *scope = scopeOf(FrameworkAccess::expression(*rows.matrix));
    return scope && columns.matrix == rows.matrix && isParameterFree(*scope, *rows.matrix);
  });
}

Matrix as_value(const Matrix &matrix) {
  auto *scope = scopeOf(FrameworkAccess::expression(matrix));
  if (!scope) {
    scope = FrameworkAccess::currentScope(); // A deferred matrix can acquire its scope when the right side is written.
  }
  const auto term = scope ? writtenMatrix(*scope, matrix) : std::nullopt;
  if (!term) {
    return matrix;
  }
  auto materialized = readMatrix(*scope, *term);
  FrameworkAccess::expression(materialized)->written = true;
  return materialized;
}

template <> void Each<Matrix>::initializeMatrixParts(llvm::SmallVector<Matrix> values) {
  const auto &expression = FrameworkAccess::expression(*this);
  expression->separate = true;
  auto *scope = values.empty() ? FrameworkAccess::currentScope() : scopeOf(FrameworkAccess::expression(values.front()));
  if (scope) {
    scope->attach(expression);
    for (auto &part : values) {
      llvm::append_range(expression->matrices, FrameworkAccess::expression(part)->boundMatrices());
      expression->matrixParts.push_back(std::move(part));
    }
  }
}

namespace {

struct KroneckerNeighbors {
  std::optional<Matrix> before;
  std::optional<Matrix> after;
};

llvm::SmallVector<KroneckerNeighbors> kronecker_identity_neighbors(const Each<Matrix> &factors) {
  const auto identities = llvm::map_to_vector(factors, [](const Matrix &factor) { return is_identity(factor); });
  llvm::SmallVector<KroneckerNeighbors> neighbors(factors.size());
  Matrix prefix;
  for (std::size_t position = 0; position + 1 < factors.size(); ++position) {
    const Matrix &factor = factors[position];
    const Matrix columns = identities[position] ? factor : identity(columns_of(factor));
    prefix = as_value(position == 0 ? columns : kron(prefix, columns));
    neighbors[position + 1].before = prefix;
  }
  Matrix suffix;
  for (std::size_t position = factors.size(); position > 1; --position) {
    const Matrix &factor = factors[position - 1];
    const Matrix rows = identities[position - 1] ? factor : identity(rows_of(factor));
    suffix = as_value(position == factors.size() ? rows : kron(rows, suffix));
    neighbors[position - 2].after = suffix;
  }
  return neighbors;
}

} // namespace

bool bindKroneckerSides(const Each<Matrix> &factors, const Expression &pattern) {
  if (pattern.form != Form::matrixJoin || pattern.matrixOperation != Kind::kron || pattern.operands.size() != 3) {
    return false;
  }
  const auto &before = pattern.operands.front();
  const auto &selected = pattern.operands[1];
  const auto &after = pattern.operands.back();
  auto *scope = FrameworkAccess::expression(factors)->scope;
  if (!scope || selected->boundMatrices().empty() || before->form != Form::matrix || after->form != Form::matrix) {
    return false;
  }
  const auto neighbors = kronecker_identity_neighbors(factors);
  scope->attach(before);
  scope->attach(after);
  selected->pairedParts = selected->separate;
  for (std::size_t index = 0; index < selected->boundMatrices().size(); ++index) {
    const auto position =
        selected->separate ? FrameworkAccess::expression(selected->matrixParts[index])->position : selected->position;
    if (!position || *position >= neighbors.size()) {
      return false;
    }
    const auto &around = neighbors[*position];
    before->boundaryIdentities.push_back(around.before ? writtenMatrix(*scope, *around.before) : std::nullopt);
    after->boundaryIdentities.push_back(around.after ? writtenMatrix(*scope, *around.after) : std::nullopt);
  }
  return !scope->failed;
}

Matrix identity(MatrixShape shape) {
  const auto &expression = *FrameworkAccess::expression(*shape.matrix);
  auto *scope = expression.scope;
  if (!scope) {
    return {};
  }
  if (!expression.boundaryIdentities.empty()) {
    auto result = std::make_shared<Expression>(Expression{.form = Form::matrix,
                                                          .pairedParts = expression.boundaryIdentities.size() > 1,
                                                          .boundaryIdentities = expression.boundaryIdentities});
    scope->attach(result);
    return Matrix(std::move(result));
  }
  const auto term = scope->answer(Build(scope->queries).identity(shape.shape()));
  return term ? readMatrix(*scope, *term) : Matrix{};
}

Matrix reduced(const Matrix &matrix) {
  auto *scope = scopeOf(FrameworkAccess::expression(matrix));
  if (!scope) {
    return matrix;
  }
  const auto term = writtenMatrix(*scope, matrix);
  if (!term) {
    return {};
  }
  const auto &lexical = FrameworkAccess::expression(matrix)->environment;
  const auto &env = lexical ? *lexical : scope->env;
  const auto normal = [&] {
    if (scope->reduce) {
      return scope->reduce(*term, env);
    }
    Build build(scope->queries);
    Driver driver(build, {});
    return driver.normal(*term, env, ReductionOf::alternative);
  };
  const auto result = scope->answer(normal());
  if (!result) {
    return {};
  }
  Matrix value = readMatrix(*scope, *result);
  FrameworkAccess::expression(value)->environment = lexical;
  return value;
}

Matrix as_written(const Matrix &matrix) {
  const auto &expression = *FrameworkAccess::expression(matrix);
  if (expression.form != Form::scale) {
    return as_value(matrix);
  }
  return written_scale(Formula(expression.operands.front()), Matrix(expression.operands.back()));
}

Matrix product(const Each<Matrix> &operands) { return product(llvm::ArrayRef(operands.begin(), operands.end())); }

Matrix written_scale(const Formula &factor, const Matrix &matrix) {
  auto *scope = scopeOf(FrameworkAccess::expression(matrix));
  if (!scope) {
    return {};
  }
  const auto scale = valueOf(*scope, factor);
  const auto term = writtenMatrix(*scope, matrix);
  if (!scale || !term) {
    return {};
  }
  const auto scaled = scope->answer(Build(scope->queries).scale(*scale, *term));
  return scaled ? readMatrix(*scope, *scaled) : Matrix{};
}

} // namespace marble::normalize::declaration
