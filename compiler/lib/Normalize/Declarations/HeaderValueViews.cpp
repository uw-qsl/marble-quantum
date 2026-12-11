#include "Normalize/Declarations/HeaderReadingSupport.h"

#include "Support/PowerOfTwo.h"
#include "marble/math/Canonical.h"
#include "marble/math/ExactExpr.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace marble::normalize::declaration::header_reading {

Each<Formula> diagonalWeightFactors(const Formula &entry) {
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  const auto value = scope ? valueOf(*scope, entry) : std::nullopt;
  llvm::SmallVector<Formula> factors;
  if (value) {
    auto term = scope->entry();
    term.formula = *value;
    if (const auto weight = scope->answer(scope->queries.diagonalWeight(term, scope->env)); weight && *weight) {
      for (const auto factor : **weight) {
        factors.push_back(readFormula(*scope, factor));
      }
    }
  }
  return Each<Formula>(std::move(factors));
}

std::optional<Formula> powerOperand(const Formula &value, bool exponent) {
  auto *scope = scopeOf(FrameworkAccess::expression(value));
  const auto id = scope ? valueOf(*scope, value) : std::nullopt;
  if (!id) {
    return std::nullopt;
  }
  auto &formulas = scope->queries.formulas();
  const auto &power = math::node(formulas, *id);
  if (power.op != math::FormulaOp::pow) {
    return std::nullopt;
  }
  const auto part = exponent ? power.args.back() : power.args.front();
  if (!exponent || math::integral(formulas, part)) {
    return readFormula(*scope, part);
  }
  math::ExactExprs exact(scope->queries.context(), formulas);
  const auto rational = exact.rational(exact.scalar(part));
  if (!rational || !rational->is_integer()) {
    return std::nullopt;
  }
  return scope->answer(Build(scope->queries).integer(rational->numerator())).transform([&](math::ExprId integer) {
    return readFormula(*scope, integer);
  });
}

std::optional<Formula> baseTwoLogarithm(const Formula &value) {
  auto *scope = scopeOf(FrameworkAccess::expression(value));
  const auto id = scope ? valueOf(*scope, value) : std::nullopt;
  const auto exact = id ? scope->answer(scope->queries.canonicalIn(scope->entry(), scope->env, *id)) : std::nullopt;
  if (!exact) {
    return std::nullopt;
  }
  auto &queries = scope->queries;
  const auto exponent = compiler::exponentOfTwo(queries.context(), *exact);
  if (!exponent) {
    return std::nullopt;
  }
  const auto written = std::holds_alternative<math::Integer>(*exponent)
                           ? scope->answer(Build(queries).integer(std::get<math::Integer>(*exponent)))
                           : scope->answer(queries.answered(math::formula_of(queries.context(), queries.formulas(),
                                                                             std::get<math::PolyId>(*exponent),
                                                                             queries.dialect().getBudget())));
  return written.transform([&](math::ExprId part) { return readFormula(*scope, part); });
}

bool bitwiseAndXorOf(const Formula &value, Axis first, Axis second) {
  auto *scope = scopeOf(FrameworkAccess::expression(value));
  const auto id = scope ? valueOf(*scope, value) : std::nullopt;
  if (!id) {
    return false;
  }
  const auto &formulas = scope->queries.formulas();
  const auto &entry = scope->entry();
  const auto bitwise = [](math::FormulaOp op) {
    return op == math::FormulaOp::bit_and || op == math::FormulaOp::bit_xor;
  };
  if (!bitwise(math::node(formulas, *id).op)) {
    return false;
  }
  const auto name = [&](Axis axis) -> std::string_view { return axis == row ? entry.row : entry.col; };
  llvm::SmallDenseSet<std::uint32_t, 8> seen;
  llvm::SmallVector<math::ExprId, 8> pending{*id};
  while (!pending.empty()) {
    const auto part = pending.pop_back_val();
    if (!seen.insert(part.value()).second) {
      continue;
    }
    const auto &term = math::node(formulas, part);
    if (bitwise(term.op)) {
      llvm::append_range(pending, term.args);
    } else if (term.op != math::FormulaOp::variable || term.bound != 0 || !term.path.empty() ||
               (term.name != name(first) && term.name != name(second))) {
      return false;
    }
  }
  return true;
}

} // namespace marble::normalize::declaration::header_reading
