#include "Normalize/Declarations/HeaderReadingSupport.h"

#include "marble/Support/Check.h"
#include "marble/math/Rewrite.h"
#include "marble/math/Views.h"
#include "llvm/ADT/DenseSet.h"

namespace marble::normalize {
mlir::FailureOr<bool> strictMapTo(Queries &queries, const Term &comp, const Env &env, bool outputIsColumns);
} // namespace marble::normalize

namespace marble::normalize::declaration {
namespace {

llvm::SmallVector<Formula> readParts(Scope &scope, llvm::ArrayRef<math::ExprId> values) {
  llvm::SmallVector<Formula> result;
  result.reserve(values.size());
  for (const auto value : values) {
    result.push_back(readFormula(scope, value));
  }
  return result;
}

Formula productConstant(llvm::ArrayRef<Formula> factors, const Formula &zero) {
  llvm::SmallVector<Formula> constants;
  for (const Formula &factor : factors) {
    auto terms = summands_of(factor);
    llvm::erase_if(terms, [](const Formula &summand) { return reads(summand, row) || reads(summand, column); });
    if (terms.empty()) {
      return zero;
    }
    constants.push_back(sum(terms));
  }
  return as_value(product(constants));
}

// Whether the formula's value is 0 in the scope (Queries::valueIsZero).
bool valueIsZero(const Formula &formula) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  if (!value) {
    return false;
  }
  const auto &term = scope->queries.terms().at(scope->term);
  return scope->answer(scope->queries.valueIsZero(term, scope->env, *value)).value_or(false);
}

// The closed group with `more` added, written `zero` where its value is 0. A one-sided product's constant is separated
// from it, and the rest reads the constant's negation: (x + 1) * (x + 2) is 2 and (x + 1) * (x + 2) + -2. Cut again,
// the constant and its negation cancel whatever their spellings (2 + -2, or a unit pruned from one of them); a zero
// group left as it reads would be a piece of its own, and the rest, the whole factor, would hold the factor it
// replaces.
Formula closedGroupWith(const Formula &closed, const Formula &more, const Formula &zero) {
  const Formula sum = as_value(closed + more);
  return valueIsZero(sum) ? zero : sum;
}

} // namespace

Formula readFormula(Scope &scope, math::ExprId value) {
  auto expression = std::make_shared<Expression>(
      Expression{.form = Form::writtenFormula, .formulas = {{.value = value, .position = 0}}});
  scope.attach(expression);
  return Formula(std::move(expression));
}

std::optional<math::ExprId> valueOf(Scope &scope, const Formula &formula, bool *missingRange) {
  const auto &expression = FrameworkAccess::expression(formula);
  const auto values = expression->boundFormulas();
  if (expression->separate && scope.formulaOrdinal && *scope.formulaOrdinal < values.size()) {
    return values[*scope.formulaOrdinal].value;
  }
  if (values.size() == 1) {
    return values.front().value;
  }
  Build build(scope.queries);
  bool missing = false;
  const auto written = write(build, formula, Written::asMatched, &missing);
  if (missingRange != nullptr)
    *missingRange = missing;
  if (missing && (missingRange != nullptr || scope.undecidedConstructionReason))
    return std::nullopt;
  return scope.answer(written);
}

llvm::SmallVector<Formula> factors_of(const Formula &formula, bool solveEquations) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  if (!scope) {
    return {};
  }
  const auto &held = *FrameworkAccess::expression(formula);
  if (held.diagonal) {
    llvm::SmallVector<Formula> parts;
    for (const auto &part : held.boundFormulas()) {
      parts.push_back(readFormula(*scope, part.value));
    }
    return parts;
  }
  const auto value = valueOf(*scope, formula);
  if (!value) {
    return {};
  }
  const auto &term = scope->queries.terms().at(scope->term);
  const auto factors = scope->answer(scope->queries.factors(term, scope->env, *value, solveEquations));
  return factors ? readParts(*scope, *factors) : llvm::SmallVector<Formula>{};
}

llvm::SmallVector<Formula> summands_of(const Formula &formula, SummandView view) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  if (!value) {
    return {};
  }
  if (view == SummandView::distributed) {
    const auto parts = scope->answer(scope->queries.distributedSummands(*value));
    return parts ? readParts(*scope, *parts) : llvm::SmallVector<Formula>{};
  }
  const auto *parts = scope->summands(*value);
  return parts ? readParts(*scope, *parts) : llvm::SmallVector<Formula>{};
}

template <> void Each<Formula>::initializeFormulaParts(llvm::SmallVector<Formula> values) {
  const auto &expression = FrameworkAccess::expression(*this);
  expression->separate = true;
  auto *scope = values.empty() ? FrameworkAccess::currentScope() : scopeOf(FrameworkAccess::expression(values.front()));
  if (!scope) {
    return;
  }
  scope->attach(expression);
  for (auto &part : values) {
    const auto value = valueOf(*scope, part);
    if (!value) {
      break;
    }
    const auto position = expression->formulas.size();
    expression->formulas.push_back({.value = *value, .position = position});
    auto &selected = *FrameworkAccess::expression(part);
    if (!selected.position) {
      selected.position = position;
    }
    expression->formulaParts.push_back(std::move(part));
  }
}

Formula sum(const Each<Formula> &parts) {
  return parts.size() == 0 ? sum_over(parts, parts) : sum(llvm::ArrayRef(parts.begin(), parts.end()));
}
Formula product(const Each<Formula> &parts) { return product(llvm::ArrayRef(parts.begin(), parts.end())); }

bool contains(const Each<Formula> &parts, const Formula &value) {
  return std::ranges::find(parts, value) != parts.end();
}

FormulaCondition matches(const Each<Formula> &parts, const Formula &pattern) {
  return readEach(parts, [pattern](const Formula &part) { return matches(part, pattern); });
}

Each<Formula> factors_of(const Each<Formula> &parts) {
  llvm::SmallVector<Formula> factors;
  for (const auto &part : parts) {
    llvm::append_range(factors, factors_of(part));
  }
  return Each<Formula>(std::move(factors));
}

Each<Formula> summands_of(const Each<Formula> &parts) {
  llvm::SmallVector<Formula> summands;
  for (const auto &part : parts) {
    llvm::append_range(summands, summands_of(part));
  }
  return Each<Formula>(std::move(summands));
}

Each<Formula> summands_of(const Formula &subject, const Formula &pattern) {
  auto parts = summands_of(subject, SummandView::distributed);
  const auto &wanted = *FrameworkAccess::expression(pattern);
  if (wanted.form == Form::formula && wanted.category == FormulaCategory::any && wanted.operands.empty() &&
      wanted.readings.empty() && wanted.conditions.empty() && wanted.boundFormulas().empty()) {
    return Each<Formula>(std::move(parts));
  }
  llvm::SmallVector<Formula> selected;
  for (auto &part : parts) {
    if (can_be_written_as(part, pattern)) {
      selected.push_back(std::move(part));
    }
  }
  return Each<Formula>(std::move(selected));
}

FormulaGroups groups_of_axes_sharing_a_term(const Formula &subject, const Each<Formula> &parts) {
  auto *scope = scopeOf(FrameworkAccess::expression(subject));
  if (!scope || parts.size() == 0) {
    return {};
  }
  const auto selected = valueOf(*scope, sum(parts));
  if (!selected) {
    return {};
  }
  const auto groups = scope->answer(scope->queries.components(scope->entry(), scope->env, *selected, false, false));
  FormulaGroups result;
  if (groups) {
    Build build(scope->queries);
    for (const auto &group : *groups) {
      if (const auto value = scope->answer(build.sum(group))) {
        result.sums.push_back(readFormula(*scope, *value));
      }
    }
  }
  return result;
}

Each<Formula> multipliedOut(Scope &scope, llvm::ArrayRef<math::ExprId> sums) {
  llvm::SmallVector<std::vector<math::ExprId>, 4> summands;
  for (const math::ExprId sum : sums) {
    auto found = scope.answer(scope.queries.summands(sum));
    if (!found || found->empty()) {
      return Each<Formula>(llvm::SmallVector<Formula>{});
    }
    summands.push_back(*std::move(found));
  }
  llvm::SmallVector<Formula> products;
  if (summands.empty()) {
    return Each<Formula>(std::move(products));
  }
  Build build(scope.queries);
  llvm::SmallVector<std::size_t, 4> choice(summands.size(), 0);
  llvm::SmallVector<math::ExprId, 4> factors(summands.size());
  while (true) {
    for (std::size_t sum = 0; sum < summands.size(); ++sum) {
      factors[sum] = summands[sum][choice[sum]];
    }
    const auto product = scope.answer(build.product(factors));
    if (!product) {
      return Each<Formula>(llvm::SmallVector<Formula>{});
    }
    products.push_back(readFormula(scope, *product));
    // The next choice: the last sum's summand advances, and a sum past its last summand starts again.
    std::size_t advanced = summands.size();
    while (advanced > 0 && ++choice[advanced - 1] == summands[advanced - 1].size()) {
      choice[advanced - 1] = 0;
      --advanced;
    }
    if (advanced == 0) {
      break;
    }
  }
  return Each<Formula>(std::move(products));
}

FormulaGroups groups_of_axes_sharing_a_term(const Each<Formula> &parts) {
  return groups_of_axes_sharing_a_term(parts, parts);
}

Each<Formula> summands_of(const Formula &, FormulaGroups groups) { return Each<Formula>(std::move(groups.sums)); }

namespace {

std::size_t coordinateMask(const Formula &formula) {
  return static_cast<std::size_t>(reads(formula, row)) | (static_cast<std::size_t>(reads(formula, column)) << 1U);
}

std::optional<llvm::SmallVector<Formula>>
accumulate_one_sided_summand(const Formula &summand, std::array<Formula, 4> &parts, const Formula &zero) {
  const bool readsRow = reads(summand, row);
  const bool readsColumn = reads(summand, column);
  if (!readsRow && !readsColumn) {
    parts.front() = closedGroupWith(parts.front(), summand, zero);
    return std::nullopt;
  }
  auto factors = factors_of(summand, false);
  if ((readsRow && readsColumn) || factors.size() <= 1) {
    return std::move(factors);
  }
  // The constant summands of the factors give the product's constant part.
  // Subtract it from the original product to keep the varying part factored.
  const Formula constant = productConstant(factors, zero);
  parts.front() = closedGroupWith(parts.front(), constant, zero);
  auto &varying = parts[readsRow ? 1 : 2];
  varying = as_value(varying + (!matches(constant, 0) ? summand + -constant : summand));
  return std::nullopt;
}

std::array<Formula, 4> byCoordinates(const Formula &exponent) {
  const Formula zero = literal_in(exponent, 0);
  const Formula one = literal_in(exponent, 1);
  std::array<Formula, 4> parts{zero, zero, zero, zero};
  for (const Formula &summand : summands_of(exponent)) {
    const auto factors = accumulate_one_sided_summand(summand, parts, zero);
    if (!factors)
      continue;
    std::array<Formula, 4> product{one, zero, zero, zero};
    for (const Formula &factor : *factors) {
      std::array<Formula, 4> ofFactor{zero, zero, zero, zero};
      for (const Formula &s : summands_of(factor))
        ofFactor[coordinateMask(s)] += s;
      std::array<Formula, 4> next{zero, zero, zero, zero};
      // Empty groups contribute nothing. A scalar zero would carry its sort
      // into the other groups and could make a separated part look mixed.
      for (std::size_t a = 0; a < 4; ++a) {
        if (matches(product[a], 0))
          continue;
        for (std::size_t b = 0; b < 4; ++b)
          if (!matches(ofFactor[b], 0))
            next[a | b] += product[a] * ofFactor[b];
      }
      for (Formula &part : next)
        part = as_value(part);
      product = next;
    }
    for (std::size_t a = 0; a < 4; ++a)
      parts[a] = as_value(parts[a] + product[a]);
  }
  return parts;
}

} // namespace

Each<Formula> header_reading::partsBySidesRead(const Formula &exponent) {
  const auto [closed, rowPart, columnPart, mixed] = as_value<byCoordinates>(exponent);
  const auto *scope = scopeOf(FrameworkAccess::expression(exponent));
  if (!scope) {
    return Each<Formula>();
  }
  const bool transposed = scope->orientation == SubjectOrientation::transposed;
  const Each<Formula> parts(
      llvm::SmallVector<Formula>{closed, transposed ? columnPart : rowPart, transposed ? rowPart : columnPart, mixed});
  return where(parts, !matches(0));
}

llvm::SmallVector<Formula> subformulas_of(const Formula &formula) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  if (!value) {
    return {};
  }
  llvm::SmallVector<Formula> result;
  llvm::SmallVector<math::ExprId> pending{*value};
  llvm::DenseSet<std::uint32_t> seen;
  while (!pending.empty()) {
    const auto part = pending.pop_back_val();
    if (seen.insert(part.value()).second) {
      result.push_back(readFormula(*scope, part));
      llvm::append_range(pending, math::node(scope->queries.formulas(), part).args);
    }
  }
  return result;
}

Each<Formula> operator-(const Each<Formula> &left, const Each<Formula> &right) {
  auto *scope = scopeOf(FrameworkAccess::expression(left));
  if (!scope) {
    return Each<Formula>();
  }
  llvm::SmallDenseMap<std::uint32_t, std::size_t, 8> remove;
  for (const auto &part : right) {
    if (const auto value = valueOf(*scope, part)) {
      ++remove[value->value()];
    }
  }
  llvm::SmallVector<Formula> remaining;
  for (const auto &part : left) {
    const auto value = valueOf(*scope, part);
    if (!value) {
      break;
    }
    const auto found = remove.find(value->value());
    if (found == remove.end() || found->second == 0) {
      remaining.push_back(part);
    } else {
      --found->second;
    }
  }
  return Each<Formula>(std::move(remaining));
}

Each<Formula> operator-(const Each<Formula> &parts, const Formula &part) {
  return parts - Each<Formula>(llvm::SmallVector<Formula>{part});
}

Each<Formula> substitute(const Each<Formula> &parts, const Formula &from, const Formula &replacement) {
  const auto &selected = FrameworkAccess::expression(from);
  auto position =
      std::ranges::find_if(parts, [&](const Formula &part) { return FrameworkAccess::expression(part) == selected; });
  if (position == parts.end()) {
    position = std::ranges::find_if(parts, [&](const Formula &part) { return same_as_written(part, from); });
  }
  llvm::SmallVector<Formula> result;
  for (auto part = parts.begin(); part != parts.end(); ++part) {
    result.push_back(part == position ? replacement : *part);
  }
  return Each<Formula>(std::move(result));
}

bool is_map(const Formula &entry, bool imagesMustReadInput) {
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  const auto value = scope ? valueOf(*scope, entry) : std::nullopt;
  if (!value) {
    return false;
  }
  auto subject = scope->entry();
  subject.formula = *value;
  if (!imagesMustReadInput) {
    return scope->answer(scope->queries.isMap(subject, scope->env)).value_or(false);
  }
  const auto toColumns = scope->answer(strictMapTo(scope->queries, subject, scope->env, true));
  if (!toColumns || *toColumns) {
    return toColumns.value_or(false);
  }
  return scope->answer(strictMapTo(scope->queries, subject, scope->env, false)).value_or(false);
}

bool is_diagonal(const Formula &entry) {
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  if (!scope || skipsRuleWait(scope->workReason, {})) {
    return false;
  }
  static const char question = 0;
  const auto read = [&]() -> mlir::FailureOr<llvm::Any> {
    const auto diagonal = scope->queries.isDiagonal(scope->entry(), scope->env);
    if (mlir::failed(diagonal)) {
      return mlir::failure();
    }
    return llvm::Any(*diagonal);
  };
  const auto *result = llvm::any_cast<bool>(scope->semanticReading(&question, read));
  return result && *result;
}

Formula as_value(const Formula &formula) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  return value ? readFormula(*scope, *value) : formula;
}

Formula exact_value(const Formula &formula) {
  return as_value(formula, [](const Formula &written) {
    auto *scope = scopeOf(FrameworkAccess::expression(written));
    const auto value = scope ? valueOf(*scope, written) : std::nullopt;
    if (!value) {
      return Formula{};
    }
    const auto &term = scope->queries.terms().at(scope->term);
    const auto canonical = scope->answer(scope->queries.asCanonical(term, scope->env, *value));
    return canonical ? readFormula(*scope, *canonical) : Formula{};
  });
}

namespace {

Formula readIntegralValue(const Formula &formula) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope && !formula.empty() ? valueOf(*scope, formula) : std::nullopt;
  if (!value) {
    return {};
  }
  const auto &term = scope->queries.terms().at(scope->term);
  const auto exact = scope->answer(scope->queries.canonicalIn(term, scope->env, *value));
  if (!exact) {
    return {};
  }
  const auto number = scope->queries.context().constant_value(*exact);
  if (!number || !number->is_integer()) {
    return {};
  }
  const auto written = scope->answer(Build(scope->queries).integer(number->numerator()));
  return written ? readFormula(*scope, *written) : Formula{};
}

} // namespace

Matched<Index>::Matched(const Formula &value) : Matched() {
  const auto integer = readIntegralValue(value);
  const auto &held = FrameworkAccess::expression(integer);
  if (held->scope) {
    const auto &expression = FrameworkAccess::expression(*this);
    held->scope->attach(expression);
    expression->formulas = held->formulas;
  }
}

Formula literal_in(const Formula &formula, std::int64_t number) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  if (!scope) {
    return number;
  }
  const auto value = scope->answer(Build(scope->queries).integer(number));
  return value ? readFormula(*scope, *value) : Formula{};
}

bool parameter_free(const Formula &entry) {
  auto *scope = scopeOf(FrameworkAccess::expression(entry));
  return scope && scope->queries.parameterFree(scope->queries.terms().at(scope->term).type);
}

bool parameter_free(Axis rows, Axis columns) {
  const auto *scope = FrameworkAccess::currentScope();
  return scope && rows == row && columns == column &&
         scope->queries.parameterFree(scope->queries.terms().at(scope->term).type);
}

Formula entry_formula() {
  auto *scope = FrameworkAccess::currentScope();
  if (!scope) {
    return {};
  }
  const auto &term = scope->queries.terms().at(scope->term);
  return term.kind == Kind::comp ? readFormula(*scope, term.formula) : Formula{};
}

bool is_bracket(const Formula &formula) {
  auto *scope = scopeOf(FrameworkAccess::expression(formula));
  const auto value = scope ? valueOf(*scope, formula) : std::nullopt;
  return value && math::is_bracket(math::node(scope->queries.formulas(), *value).op);
}

bool same_as_written(const Formula &left, const Formula &right) {
  auto *scope = scopeOf(FrameworkAccess::expression(left));
  if (!scope) {
    scope = scopeOf(FrameworkAccess::expression(right));
  }
  if (!scope) {
    return false;
  }
  const auto first = valueOf(*scope, left);
  const auto second = valueOf(*scope, right);
  return first && second && *first == *second;
}

} // namespace marble::normalize::declaration
