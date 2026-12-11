#include "Normalize/Declarations/IndexImages.h"
#include "Normalize/Declarations/RuleOrder.h"
#include "Normalize/Order.h"
#include "Normalize/ReductionRules.h"
#include "Normalize/RuleAdapter.h"
#include "RuleSubjects.h"
#include "RuleValues.h"
#include "Saturate/ExplorationDeclaration.h"
#include "Saturate/Rules/Merging.h"
#include "Saturate/Stencil.h"
#include "marble/Dialect/Marble/MarbleDialect.h"
#include "marble/Dialect/Marble/MarbleOps.h"
#include "marble/math/Canonical.h"
#include "marble/math/Rewrite.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"

#include <gtest/gtest.h>

#include <cmath>
#include <format>
#include <numeric>
#include <set>

namespace marble::normalize {
namespace {

struct FirstByName : declaration::Rule<"alpha"> {};
struct EarlierDependency : declaration::Rule<"zeta"> {};
struct WaitsForBoth : declaration::Rule<"beta"> {
  using waits_for = declaration::Or<EarlierDependency, FirstByName>;
};
static_assert(declaration::reductionPositions(RuleList<WaitsForBoth, EarlierDependency, FirstByName>{}) ==
              std::array<std::size_t, 3>{2, 1, 0});
static_assert(declaration::reductionPositions(RuleList<FirstByName, WaitsForBoth, EarlierDependency>{}) ==
              std::array<std::size_t, 3>{0, 2, 1});

static_assert(std::same_as<decltype(declaration::extendRuleList(RuleList<WaitsForBoth, EarlierDependency>{},
                                                                RuleList<EarlierDependency, FirstByName>{})),
                           RuleList<WaitsForBoth, EarlierDependency, FirstByName>>);

constexpr declaration::detail::WaitGraph<4> kCycleWithOneWaitingRule = {{
    {false, true, false, false},
    {true, false, false, false},
    {true, false, false, false},
    {false, false, false, false},
}};
static_assert(declaration::detail::sortRules(kCycleWithOneWaitingRule, {"alpha", "beta", "gamma", "delta"}).inCycle ==
              std::array{true, true, false, false});

// What `result` holds; where it holds nothing (the call that made it failed), a test failure and T{}, so that the test
// fails instead of crashing.
template <class T> T valueOrFail(std::optional<T> result) {
  if (!result.has_value()) {
    ADD_FAILURE() << "the call that makes this value failed";
    return T{};
  }
  return *std::move(result);
}

// A rule's redexes at `term`, its operands read as they stand (as apply_rule reads them); nullopt where it failed.
std::optional<std::vector<Redex>> redexesAt(const Rule &rule, Queries &queries, TermId term, const Env &env) {
  std::optional<Matched> found = rule.match(queries, term, env, Operands::readAsTheyStand);
  return !found.has_value() ? std::nullopt : std::optional(std::move(found->redexes));
}

// Its right side at `redex`; nullopt where it failed.
std::optional<TermId> rightSideAt(const Rule &rule, Build &build, const Redex &redex, const Env &env) {
  const std::optional<Built> built = rule.build(build, redex, env);
  return !built.has_value() ? std::nullopt : built->term;
}

std::optional<TermId> comprehension(Build &build, MatrixType type, std::string_view entry) {
  const std::optional<math::ExprId> body =
      build.queries().answered(math::parse_formula(build.queries().formulas(), entry));
  if (!body) {
    return std::nullopt;
  }
  return build.comp(type, "row", "column", *body);
}

using testing::exerciseDeclaredConditions;
using testing::generatedTerms;

std::optional<math::Rational> constantValue(const Build &build, math::ExprId expression) {
  auto &queries = build.queries();
  const std::optional<math::PolyId> poly =
      queries.answered(math::canonical(queries.context(), queries.formulas(), expression));
  if (!poly) {
    return std::nullopt;
  }
  return queries.answered(queries.context().evaluate(*poly, {}));
}

std::optional<llvm::SmallVector<std::size_t>> constantExtents(const Build &build, ShapeType shape) {
  llvm::SmallVector<std::size_t> extents;
  for (const auto extent : shape.getSizes()) {
    const auto number = constantValue(build, extent);
    const auto value = number && number->is_integer() ? number->numerator().as_int64_safe_to_add() : std::nullopt;
    if (!value || *value <= 0) {
      return std::nullopt;
    }
    extents.push_back(static_cast<std::size_t>(*value));
  }
  return extents;
}

std::size_t entryCount(llvm::ArrayRef<std::size_t> extents) {
  return std::accumulate(extents.begin(), extents.end(), std::size_t{1}, std::multiplies<>());
}

std::optional<std::vector<math::Rational>> evaluate(const Build &build, TermId root) {
  math::Context context;
  math::ExactExprs exact(context, build.queries().formulas());
  const auto matrix = testing::ruleValue(build.terms(), root, exact, {});
  if (!matrix) {
    return std::nullopt;
  }
  std::vector<math::Rational> values;
  for (const auto &row : *matrix) {
    for (const auto entry : row) {
      const auto value = exact.rational(entry);
      if (!value) {
        return std::nullopt;
      }
      values.push_back(*value);
    }
  }
  return values;
}

declaration::Matrix asMatrixPattern(const declaration::Matrix &pattern) { return pattern; }
declaration::Matrix asMatrixPattern(const declaration::Formula &pattern) {
  return declaration::entry_comprehension(pattern);
}

template <class RuleClass> std::vector<declaration::Matrix> declaredPatterns() {
  if constexpr (declaration::RuleHeader<RuleClass>) {
    std::vector<declaration::Matrix> patterns;
    declaration::HeaderRule<RuleClass>::forEachLeftSide(
        [&](const auto &left) { patterns.push_back(asMatrixPattern(left)); });
    return patterns;
  } else if constexpr (requires { typename RuleClass::cases; }) {
    return []<class... Alternatives>(declaration::Cases<Alternatives...>) {
      return std::vector<declaration::Matrix>{asMatrixPattern(Alternatives().lhs())...};
    }(typename RuleClass::cases{});
  } else {
    return {asMatrixPattern(RuleClass().lhs())};
  }
}

template <class RuleClass> void exercise(Build &build, MatrixType type) {
  // These rules use powers, bounded images, or several axes that the
  // single-entry generator below does not write. Exercise them with those inputs.
  if constexpr (!std::same_as<RuleClass, ExponentialSplit> && !std::same_as<RuleClass, IndexMapExtraction> &&
                !std::same_as<RuleClass, KroneckerSplit> && !std::same_as<RuleClass, ScaleExtraction>) {
    const auto &rule = ruleFor<RuleClass>;
    SCOPED_TRACE(rule.name);
    std::vector<TermId> generated;
    for (const auto &pattern : declaredPatterns<RuleClass>()) {
      exerciseDeclaredConditions(build, type, pattern);
      const auto terms = generatedTerms(build, type, pattern);
      ASSERT_TRUE(terms.has_value());
      llvm::append_range(generated, *terms);
    }
    std::size_t matched = 0;
    std::size_t declined = 0;
    std::optional<TermId> firstMatch;
    for (const TermId term : generated) {
      SCOPED_TRACE(text(build.terms(), term));
      const std::optional<std::vector<Redex>> found = redexesAt(rule, build.queries(), term, {});
      ASSERT_TRUE(found.has_value());
      if (found->empty()) {
        ++declined;
        continue;
      }
      ++matched;
      if (!firstMatch) {
        firstMatch = term;
      }
      math::Context context;
      math::ExactExprs exact(context, build.queries().formulas());
      for (const auto &redex : *found) {
        const std::optional<TermId> result = rightSideAt(rule, build, redex, {});
        ASSERT_TRUE(result.has_value());
        ASSERT_TRUE(testing::sameRuleValue(build.terms(), term, *result, exact, {}));
#ifndef NDEBUG
        Order order(build.queries());
        const std::optional<std::optional<bool>> decreases = order.decreases(term, *result, {});
        ASSERT_TRUE(decreases.has_value());
        EXPECT_EQ(*decreases, std::optional(true));
#endif
      }
    }
    EXPECT_GT(matched, 0U);
    EXPECT_GT(declined, 0U);
    if constexpr (!declaration::RuleHeader<RuleClass> && requires { RuleClass().lhs(); }) {
      const auto pattern = RuleClass().lhs();
      if (declaration::FrameworkAccess::expression(pattern)->form == declaration::Form::eachMatrix &&
          declaration::FrameworkAccess::expression(pattern)->matrixOperation == Kind::matmul) {
        bool compared = false;
        std::size_t previous = 0;
        ASSERT_TRUE(firstMatch.has_value());
        const auto &positive = build.terms().at(*firstMatch);
        for (const std::size_t repetitions : {32, 64, 128}) {
          llvm::SmallVector<TermId> factors;
          for (std::size_t count = 0; count < repetitions; ++count) {
            factors.append(positive.operands.begin(), positive.operands.end());
          }
          const auto candidate = *build.join(Kind::matmul, type, factors);
          const RuleClass filling;
          declaration::Scope scope{.queries = build.queries(), .term = candidate};
          ASSERT_TRUE(
              declaration::matches(scope, filling.lhs(), [&] { return declaration::detail::enabled(filling); }));
          EXPECT_FALSE(scope.failed);
          EXPECT_GT(scope.operandsRead, previous);
          if (previous != 0) {
            EXPECT_LE(scope.operandsRead, 3 * previous);
            compared = true;
          }
          previous = scope.operandsRead;
        }
        EXPECT_TRUE(compared);
      }
    }
  }
}

template <class... RuleClasses> void exerciseGroup(Build &build, MatrixType type, RuleList<RuleClasses...>) {
  (exercise<RuleClasses>(build, type), ...);
}

void exerciseConditions(Build &build, MatrixType type) {
  const auto input = comprehension(build, type, "3 * $row");
  ASSERT_TRUE(input.has_value());
  declaration::Scope scope{.queries = build.queries(), .term = *input};
  const declaration::Number coefficient;
  const declaration::Index coordinate;
  const auto pattern = declaration::entry_comprehension(coefficient * coordinate);
  ASSERT_TRUE(declaration::matches(scope, pattern, [] { return true; }));
  EXPECT_TRUE(proves(coefficient == 3));
  EXPECT_TRUE(proves(coordinate >= 0));
  EXPECT_EQ(proves(coordinate == 0).decide().truth, math::Tri::unknown);
  EXPECT_TRUE(does_not_read(coordinate, declaration::column));
  EXPECT_TRUE(proves(substitute(coordinate, declaration::row, 1) == 1));
  declaration::Scope sameTerm{.queries = build.queries(), .term = *input};
  const auto formula = build.terms().at(*input).formula;
  const auto readings = scope.reads(formula);
  ASSERT_TRUE(readings.has_value());
  const std::uint64_t asked = build.queries().questionsAskedOfMath();
  EXPECT_EQ(sameTerm.reads(formula), readings);
  EXPECT_EQ(build.queries().questionsAskedOfMath(), asked); // answered from the queries' memory, not asked again

  std::size_t matched = 0;
  const auto fill = [&]() -> Matches {
    ++matched;
    return std::vector<Redex>{};
  };
  const Rule tested{.name = "test declaration"};
  const Rule checkedVariant{.name = tested.name};
  EXPECT_TRUE(mlir::succeeded(declaration::savedMatch(scope, &tested, fill)));
  EXPECT_TRUE(mlir::succeeded(declaration::savedMatch(sameTerm, &tested, fill)));
  EXPECT_EQ(matched, 1U);
  declaration::Scope inspection{.queries = build.queries(), .term = *input, .inspect = true};
  EXPECT_TRUE(mlir::succeeded(declaration::savedMatch(inspection, &tested, fill)));
  EXPECT_EQ(matched, 2U);
  {
    const Queries::CheckScope advisory(build.queries(), math::ScopeKind::check, build.queries().checkSteps());
    declaration::Scope checked{.queries = build.queries(), .term = *input};
    EXPECT_TRUE(mlir::succeeded(declaration::savedMatch(checked, &tested, fill)));
    EXPECT_EQ(matched, 2U);
    EXPECT_TRUE(mlir::succeeded(declaration::savedMatch(checked, &checkedVariant, fill)));
    EXPECT_TRUE(mlir::succeeded(declaration::savedMatch(checked, &checkedVariant, fill)));
    EXPECT_EQ(matched, 3U);
  }
  EXPECT_TRUE(mlir::succeeded(declaration::savedMatch(scope, &checkedVariant, fill)));
  EXPECT_EQ(matched, 4U);
  EXPECT_FALSE(scope.failed);
}

template <declaration::FixedString Name, class... WaitingFor> struct AlwaysMatches : declaration::Rule<Name> {
  declaration::Formula entry;
  using waits_for = declaration::Or<WaitingFor...>;
  [[nodiscard]] auto lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] auto rhs() const { return entry_comprehension(entry); }
};
using Earlier = AlwaysMatches<"earlier">;
using Middle = AlwaysMatches<"middle", Earlier>;
using Later = AlwaysMatches<"later", Middle>;
struct FirstApplicableCase : declaration::Case {
  declaration::Number entry;
  [[nodiscard]] auto lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] auto rhs() const { return entry_comprehension(entry + 1); }
  [[nodiscard]] bool when() const { return proves(entry >= 2); }
};

struct NextApplicableCase : declaration::Case {
  declaration::Formula entry;
  [[nodiscard]] auto lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] auto rhs() const { return entry_comprehension(entry + 2); }
};

struct SelectsFirstCase : declaration::Rule<"selects first case"> {
  using cases = declaration::Cases<FirstApplicableCase, NextApplicableCase>;
};

struct SelectsEveryApplicableCase : declaration::Rule<"selects every applicable case"> {
  using cases = declaration::Any<declaration::Cases<FirstApplicableCase, NextApplicableCase>>;
};

void exerciseNestedWriting(Build &build, MatrixType type, std::size_t size) {
  using namespace declaration;
  for (const bool hasRows : {false, true}) {
    for (const bool hasColumns : {false, true}) {
      std::string input = "$row * $column + 3";
      if (hasRows) {
        input += " + $row + $row * $row";
      }
      if (hasColumns) {
        input += " + $column + $column * $column";
      }
      const auto matrix = comprehension(build, type, input);
      ASSERT_TRUE(matrix.has_value());
      Scope scope{.queries = build.queries(), .term = *matrix};
      const Each<Formula> rows{depends_on(row), !depends_on(column)};
      const Each<Formula> columns{depends_on(column), !depends_on(row)};
      const Constant constant;
      const Mask mixed;
      const Mask entry = rows + columns + constant + mixed;
      ASSERT_TRUE(matches(scope, entry_comprehension(entry), [] { return true; }));
      const auto cross = sum_over(rows, sum_over(columns, rows * columns));
      const auto right = constant * (entry_comprehension(cross) + entry_comprehension(mixed + 1));
      const std::optional<TermId> written = write(build, scope, right);
      ASSERT_TRUE(written.has_value());
      std::vector<math::Rational> expected;
      for (std::size_t row = 0; row < size; ++row) {
        for (std::size_t column = 0; column < size; ++column) {
          const auto rowTerms = hasRows ? row + row * row : 0;
          const auto columnTerms = hasColumns ? column + column * column : 0;
          expected.emplace_back(static_cast<std::int64_t>(3 * (rowTerms * columnTerms + row * column + 1)));
        }
      }
      EXPECT_EQ(evaluate(build, *written), expected);
    }
  }

  EXPECT_EQ(declaredPatterns<SelectsFirstCase>().size(), 2U);
  for (const auto &[entry, expected] : std::array{std::pair{"1", 3}, std::pair{"3", 4}}) {
    const auto term = comprehension(build, type, entry);
    ASSERT_TRUE(term.has_value());
    const auto &rule = ruleFor<SelectsFirstCase>;
    const std::optional<std::vector<Redex>> matches = redexesAt(rule, build.queries(), *term, {});
    ASSERT_TRUE(matches.has_value());
    ASSERT_EQ(matches->size(), 1U);
    const std::optional<TermId> made = rightSideAt(rule, build, matches->front(), {});
    ASSERT_TRUE(made.has_value());
    EXPECT_EQ(evaluate(build, *made), std::vector(size * size, math::Rational(expected)));
  }

  for (const auto &[entry, expected] : {std::pair{"1", std::vector{3}}, std::pair{"3", std::vector{4, 5}}}) {
    const auto term = comprehension(build, type, entry);
    ASSERT_TRUE(term);
    const auto &rule = ruleFor<SelectsEveryApplicableCase>;
    const std::optional<std::vector<Redex>> matches = redexesAt(rule, build.queries(), *term, {});
    ASSERT_TRUE(matches);
    ASSERT_EQ(matches->size(), expected.size());
    for (const auto &[redex, value] : llvm::zip_equal(*matches, expected)) {
      const std::optional<TermId> made = rightSideAt(rule, build, redex, {});
      ASSERT_TRUE(made);
      EXPECT_EQ(evaluate(build, *made), std::vector(size * size, math::Rational(value)));
    }
  }

  // An equality pattern reads either orientation. The writer keeps its compound
  // expressions grouped as individual arguments of an operation.
  for (const auto source : {"[4 == $row xor $column]", "[$row xor $column == 4]"}) {
    const auto term = comprehension(build, type, source);
    ASSERT_TRUE(term);
    Scope scope{.queries = build.queries(), .term = *term};
    const Formula entry;
    const Formula left;
    const Formula right;
    const auto pattern = written(entry_comprehension(entry));
    EXPECT_TRUE(declaration::FrameworkAccess::expression(pattern)->written);
    ASSERT_TRUE(matches(scope, pattern, [] { return true; }));
    ASSERT_TRUE(matches(entry, bracket((left ^ right) == 4)));
    const std::optional<TermId> result = write(build, scope, entry_comprehension(power(left + right, 2)));
    ASSERT_TRUE(result);
    std::vector<math::Rational> values;
    for (std::size_t r = 0; r < size; ++r) {
      for (std::size_t c = 0; c < size; ++c) {
        values.emplace_back(static_cast<std::int64_t>((r + c) * (r + c)));
      }
    }
    EXPECT_EQ(evaluate(build, *result), values);
  }

  const auto identity = comprehension(build, type, "[$row == $column]");
  const auto upper = comprehension(build, type, "[$row <= $column]");
  ASSERT_TRUE(identity.has_value() && upper.has_value());
  const TermId matrix = *build.join(Kind::matmul, type, {*identity, *upper, *identity});
  Scope scope{.queries = build.queries(), .term = matrix};
  const Each<Matrix> factors;
  const auto pattern = product_over(factors, factors);
  ASSERT_TRUE(matches(scope, pattern, [] { return true; }));
  const std::optional<TermId> written = write(build, scope, product_over(factors, 2 * factors));
  ASSERT_TRUE(written.has_value());
  std::vector<math::Rational> expected;
  for (std::size_t row = 0; row < size; ++row) {
    for (std::size_t column = 0; column < size; ++column) {
      expected.emplace_back(row <= column ? 8 : 0);
    }
  }
  EXPECT_EQ(evaluate(build, *written), expected);
}

struct GathersSharedScale : declaration::Rule<"gathers shared scale"> {
  declaration::Formula coefficient{!matches(coefficient, 1)};
  declaration::Each<declaration::Matrix> parts;
  declaration::Matrix others;

  [[nodiscard]] auto lhs() const { return declaration::Each(sum_over(parts, coefficient * parts)) + others; }
  [[nodiscard]] auto rhs() const { return declaration::Each(coefficient * sum_over(parts, parts)) + others; }
};

// A concrete scale in a pattern (2 * body) matches only that scale: it is a literal, never a wildcard bound to whatever
// scale the term has (the batch C merge's matcher fix, MatchingMatrices.cpp).
void exerciseConcreteScale(Build &build, MatrixType type) {
  const auto matrix = comprehension(build, type, "[$row <= $column]");
  ASSERT_TRUE(matrix.has_value());
  for (const int coefficient : {-2, 2, 3}) {
    const std::optional<math::ExprId> scalar = build.integer(coefficient);
    ASSERT_TRUE(scalar.has_value());
    const std::optional<TermId> scaled = build.scale(*scalar, *matrix);
    ASSERT_TRUE(scaled.has_value());
    declaration::Scope scope{.queries = build.queries(), .term = *scaled};
    const declaration::Matrix body;
    EXPECT_EQ(declaration::matches(scope, 2 * body, [] { return true; }), coefficient == 2) << coefficient;
    EXPECT_FALSE(scope.failed);
  }
}

void exerciseUnmatchedSummands(Build &build, MatrixType type) {
  const auto a = comprehension(build, type, "$row + $column + 1");
  const auto b = comprehension(build, type, "[$row == $column]");
  const auto c = comprehension(build, type, "[$row <= $column]");
  const auto d = comprehension(build, type, "3");
  const std::optional<math::ExprId> two = build.integer(2);
  ASSERT_TRUE(a.has_value() && b.has_value() && c.has_value() && d.has_value() && two.has_value());
  llvm::SmallVector<TermId> summands{valueOrFail(build.scale(*two, *a)), valueOrFail(build.scale(*two, *b))};
  for (const auto other : {*c, *d, *a}) {
    summands.push_back(other);
    const auto left = valueOrFail(build.join(Kind::add, type, summands));
    const std::optional<std::vector<Redex>> matched = redexesAt(ruleFor<GathersSharedScale>, build.queries(), left, {});
    ASSERT_TRUE(matched.has_value());
    ASSERT_EQ(matched->size(), 1U);
    const std::optional<TermId> right = rightSideAt(ruleFor<GathersSharedScale>, build, matched->front(), {});
    ASSERT_TRUE(right.has_value());
    EXPECT_EQ(evaluate(build, left), evaluate(build, *right));
  }
}

// A placeholder that matched no part is its operation's identity wherever a right side writes it: the product of no
// factors is 1 and the sum of no summands 0, alone, inside another operation or under a negation; spliced into its own
// operation it adds nothing. Each rule below writes its placeholder in those positions, and its right side is checked
// by exact evaluation against the left side on inputs giving the placeholder no part, one part and several.
struct WritesTheRestOfAProduct : declaration::Rule<"writes the rest of a product"> {
  declaration::Formula inside;
  declaration::Each<declaration::Formula> rest;
  [[nodiscard]] auto lhs() const { return entry_comprehension(bracket(inside) * rest); }
  [[nodiscard]] auto rhs() const {
    return entry_comprehension(rest) + entry_comprehension((bracket(inside) - declaration::Formula(1)) * rest);
  }
};
struct AddsTheRestOfAProduct : declaration::Rule<"adds the rest of a product"> {
  declaration::Formula inside;
  declaration::Each<declaration::Formula> rest;
  [[nodiscard]] auto lhs() const { return entry_comprehension(bracket(inside) * rest); }
  [[nodiscard]] auto rhs() const {
    return entry_comprehension(bracket(inside) * rest + rest) +
           declaration::Formula(-1) * entry_comprehension(-(-rest));
  }
};
struct WritesTheRestOfASum : declaration::Rule<"writes the rest of a sum"> {
  declaration::Formula inside;
  declaration::Formula first;
  declaration::Each<declaration::Formula> others;
  [[nodiscard]] auto lhs() const { return entry_comprehension(bracket(inside) + first + others); }
  [[nodiscard]] auto rhs() const { return entry_comprehension(bracket(inside) + first) + entry_comprehension(others); }
};
struct MultipliesTheRestOfASum : declaration::Rule<"multiplies the rest of a sum"> {
  declaration::Formula inside;
  declaration::Formula first;
  declaration::Each<declaration::Formula> others;
  [[nodiscard]] auto lhs() const { return entry_comprehension(bracket(inside) + first + others); }
  [[nodiscard]] auto rhs() const {
    return entry_comprehension(bracket(inside) + first + declaration::Formula(2) * others) +
           declaration::Formula(-1) * entry_comprehension(-(-others));
  }
};
struct ScalesTheRestOfAMatrixSum : declaration::Rule<"scales the rest of a matrix sum"> {
  declaration::Each<declaration::Formula> coefficient{does_not_read(declaration::any_index)};
  declaration::Matrix base;
  declaration::Matrix others;
  [[nodiscard]] auto lhs() const { return declaration::Each(sum_over(coefficient, coefficient * base)) + others; }
  [[nodiscard]] auto rhs() const {
    return declaration::Each(sum_over(coefficient, coefficient * base)) + declaration::Formula(2) * others +
           declaration::Formula(-1) * others;
  }
};
struct ScalesTheNeighboursOfAProduct : declaration::Rule<"scales the neighbours of a product"> {
  declaration::Matrix before;
  declaration::Each<declaration::Matrix> summand;
  declaration::Matrix sum = sum_over(summand, summand);
  declaration::Matrix after;
  [[nodiscard]] auto lhs() const { return before * declaration::First(sum) * after; }
  [[nodiscard]] auto rhs() const {
    return declaration::Formula(-1) * (before * sum * after) + (declaration::Formula(2) * before) * sum * after +
           declaration::Formula(-1) * (before * sum * (declaration::Formula(-1) * after)) +
           declaration::Formula(-1) * (before * sum * after);
  }
};
struct ScalesTheNeighboursOfAKron : declaration::Rule<"scales the neighbours of a kron"> {
  declaration::Matrix before;
  declaration::Each<declaration::Matrix> summand;
  declaration::Matrix sum = sum_over(summand, summand);
  declaration::Matrix after;
  [[nodiscard]] auto lhs() const { return kron(before, declaration::First(sum), after); }
  [[nodiscard]] auto rhs() const {
    return declaration::Formula(-1) * kron(before, sum, after) + kron(declaration::Formula(2) * before, sum, after) +
           declaration::Formula(-1) * kron(before, sum, declaration::Formula(-1) * after) +
           declaration::Formula(-1) * kron(before, sum, after);
  }
};

// Every redex of `rule` at `left` (at least one) writes a right side equal to `left` entry by entry.
void expectEveryRightSideEqualsTheLeft(const Rule &rule, Build &build, TermId left, std::string_view what) {
  SCOPED_TRACE(std::string(rule.name) + " at " + std::string(what));
  const std::optional<std::vector<Redex>> matched = redexesAt(rule, build.queries(), left, {});
  ASSERT_TRUE(matched.has_value());
  ASSERT_FALSE(matched->empty()) << "the rule does not match";
  const auto expected = evaluate(build, left);
  ASSERT_TRUE(expected.has_value());
  for (const Redex &redex : *matched) {
    const std::optional<TermId> right = rightSideAt(rule, build, redex, {});
    ASSERT_TRUE(right.has_value());
    ASSERT_EQ(build.terms().at(*right).type, build.terms().at(left).type);
    EXPECT_EQ(evaluate(build, *right), expected) << text(build.terms(), *right);
  }
}

void exerciseEmptyPlaceholders(Build &build, MatrixType type) {
  for (const std::string_view entry : {"[$row <= $column]", "[$row <= $column] * ($row + 1)",
                                       "[$row <= $column] * ($row + 1) * ($column + 2) * ($row + $column + 3)"}) {
    const TermId left = valueOrFail(comprehension(build, type, entry));
    expectEveryRightSideEqualsTheLeft(ruleFor<WritesTheRestOfAProduct>, build, left, entry);
    expectEveryRightSideEqualsTheLeft(ruleFor<AddsTheRestOfAProduct>, build, left, entry);
  }
  for (const std::string_view entry : {"[$row <= $column] + $row", "[$row <= $column] + $row + 2 * $column",
                                       "[$row <= $column] + $row + 2 * $column + $row * $column + 5"}) {
    const TermId left = valueOrFail(comprehension(build, type, entry));
    expectEveryRightSideEqualsTheLeft(ruleFor<WritesTheRestOfASum>, build, left, entry);
    expectEveryRightSideEqualsTheLeft(ruleFor<MultipliesTheRestOfASum>, build, left, entry);
  }
  llvm::SmallVector<TermId> parts;
  for (const std::string_view entry :
       {"$row + 1", "[$row <= $column]", "$column * $column + 2", "3 * $row + $column"}) {
    parts.push_back(valueOrFail(comprehension(build, type, entry)));
  }
  const auto scaled = [&](std::int64_t factor, TermId body) {
    return valueOrFail(build.scale(valueOrFail(build.integer(factor)), body));
  };
  // others: none, one, several
  for (const std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{3}}) {
    llvm::SmallVector<TermId> summands{scaled(2, parts[0]), scaled(3, parts[0])};
    llvm::append_range(summands, llvm::ArrayRef(parts).drop_front().take_front(count));
    expectEveryRightSideEqualsTheLeft(ruleFor<ScalesTheRestOfAMatrixSum>, build,
                                      valueOrFail(build.join(Kind::add, type, summands)),
                                      std::to_string(count) + " other summands");
  }
  // neighbours of the sum: none on one side, one, several
  const TermId sum = valueOrFail(build.join(Kind::add, type, {parts[0], parts[1]}));
  for (const auto &[before, after] : {std::pair<std::size_t, std::size_t>{0, 1}, {1, 0}, {1, 2}, {2, 1}}) {
    llvm::SmallVector<TermId> factors(llvm::ArrayRef(parts).drop_front(2).take_front(before));
    factors.push_back(sum);
    llvm::append_range(factors, llvm::ArrayRef(parts).take_front(after));
    const std::string what = std::to_string(before) + " before, " + std::to_string(after) + " after";
    expectEveryRightSideEqualsTheLeft(ruleFor<ScalesTheNeighboursOfAProduct>, build,
                                      valueOrFail(build.join(Kind::matmul, type, factors)), what);
    if (factors.size() <= 3) { // a Kronecker product of four has extent^8 entries
      expectEveryRightSideEqualsTheLeft(ruleFor<ScalesTheNeighboursOfAKron>, build,
                                        valueOrFail(build.joined(Kind::kron, factors, false)), what);
    }
  }
}

template <Kind Operation> struct IteratesOverTheNeighbours : declaration::Rule<"iterates over the neighbours"> {
  declaration::Matrix before;
  declaration::Each<declaration::Matrix> summand;
  declaration::Matrix sum = sum_over(summand, summand);
  declaration::Matrix after;

  [[nodiscard]] auto lhs() const { return join(before, declaration::First(sum), after); }
  [[nodiscard]] auto rhs() const {
    return declaration::Formula(-1) * join(iterate(before), sum, declaration::Formula(-1) * iterate(after));
  }

  static declaration::Matrix join(const declaration::Matrix &left, const declaration::Matrix &middle,
                                  const declaration::Matrix &right) {
    if constexpr (Operation == Kind::kron) {
      return kron(left, middle, right);
    } else {
      return left * middle * right;
    }
  }
  static declaration::Matrix iterate(const declaration::Matrix &operand) {
    if constexpr (Operation == Kind::kron) {
      return kron_over(operand, operand);
    } else {
      return product_over(operand, operand);
    }
  }
};

void exerciseEmptyMatrixIterations(Build &build) {
  const auto shape = [&](std::int64_t size) { return build.shape({valueOrFail(build.integer(size))}); };
  const auto matrix = [&](std::int64_t rows, std::int64_t columns, std::string_view entry) {
    return valueOrFail(comprehension(build, build.type(shape(rows), shape(columns)), entry));
  };
  const auto b = matrix(3, 4, "$row + 1");
  const auto c = matrix(3, 4, "$column + 1");
  const auto center = valueOrFail(build.join(Kind::add, build.terms().at(b).type, {b, c}));
  const auto left = matrix(2, 3, "1");
  const auto right = matrix(4, 2, "[$row <= $column]");
  const auto farLeft = matrix(1, 2, "$column + 1");
  const auto farRight = matrix(2, 1, "$row + 1");
  const auto check = [&](llvm::ArrayRef<TermId> factors, std::string_view which) {
    expectEveryRightSideEqualsTheLeft(ruleFor<IteratesOverTheNeighbours<Kind::matmul>>, build,
                                      valueOrFail(build.joined(Kind::matmul, factors, false)), which);
    expectEveryRightSideEqualsTheLeft(ruleFor<IteratesOverTheNeighbours<Kind::kron>>, build,
                                      valueOrFail(build.joined(Kind::kron, factors, false)), which);
  };
  check({left, center}, "empty suffix");
  check({center, right}, "empty prefix");
  check({left, center, right}, "one factor on either side");
  check({farLeft, left, center}, "two factors before an empty suffix");
  check({center, right, farRight}, "empty prefix before a two-factor suffix");
}

// P is 2I in two ways. Only one spelling shares a suffix with Q, and the other shares one with R.
void exerciseOverlappingGroups(Build &build) {
  const auto shape = build.shape({valueOrFail(build.integer(2))});
  const auto type = build.type(shape, shape);
  const auto diagonal = [&](std::string_view entry) { return valueOrFail(comprehension(build, type, entry)); };
  const auto a = diagonal("[$row == $column] * ($row + 1)");
  const auto b = diagonal("[$row == $column] * (2 - $row)");
  const auto c = diagonal("[$row == $column] * (2 * $row + 3)");
  const auto d = diagonal("[$row == $column] * (4 * $row + 7)");
  const auto product = [&](TermId left, TermId right) {
    return valueOrFail(build.join(Kind::matmul, type, {left, right}));
  };
  const auto p = product(a, b);
  const auto pAgain = product(b, a);
  const auto q = product(c, a);
  const auto r = product(d, b);
  const auto left = valueOrFail(build.join(Kind::add, type, {p, q, r}));
  const auto expected = evaluate(build, left);
  ASSERT_TRUE(expected.has_value());
  const auto publish = [&](bool alternateFirst, std::set<std::string> &published) {
    const auto available = std::make_shared<declaration::AvailableMatrices>();
    for (const auto next : alternateFirst ? std::array{pAgain, p} : std::array{p, pAgain}) {
      available->add(next);
      const auto choices = [&](TermId term, const Env &) -> std::shared_ptr<const declaration::AvailableMatrices> {
        return term == p ? available : nullptr;
      };
      declaration::Scope scope{.queries = build.queries(), .term = left, .matrixChoices = choices};
      const auto matched = declaration::HeaderRule<saturate::exploration::Merging>::find(scope);
      ASSERT_TRUE(mlir::succeeded(matched));
      ASSERT_FALSE(matched->empty());
      for (const auto &redex : *matched) {
        const auto right = declaration::writeRightSide(build, redex, {});
        ASSERT_TRUE(mlir::succeeded(right));
        ASSERT_TRUE(right->term.has_value());
        EXPECT_EQ(evaluate(build, *right->term), expected);
        published.insert(text(build.terms(), *right->term));
      }
    }
  };
  std::set<std::string> leftFirst;
  std::set<std::string> rightFirst;
  publish(false, leftFirst);
  publish(true, rightFirst);
  EXPECT_GE(leftFirst.size(), 2U);
  EXPECT_EQ(leftFirst, rightFirst);
}

void exerciseGrowingGroups(Build &build) {
  const auto shape = build.shape({valueOrFail(build.integer(2))});
  const auto type = build.type(shape, shape);
  const auto diagonal = [&](std::string_view entry) { return valueOrFail(comprehension(build, type, entry)); };
  const auto common = diagonal("[$row == $column] * ($row + 1)");
  const auto b = diagonal("[$row == $column] * (2 - $row)");
  const auto c = diagonal("[$row == $column] * (2 * $row + 3)");
  const auto d = diagonal("[$row == $column] * (4 * $row + 7)");
  const auto product = [&](TermId right) { return valueOrFail(build.join(Kind::matmul, type, {right, common})); };
  const auto p = product(b);
  const auto q = diagonal("[$row == $column] * ($row + 1) * (2 * $row + 3)");
  const auto r = diagonal("[$row == $column] * ($row + 1) * (4 * $row + 7)");
  const auto qFactored = product(c);
  const auto rFactored = product(d);
  const auto left = valueOrFail(build.join(Kind::add, type, {p, q, r}));
  const auto expected = evaluate(build, left);
  ASSERT_TRUE(expected.has_value());
  const auto publish = [&](std::array<TermId, 2> order, std::set<std::string> &published) {
    llvm::DenseMap<TermId, std::shared_ptr<declaration::AvailableMatrices>> revealed{
        {q, std::make_shared<declaration::AvailableMatrices>()},
        {r, std::make_shared<declaration::AvailableMatrices>()}};
    revealed.at(q)->add(q);
    revealed.at(r)->add(r);
    for (const auto next : order) {
      revealed.at(next == qFactored ? q : r)->add(next);
      const auto choices = [&](TermId term, const Env &) -> std::shared_ptr<const declaration::AvailableMatrices> {
        const auto found = revealed.find(term);
        return found != revealed.end() ? found->second : nullptr;
      };
      declaration::Scope scope{.queries = build.queries(), .term = left, .matrixChoices = choices};
      const auto matched = declaration::HeaderRule<saturate::exploration::Merging>::find(scope);
      ASSERT_TRUE(mlir::succeeded(matched));
      ASSERT_FALSE(matched->empty());
      for (const auto &redex : *matched) {
        const auto right = declaration::writeRightSide(build, redex, {});
        ASSERT_TRUE(mlir::succeeded(right));
        ASSERT_TRUE(right->term.has_value());
        EXPECT_EQ(evaluate(build, *right->term), expected);
        published.insert(text(build.terms(), *right->term));
      }
    }
  };
  std::set<std::string> leftFirst;
  std::set<std::string> rightFirst;
  publish({qFactored, rFactored}, leftFirst);
  publish({rFactored, qFactored}, rightFirst);
  // The group is published as it grows, so the partial groups differ with the order (exploration
  // promises no maximal group). That both orders give the same frontier is selection's property:
  // GrowingGroupsSelection.BothRevealOrdersGiveTheSameFrontierAndHeadlines.
  EXPECT_GE(leftFirst.size(), 2U);
  EXPECT_GE(rightFirst.size(), 2U);
}

void exerciseBoundRanges(Build &build, MatrixType type) {
  using namespace declaration;
  const auto term = comprehension(build, type, "$first + $second");
  ASSERT_TRUE(term.has_value());
  const std::optional<math::ExprId> two = build.integer(2);
  const std::optional<math::ExprId> three = build.integer(3);
  ASSERT_TRUE(two.has_value() && three.has_value());
  Scope proof{.queries = build.queries(), .term = *term};
  const Formula value = readFormula(proof, *two);
  EXPECT_TRUE(proves(value.in(Range(2, 3))));
  EXPECT_FALSE(proves(value.in(Range(1, 2))));
  EXPECT_FALSE(proves(value.in(Range(3, 4))));
  EXPECT_TRUE(proves(value.in(Range(3))));
  EXPECT_FALSE(proves(value.in(Range(2))));
  EXPECT_FALSE(proof.failed);
  const auto range = build.shape({*two});
  for (const auto extent : {*two, *three}) {
    const auto subjects = valueOrFail(build.family(
        Kind::sum, "first", range, valueOrFail(build.family(Kind::sum, "second", build.shape({extent}), *term))));
    Scope scope{.queries = build.queries(), .term = subjects};
    const Index k;
    const Index l{l.range() == k.range()};
    const declaration::Matrix body;
    EXPECT_EQ(matches(scope, sum_over(k, sum_over(l, body)), [] { return true; }), extent == *two);
    EXPECT_FALSE(scope.failed);
  }
}

struct DirectFamilyPattern : declaration::Case {
  declaration::Index index;
  declaration::Matrix body;
  [[nodiscard]] auto lhs() const { return direct_sum_over(index, body); }
};

struct NestedFamilyPattern : declaration::Case {
  declaration::Index outer;
  declaration::Index inner;
  declaration::Matrix body;
  [[nodiscard]] auto lhs() const { return sum_over(outer, direct_sum_over(inner, body)); }
};

struct OrdinaryFamilyPattern : declaration::Case {
  declaration::Index index;
  declaration::Matrix body;
  [[nodiscard]] auto lhs() const { return sum_over(index, body); }
};

struct SumPattern : declaration::Case {
  declaration::Matrix a;
  declaration::Matrix b;
  [[nodiscard]] auto lhs() const { return a + b; }
};

void exerciseExplorationPrefilter(Build &build, MatrixType type) {
  using namespace declaration;
  using saturate::exploration::scanCases;
  using saturate::exploration::scanPattern;
  const auto a = comprehension(build, type, "$row");
  const auto b = comprehension(build, type, "$column");
  ASSERT_TRUE(a && b);
  const auto direct = valueOrFail(build.family(Kind::dsum, "selector", type.getRows(), *a));
  const auto nested = valueOrFail(build.family(Kind::sum, "outer", type.getRows(), direct));
  const auto outer = valueOrFail(build.family(Kind::sum, "outer", type.getRows(), *a));
  const auto sum = valueOrFail(build.join(Kind::add, type, {*a, *b}));

  const auto admitted = [&](const auto &pattern, TermId input) {
    const auto &term = build.terms().at(input);
    return (!pattern.kind || *pattern.kind == term.kind) &&
           (!pattern.body || (!term.operands.empty() && *pattern.body == build.terms().at(term.operands.front()).kind));
  };
  const auto check = [&](const auto &scan, const auto &pattern, TermId input) {
    Scope scope{.queries = build.queries(), .term = input};
    ASSERT_TRUE(matches(scope, pattern, [] { return true; }));
    EXPECT_TRUE(admitted(scan, input));
  };

  const auto directPattern = DirectFamilyPattern();
  const auto nestedPattern = NestedFamilyPattern();
  const auto ordinaryPattern = OrdinaryFamilyPattern();
  const auto sumPattern = SumPattern();
  const auto onlyDirect = scanPattern(directPattern);
  const auto onlyNested = scanPattern(nestedPattern);
  check(onlyDirect, directPattern.lhs(), direct);
  check(onlyNested, nestedPattern.lhs(), nested);
  EXPECT_FALSE(admitted(onlyDirect, outer));
  EXPECT_FALSE(admitted(onlyNested, outer));

  const auto families = scanCases(Cases<NestedFamilyPattern, OrdinaryFamilyPattern>{});
  check(families, nestedPattern.lhs(), nested);
  check(families, ordinaryPattern.lhs(), outer);
  const auto mixed = scanCases(Any<Cases<NestedFamilyPattern, SumPattern>>{});
  check(mixed, nestedPattern.lhs(), nested);
  check(mixed, sumPattern.lhs(), sum);
  const auto reversed = scanCases(Cases<SumPattern, NestedFamilyPattern>{});
  check(reversed, nestedPattern.lhs(), nested);
  check(reversed, sumPattern.lhs(), sum);
}

struct WritesShiftedCoordinates : declaration::Rule<"writes shifted coordinates"> {
  declaration::Formula entry;
  [[nodiscard]] auto lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] auto rhs() const {
    const declaration::Range rows(2, 5);
    const declaration::Range columns(-1, 2);
    const auto i = coordinate(rows, declaration::row);
    const auto j = coordinate(columns, declaration::column);
    return entry_comprehension(entry + 10 * i + j, rows, columns);
  }
};

struct WritesShiftedIndices : declaration::Rule<"writes shifted indices"> {
  declaration::Formula entry;
  declaration::Index i{declaration::Range(2, 5)};
  declaration::Index j{declaration::Range(-1, 2)};
  [[nodiscard]] auto lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] auto rhs() const { return entry_comprehension(entry + 10 * i.axis(0) + j, i, j); }
};

void exerciseShiftedRanges(Build &build, MatrixType type) {
  using namespace declaration;
  const auto input = comprehension(build, type, "1");
  ASSERT_TRUE(input);
  Scope scope{.queries = build.queries(), .term = *input};
  const Formula one = readFormula(scope, build.terms().at(*input).formula);
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
  EXPECT_TRUE(Range(0, 5) == Range(5));
  EXPECT_FALSE(Range(1, 5) == Range(5));
  EXPECT_FALSE(Range(1, 5) == Range(2, 5));
  EXPECT_FALSE(Range(1, 5) == Range(1, 6));
  EXPECT_FALSE(Range(1, 5) == Range(2, 6));
  EXPECT_TRUE(Range(-1, 2) == Range(-1, 2));
  for (const auto lower : {-1, 0, 2}) {
    const auto matrix = entry_comprehension(one, Range(lower, 5), Range(2));
    const std::optional<TermId> result = write(build, scope, matrix);
    ASSERT_TRUE(result);
    const auto dimensions = constantExtents(build, build.terms().at(*result).type.getRows());
    ASSERT_TRUE(dimensions);
    EXPECT_EQ(*dimensions, llvm::SmallVector<std::size_t>{static_cast<std::size_t>(5 - lower)});
  }

  const std::optional<TermId> implicitZero = write(build, scope, entry_comprehension(one, Range(5), Range(2)));
  const std::optional<TermId> explicitZero = write(build, scope, entry_comprehension(one, Range(0, 5), Range(2)));
  ASSERT_TRUE(implicitZero && explicitZero);
  EXPECT_EQ(build.terms().at(*implicitZero).type, build.terms().at(*explicitZero).type);

  const std::vector<math::Rational> expected{20, 21, 22, 30, 31, 32, 40, 41, 42};
  for (const auto *rule : {&ruleFor<WritesShiftedCoordinates>, &ruleFor<WritesShiftedIndices>}) {
    const std::optional<std::optional<TermId>> result = rightSide(build, *rule, *input, {});
    ASSERT_TRUE(result && *result);
    const auto writtenType = build.terms().at(**result).type;
    EXPECT_EQ(constantExtents(build, writtenType.getRows()), llvm::SmallVector<std::size_t>{3});
    EXPECT_EQ(constantExtents(build, writtenType.getCols()), llvm::SmallVector<std::size_t>{3});
    EXPECT_EQ(evaluate(build, **result), expected);
  }
}

void exerciseQuantifiedReadings(Build &build, MatrixType type) {
  using namespace declaration;
  struct Example {
    const char *first;
    const char *second;
    bool everyPart;
    bool somePart;
  };
  for (const auto &[first, second, everyPart, somePart] :
       {Example{.first = "$row", .second = "$row*$row", .everyPart = true, .somePart = true},
        Example{.first = "$row", .second = "$column*$column", .everyPart = false, .somePart = true},
        Example{.first = "$column", .second = "$column*$column", .everyPart = false, .somePart = false}}) {
    const auto input = comprehension(build, type, std::string(first) + " + " + second);
    ASSERT_TRUE(input);
    Scope scope{.queries = build.queries(), .term = *input};
    const Each<Formula> parts;
    ASSERT_TRUE(matches(scope, entry_comprehension(sum_over(parts, parts)), [] { return true; }));
    ASSERT_EQ(parts.size(), 2U);
    EXPECT_EQ(static_cast<bool>(reads(parts, row)), everyPart);
    EXPECT_EQ(some(reads(parts, row)), somePart);
  }

  const std::optional<math::ExprId> two = build.integer(2);
  ASSERT_TRUE(two);
  for (const auto &[first, second, everyPart, somePart] :
       {Example{.first = "$family", .second = "$family*$family", .everyPart = true, .somePart = true},
        Example{.first = "$family", .second = "$row*$row", .everyPart = false, .somePart = true},
        Example{.first = "$row", .second = "$row*$row", .everyPart = false, .somePart = false}}) {
    const auto entry = comprehension(build, type, std::string(first) + " + " + second);
    const auto a = comprehension(build, type, first);
    const auto b = comprehension(build, type, second);
    ASSERT_TRUE(entry && a && b);
    const auto extents = build.shape({*two});
    const Index family;
    const Each<Formula> summands;
    Scope formulaScope{.queries = build.queries(),
                       .term = valueOrFail(build.family(Kind::sum, "family", extents, *entry))};
    const auto formulaPattern = sum_over(family, entry_comprehension(sum_over(summands, summands)));
    ASSERT_TRUE(matches(formulaScope, formulaPattern, [] { return true; }));
    ASSERT_EQ(summands.size(), 2U);
    EXPECT_EQ(static_cast<bool>(reads_only(summands, family)), everyPart);
    EXPECT_EQ(some(reads_only(summands, family)), somePart);

    const Index productFamily;
    const Each<Matrix> factors;
    const auto product = valueOrFail(build.join(Kind::matmul, type, {*a, *b}));
    Scope matrixScope{.queries = build.queries(),
                      .term = valueOrFail(build.family(Kind::sum, "family", extents, product))};
    ASSERT_TRUE(matches(matrixScope, sum_over(productFamily, product_over(factors, factors)), [] { return true; }));
    ASSERT_EQ(factors.size(), 2U);
    EXPECT_EQ(static_cast<bool>(reads(factors, productFamily)), everyPart);
    EXPECT_EQ(some(reads(factors, productFamily)), somePart);
  }
}

struct ChoosesRanges : declaration::Rule<"chooses ranges"> {
  struct ByWidth : declaration::Case {
    declaration::Formula entry;
    declaration::Number width = declaration::Any(2, 4, 8);
    declaration::Index lanes{declaration::Range(declaration::row.range().size()), declaration::Range(width)};

    [[nodiscard]] auto lhs() const { return entry_comprehension(entry); }
    [[nodiscard]] auto rhs() const { return entry_comprehension(lanes.axis(1), lanes, declaration::column); }
  };

  using cases = declaration::Any<declaration::Cases<ByWidth>>;
};

void exerciseLiteralRanges(Build &build, TermId subject) {
  const std::optional<std::vector<Redex>> alternatives =
      redexesAt(ruleFor<ChoosesRanges>, build.queries(), subject, {});
  ASSERT_TRUE(alternatives.has_value());
  constexpr std::array widths{2, 4, 8};
  ASSERT_EQ(alternatives->size(), widths.size());
  for (const auto &[alternative, width] : llvm::zip_equal(*alternatives, widths)) {
    const std::optional<TermId> matrix = rightSideAt(ruleFor<ChoosesRanges>, build, alternative, {});
    ASSERT_TRUE(matrix.has_value());
    const std::optional<math::ExprId> extent = build.integer(width);
    ASSERT_TRUE(extent.has_value());
    const auto dimensions = build.terms().at(*matrix).type.getRows().getSizes();
    ASSERT_EQ(dimensions.size(), 2U);
    EXPECT_EQ(dimensions.front(), build.terms().at(subject).type.getRows().getSizes().front());
    EXPECT_EQ(dimensions.back(), *extent);
  }
}

void exerciseComparisonPattern(Build &build, MatrixType type) {
  using namespace declaration;
  for (const auto source :
       {"[$row < $column]", "[$row != $column]", "[$row >= $column]", "[$row <= $column or $row > $column]"}) {
    const auto subject = comprehension(build, type, source);
    ASSERT_TRUE(subject.has_value());
    Scope scope{.queries = build.queries(), .term = *subject};
    const Formula entry;
    ASSERT_TRUE(matches(scope, entry_comprehension(entry), [] { return true; }));
    const Comparison relation;
    const Formula left;
    const Formula right;
    const bool isRelation = std::string_view(source).find(" or ") == std::string_view::npos;
    EXPECT_EQ(matches(entry, bracket(relation(left, right))), isRelation);
    if (isRelation) {
      const std::optional<math::ExprId> written = write(build, bracket(relation(left, right)));
      ASSERT_TRUE(written.has_value());
      EXPECT_EQ(*written, build.terms().at(*subject).formula);
    }
  }
}

void exerciseExplicitCoordinates(Build &build, MatrixType type) {
  using namespace declaration;
  const auto subject = comprehension(build, type, "$row + $column");
  ASSERT_TRUE(subject.has_value());
  Scope scope{.queries = build.queries(), .term = *subject};
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
  const Index x{Range(2), Range(3)};
  const Index y{Range(5)};
  const Formula entry = x.axis(0) + x.axis(1) + y.value();
  const auto matrix = entry_comprehension(entry, x, y);
  const std::optional<TermId> written = write(build, scope, matrix);
  ASSERT_TRUE(written.has_value());
  const auto &comp = build.terms().at(*written);
  const std::optional<math::ExprId> two = build.integer(2);
  const std::optional<math::ExprId> three = build.integer(3);
  const std::optional<math::ExprId> five = build.integer(5);
  ASSERT_TRUE(two.has_value() && three.has_value() && five.has_value());
  EXPECT_EQ(comp.type.getRows().getSizes(), llvm::ArrayRef({*two, *three}));
  EXPECT_EQ(comp.type.getCols().getSizes(), llvm::ArrayRef({*five}));
  EXPECT_EQ(comp.type.getCols().getSizes().size(), 1U);
  EXPECT_EQ(math::free_variables(build.queries().formulas(), comp.formula), (std::vector<std::string>{"i", "j"}));
  exerciseLiteralRanges(build, *subject);
}

void exerciseSelfCondition(Build &build, MatrixType type) {
  using namespace declaration;
  const auto term = comprehension(build, type, "1 * $row");
  ASSERT_TRUE(term.has_value());
  Scope scope{.queries = build.queries(), .term = *term};
  const Formula entry;
  ASSERT_TRUE(matches(scope, entry_comprehension(entry), [] { return true; }));
  for (const auto &[value, accepts] : {std::pair{-1, false}, {0, false}, {1, true}, {2, true}}) {
    const std::optional<math::ExprId> literal = build.integer(value);
    ASSERT_TRUE(literal.has_value());
    Formula atLeastOne{proves(atLeastOne >= 1)};
    EXPECT_EQ(matches(readFormula(scope, *literal), atLeastOne), accepts);
    EXPECT_EQ(!atLeastOne.empty(), value >= 1);
  }
  EXPECT_FALSE(scope.failed);
}

struct CountedRightSide : declaration::Rule<"counted right side"> {
  declaration::Formula entry;
  std::size_t *writes;
  const declaration::Formula *entryAddress = &entry;

  explicit CountedRightSide(std::size_t &counter) : writes(&counter) {}

  [[nodiscard]] auto lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] auto rhs() const {
    ++*writes;
    EXPECT_EQ(&entry, entryAddress);
    return entry_comprehension(entry);
  }
};

static_assert(!std::is_copy_constructible_v<CountedRightSide>);
static_assert(!std::is_move_constructible_v<CountedRightSide>);
static_assert(!std::is_copy_constructible_v<FirstApplicableCase>);
static_assert(!std::is_move_constructible_v<FirstApplicableCase>);

void exerciseReviewCases(Build &build, MatrixType type, std::size_t size) {
  using declaration::Constant;
  using declaration::depends_on;
  using declaration::Each;
  using declaration::Formula;
  using declaration::Mask;
  using declaration::Number;
  using declaration::Scope;
  const auto scalar = comprehension(build, type, "3");
  ASSERT_TRUE(scalar.has_value());
  std::size_t writes = 0;
  Scope applicable{.queries = build.queries(), .term = *scalar};
  const std::optional<std::vector<Redex>> counted = declaration::findMatches<CountedRightSide>(applicable, writes);
  ASSERT_TRUE(counted.has_value());
  ASSERT_EQ(counted->size(), 1U);
  EXPECT_EQ(writes, 0U);
  const std::optional<Built> countedRight = declaration::writeRightSide(build, counted->front(), {});
  ASSERT_TRUE(countedRight.has_value());
  ASSERT_TRUE(countedRight->term.has_value());
  EXPECT_EQ(writes, 1U);
  const std::optional<std::vector<Redex>> found = redexesAt(ruleFor<ConstantExtraction>, build.queries(), *scalar, {});
  ASSERT_TRUE(found.has_value());
  ASSERT_EQ(found->size(), 1U);
  const std::optional<TermId> right = rightSideAt(ruleFor<ConstantExtraction>, build, found->front(), {});
  ASSERT_TRUE(right.has_value());
  const auto expected = std::vector<math::Rational>(size * size, math::Rational(3));
  EXPECT_EQ(evaluate(build, *scalar), expected);
  EXPECT_EQ(evaluate(build, *right), expected);

  const auto matrix = comprehension(build, type, "$row + $column");
  ASSERT_TRUE(matrix.has_value());
  Scope scope{.queries = build.queries(), .term = *matrix};
  const Formula expression;
  ASSERT_TRUE(declaration::matches(scope, entry_comprehension(expression), [] { return true; }));
  const Number number;
  const Constant constant;
  EXPECT_FALSE(matches(expression, number + constant));
  const Formula rowPart{depends_on(declaration::row), !depends_on(declaration::column)};
  const Formula columnPart{depends_on(declaration::column), !depends_on(declaration::row)};
  EXPECT_TRUE(matches(expression, rowPart + columnPart));
  EXPECT_TRUE(reads(rowPart, declaration::row));
  EXPECT_FALSE(reads(rowPart, declaration::column));
  EXPECT_TRUE(reads(columnPart, declaration::column));
  const std::optional<TermId> written = declaration::write(build, scope, entry_comprehension(rowPart + columnPart));
  ASSERT_TRUE(written.has_value());
  std::vector<math::Rational> expectedSum;
  for (std::size_t row = 0; row < size; ++row) {
    for (std::size_t column = 0; column < size; ++column) {
      expectedSum.emplace_back(static_cast<std::int64_t>(row + column));
    }
  }
  EXPECT_EQ(evaluate(build, *matrix), expectedSum);
  EXPECT_EQ(evaluate(build, *written), expectedSum);

  const Formula nestedRow{depends_on(declaration::row), !depends_on(declaration::column)};
  const Formula nestedColumn{depends_on(declaration::column), !depends_on(declaration::row)};
  const Number coefficient;
  const auto productTerm = comprehension(build, type, "3 * ($row + $column)");
  ASSERT_TRUE(productTerm.has_value());
  Scope productScope{.queries = build.queries(), .term = *productTerm};
  const Formula nested;
  ASSERT_TRUE(declaration::matches(productScope, entry_comprehension(nested), [] { return true; }));
  EXPECT_TRUE(matches(nested, (nestedRow + nestedColumn) * coefficient));
  EXPECT_TRUE(reads(nestedRow, declaration::row));
  EXPECT_TRUE(reads(nestedColumn, declaration::column));
  EXPECT_TRUE(proves(coefficient == 3));
  EXPECT_FALSE(matches(nested, (Number{} + Constant{}) * coefficient));
  EXPECT_TRUE(proves(coefficient == 3));

  const Formula retained{depends_on(declaration::row), !depends_on(declaration::column)};
  const Formula unmatched{depends_on(declaration::column), !depends_on(declaration::row)};
  ASSERT_TRUE(matches(expression, retained + Formula{depends_on(declaration::column), !depends_on(declaration::row)}));
  EXPECT_FALSE(matches(expression, retained + Number{}));
  EXPECT_TRUE(reads(retained, declaration::row));
  EXPECT_FALSE(reads(retained, declaration::column));
  EXPECT_FALSE(reads(unmatched, declaration::column));

  const auto literal = comprehension(build, type, "3");
  ASSERT_TRUE(literal.has_value());
  const std::optional<std::vector<Redex>> later = redexesAt(ruleFor<Later>, build.queries(), *literal, {});
  ASSERT_TRUE(later.has_value());
  ASSERT_EQ(later->size(), 1U);
  // waits_for counts a rule that could apply now. Earlier applies, so Middle waits; a
  // waiting Middle could not apply now, so Later does not wait for it.
  const std::optional<std::vector<Redex>> middle = redexesAt(ruleFor<Middle>, build.queries(), *literal, {});
  ASSERT_TRUE(middle.has_value());
  ASSERT_EQ(middle->size(), 1U);
  const std::optional<bool> middleMayRun = ruleFor<Middle>.condition(build.queries(), middle->front(), {});
  EXPECT_EQ(middleMayRun, std::optional(false)) << "Middle waits while Earlier could apply";
  const std::optional<bool> mayRun = ruleFor<Later>.condition(build.queries(), later->front(), {});
  EXPECT_EQ(mayRun, std::optional(true)) << "a waiting Middle does not hold Later back";
  Scope namedComposition{.queries = build.queries(), .term = *literal};
  EXPECT_EQ(std::optional<bool>(declaration::applies<Middle>(namedComposition)), true);

  const Formula whole;
  Scope repetition{.queries = build.queries(), .term = *matrix};
  ASSERT_TRUE(declaration::matches(repetition, entry_comprehension(whole), [] { return true; }));
  const std::optional<TermId> doubled =
      declaration::write(build, repetition, entry_comprehension(whole) + entry_comprehension(whole));
  ASSERT_TRUE(doubled.has_value());
  auto expectedDouble = expectedSum;
  for (auto &entry : expectedDouble)
    entry = entry + entry;
  EXPECT_EQ(evaluate(build, *doubled), expectedDouble)
      << "a second summand with the same matched position must still be written";

  const auto familyTerm = comprehension(build, type, "$family * $row");
  const std::optional<math::ExprId> field =
      build.queries().answered(math::parse_formula(build.queries().formulas(), "1 - $family"));
  const std::optional<math::ExprId> three = build.integer(3);
  const std::optional<math::ExprId> two = build.integer(2);
  ASSERT_TRUE(familyTerm.has_value());
  ASSERT_TRUE(field.has_value());
  ASSERT_TRUE(two.has_value());
  ASSERT_TRUE(three.has_value());
  Scope smallFamily{
      .queries = build.queries(), .term = *familyTerm, .env = {{.name = "family", .shape = build.shape({*two})}}};
  Scope largeFamily{
      .queries = build.queries(), .term = *familyTerm, .env = {{.name = "family", .shape = build.shape({*three})}}};
  EXPECT_EQ(smallFamily.nonnegative(*field), std::optional(math::Tri::true_));
  EXPECT_EQ(largeFamily.nonnegative(*field), std::optional(math::Tri::unknown));
  EXPECT_EQ(smallFamily.nonnegative(*field), std::optional(math::Tri::true_));
  EXPECT_NE(&smallFamily.saved(), &largeFamily.saved());
  Scope otherTerm{.queries = build.queries(), .term = *matrix, .env = smallFamily.env};
  EXPECT_NE(&smallFamily.saved(), &otherTerm.saved());

  Env prefix;
  static_assert(std::is_trivially_copyable_v<IrreducibleKey>);
  std::size_t previousStorage = 0;
  const std::size_t additional = build.queries().environmentPrefixes();
  for (const std::size_t depth : {8, 16, 32, 64}) {
    while (prefix.size() < depth) {
      prefix.push_back({.name = "outer" + std::to_string(prefix.size()), .shape = build.shape({*two})});
      const Scope atDepth{.queries = build.queries(), .term = *literal, .env = prefix};
      ASSERT_TRUE(
          mlir::succeeded(ruleFor<Earlier>.match(atDepth.queries, atDepth.term, prefix, Operands::readAsTheyStand)));
    }
    const std::size_t stored = build.queries().environmentPrefixes() - additional;
    EXPECT_GT(stored, previousStorage);
    if (previousStorage != 0) {
      EXPECT_LE(stored, 3 * previousStorage);
    }
    previousStorage = stored;
  }

  std::size_t previous = 0;
  for (const std::size_t length : {8, 16, 32, 64}) {
    std::string productSource;
    for (std::size_t index = 0; index < length; ++index) {
      if (!productSource.empty())
        productSource += " * ";
      productSource += "($row + $column + " + std::to_string(index + 2) + ")";
    }
    const auto subject = comprehension(build, type, productSource);
    ASSERT_TRUE(subject.has_value());
    Scope firstScope{.queries = build.queries(), .term = *subject};
    const Formula before;
    const Formula after;
    const Each<Formula> part;
    const Mask sum = sum_over(part, part);
    std::size_t candidates = 0;
    EXPECT_FALSE(declaration::matches(firstScope, entry_comprehension(before * declaration::First(sum) * after), [&] {
      ++candidates;
      return false;
    }));
    EXPECT_EQ(candidates, length);
    if (previous != 0) {
      EXPECT_LE(firstScope.operandsRead, 3 * previous) << length;
    }
    previous = firstScope.operandsRead;
  }
}

struct RemovesIdentityFactors : declaration::Rule<"remove identity factors"> {
  declaration::Each<declaration::Matrix> factors;

  [[nodiscard]] auto lhs() const { return product_over(factors, factors); }
  [[nodiscard]] auto rhs() const {
    std::vector<declaration::Term> kept;
    for (const auto &factor : factors) {
      if (!is_identity(factor)) {
        kept.push_back(factor);
      }
    }
    if (kept.empty()) {
      kept.push_back(factors.front());
    }
    return declaration::product(kept);
  }
};

struct TestsAnyIdentity : RemovesIdentityFactors {
  static constexpr std::string_view name = "test any identity";
  [[nodiscard]] bool when() const {
    return std::ranges::any_of(factors,
                               [](const declaration::Matrix &factor) { return declaration::is_identity(factor); });
  }
};

struct CountsIdentities : RemovesIdentityFactors {
  static constexpr std::string_view name = "count identities";
  [[nodiscard]] bool when() const {
    return std::ranges::count_if(
               factors, [](const declaration::Matrix &factor) { return declaration::is_identity(factor); }) != 0;
  }
};

struct FindsIdentityInLoop : RemovesIdentityFactors {
  static constexpr std::string_view name = "find identity in loop";
  [[nodiscard]] bool when() const {
    for (const auto &factor : factors) {
      if (is_identity(factor)) {
        return true;
      }
    }
    return false;
  }
};

void exerciseIdentityPredicates(Build &build, MatrixType type) {
  const auto identity = comprehension(build, type, "[$row == $column]");
  const auto otherIdentity = comprehension(build, type, "[$column == $row]");
  const auto upper = comprehension(build, type, "[$row <= $column]");
  ASSERT_TRUE(identity && otherIdentity && upper);
  for (std::uint32_t width : {2U, 3U, 4U}) {
    for (std::uint32_t identityMask = 0; identityMask < (1U << width); ++identityMask) {
      SCOPED_TRACE(identityMask);
      llvm::SmallVector<TermId> input;
      llvm::SmallVector<TermId> kept;
      llvm::SmallVector<std::uint32_t> positions;
      for (std::uint32_t position = 0; position < width; ++position) {
        if ((identityMask & (1U << position)) != 0) {
          input.push_back(position % 2 == 0 ? *identity : *otherIdentity);
          positions.push_back(position);
        } else {
          input.push_back(*upper);
          kept.push_back(*upper);
        }
      }
      const TermId term = valueOrFail(build.join(Kind::matmul, type, input));
      const TermId expected = kept.empty() ? input.front() : valueOrFail(build.join(Kind::matmul, type, kept));
      for (const Rule *rule : {&ruleFor<TestsAnyIdentity>, &ruleFor<CountsIdentities>, &ruleFor<FindsIdentityInLoop>}) {
        SCOPED_TRACE(rule->name);
        const std::optional<std::vector<Redex>> found = redexesAt(*rule, build.queries(), term, {});
        ASSERT_TRUE(found.has_value());
        ASSERT_EQ(found->size(), identityMask == 0 ? 0U : 1U);
        if (!found->empty()) {
          const auto &redex = found->front();
          const std::optional<llvm::SmallVector<std::uint32_t, 4>> affected =
              declaration::applicationPositions(build.queries(), redex, {});
          ASSERT_TRUE(affected.has_value());
          EXPECT_EQ(*affected, positions);
          const std::optional<TermId> right = rightSideAt(*rule, build, redex, {});
          ASSERT_TRUE(right.has_value());
          EXPECT_EQ(*right, expected);
        }
      }
    }
  }
}

void exerciseNamedComposition(Build &build, MatrixType type) {
  const auto withoutConstant = comprehension(build, type, "$row");
  const auto constant = comprehension(build, type, "3");
  const auto ones = comprehension(build, type, "1");
  const std::optional<math::ExprId> coefficient = build.integer(3);
  ASSERT_TRUE(withoutConstant && constant && ones);
  ASSERT_TRUE(coefficient.has_value());

  const std::optional<TermId> unchanged = declaration::rewritten_by<ConstantExtraction>(build, *withoutConstant, {});
  const std::optional<TermId> scaled = declaration::rewritten_by<ConstantExtraction>(build, *constant, {});
  ASSERT_TRUE(unchanged && scaled);
  EXPECT_EQ(*unchanged, *withoutConstant);
  EXPECT_EQ(*scaled, valueOrFail(build.scale(*coefficient, *ones)));

  // Distribution has priority at this product in reduction. Composition should take constant extraction's side.
  const auto withMixedSum = comprehension(build, type, "3 * ($row + $column)");
  const auto mixedSum = comprehension(build, type, "$row + $column");
  ASSERT_TRUE(withMixedSum && mixedSum);
  declaration::Scope productScope{.queries = build.queries(), .term = *withMixedSum};
  declaration::Scope leafScope{.queries = build.queries(), .term = *withoutConstant};
  EXPECT_EQ(std::optional<bool>(declaration::applies<Distribution>(productScope)), true);
  EXPECT_EQ(std::optional<bool>(declaration::applies<Distribution>(leafScope)), false);
  const std::optional<TermId> composed = declaration::rewritten_by<ConstantExtraction>(build, *withMixedSum, {});
  ASSERT_TRUE(composed);
  EXPECT_EQ(*composed, valueOrFail(build.scale(*coefficient, *mixedSum)));

  const std::optional<TermId> composedCase = declaration::rewritten_by<FirstApplicableCase>(build, *constant, {});
  const std::optional<TermId> missedCase = declaration::rewritten_by<FirstApplicableCase>(build, *withoutConstant, {});
  ASSERT_TRUE(composedCase.has_value() && missedCase.has_value());
  const auto extents = constantExtents(build, type.getRows());
  ASSERT_TRUE(extents);
  const auto side = entryCount(*extents);
  EXPECT_EQ(evaluate(build, *composedCase), std::vector(side * side, math::Rational(4)));
  EXPECT_EQ(*missedCase, *withoutConstant);

  // A general normal-form request works outside exploration too.
  const auto identity = comprehension(build, type, "[$row == $column]");
  ASSERT_TRUE(identity.has_value());
  const auto original = valueOrFail(build.join(Kind::matmul, type, {*identity, *withMixedSum}));
  declaration::Scope normalization{.queries = build.queries(), .term = original};
  const auto normalized = declaration::reduced(declaration::readMatrix(normalization, original));
  const std::optional<TermId> written = declaration::write(build, normalization, normalized);
  ASSERT_TRUE(written.has_value());
  EXPECT_NE(*written, original);
  EXPECT_EQ(evaluate(build, *written), evaluate(build, original));
}

struct BodyReadsRow : declaration::Rule<"body reads row"> {
  declaration::Formula entry;

  [[nodiscard]] auto lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] auto rhs() const { return lhs(); }
  [[nodiscard]] bool when() const { return reads(entry, declaration::row); }
};

struct WaitsOnIndependentScale : declaration::Rule<"waits on independent scale"> {
  declaration::Index index;
  declaration::Formula dependent{reads(index)};
  declaration::Formula independentRow{declaration::depends_on(declaration::row),
                                      !declaration::depends_on(declaration::column), !declaration::depends_on(index)};
  declaration::Formula independentColumn{declaration::depends_on(declaration::column),
                                         !declaration::depends_on(declaration::row), !declaration::depends_on(index)};
  declaration::Formula rest;

  [[nodiscard]] auto lhs() const {
    return sum_over(index, entry_comprehension(dependent * independentRow * independentColumn * rest));
  }
  [[nodiscard]] auto rhs() const { return lhs(); }
  using waits_for = declaration::WhenFilled<BodyReadsRow, &WaitsOnIndependentScale::independentRow,
                                            &WaitsOnIndependentScale::independentColumn>;
};

void exerciseWaitInFamilyBody(Build &build, MatrixType type) {
  const auto &rule = ruleFor<WaitsOnIndependentScale>;
  for (const auto &[entry, ready] :
       std::array{std::pair{"($family + 1) * $row", false}, std::pair{"($family + $row) * $column", false},
                  std::pair{"$family + $row", true}, std::pair{"($family + 1) * $column", true}}) {
    const auto matrix = comprehension(build, type, entry);
    ASSERT_TRUE(matrix);
    const auto family = valueOrFail(build.family(Kind::sum, "family", type.getRows(), *matrix));
    const std::optional<std::vector<Redex>> found = redexesAt(rule, build.queries(), family, {});
    ASSERT_TRUE(found);
    ASSERT_EQ(found->size(), 1U);
    const std::optional<bool> applies = rule.condition(build.queries(), found->front(), {});
    EXPECT_EQ(applies, ready) << entry;
  }
}

void exerciseSharedBinderCandidates(Build &build, MatrixType type) {
  const std::string extent = math::text(build.queries().formulas(), type.getRows().getSizes().front());
  const std::string sum = "(sum $family : Range " + extent + ". ($family + $row) * ($family + $column))";
  std::size_t previous = 0;
  for (const std::size_t count : {8, 16, 32}) {
    std::string entry = "($row + 1)";
    for (std::size_t position = 0; position < count; ++position) {
      entry += " * ($row + 1)";
    }
    for (std::size_t position = 0; position < count; ++position) {
      entry += " * " + sum;
    }
    const auto term = comprehension(build, type, "(" + entry + ")");
    ASSERT_TRUE(term);
    declaration::Scope scope{.queries = build.queries(), .term = *term};
    const std::optional<std::vector<Redex>> found = declaration::HeaderRule<InnerSumProduct>::find(scope);
    ASSERT_TRUE(found);
    EXPECT_TRUE(found->empty());
    EXPECT_GT(scope.operandsRead, previous);
    if (previous != 0) {
      EXPECT_LE(scope.operandsRead, 3 * previous);
    }
    previous = scope.operandsRead;
  }
}

void exerciseMatrixBindings(Build &build, MatrixType type) {
  const auto upper = comprehension(build, type, "[$row <= $column]");
  const auto lower = comprehension(build, type, "[$row >= $column]");
  ASSERT_TRUE(upper && lower);
  const std::optional<TermId> joinedSum = build.join(Kind::add, type, {*upper, *lower});
  ASSERT_TRUE(joinedSum.has_value());
  const TermId sum = *joinedSum;
  const std::optional<TermId> root = build.join(Kind::matmul, type, {sum, *upper, sum});
  ASSERT_TRUE(root.has_value());
  using namespace declaration;
  const Matrix before;
  const Each<Matrix> summand;
  const Matrix after;
  const auto pattern = before * First(sum_over(summand, summand)) * after;
  Scope scope{.queries = build.queries(), .term = *root, .matrixPosition = 0};
  ASSERT_TRUE(matches(scope, pattern, [] { return true; }));
  EXPECT_TRUE(before.empty());
  EXPECT_FALSE(after.empty());
  EXPECT_EQ(scope.positions, std::vector<std::uint32_t>{0});
  scope.matrixPosition = 1;
  EXPECT_FALSE(matches(scope, pattern, [] { return true; }));
  EXPECT_TRUE(before.empty());
  EXPECT_FALSE(after.empty());
  EXPECT_EQ(scope.positions, std::vector<std::uint32_t>{0});
  scope.matrixPosition = 2;
  EXPECT_FALSE(matches(scope, pattern, [] { return false; }));
  EXPECT_TRUE(before.empty());
  EXPECT_FALSE(after.empty());
  EXPECT_EQ(scope.positions, std::vector<std::uint32_t>{0});
  ASSERT_TRUE(matches(scope, pattern, [] { return true; }));
  EXPECT_FALSE(before.empty());
  EXPECT_TRUE(after.empty());
  EXPECT_EQ(scope.positions, std::vector<std::uint32_t>{2});

  std::size_t previousWork = 0;
  for (const auto factorCount : {16U, 32U, 64U}) {
    const llvm::SmallVector<TermId> factors(factorCount, sum);
    const std::optional<TermId> many = build.join(Kind::matmul, type, factors);
    ASSERT_TRUE(many.has_value());
    Scope manyOperands{.queries = build.queries(), .term = *many};
    const std::optional<std::vector<Redex>> redexes = declaration::HeaderRule<MatrixDistribution>::find(manyOperands);
    EXPECT_GT(manyOperands.operandsRead, previousWork);
    if (previousWork != 0) {
      EXPECT_LE(manyOperands.operandsRead, 3 * previousWork);
    }
    previousWork = manyOperands.operandsRead;
    ASSERT_TRUE(redexes.has_value());
    ASSERT_EQ(redexes->size(), factors.size());
    for (const auto &[position, redex] : llvm::enumerate(*redexes)) {
      ASSERT_EQ(redex.positions.size(), 1U);
      EXPECT_EQ(redex.positions.front(), position);
    }
  }
}

void exerciseNarrowingShapes(Build &build, ShapeType range) {
  std::array<ShapeType, 5> shapes;
  for (auto [index, shape] : llvm::enumerate(shapes)) {
    const std::optional<math::ExprId> extent = build.integer(static_cast<std::int64_t>(index) + 2);
    ASSERT_TRUE(extent.has_value());
    shape = build.shape({*extent});
  }
  llvm::SmallVector<TermId> factors;
  for (std::size_t position = 0; position + 1 < shapes.size(); ++position) {
    const bool interior = position != 0 && position + 2 != shapes.size();
    const auto factor = comprehension(build, build.type(shapes[position], shapes[position + 1]),
                                      interior ? "$family + $row" : "[$row <= $column]");
    ASSERT_TRUE(factor.has_value());
    factors.push_back(*factor);
  }
  const TermId body = valueOrFail(build.joined(Kind::matmul, factors));
  const TermId input = valueOrFail(build.family(Kind::sum, "family", range, body));
  const Rule &rule = ruleFor<SumNarrowing>;
  const std::optional<std::vector<Redex>> redexes = redexesAt(rule, build.queries(), input, {});
  ASSERT_TRUE(redexes.has_value());
  ASSERT_EQ(redexes->size(), 2U);
  for (const auto &redex : *redexes) {
    const std::optional<TermId> output = rightSideAt(rule, build, redex, {});
    ASSERT_TRUE(output.has_value());
    const Term &product = build.terms().at(*output);
    EXPECT_EQ(product.type, build.terms().at(input).type);
    ASSERT_EQ(product.operands.size(), 3U);
    const Term &family = build.terms().at(product.operands[1]);
    ASSERT_EQ(family.kind, Kind::sum);
    const auto narrowed = build.type(shapes[1], shapes[3]);
    EXPECT_EQ(family.type, narrowed);
    EXPECT_EQ(build.terms().at(family.operands.front()).type, narrowed);
  }
}

void exerciseSelectorCases(Build &build, MatrixType type) {
  const auto dependent = comprehension(build, type, "$family + $row");
  const auto plain = comprehension(build, type, "[$row < $column]");
  const auto unit = comprehension(build, type, "[$row == $column]");
  ASSERT_TRUE(dependent && plain && unit);
  const auto family = [&](TermId body) {
    return valueOrFail(build.family(Kind::dsum, "family", type.getRows(), body));
  };
  const TermId innerProduct = valueOrFail(build.joined(Kind::matmul, {*plain, *dependent}));
  const Rule &rule = ruleFor<SelectorPushing>;
  const std::optional<std::optional<TermId>> product = rightSide(build, rule, family(innerProduct), {});
  ASSERT_TRUE(product.has_value());
  ASSERT_TRUE(product->has_value());
  EXPECT_EQ(**product, valueOrFail(build.joined(Kind::matmul, {family(*plain), family(*dependent)})));

  for (const TermId body : {*dependent, valueOrFail(build.joined(Kind::kron, {*unit, *dependent}))}) {
    const std::optional<std::optional<TermId>> merged = rightSide(build, rule, family(body), {});
    ASSERT_TRUE(merged.has_value());
    ASSERT_TRUE(merged->has_value());
    const auto &term = build.terms().at(**merged);
    EXPECT_EQ(term.kind, Kind::comp);
    EXPECT_EQ(term.type, build.terms().at(family(body)).type);
    EXPECT_FALSE(build.queries().termReads(**merged, "family"));
  }

  const TermId surrounded = valueOrFail(build.joined(Kind::kron, {*unit, innerProduct, *unit}));
  const std::optional<std::optional<TermId>> pushed = rightSide(build, rule, family(surrounded), {});
  ASSERT_TRUE(pushed.has_value());
  ASSERT_TRUE(pushed->has_value());
  EXPECT_EQ(**pushed, valueOrFail(build.joined(
                          Kind::matmul, {family(valueOrFail(build.joined(Kind::kron, {*unit, *plain, *unit}))),
                                         family(valueOrFail(build.joined(Kind::kron, {*unit, *dependent, *unit})))})));

  const TermId twoProducts = valueOrFail(build.joined(Kind::kron, {innerProduct, innerProduct}));
  const std::optional<std::optional<TermId>> layers = rightSide(build, rule, family(twoProducts), {});
  ASSERT_TRUE(layers.has_value());
  ASSERT_TRUE(layers->has_value());
  const auto &split = build.terms().at(**layers);
  EXPECT_EQ(split.type, build.terms().at(family(twoProducts)).type);
  ASSERT_EQ(split.kind, Kind::matmul);
  ASSERT_EQ(split.operands.size(), 2U);
  for (const auto &[position, layer] : llvm::enumerate(split.operands)) {
    const auto &selector = build.terms().at(layer);
    ASSERT_EQ(selector.kind, Kind::dsum);
    const auto &factors = build.terms().at(selector.operands.front());
    ASSERT_EQ(factors.kind, Kind::kron);
    ASSERT_EQ(factors.operands.size(), 2U);
    EXPECT_EQ(factors.operands[position], innerProduct);
    const std::optional<bool> identity = build.queries().isIdentity(factors.operands[1 - position], {});
    ASSERT_TRUE(identity.has_value());
    EXPECT_TRUE(*identity);
  }

  const TermId unsupported =
      valueOrFail(build.joined(Kind::kron, {*unit, valueOrFail(build.join(Kind::add, type, {*plain, *dependent}))}));
  const std::optional<std::optional<TermId>> unchanged = rightSide(build, rule, family(unsupported), {});
  ASSERT_TRUE(unchanged.has_value());
  EXPECT_FALSE(unchanged->has_value());
}

void exerciseScaleCases(Build &build, MatrixType type) {
  const auto left = comprehension(build, type, "[$row <= $column]");
  const auto right = comprehension(build, type, "[$row >= $column]");
  const std::optional<math::ExprId> outer = build.integer(2);
  const std::optional<math::ExprId> inner = build.integer(3);
  const std::optional<math::ExprId> dependent = build.variable("family");
  ASSERT_TRUE(left && right && outer && inner && dependent);
  const std::optional<math::ExprId> combined = build.product({*outer, *inner});
  ASSERT_TRUE(combined);
  const TermId scaled = valueOrFail(build.scale(*inner, *left));
  const Rule &rule = ruleFor<ScaleFloating>;

  for (const Kind operation : {Kind::matmul, Kind::kron}) {
    const TermId input =
        valueOrFail(build.joined(operation, {valueOrFail(build.scale(*outer, *right)), *left, scaled}));
    const std::optional<std::optional<TermId>> output = rightSide(build, rule, input, {});
    ASSERT_TRUE(output.has_value());
    ASSERT_TRUE(output->has_value());
    EXPECT_EQ(**output,
              valueOrFail(build.scale(*combined, valueOrFail(build.joined(operation, {*right, *left, *left})))));

    const TermId sum = valueOrFail(build.join(Kind::add, type, {*left, *right}));
    const std::optional<std::optional<TermId>> unchanged =
        rightSide(build, rule, valueOrFail(build.joined(operation, {sum, scaled})), {});
    ASSERT_TRUE(unchanged.has_value());
    EXPECT_FALSE(unchanged->has_value());
  }

  const std::optional<std::optional<TermId>> nested =
      rightSide(build, rule, valueOrFail(build.scale(*outer, scaled)), {});
  ASSERT_TRUE(nested.has_value());
  ASSERT_TRUE(nested->has_value());
  EXPECT_EQ(**nested, valueOrFail(build.scale(*combined, *left)));

  for (const Kind operation : {Kind::sum, Kind::dsum}) {
    const auto family = [&](TermId body) {
      return valueOrFail(build.family(operation, "family", type.getRows(), body));
    };
    const std::optional<std::optional<TermId>> output = rightSide(build, rule, family(scaled), {});
    ASSERT_TRUE(output.has_value());
    ASSERT_TRUE(output->has_value());
    EXPECT_EQ(**output, valueOrFail(build.scale(*inner, family(*left))));

    const std::optional<std::optional<TermId>> staysInside =
        rightSide(build, rule, family(valueOrFail(build.scale(*dependent, *left))), {});
    ASSERT_TRUE(staysInside.has_value());
    EXPECT_FALSE(staysInside->has_value());
  }
}

void exerciseInterchangeBoundaries(Build &build, MatrixType type) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  const auto left = comprehension(build, type, "[$row <= $column]");
  const auto right = comprehension(build, type, "[$row >= $column]");
  ASSERT_TRUE(left && right);
  const TermId leftTensor = valueOrFail(build.joined(Kind::kron, {*left, *right, *left}));
  const auto full = build.terms().at(leftTensor).type;
  const auto pairShape = valueOrFail(build.joined(Kind::kron, {*left, *right}));
  const auto pair = comprehension(build, build.terms().at(pairShape).type, "2");
  const auto edge = comprehension(build, full, "1");
  ASSERT_TRUE(pair && edge);
  const TermId rightTensor = valueOrFail(build.joined(Kind::kron, {*pair, *right}));
  const Rule &rule = ruleFor<Interchange>;

  const TermId first = valueOrFail(build.joined(Kind::matmul, {*edge, leftTensor}));
  const TermId second = valueOrFail(build.joined(Kind::matmul, {rightTensor, *edge}));
  const TermId input = valueOrFail(build.joined(Kind::matmul, {*edge, first, second, leftTensor, rightTensor}));
  const std::optional<std::vector<Redex>> found = redexesAt(rule, build.queries(), input, {});
  ASSERT_TRUE(found.has_value());
  ASSERT_EQ(found->size(), 1U);
  EXPECT_EQ(found->front().positions, (llvm::SmallVector<std::uint32_t, 4>{1}));

  const std::optional<TermId> transformed = rightSideAt(rule, build, found->front(), {});
  ASSERT_TRUE(transformed.has_value());
  const auto expectedTensor =
      valueOrFail(build.joined(Kind::kron, {valueOrFail(build.joined(Kind::matmul, {pairShape, *pair})),
                                            valueOrFail(build.joined(Kind::matmul, {*left, *right}))}));
  EXPECT_EQ(*transformed,
            valueOrFail(build.joined(Kind::matmul, {*edge, *edge, expectedTensor, *edge, leftTensor, rightTensor})));

  auto nestedBefore = first;
  auto nestedAfter = second;
  for (std::size_t depth = 0; depth < 3; ++depth) {
    nestedBefore = valueOrFail(build.joined(Kind::matmul, {*edge, nestedBefore}));
    nestedAfter = valueOrFail(build.joined(Kind::matmul, {nestedAfter, *edge}));
    const auto nested = valueOrFail(build.joined(Kind::matmul, {nestedBefore, nestedAfter}));
    const auto replaced = rightSide(build, rule, nested, {});
    ASSERT_TRUE(mlir::succeeded(replaced));
    ASSERT_TRUE(replaced->has_value());
    EXPECT_EQ(evaluate(build, **replaced), evaluate(build, nested));
  }

  const TermId misaligned = valueOrFail(build.joined(Kind::kron, {*left, *pair}));
  const std::optional<std::optional<TermId>> unchanged =
      rightSide(build, rule, valueOrFail(build.joined(Kind::matmul, {rightTensor, misaligned})), {});
  ASSERT_TRUE(unchanged.has_value());
  EXPECT_FALSE(unchanged->has_value());
  // NOLINTEND(bugprone-unchecked-optional-access)
}

void exerciseSplitDeclarations(Build &build, MatrixType type) {
  const auto check = [&](const Rule &rule, std::string_view formula, bool applies) -> std::optional<TermId> {
    const auto input = comprehension(build, type, formula);
    EXPECT_TRUE(input);
    if (!input) {
      return std::nullopt;
    }
    const auto right = rightSide(build, rule, *input, {});
    EXPECT_TRUE(mlir::succeeded(right));
    if (mlir::failed(right)) {
      return std::nullopt;
    }
    EXPECT_EQ(right->has_value(), applies) << formula;
    if (*right) {
      EXPECT_EQ(build.terms().at(**right).type, type) << formula;
    }
    return *right;
  };

  const auto sign = check(ruleFor<ExponentialSplit>, "(-1)^($row + $column)", true);
  ASSERT_TRUE(sign);
  const auto input = comprehension(build, type, "(-1)^($row + $column)");
  ASSERT_TRUE(input);
  const auto expected = evaluate(build, *input);
  ASSERT_TRUE(expected);
  EXPECT_EQ(evaluate(build, *sign), expected);
  check(ruleFor<ExponentialSplit>, "(-1)^(2*$row)", false);
  check(ruleFor<ExponentialSplit>, "(-1)^($row*$column)", false);
  check(ruleFor<ExponentialSplit>, "phase($row + $column, 3)", true);
  check(ruleFor<ExponentialSplit>, "phase($row * $column, 3)", false);

  for (const auto *formula : {"($row + 1)*[$row <= $column]", "[$row <= $column]*($column + 1)"}) {
    const auto scaled = check(ruleFor<ScaleExtraction>, formula, true);
    const auto original = comprehension(build, type, formula);
    ASSERT_TRUE(scaled && original);
    const auto value = evaluate(build, *original);
    ASSERT_TRUE(value);
    EXPECT_EQ(evaluate(build, *scaled), value);
  }
  check(ruleFor<ScaleExtraction>, "($row + 1)*[$row == $column]", false);
  check(ruleFor<IndexMapExtraction>, "phase(($row*$row + 1)*$column, 3)", true);
  check(ruleFor<IndexMapExtraction>, "phase($row*($column*$column + 1), 3)", true);
  check(ruleFor<IndexMapExtraction>, "phase((2*$row + 1)*$column, 3)", false);

  for (const auto *formula : {"[($row*$row + 1) <= $column + 2]", "[$row + 2 >= ($column*$column + 1)]"}) {
    const auto original = comprehension(build, type, formula);
    ASSERT_TRUE(original);
    const auto extracted = check(ruleFor<IndexMapExtraction>, formula, true);
    ASSERT_TRUE(extracted);
    const auto value = evaluate(build, *original);
    ASSERT_TRUE(value);
    EXPECT_EQ(evaluate(build, *extracted), value);
  }

  const auto extents = type.getRows().getSizes();
  ASSERT_EQ(extents.size(), 1U);
  const auto tensorShape = build.shape({extents.front(), extents.front()});
  const auto tensorType = build.type(tensorShape, tensorShape);
  const auto ordered = comprehension(build, tensorType, "[$row.1 == $column.1]*[$row.2 <= $column.2]");
  const auto permuted = comprehension(build, tensorType, "[$row.1 == $column.2]*[$row.2 == $column.1]");
  ASSERT_TRUE(ordered && permuted);
  const std::optional<std::optional<TermId>> split = rightSide(build, ruleFor<KroneckerSplit>, *ordered, {});
  const std::optional<std::optional<TermId>> kept = rightSide(build, ruleFor<KroneckerSplit>, *permuted, {});
  ASSERT_TRUE(split.has_value());
  ASSERT_TRUE(split->has_value());
  ASSERT_TRUE(kept.has_value());
  EXPECT_FALSE(kept->has_value());
  EXPECT_EQ(build.terms().at(**split).kind, Kind::kron);
  EXPECT_EQ(build.terms().at(**split).type, tensorType);
  const auto expectedSplit = evaluate(build, *ordered);
  ASSERT_TRUE(expectedSplit);
  EXPECT_EQ(evaluate(build, **split), expectedSplit);

  const auto mixed = comprehension(build, tensorType, "[$row.1 <= $column.2]*[$row.2 <= $column.1]");
  ASSERT_TRUE(mixed);
  const std::optional<std::optional<TermId>> reordered = rightSide(build, ruleFor<KroneckerSplit>, *mixed, {});
  ASSERT_TRUE(reordered.has_value());
  ASSERT_TRUE(reordered->has_value());
  const auto expectedReordered = evaluate(build, *mixed);
  ASSERT_TRUE(expectedReordered);
  EXPECT_EQ(evaluate(build, **reordered), expectedReordered);
}

TEST(RuleDeclarations, OverlappingGroupsHaveTheSameReadingsInBothPublicationOrders) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    marble.program "" {
      %0 = marble.comp "row", "column" (#marble.scalar<"1">) : !marble.matrix<["2"], ["2"]>
      marble.return %0 : !marble.matrix<["2"], ["2"]>
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  auto program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  auto queries = Queries::of(program, terms, true);
  ASSERT_TRUE(mlir::succeeded(queries));
  Build build(*queries);
  exerciseOverlappingGroups(build);
  exerciseGrowingGroups(build);
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(RuleDeclarations, GeneratedFillingsMatchAndPreserveTheMatrix) {
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    marble.program "" {
      %0 = marble.comp "row", "column" (#marble.scalar<"1">) : !marble.matrix<["2"], ["2"]>
      marble.return %0 : !marble.matrix<["2"], ["2"]>
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  for (const std::size_t size : {1, 2, 3, 4}) {
    auto program = *module->getOps<ProgramOp>().begin();
    Terms terms(program.getLoc());
    std::optional<Queries> queries = Queries::of(program, terms, true);
    ASSERT_TRUE(queries.has_value());
    Build build(*queries);
    const std::optional<math::ExprId> extent = build.integer(static_cast<std::int64_t>(size));
    ASSERT_TRUE(extent.has_value());
    const auto shape = build.shape({*extent});
    const auto type = build.type(shape, shape);
    const auto exerciseRules = [&]<class... Groups>(RuleList<Groups...>) {
      (exerciseGroup(build, type, Groups{}), ...);
    };
    exerciseRules(ReductionRules{});
    exerciseConditions(build, type);
    exerciseSelfCondition(build, type);
    exerciseBoundRanges(build, type);
    exerciseExplorationPrefilter(build, type);
    exerciseShiftedRanges(build, type);
    exerciseQuantifiedReadings(build, type);
    exerciseExplicitCoordinates(build, type);
    exerciseComparisonPattern(build, type);
    exerciseUnmatchedSummands(build, type);
    exerciseConcreteScale(build, type);
    exerciseReviewCases(build, type, size);
    exerciseNestedWriting(build, type, size);
    exerciseMatrixBindings(build, type);
    exerciseNarrowingShapes(build, shape);
    exerciseScaleCases(build, type);
    exerciseInterchangeBoundaries(build, type);
    if (size > 1) {
      exerciseEmptyMatrixIterations(build);
      exerciseEmptyPlaceholders(build, type); // at extent 1 every comparison of the coordinates is constant
      exerciseSplitDeclarations(build, type);
      exerciseSharedBinderCandidates(build, type);
      exerciseWaitInFamilyBody(build, type);
      exerciseIdentityPredicates(build, type);
      exerciseNamedComposition(build, type);
      exerciseSelectorCases(build, type);
    }
  }
}

struct PositiveStencilWeights : declaration::Rule<"positive stencil weights"> {
  declaration::Matched<declaration::Formula> size = declaration::row.range().size();
  declaration::Each<declaration::Formula> shift;
  declaration::Each<declaration::Formula> weight{proves(declaration::Formula{} > 0)};

  [[nodiscard]] auto lhs() const {
    using namespace declaration;
    return entry_comprehension(sum_over(shift, weight * bracket(column == mod(row + shift, size))));
  }
  [[nodiscard]] auto rhs() const { return lhs(); }
};

TEST(RuleDeclarations, MatrixAlternativesCheckTheWholeBranch) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  using namespace declaration;
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    marble.program "" {
      %0 = marble.comp "row", "column" (#marble.scalar<"1">) : !marble.matrix<["4"], ["4"]>
      marble.return %0 : !marble.matrix<["4"], ["4"]>
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  auto program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  auto queries = Queries::of(program, terms, true);
  ASSERT_TRUE(mlir::succeeded(queries));
  Build build(*queries);
  const auto four = build.integer(4);
  ASSERT_TRUE(mlir::succeeded(four));
  const auto range = build.shape({*four});
  const auto type = build.type(range, range);
  const auto identity = comprehension(build, type, "[$row == $column]");
  const auto ones = comprehension(build, type, "1");
  ASSERT_TRUE(identity && ones);
  const auto addition = build.join(Kind::add, type, {*identity, *ones});
  ASSERT_TRUE(mlir::succeeded(addition));
  for (const bool reverse : {false, true}) {
    SCOPED_TRACE(reverse);
    Scope scope{.queries = *queries, .term = *addition};
    const Matrix captured;
    const auto invalid = captured + entry_comprehension(2);
    const auto plain = entry_comprehension(1);
    const auto pattern = reverse ? Any(plain, invalid) : Any(invalid, plain);
    EXPECT_FALSE(matchesMatrix(scope, *addition, pattern, [] { return true; }));
    EXPECT_TRUE(FrameworkAccess::expression(captured)->boundMatrices().empty());
    EXPECT_TRUE(matchesMatrix(scope, *ones, pattern, [] { return true; }));
    EXPECT_FALSE(matchesMatrix(scope, *identity, pattern, [] { return true; }));
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(RuleDeclarations, UniqueScalarOccurrenceCountsPathsBeforeBinding) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    marble.program "" {
      %0 = marble.comp "row", "column" (#marble.scalar<"0">) : !marble.matrix<["2"], ["2"]>
      marble.return %0 : !marble.matrix<["2"], ["2"]>
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  auto program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  auto queries = Queries::of(program, terms, true);
  ASSERT_TRUE(mlir::succeeded(queries));
  Build build(*queries);
  const auto shape = build.shape({valueOrFail(build.integer(2))});
  const auto type = build.type(shape, shape);
  const std::string either = "[$row == 0 or $column == 1]";
  for (const auto &[input, unique] :
       std::vector<std::pair<std::string, bool>>{{either, true},
                                                 {std::format("{0} + {0}", either), false},
                                                 {std::format("(3 + {0}) * (3 + {0})", either), false},
                                                 {either + " + [$row == 2 or $column == 3]", false},
                                                 {"if $row == 0 or $column == 1 then " + either + " else 0", true}}) {
    SCOPED_TRACE(input);
    const auto term = comprehension(build, type, input);
    ASSERT_TRUE(term);
    declaration::Scope scope{.queries = *queries, .term = *term};
    const declaration::Formula entry, first, second;
    ASSERT_TRUE(matches(scope, entry_comprehension(entry), [&] {
      EXPECT_EQ(contains_exactly_one(entry, disjunction(first, second)), unique);
      return true;
    }));
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(RuleDeclarations, SubstitutionKeepsTheSelectedListOccurrence) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  using namespace declaration;
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    marble.program "" {
      %0 = marble.comp "row", "column" (#marble.scalar<"1">) : !marble.matrix<["4"], ["4"]>
      marble.return %0 : !marble.matrix<["4"], ["4"]>
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  auto program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  auto queries = Queries::of(program, terms, true);
  ASSERT_TRUE(mlir::succeeded(queries));
  Build build(*queries);
  const auto four = build.integer(4);
  ASSERT_TRUE(mlir::succeeded(four));
  const auto range = build.shape({*four});
  const auto root = comprehension(build, build.type(range, range), "1");
  ASSERT_TRUE(root);
  Scope scope{.queries = *queries, .term = *root};
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
  const auto x = build.integer(2);
  const auto y = build.integer(3);
  const auto z = build.integer(4);
  ASSERT_TRUE(mlir::succeeded(x) && mlir::succeeded(y) && mlir::succeeded(z));
  for (const std::size_t position : {0U, 2U}) {
    const Each<Formula> parts(
        llvm::SmallVector{readFormula(scope, *x), readFormula(scope, *y), readFormula(scope, *x)});
    const auto result = substitute(parts, parts[position], readFormula(scope, *z));
    ASSERT_EQ(result.size(), 3U);
    EXPECT_EQ(valueOf(scope, result[0]), position == 0 ? *z : *x);
    EXPECT_EQ(valueOf(scope, result[1]), *y);
    EXPECT_EQ(valueOf(scope, result[2]), position == 2 ? *z : *x);
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

// Two brackets have the same index images where their images have the same values: an image is read by its value,
// whatever its spelling.
// NOLINTBEGIN(bugprone-unchecked-optional-access): each read after an ASSERT_TRUE that it succeeded
TEST(RuleDeclarations, IndexImagesAreComparedByValue) {
  using namespace declaration;
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    marble.program "" {
      %0 = marble.comp "row", "column" (#marble.scalar<"1">) : !marble.matrix<["5"], ["5"]>
      marble.return %0 : !marble.matrix<["5"], ["5"]>
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  auto program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  auto queries = Queries::of(program, terms, true);
  ASSERT_TRUE(mlir::succeeded(queries));
  Build build(*queries);
  const auto five = build.integer(5);
  ASSERT_TRUE(mlir::succeeded(five));
  const auto range = build.shape({*five});
  const auto root = comprehension(build, build.type(range, range), "[($row + 3) mod 5 == $column]");
  ASSERT_TRUE(root);
  Scope scope{.queries = *queries, .term = *root};
  const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
  const auto sameImages = [&](std::string_view left, std::string_view right) {
    const auto first = queries->answered(math::parse_formula(queries->formulas(), left));
    const auto second = queries->answered(math::parse_formula(queries->formulas(), right));
    if (mlir::failed(first) || mlir::failed(second)) {
      ADD_FAILURE() << "not parsed: " << left << ", " << right;
      return false;
    }
    const FormulaCondition same =
        index_images(readFormula(scope, *first), row) == index_images(readFormula(scope, *second), row);
    return static_cast<bool>(same);
  };
  EXPECT_TRUE(sameImages("[($row + 3) mod 5 == 1]", "[($row + 3) mod 5 == 2]"));
  EXPECT_TRUE(sameImages("[($row + 3) mod 5 == 1]", "[($row + 1 + 2) mod 5 == 2]"));
  EXPECT_TRUE(sameImages("[($row + 3) mod 5 == 1]", "[(3 + $row) mod 5 == 2]"));
  EXPECT_FALSE(sameImages("[($row + 3) mod 5 == 1]", "[($row + 4) mod 5 == 1]"));
  EXPECT_FALSE(scope.failed);
}
// NOLINTEND(bugprone-unchecked-optional-access)

TEST(RuleDeclarations, ProjectedReadingsRespectTheWholePattern) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    marble.program "" {
      %0 = marble.comp "row", "column" (#marble.scalar<"1">) : !marble.matrix<["4"], ["4"]>
      marble.return %0 : !marble.matrix<["4"], ["4"]>
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  auto program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  auto queries = Queries::of(program, terms, true);
  ASSERT_TRUE(mlir::succeeded(queries));
  Build build(*queries);
  const auto four = build.integer(4);
  ASSERT_TRUE(mlir::succeeded(four));
  const auto range = build.shape({*four});
  const auto type = build.type(range, range);

  for (const auto &[body, expected] : {
           std::pair{"[$row == $column] + 2 * [$column == ($row+1) mod 4]", true},
           std::pair{"[$row == $column] - 2 * [$column == ($row+1) mod 4]", false},
           std::pair{"2 * [$column == ($row+1) mod 4] - [$row == $column]", false},
       }) {
    SCOPED_TRACE(body);
    const auto term = comprehension(build, type, body);
    ASSERT_TRUE(term);
    declaration::Scope scope{.queries = *queries, .term = *term, .projectFormula = saturate::matchPeriodicSum};
    const auto matches = declaration::findMatches<PositiveStencilWeights>(scope);
    ASSERT_TRUE(mlir::succeeded(matches));
    EXPECT_EQ(!matches->empty(), expected);
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(RuleDeclarations, CollectionProofChecksTheRepeatedSummand) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  using namespace declaration;
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    marble.program "" {
      %0 = marble.comp "row", "column" (#marble.scalar<"1">) : !marble.matrix<["4"], ["4"]>
      marble.return %0 : !marble.matrix<["4"], ["4"]>
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  auto program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  auto queries = Queries::of(program, terms, true);
  ASSERT_TRUE(mlir::succeeded(queries));
  Build build(*queries);
  for (const auto &[body, expected] :
       {std::pair{"1 + 2", true}, {"1 + -2", false}, {"-2 + 1", false}, {"2 + 1", true}}) {
    SCOPED_TRACE(body);
    const auto input = math::parse_formula(queries->formulas(), body);
    const auto type = mlir::cast<MatrixType>(program.getBody().front().front().getResult(0).getType());
    const auto term = comprehension(build, type, "1");
    ASSERT_TRUE(input && term);
    Scope scope{.queries = *queries, .term = *term};
    const llvm::SaveAndRestore active(FrameworkAccess::currentScope(), &scope);
    const Each<Formula> parts(llvm::SmallVector{readFormula(scope, *input)});
    const Each<Formula> positive{proves(Formula{} > 0)};
    EXPECT_EQ(can_be_written_as(parts, sum_over(positive, positive)), expected);
    EXPECT_TRUE(positive.empty());
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

TEST(RuleDeclarations, MatrixGroupsReadOnlyNewAlternatives) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  using namespace declaration;
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    marble.program "" {
      %0 = marble.comp "row", "column" (#marble.scalar<"1">) : !marble.matrix<["4"], ["4"]>
      marble.return %0 : !marble.matrix<["4"], ["4"]>
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  auto program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  auto queries = Queries::of(program, terms, true);
  ASSERT_TRUE(mlir::succeeded(queries));
  Build build(*queries);
  const auto type = mlir::cast<MatrixType>(program.getBody().front().front().getResult(0).getType());
  const auto identity = comprehension(build, type, "[$row == $column]");
  const auto ones = comprehension(build, type, "1");
  ASSERT_TRUE(identity && ones);
  const auto addition = build.join(Kind::add, type, {*identity, *ones});
  ASSERT_TRUE(mlir::succeeded(addition));
  for (const bool precedes : {false, true}) {
    SCOPED_TRACE(precedes);
    std::vector<std::size_t> visits;
    for (const std::size_t length : {8U, 16U, 32U, 64U, 128U}) {
      const auto available = std::make_shared<AvailableMatrices>();
      const auto choices = [&](TermId term, const Env &) -> std::shared_ptr<const AvailableMatrices> {
        return term == *identity ? available : nullptr;
      };
      std::size_t visited = 0;
      for (std::size_t index = 0; index < length; ++index) {
        const auto chosen = comprehension(build, type, std::format("[$row == $column] + {} * 0", index));
        ASSERT_TRUE(chosen);
        available->add(*chosen, precedes);
        Scope scope{.queries = *queries, .term = *addition, .matrixChoices = choices};
        const auto matches = HeaderRule<saturate::exploration::Merging>::find(scope);
        ASSERT_TRUE(mlir::succeeded(matches));
        EXPECT_TRUE(matches->empty());
        visited += scope.operandsRead;
      }
      visits.push_back(visited);
    }
    ASSERT_GT(visits[2], 0U);
    const auto slope = std::log2(static_cast<double>(visits.back()) / static_cast<double>(visits[2])) / 2;
    EXPECT_LE(slope, 1.1);
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

template <int Guard> struct ChecksSymbolicExtent : declaration::Rule<"checks symbolic extent"> {
  declaration::Matched<declaration::Formula> entry;
  [[nodiscard]] auto lhs() const { return entry_comprehension(entry); }
  [[nodiscard]] auto rhs() const { return lhs(); }
  [[nodiscard]] bool when() const {
    using namespace declaration;
    const auto size = row.range().size();
    const auto open = proves(size >= 3);
    if constexpr (Guard == 0) {
      return !open;
    } else if constexpr (Guard == 1) {
      return !(open && proves(size >= 1));
    } else if constexpr (Guard == 2) {
      return !(open && proves(size < 1));
    } else if constexpr (Guard == 3) {
      return open || proves(size >= 1);
    } else if constexpr (Guard == 4) {
      return !proves(size == 0);
    } else if constexpr (Guard == 5) {
      return !proves(size == 3);
    } else {
      return !(proves(size == 3) && proves(size < 1));
    }
  }
};

TEST(RuleDeclarations, UndecidedGuardsSurviveNegationAndConjunction) {
  // NOLINTBEGIN(bugprone-unchecked-optional-access): each read follows an ASSERT_TRUE that the value is present
  mlir::MLIRContext context;
  context.getOrLoadDialect<MarbleDialect>();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(R"mlir(
    marble.program "N >= 1" {
      %0 = marble.comp "row", "column" (#marble.scalar<"1">) : !marble.matrix<["N"], ["N"]>
      marble.return %0 : !marble.matrix<["N"], ["N"]>
    })mlir",
                                                        &context);
  ASSERT_TRUE(module);
  auto program = *module->getOps<ProgramOp>().begin();
  Terms terms(program.getLoc());
  auto queries = Queries::of(program, terms, true);
  ASSERT_TRUE(mlir::succeeded(queries));
  Build build(*queries);
  const auto type = mlir::cast<MatrixType>(program.getBody().front().front().getResult(0).getType());
  const auto term = comprehension(build, type, "1");
  ASSERT_TRUE(term);
  for (const auto &[rule, expected] : {std::pair{&ruleFor<ChecksSymbolicExtent<0>>, false},
                                       {&ruleFor<ChecksSymbolicExtent<1>>, false},
                                       {&ruleFor<ChecksSymbolicExtent<2>>, true},
                                       {&ruleFor<ChecksSymbolicExtent<3>>, true},
                                       {&ruleFor<ChecksSymbolicExtent<4>>, true},
                                       {&ruleFor<ChecksSymbolicExtent<5>>, false},
                                       {&ruleFor<ChecksSymbolicExtent<6>>, true}}) {
    const auto found = redexesAt(*rule, *queries, *term, {});
    ASSERT_TRUE(found);
    EXPECT_EQ(!found->empty(), expected);
  }
  // NOLINTEND(bugprone-unchecked-optional-access)
}

} // namespace
} // namespace marble::normalize
