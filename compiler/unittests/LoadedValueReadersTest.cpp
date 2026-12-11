// The readers of a weight's varying factors as Boolean tests (EntryReaders.h: all_tests_are_comparisons and
// all_tests_are_conjunctions in when()), held to the predicate plan they read (readPredicatePlan on the entry's
// diagonal weight) over generated weights: trees of and, or and not over comparisons of one component with a closed
// threshold, one or two factors, on two and three components, and tests that are not such (a comparison of two
// components, a weight that is no bracket).

#include <random>

#include "ConstructionCircuitTest.h"

#include "Construct/Diagonal.h"
#include "Construct/EntryReaders.h"
#include "Construct/PredicatePlan.h"
#include "Normalize/Declarations/DeclarationReading.h"

namespace marble::compile::testing {
namespace {

// PredicateDiagonal's when(), in the factor readers.
struct TestsOfFactors : author::Construction<{.family = "test", .name = "tests of the factors"}> {
  author::Matched<author::Formula> weight;
  author::Pattern lhs() const { return author::as_written(author::diagonal_with_entry(weight, author::row.range())); }
  author::Condition when() const {
    using namespace author;
    const auto factors = closed_and_varying_factors(weight);
    return all_tests_are_comparisons(factors) && !(row.axes().size() == 1 && all_tests_are_conjunctions(factors));
  }
  author::Formula subnormalization() const { return 1; }
  author::Circuit circuit() const { return author::postselect(author::row.in(author::row.range())); }
};

// ⟦[i = j]·w⟧ on `components` components of extent N.
std::string program(const std::string &weight, std::size_t components) {
  std::string diagonal;
  std::string shape;
  for (std::size_t k = 1; k <= components; ++k) {
    diagonal += "[$i." + std::to_string(k) + " == $j." + std::to_string(k) + "] * ";
    shape += std::string(k > 1 ? ", " : "") + "\"N\"";
  }
  const std::string type = "!marble.matrix<[" + shape + "], [" + shape + "]>";
  return "marble.program \"N >= 3\" {\n  %0 = marble.comp \"i\", \"j\" (#marble.scalar<\"" + diagonal + weight +
         "\">) : " + type + "\n  marble.return %0 : " + type + "\n}";
}

// A tree of and, or and not (depth at most `depth`) over comparisons of one component with 0, 2 or N - 1.
// NOLINTNEXTLINE(misc-no-recursion): `depth` counts down from the test's own constant
std::string randomTest(std::mt19937 &rng, std::size_t components, int depth) {
  if (depth == 0 || rng() % 10 < 4) {
    static const std::array<std::string, 6> kOps{"==", "!=", "<", "<=", ">", ">="};
    static const std::array<std::string, 3> kBounds{"0", "2", "N - 1"};
    return "($i." + std::to_string(rng() % components + 1) + " " + kOps[rng() % kOps.size()] + " " +
           kBounds[rng() % kBounds.size()] + ")";
  }
  switch (rng() % 3) {
  case 0:
    return "not " + randomTest(rng, components, depth - 1);
  case 1:
    return "(" + randomTest(rng, components, depth - 1) + " and " + randomTest(rng, components, depth - 1) + ")";
  default:
    return "(" + randomTest(rng, components, depth - 1) + " or " + randomTest(rng, components, depth - 1) + ")";
  }
}

// The generated weights: the first kFixedWeights are fixed ones (not all tests of one component with a closed
// threshold), the others are generated and every factor of them is such a test.
constexpr std::size_t kFixedWeights = 3;
std::vector<std::pair<std::string, std::size_t>> generatedWeights() {
  std::mt19937 rng(20261204); // NOLINT(bugprone-random-generator-seed): a fixed seed, so a run reproduces
  std::vector<std::pair<std::string, std::size_t>> weights{
      {"[$i.1 < $i.2 or $i.1 == 0]", 2}, {"($i.1 + 1)", 2}, {"2 * [$i.1 < 2] * [$i.2 >= 1]", 2}};
  for (int k = 0; k < 40; ++k) {
    const std::size_t components = k % 3 == 2 ? 3 : 2;
    std::string weight = "[" + randomTest(rng, components, 3) + "]";
    if (k % 2 == 1)
      weight += " * [" + randomTest(rng, components, 2) + "]";
    weights.emplace_back(weight, components);
  }
  return weights;
}

TEST_F(CircuitClassTest, TheFactorTestReadersAcceptWhatThePredicatePlanReads) {
  const auto weights = generatedWeights();
  std::size_t accepted = 0;
  std::size_t refused = 0;
  for (const auto &[weight, components] : weights) {
    SCOPED_TRACE(weight);
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, math::XId, auto &, auto) {
          normalize::Build build(scope.queries);
          const math::Names fixed;
          construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = fixed};
          const auto diagonal = construct::diagonalOf(context, scope.entry(), scope.env);
          ASSERT_TRUE(mlir::succeeded(diagonal));
          bool expected = false;
          if (*diagonal && !(*diagonal)->reading.empty()) {
            const auto plan = construct::readPredicatePlan(context, scope.entry(), scope.env, (*diagonal)->reading);
            ASSERT_TRUE(mlir::succeeded(plan));
            const bool oneAxis = scope.entry().type.getRows().getSizes().size() == 1;
            expected = plan->has_value() && !(oneAxis && (*plan)->onlyComparisonConjunctions);
          }
          const auto candidates = declared::constructionFor<TestsOfFactors>().match(context, scope.entry(), {});
          ASSERT_TRUE(mlir::succeeded(candidates));
          EXPECT_EQ(!candidates->empty(), expected);
          ++(expected ? accepted : refused);
        },
        program(weight, components));
  }
  EXPECT_GE(accepted, 10U); // both outcomes exercised: the property is the equality above
  EXPECT_GE(refused, 2U);
}

// A factor's comparisons are read once, whoever asks and however often (the diagonal's reader asks whether a factor is
// decided, once for every header that matches the comprehension, and the predicate plan reads the same factors): after
// the first ask, another ask of the same factor puts no question to the math and spends nothing.
TEST_F(CircuitClassTest, AFactorsComparisonsAreReadOnceWhateverTheNumberOfAsks) {
  std::size_t checked = 0;
  const auto weights = generatedWeights();
  for (std::size_t at = kFixedWeights; at < weights.size(); ++at) {
    const auto &[weight, components] = weights[at];
    SCOPED_TRACE(weight);
    withCircuit(
        [&](declared::Scope &scope, math::ExactExprs &exact, math::XId, auto &, auto) {
          normalize::Build build(scope.queries);
          const math::Names fixed;
          construct::MatchContext context{.queries = scope.queries, .build = build, .exact = exact, .fixed = fixed};
          const auto diagonal = construct::diagonalOf(context, scope.entry(), scope.env);
          ASSERT_TRUE(mlir::succeeded(diagonal));
          if (!*diagonal)
            return;
          const auto &weightRead = **diagonal;
          const math::Context &meter = scope.queries.context();
          const auto asks = [&] {
            for (const auto factor : weightRead.factors)
              ASSERT_TRUE(mlir::succeeded(construct::decidedOnEveryValue(context, scope.entry(), scope.env, factor)));
            ASSERT_TRUE(
                mlir::succeeded(construct::readPredicatePlan(context, scope.entry(), scope.env, weightRead.reading)));
          };
          asks();
          const auto spent = meter.work_spent();
          const auto asked = scope.queries.questionsAskedOfMath();
          const auto remembered = scope.queries.questionsAnsweredFromMemory();
          for (int again = 0; again < 3; ++again)
            asks();
          EXPECT_EQ(meter.work_spent(), spent);
          EXPECT_EQ(scope.queries.questionsAskedOfMath(), asked);
          EXPECT_EQ(scope.queries.questionsAnsweredFromMemory(), remembered);
          ++checked;
        },
        program(weight, components));
  }
  EXPECT_GE(checked, 30U);
}

} // namespace
} // namespace marble::compile::testing
